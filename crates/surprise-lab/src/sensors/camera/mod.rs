//! Batched Metal/Burn multi-modal [`TiledCamera`] sensor (RGB, Depth, Normals, Semantic &
//! Instance Segmentation).

mod cfg;
mod data;

pub use cfg::{
    SEMANTIC_BACKGROUND, SEMANTIC_DYNAMIC_OBJECT, SEMANTIC_ROBOT, SEMANTIC_STATIC_OBJECT,
    SEMANTIC_TERRAIN, TiledCameraCfg, TiledCameraModality, TiledCameraShadingCfg,
};
pub use data::{TiledCameraData, TiledCameraState};

use crate::assets::Model;
use crate::sensors::common::{
    CameraOffsetCfg, RayMount, build_ray_mount, eval_ray_mount, normalize_quat_arr, period_steps,
    quat_mul_arr, resolve_sensor_body,
};
use crate::sensors::ray_caster::patterns::{
    CameraConvention, CompiledRayPattern, PinholeCameraPatternCfg, RayPatternCfg, compile_pattern,
    convention_to_opengl_quat,
};
use crate::sensors::ray_caster::{
    DepthClippingBehavior, RayAlignment, SCENE_GROUP_ROBOT, SCENE_GROUP_STATIC,
    SCENE_GROUP_TERRAIN, compute_world_rays, make_bodyexclude, target_to_filter,
    validate_pose_inputs,
};
use crate::sensors::{Sensor, SensorData, SensorMeta, SensorState, SensorStepCtx, TiledCameraMeta};
use crate::utils::geometry::{match_device, match_device_int};
use crate::{Error, Result};
use burn::tensor::{Device, Int, Tensor, TensorData};
use std::sync::Arc;
use surprise_engine::{RayPose, RenderContext, rays};

fn build_shading_luts(
    rc: &RenderContext,
    robot_max_body: usize,
    shading: &TiledCameraShadingCfg,
    base_dev: &Device,
) -> (
    Tensor<2>,
    Tensor<1, Int>,
    Tensor<1, Int>,
    Tensor<3>,
    Tensor<3>,
) {
    let geoms = rc.geoms();
    let n_entries = geoms.len() + 1;
    let mut albedos = Vec::with_capacity(n_entries * 3);
    let mut semantics = Vec::with_capacity(n_entries);
    let mut instances = Vec::with_capacity(n_entries);

    // Index 0 = background / sky (geomid == -1 shifted by +1).
    albedos.extend_from_slice(&shading.sky_color);
    semantics.push(SEMANTIC_BACKGROUND);
    instances.push(0_i32);

    let mut next_static_instance = 2_i32;
    let robot_instance_base = 1000_i32;
    let dynamic_instance_base = 2000_i32;

    for g in geoms {
        let (color, sem_id, inst_id) = if g.body == 0 && g.group == SCENE_GROUP_TERRAIN {
            (shading.terrain_color, SEMANTIC_TERRAIN, 1_i32)
        } else if g.body == 0 && g.group == SCENE_GROUP_STATIC {
            let id = next_static_instance;
            next_static_instance += 1;
            (shading.static_color, SEMANTIC_STATIC_OBJECT, id)
        } else if g.body > 0 && g.body <= robot_max_body {
            (
                shading.robot_color,
                SEMANTIC_ROBOT,
                robot_instance_base + i32::try_from(g.body).unwrap_or(0),
            )
        } else if g.group == SCENE_GROUP_ROBOT && g.body > robot_max_body {
            (
                shading.dynamic_object_color,
                SEMANTIC_DYNAMIC_OBJECT,
                dynamic_instance_base + i32::try_from(g.body - robot_max_body).unwrap_or(0),
            )
        } else {
            (shading.static_color, SEMANTIC_STATIC_OBJECT, 1_i32)
        };
        albedos.extend_from_slice(&color);
        semantics.push(sem_id);
        instances.push(inst_id);
    }

    let s = shading.sun_dir;
    let sn = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt().max(1e-12);
    let sun_dir = Tensor::from_data(
        TensorData::new(vec![s[0] / sn, s[1] / sn, s[2] / sn], [1, 1, 3]),
        base_dev,
    );
    let sky_color = Tensor::from_data(
        TensorData::new(shading.sky_color.to_vec(), [1, 1, 3]),
        base_dev,
    );
    let albedo_lut = Tensor::from_data(TensorData::new(albedos, [n_entries, 3]), base_dev);
    let semantic_lut = Tensor::from_data(TensorData::new(semantics, [n_entries]), base_dev);
    let instance_lut = Tensor::from_data(TensorData::new(instances, [n_entries]), base_dev);
    (albedo_lut, semantic_lut, instance_lut, sun_dir, sky_color)
}

/// Batched Metal/Burn multi-modal [`TiledCamera`] sensor.
#[derive(Clone)]
pub struct TiledCamera {
    cfg: TiledCameraCfg,
    rc: Arc<RenderContext>,
    pattern: CompiledRayPattern,
    offset_pos: Tensor<2>,
    offset_quat: Tensor<2>,
    mount: RayMount,
    update_period_steps: u64,
    base_dev: Device,
    cached_exclude_id: Option<i32>,
    cached_bodyexclude: Option<Tensor<1, Int>>,
    albedo_lut: Tensor<2>,
    semantic_lut: Tensor<1, Int>,
    instance_lut: Tensor<1, Int>,
    sun_dir: Tensor<3>,
    sky_color: Tensor<3>,
}

impl TiledCamera {
    /// Compiles a robot- or world-mounted [`TiledCamera`] against `model`, `rc`, and `control_dt`.
    pub fn compile(
        sensor_name: &str,
        cfg: &TiledCameraCfg,
        model: &Model,
        rc: Arc<RenderContext>,
        control_dt: f64,
        device: &Device,
    ) -> Result<Self> {
        cfg.validate()?;
        let mut resolved = cfg.clone();
        let mount_link = if let Some(cam_name) = &cfg.camera_name {
            let mc = model.camera(cam_name).ok_or_else(|| Error::InvalidConfig {
                field: "sensors.tiled_camera.camera_name",
                reason: format!(
                    "tiled_camera `{sensor_name}` camera `{cam_name}` not found in `{}`",
                    model.id
                ),
            })?;
            resolved.offset = CameraOffsetCfg {
                pos: [
                    mc.camera.pos[0] as f32,
                    mc.camera.pos[1] as f32,
                    mc.camera.pos[2] as f32,
                ],
                rot: [
                    mc.camera.quat[0] as f32,
                    mc.camera.quat[1] as f32,
                    mc.camera.quat[2] as f32,
                    mc.camera.quat[3] as f32,
                ],
                convention: CameraConvention::OpenGl,
            };
            resolved.pattern = PinholeCameraPatternCfg::from_model_camera(
                &mc.camera,
                cfg.pattern.width,
                cfg.pattern.height,
            )?;
            if let Some(bname) = &cfg.body_name {
                Some(resolve_sensor_body(
                    model,
                    bname,
                    sensor_name,
                    "sensors.tiled_camera.body_name",
                )?)
            } else {
                mc.link
            }
        } else if let Some(bname) = &cfg.body_name {
            Some(resolve_sensor_body(
                model,
                bname,
                sensor_name,
                "sensors.tiled_camera.body_name",
            )?)
        } else {
            Some(0)
        };
        let mount = build_ray_mount(model, mount_link, device)?;
        let update_period_steps = period_steps(resolved.update_period, control_dt);
        let exclude_body = mount_link
            .map(|idx| i32::try_from(idx + 1).map_err(Error::from))
            .transpose()?;
        let robot_max_body = model.links.len();
        Self::build(
            resolved,
            rc,
            mount,
            robot_max_body,
            update_period_steps,
            exclude_body,
            device,
        )
    }

    fn build(
        cfg: TiledCameraCfg,
        rc: Arc<RenderContext>,
        mount: RayMount,
        robot_max_body: usize,
        update_period_steps: u64,
        exclude_body: Option<i32>,
        device: &Device,
    ) -> Result<Self> {
        cfg.validate()?;
        let base_dev = device.clone().without_autodiff();
        let pattern = compile_pattern(
            &RayPatternCfg::PinholeCamera(cfg.pattern.clone()),
            &base_dev,
        )?;
        let offset_pos =
            Tensor::from_data(TensorData::new(cfg.offset.pos.to_vec(), [1, 3]), &base_dev);
        let eff_quat = normalize_quat_arr(quat_mul_arr(
            normalize_quat_arr(cfg.offset.rot),
            convention_to_opengl_quat(cfg.offset.convention),
        ));
        let offset_quat = Tensor::from_data(TensorData::new(eff_quat.to_vec(), [1, 4]), &base_dev);
        let cached_bodyexclude = make_bodyexclude(cfg.exclude_self_body, exclude_body, &base_dev);
        let cached_exclude_id = cached_bodyexclude.as_ref().and(exclude_body);
        let (albedo_lut, semantic_lut, instance_lut, sun_dir, sky_color) =
            build_shading_luts(&rc, robot_max_body, &cfg.shading, &base_dev);
        Ok(Self {
            cfg,
            rc,
            pattern,
            offset_pos,
            offset_quat,
            mount,
            update_period_steps,
            base_dev,
            cached_exclude_id,
            cached_bodyexclude,
            albedo_lut,
            semantic_lut,
            instance_lut,
            sun_dir,
            sky_color,
        })
    }

    #[must_use]
    pub fn image_shape(&self) -> [usize; 2] {
        self.pattern.shape
    }

    #[must_use]
    pub fn exclude_body(&self) -> Option<i32> {
        self.cached_exclude_id
    }

    #[must_use]
    pub fn cfg(&self) -> &TiledCameraCfg {
        &self.cfg
    }

    /// Renders all requested modalities in a single batched Metal/Burn ray-cast dispatch.
    pub fn render_at_pose(
        &self,
        body_pos_w: &Tensor<2>,
        body_quat_w: &Tensor<2>,
        pose: Option<&RayPose>,
    ) -> Result<TiledCameraData> {
        let n = validate_pose_inputs(body_pos_w, body_quat_w, None, None, "TiledCamera::render")?;
        let out_dev = body_pos_w.device();
        let (pos_w, quat_w, pnt, vec) = compute_world_rays(
            body_pos_w,
            body_quat_w,
            None,
            None,
            &self.offset_pos,
            &self.offset_quat,
            RayAlignment::Base,
            &self.pattern,
            &self.base_dev,
        )?;

        let want_rgb = self.cfg.data_types.contains(&TiledCameraModality::Rgb);
        let want_plane = self
            .cfg
            .data_types
            .contains(&TiledCameraModality::DistanceToImagePlane);
        let want_cam = self
            .cfg
            .data_types
            .contains(&TiledCameraModality::DistanceToCamera);
        let want_normals = self.cfg.data_types.contains(&TiledCameraModality::Normals);
        let want_sem = self
            .cfg
            .data_types
            .contains(&TiledCameraModality::SemanticSegmentation);
        let want_inst = self
            .cfg
            .data_types
            .contains(&TiledCameraModality::InstanceSegmentation);

        let filter = target_to_filter(
            self.cfg.target,
            self.cfg.max_distance,
            want_rgb || want_normals,
        );
        let raw_pose = pose.map(|p| RayPose {
            xpos: match_device(p.xpos.clone().inner(), &self.base_dev),
            xquat: match_device(p.xquat.clone().inner(), &self.base_dev),
        });
        let out = rays(
            &self.rc,
            raw_pose.as_ref(),
            &pnt,
            &vec,
            &filter,
            self.cached_bodyexclude.as_ref(),
        )
        .map_err(|err| Error::Backend(Box::new(err)))?;

        let [h, w] = self.pattern.shape;
        let r = self.pattern.num_rays;
        let miss = out.dist.clone().lower_elem(0.0);
        let too_close = (self.cfg.min_distance > 0.0).then(|| {
            out.dist
                .clone()
                .lower_elem(self.cfg.min_distance)
                .bool_and(miss.clone().bool_not())
        });
        let raw_cam_dist = out.dist.mask_fill(miss.clone(), 0.0);

        let clip_depth = |raw: Tensor<2>| -> Tensor<4> {
            let mut d = raw;
            if let Some(ref tc) = too_close {
                d = d.mask_fill(tc.clone(), self.cfg.min_distance);
            }
            let d = match self.cfg.depth_clipping_behavior {
                DepthClippingBehavior::Max => d
                    .clamp(0.0, self.cfg.max_distance)
                    .mask_fill(miss.clone(), self.cfg.max_distance),
                DepthClippingBehavior::Zero => d
                    .clamp(0.0, self.cfg.max_distance)
                    .mask_fill(miss.clone(), 0.0),
                DepthClippingBehavior::None => d.mask_fill(miss.clone(), f32::INFINITY),
            };
            match_device(d.reshape([n, h, w, 1]), &out_dev)
        };

        let distance_to_camera = want_cam.then(|| clip_depth(raw_cam_dist.clone()));
        let distance_to_image_plane = if want_plane {
            let cos_z = self.pattern.optical_axis_cos.as_ref().ok_or_else(|| {
                Error::Invalid(
                    "pinhole pattern missing optical_axis_cos for distance_to_image_plane".into(),
                )
            })?;
            Some(clip_depth(raw_cam_dist * cos_z.clone()))
        } else {
            None
        };

        // Flattened LUT index: geomid == -1 -> 0 (background), geomid >= 0 -> geomid + 1.
        let lut_idx = (want_rgb || want_sem || want_inst)
            .then(|| (out.geomid + 1).clamp_min(0).reshape([n * r]));

        let normals_w_base = out.normal.map(|norm_raw| {
            let miss3 = miss.clone().unsqueeze_dim::<3>(2).expand([n, r, 3]);
            norm_raw.mask_fill(miss3, 0.0)
        });

        let rgb = if want_rgb {
            let idx = lut_idx
                .as_ref()
                .ok_or_else(|| Error::Invalid("missing lut_idx for rgb".into()))?;
            let norms = normals_w_base
                .as_ref()
                .ok_or_else(|| Error::Invalid("missing normals for rgb shading".into()))?;
            let albedo = self
                .albedo_lut
                .clone()
                .select(0, idx.clone())
                .reshape([n, r, 3]);
            let ndotl = (norms.clone() * self.sun_dir.clone())
                .sum_dim(2)
                .clamp_min(0.0);
            let hemi = (norms.clone().slice_dim(2, 2..3) * 0.5 + 0.5) * 0.15;
            let ambient = f64::from(self.cfg.shading.ambient);
            let light = ndotl * (1.0 - ambient) + ambient + hemi;
            let shaded = (albedo * light).clamp(0.0, 1.0);
            let miss3 = miss.clone().unsqueeze_dim::<3>(2).expand([n, r, 3]);
            let sky = self.sky_color.clone().expand([n, r, 3]);
            let rgb_flat = shaded.mask_where(miss3, sky);
            Some(match_device(rgb_flat.reshape([n, h, w, 3]), &out_dev))
        } else {
            None
        };

        let normals_w = if want_normals {
            let norms = normals_w_base
                .as_ref()
                .ok_or_else(|| Error::Invalid("missing normals when requested".into()))?;
            Some(match_device(norms.clone().reshape([n, h, w, 3]), &out_dev))
        } else {
            None
        };

        let semantic_segmentation = if want_sem {
            let idx = lut_idx
                .as_ref()
                .ok_or_else(|| Error::Invalid("missing lut_idx for semantic".into()))?;
            Some(match_device_int(
                self.semantic_lut
                    .clone()
                    .select(0, idx.clone())
                    .reshape([n, h, w, 1]),
                &out_dev,
            ))
        } else {
            None
        };

        let instance_segmentation = if want_inst {
            let idx = lut_idx
                .as_ref()
                .ok_or_else(|| Error::Invalid("missing lut_idx for instance".into()))?;
            Some(match_device_int(
                self.instance_lut
                    .clone()
                    .select(0, idx.clone())
                    .reshape([n, h, w, 1]),
                &out_dev,
            ))
        } else {
            None
        };

        Ok(TiledCameraData {
            pos_w: match_device(pos_w, &out_dev),
            quat_w: match_device(quat_w, &out_dev),
            image_shape: [h, w],
            rgb,
            distance_to_image_plane,
            distance_to_camera,
            normals_w,
            semantic_segmentation,
            instance_segmentation,
        })
    }
}

impl Sensor for TiledCamera {
    fn kind_name(&self) -> &'static str {
        "tiled_camera"
    }

    fn clone_box(&self) -> Box<dyn Sensor> {
        Box::new(self.clone())
    }

    fn max_qpos_idx(&self) -> Option<usize> {
        self.mount.max_qpos_idx()
    }

    fn needs_dynamic_ray_pose(&self) -> bool {
        self.cfg.target.includes_robot()
    }

    fn reset(&self, ctx: &SensorStepCtx<'_>) -> Result<(SensorData, SensorState)> {
        let (pos_w, quat_w) = eval_ray_mount(&self.mount, ctx.qpos, ctx.device);
        let reading = self.render_at_pose(&pos_w, &quat_w, ctx.ray_pose)?;
        Ok((
            SensorData::tiled_camera(reading),
            SensorState::tiled_camera(TiledCameraState { step: 0 }),
        ))
    }

    fn update(
        &self,
        prev_data: Option<&SensorData>,
        prev_state: Option<&SensorState>,
        ctx: &SensorStepCtx<'_>,
    ) -> Result<(SensorData, SensorState)> {
        let prev_cam_data = prev_data.and_then(SensorData::as_tiled_camera);
        let prev_cam_state = prev_state.and_then(SensorState::as_tiled_camera);
        let next_step = prev_cam_state.map_or(0, |s| s.step).saturating_add(1);
        let should_render = self.update_period_steps <= 1
            || next_step.is_multiple_of(self.update_period_steps)
            || prev_cam_data.is_none();
        let reading = if should_render {
            let (pos_w, quat_w) = eval_ray_mount(&self.mount, ctx.qpos, ctx.device);
            self.render_at_pose(&pos_w, &quat_w, ctx.ray_pose)?
        } else {
            prev_cam_data
                .cloned()
                .ok_or_else(|| Error::Invalid("missing previous tiled_camera reading".into()))?
        };
        Ok((
            SensorData::tiled_camera(reading),
            SensorState::tiled_camera(TiledCameraState { step: next_step }),
        ))
    }

    fn refresh_in_place(
        &self,
        data: &mut Option<SensorData>,
        _state: &mut SensorState,
        _prev_state: Option<&SensorState>,
        qpos_mutated: bool,
        ctx: &SensorStepCtx<'_>,
    ) -> Result<()> {
        if !qpos_mutated {
            return Ok(());
        }
        let (pos_w, quat_w) = eval_ray_mount(&self.mount, ctx.qpos, ctx.device);
        let reading = self.render_at_pose(&pos_w, &quat_w, ctx.ray_pose)?;
        *data = Some(SensorData::tiled_camera(reading));
        Ok(())
    }

    fn meta(&self) -> SensorMeta {
        SensorMeta::TiledCamera(TiledCameraMeta {
            image_shape: self.image_shape(),
            has_rgb: self.cfg.data_types.contains(&TiledCameraModality::Rgb),
            has_image_plane_depth: self
                .cfg
                .data_types
                .contains(&TiledCameraModality::DistanceToImagePlane),
            has_camera_depth: self
                .cfg
                .data_types
                .contains(&TiledCameraModality::DistanceToCamera),
            has_normals: self.cfg.data_types.contains(&TiledCameraModality::Normals),
            has_semantic: self
                .cfg
                .data_types
                .contains(&TiledCameraModality::SemanticSegmentation),
            has_instance: self
                .cfg
                .data_types
                .contains(&TiledCameraModality::InstanceSegmentation),
        })
    }
}
