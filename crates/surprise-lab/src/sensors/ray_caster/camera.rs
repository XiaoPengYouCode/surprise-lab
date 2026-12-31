//! Unified pinhole depth/normal ray-casting camera (`RayCasterCamera`) supporting both
//! robot-mounted [`Sensor`] lifecycle in [`crate::scene::InteractiveScene`] and standalone
//! `cast(...)` evaluation.

use crate::assets::Model;
use crate::sensors::common::{
    CameraOffsetCfg, DelayQueue, RayMount, build_ray_mount, eval_ray_mount, normalize_quat_arr,
    period_steps, quat_mul_arr, resolve_sensor_body, sample_drift_xy, sample_rot_offset_quat,
};
use crate::sensors::ray_caster::camera_cfg::{
    CameraDataType, DepthClippingBehavior, RayCasterCameraCfg,
};
use crate::sensors::ray_caster::cfg::RayAlignment;
use crate::sensors::ray_caster::cfg::RayCasterTarget;
use crate::sensors::ray_caster::data::{RayCasterCameraData, RayCasterCameraState};
use crate::sensors::ray_caster::patterns::{
    CameraConvention, CompiledRayPattern, PinholeCameraPatternCfg, RayPatternCfg, compile_pattern,
    convention_to_opengl_quat,
};
use crate::sensors::ray_caster::{
    compute_world_rays, make_bodyexclude, target_to_filter, validate_pose_inputs,
};
use crate::sensors::{
    RayCasterCameraMeta, Sensor, SensorData, SensorMeta, SensorState, SensorStepCtx,
};
use crate::utils::geometry::match_device;
use crate::{Error, Result};
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use std::sync::Arc;
use surprise_engine::{RayPose, RenderContext, rays};
use surprise_kernel::random::{Key, Keys};

fn apply_clipping(
    dist: Tensor<2>,
    invalid: &Tensor<2, Bool>,
    max_distance: f32,
    behavior: DepthClippingBehavior,
) -> Tensor<2> {
    match behavior {
        DepthClippingBehavior::Max => dist.mask_fill(invalid.clone(), max_distance),
        DepthClippingBehavior::Zero => dist.mask_fill(invalid.clone(), 0.0),
        DepthClippingBehavior::None => dist.mask_fill(invalid.clone(), f32::INFINITY),
    }
}

fn finalize_depth(
    raw: Tensor<2>,
    miss: &Tensor<2, Bool>,
    too_close: Option<&Tensor<2, Bool>>,
    noise: Option<&Tensor<2>>,
    dropout: Option<&Tensor<2, Bool>>,
    max_distance: f32,
    behavior: DepthClippingBehavior,
) -> Tensor<2> {
    let noisy = match noise {
        Some(eps) => {
            let d = raw + eps.clone();
            match behavior {
                DepthClippingBehavior::None => d.clamp_min(0.0),
                DepthClippingBehavior::Max | DepthClippingBehavior::Zero => {
                    d.clamp(0.0, max_distance)
                }
            }
        }
        None => raw,
    };
    let clipped = apply_clipping(noisy, miss, max_distance, behavior);
    let near_masked = match too_close {
        Some(mask) => clipped.mask_fill(mask.clone(), 0.0),
        None => clipped,
    };
    match dropout {
        Some(mask) => near_masked.mask_fill(mask.clone(), 0.0),
        None => near_masked,
    }
}

/// Pinhole depth and surface-normal ray-casting camera sensor.
#[derive(Clone)]
pub struct RayCasterCamera {
    cfg: RayCasterCameraCfg,
    rc: Arc<RenderContext>,
    pattern: CompiledRayPattern,
    offset_pos: Tensor<2>,
    offset_quat: Tensor<2>,
    mount: RayMount,
    has_rot_noise: bool,
    delay_steps: usize,
    update_period_steps: u64,
    base_dev: Device,
    cached_exclude_id: Option<i32>,
    cached_bodyexclude: Option<Tensor<1, Int>>,
    data: Option<RayCasterCameraData>,
}

impl RayCasterCamera {
    /// Constructs a standalone [`RayCasterCamera`] (world-mounted, updating every step).
    pub fn new(cfg: RayCasterCameraCfg, rc: Arc<RenderContext>, device: &Device) -> Result<Self> {
        Self::build(cfg, rc, RayMount::World, 1, device)
    }

    /// Compiles a robot-mounted [`RayCasterCamera`] against `model` and `control_dt`.
    pub fn compile(
        sensor_name: &str,
        cfg: &RayCasterCameraCfg,
        model: &Model,
        rc: Arc<RenderContext>,
        control_dt: f64,
        device: &Device,
    ) -> Result<Self> {
        cfg.validate()?;
        let mut resolved = cfg.clone();
        let mount_link = if let Some(cam_name) = &cfg.camera_name {
            let mc = model.camera(cam_name).ok_or_else(|| Error::InvalidConfig {
                field: "sensors.ray_caster_camera.camera_name",
                reason: format!(
                    "ray_caster_camera `{sensor_name}` camera `{cam_name}` not found in `{}`",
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
                    "sensors.ray_caster_camera.body_name",
                )?)
            } else {
                mc.link
            }
        } else if let Some(bname) = &cfg.body_name {
            Some(resolve_sensor_body(
                model,
                bname,
                sensor_name,
                "sensors.ray_caster_camera.body_name",
            )?)
        } else {
            Some(0)
        };
        let mount = build_ray_mount(model, mount_link, device)?;
        let update_period_steps = period_steps(resolved.update_period, control_dt);
        let exclude_body = mount_link
            .map(|idx| i32::try_from(idx + 1).map_err(Error::from))
            .transpose()?;
        Ok(
            Self::build(resolved, rc, mount, update_period_steps, device)?
                .with_exclude_body(exclude_body),
        )
    }

    fn build(
        cfg: RayCasterCameraCfg,
        rc: Arc<RenderContext>,
        mount: RayMount,
        update_period_steps: u64,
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
        let has_rot_noise = cfg.rot_noise_deg.iter().any(|&v| v > 0.0);
        let delay_steps = cfg.delay_steps as usize;
        Ok(Self {
            cfg,
            rc,
            pattern,
            offset_pos,
            offset_quat,
            mount,
            has_rot_noise,
            delay_steps,
            update_period_steps,
            base_dev,
            cached_exclude_id: None,
            cached_bodyexclude: None,
            data: None,
        })
    }

    #[must_use]
    pub fn with_exclude_body(mut self, exclude_body: Option<i32>) -> Self {
        self.cached_bodyexclude =
            make_bodyexclude(self.cfg.exclude_self_body, exclude_body, &self.base_dev);
        self.cached_exclude_id = self.cached_bodyexclude.as_ref().and(exclude_body);
        self
    }

    #[must_use]
    pub fn exclude_body(&self) -> Option<i32> {
        self.cached_exclude_id
    }

    pub fn update_at_pose(
        &mut self,
        body_pos_w: &Tensor<2>,
        body_quat_w: &Tensor<2>,
        pose: Option<&RayPose>,
        drift_w: Option<&Tensor<2>>,
    ) -> Result<&RayCasterCameraData> {
        let next = self.cast_internal(
            body_pos_w,
            body_quat_w,
            pose,
            drift_w,
            None,
            self.cached_bodyexclude.as_ref(),
            None,
        )?;
        Ok(self.data.insert(next))
    }

    pub fn cast(
        &self,
        body_pos_w: &Tensor<2>,
        body_quat_w: &Tensor<2>,
        pose: Option<&RayPose>,
        drift_w: Option<&Tensor<2>>,
        exclude_body: Option<i32>,
    ) -> Result<RayCasterCameraData> {
        if !self.cfg.exclude_self_body || exclude_body.is_none() {
            return self.cast_internal(body_pos_w, body_quat_w, pose, drift_w, None, None, None);
        }
        if exclude_body == self.cached_exclude_id {
            return self.cast_internal(
                body_pos_w,
                body_quat_w,
                pose,
                drift_w,
                None,
                self.cached_bodyexclude.as_ref(),
                None,
            );
        }
        let bodyexclude =
            make_bodyexclude(self.cfg.exclude_self_body, exclude_body, &self.base_dev);
        self.cast_internal(
            body_pos_w,
            body_quat_w,
            pose,
            drift_w,
            None,
            bodyexclude.as_ref(),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn cast_internal(
        &self,
        body_pos_w: &Tensor<2>,
        body_quat_w: &Tensor<2>,
        pose: Option<&RayPose>,
        drift_w: Option<&Tensor<2>>,
        rot_offset_w: Option<&Tensor<2>>,
        bodyexclude: Option<&Tensor<1, Int>>,
        noise_key: Option<Key>,
    ) -> Result<RayCasterCameraData> {
        let n = validate_pose_inputs(
            body_pos_w,
            body_quat_w,
            drift_w,
            rot_offset_w,
            "RayCasterCamera::cast",
        )?;
        let out_dev = body_pos_w.device();
        let (pos_w, quat_w, pnt, vec) = compute_world_rays(
            body_pos_w,
            body_quat_w,
            drift_w,
            rot_offset_w,
            &self.offset_pos,
            &self.offset_quat,
            RayAlignment::Base,
            &self.pattern,
            &self.base_dev,
        )?;
        let want_plane = self
            .cfg
            .data_types
            .contains(&CameraDataType::DistanceToImagePlane);
        let want_cam = self
            .cfg
            .data_types
            .contains(&CameraDataType::DistanceToCamera);
        let want_normals = self.cfg.data_types.contains(&CameraDataType::Normals);
        let filter = target_to_filter(self.cfg.target, self.cfg.max_distance, want_normals);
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
            bodyexclude,
        )
        .map_err(|err| Error::Backend(Box::new(err)))?;
        let miss = out.dist.clone().lower_elem(0.0);
        let too_close = (self.cfg.min_distance > 0.0).then(|| {
            out.dist
                .clone()
                .lower_elem(self.cfg.min_distance)
                .bool_and(miss.clone().bool_not())
        });
        let hit_dist = out
            .dist
            .clone()
            .mask_fill(miss.clone(), self.cfg.max_distance);
        let ray_hits_w = pnt + vec * hit_dist.unsqueeze_dim::<3>(2);
        let raw_cam_dist = out.dist.mask_fill(miss.clone(), 0.0);
        let [h, w] = self.pattern.shape;
        let r = self.pattern.num_rays;

        let noise = if let Some(k) = noise_key
            && self.cfg.depth_noise > 0.0
            && (want_cam || want_plane)
        {
            let keys = Keys::root(k.child(0), &self.base_dev).split(n)?;
            Some(keys.normal(r)? * f64::from(self.cfg.depth_noise))
        } else {
            None
        };
        let dropout = if let Some(k) = noise_key
            && self.cfg.dropout_prob > 0.0
            && (want_cam || want_plane)
        {
            let keys = Keys::root(k.child(1), &self.base_dev).split(n)?;
            Some(keys.uniform(r)?.lower_elem(self.cfg.dropout_prob))
        } else {
            None
        };

        let distance_to_camera = if want_cam {
            let clipped = finalize_depth(
                raw_cam_dist.clone(),
                &miss,
                too_close.as_ref(),
                noise.as_ref(),
                dropout.as_ref(),
                self.cfg.max_distance,
                self.cfg.depth_clipping_behavior,
            );
            Some(match_device(clipped.reshape([n, h, w]), &out_dev))
        } else {
            None
        };

        let distance_to_image_plane = if want_plane {
            let cos_z = self.pattern.optical_axis_cos.as_ref().ok_or_else(|| {
                Error::Invalid("pinhole camera pattern missing optical_axis_cos".into())
            })?;
            let raw_plane_dist = raw_cam_dist * cos_z.clone();
            let clipped = finalize_depth(
                raw_plane_dist,
                &miss,
                too_close.as_ref(),
                noise.as_ref(),
                dropout.as_ref(),
                self.cfg.max_distance,
                self.cfg.depth_clipping_behavior,
            );
            Some(match_device(clipped.reshape([n, h, w]), &out_dev))
        } else {
            None
        };

        let normals = if want_normals {
            let norm_raw = out.normal.ok_or_else(|| {
                Error::Invalid("ray backend omitted normals despite CameraDataType::Normals".into())
            })?;
            let invalid = match too_close {
                Some(tc) => miss.bool_or(tc),
                None => miss,
            };
            let invalid3 = invalid.unsqueeze_dim::<3>(2).expand([n, r, 3]);
            let clean = norm_raw.mask_fill(invalid3, 0.0);
            Some(match_device(clean.reshape([n, h, w, 3]), &out_dev))
        } else {
            None
        };

        Ok(RayCasterCameraData {
            pos_w: match_device(pos_w, &out_dev),
            quat_w: match_device(quat_w, &out_dev),
            distance_to_image_plane,
            distance_to_camera,
            normals,
            ray_hits_w: match_device(ray_hits_w, &out_dev),
        })
    }

    #[must_use]
    pub fn data(&self) -> Option<&RayCasterCameraData> {
        self.data.as_ref()
    }

    #[must_use]
    pub fn image_shape(&self) -> [usize; 2] {
        self.pattern.shape
    }

    #[must_use]
    pub fn cfg(&self) -> &RayCasterCameraCfg {
        &self.cfg
    }

    #[must_use]
    pub fn has_depth(&self, use_distance_to_camera: bool) -> bool {
        let dts = &self.cfg.data_types;
        if use_distance_to_camera {
            dts.contains(&CameraDataType::DistanceToCamera)
        } else {
            dts.contains(&CameraDataType::DistanceToImagePlane)
                || dts.contains(&CameraDataType::DistanceToCamera)
        }
    }
}

impl Sensor for RayCasterCamera {
    fn kind_name(&self) -> &'static str {
        "ray_caster_camera"
    }

    fn clone_box(&self) -> Box<dyn Sensor> {
        Box::new(self.clone())
    }

    fn max_qpos_idx(&self) -> Option<usize> {
        self.mount.max_qpos_idx()
    }

    fn needs_dynamic_ray_pose(&self) -> bool {
        matches!(self.cfg.target, RayCasterTarget::All)
            || matches!(self.cfg.target, RayCasterTarget::Groups(g) if g[2])
    }

    fn reset(&self, ctx: &SensorStepCtx<'_>) -> Result<(SensorData, SensorState)> {
        let [n, _] = ctx.qpos.dims();
        let drift = sample_drift_xy(
            n,
            self.cfg.drift_range,
            ctx.noisy,
            ctx.key.child(0),
            ctx.device,
        )?;
        let rot_offset = sample_rot_offset_quat(
            n,
            self.cfg.rot_noise_deg,
            ctx.noisy,
            ctx.key.child(1),
            ctx.device,
        )?;
        let noise_key = ctx.noisy.then(|| ctx.key.child(2));
        let (pos_w, quat_w) = eval_ray_mount(&self.mount, ctx.qpos, ctx.device);
        let reading = self.cast_internal(
            &pos_w,
            &quat_w,
            ctx.ray_pose,
            Some(&drift),
            self.has_rot_noise.then_some(&rot_offset),
            self.cached_bodyexclude.as_ref(),
            noise_key,
        )?;
        let delay_queue = DelayQueue::filled(reading.clone(), self.delay_steps);
        Ok((
            SensorData::ray_caster_camera(reading),
            SensorState::ray_caster_camera(RayCasterCameraState {
                drift,
                rot_offset,
                delay_queue,
                step: 0,
            }),
        ))
    }

    fn update(
        &self,
        prev_data: Option<&SensorData>,
        prev_state: Option<&SensorState>,
        ctx: &SensorStepCtx<'_>,
    ) -> Result<(SensorData, SensorState)> {
        let prev_cam_data = prev_data.and_then(SensorData::as_ray_caster_camera);
        let prev_cam_state = prev_state.and_then(SensorState::as_ray_caster_camera);
        let next_step = prev_cam_state.map_or(0, |s| s.step).saturating_add(1);
        let should_cast = self.update_period_steps <= 1
            || next_step.is_multiple_of(self.update_period_steps)
            || prev_cam_data.is_none();
        let drift = prev_cam_state.map(|s| &s.drift);
        let rot_offset = self
            .has_rot_noise
            .then(|| prev_cam_state.map(|s| &s.rot_offset))
            .flatten();
        let noise_key = ctx.noisy.then_some(ctx.key);
        let current = if should_cast {
            let (pos_w, quat_w) = eval_ray_mount(&self.mount, ctx.qpos, ctx.device);
            self.cast_internal(
                &pos_w,
                &quat_w,
                ctx.ray_pose,
                drift,
                rot_offset,
                self.cached_bodyexclude.as_ref(),
                noise_key,
            )?
        } else {
            prev_cam_state
                .and_then(|s| s.delay_queue.latest())
                .cloned()
                .or_else(|| prev_cam_data.cloned())
                .ok_or_else(|| {
                    Error::Invalid("missing previous ray_caster_camera reading".into())
                })?
        };
        let (output_reading, delay_queue) = DelayQueue::advance(
            prev_cam_state.map(|s| &s.delay_queue),
            current,
            self.delay_steps,
        );
        let [n, _] = ctx.qpos.dims();
        let next_drift = drift
            .cloned()
            .unwrap_or_else(|| Tensor::zeros([n, 3], ctx.device));
        let next_rot_offset = prev_cam_state
            .map(|s| s.rot_offset.clone())
            .unwrap_or_else(|| {
                Tensor::from_data(
                    TensorData::new(vec![1.0_f32, 0.0, 0.0, 0.0], [1, 4]),
                    ctx.device,
                )
                .repeat_dim(0, n)
            });
        Ok((
            SensorData::ray_caster_camera(output_reading),
            SensorState::ray_caster_camera(RayCasterCameraState {
                drift: next_drift,
                rot_offset: next_rot_offset,
                delay_queue,
                step: next_step,
            }),
        ))
    }

    fn refresh_in_place(
        &self,
        data: &mut Option<SensorData>,
        state: &mut SensorState,
        _prev_state: Option<&SensorState>,
        qpos_mutated: bool,
        ctx: &SensorStepCtx<'_>,
    ) -> Result<()> {
        if !qpos_mutated {
            return Ok(());
        }
        let Some(cam_state) = state.as_ray_caster_camera_mut() else {
            return Ok(());
        };
        let rot_offset = self.has_rot_noise.then_some(&cam_state.rot_offset);
        let noise_key = ctx.noisy.then_some(ctx.key);
        let (pos_w, quat_w) = eval_ray_mount(&self.mount, ctx.qpos, ctx.device);
        let current = self.cast_internal(
            &pos_w,
            &quat_w,
            ctx.ray_pose,
            Some(&cam_state.drift),
            rot_offset,
            self.cached_bodyexclude.as_ref(),
            noise_key,
        )?;
        if let Some(visible) = cam_state
            .delay_queue
            .replace_latest(current, self.delay_steps)
        {
            *data = Some(SensorData::ray_caster_camera(visible));
        }
        Ok(())
    }

    fn meta(&self) -> SensorMeta {
        SensorMeta::RayCasterCamera(RayCasterCameraMeta {
            image_shape: self.image_shape(),
            has_image_plane_depth: self
                .cfg
                .data_types
                .contains(&CameraDataType::DistanceToImagePlane),
            has_camera_depth: self
                .cfg
                .data_types
                .contains(&CameraDataType::DistanceToCamera),
        })
    }
}
