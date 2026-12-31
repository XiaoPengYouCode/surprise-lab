//! Unified 3D ray-casting sensor (`RayCaster`) supporting both robot-mounted [`Sensor`]
//! lifecycle in [`crate::scene::InteractiveScene`] and standalone `cast(...)` evaluation.

mod camera;
mod camera_cfg;
mod cfg;
mod data;
pub mod patterns;

pub use camera::RayCasterCamera;
pub use camera_cfg::{CameraDataType, DepthClippingBehavior, RayCasterCameraCfg};
pub use cfg::{RayAlignment, RayCasterCfg, RayCasterTarget};
pub use data::{RayCasterCameraData, RayCasterCameraState, RayCasterData, RayCasterState};
pub use patterns::{
    BpearlPatternCfg, CameraConvention, CompiledRayPattern, GridOrdering, GridPatternCfg,
    LidarPatternCfg, PinholeCameraPatternCfg, RayPatternCfg, compile_pattern,
    convention_to_opengl_quat,
};

use crate::assets::Model;
use crate::sensors::common::{
    OffsetCfg, RayMount, build_ray_mount, eval_ray_mount, normalize_quat_arr, period_steps,
    quat_mul_arr, resolve_sensor_body, sample_drift_xy,
};
use crate::sensors::{Sensor, SensorData, SensorMeta, SensorState, SensorStepCtx};
use crate::utils::geometry::{match_device, multiply, rotate, yaw};
use crate::{Error, Result};
use burn::tensor::{Device, Int, Tensor, TensorData};
use std::sync::Arc;
use surprise_engine::{RayFilter, RayPose, RenderContext, rays, transform_rays};

pub(super) fn target_to_filter(
    target: RayCasterTarget,
    max_dist: f32,
    compute_normal: bool,
) -> RayFilter {
    let geomgroup = match target {
        RayCasterTarget::TerrainAndStatic => Some([true, true, false, false, false, false]),
        RayCasterTarget::All => None,
        RayCasterTarget::StaticOnly => Some([false, true, false, false, false, false]),
        RayCasterTarget::Groups(groups) => Some(groups),
    };
    RayFilter {
        geomgroup,
        flg_static: true,
        max_dist,
        compute_normal,
    }
}

pub(super) fn validate_pose_inputs(
    body_pos_w: &Tensor<2>,
    body_quat_w: &Tensor<2>,
    drift_w: Option<&Tensor<2>>,
    rot_offset_w: Option<&Tensor<2>>,
    context: &'static str,
) -> Result<usize> {
    let [np, p3] = body_pos_w.dims();
    let [nq, q4] = body_quat_w.dims();
    if np == 0 || p3 != 3 || nq != np || q4 != 4 {
        return Err(Error::ShapeMismatch {
            context,
            expected: "[N>0, 3] and [N>0, 4]".into(),
            actual: format!("pos={:?}, quat={:?}", body_pos_w.dims(), body_quat_w.dims()),
        });
    }
    if let Some(d) = drift_w
        && d.dims() != [np, 3]
    {
        return Err(Error::ShapeMismatch {
            context,
            expected: format!("[{np}, 3]"),
            actual: format!("drift={:?}", d.dims()),
        });
    }
    if let Some(r) = rot_offset_w
        && r.dims() != [np, 4]
    {
        return Err(Error::ShapeMismatch {
            context,
            expected: format!("[{np}, 4]"),
            actual: format!("rot_offset={:?}", r.dims()),
        });
    }
    Ok(np)
}

pub(super) fn make_bodyexclude(
    exclude_self_body: bool,
    exclude_body: Option<i32>,
    device: &Device,
) -> Option<Tensor<1, Int>> {
    if !exclude_self_body {
        return None;
    }
    let body = exclude_body?;
    if body < 0 {
        return None;
    }
    Some(Tensor::<1, Int>::from_data(
        TensorData::new(vec![body], [1]),
        device,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_world_rays(
    body_pos_w: &Tensor<2>,
    body_quat_w: &Tensor<2>,
    drift_w: Option<&Tensor<2>>,
    rot_offset_w: Option<&Tensor<2>>,
    offset_pos: &Tensor<2>,
    offset_quat: &Tensor<2>,
    alignment: RayAlignment,
    pattern: &CompiledRayPattern,
    base_dev: &Device,
) -> Result<(Tensor<2>, Tensor<2>, Tensor<3>, Tensor<3>)> {
    let [n, _] = body_pos_w.dims();
    let bpos = match_device(body_pos_w.clone().inner(), base_dev);
    let bquat_raw = match_device(body_quat_w.clone().inner(), base_dev);
    let bquat = bquat_raw.clone() / bquat_raw.square().sum_dim(1).clamp_min(1e-40).sqrt();
    let mut pos_w = bpos + rotate(&bquat, offset_pos);
    if let Some(drift) = drift_w {
        pos_w = pos_w + match_device(drift.clone().inner(), base_dev);
    }
    let local_quat = match rot_offset_w {
        Some(rot) => {
            let rq_raw = match_device(rot.clone().inner(), base_dev);
            let rq = rq_raw.clone() / rq_raw.square().sum_dim(1).clamp_min(1e-40).sqrt();
            multiply(&rq, offset_quat)
        }
        None => offset_quat.clone(),
    };
    let quat_w = match alignment {
        RayAlignment::Base => multiply(&bquat, &local_quat),
        RayAlignment::Yaw => multiply(&yaw(&bquat), &local_quat),
        RayAlignment::World => {
            if local_quat.dims()[0] == 1 {
                local_quat.repeat_dim(0, n)
            } else {
                local_quat
            }
        }
    };
    let (pnt, vec) = transform_rays(
        &pos_w,
        &quat_w,
        &pattern.ray_starts,
        &pattern.ray_directions,
        pattern.zero_starts,
    )
    .map_err(|err| Error::Backend(Box::new(err)))?;
    Ok((pos_w, quat_w, pnt, vec))
}

/// 3D ray-casting sensor (LiDAR / grid elevation / pinhole ray cast).
#[derive(Clone)]
pub struct RayCaster {
    cfg: RayCasterCfg,
    rc: Arc<RenderContext>,
    pattern: CompiledRayPattern,
    offset_pos: Tensor<2>,
    offset_quat: Tensor<2>,
    mount: RayMount,
    update_period_steps: u64,
    base_dev: Device,
    cached_exclude_id: Option<i32>,
    cached_bodyexclude: Option<Tensor<1, Int>>,
    data: Option<RayCasterData>,
}

impl RayCaster {
    /// Constructs a standalone [`RayCaster`] (world-mounted, updating every step).
    pub fn new(cfg: RayCasterCfg, rc: Arc<RenderContext>, device: &Device) -> Result<Self> {
        Self::build(cfg, rc, RayMount::World, 1, device)
    }

    /// Compiles a robot-mounted [`RayCaster`] against `model` and `control_dt`.
    pub fn compile(
        sensor_name: &str,
        cfg: &RayCasterCfg,
        model: &Model,
        rc: Arc<RenderContext>,
        control_dt: f64,
        device: &Device,
    ) -> Result<Self> {
        cfg.validate()?;
        let mut resolved = cfg.clone();
        let mount_link = if let Some(cam_name) = &cfg.camera_name {
            let mc = model.camera(cam_name).ok_or_else(|| Error::InvalidConfig {
                field: "sensors.ray_caster.camera_name",
                reason: format!(
                    "ray_caster `{sensor_name}` camera `{cam_name}` not found in `{}`",
                    model.id
                ),
            })?;
            if resolved.offset == OffsetCfg::default() {
                let raw_rot = [
                    mc.camera.quat[0] as f32,
                    mc.camera.quat[1] as f32,
                    mc.camera.quat[2] as f32,
                    mc.camera.quat[3] as f32,
                ];
                let rot = if matches!(resolved.pattern, RayPatternCfg::PinholeCamera(_)) {
                    raw_rot
                } else {
                    quat_mul_arr(raw_rot, [0.5, -0.5, 0.5, 0.5])
                };
                resolved.offset = OffsetCfg {
                    pos: [
                        mc.camera.pos[0] as f32,
                        mc.camera.pos[1] as f32,
                        mc.camera.pos[2] as f32,
                    ],
                    rot,
                };
            }
            if let Some(bname) = &cfg.body_name {
                Some(resolve_sensor_body(
                    model,
                    bname,
                    sensor_name,
                    "sensors.ray_caster.body_name",
                )?)
            } else {
                mc.link
            }
        } else if let Some(bname) = &cfg.body_name {
            Some(resolve_sensor_body(
                model,
                bname,
                sensor_name,
                "sensors.ray_caster.body_name",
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
        cfg: RayCasterCfg,
        rc: Arc<RenderContext>,
        mount: RayMount,
        update_period_steps: u64,
        device: &Device,
    ) -> Result<Self> {
        cfg.validate()?;
        let base_dev = device.clone().without_autodiff();
        let pattern = compile_pattern(&cfg.pattern, &base_dev)?;
        let offset_pos =
            Tensor::from_data(TensorData::new(cfg.offset.pos.to_vec(), [1, 3]), &base_dev);
        let offset_quat = Tensor::from_data(
            TensorData::new(normalize_quat_arr(cfg.offset.rot).to_vec(), [1, 4]),
            &base_dev,
        );
        Ok(Self {
            cfg,
            rc,
            pattern,
            offset_pos,
            offset_quat,
            mount,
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
    ) -> Result<&RayCasterData> {
        let next = self.cast_internal(
            body_pos_w,
            body_quat_w,
            pose,
            drift_w,
            self.cached_bodyexclude.as_ref(),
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
    ) -> Result<RayCasterData> {
        if !self.cfg.exclude_self_body || exclude_body.is_none() {
            return self.cast_internal(body_pos_w, body_quat_w, pose, drift_w, None);
        }
        if exclude_body == self.cached_exclude_id {
            return self.cast_internal(
                body_pos_w,
                body_quat_w,
                pose,
                drift_w,
                self.cached_bodyexclude.as_ref(),
            );
        }
        let bodyexclude =
            make_bodyexclude(self.cfg.exclude_self_body, exclude_body, &self.base_dev);
        self.cast_internal(body_pos_w, body_quat_w, pose, drift_w, bodyexclude.as_ref())
    }

    fn cast_internal(
        &self,
        body_pos_w: &Tensor<2>,
        body_quat_w: &Tensor<2>,
        pose: Option<&RayPose>,
        drift_w: Option<&Tensor<2>>,
        bodyexclude: Option<&Tensor<1, Int>>,
    ) -> Result<RayCasterData> {
        let n = validate_pose_inputs(body_pos_w, body_quat_w, drift_w, None, "RayCaster::cast")?;
        let out_dev = body_pos_w.device();
        let (pos_w, quat_w, pnt, vec) = compute_world_rays(
            body_pos_w,
            body_quat_w,
            drift_w,
            None,
            &self.offset_pos,
            &self.offset_quat,
            self.cfg.ray_alignment,
            &self.pattern,
            &self.base_dev,
        )?;
        let filter = target_to_filter(
            self.cfg.target,
            self.cfg.max_distance,
            self.cfg.compute_normals,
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
            bodyexclude,
        )
        .map_err(|err| Error::Backend(Box::new(err)))?;
        let invalid = out.dist.clone().lower_elem(0.0);
        let distances = out.dist.mask_fill(invalid.clone(), self.cfg.max_distance);
        let ray_hits_w = pnt + vec * distances.clone().unsqueeze_dim::<3>(2);
        let r = self.pattern.num_rays;
        let normals_w = if self.cfg.compute_normals {
            let norm_raw = out.normal.ok_or_else(|| {
                Error::Invalid("ray backend omitted normals despite compute_normals=true".into())
            })?;
            let invalid3 = invalid.unsqueeze_dim::<3>(2).expand([n, r, 3]);
            Some(match_device(norm_raw.mask_fill(invalid3, 0.0), &out_dev))
        } else {
            None
        };
        Ok(RayCasterData {
            pos_w: match_device(pos_w, &out_dev),
            quat_w: match_device(quat_w, &out_dev),
            ray_hits_w: match_device(ray_hits_w, &out_dev),
            distances: match_device(distances, &out_dev),
            normals_w,
        })
    }

    #[must_use]
    pub fn data(&self) -> Option<&RayCasterData> {
        self.data.as_ref()
    }

    #[must_use]
    pub fn num_rays(&self) -> usize {
        self.pattern.num_rays
    }

    #[must_use]
    pub fn shape(&self) -> [usize; 2] {
        self.pattern.shape
    }

    #[must_use]
    pub fn cfg(&self) -> &RayCasterCfg {
        &self.cfg
    }
}

impl Sensor for RayCaster {
    fn kind_name(&self) -> &'static str {
        "ray_caster"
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
        let drift = sample_drift_xy(n, self.cfg.drift_range, ctx.noisy, ctx.key, ctx.device)?;
        let (pos_w, quat_w) = eval_ray_mount(&self.mount, ctx.qpos, ctx.device);
        let reading = self.cast_internal(
            &pos_w,
            &quat_w,
            ctx.ray_pose,
            Some(&drift),
            self.cached_bodyexclude.as_ref(),
        )?;
        Ok((
            SensorData::ray_caster(reading),
            SensorState::ray_caster(RayCasterState { drift, step: 0 }),
        ))
    }

    fn update(
        &self,
        prev_data: Option<&SensorData>,
        prev_state: Option<&SensorState>,
        ctx: &SensorStepCtx<'_>,
    ) -> Result<(SensorData, SensorState)> {
        let prev_rc_data = prev_data.and_then(SensorData::as_ray_caster);
        let prev_rc_state = prev_state.and_then(SensorState::as_ray_caster);
        let next_step = prev_rc_state.map_or(0, |s| s.step).saturating_add(1);
        let should_cast = self.update_period_steps <= 1
            || next_step.is_multiple_of(self.update_period_steps)
            || prev_rc_data.is_none();
        let drift = prev_rc_state.map(|s| &s.drift);
        let reading = if should_cast {
            let (pos_w, quat_w) = eval_ray_mount(&self.mount, ctx.qpos, ctx.device);
            self.cast_internal(
                &pos_w,
                &quat_w,
                ctx.ray_pose,
                drift,
                self.cached_bodyexclude.as_ref(),
            )?
        } else {
            prev_rc_data
                .cloned()
                .ok_or_else(|| Error::Invalid("missing previous ray_caster reading".into()))?
        };
        let next_drift = drift
            .cloned()
            .unwrap_or_else(|| Tensor::zeros([ctx.qpos.dims()[0], 3], ctx.device));
        Ok((
            SensorData::ray_caster(reading),
            SensorState::ray_caster(RayCasterState {
                drift: next_drift,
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
        let drift = state.as_ray_caster().map(|s| &s.drift);
        let (pos_w, quat_w) = eval_ray_mount(&self.mount, ctx.qpos, ctx.device);
        let reading = self.cast_internal(
            &pos_w,
            &quat_w,
            ctx.ray_pose,
            drift,
            self.cached_bodyexclude.as_ref(),
        )?;
        *data = Some(SensorData::ray_caster(reading));
        Ok(())
    }

    fn meta(&self) -> SensorMeta {
        SensorMeta::RayCaster {
            num_rays: self.num_rays(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::build_scene_render_context;
    use crate::sensors::common::OffsetCfg;
    use crate::sensors::ray_caster::patterns::{GridOrdering, GridPatternCfg};
    use crate::terrains::TerrainCfg;

    #[test]
    fn box_stairs_render_context_raycasts_top_and_vertical_riser() -> Result<()> {
        let dev = Device::flex();
        let terrain = TerrainCfg::stairs_locomotion()
            .generate()?
            .ok_or_else(|| Error::Invalid("expected stairs terrain".into()))?;
        let rc = Arc::new(build_scene_render_context(Some(&terrain), &[], &[], &dev)?);

        let sp_down = terrain.spawns[7 * 10 + 4];
        let caster_down = RayCaster::new(
            RayCasterCfg {
                body_name: None,
                camera_name: None,
                offset: OffsetCfg::default(),
                ray_alignment: RayAlignment::World,
                pattern: RayPatternCfg::Grid(GridPatternCfg {
                    resolution: 1.0,
                    size: [0.01, 0.01],
                    direction: [0.0, 0.0, -1.0],
                    ordering: GridOrdering::Xy,
                }),
                max_distance: 10.0,
                drift_range: [0.0; 2],
                update_period: 0.0,
                exclude_self_body: false,
                compute_normals: true,
                target: RayCasterTarget::TerrainAndStatic,
            },
            Arc::clone(&rc),
            &dev,
        )?;
        let pos_down = Tensor::from_data(
            TensorData::new(vec![sp_down[0] as f32, sp_down[1] as f32, 3.0], [1, 3]),
            &dev,
        );
        let quat_id = Tensor::from_data(TensorData::new(vec![1.0f32, 0.0, 0.0, 0.0], [1, 4]), &dev);
        let hit_down = caster_down.cast(&pos_down, &quat_id, None, None, None)?;
        let d_down: Vec<f32> = hit_down.distances.into_data().try_to_vec::<f32>().unwrap();
        let n_down: Vec<f32> = hit_down
            .normals_w
            .expect("normals")
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let expected_d = 3.0 - (7.0 * 0.18) as f32;
        assert!(
            (d_down[0] - expected_d).abs() < 1e-4,
            "downward dist mismatch: got={}, exp={expected_d}",
            d_down[0]
        );
        assert!(
            (n_down[2] - 1.0).abs() < 1e-4,
            "expected +Z normal, got {n_down:?}"
        );

        let caster_horiz = RayCaster::new(
            RayCasterCfg {
                body_name: None,
                camera_name: None,
                offset: OffsetCfg::default(),
                ray_alignment: RayAlignment::World,
                pattern: RayPatternCfg::Grid(GridPatternCfg {
                    resolution: 0.01,
                    size: [0.02, 0.02],
                    direction: [-1.0, 0.0, 0.0],
                    ordering: GridOrdering::Xy,
                }),
                max_distance: 10.0,
                drift_range: [0.0; 2],
                update_period: 0.0,
                exclude_self_body: false,
                compute_normals: true,
                target: RayCasterTarget::TerrainAndStatic,
            },
            rc,
            &dev,
        )?;
        let pos_horiz = Tensor::from_data(
            TensorData::new(
                vec![
                    (sp_down[0] + 1.28) as f32,
                    sp_down[1] as f32,
                    (6.5 * 0.18) as f32,
                ],
                [1, 3],
            ),
            &dev,
        );
        let hit_horiz = caster_horiz.cast(&pos_horiz, &quat_id, None, None, None)?;
        let d_horiz: Vec<f32> = hit_horiz.distances.into_data().try_to_vec::<f32>().unwrap();
        let n_horiz: Vec<f32> = hit_horiz
            .normals_w
            .expect("normals")
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(
            (d_horiz[4] - 0.20).abs() < 1e-4,
            "riser dist mismatch: got={}, exp=0.20",
            d_horiz[4]
        );
        assert!(
            (n_horiz[4 * 3] - 1.0).abs() < 1e-4 && n_horiz[4 * 3 + 2].abs() < 1e-4,
            "expected +X vertical riser normal, got {:?}",
            &n_horiz[4 * 3..4 * 3 + 3]
        );
        Ok(())
    }

    #[test]
    fn hybrid_terrain_raycast_hits_both_heightfield_and_box_tiles() -> Result<()> {
        use crate::terrains::{
            MeshBoxTerrainCfg, SubTerrainCfg, SubTerrainEntry, TerrainCfg, TerrainGeneratorCfg,
        };

        let dev = Device::flex();
        let cfg = TerrainCfg::Generator(TerrainGeneratorCfg {
            seed: 9,
            num_rows: 1,
            num_cols: 2,
            tile_size: [6.0, 6.0],
            horizontal_scale: 0.1,
            border_width: 1.0,
            curriculum: false,
            difficulty_range: [0.0, 1.0],
            difficulty_jitter: false,
            sampler_resolution: Some(0.05),
            sub_terrains: vec![
                SubTerrainEntry {
                    name: "slope".into(),
                    proportion: 0.5,
                    cfg: SubTerrainCfg::PyramidSloped {
                        slope_range: [0.2, 0.2],
                        platform_width: 2.0,
                        inverted: false,
                        border_width: 0.2,
                    },
                },
                SubTerrainEntry {
                    name: "box_tile".into(),
                    proportion: 0.5,
                    cfg: SubTerrainCfg::MeshBox(MeshBoxTerrainCfg {
                        box_height_range: [0.40, 0.40],
                        platform_width: 2.0,
                        double_box: false,
                    }),
                },
            ],
        });
        let terrain = cfg.generate()?.expect("hybrid terrain");
        let rc = Arc::new(build_scene_render_context(Some(&terrain), &[], &[], &dev)?);
        let caster = RayCaster::new(
            RayCasterCfg {
                body_name: None,
                camera_name: None,
                offset: OffsetCfg::default(),
                ray_alignment: RayAlignment::World,
                pattern: RayPatternCfg::Grid(GridPatternCfg {
                    resolution: 0.01,
                    size: [0.02, 0.02],
                    direction: [0.0, 0.0, -1.0],
                    ordering: GridOrdering::Xy,
                }),
                max_distance: 10.0,
                drift_range: [0.0; 2],
                update_period: 0.0,
                exclude_self_body: false,
                compute_normals: false,
                target: RayCasterTarget::TerrainAndStatic,
            },
            rc,
            &dev,
        )?;

        let sp_hf = terrain.spawns[0];
        let sp_box = terrain.spawns[1];
        let pos = Tensor::from_data(
            TensorData::new(
                vec![
                    sp_hf[0] as f32,
                    sp_hf[1] as f32,
                    3.0,
                    sp_box[0] as f32,
                    sp_box[1] as f32,
                    3.0,
                ],
                [2, 3],
            ),
            &dev,
        );
        let quat = Tensor::from_data(
            TensorData::new(vec![1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [2, 4]),
            &dev,
        );
        let hits = caster.cast(&pos, &quat, None, None, None)?;
        let dists: Vec<f32> = hits.distances.into_data().try_to_vec::<f32>().unwrap();
        let z_hit_hf = 3.0 - f64::from(dists[4]);
        let z_hit_box = 3.0 - f64::from(dists[9 + 4]);
        assert!(
            (z_hit_hf - sp_hf[2]).abs() < 1e-2,
            "HF raycast z={z_hit_hf} != expected {}",
            sp_hf[2]
        );
        assert!(
            (z_hit_box - 0.40).abs() < 1e-4,
            "Box raycast z={z_hit_box} != expected 0.40"
        );
        Ok(())
    }
}
