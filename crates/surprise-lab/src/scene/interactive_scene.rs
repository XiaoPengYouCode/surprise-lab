//! Runtime interactive scene (`InteractiveScene`) owning terrain, render context, and sensors.
//!
//! Mirrors Isaac Lab's `InteractiveScene`:
//! - Owns scene-level entities (`terrain`, shared `render_context`, and `sensors: BTreeMap<String, Box<dyn Sensor>>`).
//! - Drives common entity lifecycle (`reset`, `reset_subset`, `splice`, `update`, and differentiable
//!   BPTT kinematic recomputation) through the unified [`Sensor`] trait.
//! - MDP managers (`ObsManager`, `RewardManager`, `TerminationManager`) only consume [`SceneData`]
//!   and never own or manage sensors directly.

use crate::assets::Model;
use crate::scene::{
    ArticulationView, EntitySlice, InteractiveSceneCfg, RigidObjectShape, RigidObjectView,
    SCENE_GROUP_ROBOT, SceneEntitiesState, build_scene_render_context_with_robot,
};
use crate::sensors::{
    ContactSensor, ContactSensorData, ContactSensorMeta, FrameRigidBinding, FrameTransformer,
    FrameTransformerData, Imu, ImuData, ImuSensorMeta, RayCaster, RayCasterCamera,
    RayCasterCameraData, RayCasterCameraMeta, RayCasterData, Sensor, SensorCfg, SensorData,
    SensorMeta, SensorState, SensorStepCtx, TiledCamera, TiledCameraData, TiledCameraMeta,
};
use crate::terrains::{GeneratedTerrain, TerrainSampler};
use crate::utils::BodyPoseKinematics;
use crate::utils::geometry::cat;
use crate::{Error, Result};
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use std::collections::BTreeMap;
use std::sync::Arc;
use surprise_engine::{RayGeom, RayPose, RenderContext};
use surprise_kernel::random::Key;
use surprise_model::GeomType;

/// Per-step snapshot of all sensor outputs in an [`InteractiveScene`].
#[derive(Clone, Default)]
pub struct SceneData {
    pub sensors: BTreeMap<String, SensorData>,
}

impl SceneData {
    /// Returns a copy with all tensors detached from any active autodiff graph.
    #[must_use]
    pub fn detached(&self) -> Self {
        Self {
            sensors: self
                .sensors
                .iter()
                .map(|(name, d)| (name.clone(), d.detached()))
                .collect(),
        }
    }

    /// Splices `reset` sensor data into `self` where `mask` is `true`.
    #[must_use]
    pub fn splice(self, mask: &Tensor<1, Bool>, reset: &Self) -> Self {
        let mask_2d = mask.clone().unsqueeze_dim::<2>(1);
        Self {
            sensors: self
                .sensors
                .into_iter()
                .map(|(name, cur)| {
                    let next = match reset.sensors.get(&name) {
                        Some(r) => cur.splice(mask, &mask_2d, r),
                        None => cur,
                    };
                    (name, next)
                })
                .collect(),
        }
    }

    /// Merges a reset subset `sub` into `self` using row gather indices `gather_idx`.
    #[must_use]
    pub fn merge_subset(self, sub: &Self, gather_idx: &Tensor<1, Int>) -> Self {
        Self {
            sensors: self
                .sensors
                .into_iter()
                .map(|(name, cur)| {
                    let next = match sub.sensors.get(&name) {
                        Some(r) => cur.merge_subset(r, gather_idx),
                        None => cur,
                    };
                    (name, next)
                })
                .collect(),
        }
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<&SensorData> {
        self.sensors.get(name)
    }

    /// Looks up a named contact sensor data payload, or falls back to `"contact_feet"` / first contact sensor.
    #[must_use]
    pub fn contact(&self, name: Option<&str>) -> Option<&ContactSensorData> {
        lookup_typed(&self.sensors, name, "contact_feet", SensorData::as_contact)
    }

    /// Looks up a named frame-transformer data payload, or falls back to `"frame_transformer"` / first.
    #[must_use]
    pub fn frame_transformer(&self, name: Option<&str>) -> Option<&FrameTransformerData> {
        lookup_typed(
            &self.sensors,
            name,
            "frame_transformer",
            SensorData::as_frame_transformer,
        )
    }

    /// Looks up a named IMU data payload, or falls back to `"imu"` / first IMU sensor.
    #[must_use]
    pub fn imu(&self, name: Option<&str>) -> Option<&ImuData> {
        lookup_typed(&self.sensors, name, "imu", SensorData::as_imu)
    }

    /// Looks up a named ray-caster data payload, or falls back to `"ray_caster"` / first ray-caster sensor.
    #[must_use]
    pub fn ray_caster(&self, name: Option<&str>) -> Option<&RayCasterData> {
        lookup_typed(&self.sensors, name, "ray_caster", SensorData::as_ray_caster)
    }

    /// Looks up a named ray-caster camera data payload, or falls back to `"ray_caster_camera"` / first camera.
    #[must_use]
    pub fn ray_caster_camera(&self, name: Option<&str>) -> Option<&RayCasterCameraData> {
        lookup_typed(
            &self.sensors,
            name,
            "ray_caster_camera",
            SensorData::as_ray_caster_camera,
        )
    }

    /// Looks up a named tiled camera data payload, or falls back to `"tiled_camera"` / first.
    #[must_use]
    pub fn tiled_camera(&self, name: Option<&str>) -> Option<&TiledCameraData> {
        lookup_typed(
            &self.sensors,
            name,
            "tiled_camera",
            SensorData::as_tiled_camera,
        )
    }
}

/// Stateful per-world buffers owned by all sensors in an [`InteractiveScene`].
#[derive(Clone, Default)]
pub struct SceneState {
    pub data: SceneData,
    pub sensors: BTreeMap<String, SensorState>,
    num_envs: usize,
}

impl SceneState {
    #[must_use]
    pub fn num_envs(&self) -> usize {
        self.num_envs
    }

    /// Previous world-frame linear velocity `[N, 3]` for a named IMU sensor.
    #[must_use]
    pub fn imu_prev_vel(&self, name: &str) -> Option<&Tensor<2>> {
        self.sensors
            .get(name)
            .and_then(SensorState::as_imu)
            .map(|s| &s.prev_vel)
    }

    /// Returns a copy with all tensors detached from any active autodiff graph.
    #[must_use]
    pub fn detached(&self) -> Self {
        Self {
            data: self.data.detached(),
            sensors: self
                .sensors
                .iter()
                .map(|(k, v)| (k.clone(), v.detached()))
                .collect(),
            num_envs: self.num_envs,
        }
    }
}

/// Compiled runtime interactive scene owning terrain, render context, and all scene sensors.
#[derive(Clone)]
pub struct InteractiveScene {
    cfg: InteractiveSceneCfg,
    generated_terrain: Option<GeneratedTerrain>,
    terrain: Option<TerrainSampler>,
    render_context: Option<Arc<RenderContext>>,
    articulations: BTreeMap<String, ArticulationView>,
    rigid_objects: BTreeMap<String, RigidObjectView>,
    sensors: BTreeMap<String, Box<dyn Sensor>>,
    body_kinematics: Option<BodyPoseKinematics>,
    has_robot_render_geoms: bool,
    total_qpos: usize,
    total_qvel: usize,
    total_bodies: usize,
    control_dt: f64,
    device: Device,
}

impl InteractiveScene {
    /// Compiles an [`InteractiveScene`] against `model`, optional pre-generated terrain, and
    /// `control_dt`.
    pub fn compile(
        cfg: &InteractiveSceneCfg,
        model: &Model,
        terrain: Option<TerrainSampler>,
        generated_terrain: Option<GeneratedTerrain>,
        control_dt: f64,
        device: &Device,
    ) -> Result<Self> {
        cfg.validate()?;
        if !control_dt.is_finite() || control_dt <= 0.0 {
            return Err(Error::InvalidConfig {
                field: "scene.control_dt",
                reason: format!("control_dt must be finite and > 0, got {control_dt}"),
            });
        }

        let active_entity_name = cfg
            .primary_articulation()
            .map_or("robot", |a| a.name.as_str());

        // Assign deterministic DOF/body slices: primary articulation first, then dynamic rigid objects.
        let mut next_body = 1 + model.links.len();
        let mut next_qpos = model.qpos();
        let mut next_qvel = model.qvel();

        let primary_slice = EntitySlice {
            body_range: 1..next_body,
            qpos_range: 0..next_qpos,
            qvel_range: 0..next_qvel,
        };
        let articulations: BTreeMap<String, ArticulationView> = cfg
            .articulations
            .iter()
            .map(|a| {
                (
                    a.name.clone(),
                    ArticulationView::from_model(a, model, primary_slice.clone()),
                )
            })
            .collect();

        let mut rigid_objects = BTreeMap::new();
        let mut dynamic_qpos_starts = Vec::new();
        let mut dynamic_rigid_ray_geoms = Vec::new();
        for obj in &cfg.rigid_objects {
            let slice = if obj.is_static {
                None
            } else {
                let s = EntitySlice {
                    body_range: next_body..(next_body + 1),
                    qpos_range: next_qpos..(next_qpos + 7),
                    qvel_range: next_qvel..(next_qvel + 6),
                };
                dynamic_qpos_starts.push(next_qpos);
                let (kind, size) = match obj.shape {
                    RigidObjectShape::Box { half_extents } => (GeomType::Box, half_extents),
                    RigidObjectShape::Sphere { radius } => (GeomType::Sphere, [radius, 0.0, 0.0]),
                    RigidObjectShape::Cylinder {
                        radius,
                        half_height,
                    } => (GeomType::Cylinder, [radius, half_height, 0.0]),
                };
                dynamic_rigid_ray_geoms.push(RayGeom {
                    kind,
                    body: next_body,
                    pos: [0.0; 3],
                    quat: [1.0, 0.0, 0.0, 0.0],
                    size,
                    rbound: 0.0,
                    group: SCENE_GROUP_ROBOT,
                    dataid: -1,
                });
                next_body += 1;
                next_qpos += 7;
                next_qvel += 6;
                Some(s)
            };
            rigid_objects.insert(obj.name.clone(), RigidObjectView::from_cfg(obj, slice));
        }
        let total_bodies = next_body;
        let total_qpos = next_qpos;
        let total_qvel = next_qvel;

        let needs_rc = cfg.sensors.iter().any(|s| {
            matches!(
                s.cfg,
                SensorCfg::RayCaster(_) | SensorCfg::RayCasterCamera(_) | SensorCfg::TiledCamera(_)
            )
        });
        let any_sensor_needs_dynamic = cfg.sensors.iter().any(|s| match &s.cfg {
            SensorCfg::RayCaster(c) => c.target.includes_robot(),
            SensorCfg::RayCasterCamera(c) => c.target.includes_robot(),
            SensorCfg::TiledCamera(c) => c.target.includes_robot(),
            _ => false,
        });
        let has_dynamic_geoms =
            !model.render_geoms.is_empty() || !dynamic_rigid_ray_geoms.is_empty();
        let has_robot_render_geoms = any_sensor_needs_dynamic && has_dynamic_geoms;
        let render_context = if needs_rc {
            let mut dyn_geoms = Vec::new();
            let robot_meshes = if has_robot_render_geoms {
                dyn_geoms.extend_from_slice(&model.render_geoms);
                dyn_geoms.extend_from_slice(&dynamic_rigid_ray_geoms);
                model.render_meshes.as_slice()
            } else {
                &[][..]
            };
            Some(Arc::new(build_scene_render_context_with_robot(
                generated_terrain.as_ref(),
                &cfg.rigid_objects,
                &dyn_geoms,
                robot_meshes,
                &[],
                device,
            )?))
        } else {
            None
        };
        let body_kinematics = if has_robot_render_geoms {
            Some(BodyPoseKinematics::new(model, dynamic_qpos_starts, device)?)
        } else {
            None
        };

        let rigid_bindings: BTreeMap<String, FrameRigidBinding> = rigid_objects
            .iter()
            .map(|(name, obj)| {
                let binding = match obj.slice() {
                    Some(s) => FrameRigidBinding::Dynamic {
                        qpos_start: s.qpos_range.start,
                    },
                    None => FrameRigidBinding::Static {
                        pos: obj.init_pos(),
                        quat: obj.init_quat(),
                    },
                };
                (name.clone(), binding)
            })
            .collect();

        let mut sensors: BTreeMap<String, Box<dyn Sensor>> = BTreeMap::new();
        for entry in &cfg.sensors {
            let sensor: Box<dyn Sensor> = match &entry.cfg {
                SensorCfg::Contact(contact_cfg) => Box::new(ContactSensor::compile(
                    &entry.name,
                    contact_cfg,
                    model,
                    active_entity_name,
                    device,
                )?),
                SensorCfg::FrameTransformer(ft_cfg) => Box::new(FrameTransformer::compile(
                    &entry.name,
                    ft_cfg,
                    model,
                    &rigid_bindings,
                    device,
                )?),
                SensorCfg::Imu(imu_cfg) => {
                    Box::new(Imu::compile(&entry.name, imu_cfg, model, device)?)
                }
                SensorCfg::RayCaster(rc_cfg) => {
                    let rc = render_context.as_ref().ok_or_else(|| {
                        Error::Invalid("missing scene render context for ray_caster".into())
                    })?;
                    Box::new(RayCaster::compile(
                        &entry.name,
                        rc_cfg,
                        model,
                        Arc::clone(rc),
                        control_dt,
                        device,
                    )?)
                }
                SensorCfg::RayCasterCamera(cam_cfg) => {
                    let rc = render_context.as_ref().ok_or_else(|| {
                        Error::Invalid("missing scene render context for ray_caster_camera".into())
                    })?;
                    Box::new(RayCasterCamera::compile(
                        &entry.name,
                        cam_cfg,
                        model,
                        Arc::clone(rc),
                        control_dt,
                        device,
                    )?)
                }
                SensorCfg::TiledCamera(cam_cfg) => {
                    let rc = render_context.as_ref().ok_or_else(|| {
                        Error::Invalid("missing scene render context for tiled_camera".into())
                    })?;
                    Box::new(TiledCamera::compile(
                        &entry.name,
                        cam_cfg,
                        model,
                        Arc::clone(rc),
                        control_dt,
                        device,
                    )?)
                }
            };
            sensors.insert(entry.name.clone(), sensor);
        }

        Ok(Self {
            cfg: cfg.clone(),
            generated_terrain,
            terrain,
            render_context,
            articulations,
            rigid_objects,
            sensors,
            body_kinematics,
            has_robot_render_geoms,
            total_qpos,
            total_qvel,
            total_bodies,
            control_dt,
            device: device.clone(),
        })
    }

    /// Total generalized position width across primary articulation + dynamic rigid objects.
    #[must_use]
    pub fn total_qpos(&self) -> usize {
        self.total_qpos
    }

    /// Total generalized velocity width across primary articulation + dynamic rigid objects.
    #[must_use]
    pub fn total_qvel(&self) -> usize {
        self.total_qvel
    }

    /// Total engine body count (`1` world + robot links + dynamic rigid objects).
    #[must_use]
    pub fn total_bodies(&self) -> usize {
        self.total_bodies
    }

    /// True if the scene contains at least one dynamic (`is_static == false`) rigid object.
    #[must_use]
    pub fn has_dynamic_rigid_objects(&self) -> bool {
        self.rigid_objects.values().any(|o| !o.is_static())
    }

    /// Computes per-environment origin coordinates `[N, 3]` on `self.device` from `terrain_tiles`
    /// (falling back to `[0, 0, 0]` per world on flat terrain).
    #[must_use]
    pub fn env_origins(&self, num_envs: usize, terrain_tiles: &[usize]) -> Tensor<2> {
        let Some(spawns) = self
            .generated_terrain
            .as_ref()
            .filter(|t| !t.spawns.is_empty())
            .map(|t| &t.spawns)
        else {
            return Tensor::zeros([num_envs, 3], &self.device);
        };
        let mut data = Vec::with_capacity(num_envs * 3);
        for w in 0..num_envs {
            let tile = terrain_tiles.get(w).copied().unwrap_or(0) % spawns.len();
            let s = spawns[tile];
            data.extend_from_slice(&[s[0] as f32, s[1] as f32, s[2] as f32]);
        }
        Tensor::from_data(TensorData::new(data, [num_envs, 3]), &self.device)
    }

    /// Exports a unified Isaac Lab-aligned snapshot of all articulations and dynamic rigid
    /// objects in the scene.
    ///
    /// When `is_relative` is `true` and `env_origins` is `Some`, each entity's root position is
    /// expressed relative to its environment origin.
    pub fn get_state(
        &self,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        env_origins: Option<&Tensor<2>>,
        is_relative: bool,
    ) -> Result<SceneEntitiesState> {
        let [nq_n, nq] = qpos.dims();
        let [nv_n, nv] = qvel.dims();
        if nq_n != nv_n || nq < self.total_qpos || nv < self.total_qvel {
            return Err(Error::ShapeMismatch {
                context: "InteractiveScene::get_state",
                expected: format!(
                    "qpos [N, >={}], qvel [N, >={}]",
                    self.total_qpos, self.total_qvel
                ),
                actual: format!("qpos [{nq_n}, {nq}], qvel [{nv_n}, {nv}]"),
            });
        }
        let mut articulations = BTreeMap::new();
        for (name, art) in &self.articulations {
            articulations.insert(
                name.clone(),
                art.extract_state(qpos, qvel, env_origins, is_relative),
            );
        }
        let mut rigid_objects = BTreeMap::new();
        for (name, obj) in &self.rigid_objects {
            if let Some(st) = obj.extract_state(qpos, qvel, env_origins, is_relative) {
                rigid_objects.insert(name.clone(), st);
            }
        }
        Ok(SceneEntitiesState {
            articulations,
            rigid_objects,
        })
    }

    /// Applies a [`SceneEntitiesState`] snapshot onto `(qpos, qvel)` for all environments
    /// (`env_ids == None`) or a subset (`env_ids == Some(ids)`), matching Isaac Lab's
    /// `InteractiveScene.reset_to(state, env_ids, is_relative)`.
    ///
    /// When `env_ids` is `Some(ids)`, tensors inside `state` may have either `N` rows (full batch,
    /// masked by `ids`) or `ids.len()` rows (subset batch, gathered into `ids`).
    pub fn apply_state(
        &self,
        state: &SceneEntitiesState,
        qpos: Tensor<2>,
        qvel: Tensor<2>,
        env_ids: Option<&[usize]>,
        env_origins: Option<&Tensor<2>>,
        is_relative: bool,
    ) -> Result<(Tensor<2>, Tensor<2>)> {
        let [n, nq] = qpos.dims();
        let [nv_n, nv] = qvel.dims();
        if n != nv_n || nq != self.total_qpos || nv != self.total_qvel {
            return Err(Error::ShapeMismatch {
                context: "InteractiveScene::apply_state",
                expected: format!(
                    "qpos [N, {}], qvel [N, {}]",
                    self.total_qpos, self.total_qvel
                ),
                actual: format!("qpos [{n}, {nq}], qvel [{nv_n}, {nv}]"),
            });
        }
        let dev = qpos.device();

        // Validate `env_ids` up front and detect whether `state` carries K = ids.len() subset rows
        // or full N batch rows.
        let subset_k = match env_ids {
            Some(ids) => {
                for &id in ids {
                    if id >= n {
                        return Err(Error::IndexOutOfRange {
                            context: "InteractiveScene::apply_state env_ids",
                            index: id,
                            len: n,
                        });
                    }
                }
                if ids.is_empty() {
                    return Ok((qpos, qvel));
                }
                let first_rows = state
                    .articulations
                    .values()
                    .next()
                    .map(|s| s.root_pose.dims()[0])
                    .or_else(|| {
                        state
                            .rigid_objects
                            .values()
                            .next()
                            .map(|s| s.root_pose.dims()[0])
                    });
                match first_rows {
                    Some(k) if k == ids.len() && k != n => Some(k),
                    _ => None,
                }
            }
            None => None,
        };
        let target_rows = subset_k.unwrap_or(n);

        // Select base `(q_base, v_base)` and `origins_eff` matching `target_rows`.
        let (q_base, v_base, origins_eff) = if let Some(ids) = env_ids
            && let Some(k) = subset_k
        {
            let idx_vec: Vec<i32> = ids
                .iter()
                .map(|&id| i32::try_from(id).map_err(Error::from))
                .collect::<Result<_>>()?;
            let idx_t = Tensor::<1, Int>::from_data(TensorData::new(idx_vec, [k]), &dev);
            let qb = qpos.clone().select(0, idx_t.clone());
            let vb = qvel.clone().select(0, idx_t.clone());
            let oe = env_origins.map(|o| o.clone().select(0, idx_t));
            (qb, vb, oe)
        } else {
            (qpos.clone(), qvel.clone(), env_origins.cloned())
        };

        let mut q_blocks: Vec<(usize, Tensor<2>)> = Vec::new();
        let mut v_blocks: Vec<(usize, Tensor<2>)> = Vec::new();

        for (name, art) in &self.articulations {
            let s = art.slice();
            let (q_seg, v_seg) = if let Some(st) = state.articulations.get(name) {
                let nj = art.num_joints();
                if st.root_pose.dims() != [target_rows, 7]
                    || st.root_velocity.dims() != [target_rows, 6]
                    || st.joint_position.dims() != [target_rows, nj]
                    || st.joint_velocity.dims() != [target_rows, nj]
                {
                    return Err(Error::ShapeMismatch {
                        context: "InteractiveScene::apply_state articulation",
                        expected: format!(
                            "root_pose [{target_rows}, 7], root_velocity [{target_rows}, 6], joint_* [{target_rows}, {nj}]"
                        ),
                        actual: format!(
                            "root_pose {:?}, root_velocity {:?}, joint_position {:?}, joint_velocity {:?}",
                            st.root_pose.dims(),
                            st.root_velocity.dims(),
                            st.joint_position.dims(),
                            st.joint_velocity.dims()
                        ),
                    });
                }
                let mut root_pos = st.root_pose.clone().slice_dim(1, 0..3);
                if is_relative && let Some(origins) = &origins_eff {
                    root_pos = root_pos + origins.clone();
                }
                let root_quat = st.root_pose.clone().slice_dim(1, 3..7);
                (
                    cat(vec![root_pos, root_quat, st.joint_position.clone()]),
                    cat(vec![st.root_velocity.clone(), st.joint_velocity.clone()]),
                )
            } else {
                (
                    q_base.clone().slice_dim(1, s.qpos_range.clone()),
                    v_base.clone().slice_dim(1, s.qvel_range.clone()),
                )
            };
            q_blocks.push((s.qpos_range.start, q_seg));
            v_blocks.push((s.qvel_range.start, v_seg));
        }

        for (name, obj) in &self.rigid_objects {
            let Some(s) = obj.slice() else {
                continue;
            };
            let (q_seg, v_seg) = if let Some(st) = state.rigid_objects.get(name) {
                if st.root_pose.dims() != [target_rows, 7]
                    || st.root_velocity.dims() != [target_rows, 6]
                {
                    return Err(Error::ShapeMismatch {
                        context: "InteractiveScene::apply_state rigid_object",
                        expected: format!(
                            "root_pose [{target_rows}, 7], root_velocity [{target_rows}, 6]"
                        ),
                        actual: format!(
                            "root_pose {:?}, root_velocity {:?}",
                            st.root_pose.dims(),
                            st.root_velocity.dims()
                        ),
                    });
                }
                let mut root_pos = st.root_pose.clone().slice_dim(1, 0..3);
                if is_relative && let Some(origins) = &origins_eff {
                    root_pos = root_pos + origins.clone();
                }
                let root_quat = st.root_pose.clone().slice_dim(1, 3..7);
                (cat(vec![root_pos, root_quat]), st.root_velocity.clone())
            } else {
                (
                    q_base.clone().slice_dim(1, s.qpos_range.clone()),
                    v_base.clone().slice_dim(1, s.qvel_range.clone()),
                )
            };
            q_blocks.push((s.qpos_range.start, q_seg));
            v_blocks.push((s.qvel_range.start, v_seg));
        }

        q_blocks.sort_by_key(|(start, _)| *start);
        v_blocks.sort_by_key(|(start, _)| *start);
        let packed_q = cat(q_blocks.into_iter().map(|(_, t)| t).collect());
        let packed_v = cat(v_blocks.into_iter().map(|(_, t)| t).collect());

        let Some(ids) = env_ids else {
            return Ok((packed_q, packed_v));
        };
        if subset_k.is_some() {
            let mut gather_idx = Vec::with_capacity(n);
            let mut slot_for_env = vec![None; n];
            for (slot, &id) in ids.iter().enumerate() {
                slot_for_env[id] = Some(n + slot);
            }
            for (w, slot) in slot_for_env.into_iter().enumerate() {
                gather_idx.push(i32::try_from(slot.unwrap_or(w))?);
            }
            let gather_t = Tensor::<1, Int>::from_data(TensorData::new(gather_idx, [n]), &dev);
            let merged_q = Tensor::cat(vec![qpos, packed_q], 0).select(0, gather_t.clone());
            let merged_v = Tensor::cat(vec![qvel, packed_v], 0).select(0, gather_t);
            return Ok((merged_q, merged_v));
        }
        let mut mask_vec = vec![false; n];
        for &id in ids {
            mask_vec[id] = true;
        }
        let mask_1d: Tensor<1, Bool> = Tensor::from_data(TensorData::new(mask_vec, [n]), &dev);
        let mask_q = mask_1d.clone().unsqueeze_dim::<2>(1).expand([n, nq]);
        let mask_v = mask_1d.unsqueeze_dim::<2>(1).expand([n, nv]);
        Ok((
            qpos.mask_where(mask_q, packed_q),
            qvel.mask_where(mask_v, packed_v),
        ))
    }

    #[must_use]
    pub fn cfg(&self) -> &InteractiveSceneCfg {
        &self.cfg
    }

    #[must_use]
    pub fn generated_terrain(&self) -> Option<&GeneratedTerrain> {
        self.generated_terrain.as_ref()
    }

    #[must_use]
    pub fn terrain(&self) -> Option<&TerrainSampler> {
        self.terrain.as_ref()
    }

    #[must_use]
    pub fn render_context(&self) -> Option<&Arc<RenderContext>> {
        self.render_context.as_ref()
    }

    #[must_use]
    pub fn articulations(&self) -> &BTreeMap<String, ArticulationView> {
        &self.articulations
    }

    /// Looks up a compiled articulation by explicit name, or returns the primary articulation
    /// when `name` is `None`.
    #[must_use]
    pub fn articulation(&self, name: Option<&str>) -> Option<&ArticulationView> {
        match name {
            Some(n) => self.articulations.get(n),
            None => self
                .cfg
                .primary_articulation()
                .and_then(|a| self.articulations.get(&a.name))
                .or_else(|| self.articulations.values().next()),
        }
    }

    #[must_use]
    pub fn rigid_objects(&self) -> &BTreeMap<String, RigidObjectView> {
        &self.rigid_objects
    }

    #[must_use]
    pub fn rigid_object(&self, name: &str) -> Option<&RigidObjectView> {
        self.rigid_objects.get(name)
    }

    #[must_use]
    pub fn sensors(&self) -> &BTreeMap<String, Box<dyn Sensor>> {
        &self.sensors
    }

    #[must_use]
    pub fn sensor(&self, name: &str) -> Option<&dyn Sensor> {
        self.sensors.get(name).map(Box::as_ref)
    }

    /// True when the scene has dynamic robot geoms in its [`RenderContext`] and at least one
    /// active ray sensor targets dynamic robot geometry (group 2).
    #[must_use]
    pub fn needs_dynamic_ray_pose(&self) -> bool {
        self.has_robot_render_geoms
            && self.body_kinematics.is_some()
            && self.sensors.values().any(|s| s.needs_dynamic_ray_pose())
    }

    fn eval_dynamic_ray_pose(&self, qpos: &Tensor<2>) -> Option<RayPose> {
        if !self.needs_dynamic_ray_pose() {
            return None;
        }
        self.body_kinematics.as_ref().map(|kin| kin.eval(qpos))
    }

    pub fn sensor_names(&self) -> impl Iterator<Item = &str> {
        self.sensors.keys().map(String::as_str)
    }

    fn resolve_sensor_entry<T>(
        &self,
        name: Option<&str>,
        default_key: &str,
        extract: fn(SensorMeta) -> Option<T>,
    ) -> Option<(&str, T)> {
        match name {
            Some(n) => self
                .sensors
                .get_key_value(n)
                .and_then(|(k, s)| extract(s.meta()).map(|m| (k.as_str(), m))),
            None => self
                .sensors
                .get_key_value(default_key)
                .and_then(|(k, s)| extract(s.meta()).map(|m| (k.as_str(), m)))
                .or_else(|| {
                    self.sensors
                        .iter()
                        .find_map(|(k, s)| extract(s.meta()).map(|m| (k.as_str(), m)))
                }),
        }
    }

    fn lookup_sensor<T>(
        &self,
        name: Option<&str>,
        default_key: &str,
        extract: fn(SensorMeta) -> Option<T>,
    ) -> Option<T> {
        self.resolve_sensor_entry(name, default_key, extract)
            .map(|(_, meta)| meta)
    }

    /// Resolves a contact sensor by explicit name or default (`"contact_feet"` / first contact).
    #[must_use]
    pub fn resolve_contact(&self, name: Option<&str>) -> Option<(&str, ContactSensorMeta)> {
        self.resolve_sensor_entry(name, "contact_feet", SensorMeta::as_contact)
    }

    /// Resolves a frame-transformer sensor by explicit name or default (`"frame_transformer"` / first).
    #[must_use]
    pub fn resolve_frame_transformer(&self, name: Option<&str>) -> Option<(&str, usize)> {
        self.resolve_sensor_entry(
            name,
            "frame_transformer",
            SensorMeta::as_frame_transformer_targets,
        )
    }

    #[must_use]
    pub fn has_frame_transformer(&self, name: Option<&str>) -> bool {
        self.resolve_frame_transformer(name).is_some()
    }

    #[must_use]
    pub fn frame_transformer_num_targets(&self, name: Option<&str>) -> usize {
        self.resolve_frame_transformer(name)
            .map_or(0, |(_, num_targets)| num_targets)
    }

    /// Resolves an IMU sensor by explicit name or default (`"imu"` / first IMU).
    #[must_use]
    pub fn resolve_imu(&self, name: Option<&str>) -> Option<(&str, ImuSensorMeta)> {
        self.resolve_sensor_entry(name, "imu", SensorMeta::as_imu)
    }

    /// Resolves a ray-caster sensor by explicit name or default (`"ray_caster"` / first caster).
    #[must_use]
    pub fn resolve_ray_caster(&self, name: Option<&str>) -> Option<(&str, usize)> {
        self.resolve_sensor_entry(name, "ray_caster", SensorMeta::as_ray_caster_dim)
    }

    /// Resolves a ray-caster camera by explicit name or default (`"ray_caster_camera"` / first).
    #[must_use]
    pub fn resolve_ray_caster_camera(
        &self,
        name: Option<&str>,
    ) -> Option<(&str, RayCasterCameraMeta)> {
        self.resolve_sensor_entry(name, "ray_caster_camera", SensorMeta::as_ray_caster_camera)
    }

    /// Resolves a tiled camera by explicit name or default (`"tiled_camera"` / first).
    #[must_use]
    pub fn resolve_tiled_camera(&self, name: Option<&str>) -> Option<(&str, TiledCameraMeta)> {
        self.resolve_sensor_entry(name, "tiled_camera", SensorMeta::as_tiled_camera)
    }

    /// Retains only sensors whose canonical names are present in `active`, pruning dead sensors
    /// and releasing GPU resources (`render_context`, `body_kinematics`) that are no longer
    /// referenced by any surviving sensor.
    ///
    /// Returns the number of pruned sensors.
    pub fn retain_sensors(&mut self, active: &std::collections::BTreeSet<String>) -> usize {
        let before = self.sensors.len();
        self.sensors.retain(|name, _| active.contains(name));
        let has_ray_sensor = self.sensors.values().any(|s| {
            matches!(
                s.meta(),
                SensorMeta::RayCaster { .. }
                    | SensorMeta::RayCasterCamera(_)
                    | SensorMeta::TiledCamera(_)
            )
        });
        if !has_ray_sensor {
            self.render_context = None;
        }
        if !has_ray_sensor || !self.sensors.values().any(|s| s.needs_dynamic_ray_pose()) {
            self.body_kinematics = None;
            self.has_robot_render_geoms = false;
        }
        before - self.sensors.len()
    }

    #[must_use]
    pub fn contact_dim(&self, name: Option<&str>) -> usize {
        self.lookup_sensor(name, "contact_feet", SensorMeta::as_contact)
            .map_or(0, |m| m.dim)
    }

    #[must_use]
    pub fn has_contact(&self, name: Option<&str>) -> bool {
        self.lookup_sensor(name, "contact_feet", SensorMeta::as_contact)
            .is_some()
    }

    /// True if the resolved contact sensor exists and tracks air/contact time.
    #[must_use]
    pub fn has_contact_air_time(&self, name: Option<&str>) -> bool {
        self.lookup_sensor(name, "contact_feet", SensorMeta::as_contact)
            .is_some_and(|m| m.track_air_time)
    }

    pub fn contact_names(&self) -> impl Iterator<Item = &str> {
        self.sensors
            .iter()
            .filter(|(_, s)| s.meta().as_contact().is_some())
            .map(|(name, _)| name.as_str())
    }

    #[must_use]
    pub fn has_imu(&self, name: Option<&str>) -> bool {
        self.lookup_sensor(name, "imu", SensorMeta::as_imu)
            .is_some()
    }

    /// True if any compiled IMU sensor uses `delay_steps > 0`.
    #[must_use]
    pub fn has_delayed_imu(&self) -> bool {
        self.sensors
            .values()
            .any(|s| s.meta().as_imu().is_some_and(|m| m.delay_steps > 0))
    }

    /// Names of all compiled zero-delay IMU sensors.
    pub fn zero_delay_imu_names(&self) -> impl Iterator<Item = &str> {
        self.sensors
            .iter()
            .filter(|(_, s)| s.meta().as_imu().is_some_and(|m| m.delay_steps == 0))
            .map(|(name, _)| name.as_str())
    }

    #[must_use]
    pub fn has_ray_caster(&self, name: Option<&str>) -> bool {
        self.lookup_sensor(name, "ray_caster", SensorMeta::as_ray_caster_dim)
            .is_some()
    }

    #[must_use]
    pub fn ray_caster_dim(&self, name: Option<&str>) -> usize {
        self.lookup_sensor(name, "ray_caster", SensorMeta::as_ray_caster_dim)
            .unwrap_or(0)
    }

    #[must_use]
    pub fn has_ray_caster_camera(&self, name: Option<&str>) -> bool {
        self.lookup_sensor(name, "ray_caster_camera", SensorMeta::as_ray_caster_camera)
            .is_some()
    }

    #[must_use]
    pub fn ray_caster_camera_shape(&self, name: Option<&str>) -> Option<[usize; 2]> {
        self.lookup_sensor(name, "ray_caster_camera", SensorMeta::as_ray_caster_camera)
            .map(|m| m.image_shape)
    }

    #[must_use]
    pub fn ray_caster_camera_dim(&self, name: Option<&str>) -> usize {
        self.ray_caster_camera_shape(name).map_or(0, |[h, w]| h * w)
    }

    #[must_use]
    pub fn ray_caster_camera_has_depth(
        &self,
        name: Option<&str>,
        use_distance_to_camera: bool,
    ) -> bool {
        self.lookup_sensor(name, "ray_caster_camera", SensorMeta::as_ray_caster_camera)
            .is_some_and(|m| m.has_depth(use_distance_to_camera))
    }

    #[must_use]
    pub fn has_tiled_camera(&self, name: Option<&str>) -> bool {
        self.lookup_sensor(name, "tiled_camera", SensorMeta::as_tiled_camera)
            .is_some()
    }

    #[must_use]
    pub fn tiled_camera_shape(&self, name: Option<&str>) -> Option<[usize; 2]> {
        self.lookup_sensor(name, "tiled_camera", SensorMeta::as_tiled_camera)
            .map(|m| m.image_shape)
    }

    /// True when at least one differentiable kinematic sensor is compiled in the scene.
    #[must_use]
    pub fn has_differentiable_kinematics(&self) -> bool {
        self.sensors.values().any(|s| s.is_differentiable())
    }

    /// Evaluates differentiable world-frame linear velocities `[N, 3]` for all compiled
    /// zero-delay IMU sensors on `(qpos, qvel)`.
    #[must_use]
    pub fn eval_imu_lin_vels(
        &self,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
    ) -> BTreeMap<String, Tensor<2>> {
        self.sensors
            .iter()
            .filter_map(|(name, sensor)| {
                sensor
                    .eval_lin_vel(qpos, qvel)
                    .map(|vel| (name.clone(), vel))
            })
            .collect()
    }

    /// Initializes clean scene sensor state for all worlds at initial `(qpos, qvel)`.
    pub fn reset(
        &self,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        noisy: bool,
        key: Key,
    ) -> Result<SceneState> {
        let n = self.validate_kinematics_inputs(qpos, qvel)?;
        let ray_pose = self.eval_dynamic_ray_pose(qpos);
        let mut data_map = BTreeMap::new();
        let mut state_map = BTreeMap::new();

        for (idx, (name, sensor)) in self.sensors.iter().enumerate() {
            let ctx = SensorStepCtx {
                qpos,
                qvel,
                engine_contact_forces: None,
                terrain: self.terrain.as_ref(),
                ray_pose: ray_pose.as_ref(),
                control_dt: self.control_dt,
                noisy,
                key: key.child(u32::try_from(idx)?),
                device: &self.device,
            };
            let (data, state) = sensor.reset(&ctx)?;
            data_map.insert(name.clone(), data);
            state_map.insert(name.clone(), state);
        }

        Ok(SceneState {
            data: SceneData { sensors: data_map },
            sensors: state_map,
            num_envs: n,
        })
    }

    /// Splices reset worlds into `next` according to `done` mask.
    pub fn splice(
        &self,
        done: &Tensor<1, Bool>,
        reset: &SceneState,
        next: SceneState,
    ) -> Result<SceneState> {
        let [dn] = done.dims();
        if dn != next.num_envs {
            return Err(Error::ShapeMismatch {
                context: "InteractiveScene::splice",
                expected: format!("done mask len {}", next.num_envs),
                actual: format!("len {dn}"),
            });
        }
        let mask_2d = done.clone().unsqueeze_dim::<2>(1);
        let data = next.data.splice(done, &reset.data);
        let sensors = next
            .sensors
            .into_iter()
            .map(|(name, st)| {
                let spliced = match reset.sensors.get(&name) {
                    Some(r) => st.splice(done, &mask_2d, r),
                    None => st,
                };
                (name, spliced)
            })
            .collect();

        Ok(SceneState {
            data,
            sensors,
            num_envs: next.num_envs,
        })
    }

    /// Resets only worlds flagged `true` in `done_vec` in O(K) work and merges them into `next`.
    pub fn reset_subset(
        &self,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        done_vec: &[bool],
        noisy: bool,
        key: Key,
        next: SceneState,
    ) -> Result<SceneState> {
        let n = self.validate_kinematics_inputs(qpos, qvel)?;
        if done_vec.len() != n {
            return Err(Error::ShapeMismatch {
                context: "InteractiveScene::reset_subset",
                expected: format!("done_vec len {n}"),
                actual: format!("len {}", done_vec.len()),
            });
        }
        let mut done_ids = Vec::new();
        let mut gather_idx = Vec::with_capacity(n);
        for (w, &is_done) in done_vec.iter().enumerate() {
            if is_done {
                let slot = n + done_ids.len();
                done_ids.push(i32::try_from(w)?);
                gather_idx.push(i32::try_from(slot)?);
            } else {
                gather_idx.push(i32::try_from(w)?);
            }
        }
        if done_ids.is_empty() {
            return Ok(next);
        }
        if done_ids.len() == n {
            return self.reset(qpos, qvel, noisy, key);
        }
        let k = done_ids.len();
        let idx_k: Tensor<1, Int> = Tensor::from_data(TensorData::new(done_ids, [k]), &self.device);
        let qpos_k = qpos.clone().select(0, idx_k.clone());
        let qvel_k = qvel.clone().select(0, idx_k);
        let sub = self.reset(&qpos_k, &qvel_k, noisy, key)?;
        let gather_t: Tensor<1, Int> =
            Tensor::from_data(TensorData::new(gather_idx, [n]), &self.device);

        let data = next.data.merge_subset(&sub.data, &gather_t);
        let sensors = next
            .sensors
            .into_iter()
            .map(|(name, st)| {
                let merged = match sub.sensors.get(&name) {
                    Some(r) => st.merge_subset(r, &gather_t),
                    None => st,
                };
                (name, merged)
            })
            .collect();

        Ok(SceneState {
            data,
            sensors,
            num_envs: n,
        })
    }

    /// Updates all scene sensors after a physics step `(qpos, qvel)` and optional per-body
    /// engine normal contact forces `[N, nb]`.
    pub fn update(
        &self,
        prev: &SceneState,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        engine_contact_forces: Option<&Tensor<2>>,
        noisy: bool,
        key: Key,
    ) -> Result<SceneState> {
        let n = self.validate_kinematics_inputs(qpos, qvel)?;
        if prev.num_envs != n {
            return Err(Error::ShapeMismatch {
                context: "InteractiveScene::update prev state",
                expected: format!("batch size {n}"),
                actual: format!("batch size {}", prev.num_envs),
            });
        }
        if let Some(f) = engine_contact_forces {
            let [fn_rows, _] = f.dims();
            if fn_rows != n {
                return Err(Error::ShapeMismatch {
                    context: "InteractiveScene::update engine_contact_forces",
                    expected: format!("batch size {n}"),
                    actual: format!("batch size {fn_rows}"),
                });
            }
        }

        let ray_pose = self.eval_dynamic_ray_pose(qpos);
        let mut data_map = BTreeMap::new();
        let mut state_map = BTreeMap::new();
        for (idx, (name, sensor)) in self.sensors.iter().enumerate() {
            let ctx = SensorStepCtx {
                qpos,
                qvel,
                engine_contact_forces,
                terrain: self.terrain.as_ref(),
                ray_pose: ray_pose.as_ref(),
                control_dt: self.control_dt,
                noisy,
                key: key.child(u32::try_from(idx)?),
                device: &self.device,
            };
            let (data, state) =
                sensor.update(prev.data.sensors.get(name), prev.sensors.get(name), &ctx)?;
            data_map.insert(name.clone(), data);
            state_map.insert(name.clone(), state);
        }

        Ok(SceneState {
            data: SceneData { sensors: data_map },
            sensors: state_map,
            num_envs: n,
        })
    }

    /// Refreshes kinematic sensor outputs in `state` after an in-place state mutation
    /// (e.g. an interval velocity push).
    #[allow(clippy::too_many_arguments)]
    pub fn refresh_kinematics_in_place(
        &self,
        state: &mut SceneState,
        prev_state: &SceneState,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        qpos_mutated: bool,
        noisy: bool,
        key: Key,
    ) -> Result<()> {
        let n = self.validate_kinematics_inputs(qpos, qvel)?;
        if prev_state.num_envs != n {
            return Err(Error::ShapeMismatch {
                context: "InteractiveScene::refresh_kinematics_in_place prev_state",
                expected: format!("batch size {n}"),
                actual: format!("batch size {}", prev_state.num_envs),
            });
        }
        let ray_pose = qpos_mutated
            .then(|| self.eval_dynamic_ray_pose(qpos))
            .flatten();
        for (idx, (name, sensor)) in self.sensors.iter().enumerate() {
            if let Some(sensor_state) = state.sensors.get_mut(name) {
                let ctx = SensorStepCtx {
                    qpos,
                    qvel,
                    engine_contact_forces: None,
                    terrain: self.terrain.as_ref(),
                    ray_pose: ray_pose.as_ref(),
                    control_dt: self.control_dt,
                    noisy,
                    key: key.child(u32::try_from(idx)?),
                    device: &self.device,
                };
                let mut updated = None;
                sensor.refresh_in_place(
                    &mut updated,
                    sensor_state,
                    prev_state.sensors.get(name),
                    qpos_mutated,
                    &ctx,
                )?;
                if let Some(d) = updated {
                    state.data.sensors.insert(name.clone(), d);
                }
            }
        }
        Ok(())
    }

    /// Recomputes differentiable kinematic sensor readings directly on autodiff `(qpos, qvel)`
    /// tensors for BPTT backpropagation.
    #[allow(clippy::too_many_arguments)]
    pub fn recompute_kinematic_readings(
        &self,
        prev_state: &SceneState,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        base_data: &SceneData,
        prev_vels_override: Option<&BTreeMap<String, Tensor<2>>>,
        noisy: bool,
        key: Key,
    ) -> Result<SceneData> {
        let n = self.validate_kinematics_inputs(qpos, qvel)?;
        if prev_state.num_envs != n {
            return Err(Error::ShapeMismatch {
                context: "InteractiveScene::recompute_kinematic_readings prev_state",
                expected: format!("batch size {n}"),
                actual: format!("batch size {}", prev_state.num_envs),
            });
        }

        let mut sensors = BTreeMap::new();
        for (idx, (name, sensor)) in self.sensors.iter().enumerate() {
            let ctx = SensorStepCtx {
                qpos,
                qvel,
                engine_contact_forces: None,
                terrain: self.terrain.as_ref(),
                ray_pose: None,
                control_dt: self.control_dt,
                noisy,
                key: key.child(u32::try_from(idx)?),
                device: &self.device,
            };
            if let Some(data) = sensor.recompute_step(
                prev_state.sensors.get(name),
                base_data.sensors.get(name),
                prev_vels_override.and_then(|m| m.get(name)),
                &ctx,
            )? {
                sensors.insert(name.clone(), data);
            }
        }

        Ok(SceneData { sensors })
    }

    /// Recomputes differentiable kinematic sensor readings at a reset/initial frame
    /// (matching [`Self::reset`]).
    pub fn recompute_static_kinematic_readings(
        &self,
        state: &SceneState,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        base_data: &SceneData,
    ) -> Result<SceneData> {
        let _ = self.validate_kinematics_inputs(qpos, qvel)?;

        let mut sensors = BTreeMap::new();
        for (name, sensor) in &self.sensors {
            let ctx = SensorStepCtx {
                qpos,
                qvel,
                engine_contact_forces: None,
                terrain: self.terrain.as_ref(),
                ray_pose: None,
                control_dt: self.control_dt,
                noisy: false,
                key: Key::seed(0),
                device: &self.device,
            };
            if let Some(data) =
                sensor.recompute_static(state.sensors.get(name), base_data.sensors.get(name), &ctx)
            {
                sensors.insert(name.clone(), data);
            }
        }

        Ok(SceneData { sensors })
    }

    fn validate_kinematics_inputs(&self, qpos: &Tensor<2>, qvel: &Tensor<2>) -> Result<usize> {
        let [n, nq] = qpos.dims();
        let [nv_n, nv] = qvel.dims();
        if n != nv_n {
            return Err(Error::ShapeMismatch {
                context: "InteractiveScene kinematics batch size",
                expected: format!("qvel rows {n}"),
                actual: format!("qvel rows {nv_n}"),
            });
        }
        if nq < 7 || nv < 6 {
            return Err(Error::ShapeMismatch {
                context: "InteractiveScene kinematics width",
                expected: "qpos >= 7 and qvel >= 6".into(),
                actual: format!("({nq}, {nv})"),
            });
        }
        for sensor in self.sensors.values() {
            if let Some(max_qpos_idx) = sensor.max_qpos_idx()
                && nq <= max_qpos_idx
            {
                return Err(Error::ShapeMismatch {
                    context: "InteractiveScene sensor qpos width",
                    expected: format!("> {max_qpos_idx}"),
                    actual: format!("{nq}"),
                });
            }
            if let Some(max_qvel_idx) = sensor.max_qvel_idx()
                && nv <= max_qvel_idx
            {
                return Err(Error::ShapeMismatch {
                    context: "InteractiveScene sensor qvel width",
                    expected: format!("> {max_qvel_idx}"),
                    actual: format!("{nv}"),
                });
            }
        }
        Ok(n)
    }
}

fn lookup_typed<'a, T>(
    map: &'a BTreeMap<String, SensorData>,
    name: Option<&str>,
    default_key: &str,
    extract: fn(&'a SensorData) -> Option<&'a T>,
) -> Option<&'a T> {
    match name {
        Some(n) => map.get(n).and_then(extract),
        None => map
            .get(default_key)
            .and_then(extract)
            .or_else(|| map.values().find_map(extract)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensors::{
        ContactBodyFilter, ContactSensorCfg, ImuCfg, RayCasterCfg, SensorEntryCfg,
    };
    use crate::terrains::GeneratedTerrain;
    use std::collections::BTreeSet;

    type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

    fn floats<const D: usize>(
        t: Tensor<D>,
    ) -> std::result::Result<Vec<f32>, Box<dyn std::error::Error>> {
        Ok(t.try_into_data()?.try_into_vec::<f32>()?)
    }

    fn standing_qpos(model: &Model, n: usize, z_offset: f64, device: &Device) -> Tensor<2> {
        let nq = model.qpos();
        let nominal_z = model.nominal_standing_z();
        let mut data = Vec::with_capacity(n * nq);
        for _ in 0..n {
            let mut row = vec![0.0_f32; nq];
            row[2] = (nominal_z + z_offset) as f32;
            row[3] = 1.0;
            for (j, &off) in model.offset.iter().enumerate() {
                row[7 + j] = off as f32;
            }
            data.extend(row);
        }
        Tensor::from_data(TensorData::new(data, [n, nq]), device)
    }

    fn zero_qvel(model: &Model, n: usize, device: &Device) -> Tensor<2> {
        Tensor::zeros([n, model.qvel()], device)
    }

    #[test]
    fn contact_sensor_ground_air_timers_and_engine_forces() -> TestResult {
        let device = Device::flex();
        let model = Model::new()?;
        let dt = 0.02;
        let cfg = InteractiveSceneCfg::single_robot().with_sensor(
            "contact_feet",
            SensorCfg::Contact(ContactSensorCfg {
                bodies: ContactBodyFilter::Feet,
                force_threshold: 1.0,
                track_air_time: true,
            }),
        );
        let scene = InteractiveScene::compile(&cfg, &model, None, None, dt, &device)?;
        let n = 2usize;
        let b = scene.contact_dim(None);
        assert_eq!(b, 6);

        let mut q_data = floats(standing_qpos(&model, n, 0.0, &device))?;
        let nq = model.qpos();
        q_data[nq + 2] += 0.30;
        let q_mixed = Tensor::from_data(TensorData::new(q_data, [n, nq]), &device);
        let v_zero = zero_qvel(&model, n, &device);

        let key = Key::seed(7);
        let state0 = scene.reset(&q_mixed, &v_zero, false, key)?;
        let c0 = state0.data.contact(None).ok_or("missing contact")?;
        let in_c0 = floats(c0.in_contact.clone())?;
        assert!(in_c0[..b].iter().all(|&x| x == 1.0));
        assert!(in_c0[b..].iter().all(|&x| x == 0.0));

        let state1 = scene.update(&state0, &q_mixed, &v_zero, None, false, key.child(1))?;
        let state2 = scene.update(&state1, &q_mixed, &v_zero, None, false, key.child(2))?;
        let c2 = state2.data.contact(None).ok_or("missing contact")?;
        let forces2 = floats(c2.forces.clone())?;
        let air2 = floats(c2.current_air_time.clone())?;
        let last_air2 = floats(c2.last_air_time.clone())?;
        let cont2 = floats(c2.current_contact_time.clone())?;
        let last_cont2 = floats(c2.last_contact_time.clone())?;
        assert!(forces2[..b].iter().all(|&f| f > 35.0));
        assert!(forces2[b..].iter().all(|&f| f == 0.0));
        for &t in &air2[..b] {
            assert!(t.abs() < 1e-6);
        }
        for &t in &cont2[..b] {
            assert!((t - 2.0 * dt as f32).abs() < 1e-5);
        }
        for &t in &air2[b..] {
            assert!((t - 2.0 * dt as f32).abs() < 1e-5);
        }
        for &t in &cont2[b..] {
            assert!(t.abs() < 1e-6);
        }
        assert!(last_air2.iter().all(|&t| t == 0.0));
        assert!(last_cont2.iter().all(|&t| t == 0.0));

        // Env 1 touches down: current_air_time resets to 0, last_air_time latches 3*dt,
        // current_contact_time becomes dt.
        let q_grounded = standing_qpos(&model, n, 0.0, &device);
        let state3 = scene.update(&state2, &q_grounded, &v_zero, None, false, key.child(3))?;
        let c3 = state3.data.contact(None).ok_or("missing contact")?;
        let air3 = floats(c3.current_air_time.clone())?;
        let last_air3 = floats(c3.last_air_time.clone())?;
        let cont3 = floats(c3.current_contact_time.clone())?;
        let last_cont3 = floats(c3.last_contact_time.clone())?;
        assert!(air3[b..].iter().all(|&t| t == 0.0));
        assert!(
            last_air3[b..]
                .iter()
                .all(|&t| (t - 3.0 * dt as f32).abs() < 1e-5)
        );
        assert!(cont3[b..].iter().all(|&t| (t - dt as f32).abs() < 1e-5));
        assert!(last_cont3.iter().all(|&t| t == 0.0));

        // Env 0 stays grounded (contact time was 3*dt), env 1 lifts off:
        // env 1's last_contact_time latches 2*dt and last_air_time stays latched at 3*dt.
        let state3b = scene.update(&state3, &q_mixed, &v_zero, None, false, key.child(31))?;
        let c3b = state3b.data.contact(None).ok_or("missing contact")?;
        let air3b = floats(c3b.current_air_time.clone())?;
        let last_air3b = floats(c3b.last_air_time.clone())?;
        let cont3b = floats(c3b.current_contact_time.clone())?;
        let last_cont3b = floats(c3b.last_contact_time.clone())?;
        assert!(air3b[b..].iter().all(|&t| (t - dt as f32).abs() < 1e-5));
        assert!(cont3b[b..].iter().all(|&t| t == 0.0));
        assert!(
            last_air3b[b..]
                .iter()
                .all(|&t| (t - 3.0 * dt as f32).abs() < 1e-5)
        );
        assert!(
            last_cont3b[b..]
                .iter()
                .all(|&t| (t - 2.0 * dt as f32).abs() < 1e-5)
        );

        let nb = model.links.len() + 1;
        let mut eng = vec![0.0_f32; n * nb];
        eng[7] = 123.0;
        eng[nb + 13] = 88.0;
        let eng_tensor = Tensor::from_data(TensorData::new(eng, [n, nb]), &device);
        let state4 = scene.update(
            &state3,
            &q_mixed,
            &v_zero,
            Some(&eng_tensor),
            false,
            key.child(4),
        )?;
        let c4 = state4.data.contact(None).ok_or("missing contact")?;
        assert_eq!(
            &floats(c4.forces.clone())?[..6],
            &[123.0, 123.0, 123.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            &floats(c4.forces.clone())?[6..],
            &[0.0, 0.0, 0.0, 88.0, 88.0, 88.0]
        );
        assert_eq!(
            &floats(c4.in_contact.clone())?[..6],
            &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            &floats(c4.in_contact.clone())?[6..],
            &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        );

        let q_air = standing_qpos(&model, n, 0.30, &device);
        let air_reset = scene.reset(&q_air, &v_zero, false, key.child(5))?;
        let air_step = scene.update(&air_reset, &q_air, &v_zero, None, false, key.child(6))?;
        let done = Tensor::from_data(TensorData::new(vec![true, false], [2]), &device);
        let spliced = scene.splice(&done, &air_reset, air_step)?;
        let sp_air = floats(
            spliced
                .data
                .contact(None)
                .ok_or("missing contact")?
                .current_air_time
                .clone(),
        )?;
        assert!(sp_air[..b].iter().all(|&t| t == 0.0));
        assert!(sp_air[b..].iter().all(|&t| (t - dt as f32).abs() < 1e-5));
        Ok(())
    }

    #[test]
    fn imu_sensor_rest_accel_upward_accel_delay_and_splice() -> TestResult {
        let device = Device::flex();
        let model = Model::new()?;
        let dt = 0.02;
        let cfg = InteractiveSceneCfg::single_robot().with_sensor(
            "imu",
            SensorCfg::Imu(ImuCfg {
                delay_steps: 2,
                ..ImuCfg::default()
            }),
        );
        let scene = InteractiveScene::compile(&cfg, &model, None, None, dt, &device)?;
        let n = 2usize;
        let q = standing_qpos(&model, n, 0.0, &device);
        let v_rest = zero_qvel(&model, n, &device);

        let key = Key::seed(11);
        let state0 = scene.reset(&q, &v_rest, false, key)?;
        let imu0 = state0.data.imu(None).ok_or("missing imu")?;
        let acc0 = floats(imu0.lin_acc.clone())?;
        let grav0 = floats(imu0.projected_gravity.clone())?;
        for w in 0..n {
            assert!((acc0[w * 3] - 0.0).abs() < 1e-5);
            assert!((acc0[w * 3 + 1] - 0.0).abs() < 1e-5);
            assert!((acc0[w * 3 + 2] - 9.81).abs() < 1e-4);
            assert!((grav0[w * 3 + 2] - (-1.0)).abs() < 1e-5);
        }

        let nv = model.qvel();
        let mut v_up_data = vec![0.0_f32; n * nv];
        v_up_data[2] = 0.4;
        v_up_data[nv + 5] = 1.5;
        let v_up = Tensor::from_data(TensorData::new(v_up_data, [n, nv]), &device);

        let s1 = scene.update(&state0, &q, &v_up, None, false, key.child(1))?;
        let acc1 = floats(s1.data.imu(None).ok_or("imu1")?.lin_acc.clone())?;
        assert!((acc1[2] - 9.81).abs() < 1e-4);

        let s2 = scene.update(&s1, &q, &v_up, None, false, key.child(2))?;
        let acc2 = floats(s2.data.imu(None).ok_or("imu2")?.lin_acc.clone())?;
        assert!((acc2[2] - 9.81).abs() < 1e-4);

        let s3 = scene.update(&s2, &q, &v_up, None, false, key.child(3))?;
        let imu3 = s3.data.imu(None).ok_or("imu3")?;
        let acc3 = floats(imu3.lin_acc.clone())?;
        let ang3 = floats(imu3.ang_vel.clone())?;
        assert!((acc3[2] - 29.81).abs() < 1e-3);
        assert!((acc3[5] - 9.81).abs() < 1e-4);
        assert!((ang3[5] - 1.5).abs() < 1e-4);

        let done = Tensor::from_data(TensorData::new(vec![true, false], [2]), &device);
        let spliced = scene.splice(&done, &state0, s3)?;
        let sp_imu = spliced.data.imu(None).ok_or("spliced imu")?;
        let sp_acc = floats(sp_imu.lin_acc.clone())?;
        let sp_ang = floats(sp_imu.ang_vel.clone())?;
        let sp_prev_v = floats(
            spliced
                .imu_prev_vel("imu")
                .ok_or("missing prev_vel")?
                .clone(),
        )?;
        assert!((sp_acc[2] - 9.81).abs() < 1e-4);
        assert!((sp_ang[5] - 1.5).abs() < 1e-4);
        assert!((sp_prev_v[2] - 0.0).abs() < 1e-6);

        let s4 = scene.update(&spliced, &q, &v_rest, None, false, key.child(4))?;
        let acc4 = floats(s4.data.imu(None).ok_or("imu4")?.lin_acc.clone())?;
        assert!((acc4[2] - 9.81).abs() < 1e-4);
        assert!((acc4[5] - 9.81).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn named_multi_contact_sensors_coexist_without_overwrite_and_reject_duplicates() -> TestResult {
        let device = Device::flex();
        let model = Model::new()?;
        let dt = 0.02;

        let mut dup_cfg = InteractiveSceneCfg::single_robot();
        dup_cfg.sensors = vec![
            SensorEntryCfg {
                name: "contact_feet".into(),
                cfg: SensorCfg::Contact(ContactSensorCfg {
                    bodies: ContactBodyFilter::Feet,
                    force_threshold: 1.0,
                    track_air_time: true,
                }),
            },
            SensorEntryCfg {
                name: "contact_feet".into(),
                cfg: SensorCfg::Contact(ContactSensorCfg {
                    bodies: ContactBodyFilter::NonFeet,
                    force_threshold: 1.0,
                    track_air_time: false,
                }),
            },
        ];
        assert!(matches!(
            InteractiveScene::compile(&dup_cfg, &model, None, None, dt, &device),
            Err(Error::DuplicateName {
                kind: "scene entity",
                ref name,
            }) if name == "contact_feet"
        ));

        let cfg = InteractiveSceneCfg::standard_locomotion().with_illegal_contact(1.0);
        let scene = InteractiveScene::compile(&cfg, &model, None, None, dt, &device)?;
        assert!(scene.has_contact(Some("contact_feet")));
        assert!(scene.has_contact(Some("contact_illegal")));
        assert!(!scene.has_contact(Some("nonexistent")));

        let feet_dim = scene.contact_dim(Some("contact_feet"));
        let illegal_dim = scene.contact_dim(Some("contact_illegal"));
        assert_eq!(feet_dim, model.feet().len());
        let unique_foot_bodies: BTreeSet<usize> = model.feet().iter().map(|f| f.body).collect();
        assert_eq!(illegal_dim, model.links.len() - unique_foot_bodies.len());
        assert_eq!(scene.contact_dim(None), feet_dim);
        let names: Vec<&str> = scene.contact_names().collect();
        assert_eq!(names, vec!["contact_feet", "contact_illegal"]);

        let n = 2usize;
        let q = standing_qpos(&model, n, 0.0, &device);
        let v = zero_qvel(&model, n, &device);
        let state0 = scene.reset(&q, &v, false, Key::seed(1))?;
        let nb = model.links.len() + 1;
        let mut eng = vec![0.0_f32; n * nb];
        eng[7] = 500.0;
        eng[nb + 1] = 3000.0;
        let eng_tensor = Tensor::from_data(TensorData::new(eng, [n, nb]), &device);
        let state1 = scene.update(&state0, &q, &v, Some(&eng_tensor), false, Key::seed(2))?;

        let feet_forces = floats(
            state1
                .data
                .contact(Some("contact_feet"))
                .ok_or("missing contact_feet")?
                .forces
                .clone(),
        )?;
        let illegal_forces = floats(
            state1
                .data
                .contact(Some("contact_illegal"))
                .ok_or("missing contact_illegal")?
                .forces
                .clone(),
        )?;

        assert!(
            feet_forces[..feet_dim]
                .iter()
                .any(|&f| (f - 500.0).abs() < 1e-4)
        );
        assert!(illegal_forces[..illegal_dim].iter().all(|&f| f == 0.0));
        assert!(feet_forces[feet_dim..].iter().all(|&f| f == 0.0));
        assert!((illegal_forces[illegal_dim] - 3000.0).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn contact_entity_filter_and_recompute_kinematic_readings_differentiate() -> TestResult {
        use crate::scene::SceneEntityCfg;
        use crate::terrains::TerrainGeometry;

        let device = Device::flex();
        let model = Model::new()?;
        let terrain_cfg = GeneratedTerrain {
            geometry: TerrainGeometry::HeightField {
                nrow: 3,
                ncol: 3,
                size: [2.0, 2.0, 1.0, 0.1],
                pos: [0.0, 0.0, 0.0],
                data: vec![0.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0, 0.5, 1.0],
            },
            spawns: vec![[0.0, 0.0, 0.5]],
        };
        let sampler = TerrainSampler::from_generated(&terrain_cfg, &device)?;
        let cfg = InteractiveSceneCfg::single_robot()
            .with_sensor(
                "entity_contact",
                SensorCfg::Contact(ContactSensorCfg {
                    bodies: ContactBodyFilter::Entity(
                        SceneEntityCfg::bodies(["torso_link", "pelvis"]).preserve_order(true),
                    ),
                    force_threshold: 1.0,
                    track_air_time: false,
                }),
            )
            .with_sensor(
                "torso_imu",
                SensorCfg::Imu(ImuCfg {
                    body_name: Some("torso_link".into()),
                    ..ImuCfg::default()
                }),
            )
            .with_ray_caster("scan", RayCasterCfg::height_scan_grid([1.0, 1.0], 0.5));
        let scene = InteractiveScene::compile(
            &cfg,
            &model,
            Some(sampler),
            Some(terrain_cfg),
            0.02,
            &device,
        )?;
        assert_eq!(scene.contact_dim(Some("entity_contact")), 2);
        assert!(scene.has_imu(Some("torso_imu")));
        assert!(!scene.has_imu(Some("missing_imu")));
        assert!(scene.has_ray_caster(Some("scan")));
        assert!(!scene.has_ray_caster(Some("missing_scan")));
        assert!(scene.has_differentiable_kinematics());

        let q0 = standing_qpos(&model, 1, 0.5, &device);
        let v0 = zero_qvel(&model, 1, &device);
        let st0 = scene.reset(&q0, &v0, false, Key::seed(1))?;
        let st1 = scene.update(&st0, &q0, &v0, None, false, Key::seed(2))?;

        let q_leaf = q0.inner().autodiff().require_grad();
        let v_leaf = v0.inner().autodiff().require_grad();
        let diff_data = scene.recompute_kinematic_readings(
            &st0,
            &q_leaf,
            &v_leaf,
            &st1.data,
            None,
            false,
            Key::seed(2),
        )?;
        let imu = diff_data.imu(Some("torso_imu")).ok_or("missing imu")?;
        let _scan = diff_data.ray_caster(Some("scan")).ok_or("missing scan")?;
        let loss = imu.ang_vel.clone().sum() + imu.projected_gravity.clone().sum();
        let grads = loss.backward();
        let gq = floats(q_leaf.grad(&grads).ok_or("missing qpos grad")?)?;
        let gv = floats(v_leaf.grad(&grads).ok_or("missing qvel grad")?)?;
        assert!(gq[4].abs() > 1e-3);
        assert!(gv[3].abs() > 1e-3);
        Ok(())
    }

    #[test]
    fn imu_offset_transforms_gravity_ang_vel_and_lever_arm_accel() -> TestResult {
        use crate::sensors::OffsetCfg;

        let device = Device::flex();
        let model = Model::new()?;
        let dt = 0.02;
        // 90 deg rotation around +X: sensor +Y -> body +Z, sensor +Z -> body -Y.
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let cfg = InteractiveSceneCfg::single_robot().with_sensor(
            "imu",
            SensorCfg::Imu(ImuCfg {
                offset: OffsetCfg {
                    pos: [1.0, 0.0, 0.0],
                    rot: [s, s, 0.0, 0.0],
                },
                ..ImuCfg::default()
            }),
        );
        let scene = InteractiveScene::compile(&cfg, &model, None, None, dt, &device)?;
        let q = standing_qpos(&model, 1, 0.0, &device);
        let v_zero = zero_qvel(&model, 1, &device);
        let key = Key::seed(31);

        let s0 = scene.reset(&q, &v_zero, false, key)?;
        let imu0 = s0.data.imu(None).ok_or("missing imu")?;
        let grav0 = floats(imu0.projected_gravity.clone())?;
        // World gravity (0, 0, -1) expressed in sensor frame rotated +90° around X is (0, -1, 0).
        assert!(grav0[0].abs() < 1e-5);
        assert!((grav0[1] - (-1.0)).abs() < 1e-5);
        assert!(grav0[2].abs() < 1e-5);

        // Apply pure yaw rate wz = 2.0 rad/s on root:
        // - lever arm r = (1, 0, 0) => v_imu = w x r = (0, 2, 0), a_world = (0, 2/dt, 0) = (0, 100, 0)
        // - f_world = a_world + (0, 0, 9.81) = (0, 100, 9.81)
        // - rotated into sensor frame (rot_x(-90°)):
        //   f_sensor = (0, 9.81, -100.0)
        // - w_sensor = rot_x(-90°) * (0, 0, 2) = (0, 2, 0)
        let nv = model.qvel();
        let mut v_yaw = vec![0.0_f32; nv];
        v_yaw[5] = 2.0;
        let v1 = Tensor::from_data(TensorData::new(v_yaw, [1, nv]), &device);
        let s1 = scene.update(&s0, &q, &v1, None, false, key.child(1))?;
        let imu1 = s1.data.imu(None).ok_or("missing imu")?;
        let ang1 = floats(imu1.ang_vel.clone())?;
        let acc1 = floats(imu1.lin_acc.clone())?;
        assert!(ang1[0].abs() < 1e-5);
        assert!((ang1[1] - 2.0).abs() < 1e-4);
        assert!(ang1[2].abs() < 1e-5);
        assert!(acc1[0].abs() < 1e-4);
        assert!((acc1[1] - 9.81).abs() < 1e-3);
        assert!((acc1[2] - (-100.0)).abs() < 1e-2);
        Ok(())
    }

    #[test]
    fn ray_caster_and_camera_compile_wires_exclude_self_body() -> TestResult {
        use crate::scene::build_scene_render_context;
        use crate::sensors::{
            CameraDataType, CameraOffsetCfg, DepthClippingBehavior, GridOrdering, GridPatternCfg,
            OffsetCfg, PinholeCameraPatternCfg, RayAlignment, RayCaster, RayCasterCamera,
            RayCasterCameraCfg, RayCasterCfg, RayCasterTarget, RayPatternCfg,
        };

        let device = Device::flex();
        let model = Model::new()?;
        let rc = Arc::new(build_scene_render_context(None, &[], &[], &device)?);

        let root_rc_cfg = RayCasterCfg {
            body_name: None,
            camera_name: None,
            offset: OffsetCfg::default(),
            ray_alignment: RayAlignment::Base,
            pattern: RayPatternCfg::Grid(GridPatternCfg {
                resolution: 0.5,
                size: [1.0, 1.0],
                direction: [0.0, 0.0, -1.0],
                ordering: GridOrdering::Xy,
            }),
            max_distance: 10.0,
            drift_range: [0.0, 0.0],
            update_period: 0.0,
            exclude_self_body: true,
            compute_normals: false,
            target: RayCasterTarget::TerrainAndStatic,
        };
        let root_rc =
            RayCaster::compile("rc_root", &root_rc_cfg, &model, rc.clone(), 0.02, &device)?;
        assert_eq!(root_rc.exclude_body(), Some(1));

        let mut no_excl_cfg = root_rc_cfg;
        no_excl_cfg.exclude_self_body = false;
        let no_excl_rc = RayCaster::compile(
            "rc_no_excl",
            &no_excl_cfg,
            &model,
            rc.clone(),
            0.02,
            &device,
        )?;
        assert_eq!(no_excl_rc.exclude_body(), None);

        let torso_idx = model
            .links
            .iter()
            .position(|l| l.name == "torso_link")
            .ok_or("missing torso_link")?;
        let cam_cfg = RayCasterCameraCfg {
            body_name: Some("torso_link".into()),
            camera_name: None,
            offset: CameraOffsetCfg::default(),
            pattern: PinholeCameraPatternCfg {
                focal_length: 24.0,
                horizontal_aperture: 20.955,
                vertical_aperture: None,
                horizontal_aperture_offset: 0.0,
                vertical_aperture_offset: 0.0,
                width: 4,
                height: 4,
            },
            data_types: vec![CameraDataType::DistanceToImagePlane],
            min_distance: 0.0,
            max_distance: 10.0,
            depth_clipping_behavior: DepthClippingBehavior::Max,
            drift_range: [0.0, 0.0],
            rot_noise_deg: [0.0; 3],
            depth_noise: 0.0,
            dropout_prob: 0.0,
            delay_steps: 0,
            update_period: 0.0,
            exclude_self_body: true,
            target: RayCasterTarget::TerrainAndStatic,
        };
        let cam = RayCasterCamera::compile("cam", &cam_cfg, &model, rc.clone(), 0.02, &device)?;
        assert_eq!(cam.exclude_body(), Some(i32::try_from(torso_idx + 1)?));

        let mut cam_no_excl = cam_cfg;
        cam_no_excl.exclude_self_body = false;
        let cam_off = RayCasterCamera::compile("cam_off", &cam_no_excl, &model, rc, 0.02, &device)?;
        assert_eq!(cam_off.exclude_body(), None);
        Ok(())
    }

    #[test]
    fn dynamic_robot_mesh_raycast_tracks_motion_and_respects_exclude_self_body() -> TestResult {
        use crate::scene::{RigidObjectCfg, RigidObjectShape, SCENE_GROUP_ROBOT};
        use crate::sensors::{
            GridOrdering, GridPatternCfg, OffsetCfg, RayAlignment, RayCasterCfg, RayCasterTarget,
            RayPatternCfg,
        };
        use surprise_engine::RayGeom;
        use surprise_model::{GeomType, MeshData};

        let device = Device::flex();
        let mut model = Model::new()?;
        let torso_idx = model
            .links
            .iter()
            .position(|l| l.name == "torso_link")
            .ok_or("missing torso_link")?;
        let torso_body = torso_idx + 1;

        // Attach a self-occluding sphere on root body (body 1) right in front of the root origin,
        // and a dynamic triangle-mesh cube on torso_link (torso_body) 0.5m in front of torso (+X).
        let cube_xy = 0.15_f64;
        let cube_z = 0.60_f64;
        let mesh = MeshData {
            name: "torso_shield".into(),
            vert: vec![
                [-cube_xy, -cube_xy, -cube_z],
                [cube_xy, -cube_xy, -cube_z],
                [cube_xy, cube_xy, -cube_z],
                [-cube_xy, cube_xy, -cube_z],
                [-cube_xy, -cube_xy, cube_z],
                [cube_xy, -cube_xy, cube_z],
                [cube_xy, cube_xy, cube_z],
                [-cube_xy, cube_xy, cube_z],
            ],
            face: vec![
                [4, 5, 6],
                [4, 6, 7],
                [0, 3, 2],
                [0, 2, 1],
                [0, 1, 5],
                [0, 5, 4],
                [3, 7, 6],
                [3, 6, 2],
                [0, 4, 7],
                [0, 7, 3],
                [1, 2, 6],
                [1, 6, 5],
            ],
        };
        model.render_meshes.push(mesh);
        model.render_geoms.push(RayGeom {
            kind: GeomType::Sphere,
            body: 1, // root link (pelvis)
            pos: [0.35, 0.0, 0.0],
            quat: [1.0, 0.0, 0.0, 0.0],
            size: [0.10, 0.0, 0.0],
            rbound: 0.10,
            group: SCENE_GROUP_ROBOT,
            dataid: -1,
        });
        model.render_geoms.push(RayGeom {
            kind: GeomType::Mesh,
            body: torso_body,
            pos: [0.80, 0.0, 0.0],
            quat: [1.0, 0.0, 0.0, 0.0],
            size: [1.0; 3],
            rbound: 0.70,
            group: SCENE_GROUP_ROBOT,
            dataid: 0,
        });

        let single_forward_ray = |target: RayCasterTarget, exclude_self_body: bool| RayCasterCfg {
            body_name: None, // mounted on root (body 1)
            camera_name: None,
            offset: OffsetCfg {
                pos: [0.0, 0.0, 0.0],
                rot: [1.0, 0.0, 0.0, 0.0],
            },
            ray_alignment: RayAlignment::Base,
            pattern: RayPatternCfg::Grid(GridPatternCfg {
                resolution: 0.02,
                size: [0.02, 0.02],
                direction: [1.0, 0.0, 0.0],
                ordering: GridOrdering::Xy,
            }),
            max_distance: 5.0,
            drift_range: [0.0, 0.0],
            update_period: 0.0,
            exclude_self_body,
            compute_normals: false,
            target,
        };

        // 1. TerrainAndStatic ignores robot geoms and does NOT require dynamic RayPose.
        let mut static_cfg = InteractiveSceneCfg::single_robot().with_ray_caster(
            "static_rc",
            single_forward_ray(RayCasterTarget::TerrainAndStatic, true),
        );
        static_cfg.upsert_rigid_object(RigidObjectCfg {
            name: "wall".into(),
            shape: RigidObjectShape::Box {
                half_extents: [0.1, 2.0, 2.0],
            },
            init_pos: [3.0, 0.0, 1.0],
            init_quat: [1.0, 0.0, 0.0, 0.0],
            is_static: true,
            mass: 1.0,
        });
        let static_scene =
            InteractiveScene::compile(&static_cfg, &model, None, None, 0.02, &device)?;
        assert!(!static_scene.needs_dynamic_ray_pose());
        let q_stand = standing_qpos(&model, 1, 0.0, &device);
        let v_zero = zero_qvel(&model, 1, &device);
        let st_static = static_scene.reset(&q_stand, &v_zero, false, Key::seed(1))?;
        let d_static = floats(
            st_static
                .data
                .ray_caster(Some("static_rc"))
                .ok_or("missing static_rc")?
                .distances
                .clone(),
        )?;
        // Hits static wall at x = 3.0 - 0.1 = 2.9m, ignoring robot geoms at x = 0.35 and 0.80.
        assert!(
            (d_static[0] - 2.9).abs() < 1e-2,
            "expected wall at 2.9m, got {}",
            d_static[0]
        );

        // 2. RayCasterTarget::All with exclude_self_body=true vs false:
        //    - exclude_self_body=true skips body 1's sphere at x=0.35 and hits body torso's mesh
        //      (centered at torso_x + 0.80, front face at ~0.65m).
        //    - exclude_self_body=false hits body 1's own sphere at x = 0.35 - 0.10 = 0.25m.
        let mut dyn_cfg = InteractiveSceneCfg::single_robot()
            .with_ray_caster("excl_on", single_forward_ray(RayCasterTarget::All, true))
            .with_ray_caster("excl_off", single_forward_ray(RayCasterTarget::All, false));
        // Add a wall at x=3.0 so miss would be 2.9m.
        dyn_cfg.upsert_rigid_object(RigidObjectCfg {
            name: "wall".into(),
            shape: RigidObjectShape::Box {
                half_extents: [0.1, 2.0, 2.0],
            },
            init_pos: [3.0, 0.0, 1.0],
            init_quat: [1.0, 0.0, 0.0, 0.0],
            is_static: true,
            mass: 1.0,
        });
        let dyn_scene = InteractiveScene::compile(&dyn_cfg, &model, None, None, 0.02, &device)?;
        assert!(dyn_scene.needs_dynamic_ray_pose());

        // Batch of 2 worlds: world 0 has robot at x=0, world 1 has robot translated to x=1.0
        // (both robots should see their own torso mesh at the exact same relative distance ~0.65m,
        // proving per-world dynamic RayPose updates!).
        let mut q2_data = floats(standing_qpos(&model, 2, 0.0, &device))?;
        let nq = model.qpos();
        q2_data[nq] = 1.0; // world 1 shifted +1m in X
        let q2 = Tensor::from_data(TensorData::new(q2_data, [2, nq]), &device);
        let v2 = zero_qvel(&model, 2, &device);

        // Elevate torso ray origin to match torso link height in local root frame so the ray
        // passes straight through the torso mesh.
        let st_dyn = dyn_scene.reset(&q2, &v2, false, Key::seed(2))?;
        let d_off = floats(
            st_dyn
                .data
                .ray_caster(Some("excl_off"))
                .ok_or("missing excl_off")?
                .distances
                .clone(),
        )?;
        let d_on = floats(
            st_dyn
                .data
                .ray_caster(Some("excl_on"))
                .ok_or("missing excl_on")?
                .distances
                .clone(),
        )?;
        // excl_off hits root's own sphere at ~0.25m in BOTH worlds (4 rays per world).
        let nr = 4;
        assert!(
            (d_off[0] - 0.25).abs() < 0.02 && (d_off[nr] - 0.25).abs() < 0.02,
            "expected self-hit near 0.25m in both worlds, got {d_off:?}"
        );
        // excl_on skips root's sphere and hits torso_link's dynamic mesh at ~0.65m in BOTH worlds
        // (despite world 1 being shifted +1.0m in X relative to the static wall at x=3.0).
        assert!(
            (d_on[0] - 0.65).abs() < 0.06 && (d_on[nr] - 0.65).abs() < 0.06,
            "expected dynamic torso mesh hit near 0.65m in both worlds, got {d_on:?}"
        );
        assert!(
            (d_on[0] - d_on[nr]).abs() < 1e-3,
            "both worlds should observe identical body-relative distance to torso mesh: {d_on:?}"
        );
        // Verify entity views on InteractiveScene.
        let art = dyn_scene.articulation(None).ok_or("missing articulation")?;
        assert_eq!(art.name(), "robot");
        assert_eq!(art.num_joints(), model.joints());
        assert_eq!(art.num_bodies(), model.links.len());
        assert!(!art.find_bodies("torso").is_empty());
        assert!(!art.find_joints("knee").is_empty());
        let wall = dyn_scene.rigid_object("wall").ok_or("missing wall")?;
        assert!(wall.is_static());
        assert_eq!(wall.init_pos(), [3.0, 0.0, 1.0]);
        Ok(())
    }

    #[test]
    fn unified_namespace_rejects_sensor_colliding_with_entity() {
        let cfg = InteractiveSceneCfg::single_robot()
            .with_sensor("robot", SensorCfg::Imu(ImuCfg::default()));
        assert!(matches!(
            cfg.validate(),
            Err(Error::DuplicateName {
                kind: "scene entity",
                ..
            })
        ));
    }

    #[test]
    fn retain_sensors_releases_unused_render_context_and_body_kinematics() -> TestResult {
        use crate::sensors::{
            GridOrdering, GridPatternCfg, OffsetCfg, RayAlignment, RayCasterCfg, RayCasterTarget,
            RayPatternCfg,
        };
        use std::collections::BTreeSet;

        let device = Device::flex();
        let model = Model::new()?;
        let mut cfg = InteractiveSceneCfg::single_robot()
            .with_sensor("imu", SensorCfg::Imu(ImuCfg::default()))
            .with_ray_caster(
                "dyn_rc",
                RayCasterCfg {
                    body_name: None,
                    camera_name: None,
                    offset: OffsetCfg::default(),
                    ray_alignment: RayAlignment::Base,
                    pattern: RayPatternCfg::Grid(GridPatternCfg {
                        resolution: 0.5,
                        size: [1.0, 1.0],
                        direction: [0.0, 0.0, -1.0],
                        ordering: GridOrdering::Xy,
                    }),
                    max_distance: 5.0,
                    drift_range: [0.0, 0.0],
                    update_period: 0.0,
                    exclude_self_body: true,
                    compute_normals: false,
                    target: RayCasterTarget::All,
                },
            );
        cfg.upsert_rigid_object(crate::scene::RigidObjectCfg {
            name: "cube".into(),
            shape: RigidObjectShape::Box {
                half_extents: [0.1, 0.1, 0.1],
            },
            init_pos: [1.0, 0.0, 0.5],
            init_quat: [1.0, 0.0, 0.0, 0.0],
            is_static: false,
            mass: 1.0,
        });

        let mut scene = InteractiveScene::compile(&cfg, &model, None, None, 0.02, &device)?;
        assert!(scene.render_context().is_some());
        assert!(scene.needs_dynamic_ray_pose());

        let keep: BTreeSet<String> = ["imu".to_owned()].into_iter().collect();
        assert_eq!(scene.retain_sensors(&keep), 1);
        assert!(scene.render_context().is_none());
        assert!(!scene.needs_dynamic_ray_pose());
        Ok(())
    }

    #[test]
    fn multi_entity_scene_state_env_origins_and_dynamic_rigid_raycast() -> TestResult {
        use crate::scene::RigidObjectCfg;
        use crate::sensors::{
            GridOrdering, GridPatternCfg, OffsetCfg, RayAlignment, RayCasterCfg, RayCasterTarget,
            RayPatternCfg,
        };
        use crate::terrains::TerrainGeometry;

        let device = Device::flex();
        let model = Model::new()?;
        let terrain_cfg = GeneratedTerrain {
            geometry: TerrainGeometry::HeightField {
                nrow: 3,
                ncol: 3,
                size: [4.0, 4.0, 1.0, 0.1],
                pos: [0.0, 0.0, 0.0],
                data: vec![0.0; 9],
            },
            spawns: vec![[0.0, 0.0, 0.0], [2.0, -1.0, 0.5]],
        };
        let mut cfg = InteractiveSceneCfg::single_robot().with_ray_caster(
            "front_ray",
            RayCasterCfg {
                body_name: None,
                camera_name: None,
                offset: OffsetCfg::default(),
                ray_alignment: RayAlignment::Base,
                pattern: RayPatternCfg::Grid(GridPatternCfg {
                    resolution: 0.02,
                    size: [0.02, 0.02],
                    direction: [1.0, 0.0, 0.0],
                    ordering: GridOrdering::Xy,
                }),
                max_distance: 5.0,
                drift_range: [0.0, 0.0],
                update_period: 0.0,
                exclude_self_body: true,
                compute_normals: false,
                target: RayCasterTarget::All,
            },
        );
        cfg.upsert_rigid_object(RigidObjectCfg {
            name: "table".into(),
            shape: RigidObjectShape::Box {
                half_extents: [0.2, 0.2, 0.2],
            },
            init_pos: [4.0, 0.0, 0.8],
            init_quat: [1.0, 0.0, 0.0, 0.0],
            is_static: true,
            mass: 0.0,
        });
        cfg.upsert_rigid_object(RigidObjectCfg {
            name: "cube".into(),
            shape: RigidObjectShape::Box {
                half_extents: [0.15, 0.30, 0.60],
            },
            init_pos: [1.0, 0.0, 0.8],
            init_quat: [1.0, 0.0, 0.0, 0.0],
            is_static: false,
            mass: 1.5,
        });

        let scene =
            InteractiveScene::compile(&cfg, &model, None, Some(terrain_cfg), 0.02, &device)?;
        assert_eq!(scene.total_qpos(), model.qpos() + 7);
        assert_eq!(scene.total_qvel(), model.qvel() + 6);
        assert_eq!(scene.total_bodies(), 1 + model.links.len() + 1);
        assert!(scene.has_dynamic_rigid_objects());
        assert!(scene.needs_dynamic_ray_pose());

        let origins = scene.env_origins(2, &[0, 1]);
        let orig_v = floats(origins.clone())?;
        assert_eq!(orig_v, vec![0.0, 0.0, 0.0, 2.0, -1.0, 0.5]);

        // World 0: robot at (0,0,z), cube at x=1.0 -> hit distance = 1.0 - 0.15 = 0.85m.
        // World 1: robot at (0,0,z), cube at x=1.8 -> hit distance = 1.8 - 0.15 = 1.65m.
        let robot_q = floats(standing_qpos(&model, 2, 0.0, &device))?;
        let nq_r = model.qpos();
        let mut full_q = Vec::with_capacity(2 * scene.total_qpos());
        full_q.extend_from_slice(&robot_q[..nq_r]);
        full_q.extend_from_slice(&[1.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0]);
        full_q.extend_from_slice(&robot_q[nq_r..]);
        full_q.extend_from_slice(&[1.8, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0]);
        let qpos = Tensor::from_data(TensorData::new(full_q, [2, scene.total_qpos()]), &device);
        let qvel = Tensor::zeros([2, scene.total_qvel()], &device);

        let st = scene.reset(&qpos, &qvel, false, Key::seed(9))?;
        let dists = floats(
            st.data
                .ray_caster(Some("front_ray"))
                .ok_or("missing front_ray")?
                .distances
                .clone(),
        )?;
        assert!(
            (dists[0] - 0.85).abs() < 0.02,
            "world 0 dynamic cube hit mismatch: {}",
            dists[0]
        );
        assert!(
            (dists[4] - 1.65).abs() < 0.02,
            "world 1 dynamic cube hit mismatch: {}",
            dists[4]
        );

        // Unified get_state(is_relative=true) & apply_state(env_ids=Some(&[1]), is_relative=true) round-trip.
        let rel_state = scene.get_state(&qpos, &qvel, Some(&origins), true)?;
        assert!(rel_state.articulations.contains_key("robot"));
        assert!(rel_state.rigid_objects.contains_key("cube"));
        assert!(!rel_state.rigid_objects.contains_key("table"));
        let cube_rel = floats(rel_state.rigid_objects["cube"].root_pose.clone())?;
        // World 1 cube world pos (1.8, 0, 0.8) - origin (2.0, -1.0, 0.5) = (-0.2, 1.0, 0.3).
        assert!((cube_rel[7] - (-0.2)).abs() < 1e-5);
        assert!((cube_rel[8] - 1.0).abs() < 1e-5);
        assert!((cube_rel[9] - 0.3).abs() < 1e-5);

        let (restored_q, _) = scene.apply_state(
            &rel_state,
            Tensor::zeros([2, scene.total_qpos()], &device),
            qvel.clone(),
            Some(&[1]),
            Some(&origins),
            true,
        )?;
        let rq = floats(restored_q)?;
        let w1_cube_off = scene.total_qpos() + nq_r;
        // World 0 stayed zero, world 1 restored exact cube world position (1.8, 0.0, 0.8).
        assert_eq!(rq[nq_r], 0.0);
        assert!((rq[w1_cube_off] - 1.8).abs() < 1e-5);
        assert!((rq[w1_cube_off + 1] - 0.0).abs() < 1e-5);
        assert!((rq[w1_cube_off + 2] - 0.8).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn frame_transformer_computes_se3_relative_transforms_and_bptt_grads() -> TestResult {
        use crate::scene::RigidObjectCfg;
        use crate::sensors::{FrameCfg, FrameTransformerCfg, OffsetCfg};

        let device = Device::flex();
        let model = Model::new()?;
        let s = std::f32::consts::FRAC_1_SQRT_2;
        // Source: root body rotated +90 deg around Z (sensor +X -> world +Y, sensor +Y -> world -X).
        // Targets:
        //   0: dynamic rigid object "cube" (with +0.1m local Z offset)
        //   1: robot link "torso_link"
        let mut cfg = InteractiveSceneCfg::single_robot().with_frame_transformer(
            "ee_frames",
            FrameTransformerCfg {
                source_body: None,
                source_frame_offset: OffsetCfg {
                    pos: [0.0, 0.0, 0.0],
                    rot: [s, 0.0, 0.0, s],
                },
                target_frames: vec![
                    FrameCfg::body("cube")
                        .with_name("cube_top")
                        .with_offset(OffsetCfg {
                            pos: [0.0, 0.0, 0.1],
                            rot: [1.0, 0.0, 0.0, 0.0],
                        }),
                    FrameCfg::body("torso_link"),
                ],
            },
        );
        cfg.upsert_rigid_object(RigidObjectCfg {
            name: "cube".into(),
            shape: RigidObjectShape::Box {
                half_extents: [0.1, 0.1, 0.1],
            },
            init_pos: [0.0, 2.0, 0.5],
            init_quat: [1.0, 0.0, 0.0, 0.0],
            is_static: false,
            mass: 1.0,
        });

        let scene = InteractiveScene::compile(&cfg, &model, None, None, 0.02, &device)?;
        assert!(scene.has_frame_transformer(Some("ee_frames")));
        assert_eq!(scene.frame_transformer_num_targets(Some("ee_frames")), 2);
        assert!(scene.has_differentiable_kinematics());

        // Robot at (0, 0, z_stand), identity root quat; cube at (0, 2.0, z_stand + 0.4).
        let robot_q = floats(standing_qpos(&model, 1, 0.0, &device))?;
        let z_stand = robot_q[2];
        let mut full_q = robot_q;
        full_q.extend_from_slice(&[0.0, 2.0, z_stand + 0.4, 1.0, 0.0, 0.0, 0.0]);
        let qpos = Tensor::from_data(TensorData::new(full_q, [1, scene.total_qpos()]), &device);
        let qvel = Tensor::zeros([1, scene.total_qvel()], &device);

        let st0 = scene.reset(&qpos, &qvel, false, Key::seed(42))?;
        let ft = st0
            .data
            .frame_transformer(Some("ee_frames"))
            .ok_or("missing ee_frames")?;
        assert_eq!(ft.target_frame_names, vec!["cube_top", "torso_link"]);

        // cube_top world pos = (0, 2.0, z_stand + 0.5).
        // Delta from source (0, 0, z_stand) in world = (0, 2.0, 0.5).
        // Source is rotated +90° around Z => R_src^T * (0, 2.0, 0.5) = (2.0, 0.0, 0.5)!
        let rel_pos = floats(ft.target_pos_source.clone().reshape([2, 3]))?;
        assert!((rel_pos[0] - 2.0).abs() < 1e-4, "rel_pos={rel_pos:?}");
        assert!(rel_pos[1].abs() < 1e-4, "rel_pos={rel_pos:?}");
        assert!((rel_pos[2] - 0.5).abs() < 1e-4, "rel_pos={rel_pos:?}");

        // Verify BPTT differentiability through recompute_kinematic_readings into BOTH robot root
        // AND dynamic cube qpos!
        let q_leaf = qpos.inner().autodiff().require_grad();
        let v_leaf = qvel.inner().autodiff().require_grad();
        let diff_data = scene.recompute_kinematic_readings(
            &st0,
            &q_leaf,
            &v_leaf,
            &st0.data,
            None,
            false,
            Key::seed(43),
        )?;
        let ft_diff = diff_data
            .frame_transformer(Some("ee_frames"))
            .ok_or("missing diff ee_frames")?;
        let loss = ft_diff.target_pos_source.clone().sum();
        let grads = loss.backward();
        let gq = floats(q_leaf.grad(&grads).ok_or("missing qpos grad")?)?;
        let cube_q_start = model.qpos();
        // d(rel_x)/d(cube_y) = +1.0, d(rel_z)/d(cube_z) = +1.0, d(rel_x)/d(root_y) = -1.0!
        assert!((gq[cube_q_start + 1] - 1.0).abs() < 1e-4);
        assert!((gq[cube_q_start + 2] - 1.0).abs() < 1e-4);
        assert!(gq[1].abs() > 0.5);

        // Verify glob/regex pattern expansion in FrameCfg matches both left & right ankles.
        let pat_cfg = InteractiveSceneCfg::single_robot().with_frame_transformer(
            "ankles",
            FrameTransformerCfg {
                source_body: None,
                source_frame_offset: OffsetCfg::default(),
                target_frames: vec![FrameCfg::body(".*_ankle_roll_link")],
            },
        );
        let pat_scene = InteractiveScene::compile(&pat_cfg, &model, None, None, 0.02, &device)?;
        assert_eq!(pat_scene.frame_transformer_num_targets(Some("ankles")), 2);
        Ok(())
    }

    fn run_tiled_camera_multimodal_check(device: &Device) -> TestResult {
        use crate::envs::mdp::observations::{
            FUNC_TILED_CAMERA_DEPTH, FUNC_TILED_CAMERA_INSTANCE, FUNC_TILED_CAMERA_RGB,
            FUNC_TILED_CAMERA_SEMANTIC,
        };
        use crate::envs::vec_env::ObsModality;
        use crate::managers::action_cfg::ActionManagerCfg;
        use crate::managers::action_manager::ActionManager;
        use crate::managers::command_manager::CommandManager;
        use crate::managers::term_registry::{CompileContext, SensorUsage, compile_obs_term_full};
        use crate::scene::RigidObjectCfg;
        use crate::sensors::{
            CameraConvention, CameraOffsetCfg, PinholeCameraPatternCfg, RayCasterTarget,
            SEMANTIC_BACKGROUND, SEMANTIC_DYNAMIC_OBJECT, SEMANTIC_STATIC_OBJECT, SEMANTIC_TERRAIN,
            TiledCameraCfg, TiledCameraData, TiledCameraModality,
        };

        let model = Model::new()?;
        // Forward-looking pinhole camera mounted on root looking along +X (World convention).
        let mut cam_cfg = TiledCameraCfg {
            pattern: PinholeCameraPatternCfg {
                width: 9,
                height: 7,
                focal_length: 24.0,
                horizontal_aperture: 24.0,
                vertical_aperture: None,
                horizontal_aperture_offset: 0.0,
                vertical_aperture_offset: 0.0,
            },
            offset: CameraOffsetCfg {
                pos: [0.3, 0.0, 0.2],
                rot: [1.0, 0.0, 0.0, 0.0],
                convention: CameraConvention::World,
            },
            max_distance: 20.0,
            target: RayCasterTarget::All,
            data_types: vec![
                TiledCameraModality::Rgb,
                TiledCameraModality::DistanceToImagePlane,
                TiledCameraModality::DistanceToCamera,
                TiledCameraModality::Normals,
                TiledCameraModality::SemanticSegmentation,
                TiledCameraModality::InstanceSegmentation,
            ],
            ..TiledCameraCfg::default()
        };
        cam_cfg.exclude_self_body = true;

        let mut cfg = InteractiveSceneCfg::single_robot().with_tiled_camera("head_cam", cam_cfg);
        // Static wall at x = 6.0 (half-thickness 0.2 -> front face at x = 5.8).
        cfg.upsert_rigid_object(RigidObjectCfg {
            name: "wall".into(),
            shape: RigidObjectShape::Box {
                half_extents: [0.2, 4.0, 2.0],
            },
            init_pos: [6.0, 0.0, 2.0],
            init_quat: [1.0, 0.0, 0.0, 0.0],
            is_static: true,
            mass: 0.0,
        });
        // Dynamic cube (world 0 places it right in front of the camera at x = 2.5,
        // world 1 moves it off to the side at y = 10.0 so world 1 sees the static wall).
        cfg.upsert_rigid_object(RigidObjectCfg {
            name: "cube".into(),
            shape: RigidObjectShape::Box {
                half_extents: [0.5, 0.5, 0.5],
            },
            init_pos: [2.5, 0.0, 1.0],
            init_quat: [1.0, 0.0, 0.0, 0.0],
            is_static: false,
            mass: 1.0,
        });

        let mut scene = InteractiveScene::compile(&cfg, &model, None, None, 0.02, device)?;
        assert!(scene.has_tiled_camera(Some("head_cam")));
        assert_eq!(scene.tiled_camera_shape(Some("head_cam")), Some([7, 9]));
        assert!(scene.needs_dynamic_ray_pose());

        let robot_q = floats(standing_qpos(&model, 1, 0.0, device))?;
        let z_stand = robot_q[2];
        let cam_z = z_stand + 0.2;
        let mut batch_q = Vec::with_capacity(2 * scene.total_qpos());
        // World 0: cube directly ahead at x = 2.5 (front face at x = 2.0; camera at x = 0.3 => d = 1.7m).
        batch_q.extend_from_slice(&robot_q);
        batch_q.extend_from_slice(&[2.5, 0.0, cam_z, 1.0, 0.0, 0.0, 0.0]);
        // World 1: cube far to the side -> center pixel hits static wall at x = 5.8 (d = 5.5m).
        batch_q.extend_from_slice(&robot_q);
        batch_q.extend_from_slice(&[2.5, 10.0, cam_z, 1.0, 0.0, 0.0, 0.0]);

        let qpos = Tensor::from_data(TensorData::new(batch_q, [2, scene.total_qpos()]), device);
        let qvel = Tensor::zeros([2, scene.total_qvel()], device);

        let st = scene.reset(&qpos, &qvel, false, Key::seed(7))?;
        let cam = st
            .data
            .tiled_camera(Some("head_cam"))
            .ok_or("missing head_cam reading")?;

        let rgb = cam.rgb.as_ref().ok_or("missing rgb")?;
        let depth_plane = cam
            .distance_to_image_plane
            .as_ref()
            .ok_or("missing distance_to_image_plane")?;
        let depth_cam = cam
            .distance_to_camera
            .as_ref()
            .ok_or("missing distance_to_camera")?;
        let normals = cam.normals_w.as_ref().ok_or("missing normals_w")?;
        let sem = cam
            .semantic_segmentation
            .as_ref()
            .ok_or("missing semantic_segmentation")?;
        let inst = cam
            .instance_segmentation
            .as_ref()
            .ok_or("missing instance_segmentation")?;

        assert_eq!(rgb.dims(), [2, 7, 9, 3]);
        assert_eq!(depth_plane.dims(), [2, 7, 9, 1]);
        assert_eq!(depth_cam.dims(), [2, 7, 9, 1]);
        assert_eq!(normals.dims(), [2, 7, 9, 3]);
        assert_eq!(sem.dims(), [2, 7, 9, 1]);
        assert_eq!(inst.dims(), [2, 7, 9, 1]);

        let h = 7;
        let w = 9;
        let center_px = (h / 2) * w + (w / 2);
        let d_plane = floats(depth_plane.clone().reshape([2, h * w]))?;
        let sem_vals: Vec<i32> = sem
            .clone()
            .reshape([2 * h * w])
            .try_into_data()?
            .try_into_vec_as::<i32>()?;
        let inst_vals: Vec<i32> = inst
            .clone()
            .reshape([2 * h * w])
            .try_into_data()?
            .try_into_vec_as::<i32>()?;
        let rgb_vals = floats(rgb.clone().reshape([2, h * w * 3]))?;

        // World 0 center pixel hits dynamic cube front face (x = 2.0, camera x = 0.3 => d = 1.7m).
        let d0 = d_plane[center_px];
        assert!((d0 - 1.7).abs() < 0.05, "world 0 center depth={d0}");
        assert_eq!(sem_vals[center_px], SEMANTIC_DYNAMIC_OBJECT);
        assert!(
            inst_vals[center_px] >= 2000,
            "inst0={}",
            inst_vals[center_px]
        );

        // World 1 center pixel hits static wall front face (x = 5.8, camera x = 0.3 => d = 5.5m).
        let w1_center = h * w + center_px;
        let d1 = d_plane[w1_center];
        assert!((d1 - 5.5).abs() < 0.05, "world 1 center depth={d1}");
        assert_eq!(sem_vals[w1_center], SEMANTIC_STATIC_OBJECT);
        assert_ne!(inst_vals[center_px], inst_vals[w1_center]);

        // Every RGB channel is finite and clamped in [0, 1].
        for &c in &rgb_vals {
            assert!(c.is_finite() && (0.0..=1.0).contains(&c), "bad rgb={c}");
        }
        // Known semantic IDs are valid.
        for &id in &sem_vals {
            assert!(
                matches!(
                    id,
                    SEMANTIC_BACKGROUND
                        | SEMANTIC_TERRAIN
                        | SEMANTIC_STATIC_OBJECT
                        | SEMANTIC_DYNAMIC_OBJECT
                ) || id == crate::sensors::SEMANTIC_ROBOT,
                "unexpected semantic id {id}"
            );
        }

        // Tiled mosaic packs [2, 7, 9, 3] into [7, 18, 3] (2 cols) and [14, 9, 3] (1 col).
        assert_eq!(TiledCameraData::tile_mosaic(rgb, 2).dims(), [7, 18, 3]);
        assert_eq!(TiledCameraData::tile_mosaic(rgb, 1).dims(), [14, 9, 3]);

        // Verify built-in observation terms compile with structured ObsModality & track sensor usage.
        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, device)?;
        let commands = CommandManager::new();
        let extras = BTreeMap::new();
        let usage = SensorUsage::new();
        let ctx = CompileContext {
            model: &model,
            device,
            active_entity_name: "robot",
            actions: &actions,
            scene: &scene,
            terrain: None,
            commands: &commands,
            dt: 0.02,
            extras: &extras,
            sensor_usage: Some(&usage),
        };
        let m_rgb = compile_obs_term_full(
            &ctx,
            FUNC_TILED_CAMERA_RGB,
            &serde_json::json!({ "sensor": "head_cam" }),
        )?;
        assert_eq!(m_rgb.modality, ObsModality::RgbImage);
        assert_eq!(m_rgb.shape, vec![7, 9, 3]);
        assert_eq!(m_rgb.dim, 7 * 9 * 3);

        let m_depth = compile_obs_term_full(
            &ctx,
            FUNC_TILED_CAMERA_DEPTH,
            &serde_json::json!({ "sensor": "head_cam" }),
        )?;
        assert_eq!(m_depth.modality, ObsModality::DepthImage);
        assert_eq!(m_depth.shape, vec![7, 9]);

        let m_sem = compile_obs_term_full(
            &ctx,
            FUNC_TILED_CAMERA_SEMANTIC,
            &serde_json::json!({ "sensor": "head_cam" }),
        )?;
        assert_eq!(m_sem.modality, ObsModality::SemanticSegmentation);
        assert_eq!(m_sem.shape, vec![7, 9, 1]);

        let m_inst = compile_obs_term_full(
            &ctx,
            FUNC_TILED_CAMERA_INSTANCE,
            &serde_json::json!({ "sensor": "head_cam" }),
        )?;
        assert_eq!(m_inst.modality, ObsModality::InstanceSegmentation);
        assert_eq!(m_inst.shape, vec![7, 9, 1]);

        assert!(usage.into_inner().contains("head_cam"));

        // Pruning head_cam releases RenderContext and BodyPoseKinematics.
        let pruned = scene.retain_sensors(&std::collections::BTreeSet::new());
        assert_eq!(pruned, 1);
        assert!(scene.render_context().is_none());
        assert!(!scene.needs_dynamic_ray_pose());
        Ok(())
    }

    #[test]
    fn tiled_camera_renders_multimodal_batched_scene_cpu_and_metal() -> TestResult {
        // Always verify on Flex CPU backend.
        run_tiled_camera_multimodal_check(&Device::flex())?;
        // Also verify on Apple Metal GPU backend when available.
        let gpu = Device::default();
        if gpu != Device::flex() {
            run_tiled_camera_multimodal_check(&gpu)?;
        }
        Ok(())
    }
}
