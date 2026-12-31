//! Runtime scene entity views ([`ArticulationView`], [`RigidObjectView`]), DOF/body layout
//! slices ([`EntitySlice`]), and unified Isaac Lab-aligned entity state snapshots
//! ([`SceneEntitiesState`]) owned by [`crate::scene::InteractiveScene`].

use crate::assets::Model;
use crate::scene::{
    ArticulationCfg, RigidObjectCfg, RigidObjectShape, SCENE_GROUP_ROBOT, SCENE_GROUP_STATIC,
};
use crate::utils::geometry::{cat, part};
use burn::tensor::Tensor;
use std::collections::BTreeMap;
use std::ops::Range;

/// Contiguous slice of engine body, `qpos`, and `qvel` indices owned by a dynamic scene entity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntitySlice {
    /// Engine body index range (`0` is world, `1..` are dynamic bodies).
    pub body_range: Range<usize>,
    /// Generalized position slice in batched `qpos` (`[N, total_qpos]`).
    pub qpos_range: Range<usize>,
    /// Generalized velocity slice in batched `qvel` (`[N, total_qvel]`).
    pub qvel_range: Range<usize>,
}

/// Snapshot of an articulation's root pose/velocity and joint positions/velocities.
#[derive(Clone)]
pub struct ArticulationState {
    /// Root pose `[N, 7]` (`[px, py, pz, qw, qx, qy, qz]`).
    pub root_pose: Tensor<2>,
    /// Root velocity `[N, 6]` (`[vx, vy, vz, wx, wy, wz]`).
    pub root_velocity: Tensor<2>,
    /// Joint positions `[N, num_joints]`.
    pub joint_position: Tensor<2>,
    /// Joint velocities `[N, num_joints]`.
    pub joint_velocity: Tensor<2>,
}

/// Snapshot of a dynamic rigid object's root pose and velocity.
#[derive(Clone)]
pub struct RigidObjectState {
    /// Root pose `[N, 7]` (`[px, py, pz, qw, qx, qy, qz]`).
    pub root_pose: Tensor<2>,
    /// Root velocity `[N, 6]` (`[vx, vy, vz, wx, wy, wz]`).
    pub root_velocity: Tensor<2>,
}

/// Unified Isaac Lab-aligned snapshot of all dynamic entities in an
/// [`crate::scene::InteractiveScene`].
#[derive(Clone, Default)]
pub struct SceneEntitiesState {
    pub articulations: BTreeMap<String, ArticulationState>,
    pub rigid_objects: BTreeMap<String, RigidObjectState>,
}

fn normalize_quat_slice(q: Tensor<2>) -> Tensor<2> {
    q.clone() / q.square().sum_dim(1).clamp_min(1e-40).sqrt()
}

/// Compiled runtime handle for a named articulation in [`crate::scene::InteractiveScene`].
#[derive(Clone, Debug)]
pub struct ArticulationView {
    name: String,
    model_id: String,
    num_joints: usize,
    num_bodies: usize,
    body_names: Vec<String>,
    joint_names: Vec<String>,
    default_joint_pos: Vec<f64>,
    init_pos: [f32; 3],
    init_quat: [f32; 4],
    slice: EntitySlice,
}

impl ArticulationView {
    #[must_use]
    pub fn from_model(cfg: &ArticulationCfg, model: &Model, slice: EntitySlice) -> Self {
        let num_joints = model.joints();
        let body_names = model.links.iter().map(|l| l.name.clone()).collect();
        let joint_names = (0..num_joints)
            .map(|i| model.joint_name(i).into_owned())
            .collect();
        Self {
            name: cfg.name.clone(),
            model_id: model.id.clone(),
            num_joints,
            num_bodies: model.links.len(),
            body_names,
            joint_names,
            default_joint_pos: model.offset.clone(),
            init_pos: cfg.init_pos,
            init_quat: cfg.init_quat,
            slice,
        }
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    #[must_use]
    pub fn num_joints(&self) -> usize {
        self.num_joints
    }

    #[must_use]
    pub fn num_bodies(&self) -> usize {
        self.num_bodies
    }

    #[must_use]
    pub fn body_names(&self) -> &[String] {
        &self.body_names
    }

    #[must_use]
    pub fn joint_names(&self) -> &[String] {
        &self.joint_names
    }

    #[must_use]
    pub fn default_joint_pos(&self) -> &[f64] {
        &self.default_joint_pos
    }

    #[must_use]
    pub fn init_pos(&self) -> [f32; 3] {
        self.init_pos
    }

    #[must_use]
    pub fn init_quat(&self) -> [f32; 4] {
        self.init_quat
    }

    #[must_use]
    pub fn slice(&self) -> &EntitySlice {
        &self.slice
    }

    /// Returns 0-based link indices whose name contains `substring` (case-insensitive).
    #[must_use]
    pub fn find_bodies(&self, substring: &str) -> Vec<usize> {
        let needle = substring.to_ascii_lowercase();
        self.body_names
            .iter()
            .enumerate()
            .filter_map(|(i, name)| name.to_ascii_lowercase().contains(&needle).then_some(i))
            .collect()
    }

    /// Returns 0-based joint indices whose name contains `substring` (case-insensitive).
    #[must_use]
    pub fn find_joints(&self, substring: &str) -> Vec<usize> {
        let needle = substring.to_ascii_lowercase();
        self.joint_names
            .iter()
            .enumerate()
            .filter_map(|(i, name)| name.to_ascii_lowercase().contains(&needle).then_some(i))
            .collect()
    }

    /// Extracts root world position `[N, 3]` from `qpos`.
    #[must_use]
    pub fn root_pos_w(&self, qpos: &Tensor<2>) -> Tensor<2> {
        part(qpos, self.slice.qpos_range.start, 3)
    }

    /// Extracts normalized root world quaternion `[N, 4]` (`wxyz`) from `qpos`.
    #[must_use]
    pub fn root_quat_w(&self, qpos: &Tensor<2>) -> Tensor<2> {
        normalize_quat_slice(part(qpos, self.slice.qpos_range.start + 3, 4))
    }

    /// Extracts joint positions `[N, num_joints]` from `qpos`.
    #[must_use]
    pub fn joint_pos(&self, qpos: &Tensor<2>) -> Tensor<2> {
        part(qpos, self.slice.qpos_range.start + 7, self.num_joints)
    }

    /// Extracts root world linear velocity `[N, 3]` from `qvel`.
    #[must_use]
    pub fn root_lin_vel_w(&self, qvel: &Tensor<2>) -> Tensor<2> {
        part(qvel, self.slice.qvel_range.start, 3)
    }

    /// Extracts root body-frame angular velocity `[N, 3]` from `qvel`.
    #[must_use]
    pub fn root_ang_vel_b(&self, qvel: &Tensor<2>) -> Tensor<2> {
        part(qvel, self.slice.qvel_range.start + 3, 3)
    }

    /// Extracts joint velocities `[N, num_joints]` from `qvel`.
    #[must_use]
    pub fn joint_vel(&self, qvel: &Tensor<2>) -> Tensor<2> {
        part(qvel, self.slice.qvel_range.start + 6, self.num_joints)
    }

    /// Extracts a typed [`ArticulationState`] snapshot from `(qpos, qvel)`.
    #[must_use]
    pub fn extract_state(
        &self,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        env_origins: Option<&Tensor<2>>,
        is_relative: bool,
    ) -> ArticulationState {
        let mut pos = self.root_pos_w(qpos);
        if is_relative && let Some(origins) = env_origins {
            pos = pos - origins.clone();
        }
        let quat = self.root_quat_w(qpos);
        ArticulationState {
            root_pose: cat(vec![pos, quat]),
            root_velocity: part(qvel, self.slice.qvel_range.start, 6),
            joint_position: self.joint_pos(qpos),
            joint_velocity: self.joint_vel(qvel),
        }
    }
}

/// Compiled runtime handle for a named static or dynamic rigid object in
/// [`crate::scene::InteractiveScene`].
#[derive(Clone, Debug)]
pub struct RigidObjectView {
    name: String,
    shape: RigidObjectShape,
    is_static: bool,
    init_pos: [f32; 3],
    init_quat: [f32; 4],
    mass: f32,
    geom_group: i32,
    body_idx: usize,
    slice: Option<EntitySlice>,
}

impl RigidObjectView {
    #[must_use]
    pub fn from_cfg(cfg: &RigidObjectCfg, slice: Option<EntitySlice>) -> Self {
        let (body_idx, geom_group) = match &slice {
            Some(s) => (s.body_range.start, SCENE_GROUP_ROBOT),
            None => (0, SCENE_GROUP_STATIC),
        };
        Self {
            name: cfg.name.clone(),
            shape: cfg.shape,
            is_static: cfg.is_static,
            init_pos: cfg.init_pos,
            init_quat: cfg.init_quat,
            mass: cfg.mass,
            geom_group,
            body_idx,
            slice,
        }
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn shape(&self) -> RigidObjectShape {
        self.shape
    }

    #[must_use]
    pub fn is_static(&self) -> bool {
        self.is_static
    }

    #[must_use]
    pub fn init_pos(&self) -> [f32; 3] {
        self.init_pos
    }

    #[must_use]
    pub fn init_quat(&self) -> [f32; 4] {
        self.init_quat
    }

    #[must_use]
    pub fn mass(&self) -> f32 {
        self.mass
    }

    #[must_use]
    pub fn geom_group(&self) -> i32 {
        self.geom_group
    }

    /// Engine body index (`0` for static world objects, `>= 1` for dynamic free bodies).
    #[must_use]
    pub fn body_idx(&self) -> usize {
        self.body_idx
    }

    /// DOF/body slice for dynamic rigid objects (`None` for static objects).
    #[must_use]
    pub fn slice(&self) -> Option<&EntitySlice> {
        self.slice.as_ref()
    }

    /// Extracts dynamic root world position `[N, 3]` from `qpos` (`None` for static objects).
    #[must_use]
    pub fn root_pos_w(&self, qpos: &Tensor<2>) -> Option<Tensor<2>> {
        let s = self.slice.as_ref()?;
        Some(part(qpos, s.qpos_range.start, 3))
    }

    /// Extracts dynamic root world quaternion `[N, 4]` (`wxyz`) from `qpos` (`None` for static).
    #[must_use]
    pub fn root_quat_w(&self, qpos: &Tensor<2>) -> Option<Tensor<2>> {
        let s = self.slice.as_ref()?;
        Some(normalize_quat_slice(part(qpos, s.qpos_range.start + 3, 4)))
    }

    /// Extracts dynamic root world linear velocity `[N, 3]` from `qvel` (`None` for static).
    #[must_use]
    pub fn root_lin_vel_w(&self, qvel: &Tensor<2>) -> Option<Tensor<2>> {
        let s = self.slice.as_ref()?;
        Some(part(qvel, s.qvel_range.start, 3))
    }

    /// Extracts dynamic root body-frame angular velocity `[N, 3]` from `qvel` (`None` for static).
    #[must_use]
    pub fn root_ang_vel_b(&self, qvel: &Tensor<2>) -> Option<Tensor<2>> {
        let s = self.slice.as_ref()?;
        Some(part(qvel, s.qvel_range.start + 3, 3))
    }

    /// Extracts a typed [`RigidObjectState`] snapshot for dynamic rigid objects (`None` for static).
    #[must_use]
    pub fn extract_state(
        &self,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        env_origins: Option<&Tensor<2>>,
        is_relative: bool,
    ) -> Option<RigidObjectState> {
        let s = self.slice.as_ref()?;
        let mut pos = part(qpos, s.qpos_range.start, 3);
        if is_relative && let Some(origins) = env_origins {
            pos = pos - origins.clone();
        }
        let quat = normalize_quat_slice(part(qpos, s.qpos_range.start + 3, 4));
        Some(RigidObjectState {
            root_pose: cat(vec![pos, quat]),
            root_velocity: part(qvel, s.qvel_range.start, 6),
        })
    }
}
