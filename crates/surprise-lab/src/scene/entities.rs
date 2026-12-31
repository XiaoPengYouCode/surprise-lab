//! Runtime scene entity views ([`ArticulationView`] and [`RigidObjectView`]) owned by
//! [`crate::scene::InteractiveScene`].

use crate::assets::Model;
use crate::scene::{ArticulationCfg, RigidObjectCfg, RigidObjectShape, SCENE_GROUP_STATIC};
use crate::utils::geometry::{part, unit_root};
use burn::tensor::Tensor;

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
}

impl ArticulationView {
    #[must_use]
    pub fn from_model(cfg: &ArticulationCfg, model: &Model) -> Self {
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
        part(qpos, 0, 3)
    }

    /// Extracts normalized root world quaternion `[N, 4]` (`wxyz`) from `qpos`.
    #[must_use]
    pub fn root_quat_w(&self, qpos: &Tensor<2>) -> Tensor<2> {
        unit_root(qpos)
    }

    /// Extracts joint positions `[N, num_joints]` from `qpos`.
    #[must_use]
    pub fn joint_pos(&self, qpos: &Tensor<2>) -> Tensor<2> {
        part(qpos, 7, self.num_joints)
    }

    /// Extracts root world linear velocity `[N, 3]` from `qvel`.
    #[must_use]
    pub fn root_lin_vel_w(&self, qvel: &Tensor<2>) -> Tensor<2> {
        part(qvel, 0, 3)
    }

    /// Extracts root body-frame angular velocity `[N, 3]` from `qvel`.
    #[must_use]
    pub fn root_ang_vel_b(&self, qvel: &Tensor<2>) -> Tensor<2> {
        part(qvel, 3, 3)
    }

    /// Extracts joint velocities `[N, num_joints]` from `qvel`.
    #[must_use]
    pub fn joint_vel(&self, qvel: &Tensor<2>) -> Tensor<2> {
        part(qvel, 6, self.num_joints)
    }
}

/// Compiled runtime handle for a named rigid object in [`crate::scene::InteractiveScene`].
#[derive(Clone, Debug)]
pub struct RigidObjectView {
    name: String,
    shape: RigidObjectShape,
    is_static: bool,
    init_pos: [f32; 3],
    init_quat: [f32; 4],
    mass: f32,
    geom_group: i32,
}

impl RigidObjectView {
    #[must_use]
    pub fn from_cfg(cfg: &RigidObjectCfg) -> Self {
        Self {
            name: cfg.name.clone(),
            shape: cfg.shape,
            is_static: cfg.is_static,
            init_pos: cfg.init_pos,
            init_quat: cfg.init_quat,
            mass: cfg.mass,
            geom_group: SCENE_GROUP_STATIC,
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
}
