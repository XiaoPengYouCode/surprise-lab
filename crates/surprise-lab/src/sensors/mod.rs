//! Physics and ray-based sensor primitives and the unified [`Sensor`] trait.
//!
//! - [`camera`]: Batched Metal/Burn multi-modal [`TiledCamera`] (RGB, depth, normals, segmentation).
//! - [`contact_sensor`]: Normal contact force, binary mask, and ground/air timers.
//! - [`frame_transformer`]: Differentiable SE(3) relative frame transforms between bodies.
//! - [`imu`]: Differentiable virtual IMU with bias, noise, and step delay.
//! - [`ray_caster`]: 3D [`RayCaster`], [`RayCasterCamera`], and ray patterns.

pub mod camera;
mod common;
pub mod contact_sensor;
pub mod frame_transformer;
pub mod imu;
pub mod ray_caster;

pub use camera::{
    SEMANTIC_BACKGROUND, SEMANTIC_DYNAMIC_OBJECT, SEMANTIC_ROBOT, SEMANTIC_STATIC_OBJECT,
    SEMANTIC_TERRAIN, TiledCamera, TiledCameraCfg, TiledCameraData, TiledCameraModality,
    TiledCameraShadingCfg, TiledCameraState,
};
pub use common::{CameraOffsetCfg, OffsetCfg};
pub use contact_sensor::{ContactBodyFilter, ContactSensor, ContactSensorCfg, ContactSensorData};
pub use frame_transformer::{
    FrameCfg, FrameRigidBinding, FrameTransformer, FrameTransformerCfg, FrameTransformerData,
};
pub use imu::{Imu, ImuCfg, ImuData, ImuState};
pub use ray_caster::{
    BpearlPatternCfg, CameraConvention, CameraDataType, CompiledRayPattern, DepthClippingBehavior,
    GridOrdering, GridPatternCfg, LidarPatternCfg, PinholeCameraPatternCfg, RayAlignment,
    RayCaster, RayCasterCamera, RayCasterCameraCfg, RayCasterCameraData, RayCasterCameraState,
    RayCasterCfg, RayCasterData, RayCasterState, RayCasterTarget, RayPatternCfg, SCENE_GROUP_ROBOT,
    SCENE_GROUP_STATIC, SCENE_GROUP_TERRAIN, compile_pattern, convention_to_opengl_quat,
};

use crate::Result;
use crate::terrains::TerrainSampler;
use burn::tensor::{Bool, Device, Int, Tensor};
use serde::{Deserialize, Serialize};
use surprise_engine::RayPose;
use surprise_kernel::random::Key;

/// Supported sensor configurations declared on [`crate::scene::InteractiveSceneCfg`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum SensorCfg {
    Contact(ContactSensorCfg),
    FrameTransformer(FrameTransformerCfg),
    Imu(ImuCfg),
    RayCaster(RayCasterCfg),
    RayCasterCamera(RayCasterCameraCfg),
    TiledCamera(TiledCameraCfg),
}

impl SensorCfg {
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Contact(cfg) => cfg.validate(),
            Self::FrameTransformer(cfg) => cfg.validate(),
            Self::Imu(cfg) => cfg.validate(),
            Self::RayCaster(cfg) => cfg.validate(),
            Self::RayCasterCamera(cfg) => cfg.validate(),
            Self::TiledCamera(cfg) => cfg.validate(),
        }
    }

    #[must_use]
    pub fn kind_label(&self) -> &'static str {
        match self {
            Self::Contact(_) => "contact",
            Self::FrameTransformer(_) => "frame_transformer",
            Self::Imu(_) => "imu",
            Self::RayCaster(_) => "ray_caster",
            Self::RayCasterCamera(_) => "ray_caster_camera",
            Self::TiledCamera(_) => "tiled_camera",
        }
    }
}

/// Named sensor declaration inside [`crate::scene::InteractiveSceneCfg`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SensorEntryCfg {
    pub name: String,
    pub cfg: SensorCfg,
}

/// Typed output payload produced by a [`Sensor`].
#[derive(Clone)]
#[non_exhaustive]
pub enum SensorData {
    Contact(Box<ContactSensorData>),
    FrameTransformer(Box<FrameTransformerData>),
    Imu(Box<ImuData>),
    RayCaster(Box<RayCasterData>),
    RayCasterCamera(Box<RayCasterCameraData>),
    TiledCamera(Box<TiledCameraData>),
}

impl SensorData {
    #[must_use]
    pub fn contact(data: ContactSensorData) -> Self {
        Self::Contact(Box::new(data))
    }

    #[must_use]
    pub fn frame_transformer(data: FrameTransformerData) -> Self {
        Self::FrameTransformer(Box::new(data))
    }

    #[must_use]
    pub fn imu(data: ImuData) -> Self {
        Self::Imu(Box::new(data))
    }

    #[must_use]
    pub fn ray_caster(data: RayCasterData) -> Self {
        Self::RayCaster(Box::new(data))
    }

    #[must_use]
    pub fn ray_caster_camera(data: RayCasterCameraData) -> Self {
        Self::RayCasterCamera(Box::new(data))
    }

    #[must_use]
    pub fn tiled_camera(data: TiledCameraData) -> Self {
        Self::TiledCamera(Box::new(data))
    }

    #[must_use]
    pub fn detached(&self) -> Self {
        match self {
            Self::Contact(d) => Self::Contact(Box::new(d.detached())),
            Self::FrameTransformer(d) => Self::FrameTransformer(Box::new(d.detached())),
            Self::Imu(d) => Self::Imu(Box::new(d.detached())),
            Self::RayCaster(d) => Self::RayCaster(Box::new(d.detached())),
            Self::RayCasterCamera(d) => Self::RayCasterCamera(Box::new(d.detached())),
            Self::TiledCamera(d) => Self::TiledCamera(Box::new(d.detached())),
        }
    }

    #[must_use]
    pub fn splice(self, mask: &Tensor<1, Bool>, mask_2d: &Tensor<2, Bool>, reset: &Self) -> Self {
        match (self, reset) {
            (Self::Contact(c), Self::Contact(r)) => Self::Contact(Box::new(c.splice(mask_2d, r))),
            (Self::FrameTransformer(c), Self::FrameTransformer(r)) => {
                Self::FrameTransformer(Box::new(c.splice(mask, mask_2d, r)))
            }
            (Self::Imu(c), Self::Imu(r)) => Self::Imu(Box::new(c.splice(mask_2d, r))),
            (Self::RayCaster(c), Self::RayCaster(r)) => {
                Self::RayCaster(Box::new(c.splice(mask, r)))
            }
            (Self::RayCasterCamera(c), Self::RayCasterCamera(r)) => {
                Self::RayCasterCamera(Box::new(c.splice(mask, r)))
            }
            (Self::TiledCamera(c), Self::TiledCamera(r)) => {
                Self::TiledCamera(Box::new(c.splice(mask, mask_2d, r)))
            }
            (other, _) => other,
        }
    }

    #[must_use]
    pub fn merge_subset(self, sub: &Self, gather_idx: &Tensor<1, Int>) -> Self {
        match (self, sub) {
            (Self::Contact(c), Self::Contact(r)) => {
                Self::Contact(Box::new(c.merge_subset(r, gather_idx)))
            }
            (Self::FrameTransformer(c), Self::FrameTransformer(r)) => {
                Self::FrameTransformer(Box::new(c.merge_subset(r, gather_idx)))
            }
            (Self::Imu(c), Self::Imu(r)) => Self::Imu(Box::new(c.merge_subset(r, gather_idx))),
            (Self::RayCaster(c), Self::RayCaster(r)) => {
                Self::RayCaster(Box::new(c.merge_subset(r, gather_idx)))
            }
            (Self::RayCasterCamera(c), Self::RayCasterCamera(r)) => {
                Self::RayCasterCamera(Box::new(c.merge_subset(r, gather_idx)))
            }
            (Self::TiledCamera(c), Self::TiledCamera(r)) => {
                Self::TiledCamera(Box::new(c.merge_subset(r, gather_idx)))
            }
            (other, _) => other,
        }
    }

    #[must_use]
    pub fn as_contact(&self) -> Option<&ContactSensorData> {
        match self {
            Self::Contact(d) => Some(d),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_frame_transformer(&self) -> Option<&FrameTransformerData> {
        match self {
            Self::FrameTransformer(d) => Some(d),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_imu(&self) -> Option<&ImuData> {
        match self {
            Self::Imu(d) => Some(d),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_ray_caster(&self) -> Option<&RayCasterData> {
        match self {
            Self::RayCaster(d) => Some(d),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_ray_caster_camera(&self) -> Option<&RayCasterCameraData> {
        match self {
            Self::RayCasterCamera(d) => Some(d),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_tiled_camera(&self) -> Option<&TiledCameraData> {
        match self {
            Self::TiledCamera(d) => Some(d),
            _ => None,
        }
    }
}

/// Typed per-world internal state owned by a [`Sensor`].
#[derive(Clone)]
#[non_exhaustive]
pub enum SensorState {
    None,
    Imu(Box<ImuState>),
    RayCaster(Box<RayCasterState>),
    RayCasterCamera(Box<RayCasterCameraState>),
    TiledCamera(TiledCameraState),
}

impl SensorState {
    #[must_use]
    pub fn imu(state: ImuState) -> Self {
        Self::Imu(Box::new(state))
    }

    #[must_use]
    pub fn ray_caster(state: RayCasterState) -> Self {
        Self::RayCaster(Box::new(state))
    }

    #[must_use]
    pub fn ray_caster_camera(state: RayCasterCameraState) -> Self {
        Self::RayCasterCamera(Box::new(state))
    }

    #[must_use]
    pub fn tiled_camera(state: TiledCameraState) -> Self {
        Self::TiledCamera(state)
    }

    #[must_use]
    pub fn detached(&self) -> Self {
        match self {
            Self::None => Self::None,
            Self::Imu(s) => Self::Imu(Box::new(s.detached())),
            Self::RayCaster(s) => Self::RayCaster(Box::new(s.detached())),
            Self::RayCasterCamera(s) => Self::RayCasterCamera(Box::new(s.detached())),
            Self::TiledCamera(s) => Self::TiledCamera(*s),
        }
    }

    #[must_use]
    pub fn splice(self, mask: &Tensor<1, Bool>, mask_2d: &Tensor<2, Bool>, reset: &Self) -> Self {
        match (self, reset) {
            (Self::Imu(c), Self::Imu(r)) => Self::Imu(Box::new(c.splice(mask_2d, r))),
            (Self::RayCaster(c), Self::RayCaster(r)) => {
                Self::RayCaster(Box::new(c.splice(mask_2d, r)))
            }
            (Self::RayCasterCamera(c), Self::RayCasterCamera(r)) => {
                Self::RayCasterCamera(Box::new(c.splice(mask, mask_2d, r)))
            }
            (other, _) => other,
        }
    }

    #[must_use]
    pub fn merge_subset(self, sub: &Self, gather_idx: &Tensor<1, Int>) -> Self {
        match (self, sub) {
            (Self::Imu(c), Self::Imu(r)) => Self::Imu(Box::new(c.merge_subset(r, gather_idx))),
            (Self::RayCaster(c), Self::RayCaster(r)) => {
                Self::RayCaster(Box::new(c.merge_subset(r, gather_idx)))
            }
            (Self::RayCasterCamera(c), Self::RayCasterCamera(r)) => {
                Self::RayCasterCamera(Box::new(c.merge_subset(r, gather_idx)))
            }
            (other, _) => other,
        }
    }

    #[must_use]
    pub fn as_imu(&self) -> Option<&ImuState> {
        match self {
            Self::Imu(s) => Some(s),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_imu_mut(&mut self) -> Option<&mut ImuState> {
        match self {
            Self::Imu(s) => Some(s),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_ray_caster(&self) -> Option<&RayCasterState> {
        match self {
            Self::RayCaster(s) => Some(s),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_ray_caster_camera(&self) -> Option<&RayCasterCameraState> {
        match self {
            Self::RayCasterCamera(s) => Some(s),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_ray_caster_camera_mut(&mut self) -> Option<&mut RayCasterCameraState> {
        match self {
            Self::RayCasterCamera(s) => Some(s),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_tiled_camera(&self) -> Option<&TiledCameraState> {
        match self {
            Self::TiledCamera(s) => Some(s),
            _ => None,
        }
    }
}

/// Static metadata exposed by a compiled [`ContactSensor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContactSensorMeta {
    pub dim: usize,
    pub track_air_time: bool,
}

/// Static metadata exposed by a compiled [`Imu`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImuSensorMeta {
    pub delay_steps: usize,
}

/// Static metadata exposed by a compiled [`RayCasterCamera`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RayCasterCameraMeta {
    pub image_shape: [usize; 2],
    pub has_image_plane_depth: bool,
    pub has_camera_depth: bool,
}

impl RayCasterCameraMeta {
    #[must_use]
    pub fn has_depth(&self, use_distance_to_camera: bool) -> bool {
        if use_distance_to_camera {
            self.has_camera_depth
        } else {
            self.has_image_plane_depth || self.has_camera_depth
        }
    }
}

/// Static metadata exposed by a compiled [`TiledCamera`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TiledCameraMeta {
    pub image_shape: [usize; 2],
    pub has_rgb: bool,
    pub has_image_plane_depth: bool,
    pub has_camera_depth: bool,
    pub has_normals: bool,
    pub has_semantic: bool,
    pub has_instance: bool,
}

impl TiledCameraMeta {
    #[must_use]
    pub fn has_depth(&self, use_distance_to_camera: bool) -> bool {
        if use_distance_to_camera {
            self.has_camera_depth
        } else {
            self.has_image_plane_depth || self.has_camera_depth
        }
    }
}

/// Unified static metadata enum exposed by every compiled [`Sensor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SensorMeta {
    Contact(ContactSensorMeta),
    FrameTransformer { num_targets: usize },
    Imu(ImuSensorMeta),
    RayCaster { num_rays: usize },
    RayCasterCamera(RayCasterCameraMeta),
    TiledCamera(TiledCameraMeta),
}

impl SensorMeta {
    #[must_use]
    pub fn as_contact(self) -> Option<ContactSensorMeta> {
        match self {
            Self::Contact(m) => Some(m),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_frame_transformer_targets(self) -> Option<usize> {
        match self {
            Self::FrameTransformer { num_targets } => Some(num_targets),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_imu(self) -> Option<ImuSensorMeta> {
        match self {
            Self::Imu(m) => Some(m),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_ray_caster_dim(self) -> Option<usize> {
        match self {
            Self::RayCaster { num_rays } => Some(num_rays),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_ray_caster_camera(self) -> Option<RayCasterCameraMeta> {
        match self {
            Self::RayCasterCamera(m) => Some(m),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_tiled_camera(self) -> Option<TiledCameraMeta> {
        match self {
            Self::TiledCamera(m) => Some(m),
            _ => None,
        }
    }
}

/// Shared step/reset inputs passed by [`crate::scene::InteractiveScene`] to each [`Sensor`].
pub struct SensorStepCtx<'a> {
    pub qpos: &'a Tensor<2>,
    pub qvel: &'a Tensor<2>,
    pub engine_contact_forces: Option<&'a Tensor<2>>,
    pub terrain: Option<&'a TerrainSampler>,
    /// Per-world body poses `[N, nb, 3]` / `[N, nb, 4]` for dynamic robot ray-casting when active.
    pub ray_pose: Option<&'a RayPose>,
    pub control_dt: f64,
    pub noisy: bool,
    pub key: Key,
    pub device: &'a Device,
}

/// Common runtime contract implemented by every sensor in [`crate::scene::InteractiveScene`].
pub trait Sensor: Send + Sync {
    fn kind_name(&self) -> &'static str;
    fn clone_box(&self) -> Box<dyn Sensor>;

    fn max_qpos_idx(&self) -> Option<usize> {
        None
    }

    fn max_qvel_idx(&self) -> Option<usize> {
        None
    }

    fn is_differentiable(&self) -> bool {
        false
    }

    /// True if this sensor's ray filter includes dynamic robot geometry (group 2) and therefore
    /// requires per-step batched body poses (`RayPose`).
    fn needs_dynamic_ray_pose(&self) -> bool {
        false
    }

    fn reset(&self, ctx: &SensorStepCtx<'_>) -> Result<(SensorData, SensorState)>;

    fn update(
        &self,
        prev_data: Option<&SensorData>,
        prev_state: Option<&SensorState>,
        ctx: &SensorStepCtx<'_>,
    ) -> Result<(SensorData, SensorState)>;

    fn refresh_in_place(
        &self,
        _data: &mut Option<SensorData>,
        _state: &mut SensorState,
        _prev_state: Option<&SensorState>,
        _qpos_mutated: bool,
        _ctx: &SensorStepCtx<'_>,
    ) -> Result<()> {
        Ok(())
    }

    fn recompute_step(
        &self,
        _prev_state: Option<&SensorState>,
        base_data: Option<&SensorData>,
        _prev_vel_override: Option<&Tensor<2>>,
        _ctx: &SensorStepCtx<'_>,
    ) -> Result<Option<SensorData>> {
        Ok(base_data.cloned())
    }

    fn recompute_static(
        &self,
        _state: Option<&SensorState>,
        base_data: Option<&SensorData>,
        _ctx: &SensorStepCtx<'_>,
    ) -> Option<SensorData> {
        base_data.cloned()
    }

    fn eval_lin_vel(&self, _qpos: &Tensor<2>, _qvel: &Tensor<2>) -> Option<Tensor<2>> {
        None
    }

    fn meta(&self) -> SensorMeta;
}

impl Clone for Box<dyn Sensor> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}
