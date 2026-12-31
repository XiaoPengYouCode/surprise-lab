//! Configuration for [`crate::sensors::ray_caster::RayCasterCamera`].

use crate::sensors::common::CameraOffsetCfg;
use crate::sensors::ray_caster::cfg::{
    RayCasterTarget, default_max_distance, default_true, validate_ray_common,
};
use crate::sensors::ray_caster::patterns::{PinholeCameraPatternCfg, RayPatternCfg};
use crate::{Error, Result};
use serde::{Deserialize, Serialize};

fn default_camera_data_types() -> Vec<CameraDataType> {
    vec![CameraDataType::DistanceToImagePlane]
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraDataType {
    #[default]
    DistanceToImagePlane,
    DistanceToCamera,
    Normals,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DepthClippingBehavior {
    #[default]
    Max,
    Zero,
    None,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RayCasterCameraCfg {
    #[serde(default)]
    pub body_name: Option<String>,
    #[serde(default)]
    pub camera_name: Option<String>,
    #[serde(default)]
    pub offset: CameraOffsetCfg,
    pub pattern: PinholeCameraPatternCfg,
    #[serde(default = "default_camera_data_types")]
    pub data_types: Vec<CameraDataType>,
    #[serde(default)]
    pub min_distance: f32,
    #[serde(default = "default_max_distance")]
    pub max_distance: f32,
    #[serde(default)]
    pub depth_clipping_behavior: DepthClippingBehavior,
    #[serde(default)]
    pub drift_range: [f32; 2],
    #[serde(default)]
    pub rot_noise_deg: [f32; 3],
    #[serde(default)]
    pub depth_noise: f32,
    #[serde(default)]
    pub dropout_prob: f32,
    #[serde(default)]
    pub delay_steps: u32,
    #[serde(default)]
    pub update_period: f32,
    #[serde(default = "default_true")]
    pub exclude_self_body: bool,
    #[serde(default)]
    pub target: RayCasterTarget,
}

impl RayCasterCameraCfg {
    pub fn validate(&self) -> Result<()> {
        RayPatternCfg::PinholeCamera(self.pattern.clone()).validate()?;
        validate_ray_common(
            self.offset.pos,
            self.offset.rot,
            self.max_distance,
            self.drift_range,
            self.update_period,
            self.body_name.as_deref(),
            self.camera_name.as_deref(),
            "sensors.ray_caster_camera",
        )?;
        if !self.min_distance.is_finite()
            || self.min_distance < 0.0
            || self.min_distance >= self.max_distance
        {
            return Err(Error::InvalidConfig {
                field: "sensors.ray_caster_camera.min_distance",
                reason: format!(
                    "min_distance must be finite and in [0, max_distance), got {}",
                    self.min_distance
                ),
            });
        }
        if self.delay_steps > 4 {
            return Err(Error::InvalidConfig {
                field: "sensors.ray_caster_camera.delay_steps",
                reason: format!("delay_steps ({}) exceeds max 4", self.delay_steps),
            });
        }
        if !self
            .rot_noise_deg
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
        {
            return Err(Error::InvalidConfig {
                field: "sensors.ray_caster_camera.rot_noise_deg",
                reason: format!(
                    "rot_noise_deg must be finite and >= 0, got {:?}",
                    self.rot_noise_deg
                ),
            });
        }
        if !self.depth_noise.is_finite() || self.depth_noise < 0.0 {
            return Err(Error::InvalidConfig {
                field: "sensors.ray_caster_camera.depth_noise",
                reason: format!(
                    "depth_noise must be finite and >= 0, got {}",
                    self.depth_noise
                ),
            });
        }
        if !self.dropout_prob.is_finite() || !(0.0..=1.0).contains(&self.dropout_prob) {
            return Err(Error::InvalidConfig {
                field: "sensors.ray_caster_camera.dropout_prob",
                reason: format!(
                    "dropout_prob must be finite and in [0, 1], got {}",
                    self.dropout_prob
                ),
            });
        }
        if self.data_types.is_empty() {
            return Err(Error::InvalidConfig {
                field: "sensors.ray_caster_camera.data_types",
                reason: "data_types must be non-empty".into(),
            });
        }
        Ok(())
    }
}
