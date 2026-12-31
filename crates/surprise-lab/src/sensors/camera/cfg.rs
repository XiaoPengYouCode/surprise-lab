//! Configuration types for [`crate::sensors::camera::TiledCamera`].

use crate::sensors::common::CameraOffsetCfg;
use crate::sensors::ray_caster::DepthClippingBehavior;
use crate::sensors::ray_caster::cfg::{
    RayCasterTarget, default_max_distance, default_true, validate_ray_common,
};
use crate::sensors::ray_caster::patterns::{PinholeCameraPatternCfg, RayPatternCfg};
use crate::{Error, Result};
use serde::{Deserialize, Serialize};

/// Semantic class IDs emitted by [`crate::sensors::camera::TiledCamera`] in
/// `SemanticSegmentation` buffers.
pub const SEMANTIC_BACKGROUND: i32 = 0;
pub const SEMANTIC_TERRAIN: i32 = 1;
pub const SEMANTIC_STATIC_OBJECT: i32 = 2;
pub const SEMANTIC_ROBOT: i32 = 3;
pub const SEMANTIC_DYNAMIC_OBJECT: i32 = 4;

fn default_tiled_camera_data_types() -> Vec<TiledCameraModality> {
    vec![
        TiledCameraModality::Rgb,
        TiledCameraModality::DistanceToImagePlane,
    ]
}

fn default_tiled_target() -> RayCasterTarget {
    RayCasterTarget::All
}

/// Output image modalities supported by [`crate::sensors::camera::TiledCamera`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TiledCameraModality {
    /// Shaded RGB color image `[N, H, W, 3]` in `[0.0, 1.0]`.
    Rgb,
    /// Planar pinhole depth `[N, H, W, 1]` (m).
    DistanceToImagePlane,
    /// Euclidean ray distance `[N, H, W, 1]` (m).
    DistanceToCamera,
    /// World-space surface normals `[N, H, W, 3]`.
    Normals,
    /// Per-pixel semantic class ID `[N, H, W, 1]` (`Int`).
    SemanticSegmentation,
    /// Per-pixel instance ID `[N, H, W, 1]` (`Int`).
    InstanceSegmentation,
}

/// Shading and per-category albedo palette for GPU RGB rendering in
/// [`crate::sensors::camera::TiledCamera`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TiledCameraShadingCfg {
    /// World-space directional key light direction (normalized internally).
    pub sun_dir: [f32; 3],
    /// Ambient light floor in `[0, 1]`.
    pub ambient: f32,
    /// Background sky RGB color in `[0, 1]`.
    pub sky_color: [f32; 3],
    /// Albedo RGB color for terrain geoms (group 0).
    pub terrain_color: [f32; 3],
    /// Albedo RGB color for static rigid objects (group 1).
    pub static_color: [f32; 3],
    /// Albedo RGB color for robot links.
    pub robot_color: [f32; 3],
    /// Albedo RGB color for dynamic rigid objects.
    pub dynamic_object_color: [f32; 3],
}

impl Default for TiledCameraShadingCfg {
    fn default() -> Self {
        Self {
            sun_dir: [0.4, 0.3, 0.86],
            ambient: 0.25,
            sky_color: [0.55, 0.72, 0.90],
            terrain_color: [0.48, 0.50, 0.46],
            static_color: [0.68, 0.58, 0.45],
            robot_color: [0.22, 0.48, 0.82],
            dynamic_object_color: [0.85, 0.32, 0.22],
        }
    }
}

impl TiledCameraShadingCfg {
    pub fn validate(&self) -> Result<()> {
        let s2: f32 = self.sun_dir.iter().map(|v| v * v).sum();
        if !self.sun_dir.iter().all(|v| v.is_finite()) || !s2.is_finite() || s2 <= 1e-12 {
            return Err(Error::InvalidConfig {
                field: "sensors.tiled_camera.shading.sun_dir",
                reason: format!(
                    "sun_dir must be finite and non-zero, got {:?}",
                    self.sun_dir
                ),
            });
        }
        if !self.ambient.is_finite() || !(0.0..=1.0).contains(&self.ambient) {
            return Err(Error::InvalidConfig {
                field: "sensors.tiled_camera.shading.ambient",
                reason: format!("ambient must be in [0, 1], got {}", self.ambient),
            });
        }
        for (field, rgb) in [
            ("sensors.tiled_camera.shading.sky_color", self.sky_color),
            (
                "sensors.tiled_camera.shading.terrain_color",
                self.terrain_color,
            ),
            (
                "sensors.tiled_camera.shading.static_color",
                self.static_color,
            ),
            ("sensors.tiled_camera.shading.robot_color", self.robot_color),
            (
                "sensors.tiled_camera.shading.dynamic_object_color",
                self.dynamic_object_color,
            ),
        ] {
            if !rgb.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)) {
                return Err(Error::InvalidConfig {
                    field,
                    reason: format!("RGB components must be in [0, 1], got {rgb:?}"),
                });
            }
        }
        Ok(())
    }
}

/// Configuration for a batched Metal/Burn [`crate::sensors::camera::TiledCamera`] sensor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TiledCameraCfg {
    #[serde(default)]
    pub body_name: Option<String>,
    #[serde(default)]
    pub camera_name: Option<String>,
    #[serde(default)]
    pub offset: CameraOffsetCfg,
    pub pattern: PinholeCameraPatternCfg,
    #[serde(default = "default_tiled_camera_data_types")]
    pub data_types: Vec<TiledCameraModality>,
    #[serde(default)]
    pub min_distance: f32,
    #[serde(default = "default_max_distance")]
    pub max_distance: f32,
    #[serde(default)]
    pub depth_clipping_behavior: DepthClippingBehavior,
    #[serde(default)]
    pub update_period: f32,
    #[serde(default = "default_true")]
    pub exclude_self_body: bool,
    #[serde(default = "default_tiled_target")]
    pub target: RayCasterTarget,
    #[serde(default)]
    pub shading: TiledCameraShadingCfg,
}

impl Default for TiledCameraCfg {
    fn default() -> Self {
        Self {
            body_name: None,
            camera_name: None,
            offset: CameraOffsetCfg::default(),
            pattern: PinholeCameraPatternCfg {
                width: 64,
                height: 64,
                focal_length: 24.0,
                horizontal_aperture: 20.955,
                vertical_aperture: None,
                horizontal_aperture_offset: 0.0,
                vertical_aperture_offset: 0.0,
            },
            data_types: default_tiled_camera_data_types(),
            min_distance: 0.0,
            max_distance: default_max_distance(),
            depth_clipping_behavior: DepthClippingBehavior::default(),
            update_period: 0.0,
            exclude_self_body: default_true(),
            target: default_tiled_target(),
            shading: TiledCameraShadingCfg::default(),
        }
    }
}

impl TiledCameraCfg {
    pub fn validate(&self) -> Result<()> {
        RayPatternCfg::PinholeCamera(self.pattern.clone()).validate()?;
        validate_ray_common(
            self.offset.pos,
            self.offset.rot,
            self.max_distance,
            [0.0, 0.0],
            self.update_period,
            self.body_name.as_deref(),
            self.camera_name.as_deref(),
            "sensors.tiled_camera",
        )?;
        if !self.min_distance.is_finite()
            || self.min_distance < 0.0
            || self.min_distance >= self.max_distance
        {
            return Err(Error::InvalidConfig {
                field: "sensors.tiled_camera.min_distance",
                reason: format!(
                    "min_distance ({}) must be in [0, max_distance ({}))",
                    self.min_distance, self.max_distance
                ),
            });
        }
        if self.data_types.is_empty() {
            return Err(Error::InvalidConfig {
                field: "sensors.tiled_camera.data_types",
                reason: "tiled_camera requires at least one output modality".into(),
            });
        }
        self.shading.validate()
    }
}
