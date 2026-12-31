//! Configuration for [`crate::sensors::ray_caster::RayCaster`].

use crate::sensors::common::OffsetCfg;
use crate::sensors::ray_caster::patterns::{GridOrdering, GridPatternCfg, RayPatternCfg};
use crate::{Error, Result};
use serde::{Deserialize, Serialize};

/// `RayGeom::group` for procedural terrain and ground planes.
pub const SCENE_GROUP_TERRAIN: i32 = 0;
/// `RayGeom::group` for static scene rigid objects.
pub const SCENE_GROUP_STATIC: i32 = 1;
/// `RayGeom::group` for dynamic articulated robot links and rigid objects.
pub const SCENE_GROUP_ROBOT: i32 = 2;

pub(crate) fn default_max_distance() -> f32 {
    100.0
}

pub(crate) fn default_true() -> bool {
    true
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RayAlignment {
    #[default]
    Base,
    Yaw,
    World,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RayCasterTarget {
    #[default]
    TerrainAndStatic,
    All,
    StaticOnly,
    Groups([bool; 6]),
}

impl RayCasterTarget {
    /// True when this ray target includes dynamic robot geometry (scene geom group 2).
    #[must_use]
    pub const fn includes_robot(self) -> bool {
        match self {
            Self::All => true,
            Self::Groups(g) => g[2],
            Self::TerrainAndStatic | Self::StaticOnly => false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RayCasterCfg {
    #[serde(default)]
    pub body_name: Option<String>,
    #[serde(default)]
    pub camera_name: Option<String>,
    #[serde(default)]
    pub offset: OffsetCfg,
    #[serde(default)]
    pub ray_alignment: RayAlignment,
    pub pattern: RayPatternCfg,
    #[serde(default = "default_max_distance")]
    pub max_distance: f32,
    #[serde(default)]
    pub drift_range: [f32; 2],
    #[serde(default)]
    pub update_period: f32,
    #[serde(default = "default_true")]
    pub exclude_self_body: bool,
    #[serde(default)]
    pub compute_normals: bool,
    #[serde(default)]
    pub target: RayCasterTarget,
}

impl RayCasterCfg {
    /// Convenience constructor for a yaw-aligned downward-facing terrain height-scan grid
    /// (Isaac Lab `RayCasterCfg` + `GridPatternCfg` pattern).
    #[must_use]
    pub fn height_scan_grid(size: [f32; 2], resolution: f32) -> Self {
        Self {
            body_name: None,
            camera_name: None,
            offset: OffsetCfg::default(),
            ray_alignment: RayAlignment::Yaw,
            pattern: RayPatternCfg::Grid(GridPatternCfg {
                resolution,
                size,
                direction: [0.0, 0.0, -1.0],
                ordering: GridOrdering::Xy,
            }),
            max_distance: 10.0,
            drift_range: [0.0, 0.0],
            update_period: 0.0,
            exclude_self_body: true,
            compute_normals: false,
            target: RayCasterTarget::TerrainAndStatic,
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.pattern.validate()?;
        validate_ray_common(
            self.offset.pos,
            self.offset.rot,
            self.max_distance,
            self.drift_range,
            self.update_period,
            self.body_name.as_deref(),
            self.camera_name.as_deref(),
            "sensors.ray_caster",
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_ray_common(
    pos: [f32; 3],
    rot: [f32; 4],
    max_distance: f32,
    drift_range: [f32; 2],
    update_period: f32,
    body_name: Option<&str>,
    camera_name: Option<&str>,
    field: &'static str,
) -> Result<()> {
    if !pos.iter().all(|v| v.is_finite()) {
        return Err(Error::InvalidConfig {
            field,
            reason: format!("offset.pos must be finite, got {pos:?}"),
        });
    }
    let norm_sq: f32 = rot.iter().map(|v| v * v).sum();
    if !rot.iter().all(|v| v.is_finite()) || !norm_sq.is_finite() || norm_sq <= 1e-12 {
        return Err(Error::InvalidConfig {
            field,
            reason: format!("offset.rot must be finite and non-zero, got {rot:?}"),
        });
    }
    if !max_distance.is_finite() || max_distance <= 0.0 {
        return Err(Error::InvalidConfig {
            field,
            reason: format!("max_distance must be finite and > 0, got {max_distance}"),
        });
    }
    if !drift_range[0].is_finite() || !drift_range[1].is_finite() || drift_range[0] > drift_range[1]
    {
        return Err(Error::InvalidConfig {
            field,
            reason: format!("invalid drift_range {drift_range:?}"),
        });
    }
    if !update_period.is_finite() || update_period < 0.0 {
        return Err(Error::InvalidConfig {
            field,
            reason: format!("update_period must be finite and >= 0, got {update_period}"),
        });
    }
    if let Some(name) = body_name
        && name.trim().is_empty()
    {
        return Err(Error::InvalidConfig {
            field,
            reason: "body_name must be non-empty when specified".into(),
        });
    }
    if let Some(name) = camera_name
        && name.trim().is_empty()
    {
        return Err(Error::InvalidConfig {
            field,
            reason: "camera_name must be non-empty when specified".into(),
        });
    }
    Ok(())
}
