//! Configuration types for [`crate::sensors::contact_sensor::ContactSensor`].

use crate::{Error, Result};
use serde::{Deserialize, Serialize};

/// Body selection scope for [`ContactSensorCfg`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ContactBodyFilter {
    /// Track all configured foot / wheel bodies (`Model::feet()`).
    #[default]
    Feet,
    /// Track all non-world bodies that are NOT present in `Model::feet()`.
    NonFeet,
    /// Track all non-world bodies in the articulation.
    AllBodies,
    /// Track explicit body name substrings (case-insensitive).
    BodyNames(Vec<String>),
    /// Track bodies selected by a [`crate::scene::SceneEntityCfg`] pattern selector.
    Entity(crate::scene::SceneEntityCfg),
}

/// Configuration for a [`crate::sensors::contact_sensor::ContactSensor`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContactSensorCfg {
    pub bodies: ContactBodyFilter,
    /// Normal force threshold (N) or kinematic clearance threshold used to declare contact.
    pub force_threshold: f32,
    /// Track `current_air_time`, `last_air_time`, `current_contact_time`, and `last_contact_time`.
    pub track_air_time: bool,
}

impl ContactSensorCfg {
    pub fn validate(&self) -> Result<()> {
        if !self.force_threshold.is_finite() || self.force_threshold < 0.0 {
            return Err(Error::InvalidConfig {
                field: "sensors.contact.force_threshold",
                reason: format!(
                    "force_threshold must be finite and >= 0, got {}",
                    self.force_threshold
                ),
            });
        }
        match &self.bodies {
            ContactBodyFilter::BodyNames(names) if names.is_empty() => Err(Error::InvalidConfig {
                field: "sensors.contact.bodies",
                reason: "BodyNames filter must be non-empty".into(),
            }),
            ContactBodyFilter::Entity(entity) => entity.validate(),
            ContactBodyFilter::Feet
            | ContactBodyFilter::NonFeet
            | ContactBodyFilter::AllBodies
            | ContactBodyFilter::BodyNames(_) => Ok(()),
        }
    }
}
