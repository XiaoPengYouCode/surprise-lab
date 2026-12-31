//! Built-in framework-general MDP term library (`commands`, `observations`, `rewards`,
//! `terminations`) and global registration entry point ([`register_builtin_terms`]).
//!
//! Every term follows Isaac Lab's open `func + params` architecture:
//! - A typed parameter struct validated at configuration and compile boundaries.
//! - A standalone differentiable Burn tensor evaluation function taking [`crate::envs::env_view::EnvView`].
//! - An ergonomic config builder returning [`crate::envs::manager_based_rl_env_cfg::CommandTermCfg`],
//!   [`crate::envs::manager_based_rl_env_cfg::ObsTermCfg`], [`crate::envs::manager_based_rl_env_cfg::RewardTermCfg`], or
//!   [`crate::envs::manager_based_rl_env_cfg::TerminationTermCfg`].

pub mod commands;
pub mod observations;
pub mod rewards;
pub mod terminations;

use crate::envs::env_view::EnvView;
use crate::error::{Error, Result};
use crate::scene::SceneData;
use crate::sensors::ContactSensorData;
use crate::utils::geometry::part;
use burn::tensor::Tensor;

/// Registers all built-in `lab::*` command, observation, reward, and termination term
/// factories with [`crate::managers::term_registry::TermRegistry`].
///
/// Called automatically on first lookup by [`crate::managers::term_registry`]. Safe to invoke
/// multiple times (idempotent upsert).
pub fn register_builtin_terms() {
    commands::register_terms();
    observations::register_terms();
    rewards::register_terms();
    terminations::register_terms();
}

/// Evaluates per-world root Z height above the local terrain surface `[N]`.
#[must_use]
pub fn relative_root_z(view: &EnvView<'_>) -> Tensor<1> {
    let z = part(&view.next.qpos, 2, 1);
    match view.terrain {
        Some(terrain) => (z - terrain.root_ground_z(&view.next.qpos)).squeeze_dim::<1>(1),
        None => z.squeeze_dim::<1>(1),
    }
}

/// Validates an optional sensor name string is non-empty when provided.
pub fn validate_opt_sensor_name(
    field: &'static str,
    sensor: Option<&str>,
    owner_name: &str,
) -> Result<()> {
    if let Some(name) = sensor
        && name.trim().is_empty()
    {
        return Err(Error::InvalidConfig {
            field,
            reason: format!("sensor name must be non-empty when specified for `{owner_name}`"),
        });
    }
    Ok(())
}

/// Resolves a contact sensor data payload from `scene` (checking `default_fallback` then default
/// `"contact_feet"` when `sensor` is `None`).
#[must_use]
pub fn resolve_contact_reading<'a>(
    scene: Option<&'a SceneData>,
    sensor: Option<&str>,
    default_fallback: Option<&str>,
) -> Option<&'a ContactSensorData> {
    let data = scene?;
    match sensor {
        Some(name) => data.contact(Some(name)),
        None => match default_fallback {
            Some(fb) => data.contact(Some(fb)).or_else(|| data.contact(None)),
            None => data.contact(None),
        },
    }
}
