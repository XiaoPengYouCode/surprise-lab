//! Locomotion / stairs / jump MDP term plugin library (`"velocity::*"` `commands`,
//! `observations`, `rewards`) registered into [`surprise_lab::managers::TermRegistry`].
//!
//! All declarative config builders in this module and [`crate::velocity::LocomotionVelocityEnvCfg`]
//! lowering methods call [`register_terms`] automatically (idempotent `Once`); callers that
//! deserialize raw JSON directly into [`surprise_lab::envs::ManagerBasedRlEnvCfg`] must call
//! [`register_terms`] (or [`crate::register_all_tasks`]) before calling `validate()` or building
//! the environment.

pub mod commands;
pub mod observations;
pub mod rewards;

use std::sync::Once;

static TERMS_INIT: Once = Once::new();

/// Registers all `"velocity::*"` command, observation, and reward factories with
/// [`surprise_lab::managers::TermRegistry`]. Idempotent and thread-safe.
pub fn register_terms() {
    TERMS_INIT.call_once(|| {
        commands::register_terms();
        observations::register_terms();
        rewards::register_terms();
    });
}
