//! Locomotion velocity / stairs / jump / stand-up / RMA task family.
//!
//! Each concrete task lives in its own self-contained module with its own `TASK_ID`, `env_cfg()`,
//! `runner_cfg()`, and `register()` so editing one task never affects another.

pub mod cfg;
pub mod driver;
pub mod hooks;
pub mod jump_driver;
pub mod jump_serialleg;
pub mod jump_serialleg_rough;
pub mod locomotion_serialleg_rma;
pub mod mdp;
pub mod stairs_perceptive;
pub mod standup_driver;
pub mod standup_serialleg;
pub mod velocity_flat;
pub mod velocity_rough;
pub mod velocity_rp1_rough;
pub mod velocity_serialleg;
pub mod velocity_serialleg_rough;
pub mod velocity_wheel_legged;

pub use cfg::{
    LocomotionCommandsCfg, LocomotionRewardsCfg, LocomotionTerminationsCfg,
    LocomotionVelocityEnvCfg,
};

use std::sync::Once;

static VELOCITY_INIT: Once = Once::new();

/// Registers all `"velocity::*"` MDP terms and mounts all 11 locomotion tasks into
/// [`crate::registry`]. Idempotent and thread-safe.
pub fn register_tasks() {
    VELOCITY_INIT.call_once(|| {
        mdp::register_terms();
        velocity_flat::register();
        velocity_rough::register();
        velocity_rp1_rough::register();
        stairs_perceptive::register();
        velocity_wheel_legged::register();
        velocity_serialleg::register();
        velocity_serialleg_rough::register();
        jump_serialleg::register();
        jump_serialleg_rough::register();
        standup_serialleg::register();
        locomotion_serialleg_rma::register();
    });
}
