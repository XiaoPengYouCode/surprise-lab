//! Motion-tracking (mimic) task family: reference motion loading, sagittal mirroring,
//! `"mimic::*"` MDP terms, adaptive frame sampling, periodic clip probing, and per-task modules.
//!
//! Each concrete motion-tracking task lives in its own self-contained module with its own
//! `TASK_ID`, `env_cfg()`, `runner_cfg()`, and `register()`.

pub mod base_policy;
pub mod beni_stunts;
#[cfg(test)]
pub(crate) mod fixture;
#[cfg(target_os = "macos")]
pub(crate) mod fused_math;
pub(crate) mod fused_obs;
pub(crate) mod fused_reward;
pub mod hooks;
pub mod mdp;
pub mod mirror;
pub mod motion;
pub mod npz;
pub(crate) mod probe_random;
pub mod robo_party_rp1_grounded;
pub mod sampler;
pub mod tracking_env_cfg;
pub mod unitree_g1_grounded;

#[cfg(test)]
mod tests;

use std::sync::Once;

static TRACKING_INIT: Once = Once::new();

/// Registers all `"mimic::*"` MDP terms and mounts all 3 motion-tracking tasks into
/// [`crate::registry`]. Idempotent and thread-safe.
pub fn register_tasks() {
    TRACKING_INIT.call_once(|| {
        tracking_env_cfg::register_plugin();
        unitree_g1_grounded::register();
        robo_party_rp1_grounded::register();
        beni_stunts::register();
    });
}
