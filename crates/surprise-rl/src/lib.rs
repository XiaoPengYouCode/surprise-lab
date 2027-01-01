//! Surprise RL: differentiable BPTT policy optimization (based on upstream `sailab-ai/NablaPO`),
//! pluggable [`policy::ActorPolicy`] abstraction, reusable [`nn`] building blocks, on-policy
//! runner, rollout collector, and experiment tracking.

pub mod checkpoint;
pub mod collector;
pub mod config;
mod error;
pub mod io;
pub mod nn;
pub mod optim;
pub mod policy;
pub mod runner;
pub mod signal;
pub mod tracker;
pub mod window;

pub use checkpoint::Checkpoint;
pub use error::{Error, Result};
pub use surprise_kernel::random;

mod learner;
pub use learner::{Learner, RolloutWindow, Update};

pub use nn::{
    CnnActivation, CnnCfg, CnnNorm, Conv2dEncoder, DEFAULT_CRITIC_HIDDEN, DEFAULT_FF_ACTOR_HIDDEN,
    VisualEncoderSpec,
};
pub use optim::{Accumulator, LeafOptim, LrScheduleCfg, Optimizer};
pub use policy::{ActorPolicy, BuiltinActorSpec, BuiltinPolicy, PolicySpec};
pub use window::{
    ActionGroup, ActionKind, ActionLayout, DEFAULT_POSITION_DELTA, DEFAULT_VELOCITY_DELTA_FRACTION,
    clip_cotangents, clip_cotangents_grouped, td_lambda,
};

use serde::{Deserialize, Serialize};

/// Canonical observation group name for single-stream actor observations.
pub const OBS_POLICY: &str = "policy";
/// Canonical observation group name for critic / privileged value observations.
pub const OBS_CRITIC: &str = "critic";
/// Canonical observation group name for 2D visual / depth camera observations.
pub const OBS_DEPTH: &str = "depth";

pub const HORIZON: usize = 64;
pub const WORLDS: usize = 2048;
pub const UPDATES: usize = 24000;

/// Resolved critic value-network specification with explicit observation group binding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CriticSpec {
    pub obs_group: String,
    pub obs_dim: usize,
    pub hidden: [usize; 3],
}

impl CriticSpec {
    /// Creates a critic spec bound to [`OBS_CRITIC`] with [`DEFAULT_CRITIC_HIDDEN`].
    #[must_use]
    pub fn new(obs_dim: usize) -> Self {
        Self {
            obs_group: OBS_CRITIC.into(),
            obs_dim,
            hidden: DEFAULT_CRITIC_HIDDEN,
        }
    }

    #[must_use]
    pub fn with_obs_group(mut self, obs_group: impl Into<String>) -> Self {
        self.obs_group = obs_group.into();
        self
    }

    #[must_use]
    pub const fn with_hidden(mut self, hidden: [usize; 3]) -> Self {
        self.hidden = hidden;
        self
    }

    #[must_use]
    pub fn weights_compatible(&self, other: &Self) -> bool {
        self.obs_dim == other.obs_dim && self.hidden == other.hidden
    }

    #[must_use]
    pub fn mlp_dims(&self) -> Vec<usize> {
        let mut dims = Vec::with_capacity(5);
        dims.push(self.obs_dim);
        for &w in &self.hidden {
            if w > 0 {
                dims.push(w);
            }
        }
        dims.push(1);
        dims
    }
}

/// Robot model metadata persisted in checkpoints to guard against cross-robot weight loading.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RobotMetadata {
    pub robot_id: String,
    pub model_hash: String,
    pub layout_hash: String,
    pub substeps: usize,
}
