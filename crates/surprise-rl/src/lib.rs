//! Surprise RL: differentiable BPTT policy optimization (based on upstream `sailab-ai/NablaPO`),
//! on-policy runner, rollout collector, and experiment tracking.

pub mod collector;
pub mod config;
mod error;
pub mod io;
pub mod runner;
pub mod signal;
pub mod tracker;

pub use error::{Error, Result};

mod checkpoint;
pub use checkpoint::Checkpoint;
mod learner;
mod network;
mod optim;
pub use surprise_kernel::random;
mod window;

pub use learner::{
    CompactActorStep, FeedForwardBatch, Learner, RecurrentActorStep, RecurrentBatch, Update,
    WindowBatch,
};
pub use network::{ACTOR_HIDDEN, DEFAULT_CRITIC_HIDDEN, DEFAULT_FF_ACTOR_HIDDEN};
pub use optim::{LeafOptim, LrScheduleCfg};
pub use window::{
    ActionGroup, ActionKind, ActionLayout, DEFAULT_POSITION_DELTA, DEFAULT_VELOCITY_DELTA_FRACTION,
    clip_cotangents, clip_cotangents_grouped, td_lambda,
};

use serde::{Deserialize, Serialize};

/// Canonical observation group name for single-stream actor observations.
pub const OBS_POLICY: &str = "policy";
/// Canonical observation group name for critic / privileged value observations.
pub const OBS_CRITIC: &str = "critic";
/// Canonical observation group name for 2D depth camera observations.
pub const OBS_DEPTH: &str = "depth";
/// Canonical observation group name for dual-stream proprioceptive history observations.
pub const OBS_HISTORY: &str = "history";
/// Canonical observation group name for dual-stream motion-tracking goal observations.
pub const OBS_GOAL: &str = "goal";

pub const GOAL_FRAMES: usize = 4;
pub const HISTORY_DIM: usize = 930;
pub const GOAL_DIM: usize = 278;
pub const CRITIC_DIM: usize = 417;
pub const JOINTS: usize = 29;
pub const HORIZON: usize = 64;
pub const WORLDS: usize = 2048;
pub const UPDATES: usize = 24000;

/// Resolved 2D CNN visual encoder specification bound to an independent observation group.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisualEncoderSpec {
    pub obs_group: String,
    pub shape: [usize; 2],
    pub latent_dim: usize,
}

impl VisualEncoderSpec {
    /// Creates a visual encoder spec bound to `obs_group` with `[height, width]` image input
    /// and `latent_dim` CNN output width.
    #[must_use]
    pub fn new(
        obs_group: impl Into<String>,
        height: usize,
        width: usize,
        latent_dim: usize,
    ) -> Self {
        Self {
            obs_group: obs_group.into(),
            shape: [height, width],
            latent_dim,
        }
    }

    /// Flattened pixel count `height * width`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.shape[0].saturating_mul(self.shape[1])
    }

    /// Returns `true` when CNN weights have identical input/output shapes (ignoring `obs_group`).
    #[must_use]
    pub fn weights_compatible(&self, other: &Self) -> bool {
        self.shape == other.shape && self.latent_dim == other.latent_dim
    }
}

/// Resolved actor network topology with explicit observation group bindings.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ActorArch {
    /// Single-stream feed-forward MLP (`obs_group -> hidden -> actions`).
    FeedForward {
        obs_group: String,
        obs_dim: usize,
        hidden: [usize; 3],
        obs_norm: bool,
    },
    /// Recurrent GRU + MLP head over proprioceptive `obs_group` plus an optional independent
    /// visual encoder stream (`visual.obs_group`).
    Recurrent {
        obs_group: String,
        obs_dim: usize,
        hidden: [usize; 3],
        recurrent_hidden: usize,
        obs_norm: bool,
        visual: Option<VisualEncoderSpec>,
    },
    /// Two-stream Mimic encoder (`goal_group`) + decoder (`history_group` + latent + dynamic tail).
    DualStream {
        history_group: String,
        history_dim: usize,
        goal_group: String,
        goal_dim: usize,
    },
}

impl ActorArch {
    /// Canonical string label used in logs and `run.json`.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::FeedForward { .. } => "feed_forward",
            Self::Recurrent { .. } => "recurrent",
            Self::DualStream { .. } => "mimic_dual_stream",
        }
    }

    /// Primary actor observation group name (`obs_group` for single-stream, `history_group` for dual-stream).
    #[must_use]
    pub fn primary_obs_group(&self) -> &str {
        match self {
            Self::FeedForward { obs_group, .. } | Self::Recurrent { obs_group, .. } => obs_group,
            Self::DualStream { history_group, .. } => history_group,
        }
    }

    /// Whether EMA actor observation normalization is enabled.
    #[must_use]
    pub const fn obs_norm(&self) -> bool {
        match self {
            Self::FeedForward { obs_norm, .. } | Self::Recurrent { obs_norm, .. } => *obs_norm,
            Self::DualStream { .. } => false,
        }
    }

    /// Optional visual encoder spec (only present on [`Self::Recurrent`]).
    #[must_use]
    pub const fn visual(&self) -> Option<&VisualEncoderSpec> {
        match self {
            Self::Recurrent { visual, .. } => visual.as_ref(),
            Self::FeedForward { .. } | Self::DualStream { .. } => None,
        }
    }

    /// Returns `true` when two actor architectures have identical network parameter shapes
    /// (ignoring observation group name bindings).
    #[must_use]
    pub fn weights_compatible(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::FeedForward {
                    obs_dim: d1,
                    hidden: h1,
                    obs_norm: n1,
                    ..
                },
                Self::FeedForward {
                    obs_dim: d2,
                    hidden: h2,
                    obs_norm: n2,
                    ..
                },
            ) => d1 == d2 && h1 == h2 && n1 == n2,
            (
                Self::Recurrent {
                    obs_dim: d1,
                    hidden: h1,
                    recurrent_hidden: r1,
                    obs_norm: n1,
                    visual: v1,
                    ..
                },
                Self::Recurrent {
                    obs_dim: d2,
                    hidden: h2,
                    recurrent_hidden: r2,
                    obs_norm: n2,
                    visual: v2,
                    ..
                },
            ) => {
                d1 == d2
                    && h1 == h2
                    && r1 == r2
                    && n1 == n2
                    && match (v1, v2) {
                        (Some(a), Some(b)) => a.weights_compatible(b),
                        (None, None) => true,
                        _ => false,
                    }
            }
            (
                Self::DualStream {
                    history_dim: h1,
                    goal_dim: g1,
                    ..
                },
                Self::DualStream {
                    history_dim: h2,
                    goal_dim: g2,
                    ..
                },
            ) => h1 == h2 && g1 == g2,
            _ => false,
        }
    }
}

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

    pub(crate) fn mlp_dims(&self) -> Vec<usize> {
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

/// Resolved policy (actor + critic) dimensions, topology, and observation group bindings.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolicySpec {
    pub actor: ActorArch,
    pub critic: CriticSpec,
    pub joints: usize,
}

impl PolicySpec {
    /// Default Unitree G1 29-DoF dual-stream tracking specification.
    #[must_use]
    pub fn g1() -> Self {
        Self::mimic(HISTORY_DIM, GOAL_DIM, CRITIC_DIM, JOINTS)
    }

    /// Standard dual-stream tracking policy specification for a robot with `joints` actuated joints.
    #[must_use]
    pub fn for_joints(joints: usize) -> Self {
        Self::mimic(
            10 * (3 * joints + 6),
            GOAL_FRAMES * (2 * joints + 10) + 6,
            12 * joints + 69,
            joints,
        )
    }

    /// Dual-stream Mimic policy specification with default `"history"` / `"goal"` / `"critic"` bindings.
    #[must_use]
    pub fn mimic(history_dim: usize, goal_dim: usize, critic_dim: usize, joints: usize) -> Self {
        Self {
            actor: ActorArch::DualStream {
                history_group: OBS_HISTORY.into(),
                history_dim,
                goal_group: OBS_GOAL.into(),
                goal_dim,
            },
            critic: CriticSpec::new(critic_dim),
            joints,
        }
    }

    /// Single-stream feed-forward MLP policy specification with default `"policy"` / `"critic"` bindings.
    #[must_use]
    pub fn feed_forward(obs_dim: usize, critic_dim: usize, actions: usize) -> Self {
        Self {
            actor: ActorArch::FeedForward {
                obs_group: OBS_POLICY.into(),
                obs_dim,
                hidden: DEFAULT_FF_ACTOR_HIDDEN,
                obs_norm: false,
            },
            critic: CriticSpec::new(critic_dim),
            joints: actions,
        }
    }

    /// Recurrent GRU + MLP policy specification with default `"policy"` / `"critic"` bindings.
    #[must_use]
    pub fn recurrent(
        obs_dim: usize,
        critic_dim: usize,
        actions: usize,
        recurrent_hidden: usize,
    ) -> Self {
        Self {
            actor: ActorArch::Recurrent {
                obs_group: OBS_POLICY.into(),
                obs_dim,
                hidden: DEFAULT_FF_ACTOR_HIDDEN,
                recurrent_hidden,
                obs_norm: false,
                visual: None,
            },
            critic: CriticSpec::new(critic_dim),
            joints: actions,
        }
    }

    /// Overrides the actor MLP hidden widths (no-op for [`ActorArch::DualStream`]).
    #[must_use]
    pub fn with_actor_hidden(mut self, actor_hidden: [usize; 3]) -> Self {
        match &mut self.actor {
            ActorArch::FeedForward { hidden, .. } | ActorArch::Recurrent { hidden, .. } => {
                *hidden = actor_hidden;
            }
            ActorArch::DualStream { .. } => {}
        }
        self
    }

    /// Overrides the critic MLP hidden layer widths (`0` entries are omitted).
    #[must_use]
    pub fn with_critic_hidden(mut self, critic_hidden: [usize; 3]) -> Self {
        self.critic.hidden = critic_hidden;
        self
    }

    /// Overrides the critic observation group binding.
    #[must_use]
    pub fn with_critic_group(mut self, obs_group: impl Into<String>) -> Self {
        self.critic.obs_group = obs_group.into();
        self
    }

    /// Toggles EMA actor observation normalization (no-op for [`ActorArch::DualStream`]).
    #[must_use]
    pub fn with_obs_norm(mut self, enable: bool) -> Self {
        match &mut self.actor {
            ActorArch::FeedForward { obs_norm, .. } | ActorArch::Recurrent { obs_norm, .. } => {
                *obs_norm = enable;
            }
            ActorArch::DualStream { .. } => {}
        }
        self
    }

    /// Attaches a 2D CNN [`VisualEncoderSpec`] to a [`ActorArch::Recurrent`] policy.
    #[must_use]
    pub fn with_visual(mut self, spec: VisualEncoderSpec) -> Self {
        if let ActorArch::Recurrent { visual, .. } = &mut self.actor {
            *visual = Some(spec);
        }
        self
    }

    /// Returns `true` when actor weights are shape-compatible (ignoring critic and group names).
    #[must_use]
    pub fn actor_weights_compatible(&self, other: &Self) -> bool {
        self.joints == other.joints && self.actor.weights_compatible(&other.actor)
    }

    /// Returns `true` when both actor and critic weights are shape-compatible (ignoring group names).
    #[must_use]
    pub fn weights_compatible(&self, other: &Self) -> bool {
        self.actor_weights_compatible(other) && self.critic.weights_compatible(&other.critic)
    }

    /// Width of the static 4-knot reference portion of the actor goal (`DualStream` only).
    #[must_use]
    pub const fn static_goal_dim(&self) -> usize {
        match &self.actor {
            ActorArch::DualStream { goal_dim, .. } => goal_dim.saturating_sub(network::TAIL),
            ActorArch::FeedForward { .. } | ActorArch::Recurrent { .. } => 0,
        }
    }

    /// Per-frame reference feature width (`DualStream` only).
    #[must_use]
    pub const fn ref_channels(&self) -> usize {
        self.static_goal_dim() / GOAL_FRAMES
    }

    /// Per-frame proprioception history width (`DualStream` only).
    #[must_use]
    pub const fn hist_channels(&self) -> usize {
        match &self.actor {
            ActorArch::DualStream { history_dim, .. } => *history_dim / 10,
            ActorArch::FeedForward { .. } | ActorArch::Recurrent { .. } => 0,
        }
    }

    pub(crate) fn actor_mlp_dims(&self, input_dim: usize, hidden: [usize; 3]) -> Vec<usize> {
        let mut dims = Vec::with_capacity(5);
        dims.push(input_dim);
        for w in hidden {
            if w > 0 {
                dims.push(w);
            }
        }
        dims.push(self.joints);
        dims
    }

    pub fn validate(&self) -> Result<()> {
        if self.joints == 0 {
            return Err(Error::Invalid("policy joints must be > 0".into()));
        }
        if self.critic.obs_group.trim().is_empty() {
            return Err(Error::Invalid("critic obs_group must be non-empty".into()));
        }
        if self.critic.obs_dim == 0 {
            return Err(Error::Invalid("critic obs_dim must be > 0".into()));
        }
        if !self.critic.hidden.iter().any(|&w| w > 0) {
            return Err(Error::Invalid(
                "critic hidden must contain at least one positive width".into(),
            ));
        }
        match &self.actor {
            ActorArch::FeedForward {
                obs_group,
                obs_dim,
                hidden,
                ..
            } => {
                if obs_group.trim().is_empty() {
                    return Err(Error::Invalid(
                        "feed-forward obs_group must be non-empty".into(),
                    ));
                }
                if *obs_dim == 0 || !hidden.iter().any(|&w| w > 0) {
                    return Err(Error::Invalid(format!(
                        "invalid feed-forward actor spec: obs_dim={obs_dim}, hidden={hidden:?}"
                    )));
                }
            }
            ActorArch::Recurrent {
                obs_group,
                obs_dim,
                hidden,
                recurrent_hidden,
                visual,
                ..
            } => {
                if obs_group.trim().is_empty() {
                    return Err(Error::Invalid(
                        "recurrent obs_group must be non-empty".into(),
                    ));
                }
                if *obs_dim == 0 || *recurrent_hidden == 0 || !hidden.iter().any(|&w| w > 0) {
                    return Err(Error::Invalid(format!(
                        "invalid recurrent actor spec: obs_dim={obs_dim}, recurrent_hidden={recurrent_hidden}, hidden={hidden:?}"
                    )));
                }
                if let Some(vis) = visual {
                    if vis.obs_group.trim().is_empty() {
                        return Err(Error::Invalid(
                            "visual encoder obs_group must be non-empty".into(),
                        ));
                    }
                    if vis.obs_group == *obs_group {
                        return Err(Error::Invalid(format!(
                            "visual encoder obs_group `{}` must be distinct from proprio obs_group `{obs_group}`",
                            vis.obs_group
                        )));
                    }
                    let [h, w] = vis.shape;
                    if h < 4 || w < 4 || h.checked_mul(w).is_none() || vis.latent_dim == 0 {
                        return Err(Error::Invalid(format!(
                            "invalid visual encoder spec: shape={:?}, latent_dim={}",
                            vis.shape, vis.latent_dim
                        )));
                    }
                }
            }
            ActorArch::DualStream {
                history_group,
                history_dim,
                goal_group,
                goal_dim,
            } => {
                if history_group.trim().is_empty() || goal_group.trim().is_empty() {
                    return Err(Error::Invalid(
                        "dual-stream history_group and goal_group must be non-empty".into(),
                    ));
                }
                if *history_dim == 0 || *goal_dim <= network::TAIL {
                    return Err(Error::Invalid(format!(
                        "invalid dual-stream actor spec: history_dim={history_dim}, goal_dim={goal_dim}"
                    )));
                }
                if !history_dim.is_multiple_of(10) {
                    return Err(Error::ShapeMismatch {
                        context: "DualStream history_dim",
                        expected: "multiple of 10".into(),
                        actual: history_dim.to_string(),
                    });
                }
                let static_goal = goal_dim - network::TAIL;
                if !static_goal.is_multiple_of(GOAL_FRAMES) {
                    return Err(Error::ShapeMismatch {
                        context: "DualStream static_goal_dim",
                        expected: "multiple of 4".into(),
                        actual: static_goal.to_string(),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Robot and simulator identity recorded inside training checkpoints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RobotMetadata {
    pub robot_id: String,
    pub model_hash: String,
    pub layout_hash: String,
    pub substeps: usize,
}
