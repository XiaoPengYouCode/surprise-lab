//! Engine- and algorithm-agnostic vectorized environment traits (Isaac Lab 4.0 / `mjlab`).
//!
//! [`VecEnv`] defines the standard batched GPU step/reset interface consumed by
//! zero-order RL algorithms (PPO/SAC) and evaluators. [`DiffVecEnv`] extends it
//! with taped differentiable rollouts and explicit VJP backpropagation for
//! first-order policy optimization (SurprisePO / SHAC / BPTT).

use crate::Result;
use burn::tensor::{Bool, Device, Tensor};
use std::collections::BTreeMap;
use surprise_kernel::random::Key;

/// Execution mode selecting training noise/randomization vs deterministic evaluation.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Mode {
    Train,
    Eval,
}

/// Semantic modality hint for an observation term inside an [`ObsGroupSpec`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ObsModality {
    /// Standard 1D feature vector (proprioception, commands, privileged state, etc.).
    #[default]
    Vector,
    /// 2D single-channel spatial depth image with shape `[height, width]`.
    DepthImage,
    /// 3-channel RGB image with shape `[height, width, 3]` in `[0, 1]`.
    RgbImage,
    /// Single-channel semantic segmentation map with shape `[height, width, 1]`.
    SemanticSegmentation,
    /// Single-channel instance segmentation map with shape `[height, width, 1]`.
    InstanceSegmentation,
    /// Pre-encoded compact latent vector (e.g., visual or history embedding).
    Latent,
}

/// Shape and modality metadata for a single observation term within an [`ObsGroupSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObsTermSpec {
    pub name: String,
    pub dim: usize,
    /// Logical unflattened shape of this term (e.g., `[dim]` for vectors, `[height, width]` for depth images).
    pub shape: Vec<usize>,
    pub modality: ObsModality,
}

impl ObsTermSpec {
    /// Creates a 1D vector observation term with shape `[dim]`.
    #[must_use]
    pub fn vector(name: impl Into<String>, dim: usize) -> Self {
        Self {
            name: name.into(),
            dim,
            shape: vec![dim],
            modality: ObsModality::Vector,
        }
    }

    /// Creates a 2D depth image observation term with shape `[height, width]` and flattened dim `height * width`.
    #[must_use]
    pub fn depth_image(name: impl Into<String>, height: usize, width: usize) -> Self {
        Self {
            name: name.into(),
            dim: height.saturating_mul(width),
            shape: vec![height, width],
            modality: ObsModality::DepthImage,
        }
    }

    /// Creates a 1D pre-encoded latent observation term with shape `[dim]`.
    #[must_use]
    pub fn latent(name: impl Into<String>, dim: usize) -> Self {
        Self {
            name: name.into(),
            dim,
            shape: vec![dim],
            modality: ObsModality::Latent,
        }
    }

    /// Creates an observation term with an explicit logical `shape` and [`ObsModality`].
    #[must_use]
    pub fn with_shape(
        name: impl Into<String>,
        shape: impl Into<Vec<usize>>,
        modality: ObsModality,
    ) -> Self {
        let shape = shape.into();
        let dim = if shape.is_empty() {
            0
        } else {
            shape.iter().copied().fold(1usize, usize::saturating_mul)
        };
        Self {
            name: name.into(),
            dim,
            shape,
            modality,
        }
    }

    /// Returns `[height, width]` when this term has a 2D shape.
    #[must_use]
    pub fn image_hw(&self) -> Option<[usize; 2]> {
        match self.shape.as_slice() {
            &[h, w] => Some([h, w]),
            _ => None,
        }
    }
}

/// Shape and per-term metadata for one named observation group (e.g., `"policy"`, `"goal"`, `"critic"`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObsGroupSpec {
    pub name: String,
    pub dim: usize,
    pub history_len: usize,
    /// Ordered per-frame terms composing one step of this group (`sum(t.dim) * history_len == dim`).
    pub terms: Vec<ObsTermSpec>,
}

impl ObsGroupSpec {
    /// Creates a single-frame vector observation group with one `"obs"` term of width `dim`.
    #[must_use]
    pub fn vector(name: impl Into<String>, dim: usize) -> Self {
        Self {
            name: name.into(),
            dim,
            history_len: 1,
            terms: vec![ObsTermSpec::vector("obs", dim)],
        }
    }

    /// Creates a history-stacked vector observation group (`dim = step_dim * history_len`).
    #[must_use]
    pub fn stacked(name: impl Into<String>, step_dim: usize, history_len: usize) -> Self {
        let history_len = history_len.max(1);
        Self {
            name: name.into(),
            dim: step_dim.saturating_mul(history_len),
            history_len,
            terms: vec![ObsTermSpec::vector("obs", step_dim)],
        }
    }

    /// Creates an observation group from ordered per-frame [`ObsTermSpec`] entries.
    #[must_use]
    pub fn from_terms(
        name: impl Into<String>,
        history_len: usize,
        terms: impl Into<Vec<ObsTermSpec>>,
    ) -> Self {
        let history_len = history_len.max(1);
        let terms = terms.into();
        let step_dim: usize = terms.iter().map(|t| t.dim).sum();
        Self {
            name: name.into(),
            dim: step_dim.saturating_mul(history_len),
            history_len,
            terms,
        }
    }

    /// Single-frame flattened width before history stacking.
    #[must_use]
    pub fn step_dim(&self) -> usize {
        self.dim / self.history_len.max(1)
    }

    /// Looks up a term inside this group by exact name.
    #[must_use]
    pub fn term(&self, name: &str) -> Option<&ObsTermSpec> {
        self.terms.iter().find(|t| t.name == name)
    }
}

/// Ordered collection of observation group specifications exposed by a [`VecEnv`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ObsGroupsSpec {
    pub groups: Vec<ObsGroupSpec>,
}

impl ObsGroupsSpec {
    /// Creates an empty [`ObsGroupsSpec`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends an [`ObsGroupSpec`] to this specification.
    #[must_use]
    pub fn with_group(mut self, group: ObsGroupSpec) -> Self {
        self.groups.push(group);
        self
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<&ObsGroupSpec> {
        self.groups.iter().find(|g| g.name == name)
    }
}

/// Action space dimensions exposed by a [`VecEnv`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActionSpec {
    pub dim: usize,
}

impl ActionSpec {
    #[must_use]
    pub const fn new(dim: usize) -> Self {
        Self { dim }
    }
}

/// Named batched observation tensors (`[num_envs, group_dim]`) keyed by group name.
pub type ObsBatch = BTreeMap<String, Tensor<2>>;

/// Snapshot of active curriculum progression reported for logging & RMA conditioning.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CurriculumSnapshot {
    /// Mean terrain difficulty level across worlds (`0.0` on flat ground).
    pub mean_terrain_level: f64,
    /// Maximum terrain difficulty level reached by any world.
    pub max_terrain_level: usize,
    /// Active velocity command range multiplier in `[0.0, 1.0]`.
    pub command_vel_scale: f64,
    /// Active domain randomization amplitude multiplier in `[0.0, 1.0]`.
    pub dr_scale: f64,
}

/// Output of one batched environment step across `num_envs` parallel worlds.
pub struct StepOutput {
    /// Post-reset observation batch for the next step `t + 1`.
    pub obs: ObsBatch,
    /// Pre-reset post-step observations captured right after physics and before
    /// auto-reset splicing or interval events (analogous to Gymnasium's `final_observation`
    /// / Isaac Lab's pre-reset critic observations for value bootstrapping & TD targets).
    /// May be empty for eval-only environments that do not expose a critic group.
    pub pre_reset_obs: ObsBatch,
    pub reward: Tensor<1>,
    /// True for genuine physical failures (no value bootstrapping).
    pub terminated: Tensor<1, Bool>,
    /// True for episode time-outs / clip endings (bootstrap terminal value).
    pub truncated: Tensor<1, Bool>,
    /// Zero-gradient diagnostic metrics collected for this step (`MetricsManager`).
    pub metrics: BTreeMap<String, f64>,
}

/// Incoming adjoint sensitivities for [`DiffVecEnv::step_vjp`].
pub struct StepGrads {
    /// Sensitivities with respect to pre-reset post-step observations (e.g., `"critic"`
    /// from terminal/timeout value bootstrapping).
    pub d_obs: ObsBatch,
    /// Sensitivities with respect to the step reward (`[num_envs]`).
    pub d_reward: Tensor<1>,
}

/// Algorithm-agnostic GPU vectorized environment.
pub trait VecEnv {
    fn num_envs(&self) -> usize;
    fn obs_spec(&self) -> &ObsGroupsSpec;
    fn action_spec(&self) -> &ActionSpec;

    /// Reset all environments (`None`) or the selected boolean mask (`Some(mask)`).
    fn reset(&mut self, env_mask: Option<&Tensor<1, Bool>>) -> Result<ObsBatch>;

    /// Advance all parallel environments by one control step without recording autodiff tape.
    fn step(&mut self, actions: &Tensor<2>) -> Result<StepOutput>;

    /// Advance curriculum schedules after an optimizer update (default no-op).
    fn update_curriculum(
        &mut self,
        _update_idx: u64,
        _metrics: &BTreeMap<String, f64>,
    ) -> CurriculumSnapshot {
        CurriculumSnapshot::default()
    }

    /// Capture the active curriculum progression state for checkpointing (default `None`).
    fn curriculum_state(&self) -> Option<crate::managers::CurriculumState> {
        None
    }

    /// Restore previously checkpointed curriculum progression state (default no-op).
    fn load_curriculum_state(&mut self, _state: &crate::managers::CurriculumState) -> Result<()> {
        Ok(())
    }

    /// Drain accumulated episode/window diagnostic metrics (`MetricsManager`).
    fn drain_metrics(&mut self) -> BTreeMap<String, f64> {
        BTreeMap::new()
    }

    /// Per-action physical scaling vector `[action_dim]` used by policy trust-region updates
    /// (defaults to all ones).
    fn action_scale(&self, device: &Device) -> Tensor<1> {
        Tensor::ones([self.action_spec().dim], device)
    }

    /// Returns `true` when this environment runs active curriculum schedules (default `false`).
    fn has_curriculum(&self) -> bool {
        false
    }

    /// Returns the current observation batch before the training loop begins (defaults to
    /// `self.reset(None)` so custom environments require no extra boilerplate).
    fn current_obs(&mut self) -> Result<ObsBatch> {
        self.reset(None)
    }

    /// Optional one-time training startup hook (e.g., staggering initial episode lengths).
    fn on_training_start(&mut self, _key: Key) -> Result<()> {
        Ok(())
    }

    /// Optional per-rollout preparation hook (e.g., pre-sampling a GPU reset pool).
    fn prepare_rollout(&mut self, _key: Key) -> Result<()> {
        Ok(())
    }

    /// Optional serialized environment configuration written into `env_cfg.resolved.json`.
    fn resolved_config_json(&self) -> Option<serde_json::Value> {
        None
    }

    /// Drops transient physics scratchpad buffers back to the device memory pool (default no-op).
    fn drop_work_scratch(&self) {}

    /// Releases cached scratchpad buffers and asks the device pool to reclaim empty pages (default no-op).
    fn release_scratch(&self) {}
}

/// First-order differentiable extension of [`VecEnv`] for multi-step BPTT / SHAC / SurprisePO.
///
/// During reverse-mode backpropagation through a rollout window `t = H-1 .. 0`, a runner:
/// 1. Calls [`step_vjp`](Self::step_vjp) with reward/post-obs sensitivities and the carried
///    [`StateCotangent`](Self::StateCotangent) from step `t + 1` to obtain `(d_action_t, d_state_t)`.
/// 2. Differentiates the policy `a_t = pi(obs_t, h_t)` w.r.t. `obs_t` (and `h_t` if recurrent).
/// 3. For `t > 0`, calls [`obs_vjp`](Self::obs_vjp) to fold closed-loop policy observation
///    sensitivities `d_obs_t` through `obs_t = O(s_t)` into `d_state_t`, producing the complete
///    [`StateCotangent`](Self::StateCotangent) carried into step `t - 1`.
pub trait DiffVecEnv: VecEnv {
    /// Per-step forward activations and physics adjoint tape.
    type Tape;
    /// Environment-internal differentiable state cotangent carried backward across time steps
    /// (e.g., physics `qpos`/`qvel`, `previous` action, `ActionState`, and `ObsHistory` frames).
    type StateCotangent;

    /// Advance all parallel environments and capture the adjoint tape for backpropagation.
    fn step_diff(&mut self, actions: &Tensor<2>) -> Result<(StepOutput, Self::Tape)>;

    /// Backpropagate downstream sensitivities and the carried state cotangent from step `t + 1`
    /// through one control step into `(d_action_t, d_state_t)`.
    ///
    /// Implementations MUST zero out `next_state_grad` on worlds that terminated or truncated
    /// on this step (`done = terminated | truncated`), so gradients never cross episode boundaries.
    fn step_vjp(
        &self,
        tape: &Self::Tape,
        grads: &StepGrads,
        next_state_grad: Option<&Self::StateCotangent>,
    ) -> Result<(Tensor<2>, Self::StateCotangent)>;

    /// Backpropagate closed-loop policy observation sensitivities `d_obs_t` through the pre-step
    /// observation map `o_t = O(s_t)` and merge them into `state_grad`.
    fn obs_vjp(
        &self,
        tape: &Self::Tape,
        d_obs: &ObsBatch,
        state_grad: Self::StateCotangent,
    ) -> Result<Self::StateCotangent>;
}
