//! Pluggable [`ActorPolicy`] abstraction and built-in generic policies ([`MlpPolicy`],
//! [`RecurrentPolicy`], [`BuiltinPolicy`]).
//!
//! [`crate::Learner`], [`crate::collector::BpttRolloutCollector`], and
//! [`crate::runner::OnPolicyRunner`] depend solely on [`ActorPolicy`], allowing task crates
//! (such as `surprise-tasks`) to inject domain-specific architectures without modifying
//! `surprise-rl` core.

pub mod mlp;
pub mod recurrent;

pub use mlp::{MlpPolicy, MlpSpec, MlpWindowObs};
pub use recurrent::{RecurrentPolicy, RecurrentSpec, RecurrentStepCache, RecurrentWindowObs};

use crate::nn::{Parameter, VisualEncoderSpec};
use crate::optim::{LrScheduleCfg, Optimizer, ema};
use crate::random::Key;
use crate::{CriticSpec, Error, OBS_POLICY, Result};
use burn::store::burn_pack::Tensor as PackTensor;
use burn::tensor::{Bool, DType, Device, FloatDType, Tensor};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::collections::BTreeMap;
use std::fmt::Debug;
use surprise_lab::envs::ObsBatch;

/// Single-step output produced by [`ActorPolicy::act_bptt_step`].
pub struct PolicyStep<H, C> {
    /// Detached action tensor `[batch, action_dim]`.
    pub action: Tensor<2>,
    /// Next recurrent hidden state (or `()` for stateless policies).
    pub next_hidden: H,
    /// Per-step cache retained for [`ActorPolicy::bptt_vjp`] and [`ActorPolicy::pack_window`].
    pub cache: C,
}

/// Observation and hidden-state cotangents produced by [`ActorPolicy::bptt_vjp`].
pub struct VjpOutput<H> {
    /// Per-observation-group gradients `dL/d_obs_group` fed back to `DiffVecEnv::obs_vjp`.
    pub d_obs: BTreeMap<String, Tensor<2>>,
    /// Gradient w.r.t. the previous step's hidden state (`None` for stateless policies).
    pub d_hidden_prev: Option<H>,
}

/// Shared regression context passed by [`crate::Learner::update`] into
/// [`ActorPolicy::fit_regression`].
pub struct RegressionCtx<'a> {
    /// Target actions `[horizon, worlds, joints]`.
    pub target: Tensor<3>,
    /// Finite/valid step mask `[horizon, worlds]` (`1.0` for live, `0.0` for masked).
    pub live: Tensor<2>,
    /// Episode done flags `[horizon, worlds]` (used by recurrent policies to reset hidden states).
    pub done: Tensor<2, Bool>,
    /// Per-action regression loss weights `[joints]`.
    pub reg_weight: Tensor<1>,
    pub history: usize,
    pub worlds: usize,
    pub joints: usize,
    pub chunk_rows: usize,
    pub regression_rows: u32,
    pub actor_steps: u32,
    pub reg_key: Key,
    pub lr_schedule: &'a LrScheduleCfg,
    pub precision: DType,
    pub device: &'a Device,
}

/// Core policy interface consumed by [`crate::Learner`], [`crate::collector::BpttRolloutCollector`],
/// [`crate::runner::OnPolicyRunner`], and [`crate::Checkpoint`].
pub trait ActorPolicy: Clone + Send + 'static {
    /// Serializable actor architecture specification stored in checkpoints and `run.json`.
    type Spec: Serialize + DeserializeOwned + Clone + Debug + PartialEq + Eq + Send + Sync;
    /// Recurrent hidden state carried across steps (`()` for stateless policies).
    type Hidden: Clone + Send;
    /// Per-step cache saved during forward rollout for VJP and window packing.
    type StepCache;
    /// Time-major observation window consumed by [`Self::fit_regression`].
    type WindowObs;

    /// Constructs a freshly initialized policy from `spec` and `joints` action dimension.
    fn from_spec(spec: Self::Spec, joints: usize, key: Key, device: &Device) -> Result<Self>;

    /// Returns this policy's resolved specification.
    fn spec(&self) -> &Self::Spec;

    /// Replaces the stored specification after loading compatible weights onto a new obs binding.
    fn set_spec(&mut self, spec: Self::Spec);

    /// Short canonical architecture label for logs and `run.json`.
    fn arch_label(spec: &Self::Spec) -> &'static str;

    /// Whether EMA actor observation normalization is enabled for `spec`.
    fn obs_norm_enabled(_spec: &Self::Spec) -> bool {
        false
    }

    /// Primary observation group name (used to locate the active device and for diagnostics).
    fn primary_obs_group(spec: &Self::Spec) -> &str;

    /// Compact human-readable dimension summary for the training startup banner.
    fn summary_banner(spec: &Self::Spec, critic_dim: usize) -> String;

    /// Validates `spec` against `joints` before model initialization or checkpoint restore.
    fn validate_spec(spec: &Self::Spec, joints: usize) -> Result<()>;

    /// Returns `true` when two specs produce identically shaped parameter tensors (ignoring
    /// observation group name bindings).
    fn weights_compatible(a: &Self::Spec, b: &Self::Spec) -> bool;

    /// Initializes the hidden state for `batch` parallel environments.
    fn init_hidden(&self, batch: usize, device: &Device) -> Result<Self::Hidden>;

    /// Zeros hidden state rows where `done` is `true` (no-op for stateless policies).
    fn mask_done_hidden(&self, hidden: Self::Hidden, done: &Tensor<1, Bool>) -> Self::Hidden;

    /// Deterministic evaluation step (invoked on the EMA policy).
    fn act_eval(
        &self,
        obs: &ObsBatch,
        hidden: &Self::Hidden,
        precision: DType,
    ) -> Result<(Tensor<2>, Self::Hidden)>;

    /// Differentiable rollout forward step returning detached actions, next hidden state, and
    /// step cache.
    fn act_bptt_step(
        &self,
        obs: &ObsBatch,
        hidden: &Self::Hidden,
        need_vjp_cache: bool,
        precision: DType,
    ) -> Result<PolicyStep<Self::Hidden, Self::StepCache>>;

    /// Reverse-mode VJP through one policy step, mapping action and next-hidden cotangents back
    /// to per-observation-group gradients and previous-hidden cotangents.
    fn bptt_vjp(
        &self,
        cache: &Self::StepCache,
        hidden_prev: &Self::Hidden,
        d_action: &Tensor<2>,
        d_hidden_next: Option<&Self::Hidden>,
        done: &Tensor<1, Bool>,
        precision: DType,
    ) -> Result<VjpOutput<Self::Hidden>>;

    /// Packs per-step caches into a compact [`Self::WindowObs`] for regression fitting.
    fn pack_window(
        &self,
        caches: &[Self::StepCache],
        initial_hidden: Self::Hidden,
        storage: FloatDType,
    ) -> Result<Self::WindowObs>;

    /// Runs `ctx.actor_steps` supervised regression steps against `ctx.target`, stepping `opt`
    /// and updating any internal observation normalizer. Returns the mean scalar actor loss.
    fn fit_regression(
        &mut self,
        window: &Self::WindowObs,
        ctx: &RegressionCtx<'_>,
        opt: &mut Optimizer,
    ) -> Result<Tensor<1>>;

    /// Returns all trainable parameters in deterministic order.
    fn params(&self) -> Vec<&Parameter>;

    /// Returns mutable references to all trainable parameters in deterministic order.
    fn params_mut(&mut self) -> Vec<&mut Parameter>;

    /// Optional non-parameter state tensors (e.g. `obs_mean`, `obs_var`) persisted per actor copy.
    fn extra_state_tensors(&self) -> Vec<(&'static str, Tensor<1>)> {
        Vec::new()
    }

    /// Restores optional non-parameter state tensors stored under `{prefix}/{name}`.
    fn restore_extra_state(
        &mut self,
        _prefix: &str,
        _files: &BTreeMap<String, PackTensor>,
    ) -> Result<()> {
        Ok(())
    }

    /// Updates this EMA policy from `live` with exponential moving average `decay`.
    fn sync_ema_from(&mut self, live: &Self, decay: f64) {
        for (dst, src) in self.params_mut().into_iter().zip(live.params()) {
            dst.value = ema(&dst.value, &src.value, decay);
        }
    }
}

/// Resolved policy (actor + critic) specification parameterized by the actor's spec type `A`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolicySpec<A = BuiltinActorSpec> {
    pub actor: A,
    pub critic: CriticSpec,
    pub joints: usize,
}

impl<A> PolicySpec<A> {
    /// Creates a policy spec from an arbitrary actor spec, critic spec, and action dimension.
    #[must_use]
    pub fn new(actor: A, critic: CriticSpec, joints: usize) -> Self {
        Self {
            actor,
            critic,
            joints,
        }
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

    /// Validates actor, critic, and action dimensions via `P::validate_spec`.
    pub fn validate_for<P: ActorPolicy<Spec = A>>(&self) -> Result<()> {
        if self.joints == 0 {
            return Err(Error::Invalid("action dimension must be positive".into()));
        }
        if self.critic.obs_dim == 0 {
            return Err(Error::Invalid(
                "critic observation dimension must be positive".into(),
            ));
        }
        P::validate_spec(&self.actor, self.joints)
    }

    /// Returns `true` when actor weights are shape-compatible (ignoring critic and group names).
    #[must_use]
    pub fn actor_weights_compatible<P: ActorPolicy<Spec = A>>(&self, other: &Self) -> bool {
        self.joints == other.joints && P::weights_compatible(&self.actor, &other.actor)
    }

    /// Returns `true` when both actor and critic weights are shape-compatible.
    #[must_use]
    pub fn weights_compatible<P: ActorPolicy<Spec = A>>(&self, other: &Self) -> bool {
        self.actor_weights_compatible::<P>(other) && self.critic.weights_compatible(&other.critic)
    }
}

/// Resolved specification for `surprise-rl`'s built-in generic actor architectures.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum BuiltinActorSpec {
    FeedForward(MlpSpec),
    Recurrent(RecurrentSpec),
}

impl BuiltinActorSpec {
    /// Returns the optional visual encoder spec (present only on [`Self::Recurrent`]).
    #[must_use]
    pub const fn visual(&self) -> Option<&VisualEncoderSpec> {
        match self {
            Self::Recurrent(r) => r.visual.as_ref(),
            Self::FeedForward(_) => None,
        }
    }
}

impl PolicySpec<BuiltinActorSpec> {
    /// Single-stream feed-forward MLP policy specification with default `"policy"` / `"critic"`.
    #[must_use]
    pub fn feed_forward(obs_dim: usize, critic_dim: usize, actions: usize) -> Self {
        Self {
            actor: BuiltinActorSpec::FeedForward(MlpSpec::new(OBS_POLICY, obs_dim)),
            critic: CriticSpec::new(critic_dim),
            joints: actions,
        }
    }

    /// Recurrent GRU + MLP policy specification with default `"policy"` / `"critic"`.
    #[must_use]
    pub fn recurrent(
        obs_dim: usize,
        critic_dim: usize,
        actions: usize,
        recurrent_hidden: usize,
    ) -> Self {
        Self {
            actor: BuiltinActorSpec::Recurrent(RecurrentSpec::new(
                OBS_POLICY,
                obs_dim,
                recurrent_hidden,
            )),
            critic: CriticSpec::new(critic_dim),
            joints: actions,
        }
    }

    /// Overrides the actor MLP hidden widths.
    #[must_use]
    pub fn with_actor_hidden(mut self, actor_hidden: [usize; 3]) -> Self {
        match &mut self.actor {
            BuiltinActorSpec::FeedForward(s) => s.hidden = actor_hidden,
            BuiltinActorSpec::Recurrent(s) => s.hidden = actor_hidden,
        }
        self
    }

    /// Toggles EMA actor observation normalization.
    #[must_use]
    pub fn with_obs_norm(mut self, enable: bool) -> Self {
        match &mut self.actor {
            BuiltinActorSpec::FeedForward(s) => s.obs_norm = enable,
            BuiltinActorSpec::Recurrent(s) => s.obs_norm = enable,
        }
        self
    }

    /// Attaches a configurable 2D CNN [`VisualEncoderSpec`] to a [`BuiltinActorSpec::Recurrent`]
    /// policy.
    #[must_use]
    pub fn with_visual(mut self, spec: VisualEncoderSpec) -> Self {
        if let BuiltinActorSpec::Recurrent(r) = &mut self.actor {
            r.visual = Some(spec);
        }
        self
    }

    /// Validates this built-in policy spec.
    pub fn validate(&self) -> Result<()> {
        self.validate_for::<BuiltinPolicy>()
    }
}

/// Step cache for [`BuiltinPolicy`].
#[non_exhaustive]
pub enum BuiltinStepCache {
    Mlp(Box<Tensor<2>>),
    Recurrent(Box<RecurrentStepCache>),
}

/// Window observations for [`BuiltinPolicy`].
#[non_exhaustive]
pub enum BuiltinWindowObs {
    Mlp(Box<MlpWindowObs>),
    Recurrent(Box<RecurrentWindowObs>),
}

#[derive(Clone)]
enum BuiltinPolicyInner {
    Mlp(MlpPolicy),
    Recurrent(RecurrentPolicy),
}

/// Config-driven built-in actor policy covering general MLP and GRU (+ optional CNN) models.
#[derive(Clone)]
pub struct BuiltinPolicy {
    spec: BuiltinActorSpec,
    inner: BuiltinPolicyInner,
}

impl ActorPolicy for BuiltinPolicy {
    type Spec = BuiltinActorSpec;
    type Hidden = Option<Tensor<2>>;
    type StepCache = BuiltinStepCache;
    type WindowObs = BuiltinWindowObs;

    fn from_spec(spec: Self::Spec, joints: usize, key: Key, device: &Device) -> Result<Self> {
        let inner = match spec.clone() {
            BuiltinActorSpec::FeedForward(s) => {
                BuiltinPolicyInner::Mlp(MlpPolicy::from_spec(s, joints, key, device)?)
            }
            BuiltinActorSpec::Recurrent(s) => {
                BuiltinPolicyInner::Recurrent(RecurrentPolicy::from_spec(s, joints, key, device)?)
            }
        };
        Ok(Self { spec, inner })
    }

    fn spec(&self) -> &Self::Spec {
        &self.spec
    }

    fn set_spec(&mut self, spec: Self::Spec) {
        match (&mut self.inner, &spec) {
            (BuiltinPolicyInner::Mlp(p), BuiltinActorSpec::FeedForward(s)) => {
                p.set_spec(s.clone());
                self.spec = spec;
            }
            (BuiltinPolicyInner::Recurrent(p), BuiltinActorSpec::Recurrent(s)) => {
                p.set_spec(s.clone());
                self.spec = spec;
            }
            _ => {}
        }
    }

    fn arch_label(spec: &Self::Spec) -> &'static str {
        match spec {
            BuiltinActorSpec::FeedForward(s) => MlpPolicy::arch_label(s),
            BuiltinActorSpec::Recurrent(s) => RecurrentPolicy::arch_label(s),
        }
    }

    fn obs_norm_enabled(spec: &Self::Spec) -> bool {
        match spec {
            BuiltinActorSpec::FeedForward(s) => MlpPolicy::obs_norm_enabled(s),
            BuiltinActorSpec::Recurrent(s) => RecurrentPolicy::obs_norm_enabled(s),
        }
    }

    fn primary_obs_group(spec: &Self::Spec) -> &str {
        match spec {
            BuiltinActorSpec::FeedForward(s) => MlpPolicy::primary_obs_group(s),
            BuiltinActorSpec::Recurrent(s) => RecurrentPolicy::primary_obs_group(s),
        }
    }

    fn summary_banner(spec: &Self::Spec, critic_dim: usize) -> String {
        match spec {
            BuiltinActorSpec::FeedForward(s) => MlpPolicy::summary_banner(s, critic_dim),
            BuiltinActorSpec::Recurrent(s) => RecurrentPolicy::summary_banner(s, critic_dim),
        }
    }

    fn validate_spec(spec: &Self::Spec, joints: usize) -> Result<()> {
        match spec {
            BuiltinActorSpec::FeedForward(s) => MlpPolicy::validate_spec(s, joints),
            BuiltinActorSpec::Recurrent(s) => RecurrentPolicy::validate_spec(s, joints),
        }
    }

    fn weights_compatible(a: &Self::Spec, b: &Self::Spec) -> bool {
        match (a, b) {
            (BuiltinActorSpec::FeedForward(x), BuiltinActorSpec::FeedForward(y)) => {
                MlpPolicy::weights_compatible(x, y)
            }
            (BuiltinActorSpec::Recurrent(x), BuiltinActorSpec::Recurrent(y)) => {
                RecurrentPolicy::weights_compatible(x, y)
            }
            _ => false,
        }
    }

    fn init_hidden(&self, batch: usize, device: &Device) -> Result<Self::Hidden> {
        match &self.inner {
            BuiltinPolicyInner::Mlp(_) => Ok(None),
            BuiltinPolicyInner::Recurrent(p) => Ok(Some(p.init_hidden(batch, device)?)),
        }
    }

    fn mask_done_hidden(&self, hidden: Self::Hidden, done: &Tensor<1, Bool>) -> Self::Hidden {
        match (&self.inner, hidden) {
            (BuiltinPolicyInner::Recurrent(p), Some(h)) => Some(p.mask_done_hidden(h, done)),
            _ => None,
        }
    }

    fn act_eval(
        &self,
        obs: &ObsBatch,
        hidden: &Self::Hidden,
        precision: DType,
    ) -> Result<(Tensor<2>, Self::Hidden)> {
        match &self.inner {
            BuiltinPolicyInner::Mlp(p) => {
                let (act, ()) = p.act_eval(obs, &(), precision)?;
                Ok((act, None))
            }
            BuiltinPolicyInner::Recurrent(p) => {
                let h = hidden
                    .as_ref()
                    .ok_or_else(|| Error::Invalid("missing recurrent hidden state".into()))?;
                let (act, next_h) = p.act_eval(obs, h, precision)?;
                Ok((act, Some(next_h)))
            }
        }
    }

    fn act_bptt_step(
        &self,
        obs: &ObsBatch,
        hidden: &Self::Hidden,
        need_vjp_cache: bool,
        precision: DType,
    ) -> Result<PolicyStep<Self::Hidden, Self::StepCache>> {
        match &self.inner {
            BuiltinPolicyInner::Mlp(p) => {
                let step = p.act_bptt_step(obs, &(), need_vjp_cache, precision)?;
                Ok(PolicyStep {
                    action: step.action,
                    next_hidden: None,
                    cache: BuiltinStepCache::Mlp(Box::new(step.cache)),
                })
            }
            BuiltinPolicyInner::Recurrent(p) => {
                let h = hidden
                    .as_ref()
                    .ok_or_else(|| Error::Invalid("missing recurrent hidden state".into()))?;
                let step = p.act_bptt_step(obs, h, need_vjp_cache, precision)?;
                Ok(PolicyStep {
                    action: step.action,
                    next_hidden: Some(step.next_hidden),
                    cache: BuiltinStepCache::Recurrent(Box::new(step.cache)),
                })
            }
        }
    }

    fn bptt_vjp(
        &self,
        cache: &Self::StepCache,
        hidden_prev: &Self::Hidden,
        d_action: &Tensor<2>,
        d_hidden_next: Option<&Self::Hidden>,
        done: &Tensor<1, Bool>,
        precision: DType,
    ) -> Result<VjpOutput<Self::Hidden>> {
        match (&self.inner, cache) {
            (BuiltinPolicyInner::Mlp(p), BuiltinStepCache::Mlp(obs)) => {
                let out = p.bptt_vjp(obs.as_ref(), &(), d_action, None, done, precision)?;
                Ok(VjpOutput {
                    d_obs: out.d_obs,
                    d_hidden_prev: None,
                })
            }
            (BuiltinPolicyInner::Recurrent(p), BuiltinStepCache::Recurrent(rec)) => {
                let h_prev = hidden_prev.as_ref().ok_or_else(|| {
                    Error::Invalid("missing recurrent hidden state in VJP".into())
                })?;
                let dh_next = d_hidden_next.and_then(|opt| opt.as_ref());
                let out = p.bptt_vjp(rec, h_prev, d_action, dh_next, done, precision)?;
                Ok(VjpOutput {
                    d_obs: out.d_obs,
                    d_hidden_prev: out.d_hidden_prev.map(Some),
                })
            }
            _ => Err(Error::Invalid(
                "mismatched BuiltinPolicy variant and step cache".into(),
            )),
        }
    }

    fn pack_window(
        &self,
        caches: &[Self::StepCache],
        initial_hidden: Self::Hidden,
        storage: FloatDType,
    ) -> Result<Self::WindowObs> {
        match &self.inner {
            BuiltinPolicyInner::Mlp(p) => {
                let mut steps = Vec::with_capacity(caches.len());
                for c in caches {
                    let BuiltinStepCache::Mlp(obs) = c else {
                        return Err(Error::Invalid("mismatched Mlp step cache".into()));
                    };
                    steps.push((**obs).clone());
                }
                Ok(BuiltinWindowObs::Mlp(Box::new(p.pack_window(
                    &steps,
                    (),
                    storage,
                )?)))
            }
            BuiltinPolicyInner::Recurrent(p) => {
                let h0 = initial_hidden.ok_or_else(|| {
                    Error::Invalid("missing initial recurrent hidden state".into())
                })?;
                let mut steps = Vec::with_capacity(caches.len());
                for c in caches {
                    let BuiltinStepCache::Recurrent(rec) = c else {
                        return Err(Error::Invalid("mismatched Recurrent step cache".into()));
                    };
                    steps.push((**rec).clone());
                }
                Ok(BuiltinWindowObs::Recurrent(Box::new(
                    p.pack_window(&steps, h0, storage)?,
                )))
            }
        }
    }

    fn fit_regression(
        &mut self,
        window: &Self::WindowObs,
        ctx: &RegressionCtx<'_>,
        opt: &mut Optimizer,
    ) -> Result<Tensor<1>> {
        match (&mut self.inner, window) {
            (BuiltinPolicyInner::Mlp(p), BuiltinWindowObs::Mlp(w)) => {
                p.fit_regression(w.as_ref(), ctx, opt)
            }
            (BuiltinPolicyInner::Recurrent(p), BuiltinWindowObs::Recurrent(w)) => {
                p.fit_regression(w.as_ref(), ctx, opt)
            }
            _ => Err(Error::Invalid(
                "mismatched BuiltinPolicy variant and window".into(),
            )),
        }
    }

    fn params(&self) -> Vec<&Parameter> {
        match &self.inner {
            BuiltinPolicyInner::Mlp(p) => p.params(),
            BuiltinPolicyInner::Recurrent(p) => p.params(),
        }
    }

    fn params_mut(&mut self) -> Vec<&mut Parameter> {
        match &mut self.inner {
            BuiltinPolicyInner::Mlp(p) => p.params_mut(),
            BuiltinPolicyInner::Recurrent(p) => p.params_mut(),
        }
    }

    fn extra_state_tensors(&self) -> Vec<(&'static str, Tensor<1>)> {
        match &self.inner {
            BuiltinPolicyInner::Mlp(p) => p.extra_state_tensors(),
            BuiltinPolicyInner::Recurrent(p) => p.extra_state_tensors(),
        }
    }

    fn restore_extra_state(
        &mut self,
        prefix: &str,
        files: &BTreeMap<String, PackTensor>,
    ) -> Result<()> {
        match &mut self.inner {
            BuiltinPolicyInner::Mlp(p) => p.restore_extra_state(prefix, files),
            BuiltinPolicyInner::Recurrent(p) => p.restore_extra_state(prefix, files),
        }
    }

    fn sync_ema_from(&mut self, live: &Self, decay: f64) {
        match (&mut self.inner, &live.inner) {
            (BuiltinPolicyInner::Mlp(dst), BuiltinPolicyInner::Mlp(src)) => {
                dst.sync_ema_from(src, decay)
            }
            (BuiltinPolicyInner::Recurrent(dst), BuiltinPolicyInner::Recurrent(src)) => {
                dst.sync_ema_from(src, decay)
            }
            _ => {}
        }
    }
}
