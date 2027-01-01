//! Runner configuration, declarative actor/critic architecture specs, CLI overrides, and
//! [`PolicySpec`] / [`ActionLayout`] resolution from generic [`ObsGroupsSpec`] / [`ActionSpec`].

use crate::nn::{CnnCfg, DEFAULT_CRITIC_HIDDEN, DEFAULT_FF_ACTOR_HIDDEN, VisualEncoderSpec};
use crate::policy::{BuiltinActorSpec, MlpSpec, PolicySpec, RecurrentSpec};
use crate::runner::StartMode;
use crate::{
    ActionKind, ActionLayout, CriticSpec, Error, HORIZON, LrScheduleCfg, OBS_CRITIC, OBS_POLICY,
    Result, UPDATES, WORLDS,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::{Path, PathBuf};
use surprise_lab::assets::Model;
use surprise_lab::envs::{
    ActionSpec, ManagerBasedRlEnv, ObsGroupSpec, ObsGroupsSpec, PhysicsBackend, VecEnv,
};

/// Declarative, dimension-free 2D visual encoder configuration bound to an observation group.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisualCfg {
    pub obs_group: String,
    pub cnn: CnnCfg,
}

impl VisualCfg {
    /// Creates a visual encoder config with an explicit [`CnnCfg`].
    #[must_use]
    pub fn new(obs_group: impl Into<String>, cnn: CnnCfg) -> Self {
        Self {
            obs_group: obs_group.into(),
            cnn,
        }
    }

    /// Creates a visual encoder config using the standard 3-layer depth CNN preset
    /// ([`CnnCfg::depth_default`]).
    #[must_use]
    pub fn depth(obs_group: impl Into<String>, latent_dim: usize) -> Self {
        Self::new(obs_group, CnnCfg::depth_default(latent_dim))
    }
}

/// Resolves `[channels, height, width]` from any spatial [`ObsGroupSpec`] without restricting
/// observation modality (supports 2D `[H, W]`, stacked history / multi-camera 2D terms, and
/// channel-first 3D `[C, H, W]` terms).
pub fn resolve_visual_shape(vis_grp: &ObsGroupSpec) -> Result<[usize; 3]> {
    if vis_grp.terms.is_empty() {
        return Err(Error::Invalid(format!(
            "visual observation group `{}` must contain at least one spatial term",
            vis_grp.name
        )));
    }
    if vis_grp.history_len == 0 {
        return Err(Error::Invalid(format!(
            "visual observation group `{}` must have history_len >= 1",
            vis_grp.name
        )));
    }
    let first_shape = vis_grp.terms[0].shape.as_slice();
    let (h, w) = match first_shape {
        &[h, w] | &[_, h, w] => (h, w),
        other => {
            return Err(Error::Invalid(format!(
                "visual term `{}` in group `{}` must have 2D [H, W] or 3D [C, H, W] shape, got {other:?}",
                vis_grp.terms[0].name, vis_grp.name
            )));
        }
    };
    let mut frame_channels = 0usize;
    for term in &vis_grp.terms {
        let (tc, th, tw) = match term.shape.as_slice() {
            &[th, tw] => (1usize, th, tw),
            &[tc, th, tw] => (tc, th, tw),
            other => {
                return Err(Error::Invalid(format!(
                    "visual term `{}` in group `{}` must have 2D [H, W] or 3D [C, H, W] shape, got {other:?}",
                    term.name, vis_grp.name
                )));
            }
        };
        if th != h || tw != w {
            return Err(Error::Invalid(format!(
                "visual term `{}` in group `{}` has spatial shape {th}x{tw}, expected {h}x{w}",
                term.name, vis_grp.name
            )));
        }
        frame_channels = frame_channels.saturating_add(tc);
    }
    let channels = frame_channels.saturating_mul(vis_grp.history_len);
    let expected_dim = channels.checked_mul(h).and_then(|v| v.checked_mul(w));
    if expected_dim != Some(vis_grp.dim) {
        return Err(Error::ShapeMismatch {
            context: "visual observation group dim",
            expected: format!("{channels}x{h}x{w}"),
            actual: vis_grp.dim.to_string(),
        });
    }
    Ok([channels, h, w])
}

/// Declarative, dimension-free actor topology configuration paired with a task's [`RunnerCfg`].
///
/// Built-in generic policies (`FeedForward`, `Recurrent`) resolve directly into
/// [`PolicySpec<BuiltinActorSpec>`] via [`RunnerCfg::build_policy_spec`]. Tasks providing their
/// own custom [`crate::policy::ActorPolicy`] implementation declare [`ArchCfg::Custom`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ArchCfg {
    FeedForward {
        obs_group: String,
        hidden: [usize; 3],
        obs_norm: bool,
    },
    Recurrent {
        obs_group: String,
        hidden: [usize; 3],
        recurrent_hidden: usize,
        obs_norm: bool,
        visual: Option<VisualCfg>,
    },
    /// Task-owned custom [`crate::policy::ActorPolicy`] constructed outside `surprise-rl`.
    Custom { label: String },
}

impl ArchCfg {
    /// Default single-stream feed-forward actor bound to `"policy"`.
    #[must_use]
    pub fn feed_forward() -> Self {
        Self::FeedForward {
            obs_group: OBS_POLICY.into(),
            hidden: DEFAULT_FF_ACTOR_HIDDEN,
            obs_norm: false,
        }
    }

    /// Default recurrent GRU actor bound to `"policy"`.
    #[must_use]
    pub fn recurrent(recurrent_hidden: usize) -> Self {
        Self::Recurrent {
            obs_group: OBS_POLICY.into(),
            hidden: DEFAULT_FF_ACTOR_HIDDEN,
            recurrent_hidden,
            obs_norm: false,
            visual: None,
        }
    }

    /// Declares a task-owned custom [`crate::policy::ActorPolicy`] (e.g. `"custom_actor"`).
    #[must_use]
    pub fn custom(label: impl Into<String>) -> Self {
        Self::Custom {
            label: label.into(),
        }
    }

    /// Overrides the actor observation group binding (single-stream built-in architectures).
    #[must_use]
    pub fn with_obs_group(mut self, group: impl Into<String>) -> Self {
        match &mut self {
            Self::FeedForward { obs_group, .. } | Self::Recurrent { obs_group, .. } => {
                *obs_group = group.into();
            }
            Self::Custom { .. } => {}
        }
        self
    }

    /// Overrides the actor MLP hidden widths (single-stream built-in architectures).
    #[must_use]
    pub fn with_hidden(mut self, widths: [usize; 3]) -> Self {
        match &mut self {
            Self::FeedForward { hidden, .. } | Self::Recurrent { hidden, .. } => {
                *hidden = widths;
            }
            Self::Custom { .. } => {}
        }
        self
    }

    /// Toggles EMA actor observation normalization (single-stream built-in architectures).
    #[must_use]
    pub fn with_obs_norm(mut self, enable: bool) -> Self {
        match &mut self {
            Self::FeedForward { obs_norm, .. } | Self::Recurrent { obs_norm, .. } => {
                *obs_norm = enable;
            }
            Self::Custom { .. } => {}
        }
        self
    }

    /// Attaches a 2D visual encoder using [`CnnCfg::depth_default`] (`Recurrent` only).
    #[must_use]
    pub fn with_visual(mut self, obs_group: impl Into<String>, latent_dim: usize) -> Self {
        if let Self::Recurrent { visual, .. } = &mut self {
            *visual = Some(VisualCfg::depth(obs_group, latent_dim));
        }
        self
    }

    /// Attaches a 2D visual encoder with an explicit [`CnnCfg`] (`Recurrent` only).
    #[must_use]
    pub fn with_visual_cnn(mut self, obs_group: impl Into<String>, cnn: CnnCfg) -> Self {
        if let Self::Recurrent { visual, .. } = &mut self {
            *visual = Some(VisualCfg::new(obs_group, cnn));
        }
        self
    }

    /// Returns whether EMA actor observation normalization is enabled.
    #[must_use]
    pub const fn obs_norm(&self) -> bool {
        match self {
            Self::FeedForward { obs_norm, .. } | Self::Recurrent { obs_norm, .. } => *obs_norm,
            Self::Custom { .. } => false,
        }
    }

    /// Short human-readable architecture tag for CLI listings.
    #[must_use]
    pub fn label(&self) -> &str {
        match self {
            Self::FeedForward { .. } => "ff",
            Self::Recurrent {
                visual: Some(_), ..
            } => "gru+cnn",
            Self::Recurrent { visual: None, .. } => "gru",
            Self::Custom { label } => label,
        }
    }
}

/// Declarative, dimension-free critic configuration bound to an observation group.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CriticCfg {
    pub obs_group: String,
    pub hidden: [usize; 3],
}

impl Default for CriticCfg {
    fn default() -> Self {
        Self {
            obs_group: OBS_CRITIC.into(),
            hidden: DEFAULT_CRITIC_HIDDEN,
        }
    }
}

impl CriticCfg {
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
}

/// Algorithm / runner hyperparameters paired with an environment task.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunnerCfg {
    pub worlds: usize,
    pub horizon: usize,
    pub regression_rows: u32,
    pub chunk_rows: usize,
    pub updates: usize,
    /// Optional periodic deterministic evaluation cadence (in updates) during training.
    /// `None` disables periodic evaluation for this task.
    #[serde(default)]
    pub eval_interval: Option<usize>,
    pub lr_schedule: LrScheduleCfg,
    pub arch: ArchCfg,
    pub critic: CriticCfg,
    /// Default experiment directory / tracker run name under `logs/`.
    #[serde(default)]
    pub experiment_name: Option<String>,
    /// Optional default dataset directory for data-backed tasks when `--data` is omitted.
    #[serde(default)]
    pub default_data: Option<String>,
}

impl RunnerCfg {
    /// Standard humanoid BPTT defaults (`2048w x 64h`, 24,000 updates).
    #[must_use]
    pub fn humanoid_default() -> Self {
        Self {
            worlds: WORLDS,
            horizon: HORIZON,
            regression_rows: 8192,
            chunk_rows: 16384,
            updates: UPDATES,
            eval_interval: Some(1000),
            lr_schedule: LrScheduleCfg::from_scratch(),
            arch: ArchCfg::feed_forward(),
            critic: CriticCfg::default(),
            experiment_name: None,
            default_data: None,
        }
    }

    /// Sets the periodic deterministic evaluation cadence (in updates), or `None` to disable.
    #[must_use]
    pub const fn with_eval_interval(mut self, interval: Option<usize>) -> Self {
        self.eval_interval = interval;
        self
    }

    /// Sets the default experiment directory / tracker run name.
    #[must_use]
    pub fn with_experiment_name(mut self, name: impl Into<String>) -> Self {
        self.experiment_name = Some(name.into());
        self
    }

    /// Sets the default dataset directory used when `--data` is omitted.
    #[must_use]
    pub fn with_default_data(mut self, path: impl Into<String>) -> Self {
        self.default_data = Some(path.into());
        self
    }

    /// Resolves the dataset directory: uses `explicit` when provided, otherwise `self.default_data`
    /// when present on disk (falling back to `"data"` when `"data"` exists).
    #[must_use]
    pub fn resolve_data_dir(&self, explicit: Option<&Path>) -> PathBuf {
        if let Some(dir) = explicit {
            return dir.to_path_buf();
        }
        if let Some(default) = self.default_data.as_deref() {
            let path = PathBuf::from(default);
            if path.exists() {
                return path;
            }
            let fallback = PathBuf::from("data");
            if fallback.exists() {
                return fallback;
            }
            return path;
        }
        PathBuf::from("data")
    }

    /// Resolves the default output root directory under `logs/` when `--output` is omitted.
    #[must_use]
    pub fn default_output_root(&self, task_id: &str) -> PathBuf {
        let name = self
            .experiment_name
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(task_id);
        Path::new("logs").join(name)
    }

    /// Resolves and validates a [`CriticSpec`] against any [`ObsGroupsSpec`].
    pub fn build_critic_spec(&self, obs_spec: &ObsGroupsSpec) -> Result<CriticSpec> {
        let critic_group = obs_spec.get(&self.critic.obs_group).ok_or_else(|| {
            Error::Invalid(format!(
                "environment missing declared critic observation group `{}`",
                self.critic.obs_group
            ))
        })?;
        Ok(CriticSpec {
            obs_group: self.critic.obs_group.clone(),
            obs_dim: critic_group.dim,
            hidden: self.critic.hidden,
        })
    }

    /// Resolves and validates a built-in [`PolicySpec<BuiltinActorSpec>`] from [`Self::arch`] and
    /// [`Self::critic`] against any [`ObsGroupsSpec`] and [`ActionSpec`].
    pub fn build_policy_spec(
        &self,
        obs_spec: &ObsGroupsSpec,
        action_spec: &ActionSpec,
    ) -> Result<PolicySpec<BuiltinActorSpec>> {
        let critic = self.build_critic_spec(obs_spec)?;
        let actor = match &self.arch {
            ArchCfg::FeedForward {
                obs_group,
                hidden,
                obs_norm,
            } => {
                let grp = obs_spec.get(obs_group).ok_or_else(|| {
                    Error::Invalid(format!(
                        "environment missing declared actor observation group `{obs_group}`"
                    ))
                })?;
                BuiltinActorSpec::FeedForward(MlpSpec {
                    obs_group: obs_group.clone(),
                    obs_dim: grp.dim,
                    hidden: *hidden,
                    obs_norm: *obs_norm,
                })
            }
            ArchCfg::Recurrent {
                obs_group,
                hidden,
                recurrent_hidden,
                obs_norm,
                visual,
            } => {
                let grp = obs_spec.get(obs_group).ok_or_else(|| {
                    Error::Invalid(format!(
                        "environment missing declared actor observation group `{obs_group}`"
                    ))
                })?;
                let resolved_visual = match visual {
                    Some(vis) => {
                        let vis_grp = obs_spec.get(&vis.obs_group).ok_or_else(|| {
                            Error::Invalid(format!(
                                "environment missing declared visual observation group `{}`",
                                vis.obs_group
                            ))
                        })?;
                        let [c, h, w] = resolve_visual_shape(vis_grp)?;
                        Some(VisualEncoderSpec::new(
                            vis.obs_group.clone(),
                            c,
                            h,
                            w,
                            vis.cnn.clone(),
                        ))
                    }
                    None => None,
                };
                BuiltinActorSpec::Recurrent(RecurrentSpec {
                    obs_group: obs_group.clone(),
                    obs_dim: grp.dim,
                    hidden: *hidden,
                    recurrent_hidden: *recurrent_hidden,
                    obs_norm: *obs_norm,
                    visual: resolved_visual,
                })
            }
            ArchCfg::Custom { label } => {
                return Err(Error::Invalid(format!(
                    "custom policy architecture `{label}` must be resolved by its owning task driver"
                )));
            }
        };
        let spec = PolicySpec::new(actor, critic, action_spec.dim);
        spec.validate()?;
        Ok(spec)
    }

    /// Convenience wrapper calling [`Self::build_policy_spec`] on any [`VecEnv`].
    pub fn policy_spec_for_env<E: VecEnv>(&self, env: &E) -> Result<PolicySpec<BuiltinActorSpec>> {
        self.build_policy_spec(env.obs_spec(), env.action_spec())
    }
}

/// CLI or programmatic overrides applied onto a resolved task's [`RunnerCfg`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RunnerOverrides {
    /// Override actor EMA `EmpiricalNormalization`.
    pub obs_normalization: Option<bool>,
    /// Override actor MLP hidden layer widths.
    pub actor_hidden: Option<[usize; 3]>,
    /// Override critic MLP hidden layer widths.
    pub critic_hidden: Option<[usize; 3]>,
}

impl RunnerOverrides {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.obs_normalization.is_none()
            && self.actor_hidden.is_none()
            && self.critic_hidden.is_none()
    }

    /// Applies any configured overrides onto `cfg` in place.
    pub fn apply(&self, cfg: &mut RunnerCfg) {
        if let Some(enable) = self.obs_normalization {
            match &mut cfg.arch {
                ArchCfg::FeedForward { obs_norm, .. } | ArchCfg::Recurrent { obs_norm, .. } => {
                    *obs_norm = enable;
                }
                ArchCfg::Custom { .. } => {}
            }
        }
        if let Some(widths) = self.actor_hidden {
            match &mut cfg.arch {
                ArchCfg::FeedForward { hidden, .. } | ArchCfg::Recurrent { hidden, .. } => {
                    *hidden = widths;
                }
                ArchCfg::Custom { .. } => {}
            }
        }
        if let Some(widths) = self.critic_hidden {
            cfg.critic.hidden = widths;
        }
    }
}

/// Validated rollout window dimensions (`worlds * horizon` + regression batch size).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dimensions {
    pub worlds: usize,
    pub horizon: usize,
    pub regression_rows: u32,
}

impl Default for Dimensions {
    fn default() -> Self {
        Self {
            worlds: WORLDS,
            horizon: HORIZON,
            regression_rows: 8192,
        }
    }
}

/// Algorithm-level training schedule passed to [`crate::runner::OnPolicyRunner`].
#[derive(Clone, Copy, Debug, Default)]
pub struct TrainSchedule<'a> {
    pub seed: u64,
    pub chunk_rows: Option<usize>,
    pub resume: Option<&'a Path>,
    pub init_policy: Option<&'a Path>,
    pub until_update: Option<usize>,
    pub worlds: Option<usize>,
    pub horizon: Option<usize>,
    pub regression_rows: Option<u32>,
}

impl TrainSchedule<'_> {
    /// Resolves and validates rollout window dimensions against `base` defaults.
    pub fn dimensions(&self, base: Dimensions) -> Result<Dimensions> {
        let dims = Dimensions {
            worlds: self.worlds.unwrap_or(base.worlds),
            horizon: self.horizon.unwrap_or(base.horizon),
            regression_rows: self.regression_rows.unwrap_or(base.regression_rows),
        };
        let rows = dims
            .worlds
            .checked_mul(dims.horizon)
            .ok_or_else(|| Error::InvalidSchedule {
                field: "window",
                reason: "worlds * horizon overflow".into(),
            })?;
        if rows < 4 || !rows.is_multiple_of(4) || u32::try_from(rows).is_err() {
            return Err(Error::InvalidSchedule {
                field: "window",
                reason: "must fit u32 and contain four equal nonempty critic minibatches".into(),
            });
        }
        if dims.regression_rows == 0 {
            return Err(Error::InvalidSchedule {
                field: "regression_rows",
                reason: "must be positive".into(),
            });
        }
        Ok(dims)
    }

    /// Parses the mutually exclusive `(resume, init_policy)` CLI pair into a [`StartMode`].
    pub fn start_mode(&self) -> Result<StartMode> {
        match (self.resume, self.init_policy) {
            (Some(_), Some(_)) => Err(Error::InvalidSchedule {
                field: "resume",
                reason: "cannot specify both resume and init_policy".into(),
            }),
            (Some(path), None) => Ok(StartMode::Resume(path.to_path_buf())),
            (None, Some(path)) => Ok(StartMode::WarmStart(path.to_path_buf())),
            (None, None) => Ok(StartMode::Fresh),
        }
    }
}

/// Builds an [`ActionLayout`] from per-action velocity flags, scales, and robot step deltas.
pub fn action_layout_from_parts(
    vel_flags: &[bool],
    scales: &[f64],
    model: &Model,
) -> Result<ActionLayout> {
    let kinds: Vec<ActionKind> = vel_flags
        .iter()
        .map(|&is_vel| {
            if is_vel {
                ActionKind::Velocity
            } else {
                ActionKind::Position
            }
        })
        .collect();
    ActionLayout::from_kinds_and_scales(
        &kinds,
        scales,
        model.position_step_delta,
        model.velocity_step_delta,
    )
}

/// Derives the [`ActionLayout`] directly from a compiled [`ManagerBasedRlEnv`].
pub fn action_layout_for_env<B: PhysicsBackend>(
    env: &ManagerBasedRlEnv<B>,
) -> Result<ActionLayout> {
    action_layout_from_parts(
        env.action_velocity_flags(),
        env.action_scales(),
        env.model(),
    )
}

/// Serializes [`ActionLayout`] groups into JSON metadata for `run.json`.
#[must_use]
pub fn action_groups_json(action_layout: &ActionLayout) -> Vec<serde_json::Value> {
    action_layout
        .groups()
        .iter()
        .map(|g| {
            let kind = match g.kind() {
                ActionKind::Position => "position",
                ActionKind::Velocity => "velocity",
            };
            json!({
                "kind": kind,
                "indices": g.indices(),
                "delta": g.delta(),
            })
        })
        .collect()
}
