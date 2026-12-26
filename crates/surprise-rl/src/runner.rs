//! Task- and environment-agnostic on-policy differentiable BPTT runner ([`OnPolicyRunner`])
//! built directly on [`DiffVecEnv`], [`BpttRolloutCollector`], and [`Learner`].
//!
//! Callers supply a validated [`RunConfig`] carrying an explicit [`PolicySpec`] and
//! [`ActionLayout`], so [`OnPolicyRunner`] works identically with
//! `surprise_lab::envs::ManagerBasedRlEnv` and any custom [`DiffVecEnv`] implementation.
//! Task-specific lifecycle extensions (adaptive motion-frame sampling, periodic clip probes,
//! and periodic evaluation) are injected through [`TrainingHooks`].

use crate::collector::{BpttRolloutCollector, RolloutBatch, init_hidden_opt};
use crate::config::{Dimensions, action_groups_json, policy_arch_label};
use crate::io::put_json;
use crate::tracker::{
    CurriculumMetrics, TrackerConfig, TrackerMode, TrainingTracker, UpdateMetrics,
};
use crate::{
    ActionKind, ActionLayout, Checkpoint, Error, Learner, LrScheduleCfg, PolicySpec, Result,
    RobotMetadata, UPDATES, Update,
};
use burn::store::burn_pack::Tensor as PackTensor;
use burn::tensor::Device;
use serde_json::json;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;
use surprise_kernel::random::Key;
use surprise_lab::envs::DiffVecEnv;
use surprise_lab::managers::CurriculumState;

/// Default periodic evaluation interval (in updates) passed to [`TrainingHooks::on_periodic_eval`].
pub const PERIODIC_EVAL_EVERY: usize = 1000;

/// Returns the JSON curriculum sidecar path associated with a `.bpk` checkpoint.
#[must_use]
pub fn curriculum_sidecar_path(ckpt_path: &Path) -> PathBuf {
    if ckpt_path.extension().and_then(|ext| ext.to_str()) == Some("bpk") {
        ckpt_path.with_extension("curriculum.json")
    } else {
        let mut os = ckpt_path.as_os_str().to_os_string();
        os.push(".curriculum.json");
        PathBuf::from(os)
    }
}

/// How an [`OnPolicyRunner`] training session initializes learner weights and iteration state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum StartMode {
    /// Initialize actor and critic from scratch using `seed`.
    #[default]
    Fresh,
    /// Warm-start actor policy weights from a checkpoint while starting iteration at `0`.
    WarmStart(PathBuf),
    /// Resume full learner, optimizer, curriculum, and hook state from a checkpoint.
    Resume(PathBuf),
}

/// Optional periodic evaluation summary returned by [`TrainingHooks::on_periodic_eval`].
#[derive(Clone, Debug)]
pub struct HookEvalReport {
    pub survived_clips: usize,
    pub total_clips: usize,
    pub survival_rate: f64,
    pub mean_alive_frac: f64,
    pub mean_episode_return: f64,
    pub mean_step_reward: f64,
    pub eval_s: f64,
    pub metrics: BTreeMap<String, f64>,
    pub tracker_scalars: BTreeMap<String, f64>,
    /// Optional task-specific suffix appended to the periodic eval summary log line
    /// (for example, `"jnt_err=0.0412"`).
    pub extra_summary: Option<String>,
}

/// Optional task-specific callbacks injected into [`OnPolicyRunner::run_with_hooks`].
pub trait TrainingHooks<E: DiffVecEnv> {
    /// Restores task-specific state (such as adaptive sampler bins and cumulative seconds)
    /// from a resumed [`Checkpoint`]. Returns restored cumulative training seconds when stored.
    fn restore_checkpoint(
        &mut self,
        _ckpt: &Checkpoint,
        _dims: Dimensions,
        _env: &mut E,
        _iteration: usize,
    ) -> Result<f64> {
        Ok(0.0)
    }

    /// Writes any task-specific resolved config artifacts into the run output directory.
    fn write_run_artifacts(&self, _out_dir: &Path, _seed: u64, _dims: Dimensions) -> Result<()> {
        Ok(())
    }

    /// Runs once before the training loop begins (e.g., draws initial frames and resets env).
    fn before_start(
        &mut self,
        _env: &mut E,
        _dims: Dimensions,
        _kr_init: Key,
        _device: &Device,
    ) -> Result<()> {
        Ok(())
    }

    /// Runs before each rollout window (e.g., prepares task-specific reset samples).
    /// Returns `true` if the hook already prepared the environment for the upcoming rollout.
    fn prepare_step(
        &mut self,
        _env: &mut E,
        _dims: Dimensions,
        _step_key: Key,
        _device: &Device,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Runs immediately after [`BpttRolloutCollector::collect_bptt`] and before the learner update.
    fn after_collect(&mut self, _env: &mut E) -> Result<()> {
        Ok(())
    }

    /// Runs after [`Learner`] update; may update adaptive samplers and run periodic probes.
    /// Returns optional probe wall time in seconds.
    fn after_update(
        &mut self,
        _update_idx: usize,
        _until: usize,
        _dims: Dimensions,
        _update: &Update,
        _env: &mut E,
        _learner: &Learner,
    ) -> Result<Option<f64>> {
        Ok(None)
    }

    /// Extra tensors to pack into checkpoints alongside policy/critic weights.
    fn checkpoint_tensors(&self) -> Vec<PackTensor> {
        Vec::new()
    }

    /// Whether to record `training_seconds`, `worlds`, `horizon`, `regression_rows` scalars
    /// in the checkpoint for strict resume validation.
    fn persist_run_scalars(&self) -> bool {
        false
    }

    /// Runs every [`PERIODIC_EVAL_EVERY`] updates when supported by the task.
    fn on_periodic_eval(
        &mut self,
        _env: &mut E,
        _learner: &Learner,
    ) -> Result<Option<HookEvalReport>> {
        Ok(None)
    }
}

/// Default no-op hooks for tasks without custom adaptive sampling or periodic probes.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopHooks;

impl<E: DiffVecEnv> TrainingHooks<E> for NoopHooks {}

/// Static metadata about the active environment backend recorded in `run.json` and checkpoints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendInfo {
    pub label: String,
    pub robot_metadata: Option<RobotMetadata>,
}

impl BackendInfo {
    /// Creates backend metadata for a robot-backed physics engine.
    #[must_use]
    pub fn new(label: impl Into<String>, robot_metadata: RobotMetadata) -> Self {
        Self {
            label: label.into(),
            robot_metadata: Some(robot_metadata),
        }
    }

    /// Creates lightweight backend metadata for a custom [`DiffVecEnv`] without robot model hashes.
    #[must_use]
    pub fn custom(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            robot_metadata: None,
        }
    }
}

impl Default for BackendInfo {
    fn default() -> Self {
        Self::custom("DiffVecEnv")
    }
}

/// Owned, validated configuration for one [`OnPolicyRunner`] training session.
///
/// The caller (task workflow or custom environment harness) constructs [`PolicySpec`] and
/// [`ActionLayout`] up front so [`OnPolicyRunner`] never inspects concrete environment internals.
#[derive(Clone, Debug)]
pub struct RunConfig {
    pub task_id: String,
    pub policy_spec: PolicySpec,
    pub action_layout: ActionLayout,
    pub dims: Dimensions,
    pub chunk_rows: usize,
    pub updates: usize,
    pub lr_schedule: LrScheduleCfg,
    pub output_root: PathBuf,
    pub seed: u64,
    pub start_mode: StartMode,
    pub experiment_name: Option<String>,
    pub backend: BackendInfo,
    pub commands: Vec<String>,
    pub nominal_z: Option<f64>,
    pub num_actuators: Option<usize>,
    pub tracker_mode: Option<TrackerMode>,
}

impl RunConfig {
    /// Creates a [`RunConfig`] with explicit [`PolicySpec`], [`ActionLayout`], rollout
    /// [`Dimensions`], target `updates`, and `output_root`.
    #[must_use]
    pub fn new(
        task_id: impl Into<String>,
        policy_spec: PolicySpec,
        action_layout: ActionLayout,
        dims: Dimensions,
        updates: usize,
        output_root: impl Into<PathBuf>,
    ) -> Self {
        Self {
            task_id: task_id.into(),
            policy_spec,
            action_layout,
            dims,
            chunk_rows: 16384,
            updates,
            lr_schedule: LrScheduleCfg::from_scratch(),
            output_root: output_root.into(),
            seed: 0,
            start_mode: StartMode::Fresh,
            experiment_name: None,
            backend: BackendInfo::default(),
            commands: Vec::new(),
            nominal_z: None,
            num_actuators: None,
            tracker_mode: None,
        }
    }

    #[must_use]
    pub const fn with_chunk_rows(mut self, chunk_rows: usize) -> Self {
        self.chunk_rows = chunk_rows;
        self
    }

    #[must_use]
    pub const fn with_lr_schedule(mut self, lr_schedule: LrScheduleCfg) -> Self {
        self.lr_schedule = lr_schedule;
        self
    }

    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    #[must_use]
    pub fn with_start_mode(mut self, start_mode: StartMode) -> Self {
        self.start_mode = start_mode;
        self
    }

    #[must_use]
    pub fn with_experiment_name(mut self, name: Option<String>) -> Self {
        self.experiment_name = name;
        self
    }

    #[must_use]
    pub fn with_backend(mut self, backend: BackendInfo) -> Self {
        self.backend = backend;
        self
    }

    #[must_use]
    pub fn with_commands(mut self, commands: Vec<String>) -> Self {
        self.commands = commands;
        self
    }

    #[must_use]
    pub const fn with_nominal_z(mut self, nominal_z: f64) -> Self {
        self.nominal_z = Some(nominal_z);
        self
    }

    #[must_use]
    pub const fn with_num_actuators(mut self, num_actuators: usize) -> Self {
        self.num_actuators = Some(num_actuators);
        self
    }

    #[must_use]
    pub const fn with_tracker_mode(mut self, mode: TrackerMode) -> Self {
        self.tracker_mode = Some(mode);
        self
    }

    /// Validates static configuration invariants before any training run begins.
    pub fn validate(&self) -> Result<()> {
        if self.task_id.trim().is_empty() {
            return Err(Error::Invalid("task_id must be non-empty".into()));
        }
        self.policy_spec.validate()?;
        if self.action_layout.joints() != self.policy_spec.joints {
            return Err(Error::ShapeMismatch {
                context: "action layout joints",
                expected: self.policy_spec.joints.to_string(),
                actual: self.action_layout.joints().to_string(),
            });
        }
        self.lr_schedule.validate()?;
        let rows = self
            .dims
            .worlds
            .checked_mul(self.dims.horizon)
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
        if self.dims.regression_rows == 0 {
            return Err(Error::InvalidSchedule {
                field: "regression_rows",
                reason: "must be positive".into(),
            });
        }
        if !(1..=16384).contains(&self.chunk_rows) {
            return Err(Error::InvalidSchedule {
                field: "chunk_rows",
                reason: "must be in 1..=16384".into(),
            });
        }
        if self.updates == 0 || self.updates > UPDATES {
            return Err(Error::InvalidSchedule {
                field: "until_update",
                reason: format!("must be in 1..={UPDATES}"),
            });
        }
        Ok(())
    }
}

/// Generic on-policy differentiable BPTT training runner over any [`DiffVecEnv`].
pub struct OnPolicyRunner {
    config: RunConfig,
}

impl OnPolicyRunner {
    /// Validates `config` and constructs a ready-to-run [`OnPolicyRunner`].
    pub fn new(config: RunConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Borrows the validated [`RunConfig`].
    #[must_use]
    pub fn config(&self) -> &RunConfig {
        &self.config
    }

    /// Runs training over any [`DiffVecEnv`] with default [`NoopHooks`].
    pub fn run<E: DiffVecEnv>(&self, env: &mut E, device: &Device) -> Result<()> {
        self.run_with_hooks(env, device, &mut NoopHooks)
    }

    /// Runs training or resume over any [`DiffVecEnv`] with task-specific [`TrainingHooks`].
    pub fn run_with_hooks<E: DiffVecEnv>(
        &self,
        env: &mut E,
        device: &Device,
        hooks: &mut dyn TrainingHooks<E>,
    ) -> Result<()> {
        let cfg = &self.config;
        let _signal_guard = crate::signal::install();
        let started = chrono::Local::now();

        if env.num_envs() != cfg.dims.worlds {
            return Err(Error::ShapeMismatch {
                context: "env.num_envs()",
                expected: cfg.dims.worlds.to_string(),
                actual: env.num_envs().to_string(),
            });
        }
        if env.action_spec().dim != cfg.policy_spec.joints {
            return Err(Error::ShapeMismatch {
                context: "env.action_spec().dim",
                expected: cfg.policy_spec.joints.to_string(),
                actual: env.action_spec().dim.to_string(),
            });
        }

        let policy_spec = cfg.policy_spec;
        let action_layout = &cfg.action_layout;
        let policy_arch = policy_arch_label(policy_spec.arch());
        let num_actuators = cfg.num_actuators.unwrap_or(env.action_spec().dim);
        let policy_history_len = env
            .obs_spec()
            .get("policy")
            .or_else(|| env.obs_spec().get("history"))
            .map_or(1, |g| g.history_len);

        let (mut learner, mut cumulative_seconds) = match &cfg.start_mode {
            StartMode::Resume(path) => {
                let ckpt = Checkpoint::open(path)?;
                let learner = Learner::from_checkpoint_for_robot(
                    &ckpt,
                    policy_spec,
                    cfg.backend.robot_metadata.as_ref(),
                    device,
                )?;
                let restored_it = usize::try_from(learner.iteration())?;
                let secs = hooks.restore_checkpoint(&ckpt, cfg.dims, env, restored_it)?;
                (learner, secs)
            }
            StartMode::WarmStart(policy) => {
                let mut learner = Learner::with_spec(cfg.seed, policy_spec, device)?;
                if let Some(meta) = &cfg.backend.robot_metadata {
                    learner.set_robot_metadata(meta.clone());
                }
                learner
                    .load_policy(policy)
                    .map_err(|source| Error::file("loading initial policy", policy, source))?;
                (learner, 0.0)
            }
            StartMode::Fresh => {
                let mut learner = Learner::with_spec(cfg.seed, policy_spec, device)?;
                if let Some(meta) = &cfg.backend.robot_metadata {
                    learner.set_robot_metadata(meta.clone());
                }
                (learner, 0.0)
            }
        };
        learner.set_action_layout(action_layout.clone())?;
        learner.set_lr_schedule(cfg.lr_schedule)?;

        let seed = learner.seed();
        let start_update = usize::try_from(learner.iteration())?;
        let until = cfg.updates;
        if until <= start_update || until > UPDATES {
            return Err(Error::InvalidSchedule {
                field: "until_update",
                reason: format!(
                    "must follow the checkpoint ({start_update}) and be at most {UPDATES}"
                ),
            });
        }

        let checkpoints = cfg.output_root.join("ckpt");
        fs::create_dir_all(&checkpoints)?;
        let out = checkpoints.join(started.format("%Y%m%d_%H%M%S").to_string());
        fs::create_dir(&out)
            .map_err(|source| Error::file("creating training run", &out, source))?;

        let depth_banner = if policy_spec.has_depth_cnn() {
            format!(
                ", depth_cnn: {}x{}->{}",
                policy_spec.depth_shape[0],
                policy_spec.depth_shape[1],
                policy_spec.depth_latent_dim
            )
        } else {
            String::new()
        };
        eprintln!(
            "Training run: {} (task: {}, commands: {:?}, policy_arch: {}, obs_norm: {}, obs: {}/{}/{}, actions={}/{}{})",
            out.display(),
            cfg.task_id,
            cfg.commands,
            policy_arch,
            policy_spec.obs_norm,
            policy_spec.history_dim,
            policy_spec.goal_dim,
            policy_spec.critic_dim,
            policy_spec.joints,
            num_actuators,
            depth_banner,
        );
        let groups_json = action_groups_json(action_layout);
        if action_layout.groups().len() > 1 {
            let summary = action_layout
                .groups()
                .iter()
                .map(|g| {
                    let kind = match g.kind() {
                        ActionKind::Position => "position",
                        ActionKind::Velocity => "velocity",
                    };
                    format!("{kind}={:?} (delta={:.4})", g.indices(), g.delta())
                })
                .collect::<Vec<_>>()
                .join(", ");
            eprintln!("Action groups: {summary}");
        }

        hooks.write_run_artifacts(&out, seed, cfg.dims)?;
        if let Some(resolved_env_cfg) = env.resolved_config_json() {
            put_json(&out.join("env_cfg.resolved.json"), &resolved_env_cfg)?;
        }
        let init_policy = match &cfg.start_mode {
            StartMode::WarmStart(p) => Some(p.as_path()),
            _ => None,
        };
        let robot_id = cfg
            .backend
            .robot_metadata
            .as_ref()
            .map_or("custom", |m| m.robot_id.as_str());
        let model_hash = cfg
            .backend
            .robot_metadata
            .as_ref()
            .map_or("", |m| m.model_hash.as_str());
        let layout_hash = cfg
            .backend
            .robot_metadata
            .as_ref()
            .map_or("", |m| m.layout_hash.as_str());
        let substeps = cfg
            .backend
            .robot_metadata
            .as_ref()
            .map_or(1, |m| m.substeps);
        let run_meta = json!({
            "seed": seed,
            "task_id": cfg.task_id,
            "commands": cfg.commands,
            "policy_arch": policy_arch,
            "obs_normalization": policy_spec.obs_norm,
            "actor_hidden": policy_spec.actor_hidden,
            "critic_hidden": policy_spec.critic_hidden,
            "recurrent_hidden": policy_spec.recurrent_hidden,
            "depth_shape": policy_spec.depth_shape,
            "depth_latent_dim": policy_spec.depth_latent_dim,
            "policy_history_len": policy_history_len,
            "robot_id": robot_id,
            "model_hash": model_hash,
            "layout_hash": layout_hash,
            "substeps": substeps,
            "joints": policy_spec.joints,
            "history_dim": policy_spec.history_dim,
            "goal_dim": policy_spec.goal_dim,
            "critic_dim": policy_spec.critic_dim,
            "nominal_z": cfg.nominal_z,
            "training_physics": cfg.backend.label,
            "learner": "Burn",
            "updates": until,
            "worlds": cfg.dims.worlds,
            "horizon": cfg.dims.horizon,
            "regression_rows": cfg.dims.regression_rows,
            "chunk_rows": cfg.chunk_rows,
            "resume_at_update": start_update,
            "linear_frames": cfg!(feature = "linear-frames"),
            "init_policy": init_policy,
            "lr_schedule": cfg.lr_schedule,
            "action_groups": groups_json,
        });
        put_json(&out.join("run.json"), &run_meta)?;

        let default_exp_name = cfg
            .output_root
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|name| !name.is_empty() && *name != "logs" && *name != ".")
            .map(ToOwned::to_owned)
            .or_else(|| cfg.experiment_name.clone())
            .unwrap_or_else(|| {
                out.file_name()
                    .and_then(|s| s.to_str())
                    .map(|stamp| format!("{robot_id}-{}-{stamp}", cfg.task_id))
                    .unwrap_or_else(|| format!("{robot_id}-{}", cfg.task_id))
            });
        crate::signal::check_interrupted()?;
        let tracker_cfg = TrackerConfig {
            mode: cfg.tracker_mode,
            ..TrackerConfig::default()
        };
        let tracker = TrainingTracker::start(&tracker_cfg, &default_exp_name, &out, &run_meta)?;

        let train_result: Result<()> = (|| {
            let has_curriculum = env.has_curriculum();
            if let StartMode::Resume(resume_path) = &cfg.start_mode
                && has_curriculum
            {
                let sidecar = curriculum_sidecar_path(resume_path);
                if sidecar.exists() {
                    let text = fs::read_to_string(&sidecar).map_err(|source| {
                        Error::file("reading curriculum state", &sidecar, source)
                    })?;
                    let curr_state: CurriculumState =
                        serde_json::from_str(&text).map_err(|source| {
                            Error::file("parsing curriculum state", &sidecar, source)
                        })?;
                    env.load_curriculum_state(&curr_state)?;
                } else if start_update > 0 {
                    eprintln!(
                        "Warning: curriculum sidecar `{}` not found when resuming at update {start_update}; advancing update-based curriculum schedules from empty metrics",
                        sidecar.display(),
                    );
                    let _ = env.update_curriculum(
                        u64::try_from(start_update.saturating_sub(1))?,
                        &BTreeMap::new(),
                    );
                    let _ = env.reset(None)?;
                }
            }

            let kr_init = Key::seed(seed).child(0).child(0).child(1);
            hooks.before_start(env, cfg.dims, kr_init, device)?;
            env.on_training_start(kr_init.child(1))?;
            let mut obs = env.current_obs()?;
            let mut hidden = init_hidden_opt(&learner, cfg.dims.worlds, device)?;
            let scale = env.action_scale(device);
            let collector = BpttRolloutCollector::new(cfg.dims.horizon)?;
            let mut log = File::create(out.join("training.jsonl"))?;

            for it in start_update..until {
                crate::signal::check_interrupted()?;
                let start = Instant::now();
                let key = learner.actor_step_key();
                if !hooks.prepare_step(env, cfg.dims, key, device)? {
                    env.prepare_rollout(key.child(0))?;
                }

                let rollout =
                    collector.collect_bptt(env, &mut obs, &learner, &mut hidden, key.child(1))?;
                crate::signal::check_interrupted()?;
                hooks.after_collect(env)?;

                env.drop_work_scratch();
                let opt_start = Instant::now();
                let reward_mean_t = rollout.batch.reward().clone().mean();
                let update = match rollout.batch {
                    RolloutBatch::FeedForward(batch) => learner.update_feedforward(
                        &batch,
                        &scale,
                        cfg.chunk_rows,
                        cfg.dims.regression_rows,
                    )?,
                    RolloutBatch::Recurrent(batch) => learner.update_recurrent(
                        &batch,
                        &scale,
                        cfg.chunk_rows,
                        cfg.dims.regression_rows,
                    )?,
                    RolloutBatch::DualStream(batch) => learner.update_with_regression_rows(
                        &batch,
                        &scale,
                        cfg.chunk_rows,
                        cfg.dims.regression_rows,
                    )?,
                };
                let reward = reward_mean_t.into_scalar::<f32>();
                let optimizer_s = opt_start.elapsed().as_secs_f64();

                for (metric, value) in [
                    ("rollout_loss", rollout.loss),
                    ("actor_loss", update.actor_loss),
                    ("critic_loss", update.critic_loss),
                    ("reward", reward),
                ] {
                    if !value.is_finite() {
                        return Err(Error::NonFiniteMetric { update: it, metric });
                    }
                }

                let probe_s = hooks.after_update(it, until, cfg.dims, &update, env, &learner)?;

                let curr_snap = if has_curriculum {
                    Some(env.update_curriculum(u64::try_from(it)?, &rollout.metrics))
                } else {
                    None
                };

                let wall_step_s = start.elapsed().as_secs_f64();
                let step_s = (wall_step_s - probe_s.unwrap_or(0.0)).max(0.0);
                cumulative_seconds += wall_step_s;
                let elapsed_s = cumulative_seconds;

                let mut record = json!({
                    "update": it,
                    "loss": rollout.loss,
                    "actor_loss": update.actor_loss,
                    "critic_loss": update.critic_loss,
                    "reward": reward,
                    "done_frac": rollout.done_frac,
                    "step_s": step_s,
                    "elapsed_s": elapsed_s,
                    "forward_s": rollout.forward_s,
                    "backward_s": rollout.backward_s,
                    "optimizer_s": optimizer_s,
                    "env_steps": learner.env_steps(),
                    "metrics": rollout.metrics,
                });
                if let Some(ps) = probe_s {
                    record["probe_s"] = json!(ps);
                }
                if let Some(snap) = curr_snap {
                    record["curriculum"] = json!({
                        "mean_terrain_level": snap.mean_terrain_level,
                        "max_terrain_level": snap.max_terrain_level,
                        "command_vel_scale": snap.command_vel_scale,
                        "dr_scale": snap.dr_scale,
                    });
                }
                writeln!(log, "{record}")?;
                log.flush()?;

                tracker.log_update(&UpdateMetrics {
                    update: it,
                    reward: f64::from(reward),
                    loss: f64::from(rollout.loss),
                    actor_loss: f64::from(update.actor_loss),
                    critic_loss: f64::from(update.critic_loss),
                    done_frac: f64::from(rollout.done_frac),
                    env_steps: learner.env_steps(),
                    step_s,
                    elapsed_s,
                    forward_s: rollout.forward_s,
                    backward_s: rollout.backward_s,
                    optimizer_s,
                    probe_s,
                    window_env_steps: cfg.dims.worlds * cfg.dims.horizon,
                    rollout_metrics: &rollout.metrics,
                    curriculum: curr_snap.map(|snap| CurriculumMetrics {
                        mean_terrain_level: snap.mean_terrain_level,
                        max_terrain_level: snap.max_terrain_level as f64,
                        command_vel_scale: snap.command_vel_scale,
                        dr_scale: snap.dr_scale,
                    }),
                });

                if it == start_update || (it + 1).is_multiple_of(10) || it + 1 == until {
                    let summary_line = format!(
                        "upd {:4}/{:<4} rew={:+.4} loss={:+.4} done={:.3} act_l={:.4} crit_l={:.4} ({:.2}s)",
                        it + 1,
                        until,
                        reward,
                        rollout.loss,
                        rollout.done_frac,
                        update.actor_loss,
                        update.critic_loss,
                        step_s,
                    );
                    eprintln!("{summary_line}");
                }
                if it == 0 || (it + 1).is_multiple_of(500) || it + 1 == until {
                    let ckpt_path = out.join(format!("model_{it}.bpk"));
                    let mut ckpt = learner.checkpoint(hooks.checkpoint_tensors());
                    if hooks.persist_run_scalars() {
                        ckpt = ckpt
                            .with_scalar("training_seconds", cumulative_seconds.into())
                            .with_scalar("worlds", cfg.dims.worlds.into())
                            .with_scalar("horizon", cfg.dims.horizon.into())
                            .with_scalar("regression_rows", cfg.dims.regression_rows.into());
                    }
                    ckpt.into_writer()
                        .write_to_file(&ckpt_path)
                        .map_err(|source| Error::file("saving checkpoint", &ckpt_path, source))?;
                    if has_curriculum && let Some(curr_state) = env.curriculum_state() {
                        put_json(&curriculum_sidecar_path(&ckpt_path), &curr_state)?;
                    }
                }
                if (it + 1).is_multiple_of(PERIODIC_EVAL_EVERY)
                    && let Some(report) = hooks.on_periodic_eval(env, &learner)?
                {
                    env.release_scratch();
                    tracker.log_eval(it, elapsed_s, learner.env_steps(), &report.tracker_scalars);
                    let extra = report
                        .extra_summary
                        .as_deref()
                        .map(|s| format!(" {s}"))
                        .unwrap_or_default();
                    let eval_line = format!(
                        "eval upd {:4}/{:<4} surv={}/{} ({:.1}%) alive={:.3} ret={:.2} rew={:+.4}{extra} ({:.2}s)",
                        it + 1,
                        until,
                        report.survived_clips,
                        report.total_clips,
                        report.survival_rate * 100.0,
                        report.mean_alive_frac,
                        report.mean_episode_return,
                        report.mean_step_reward,
                        report.eval_s,
                    );
                    eprintln!("{eval_line}");
                    let mut eval_log = OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(out.join("eval_history.jsonl"))?;
                    writeln!(
                        eval_log,
                        "{}",
                        json!({
                            "update": it,
                            "env_steps": learner.env_steps(),
                            "survived_clips": report.survived_clips,
                            "total_clips": report.total_clips,
                            "survival_rate": report.survival_rate,
                            "mean_alive_frac": report.mean_alive_frac,
                            "mean_episode_return": report.mean_episode_return,
                            "mean_step_reward": report.mean_step_reward,
                            "eval_s": report.eval_s,
                            "metrics": report.metrics,
                        })
                    )?;
                    eval_log.flush()?;
                }
            }

            if usize::try_from(learner.iteration())? == UPDATES {
                put_json(
                    &out.join("complete.json"),
                    &json!({"updates": learner.iteration(), "training_s": cumulative_seconds}),
                )?;
            }
            Ok(())
        })();

        tracker.finish_for_result(&train_result);
        train_result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RunnerCfg;
    use burn::tensor::{Bool, Tensor};
    use surprise_lab::Result as LabResult;
    use surprise_lab::envs::{
        ActionSpec, ObsBatch, ObsGroupSpec, ObsGroupsSpec, ObsTermSpec, StepGrads, StepOutput,
        VecEnv,
    };

    /// Minimal custom [`DiffVecEnv`] with zero dependency on `ManagerBasedRlEnv`, demonstrating
    /// direct integration with [`RunnerCfg::build_policy_spec`] and [`OnPolicyRunner`].
    struct ToyPointEnv {
        num_envs: usize,
        obs_spec: ObsGroupsSpec,
        action_spec: ActionSpec,
        state: Tensor<2>,
        device: Device,
    }

    impl ToyPointEnv {
        fn new(num_envs: usize, device: &Device) -> Self {
            let obs_spec = ObsGroupsSpec::new()
                .with_group(ObsGroupSpec::from_terms(
                    "policy",
                    1,
                    vec![
                        ObsTermSpec::vector("pos", 2),
                        ObsTermSpec::depth_image("depth", 4, 4),
                    ],
                ))
                .with_group(ObsGroupSpec::vector("critic", 2));
            Self {
                num_envs,
                obs_spec,
                action_spec: ActionSpec::new(2),
                state: Tensor::zeros([num_envs, 2], device),
                device: device.clone(),
            }
        }

        fn observe(&self) -> ObsBatch {
            let depth = Tensor::zeros([self.num_envs, 16], &self.device);
            let policy = Tensor::cat(vec![self.state.clone(), depth], 1);
            BTreeMap::from([
                ("policy".into(), policy),
                ("critic".into(), self.state.clone()),
            ])
        }
    }

    impl VecEnv for ToyPointEnv {
        fn num_envs(&self) -> usize {
            self.num_envs
        }

        fn obs_spec(&self) -> &ObsGroupsSpec {
            &self.obs_spec
        }

        fn action_spec(&self) -> &ActionSpec {
            &self.action_spec
        }

        fn reset(&mut self, _env_mask: Option<&Tensor<1, Bool>>) -> LabResult<ObsBatch> {
            self.state = Tensor::ones([self.num_envs, 2], &self.device);
            Ok(self.observe())
        }

        fn step(&mut self, actions: &Tensor<2>) -> LabResult<StepOutput> {
            self.state = self.state.clone() + actions.clone() * 0.1;
            let reward = self
                .state
                .clone()
                .square()
                .sum_dim(1)
                .squeeze_dim::<1>(1)
                .neg();
            let zeros = Tensor::<1, Bool>::zeros([self.num_envs], &self.device);
            let obs = self.observe();
            Ok(StepOutput {
                pre_reset_obs: obs.clone(),
                obs,
                reward,
                terminated: zeros.clone(),
                truncated: zeros,
                metrics: BTreeMap::new(),
            })
        }
    }

    impl DiffVecEnv for ToyPointEnv {
        type Tape = Tensor<2>;
        type StateCotangent = Tensor<2>;

        fn step_diff(&mut self, actions: &Tensor<2>) -> LabResult<(StepOutput, Self::Tape)> {
            let out = self.step(actions)?;
            Ok((out, self.state.clone()))
        }

        fn step_vjp(
            &self,
            reached: &Self::Tape,
            grads: &StepGrads,
            next_state_grad: Option<&Self::StateCotangent>,
        ) -> LabResult<(Tensor<2>, Self::StateCotangent)> {
            let mut d_next =
                reached.clone() * (-2.0) * grads.d_reward.clone().unsqueeze_dim::<2>(1);
            if let Some(d_critic) = grads.d_obs.get("critic") {
                d_next = d_next + d_critic.clone();
            }
            if let Some(carry) = next_state_grad {
                d_next = d_next + carry.clone();
            }
            Ok((d_next.clone() * 0.1, d_next))
        }

        fn obs_vjp(
            &self,
            _tape: &Self::Tape,
            d_obs: &ObsBatch,
            mut state_grad: Self::StateCotangent,
        ) -> LabResult<Self::StateCotangent> {
            if let Some(d_pol) = d_obs.get("policy") {
                state_grad = state_grad + d_pol.clone().slice_dim(1, 0..2);
            }
            Ok(state_grad)
        }
    }

    #[test]
    fn custom_diff_vec_env_runs_directly_through_on_policy_runner() -> Result<()> {
        let _sig_lock = crate::signal::test_lock();
        let device = Device::flex();
        let mut env = ToyPointEnv::new(4, &device);
        let runner_cfg = RunnerCfg {
            worlds: 4,
            horizon: 2,
            regression_rows: 4,
            chunk_rows: 4,
            updates: 1,
            lr_schedule: LrScheduleCfg::from_scratch(),
            obs_normalization: true,
            actor_hidden: Some([8, 0, 0]),
            critic_hidden: Some([8, 0, 0]),
            recurrent_hidden: Some(8),
            depth_latent_dim: Some(4),
            experiment_name: Some("toy_custom_env".into()),
            default_data: None,
        };
        let policy_spec = runner_cfg.policy_spec_for_env(&env)?;
        assert!(policy_spec.has_depth_cnn());
        assert_eq!(policy_spec.depth_shape, [4, 4]);
        assert_eq!(policy_spec.depth_latent_dim, 4);
        assert_eq!(policy_spec.proprio_dim(), 2);

        let dir = tempfile::tempdir()?;
        let run_cfg = RunConfig::new(
            "Toy-Custom-Depth-v0",
            policy_spec,
            ActionLayout::uniform_position(env.action_spec().dim)?,
            Dimensions {
                worlds: 4,
                horizon: 2,
                regression_rows: 4,
            },
            1,
            dir.path(),
        )
        .with_chunk_rows(4)
        .with_lr_schedule(runner_cfg.lr_schedule)
        .with_backend(BackendInfo::custom("ToyPointEnv"))
        .with_tracker_mode(TrackerMode::Disabled);

        OnPolicyRunner::new(run_cfg)?.run(&mut env, &device)?;
        Ok(())
    }
}
