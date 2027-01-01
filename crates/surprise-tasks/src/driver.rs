//! Trait-driven task execution boundary decoupling workflow orchestration from task families.
//!
//! Each registered task carries an `Arc<dyn TaskDriver>` so `workflow/` executes training,
//! evaluation, and recording without runtime task-type guessing.

use crate::workflow::RobotConfig;
use crate::workflow::runtime::{command_funcs, forest_backend_info};
use crate::{Error, Result};
use std::path::Path;
use std::sync::Arc;
use surprise_engine::ForestEngine;
use surprise_lab::envs::{ManagerBasedRlEnv, ManagerBasedRlEnvCfg, Mode};
use surprise_lab::managers::CustomTerms;
use surprise_lab::runtime::SharedRuntime;
use surprise_rl::config::{Dimensions, RunnerCfg, TrainSchedule, action_layout_for_env};
use surprise_rl::policy::BuiltinPolicy;
use surprise_rl::runner::{OnPolicyRunner, RunConfig, StartMode, TrainingHooks};

pub struct TrainSession {
    pub env: ManagerBasedRlEnv<Arc<ForestEngine>>,
    pub hooks: Box<dyn TrainingHooks<ManagerBasedRlEnv<Arc<ForestEngine>>>>,
}

pub struct TrainContext<'a> {
    pub data: Option<&'a Path>,
    pub seed: u64,
    pub dims: Dimensions,
    pub robot: RobotConfig<'a>,
    pub runner_cfg: &'a RunnerCfg,
    pub custom: CustomTerms,
}

pub struct RunTrainContext<'a> {
    pub task_id: &'a str,
    pub train: TrainContext<'a>,
    pub output_root: &'a Path,
    pub chunk_rows: usize,
    pub until: usize,
    pub start_mode: StartMode,
}

pub struct EvalContext<'a> {
    pub data: Option<&'a Path>,
    pub checkpoint: &'a Path,
    pub output: &'a Path,
    pub robot: RobotConfig<'a>,
    pub runner_cfg: &'a RunnerCfg,
    pub custom: CustomTerms,
}

pub struct RecordContext<'a> {
    pub data: Option<&'a Path>,
    pub checkpoint: &'a Path,
    pub names: &'a str,
    pub output: &'a Path,
    pub follow: bool,
    pub robot: RobotConfig<'a>,
    pub runner_cfg: &'a RunnerCfg,
    pub custom: CustomTerms,
}

pub trait TaskDriver: Send + Sync {
    /// Stable short identifier for diagnostics and test assertions (e.g. `"tracking"`).
    fn name(&self) -> &'static str;

    /// Validates CLI overrides and mutates resolved environment / runner configs before runtime
    /// assembly.
    ///
    /// The default implementation rejects motion-tracking-only flags (`--mirror`, `--base-policy`)
    /// and applies generic [`surprise_rl::config::RunnerOverrides`] onto `runner_cfg`.
    fn prepare_configs(
        &self,
        _mode: Mode,
        robot: &RobotConfig<'_>,
        env_cfg: &mut ManagerBasedRlEnvCfg,
        runner_cfg: &mut RunnerCfg,
    ) -> Result<()> {
        if robot.mirror_prob.is_some() {
            return Err(Error::UnsupportedOverride {
                task_id: env_cfg.task_id.clone(),
                reason: "--mirror / --mirror-prob is only supported by motion-tracking tasks"
                    .into(),
            });
        }
        if robot.base_policy.is_some() {
            return Err(Error::UnsupportedOverride {
                task_id: env_cfg.task_id.clone(),
                reason: "--base-policy is only supported by motion-tracking tasks".into(),
            });
        }
        robot.runner_overrides.apply(runner_cfg);
        Ok(())
    }

    /// Resolves training batch dimensions from `schedule` and task defaults; override when
    /// `--resume` requires strict checkpoint dimension matching.
    fn resolve_train_dimensions(
        &self,
        schedule: &TrainSchedule<'_>,
        runner_cfg: &RunnerCfg,
    ) -> Result<Dimensions> {
        let defaults = Dimensions {
            worlds: runner_cfg.worlds,
            horizon: runner_cfg.horizon,
            regression_rows: runner_cfg.regression_rows,
        };
        Ok(schedule.dimensions(defaults)?)
    }

    /// Builds a training environment and built-in-policy hooks for the default [`Self::run_train`].
    /// Drivers overriding [`Self::run_train`] with a custom [`surprise_rl::policy::ActorPolicy`]
    /// do not need to implement this method.
    fn build_train_session(
        &self,
        _ctx: TrainContext<'_>,
        _shared: SharedRuntime,
    ) -> Result<TrainSession> {
        Err(Error::Invalid(format!(
            "driver `{}` uses a custom ActorPolicy via TaskDriver::run_train",
            self.name()
        )))
    }

    /// Executes a full training run. Defaults to [`BuiltinPolicy`] built from `ctx.train.runner_cfg`;
    /// task drivers owning a custom [`surprise_rl::policy::ActorPolicy`] (such as `TrackingDriver`)
    /// override this to plug their policy directly into [`OnPolicyRunner`].
    fn run_train(&self, ctx: RunTrainContext<'_>, shared: SharedRuntime) -> Result<()> {
        let device = shared.device.clone();
        let runner_cfg = ctx.train.runner_cfg;
        let seed = ctx.train.seed;
        let dims = ctx.train.dims;
        let mut session = self.build_train_session(ctx.train, shared)?;
        let backend_info = forest_backend_info(session.env.backend());
        let policy_spec = runner_cfg.policy_spec_for_env(&session.env)?;
        let action_layout = action_layout_for_env(&session.env)?;
        let run_cfg = RunConfig::new(
            ctx.task_id,
            policy_spec,
            action_layout,
            dims,
            ctx.until,
            ctx.output_root,
        )
        .with_chunk_rows(ctx.chunk_rows)
        .with_eval_interval(runner_cfg.eval_interval)
        .with_lr_schedule(runner_cfg.lr_schedule)
        .with_seed(seed)
        .with_start_mode(ctx.start_mode)
        .with_experiment_name(runner_cfg.experiment_name.clone())
        .with_backend(backend_info)
        .with_commands(command_funcs(session.env.env_cfg()))
        .with_nominal_z(session.env.nominal_z())
        .with_num_actuators(session.env.model().num_actuators());

        OnPolicyRunner::<BuiltinPolicy>::new(run_cfg)?.run_with_hooks(
            &mut session.env,
            &device,
            session.hooks.as_mut(),
        )?;
        Ok(())
    }

    /// Evaluates a saved policy checkpoint and writes the task's JSON report to `ctx.output`.
    fn evaluate(&self, ctx: EvalContext<'_>, shared: SharedRuntime) -> Result<()>;

    /// Records selected evaluation clips and writes JSON trajectories under `ctx.output`.
    fn record(&self, ctx: RecordContext<'_>, shared: SharedRuntime) -> Result<()>;
}
