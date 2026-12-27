//! Trait-driven task execution boundary decoupling workflow orchestration from task families.
//!
//! Each registered task carries an `Arc<dyn TaskDriver>` so `workflow/` executes training,
//! evaluation, and recording without runtime task-type guessing.

use crate::workflow::RobotConfig;
use crate::{Error, Result};
use std::path::Path;
use std::sync::Arc;
use surprise_engine::ForestEngine;
use surprise_lab::envs::{ManagerBasedRlEnv, ManagerBasedRlEnvCfg, Mode};
use surprise_lab::managers::CustomTerms;
use surprise_lab::runtime::SharedRuntime;
use surprise_rl::config::{Dimensions, RunnerCfg, TrainSchedule};
use surprise_rl::runner::TrainingHooks;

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

    fn build_train_session(
        &self,
        ctx: TrainContext<'_>,
        shared: SharedRuntime,
    ) -> Result<TrainSession>;

    /// Evaluates a saved policy checkpoint and writes the task's JSON report to `ctx.output`.
    fn evaluate(&self, ctx: EvalContext<'_>, shared: SharedRuntime) -> Result<()>;

    /// Records selected evaluation clips and writes JSON trajectories under `ctx.output`.
    fn record(&self, ctx: RecordContext<'_>, shared: SharedRuntime) -> Result<()>;
}
