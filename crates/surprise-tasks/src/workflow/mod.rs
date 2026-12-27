//! High-level task workflows (`train_task`, `evaluate_task`, `record_task`) delegating
//! task-family specifics to each registered task's [`TaskDriver`].

mod evaluate;
mod record;
pub mod runtime;
mod train;

pub use evaluate::evaluate_task;
pub use record::record_task;
pub use train::{train_task, train_with_custom_task};

use crate::driver::TaskDriver;
use crate::registry;
use crate::{Error, Result};
use std::fmt;
use std::path::Path;
use std::sync::Arc;
use surprise_lab::envs::ManagerBasedRlEnvCfg;
use surprise_lab::runtime::RobotLoadSpec;
use surprise_rl::LrScheduleCfg;
use surprise_rl::config::{RunnerCfg, RunnerOverrides, TrainSchedule};

#[derive(Clone)]
pub struct ResolvedTask {
    pub task_id: String,
    pub default_robot: String,
    pub env_cfg: ManagerBasedRlEnvCfg,
    pub runner_cfg: RunnerCfg,
    pub driver: Arc<dyn TaskDriver>,
}

impl fmt::Debug for ResolvedTask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResolvedTask")
            .field("task_id", &self.task_id)
            .field("default_robot", &self.default_robot)
            .field("env_cfg", &self.env_cfg)
            .field("runner_cfg", &self.runner_cfg)
            .field("driver", &self.driver.name())
            .finish()
    }
}

/// Resolves a registered task by ID, converting `env_cfg` to play mode at most once.
pub(crate) fn resolve_task(
    task_id: &str,
    play: bool,
    finetune: bool,
    until_update: Option<usize>,
) -> Result<ResolvedTask> {
    let entry = registry::get(task_id).ok_or_else(|| Error::UnknownTask(task_id.to_owned()))?;
    let mut env_cfg = entry.build()?;
    if play {
        env_cfg = env_cfg.into_play();
    }
    let mut runner_cfg = entry.runner_cfg();
    if finetune {
        let total = until_update.unwrap_or(runner_cfg.updates);
        runner_cfg.lr_schedule = LrScheduleCfg::finetune(total);
    }
    Ok(ResolvedTask {
        task_id: entry.id.clone(),
        default_robot: entry.default_robot.clone(),
        env_cfg,
        runner_cfg,
        driver: Arc::clone(entry.driver()),
    })
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RobotConfig<'a> {
    pub task: &'a str,
    pub robot: Option<&'a str>,
    pub model_json: Option<&'a Path>,
    pub robot_config: Option<&'a Path>,
    pub base_policy: Option<&'a Path>,
    pub mirror_prob: Option<f32>,
    pub runner_overrides: RunnerOverrides,
}

impl RobotConfig<'_> {
    #[must_use]
    pub fn load_spec(&self) -> RobotLoadSpec<'_> {
        RobotLoadSpec {
            robot: self.robot,
            model_json: self.model_json,
            robot_config: self.robot_config,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Schedule<'a> {
    pub seed: u64,
    pub chunk_rows: Option<usize>,
    pub resume: Option<&'a Path>,
    pub init_policy: Option<&'a Path>,
    pub until_update: Option<usize>,
    pub worlds: Option<usize>,
    pub horizon: Option<usize>,
    pub regression_rows: Option<u32>,
    pub robot: RobotConfig<'a>,
}

impl Schedule<'_> {
    #[must_use]
    pub fn train_schedule(&self) -> TrainSchedule<'_> {
        TrainSchedule {
            seed: self.seed,
            chunk_rows: self.chunk_rows,
            resume: self.resume,
            init_policy: self.init_policy,
            until_update: self.until_update,
            worlds: self.worlds,
            horizon: self.horizon,
            regression_rows: self.regression_rows,
        }
    }
}
