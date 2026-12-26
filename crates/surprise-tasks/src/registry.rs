//! Pure task registrar pairing task IDs with environment config builders
//! ([`ManagerBasedRlEnvCfg`]) and RL runner configurations ([`RunnerCfg`]).
//!
//! There is no static/dynamic task split: every task family (including bundled
//! `velocity` and `tracking` tasks as well as external user tasks) mounts itself
//! through [`register`].

use crate::{Error, Result};
use std::fmt;
use std::sync::{Arc, OnceLock, RwLock};
use surprise_lab::envs::ManagerBasedRlEnvCfg;
use surprise_rl::config::RunnerCfg;

/// Registered task entry pairing an environment config builder with its [`RunnerCfg`].
#[derive(Clone)]
pub struct RegisteredTask {
    pub id: String,
    pub description: String,
    pub default_robot: String,
    build_env: Arc<dyn Fn() -> Result<ManagerBasedRlEnvCfg> + Send + Sync>,
    build_runner: Arc<dyn Fn() -> RunnerCfg + Send + Sync>,
}

impl fmt::Debug for RegisteredTask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RegisteredTask")
            .field("id", &self.id)
            .field("description", &self.description)
            .field("default_robot", &self.default_robot)
            .finish()
    }
}

impl RegisteredTask {
    /// Builds and validates the task's [`ManagerBasedRlEnvCfg`].
    pub fn build(&self) -> Result<ManagerBasedRlEnvCfg> {
        let cfg = (self.build_env)()?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Builds the task's paired [`RunnerCfg`].
    #[must_use]
    pub fn runner_cfg(&self) -> RunnerCfg {
        (self.build_runner)()
    }
}

fn tasks() -> &'static RwLock<Vec<RegisteredTask>> {
    static TASKS: OnceLock<RwLock<Vec<RegisteredTask>>> = OnceLock::new();
    TASKS.get_or_init(|| RwLock::new(Vec::new()))
}

/// Registers a task pairing an environment config builder with its [`RunnerCfg`].
pub fn register<F>(
    id: impl Into<String>,
    description: impl Into<String>,
    default_robot: impl Into<String>,
    runner: RunnerCfg,
    builder: F,
) -> Result<()>
where
    F: Fn() -> Result<ManagerBasedRlEnvCfg> + Send + Sync + 'static,
{
    let id = id.into();
    let mut guard = tasks().write().expect("task registry lock poisoned");
    if guard.iter().any(|t| t.id == id) {
        return Err(Error::Invalid(format!("duplicate task `{id}`")));
    }
    guard.push(RegisteredTask {
        id,
        description: description.into(),
        default_robot: default_robot.into(),
        build_env: Arc::new(builder),
        build_runner: Arc::new(move || runner.clone()),
    });
    Ok(())
}

/// Looks up a registered task by exact ID.
#[must_use]
pub fn get(id: &str) -> Option<RegisteredTask> {
    tasks()
        .read()
        .expect("task registry lock poisoned")
        .iter()
        .find(|t| t.id == id)
        .cloned()
}

/// Returns every registered task.
#[must_use]
pub fn list() -> Vec<RegisteredTask> {
    tasks().read().expect("task registry lock poisoned").clone()
}
