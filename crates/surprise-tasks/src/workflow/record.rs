use crate::Result;
use crate::driver::RecordContext;
use crate::workflow::runtime::build_shared_runtime_for;
use crate::workflow::{RobotConfig, resolve_task};
use std::path::Path;
use surprise_lab::envs::Mode;
use surprise_lab::managers::CustomTerms;

/// Records selected evaluation clips for any registered task.
pub fn record_task(
    data: Option<&Path>,
    checkpoint: &Path,
    names: &str,
    output: &Path,
    follow: bool,
    robot: RobotConfig<'_>,
) -> Result<()> {
    crate::register_all_tasks();
    let mut resolved = resolve_task(robot.task, true, false, None)?;
    let default_robot = resolved.default_robot.clone();
    let robot = RobotConfig {
        robot: robot.robot.or(Some(default_robot.as_str())),
        ..robot
    };
    resolved.driver.prepare_configs(
        Mode::Eval,
        &robot,
        &mut resolved.env_cfg,
        &mut resolved.runner_cfg,
    )?;
    let shared = build_shared_runtime_for(robot, resolved.env_cfg)?;
    let ctx = RecordContext {
        data,
        checkpoint,
        names,
        output,
        follow,
        robot,
        runner_cfg: &resolved.runner_cfg,
        custom: CustomTerms::default(),
    };
    resolved.driver.record(ctx, shared)
}
