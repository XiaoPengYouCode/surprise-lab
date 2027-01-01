use crate::driver::{RunTrainContext, TrainContext};
use crate::workflow::runtime::build_shared_runtime_for;
use crate::workflow::{ResolvedTask, RobotConfig, Schedule, resolve_task};
use crate::{Error, Result};
use std::path::Path;
use surprise_lab::envs::Mode;
use surprise_lab::managers::CustomTerms;

/// Trains or resumes a policy for any registered task.
pub fn train_task(
    data: Option<&Path>,
    output_root: Option<&Path>,
    schedule: Schedule<'_>,
) -> Result<()> {
    crate::register_all_tasks();
    let resolved = resolve_task(
        schedule.robot.task,
        false,
        schedule.init_policy.is_some(),
        schedule.until_update,
    )?;
    let default_robot = resolved.default_robot.clone();
    let resolved_output = output_root
        .map(Path::to_path_buf)
        .unwrap_or_else(|| resolved.runner_cfg.default_output_root(&resolved.task_id));
    let schedule = Schedule {
        robot: RobotConfig {
            robot: schedule.robot.robot.or(Some(default_robot.as_str())),
            ..schedule.robot
        },
        ..schedule
    };
    train_impl(
        data,
        &resolved_output,
        schedule,
        resolved,
        CustomTerms::default(),
    )
}

/// Trains or resumes using a caller-provided [`ResolvedTask`] and [`CustomTerms`], passing
/// `data = None` and leaving `schedule.robot.robot` untouched.
pub fn train_with_custom_task(
    output_root: &Path,
    schedule: Schedule<'_>,
    resolved: ResolvedTask,
    custom: CustomTerms,
) -> Result<()> {
    crate::register_all_tasks();
    train_impl(None, output_root, schedule, resolved, custom)
}

fn train_impl(
    data: Option<&Path>,
    output_root: &Path,
    schedule: Schedule<'_>,
    mut resolved: ResolvedTask,
    custom: CustomTerms,
) -> Result<()> {
    resolved.driver.prepare_configs(
        Mode::Train,
        &schedule.robot,
        &mut resolved.env_cfg,
        &mut resolved.runner_cfg,
    )?;

    let chunk_rows = schedule
        .chunk_rows
        .unwrap_or(resolved.runner_cfg.chunk_rows);
    if !(1..=16384).contains(&chunk_rows) {
        return Err(Error::InvalidSchedule {
            field: "chunk_rows",
            reason: "must be in 1..=16384".into(),
        });
    }

    let train_sched = schedule.train_schedule();
    let dims = resolved
        .driver
        .resolve_train_dimensions(&train_sched, &resolved.runner_cfg)?;
    resolved.env_cfg.scene.num_envs = dims.worlds;

    let shared = build_shared_runtime_for(schedule.robot, resolved.env_cfg)?;
    let start_mode = train_sched.start_mode()?;
    let until = train_sched
        .until_update
        .unwrap_or(resolved.runner_cfg.updates);

    let run_ctx = RunTrainContext {
        task_id: &resolved.task_id,
        train: TrainContext {
            data,
            seed: schedule.seed,
            dims,
            robot: schedule.robot,
            runner_cfg: &resolved.runner_cfg,
            custom,
        },
        output_root,
        chunk_rows,
        until,
        start_mode,
    };
    resolved.driver.run_train(run_ctx, shared)
}
