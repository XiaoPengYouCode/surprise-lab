//! [`TaskDriver`] for 2D velocity-commanded locomotion tasks, plus reusable grid evaluation and
//! single-env recording helpers extensible via `VelocityRecordHook`.

use crate::driver::{EvalContext, RecordContext, TaskDriver, TrainContext, TrainSession};
use crate::velocity::hooks::{
    LocomotionEvalHooks, base_velocity_2d, eval_command_grid, run_locomotion_grid_eval,
    velocity_command_params,
};
use crate::workflow::runtime::{
    EvalLearner, control_hz, eval_report_envelope, load_eval_learner, write_terrain_json,
};
use crate::{Error, Result};
use burn::tensor::{Tensor, TensorData};
use serde_json::json;
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use surprise_engine::ForestEngine;
use surprise_kernel::random::Key;
use surprise_lab::envs::{EnvBuildOptions, ManagerBasedRlEnv, ManagerBasedRlEnvCfg, Mode, VecEnv};
use surprise_lab::managers::CustomTerms;
use surprise_lab::runtime::SharedRuntime;
use surprise_lab::terrains::TerrainCfg;
use surprise_rl::Learner;
use surprise_rl::collector::{eval_act_step, init_hidden_opt};
use surprise_rl::config::RunnerCfg;
use surprise_rl::io::put_json;

#[derive(Clone, Copy, Debug, Default)]
pub struct VelocityDriver;

/// Result of running the standard velocity command-grid evaluation, returning the live environment
/// and loaded learner so specialized velocity drivers can append extra evaluation suites.
pub(crate) struct VelocityGridEvalBundle {
    pub env: ManagerBasedRlEnv<Arc<ForestEngine>>,
    pub learner: Learner,
    pub report: serde_json::Value,
}

pub(crate) struct VelocityRecordSequence {
    pub name: String,
    pub commands: Vec<[f32; 3]>,
    pub tile_override: Option<usize>,
}

/// Static-dispatch extension hook allowing specialized velocity drivers to inject per-step
/// commands and extra recorded channels into [`record_velocity_sequences`].
pub(crate) trait VelocityRecordHook {
    fn extra_frame_width(&self) -> usize {
        0
    }

    fn initial_extra(
        &self,
        _env: &ManagerBasedRlEnv<Arc<ForestEngine>>,
    ) -> Result<Option<Tensor<2>>> {
        Ok(None)
    }

    fn on_step_before_act(
        &mut self,
        _step: usize,
        _env: &mut ManagerBasedRlEnv<Arc<ForestEngine>>,
    ) -> Result<bool> {
        Ok(false)
    }

    fn step_extra(&self, _env: &ManagerBasedRlEnv<Arc<ForestEngine>>) -> Result<Option<Tensor<2>>> {
        Ok(None)
    }

    fn push_extra(&mut self, _extra: &[f32]) -> Result<()> {
        Ok(())
    }

    fn attach_json(&self, _payload: &mut serde_json::Value) {}
}

#[derive(Default)]
struct NoopRecordHook;

impl VelocityRecordHook for NoopRecordHook {}

pub(crate) fn run_velocity_eval_report(
    checkpoint: &Path,
    runner_cfg: &RunnerCfg,
    custom: CustomTerms,
    shared: SharedRuntime,
) -> Result<VelocityGridEvalBundle> {
    let grid = eval_command_grid(&shared.env_cfg)?;
    let n = grid.len();
    let device = shared.device;
    let mut env = ManagerBasedRlEnv::with_options(
        shared.forest,
        shared.model,
        shared.env_cfg,
        n,
        Mode::Eval,
        1,
        &device,
        EnvBuildOptions {
            custom,
            ..EnvBuildOptions::default()
        },
    )?;
    env.set_auto_reset(false);
    env.set_skip_critic_obs(true);
    let EvalLearner {
        learner,
        meta,
        backend_label,
    } = load_eval_learner(&env, runner_cfg, checkpoint)?;

    let outcome = run_locomotion_grid_eval(&mut env, &learner, &grid)?;
    let horizon = outcome.horizon;
    let survived = outcome.survived();
    let total_steps = outcome.total_steps();
    let lin_vel_rmse = outcome.lin_vel_rmse();
    let ang_vel_rmse = outcome.ang_vel_rmse();
    let summary = outcome.summary;
    let lin_sq_sum = outcome.lin_sq_sum;
    let ang_sq_sum = outcome.ang_sq_sum;

    let per_command: Vec<_> = (0..n)
        .map(|i| {
            let steps_i = summary.world_steps[i];
            let denom = f64::from(steps_i.max(1));
            json!({
                "name": grid[i].0,
                "command": grid[i].1,
                "steps": steps_i,
                "fell": summary.world_terminated[i],
                "mean_step_reward": summary.world_returns[i] / denom,
                "lin_vel_rmse": (lin_sq_sum[i] / denom).sqrt(),
                "ang_vel_rmse": (ang_sq_sum[i] / denom).sqrt(),
            })
        })
        .collect();

    let mut report = eval_report_envelope(
        &backend_label,
        env.env_cfg(),
        learner.spec().actor.label(),
        &meta,
        horizon,
        checkpoint,
    );
    report["summary"] = json!({
        "commands": n,
        "survived": survived,
        "alive_frac": summary.survival_rate,
        "mean_steps": total_steps as f64 / n as f64,
        "mean_episode_return": summary.mean_episode_return,
        "mean_step_reward": summary.mean_step_reward,
        "lin_vel_rmse": lin_vel_rmse,
        "ang_vel_rmse": ang_vel_rmse,
    });
    report["per_command"] = json!(per_command);
    report["metrics"] = json!(summary.metrics);

    Ok(VelocityGridEvalBundle {
        env,
        learner,
        report,
    })
}

pub(crate) fn single_command_clip_schedule(cmd: [f32; 3], total_horizon: usize) -> Vec<[f32; 3]> {
    let total = total_horizon.max(1);
    let active_steps = (total.saturating_mul(3) / 5).clamp(1, total);
    let brake_steps = total.saturating_sub(active_steps);
    let mut cmds = Vec::with_capacity(total);
    cmds.extend(std::iter::repeat_n(cmd, active_steps));
    cmds.extend(std::iter::repeat_n([0.0, 0.0, 0.0], brake_steps));
    cmds
}

pub(crate) fn showcase_schedule(
    env_cfg: &ManagerBasedRlEnvCfg,
) -> Result<Vec<(&'static str, usize, [f32; 3])>> {
    let params = velocity_command_params(env_cfg).ok_or_else(|| {
        Error::Invalid(format!(
            "task `{}` is missing a 2D velocity command term",
            env_cfg.task_id
        ))
    })?;
    let vx = params.lin_vel_x;
    let wz = params.ang_vel_z;
    Ok(vec![
        ("stand_init", 100, [0.0, 0.0, 0.0]),
        ("fwd_fast", 175, [vx[1] * 0.75, 0.0, 0.0]),
        ("brake_stand", 100, [0.0, 0.0, 0.0]),
        ("backward", 150, [vx[0] * 0.55, 0.0, 0.0]),
        ("turn_left", 100, [0.0, 0.0, wz[1] * 0.75]),
        ("turn_right", 100, [0.0, 0.0, wz[0] * 0.75]),
        ("arc_left", 175, [vx[1] * 0.60, 0.0, wz[1] * 0.60]),
        ("arc_right", 175, [vx[1] * 0.60, 0.0, wz[0] * 0.60]),
        ("final_brake_tail", 100, [0.0, 0.0, 0.0]),
    ])
}

pub(crate) fn expand_rough_columns(
    terrain: &TerrainCfg,
    commands: Vec<[f32; 3]>,
) -> Vec<VelocityRecordSequence> {
    let TerrainCfg::Generator(gen_cfg) = terrain else {
        return vec![VelocityRecordSequence {
            name: "01_flat".into(),
            commands,
            tile_override: None,
        }];
    };
    let last_row = gen_cfg.num_rows.saturating_sub(1);
    let total_prop: f32 = gen_cfg.sub_terrains.iter().map(|s| s.proportion).sum();
    (0..gen_cfg.num_cols)
        .map(|col| {
            let frac = (col as f32 + 0.5) / (gen_cfg.num_cols as f32);
            let mut acc = 0.0f32;
            let mut label = gen_cfg.sub_terrains[0].name.as_str();
            for entry in &gen_cfg.sub_terrains {
                acc += entry.proportion / total_prop;
                if frac <= acc + 1e-6 {
                    label = entry.name.as_str();
                    break;
                }
            }
            let tile_idx = last_row * gen_cfg.num_cols + col;
            VelocityRecordSequence {
                name: format!("{:02}_{label}", col + 1),
                commands: commands.clone(),
                tile_override: Some(tile_idx),
            }
        })
        .collect()
}

pub(crate) fn parse_velocity_clip(
    raw: &str,
    env_cfg: &ManagerBasedRlEnvCfg,
    grid: &[(&'static str, [f32; 3])],
) -> Result<Option<Vec<VelocityRecordSequence>>> {
    if raw.eq_ignore_ascii_case("showcase") {
        let mut commands = Vec::new();
        for (_, len, cmd) in showcase_schedule(env_cfg)? {
            commands.extend(std::iter::repeat_n(cmd, len));
        }
        let tile_override = match &env_cfg.terrain {
            TerrainCfg::Generator(gen_cfg) => {
                Some(gen_cfg.num_rows.saturating_sub(1) * gen_cfg.num_cols)
            }
            _ => None,
        };
        return Ok(Some(vec![VelocityRecordSequence {
            name: "showcase".into(),
            commands,
            tile_override,
        }]));
    }
    if raw.eq_ignore_ascii_case("rough_all") {
        let mut commands = Vec::new();
        for (_, len, cmd) in showcase_schedule(env_cfg)? {
            commands.extend(std::iter::repeat_n(cmd, len));
        }
        return Ok(Some(expand_rough_columns(&env_cfg.terrain, commands)));
    }
    if raw.eq_ignore_ascii_case("fwd_climb") {
        let vx =
            velocity_command_params(env_cfg).map_or(0.55, |p| (p.lin_vel_x[1] * 0.55).max(0.4));
        let mut commands = Vec::with_capacity(600);
        commands.extend(std::iter::repeat_n([0.0, 0.0, 0.0], 50));
        commands.extend(std::iter::repeat_n([vx, 0.0, 0.0], 450));
        commands.extend(std::iter::repeat_n([0.0, 0.0, 0.0], 100));
        return Ok(Some(expand_rough_columns(&env_cfg.terrain, commands)));
    }
    if let Some((name, cmd)) = grid.iter().find(|(n, _)| n.eq_ignore_ascii_case(raw)) {
        let total_horizon = env_cfg.sim.resolved_eval_horizon();
        let commands = single_command_clip_schedule(*cmd, total_horizon);
        return Ok(Some(vec![VelocityRecordSequence {
            name: (*name).to_owned(),
            commands,
            tile_override: None,
        }]));
    }
    Ok(None)
}

pub(crate) fn record_velocity_sequences<H: VelocityRecordHook>(
    ctx: RecordContext<'_>,
    shared: SharedRuntime,
    sequences: Vec<(VelocityRecordSequence, H)>,
) -> Result<()> {
    if sequences.is_empty() {
        return Err(Error::Invalid("empty clip list".into()));
    }
    let mut seen_names = BTreeSet::new();
    for (seq, _) in &sequences {
        if !seen_names.insert(seq.name.to_ascii_lowercase()) {
            return Err(Error::Invalid(format!("duplicate clip {}", seq.name)));
        }
    }

    let device = shared.device;
    let mut env = ManagerBasedRlEnv::with_options(
        shared.forest,
        shared.model,
        shared.env_cfg,
        1,
        Mode::Eval,
        1,
        &device,
        EnvBuildOptions {
            custom: ctx.custom,
            ..EnvBuildOptions::default()
        },
    )?;
    env.set_auto_reset(false);
    env.set_skip_critic_obs(true);
    let EvalLearner { learner, meta, .. } =
        load_eval_learner(&env, ctx.runner_cfg, ctx.checkpoint)?;

    let hz = control_hz(env.env_cfg());
    let task_id = env.env_cfg().task_id.clone();
    let nq = env.model().qpos();
    fs::create_dir_all(ctx.output)?;
    write_terrain_json(&env, ctx.output)?;

    for (seq, mut hook) in sequences {
        let Some(&first_cmd) = seq.commands.first() else {
            return Err(Error::Invalid(format!(
                "clip `{}` has no velocity commands",
                seq.name
            )));
        };
        let extra_cols = hook.extra_frame_width();
        let frame_len = nq
            .checked_add(3)
            .and_then(|v| v.checked_add(extra_cols))
            .ok_or_else(|| Error::Invalid("recording frame width overflow".into()))?;
        let step_len = frame_len
            .checked_add(2)
            .ok_or_else(|| Error::Invalid("recording step width overflow".into()))?;

        let horizon = seq.commands.len();
        let init_cmd = Tensor::from_data(TensorData::new(first_cmd.to_vec(), [1, 3]), &device);
        let mut obs = env.reset_with_velocity_commands(init_cmd, seq.tile_override)?;
        let _ = env.drain_metrics();
        let mut prev_cmd = first_cmd;
        let mut hidden = init_hidden_opt(&learner, 1, &device)?;
        let mut actual_poses = Vec::with_capacity(horizon + 1);
        let mut recorded_cmds = Vec::with_capacity(horizon + 1);
        let mut recorded_vels = Vec::with_capacity(horizon + 1);

        if env.current_qpos().dims() != [1, nq] {
            return Err(Error::Invalid(format!(
                "expected [1, {nq}] qpos for single-env recording, got {:?}",
                env.current_qpos().dims()
            )));
        }
        let (init_v_xy, init_wz) = base_velocity_2d(env.state());
        let mut init_parts = vec![
            env.current_qpos().clone(),
            init_v_xy,
            init_wz.unsqueeze_dim::<2>(1),
        ];
        if let Some(extra) = hook.initial_extra(&env)? {
            init_parts.push(extra);
        }
        let init_packed = Tensor::cat(init_parts, 1)
            .try_into_data()?
            .try_into_vec::<f32>()?;
        if init_packed.len() != frame_len {
            return Err(Error::Invalid(format!(
                "expected {frame_len} initial packed frame entries, got {}",
                init_packed.len()
            )));
        }
        actual_poses.push(init_packed[..nq].to_vec());
        recorded_cmds.push(first_cmd);
        recorded_vels.push([init_packed[nq], init_packed[nq + 1], init_packed[nq + 2]]);
        if extra_cols > 0 {
            hook.push_extra(&init_packed[nq + 3..frame_len])?;
        }

        let mut fell = false;
        let mut steps_completed = 0usize;
        let mut reward_sum = 0.0f64;
        let mut lin_sq_sum = 0.0f64;
        let mut ang_sq_sum = 0.0f64;

        for (step, &cmd) in seq.commands.iter().enumerate() {
            let mut mutated = false;
            if cmd != prev_cmd {
                env.set_velocity_commands(Tensor::from_data(
                    TensorData::new(cmd.to_vec(), [1, 3]),
                    &device,
                ))?;
                prev_cmd = cmd;
                mutated = true;
            }
            if hook.on_step_before_act(step, &mut env)? {
                mutated = true;
            }
            if mutated {
                obs = env.refresh_current_obs(Key::seed(u64::try_from(step)?))?;
            }
            let action = eval_act_step(&learner, &obs, &mut hidden)?;
            let out = env.step(&action)?;
            if out.reward.dims() != [1]
                || out.terminated.dims() != [1]
                || env.current_qpos().dims() != [1, nq]
            {
                return Err(Error::Invalid(
                    "single-env ManagerBasedRlEnv step output shape mismatch".into(),
                ));
            }
            let (v_xy, wz) = base_velocity_2d(env.state());
            let mut parts = vec![env.current_qpos().clone(), v_xy, wz.unsqueeze_dim::<2>(1)];
            if let Some(extra) = hook.step_extra(&env)? {
                parts.push(extra);
            }
            parts.push(out.reward.unsqueeze_dim::<2>(1));
            parts.push(out.terminated.float().unsqueeze_dim::<2>(1));
            let packed = Tensor::cat(parts, 1)
                .try_into_data()?
                .try_into_vec::<f32>()?;
            if packed.len() != step_len {
                return Err(Error::Invalid(format!(
                    "expected {step_len} packed step entries, got {}",
                    packed.len()
                )));
            }
            let v = [packed[nq], packed[nq + 1], packed[nq + 2]];
            actual_poses.push(packed[..nq].to_vec());
            recorded_cmds.push(cmd);
            recorded_vels.push(v);
            if extra_cols > 0 {
                hook.push_extra(&packed[nq + 3..frame_len])?;
            }
            let rew = packed[frame_len];
            let did_fall = packed[frame_len + 1] > 0.5;
            steps_completed += 1;
            reward_sum += f64::from(rew);
            let dx = f64::from(v[0] - cmd[0]);
            let dy = f64::from(v[1] - cmd[1]);
            let dw = f64::from(v[2] - cmd[2]);
            lin_sq_sum += dx * dx + dy * dy;
            ang_sq_sum += dw * dw;
            obs = out.obs;
            if did_fall {
                fell = true;
                if !ctx.follow {
                    break;
                }
            }
        }
        let clip_metrics = env.drain_metrics();
        let denom = steps_completed.max(1) as f64;
        let mut payload = json!({
            "hz": hz,
            "task_id": task_id,
            "robot_id": meta.robot_id,
            "nominal_z": env.nominal_z(),
            "summary": {
                "steps": steps_completed,
                "fell": fell,
                "mean_step_reward": reward_sum / denom,
                "lin_vel_rmse": (lin_sq_sum / denom).sqrt(),
                "ang_vel_rmse": (ang_sq_sum / denom).sqrt(),
            },
            "metrics": clip_metrics,
            "commands": recorded_cmds,
            "velocity": recorded_vels,
            "actual": actual_poses,
        });
        hook.attach_json(&mut payload);
        put_json(&ctx.output.join(format!("{}.json", seq.name)), &payload)?;
    }
    Ok(())
}

impl TaskDriver for VelocityDriver {
    fn name(&self) -> &'static str {
        "velocity"
    }

    fn build_train_session(
        &self,
        ctx: TrainContext<'_>,
        shared: SharedRuntime,
    ) -> Result<TrainSession> {
        let hooks = Box::new(LocomotionEvalHooks::new(ctx.custom.clone()));
        let env = ManagerBasedRlEnv::with_options(
            shared.forest,
            shared.model,
            shared.env_cfg,
            ctx.dims.worlds,
            Mode::Train,
            ctx.seed,
            &shared.device,
            EnvBuildOptions {
                custom: ctx.custom,
                ..EnvBuildOptions::default()
            },
        )?;
        Ok(TrainSession { env, hooks })
    }

    fn evaluate(&self, ctx: EvalContext<'_>, shared: SharedRuntime) -> Result<()> {
        let bundle = run_velocity_eval_report(ctx.checkpoint, ctx.runner_cfg, ctx.custom, shared)?;
        Ok(put_json(ctx.output, &bundle.report)?)
    }

    fn record(&self, ctx: RecordContext<'_>, shared: SharedRuntime) -> Result<()> {
        let grid = eval_command_grid(&shared.env_cfg)?;
        let mut sequences = Vec::new();
        for raw in ctx
            .names
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if let Some(parsed) = parse_velocity_clip(raw, &shared.env_cfg, &grid)? {
                sequences.extend(parsed.into_iter().map(|seq| (seq, NoopRecordHook)));
            } else {
                let available: Vec<&str> = ["showcase", "rough_all", "fwd_climb"]
                    .into_iter()
                    .chain(grid.iter().map(|(n, _)| *n))
                    .collect();
                return Err(Error::Invalid(format!(
                    "unknown clip `{raw}`; expected one of {available:?}"
                )));
            }
        }
        record_velocity_sequences(ctx, shared, sequences)
    }
}
