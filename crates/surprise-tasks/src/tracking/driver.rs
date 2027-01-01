use crate::driver::{EvalContext, RecordContext, RunTrainContext, TaskDriver};
use crate::tracking::base_policy::BeniOnnxBase;
use crate::tracking::hooks::{TrackingHooks, disable_timeout_for_clip_eval};
use crate::tracking::mdp::commands::{FUNC_MOTION, MotionCommand, MotionCommandParams};
use crate::tracking::motion::{Clip, MotionLibrary};
use crate::tracking::policy::{DualStreamPolicy, DualStreamSpec};
use crate::tracking::tracking_env_cfg::build_mimic_env_options;
use crate::workflow::RobotConfig;
use crate::workflow::runtime::{
    EvalLearner, command_funcs, control_hz, eval_report_envelope, forest_backend_info,
    load_eval_learner_for,
};
use crate::{Error, Result};
use burn::tensor::{Int, Tensor};
use serde_json::json;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use surprise_lab::envs::{ManagerBasedRlEnv, ManagerBasedRlEnvCfg, Mode, VecEnv};
use surprise_lab::runtime::SharedRuntime;
use surprise_rl::Checkpoint;
use surprise_rl::collector::BpttRolloutCollector;
use surprise_rl::config::{Dimensions, RunnerCfg, TrainSchedule, action_layout_for_env};
use surprise_rl::io::put_json;
use surprise_rl::runner::{OnPolicyRunner, RunConfig};

/// Validates `mirror_prob` is finite in `[0.0, 1.0]` and writes it onto all `"mimic::motion"`
/// command terms, failing if none exist.
pub fn apply_mirror_override(
    mirror_prob: Option<f32>,
    env_cfg: &mut ManagerBasedRlEnvCfg,
) -> Result<()> {
    let Some(prob) = mirror_prob else {
        return Ok(());
    };
    if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
        return Err(Error::Invalid(format!(
            "mirror_prob must be finite and within [0.0, 1.0], got {prob}"
        )));
    }
    let mut applied = false;
    for term in &mut env_cfg.commands.terms {
        if term.func == FUNC_MOTION {
            let mut params: MotionCommandParams =
                serde_json::from_value(term.params.clone()).unwrap_or_default();
            params.mirror_prob = prob;
            term.params = serde_json::to_value(&params)?;
            applied = true;
        }
    }
    if !applied {
        return Err(Error::Invalid(
            "--mirror / --mirror-prob requires a motion-tracking task with a `mimic::motion` command term"
                .into(),
        ));
    }
    Ok(())
}

fn load_motion_assets(
    data: Option<&Path>,
    runner_cfg: &RunnerCfg,
    robot: &RobotConfig<'_>,
    shared: &SharedRuntime,
) -> Result<(Arc<MotionLibrary>, Option<Arc<BeniOnnxBase>>)> {
    let data_dir = runner_cfg.resolve_data_dir(data);
    let library = Arc::new(MotionLibrary::load_for_model(
        &data_dir,
        &shared.model,
        &shared.device,
    )?);
    let base_policy = robot
        .base_policy
        .map(|onnx_path| {
            BeniOnnxBase::load(
                onnx_path,
                &shared.model,
                &shared.engine_model,
                &shared.device,
            )
            .map(Arc::new)
        })
        .transpose()?;
    Ok((library, base_policy))
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TrackingDriver;

impl TaskDriver for TrackingDriver {
    fn name(&self) -> &'static str {
        "tracking"
    }

    fn prepare_configs(
        &self,
        mode: Mode,
        robot: &RobotConfig<'_>,
        env_cfg: &mut ManagerBasedRlEnvCfg,
        _runner_cfg: &mut RunnerCfg,
    ) -> Result<()> {
        if !robot.runner_overrides.is_empty() {
            return Err(Error::UnsupportedOverride {
                task_id: env_cfg.task_id.clone(),
                reason: "MotionTracking dual-stream architecture does not support --obs-norm / --actor-hidden / --critic-hidden"
                    .into(),
            });
        }
        apply_mirror_override(robot.mirror_prob, env_cfg)?;
        if mode == Mode::Eval {
            disable_timeout_for_clip_eval(env_cfg);
        }
        Ok(())
    }

    fn resolve_train_dimensions(
        &self,
        schedule: &TrainSchedule<'_>,
        runner_cfg: &RunnerCfg,
    ) -> Result<Dimensions> {
        if let Some(resume_path) = schedule.resume {
            let ckpt = Checkpoint::open(resume_path)?;
            let ckpt_dims = Dimensions {
                worlds: ckpt.scalar("worlds")?,
                horizon: ckpt.scalar("horizon")?,
                regression_rows: ckpt.scalar("regression_rows")?,
            };
            if schedule.dimensions(ckpt_dims)? != ckpt_dims {
                return Err(Error::InvalidSchedule {
                    field: "resume",
                    reason: "requires the checkpoint window and actor regression dimensions".into(),
                });
            }
            return Ok(ckpt_dims);
        }
        let defaults = Dimensions {
            worlds: runner_cfg.worlds,
            horizon: runner_cfg.horizon,
            regression_rows: runner_cfg.regression_rows,
        };
        Ok(schedule.dimensions(defaults)?)
    }

    fn run_train(&self, ctx: RunTrainContext<'_>, shared: SharedRuntime) -> Result<()> {
        let device = shared.device.clone();
        let runner_cfg = ctx.train.runner_cfg;
        let (library, base_policy) =
            load_motion_assets(ctx.train.data, runner_cfg, &ctx.train.robot, &shared)?;
        let mut options =
            build_mimic_env_options(library, &shared.model, &device, base_policy.clone())?;
        options.custom = ctx.train.custom;
        let mut env = ManagerBasedRlEnv::with_options(
            shared.forest,
            shared.model,
            shared.env_cfg,
            ctx.train.dims.worlds,
            Mode::Train,
            ctx.train.seed,
            &device,
            options,
        )?;
        let mut hooks = TrackingHooks::from_env(&env, ctx.train.seed, base_policy)?;
        let backend_info = forest_backend_info(env.backend());
        let policy_spec =
            DualStreamSpec::policy_spec(env.obs_spec(), env.action_spec(), runner_cfg)?;
        let action_layout = action_layout_for_env(&env)?;
        let run_cfg = RunConfig::new(
            ctx.task_id,
            policy_spec,
            action_layout,
            ctx.train.dims,
            ctx.until,
            ctx.output_root,
        )
        .with_chunk_rows(ctx.chunk_rows)
        .with_eval_interval(runner_cfg.eval_interval)
        .with_lr_schedule(runner_cfg.lr_schedule)
        .with_seed(ctx.train.seed)
        .with_start_mode(ctx.start_mode)
        .with_experiment_name(runner_cfg.experiment_name.clone())
        .with_backend(backend_info)
        .with_commands(command_funcs(env.env_cfg()))
        .with_nominal_z(env.nominal_z())
        .with_num_actuators(env.model().num_actuators());

        OnPolicyRunner::<DualStreamPolicy>::new(run_cfg)?
            .run_with_hooks(&mut env, &device, &mut hooks)?;
        Ok(())
    }

    fn evaluate(&self, ctx: EvalContext<'_>, shared: SharedRuntime) -> Result<()> {
        let (library, base_policy) =
            load_motion_assets(ctx.data, ctx.runner_cfg, &ctx.robot, &shared)?;
        let clips = library.clips.clone();
        if clips.is_empty() {
            return Err(Error::Invalid(
                "no motion clips available for evaluation".into(),
            ));
        }
        let starts: Vec<u32> = clips.iter().map(|c| c.start).collect();
        let horizon = clips
            .iter()
            .map(|c| c.frames.saturating_sub(1))
            .max()
            .unwrap_or(0);
        let horizon_usize = usize::try_from(horizon)?;
        if horizon_usize == 0 {
            return Err(Error::Invalid(
                "motion clips contain no evaluation steps".into(),
            ));
        }
        let mut options =
            build_mimic_env_options(library, &shared.model, &shared.device, base_policy)?
                .for_eval();
        options.custom = ctx.custom;
        let device = shared.device;
        let mut env = ManagerBasedRlEnv::with_options(
            shared.forest,
            shared.model,
            shared.env_cfg,
            starts.len(),
            Mode::Eval,
            1,
            &device,
            options,
        )?;
        let (_, mc) = env
            .commands_mut()
            .first_of_type_mut::<MotionCommand>()
            .ok_or_else(|| {
                Error::Invalid("missing MotionCommand in motion-tracking eval env".into())
            })?;
        let eval_mirrored = mc.mirror_prob() >= 1.0;
        if eval_mirrored {
            let n = starts.len();
            mc.set_starts_with_mirror(starts, vec![true; n])?;
        } else {
            mc.set_starts(starts)?;
        }

        let policy_spec =
            DualStreamSpec::policy_spec(env.obs_spec(), env.action_spec(), ctx.runner_cfg)?;
        let EvalLearner {
            learner,
            meta,
            backend_label,
        } = load_eval_learner_for::<DualStreamPolicy>(&env, policy_spec, ctx.checkpoint)?;
        let collector = BpttRolloutCollector::new(horizon_usize)?;
        let summary = collector.eval_episode(&mut env, |obs| {
            let (act, ()) = learner.eval_act(obs, &())?;
            Ok(act)
        })?;

        let per_clip: Vec<_> = clips
            .iter()
            .zip(&summary.world_steps)
            .zip(&summary.world_terminated)
            .zip(&summary.world_returns)
            .map(|(((clip, &steps), &terminated), &ret)| {
                let reference_steps = clip.frames.saturating_sub(1);
                let survived = !terminated;
                let alive_frac = f64::from(steps) / f64::from(reference_steps.max(1));
                json!({
                    "clip": clip.name,
                    "steps": steps,
                    "reference_steps": reference_steps,
                    "alive_frac": alive_frac,
                    "survived": survived,
                    "return": ret,
                })
            })
            .collect();

        let mut report = eval_report_envelope(
            &backend_label,
            env.env_cfg(),
            learner.arch_label(),
            &meta,
            horizon_usize,
            ctx.checkpoint,
        );
        report["mirrored"] = json!(eval_mirrored);
        report["summary"] = json!({
            "clips": clips.len(),
            "survival_rate": summary.survival_rate,
            "mean_episode_return": summary.mean_episode_return,
            "mean_step_reward": summary.mean_step_reward,
            "terminated_count": summary.terminated_count,
            "truncated_count": summary.truncated_count,
        });
        report["survival_rate"] = json!(summary.survival_rate);
        report["mean_episode_return"] = json!(summary.mean_episode_return);
        report["mean_step_reward"] = json!(summary.mean_step_reward);
        report["terminated_count"] = json!(summary.terminated_count);
        report["truncated_count"] = json!(summary.truncated_count);
        report["metrics"] = json!(summary.metrics);
        report["per_clip"] = json!(per_clip);
        Ok(put_json(ctx.output, &report)?)
    }

    fn record(&self, ctx: RecordContext<'_>, shared: SharedRuntime) -> Result<()> {
        let (library, base_policy) =
            load_motion_assets(ctx.data, ctx.runner_cfg, &ctx.robot, &shared)?;
        let mut clips = Vec::new();
        for name in ctx
            .names
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let clip = library
                .clips
                .iter()
                .find(|clip| clip.name == name)
                .ok_or_else(|| Error::Invalid(format!("unknown clip {name}")))?;
            if clips.iter().any(|other: &Clip| other.name == name) {
                return Err(Error::Invalid(format!("duplicate clip {name}")));
            }
            clips.push(clip.clone());
        }
        if clips.is_empty() {
            return Err(Error::Invalid("empty clip list".into()));
        }
        let starts: Vec<u32> = clips.iter().map(|c| c.start).collect();
        let clip_frames: Vec<usize> = clips
            .iter()
            .map(|c| usize::try_from(c.frames))
            .collect::<std::result::Result<_, _>>()?;
        let horizon = clips
            .iter()
            .map(|c| c.frames.saturating_sub(1))
            .max()
            .unwrap_or(0);
        let horizon_usize = usize::try_from(horizon)?;
        if horizon_usize == 0 {
            return Err(Error::Invalid("empty recording horizon".into()));
        }
        let num_clips = starts.len();
        let mut options = build_mimic_env_options(
            Arc::clone(&library),
            &shared.model,
            &shared.device,
            base_policy,
        )?;
        options.custom = ctx.custom;
        let options = options.for_eval();
        let device = shared.device;
        let mut env = ManagerBasedRlEnv::with_options(
            shared.forest,
            shared.model,
            shared.env_cfg,
            num_clips,
            Mode::Eval,
            1,
            &device,
            options,
        )?;
        let nq = env.model().qpos();
        let policy_spec =
            DualStreamSpec::policy_spec(env.obs_spec(), env.action_spec(), ctx.runner_cfg)?;
        let EvalLearner { learner, meta, .. } =
            load_eval_learner_for::<DualStreamPolicy>(&env, policy_spec, ctx.checkpoint)?;
        let hz = control_hz(env.env_cfg());
        let task_id = env.env_cfg().task_id.clone();
        fs::create_dir_all(ctx.output)?;

        let (record_mirrored, mirror_tables) = {
            let (_, mc) = env
                .commands_mut()
                .first_of_type_mut::<MotionCommand>()
                .ok_or_else(|| {
                    Error::Invalid("missing MotionCommand in motion-tracking record env".into())
                })?;
            let mirrored = mc.mirror_prob() >= 1.0;
            if mirrored {
                let n = starts.len();
                mc.set_starts_with_mirror(starts, vec![true; n])?;
            } else {
                mc.set_starts(starts)?;
            }
            (
                mirrored,
                mirrored.then(|| mc.mirror_tables().cloned()).flatten(),
            )
        };
        let mut obs = env.reset(None)?;
        let _ = env.drain_metrics();

        let mut actual: Vec<Vec<Vec<f32>>> = clip_frames
            .iter()
            .map(|&frames| Vec::with_capacity(frames.max(1)))
            .collect();
        let mut live: Vec<bool> = clips.iter().map(|c| c.frames > 1).collect();
        let mut steps = vec![0u32; num_clips];
        let mut terminated = vec![false; num_clips];
        let mut returns = vec![0.0_f64; num_clips];

        let expected_qpos_len = num_clips
            .checked_mul(nq)
            .ok_or_else(|| Error::Invalid("recording qpos buffer size overflow".into()))?;
        let initial_qpos = env
            .current_qpos()
            .clone()
            .try_into_data()?
            .try_into_vec::<f32>()?;
        if initial_qpos.len() != expected_qpos_len {
            return Err(Error::Invalid(format!(
                "expected {expected_qpos_len} initial qpos entries for {num_clips} clips, got {}",
                initial_qpos.len()
            )));
        }
        for (poses, row) in actual.iter_mut().zip(initial_qpos.chunks_exact(nq)) {
            poses.push(row.to_vec());
        }

        let stride = nq
            .checked_add(3)
            .ok_or_else(|| Error::Invalid("recording step stride overflow".into()))?;
        let expected_packed_len = num_clips
            .checked_mul(stride)
            .ok_or_else(|| Error::Invalid("recording step buffer size overflow".into()))?;

        for _ in 0..horizon_usize {
            let (action, ()) = learner.eval_act(&obs, &())?;
            let out = env.step(&action)?;
            if out.reward.dims() != [num_clips]
                || out.terminated.dims() != [num_clips]
                || out.truncated.dims() != [num_clips]
                || env.current_qpos().dims() != [num_clips, nq]
            {
                return Err(Error::Invalid(format!(
                    "batched ManagerBasedRlEnv step output shape mismatch for {num_clips} clips"
                )));
            }
            let packed = Tensor::cat(
                vec![
                    env.current_qpos().clone(),
                    out.reward.unsqueeze_dim::<2>(1),
                    out.terminated.float().unsqueeze_dim::<2>(1),
                    out.truncated.float().unsqueeze_dim::<2>(1),
                ],
                1,
            )
            .try_into_data()?
            .try_into_vec::<f32>()?;
            if packed.len() != expected_packed_len {
                return Err(Error::Invalid(format!(
                    "expected {expected_packed_len} packed step entries for {num_clips} clips, got {}",
                    packed.len()
                )));
            }
            for (i, row) in packed.chunks_exact(stride).enumerate() {
                let qpos_row = &row[..nq];
                let rew = row[nq];
                let term = row[nq + 1] > 0.5;
                let trunc = row[nq + 2] > 0.5;
                if (ctx.follow && actual[i].len() < clip_frames[i]) || live[i] {
                    actual[i].push(qpos_row.to_vec());
                }
                if live[i] {
                    steps[i] += 1;
                    returns[i] += f64::from(rew);
                    if term {
                        terminated[i] = true;
                        live[i] = false;
                    } else if trunc {
                        live[i] = false;
                    }
                }
            }
            obs = out.obs;
            if !ctx.follow && !live.iter().any(|&v| v) {
                break;
            }
        }

        let batch_metrics = env.drain_metrics();
        for (i, clip) in clips.iter().enumerate() {
            let clip_len = clip_frames[i];
            let reference_steps = clip.frames.saturating_sub(1);
            if ctx.follow {
                actual[i].truncate(clip_len);
            } else if actual[i].len() != usize::try_from(steps[i])? + 1 {
                return Err(Error::Invalid("missing recorded pose".into()));
            }
            let start = usize::try_from(clip.start)?;
            let ref_len = actual[i].len().min(clip_len);
            let mut ref_tensor = library.qpos.clone().slice_dim(0, start..start + ref_len);
            if let Some(tables) = &mirror_tables {
                let all_mir: Tensor<1, Int> = Tensor::ones([ref_len], &device);
                ref_tensor = tables.apply_qpos(ref_tensor, &all_mir);
            }
            let reference = ref_tensor.try_into_data()?.try_into_vec::<f32>()?;
            let reference: Vec<&[f32]> = reference.chunks_exact(nq).collect();
            let actual_slices: Vec<&[f32]> = actual[i].iter().map(Vec::as_slice).collect();
            let alive_frac = f64::from(steps[i]) / f64::from(reference_steps.max(1));
            put_json(
                &ctx.output.join(format!("{}.json", clip.name)),
                &json!({
                    "hz": hz,
                    "task_id": task_id,
                    "robot_id": meta.robot_id,
                    "mirrored": record_mirrored,
                    "summary": {
                        "clip": clip.name,
                        "mirrored": record_mirrored,
                        "steps": steps[i],
                        "reference_steps": reference_steps,
                        "alive_frac": alive_frac,
                        "survived": !terminated[i],
                        "return": returns[i],
                    },
                    "metrics": &batch_metrics,
                    "reference": reference,
                    "actual": actual_slices,
                }),
            )?;
        }
        Ok(())
    }
}
