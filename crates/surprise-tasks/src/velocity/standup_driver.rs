use crate::driver::{EvalContext, RecordContext, TaskDriver, TrainContext, TrainSession};
use crate::velocity::hooks::{base_velocity_2d, set_max_eval_terrain_level};
use crate::workflow::runtime::{
    EvalLearner, control_hz, eval_report_envelope, load_eval_learner, write_terrain_json,
};
use crate::{Error, Result};
use burn::tensor::Tensor;
use serde_json::json;
use std::collections::BTreeSet;
use std::fs;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Instant;
use surprise_engine::ForestEngine;
use surprise_lab::envs::{EnvBuildOptions, ManagerBasedRlEnv, Mode, VecEnv};
use surprise_lab::managers::CustomTerms;
use surprise_lab::runtime::SharedRuntime;
use surprise_rl::collector::{
    BpttRolloutCollector, VecEvalSummary, eval_act_step, init_hidden_opt,
};
use surprise_rl::io::put_json;
use surprise_rl::runner::{EvalReport, TrainingHooks};
use surprise_rl::{Learner, Result as RlResult};

#[derive(Clone, Copy, Debug)]
pub struct StandUpEvalCfg {
    pub num_worlds: NonZeroUsize,
}

impl Default for StandUpEvalCfg {
    fn default() -> Self {
        Self {
            num_worlds: NonZeroUsize::MIN.saturating_add(7),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StandUpDriver {
    pub eval: StandUpEvalCfg,
}

pub struct StandUpEvalOutcome {
    pub horizon: usize,
    pub eval_s: f64,
    pub summary: VecEvalSummary,
}

impl StandUpEvalOutcome {
    #[must_use]
    pub fn survived(&self) -> usize {
        self.summary
            .num_envs
            .saturating_sub(self.summary.terminated_count)
    }

    #[must_use]
    pub fn total_steps(&self) -> u64 {
        self.summary.world_steps.iter().map(|&s| u64::from(s)).sum()
    }

    #[must_use]
    pub fn into_eval_report(self) -> EvalReport {
        let n = self.summary.num_envs;
        let survived = self.survived();
        let total_steps = self.total_steps();
        let mean_steps = total_steps as f64 / n.max(1) as f64;

        let mut scalars = std::collections::BTreeMap::new();
        scalars.insert("survived_worlds".to_owned(), survived as f64);
        scalars.insert("total_worlds".to_owned(), n as f64);
        scalars.insert("survival_rate".to_owned(), self.summary.survival_rate);
        scalars.insert("mean_steps".to_owned(), mean_steps);
        scalars.insert(
            "mean_episode_return".to_owned(),
            self.summary.mean_episode_return,
        );
        scalars.insert("mean_step_reward".to_owned(), self.summary.mean_step_reward);
        scalars.insert("eval_s".to_owned(), self.eval_s);
        for (k, &v) in &self.summary.metrics {
            scalars.insert(k.clone(), v);
        }

        let summary = format!(
            "surv={survived}/{n} ({:.1}%) steps={mean_steps:.0} ret={:.2} rew={:+.4}",
            self.summary.survival_rate * 100.0,
            self.summary.mean_episode_return,
            self.summary.mean_step_reward,
        );
        EvalReport {
            eval_s: self.eval_s,
            scalars,
            summary,
        }
    }
}

/// Runs one command-free stand-up / balance evaluation on an already-constructed `env`
/// (`auto_reset == false`).
pub fn run_standup_eval(
    env: &mut ManagerBasedRlEnv<Arc<ForestEngine>>,
    learner: &Learner,
) -> RlResult<StandUpEvalOutcome> {
    let started = Instant::now();
    let n = env.num_envs();
    set_max_eval_terrain_level(env);
    let mut hidden = init_hidden_opt(learner, n, env.device())?;
    let horizon = env.env_cfg().sim.resolved_eval_horizon();
    let collector = BpttRolloutCollector::new(horizon)?;
    let summary = collector.eval_episode(env, |obs| eval_act_step(learner, obs, &mut hidden))?;
    Ok(StandUpEvalOutcome {
        horizon,
        eval_s: started.elapsed().as_secs_f64(),
        summary,
    })
}

#[derive(Clone, Default)]
pub struct StandUpEvalHooks {
    custom: CustomTerms,
    eval_cfg: StandUpEvalCfg,
}

impl StandUpEvalHooks {
    #[must_use]
    pub fn new(custom: CustomTerms, eval_cfg: StandUpEvalCfg) -> Self {
        Self { custom, eval_cfg }
    }
}

impl TrainingHooks<ManagerBasedRlEnv<Arc<ForestEngine>>> for StandUpEvalHooks {
    fn on_periodic_eval(
        &mut self,
        train_env: &mut ManagerBasedRlEnv<Arc<ForestEngine>>,
        learner: &Learner,
    ) -> RlResult<Option<EvalReport>> {
        surprise_rl::signal::check_interrupted()?;
        let eval_cfg = train_env.env_cfg().clone().into_play();
        let mut eval_env = ManagerBasedRlEnv::with_options(
            train_env.backend().clone(),
            train_env.model().clone(),
            eval_cfg,
            self.eval_cfg.num_worlds.get(),
            Mode::Eval,
            1,
            train_env.device(),
            EnvBuildOptions {
                custom: self.custom.clone(),
                ..EnvBuildOptions::default()
            },
        )?
        .with_auto_reset(false)
        .with_skip_critic_obs(true);
        let outcome = run_standup_eval(&mut eval_env, learner)?;
        Ok(Some(outcome.into_eval_report()))
    }
}

impl TaskDriver for StandUpDriver {
    fn name(&self) -> &'static str {
        "standup"
    }

    fn build_train_session(
        &self,
        ctx: TrainContext<'_>,
        shared: SharedRuntime,
    ) -> Result<TrainSession> {
        let hooks = Box::new(StandUpEvalHooks::new(ctx.custom.clone(), self.eval));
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
        let n = self.eval.num_worlds.get();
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
                custom: ctx.custom,
                ..EnvBuildOptions::default()
            },
        )?;
        env.set_auto_reset(false);
        env.set_skip_critic_obs(true);
        let EvalLearner {
            learner,
            meta,
            backend_label,
        } = load_eval_learner(&env, ctx.runner_cfg, ctx.checkpoint)?;

        let outcome = run_standup_eval(&mut env, &learner)?;
        let survived = outcome.survived();
        let total_steps = outcome.total_steps();
        let summary = outcome.summary;

        let per_world: Vec<_> = (0..n)
            .map(|i| {
                let steps_i = summary.world_steps[i];
                let denom = f64::from(steps_i.max(1));
                json!({
                    "name": format!("nominal_{i}"),
                    "steps": steps_i,
                    "fell": summary.world_terminated[i],
                    "mean_step_reward": summary.world_returns[i] / denom,
                })
            })
            .collect();

        let mut report = eval_report_envelope(
            &backend_label,
            env.env_cfg(),
            learner.spec().actor.label(),
            &meta,
            outcome.horizon,
            ctx.checkpoint,
        );
        report["summary"] = json!({
            "worlds": n,
            "survived": survived,
            "alive_frac": summary.survival_rate,
            "mean_steps": total_steps as f64 / n as f64,
            "mean_episode_return": summary.mean_episode_return,
            "mean_step_reward": summary.mean_step_reward,
        });
        report["per_world"] = json!(per_world);
        report["metrics"] = json!(summary.metrics);
        Ok(put_json(ctx.output, &report)?)
    }

    fn record(&self, ctx: RecordContext<'_>, shared: SharedRuntime) -> Result<()> {
        let mut clip_names = Vec::new();
        let mut seen = BTreeSet::new();
        for raw in ctx
            .names
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if raw.eq_ignore_ascii_case("nominal") || raw.eq_ignore_ascii_case("showcase") {
                let normalized = raw.to_ascii_lowercase();
                if !seen.insert(normalized.clone()) {
                    return Err(Error::Invalid(format!("duplicate clip {normalized}")));
                }
                clip_names.push(normalized);
            } else {
                return Err(Error::Invalid(format!(
                    "unknown clip `{raw}`; expected one of [\"nominal\", \"showcase\"]"
                )));
            }
        }
        if clip_names.is_empty() {
            return Err(Error::Invalid("empty clip list".into()));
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
        let horizon = env.env_cfg().sim.resolved_eval_horizon();
        let frame_len = nq
            .checked_add(3)
            .ok_or_else(|| Error::Invalid("recording frame width overflow".into()))?;
        let step_len = frame_len
            .checked_add(2)
            .ok_or_else(|| Error::Invalid("recording step width overflow".into()))?;
        fs::create_dir_all(ctx.output)?;
        write_terrain_json(&env, ctx.output)?;

        for clip_name in clip_names {
            let mut obs = env.reset(None)?;
            let _ = env.drain_metrics();
            let mut hidden = init_hidden_opt(&learner, 1, &device)?;
            let mut actual_poses = Vec::with_capacity(horizon + 1);
            let mut recorded_vels = Vec::with_capacity(horizon + 1);

            if env.current_qpos().dims() != [1, nq] {
                return Err(Error::Invalid(format!(
                    "expected [1, {nq}] qpos for single-env recording, got {:?}",
                    env.current_qpos().dims()
                )));
            }
            let (init_v_xy, init_wz) = base_velocity_2d(env.state());
            let init_packed = Tensor::cat(
                vec![
                    env.current_qpos().clone(),
                    init_v_xy,
                    init_wz.unsqueeze_dim::<2>(1),
                ],
                1,
            )
            .try_into_data()?
            .try_into_vec::<f32>()?;
            if init_packed.len() != frame_len {
                return Err(Error::Invalid(format!(
                    "expected {frame_len} initial packed frame entries, got {}",
                    init_packed.len()
                )));
            }
            actual_poses.push(init_packed[..nq].to_vec());
            recorded_vels.push([init_packed[nq], init_packed[nq + 1], init_packed[nq + 2]]);

            let mut fell = false;
            let mut steps_completed = 0usize;
            let mut reward_sum = 0.0f64;

            for _ in 0..horizon {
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
                let packed = Tensor::cat(
                    vec![
                        env.current_qpos().clone(),
                        v_xy,
                        wz.unsqueeze_dim::<2>(1),
                        out.reward.unsqueeze_dim::<2>(1),
                        out.terminated.float().unsqueeze_dim::<2>(1),
                    ],
                    1,
                )
                .try_into_data()?
                .try_into_vec::<f32>()?;
                if packed.len() != step_len {
                    return Err(Error::Invalid(format!(
                        "expected {step_len} packed step entries, got {}",
                        packed.len()
                    )));
                }
                actual_poses.push(packed[..nq].to_vec());
                recorded_vels.push([packed[nq], packed[nq + 1], packed[nq + 2]]);
                let rew = packed[frame_len];
                let did_fall = packed[frame_len + 1] > 0.5;
                steps_completed += 1;
                reward_sum += f64::from(rew);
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
            put_json(
                &ctx.output.join(format!("{clip_name}.json")),
                &json!({
                    "hz": hz,
                    "task_id": task_id,
                    "robot_id": meta.robot_id,
                    "nominal_z": env.nominal_z(),
                    "summary": {
                        "steps": steps_completed,
                        "fell": fell,
                        "mean_step_reward": reward_sum / denom,
                    },
                    "metrics": clip_metrics,
                    "velocity": recorded_vels,
                    "actual": actual_poses,
                }),
            )?;
        }
        Ok(())
    }
}
