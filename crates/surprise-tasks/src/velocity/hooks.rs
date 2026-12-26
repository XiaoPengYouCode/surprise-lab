//! Locomotion / velocity / stairs / jump / stand-up [`TrainingHooks`] implementation and shared
//! deterministic command-grid evaluation helpers.
//!
//! Temporary evaluation environments share `Arc<ForestEngine>` with the training environment and
//! are dropped immediately after each sweep to avoid keeping resident evaluation VRAM allocated.

use burn::tensor::{Tensor, TensorData};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;
use surprise_engine::ForestEngine;
use surprise_lab::envs::mdp::commands::{UniformVelocityCommand, VelocityCommandParams};
use surprise_lab::envs::{
    EnvBuildOptions, EnvState, ManagerBasedRlEnv, ManagerBasedRlEnvCfg, Mode, VecEnv,
};
use surprise_lab::managers::CustomTerms;
use surprise_lab::terrains::TerrainCfg;
use surprise_lab::utils::geometry::{conjugate, part, rotate, unit_root, yaw};
use surprise_rl::collector::{
    BpttRolloutCollector, VecEvalSummary, eval_act_step, init_hidden_opt,
};
use surprise_rl::runner::{EvalReport, TrainingHooks};
use surprise_rl::{Error as RlError, Learner, Result as RlResult};

/// Extracts the configured [`VelocityCommandParams`] when `env_cfg` includes a 2D velocity command.
#[must_use]
pub fn velocity_command_params(env_cfg: &ManagerBasedRlEnvCfg) -> Option<VelocityCommandParams> {
    env_cfg
        .commands
        .terms
        .iter()
        .find(|c| c.func == surprise_lab::envs::mdp::commands::FUNC_VELOCITY_2D)
        .and_then(|c| serde_json::from_value(c.params.clone()).ok())
}

/// Builds the fixed deterministic command evaluation grid for locomotion / velocity tasks
/// (or 8 nominal worlds for command-free tasks such as `StandUp`).
#[must_use]
pub fn eval_command_grid(env_cfg: &ManagerBasedRlEnvCfg) -> Vec<(&'static str, [f32; 3])> {
    let Some(params) = velocity_command_params(env_cfg) else {
        return [
            "nominal_0",
            "nominal_1",
            "nominal_2",
            "nominal_3",
            "nominal_4",
            "nominal_5",
            "nominal_6",
            "nominal_7",
        ]
        .into_iter()
        .map(|name| (name, [0.0, 0.0, 0.0]))
        .collect();
    };
    let vx = params.lin_vel_x;
    let vy = params.lin_vel_y;
    let wz = params.ang_vel_z;
    let mut cmds = vec![
        ("stand", [0.0, 0.0, 0.0]),
        ("fwd_slow", [vx[1] * 0.4, 0.0, 0.0]),
        ("fwd_fast", [vx[1] * 0.75, 0.0, 0.0]),
        ("backward", [vx[0] * 0.5, 0.0, 0.0]),
        ("turn_left", [0.0, 0.0, wz[1] * 0.6]),
        ("turn_right", [0.0, 0.0, wz[0] * 0.6]),
        ("arc_left", [vx[1] * 0.5, 0.0, wz[1] * 0.5]),
        ("arc_right", [vx[1] * 0.5, 0.0, wz[0] * 0.5]),
    ];
    if (vy[1] - vy[0]).abs() > 1e-3 {
        cmds.push(("strafe_left", [0.0, vy[1] * 0.6, 0.0]));
        cmds.push(("strafe_right", [0.0, vy[0] * 0.6, 0.0]));
    }
    cmds
}

/// Computes body-frame horizontal linear velocity `[vx, vy]` and world-frame yaw rate `wz`.
#[must_use]
pub fn base_velocity_2d(state: &EnvState) -> (Tensor<2>, Tensor<1>) {
    let q_root = unit_root(&state.qpos);
    let v_body = rotate(&conjugate(&yaw(&q_root)), &part(&state.qvel, 0, 3));
    let v_xy = part(&v_body, 0, 2);
    let wz = part(&state.qvel, 5, 1).squeeze_dim::<1>(1);
    (v_xy, wz)
}

/// Detailed deterministic locomotion evaluation result shared between `cargo x evaluate`
/// and periodic in-training evaluation ([`LocomotionEvalHooks`]).
pub struct LocomotionEvalOutcome {
    pub has_vel: bool,
    pub horizon: usize,
    pub eval_s: f64,
    pub summary: VecEvalSummary,
    pub lin_sq_sum: Vec<f64>,
    pub ang_sq_sum: Vec<f64>,
}

impl LocomotionEvalOutcome {
    /// Total survived commands / worlds across the grid.
    #[must_use]
    pub fn survived(&self) -> usize {
        self.summary
            .num_envs
            .saturating_sub(self.summary.terminated_count)
    }

    /// Total simulated steps across all commands / worlds in the grid.
    #[must_use]
    pub fn total_steps(&self) -> u64 {
        self.summary.world_steps.iter().map(|&s| u64::from(s)).sum()
    }

    /// Mean linear velocity tracking RMSE across all active steps.
    #[must_use]
    pub fn lin_vel_rmse(&self) -> f64 {
        let denom = self.total_steps().max(1) as f64;
        (self.lin_sq_sum.iter().sum::<f64>() / denom).sqrt()
    }

    /// Mean yaw angular velocity tracking RMSE across all active steps.
    #[must_use]
    pub fn ang_vel_rmse(&self) -> f64 {
        let denom = self.total_steps().max(1) as f64;
        (self.ang_sq_sum.iter().sum::<f64>() / denom).sqrt()
    }

    /// Converts this outcome into a generic [`EvalReport`] for [`surprise_rl::runner::OnPolicyRunner`].
    #[must_use]
    pub fn into_eval_report(self) -> EvalReport {
        let n = self.summary.num_envs;
        let survived = self.survived();
        let total_steps = self.total_steps();
        let mean_steps = total_steps as f64 / n.max(1) as f64;
        let lin_rmse = self.lin_vel_rmse();
        let ang_rmse = self.ang_vel_rmse();

        let mut scalars = BTreeMap::new();
        scalars.insert("survived_commands".to_owned(), survived as f64);
        scalars.insert("total_commands".to_owned(), n as f64);
        scalars.insert("survival_rate".to_owned(), self.summary.survival_rate);
        scalars.insert("mean_steps".to_owned(), mean_steps);
        scalars.insert(
            "mean_episode_return".to_owned(),
            self.summary.mean_episode_return,
        );
        scalars.insert("mean_step_reward".to_owned(), self.summary.mean_step_reward);
        if self.has_vel {
            scalars.insert("lin_vel_rmse".to_owned(), lin_rmse);
            scalars.insert("ang_vel_rmse".to_owned(), ang_rmse);
        }
        scalars.insert("eval_s".to_owned(), self.eval_s);
        for (k, &v) in &self.summary.metrics {
            scalars.insert(k.clone(), v);
        }

        let vel_suffix = if self.has_vel {
            format!(" v_rmse={lin_rmse:.3} w_rmse={ang_rmse:.3}")
        } else {
            String::new()
        };
        let summary = format!(
            "surv={survived}/{n} ({:.1}%) steps={mean_steps:.0} ret={:.2} rew={:+.4}{vel_suffix}",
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

/// Runs one deterministic command-grid evaluation on an already-constructed `eval_env`
/// (`auto_reset == false`, `num_envs == grid.len()`).
pub fn run_locomotion_grid_eval(
    env: &mut ManagerBasedRlEnv<Arc<ForestEngine>>,
    learner: &Learner,
    grid: &[(&'static str, [f32; 3])],
) -> RlResult<LocomotionEvalOutcome> {
    let started = Instant::now();
    let n = grid.len();
    if env.num_envs() != n {
        return Err(RlError::ShapeMismatch {
            context: "locomotion eval env.num_envs()",
            expected: n.to_string(),
            actual: env.num_envs().to_string(),
        });
    }
    let device = env.device().clone();
    let has_vel = env
        .commands()
        .first_of_type::<UniformVelocityCommand>()
        .is_some();
    if let TerrainCfg::Generator(gen_cfg) = &env.env_cfg().terrain
        && gen_cfg.curriculum
        && gen_cfg.num_rows > 1
    {
        env.set_terrain_level_all(gen_cfg.num_rows - 1);
    }
    let init_obs = if has_vel {
        let flat: Vec<f32> = grid.iter().flat_map(|(_, c)| *c).collect();
        let cmd_tensor = Tensor::from_data(TensorData::new(flat, [n, 3]), &device);
        env.reset_with_velocity_commands(cmd_tensor, None)?
    } else {
        env.reset(None)?
    };
    let mut hidden = init_hidden_opt(learner, n, &device)?;
    let horizon = env.env_cfg().sim.resolved_eval_horizon();
    let mut lin_sq_sum = vec![0.0f64; n];
    let mut ang_sq_sum = vec![0.0f64; n];
    let collector = BpttRolloutCollector::new(horizon)?;
    let summary = collector.eval_from_obs_with_hook(
        env,
        init_obs,
        |obs| eval_act_step(learner, obs, &mut hidden),
        |env_ref, live| {
            let (v_xy, wz) = base_velocity_2d(env_ref.state());
            let vel = Tensor::cat(vec![v_xy, wz.unsqueeze_dim::<2>(1)], 1)
                .try_into_data()?
                .try_into_vec::<f32>()?;
            if vel.len() != n * 3 {
                return Err(RlError::Invalid(format!(
                    "velocity eval readback length mismatch for {n} envs"
                )));
            }
            for i in 0..n {
                if !live[i] {
                    continue;
                }
                let cmd = grid[i].1;
                let dx = f64::from(vel[3 * i] - cmd[0]);
                let dy = f64::from(vel[3 * i + 1] - cmd[1]);
                let dw = f64::from(vel[3 * i + 2] - cmd[2]);
                lin_sq_sum[i] += dx * dx + dy * dy;
                ang_sq_sum[i] += dw * dw;
            }
            Ok(())
        },
    )?;
    let eval_s = started.elapsed().as_secs_f64();
    Ok(LocomotionEvalOutcome {
        has_vel,
        horizon,
        eval_s,
        summary,
        lin_sq_sum,
        ang_sq_sum,
    })
}

/// [`TrainingHooks`] implementation for locomotion / velocity / stairs / jump / stand-up tasks,
/// running deterministic command-grid evaluation on a temporary environment that drops immediately
/// after returning [`EvalReport`].
#[derive(Clone, Default)]
pub struct LocomotionEvalHooks {
    custom: CustomTerms,
}

impl LocomotionEvalHooks {
    #[must_use]
    pub fn new(custom: CustomTerms) -> Self {
        Self { custom }
    }
}

impl TrainingHooks<ManagerBasedRlEnv<Arc<ForestEngine>>> for LocomotionEvalHooks {
    fn on_periodic_eval(
        &mut self,
        train_env: &mut ManagerBasedRlEnv<Arc<ForestEngine>>,
        learner: &Learner,
    ) -> RlResult<Option<EvalReport>> {
        surprise_rl::signal::check_interrupted()?;
        let eval_cfg = train_env.env_cfg().clone().into_play();
        let grid = eval_command_grid(&eval_cfg);
        let mut eval_env = ManagerBasedRlEnv::with_options(
            train_env.backend().clone(),
            train_env.model().clone(),
            eval_cfg,
            grid.len(),
            Mode::Eval,
            1,
            train_env.device(),
            EnvBuildOptions {
                forest: Some(train_env.backend().clone()),
                custom: self.custom.clone(),
                ..EnvBuildOptions::default()
            },
        )?
        .with_auto_reset(false)
        .with_skip_critic_obs(true);
        let outcome = run_locomotion_grid_eval(&mut eval_env, learner, &grid)?;
        Ok(Some(outcome.into_eval_report()))
    }
}
