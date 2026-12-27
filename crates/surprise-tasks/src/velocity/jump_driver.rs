use crate::driver::{EvalContext, RecordContext, TaskDriver, TrainContext, TrainSession};
use crate::velocity::driver::{
    VelocityRecordHook, VelocityRecordSequence, expand_rough_columns, parse_velocity_clip,
    record_velocity_sequences, run_velocity_eval_report,
};
use crate::velocity::hooks::{LocomotionEvalHooks, eval_command_grid};
use crate::{Error, Result};
use burn::tensor::{Bool, Device, Tensor, TensorData};
use serde_json::json;
use std::sync::Arc;
use surprise_engine::ForestEngine;
use surprise_kernel::random::Key;
use surprise_lab::assets::Model;
use surprise_lab::envs::mdp::commands::JumpCommand;
use surprise_lab::envs::{EnvBuildOptions, ManagerBasedRlEnv, Mode, PhysicsBackend, VecEnv};
use surprise_lab::managers::TerrainSampler;
use surprise_lab::runtime::SharedRuntime;
use surprise_lab::utils::geometry::{Kinematics, part, rotate};
use surprise_rl::collector::{eval_act_step, init_hidden_opt};
use surprise_rl::io::put_json;

#[derive(Clone, Debug)]
pub struct JumpScenario {
    pub name: &'static str,
    pub command: [f32; 3],
    pub trigger_step: usize,
    pub target_height: f32,
    pub total_horizon: usize,
}

#[derive(Clone, Debug)]
pub struct JumpEvalCfg {
    pub scenarios: Vec<JumpScenario>,
}

impl JumpEvalCfg {
    #[must_use]
    pub fn serialleg_default() -> Self {
        Self {
            scenarios: vec![
                JumpScenario {
                    name: "stand_jump_025",
                    command: [0.0, 0.0, 0.0],
                    trigger_step: 25,
                    target_height: 0.25,
                    total_horizon: 120,
                },
                JumpScenario {
                    name: "stand_jump_038",
                    command: [0.0, 0.0, 0.0],
                    trigger_step: 25,
                    target_height: 0.38,
                    total_horizon: 120,
                },
                JumpScenario {
                    name: "run_jump_032",
                    command: [0.70, 0.0, 0.0],
                    trigger_step: 40,
                    target_height: 0.32,
                    total_horizon: 140,
                },
                JumpScenario {
                    name: "back_jump_025",
                    command: [-0.50, 0.0, 0.0],
                    trigger_step: 40,
                    target_height: 0.25,
                    total_horizon: 140,
                },
            ],
        }
    }
}

#[derive(Clone, Debug)]
pub struct JumpDriver {
    pub eval: JumpEvalCfg,
}

impl JumpDriver {
    #[must_use]
    pub fn serialleg_default() -> Self {
        Self {
            eval: JumpEvalCfg::serialleg_default(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct JumpRecordStep {
    command: [f32; 3],
    trigger_height: Option<f32>,
}

struct JumpRecordHook {
    triggers: Vec<Option<f32>>,
    recorded_jumps: Vec<[f32; 3]>,
}

impl JumpRecordHook {
    fn from_steps(
        name: String,
        tile_override: Option<usize>,
        steps: &[JumpRecordStep],
    ) -> (VelocityRecordSequence, Self) {
        let commands = steps.iter().map(|s| s.command).collect();
        let triggers = steps.iter().map(|s| s.trigger_height).collect();
        (
            VelocityRecordSequence {
                name,
                commands,
                tile_override,
            },
            Self {
                triggers,
                recorded_jumps: Vec::with_capacity(steps.len() + 1),
            },
        )
    }

    fn without_triggers(horizon: usize) -> Self {
        Self {
            triggers: Vec::new(),
            recorded_jumps: Vec::with_capacity(horizon + 1),
        }
    }
}

impl VelocityRecordHook for JumpRecordHook {
    fn extra_frame_width(&self) -> usize {
        3
    }

    fn initial_extra(
        &self,
        env: &ManagerBasedRlEnv<Arc<ForestEngine>>,
    ) -> Result<Option<Tensor<2>>> {
        let (_, jump) = env
            .commands()
            .first_of_type::<JumpCommand>()
            .ok_or_else(|| Error::Invalid("missing JumpCommand in jump environment".into()))?;
        Ok(Some(jump.jump_state().clone()))
    }

    fn on_step_before_act(
        &mut self,
        step: usize,
        env: &mut ManagerBasedRlEnv<Arc<ForestEngine>>,
    ) -> Result<bool> {
        if let Some(target_h) = self.triggers.get(step).copied().flatten() {
            trigger_jump(env, target_h)?;
            return Ok(true);
        }
        Ok(false)
    }

    fn step_extra(&self, env: &ManagerBasedRlEnv<Arc<ForestEngine>>) -> Result<Option<Tensor<2>>> {
        self.initial_extra(env)
    }

    fn push_extra(&mut self, extra: &[f32]) -> Result<()> {
        let row: [f32; 3] = extra.try_into()?;
        self.recorded_jumps.push(row);
        Ok(())
    }

    fn attach_json(&self, payload: &mut serde_json::Value) {
        payload["jump_state"] = json!(self.recorded_jumps);
    }
}

fn trigger_jump<B: PhysicsBackend>(env: &mut ManagerBasedRlEnv<B>, target_h: f32) -> Result<()> {
    let n = env.num_envs();
    let device = env.device().clone();
    let (_, jump) = env
        .commands_mut()
        .first_of_type_mut::<JumpCommand>()
        .ok_or_else(|| Error::Invalid("missing JumpCommand in jump environment".into()))?;
    let active = Tensor::<1, Bool>::from_data(TensorData::new(vec![true; n], [n]), &device);
    let target = Tensor::<1>::from_data(TensorData::new(vec![target_h; n], [n]), &device);
    jump.set_trigger(active, target)?;
    Ok(())
}

fn root_height_above_ground(qpos: &Tensor<2>, terrain: Option<&TerrainSampler>) -> Tensor<1> {
    let z = part(qpos, 2, 1);
    match terrain {
        Some(t) => (z - t.root_ground_z(qpos)).squeeze_dim::<1>(1),
        None => z.squeeze_dim::<1>(1),
    }
}

fn compute_min_foot_clearance(
    qpos: &Tensor<2>,
    model: &Model,
    terrain: Option<&TerrainSampler>,
    device: &Device,
) -> Option<Tensor<1>> {
    if model.feet().is_empty() {
        return None;
    }
    let ground_z = terrain.map(|t| t.root_ground_z(qpos).squeeze_dim::<1>(1));
    let mut min_z: Option<Tensor<1>> = None;
    for foot in model.feet() {
        let mid = [
            (0.5 * (foot.points[0][0] + foot.points[1][0])) as f32,
            (0.5 * (foot.points[0][1] + foot.points[1][1])) as f32,
            (0.5 * (foot.points[0][2] + foot.points[1][2])) as f32,
        ];
        let chain = Kinematics::chain(model, foot.body, device);
        let mid_t = Tensor::from_data(TensorData::new(mid.to_vec(), [1, 3]), device);
        let (pos, q) = Kinematics::eval_chain(qpos, &chain);
        let world_pt = pos + rotate(&q, &mid_t);
        let mut clear = part(&world_pt, 2, 1).squeeze_dim::<1>(1) - foot.radius;
        if let Some(gz) = &ground_z {
            clear = clear - gz.clone();
        }
        min_z = Some(match min_z {
            Some(prev) => prev.min_pair(clear),
            None => clear,
        });
    }
    min_z
}

fn jump_showcase_steps() -> Vec<JumpRecordStep> {
    let mut steps = Vec::with_capacity(695);
    steps.extend(std::iter::repeat_n(
        JumpRecordStep {
            command: [0.0, 0.0, 0.0],
            trigger_height: None,
        },
        325,
    ));
    steps.extend(std::iter::repeat_n(
        JumpRecordStep {
            command: [0.75, 0.0, 0.0],
            trigger_height: None,
        },
        160,
    ));
    steps.extend(std::iter::repeat_n(
        JumpRecordStep {
            command: [0.0, 0.0, 0.0],
            trigger_height: None,
        },
        210,
    ));
    for (idx, h) in [(75, 0.25), (200, 0.38), (400, 0.32), (550, 0.30)] {
        if let Some(slot) = steps.get_mut(idx) {
            slot.trigger_height = Some(h);
        }
    }
    steps
}

impl TaskDriver for JumpDriver {
    fn name(&self) -> &'static str {
        "jump"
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
        for scenario in &self.eval.scenarios {
            if scenario.total_horizon == 0 {
                return Err(Error::Invalid(format!(
                    "jump scenario `{}` must have total_horizon > 0",
                    scenario.name
                )));
            }
            if scenario.trigger_step >= scenario.total_horizon {
                return Err(Error::Invalid(format!(
                    "jump scenario `{}` trigger_step ({}) must be < total_horizon ({})",
                    scenario.name, scenario.trigger_step, scenario.total_horizon
                )));
            }
            if !scenario.target_height.is_finite() {
                return Err(Error::Invalid(format!(
                    "jump scenario `{}` target_height must be finite, got {}",
                    scenario.name, scenario.target_height
                )));
            }
        }

        let mut bundle =
            run_velocity_eval_report(ctx.checkpoint, ctx.runner_cfg, ctx.custom.clone(), shared)?;
        let device = bundle.env.device().clone();
        let (_, jump_cmd) = bundle
            .env
            .commands()
            .first_of_type::<JumpCommand>()
            .ok_or_else(|| Error::Invalid("missing JumpCommand in jump environment".into()))?;
        let dur = usize::try_from(jump_cmd.cfg().active_steps)?;
        let nominal_z = bundle.env.nominal_z();
        let terrain_sampler = bundle
            .env
            .generated_terrain()
            .map(|t| TerrainSampler::from_generated(t, &device))
            .transpose()?;

        let mut j_env = ManagerBasedRlEnv::with_options(
            bundle.env.backend().clone(),
            bundle.env.model().clone(),
            bundle.env.env_cfg().clone(),
            1,
            Mode::Eval,
            7,
            &device,
            EnvBuildOptions {
                custom: ctx.custom,
                ..EnvBuildOptions::default()
            },
        )?
        .with_auto_reset(false);
        j_env.set_skip_critic_obs(true);

        let mut results = Vec::with_capacity(self.eval.scenarios.len());
        for scenario in &self.eval.scenarios {
            let active_end = scenario.trigger_step.saturating_add(dur);
            let crouch_end = scenario.trigger_step.saturating_add(dur * 2 / 5);
            let post_land_start = active_end.saturating_add(15);

            let cmd_t =
                Tensor::from_data(TensorData::new(scenario.command.to_vec(), [1, 3]), &device);
            let mut j_obs = j_env.reset_with_velocity_commands(cmd_t, None)?;
            let mut j_hidden = init_hidden_opt(&bundle.learner, 1, &device)?;
            let mut min_crouch_z = f64::INFINITY;
            let mut peak_z = f64::NEG_INFINITY;
            let mut max_foot_clear = f64::NEG_INFINITY;
            let mut airborne_steps = 0usize;
            let mut post_z_sum = 0.0f64;
            let mut post_z_cnt = 0usize;
            let mut did_fall = false;

            for step in 0..scenario.total_horizon {
                if step == scenario.trigger_step {
                    trigger_jump(&mut j_env, scenario.target_height)?;
                    j_obs = j_env.refresh_current_obs(Key::seed(u64::try_from(step)?))?;
                }
                let act = eval_act_step(&bundle.learner, &j_obs, &mut j_hidden)?;
                let out = j_env.step(&act)?;
                let rel_z = root_height_above_ground(&j_env.state().qpos, terrain_sampler.as_ref());
                let clear_opt = if step >= scenario.trigger_step && step < active_end {
                    compute_min_foot_clearance(
                        &j_env.state().qpos,
                        j_env.model(),
                        terrain_sampler.as_ref(),
                        &device,
                    )
                } else {
                    None
                };
                let mut parts = vec![rel_z, out.terminated.float()];
                let has_clear = if let Some(clear_t) = clear_opt {
                    parts.push(clear_t);
                    true
                } else {
                    false
                };
                let expected_len = if has_clear { 3 } else { 2 };
                let packed = Tensor::cat(parts, 0)
                    .try_into_data()?
                    .try_into_vec::<f32>()?;
                if packed.len() != expected_len {
                    return Err(Error::Invalid(format!(
                        "jump eval step readback length mismatch: expected {expected_len}, got {}",
                        packed.len()
                    )));
                }
                let z = f64::from(packed[0]);
                if step >= scenario.trigger_step && step < crouch_end {
                    min_crouch_z = min_crouch_z.min(z);
                }
                if step >= scenario.trigger_step && step < active_end {
                    peak_z = peak_z.max(z);
                    if has_clear {
                        let c = f64::from(packed[2]);
                        max_foot_clear = max_foot_clear.max(c);
                        if c > 0.015 {
                            airborne_steps += 1;
                        }
                    }
                }
                if step >= post_land_start {
                    post_z_sum += z;
                    post_z_cnt += 1;
                }
                if packed[1] > 0.5 {
                    did_fall = true;
                    break;
                }
                j_obs = out.obs;
            }

            let target_z = nominal_z + f64::from(scenario.target_height);
            results.push(json!({
                "name": scenario.name,
                "command": scenario.command,
                "target_height": scenario.target_height,
                "target_z": target_z,
                "pre_crouch_min_z": if min_crouch_z.is_finite() { min_crouch_z } else { 0.0 },
                "peak_z": if peak_z.is_finite() { peak_z } else { 0.0 },
                "max_foot_clearance_m": if max_foot_clear.is_finite() { max_foot_clear } else { 0.0 },
                "airborne_steps": airborne_steps,
                "apex_z_err": if peak_z.is_finite() { (peak_z - target_z).abs() } else { target_z },
                "post_land_z": if post_z_cnt > 0 { post_z_sum / post_z_cnt as f64 } else { 0.0 },
                "fell": did_fall,
            }));
        }

        bundle.report["jump_eval"] = json!(results);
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
            if raw.eq_ignore_ascii_case("jump_showcase") {
                let steps = jump_showcase_steps();
                sequences.push(JumpRecordHook::from_steps(
                    "jump_showcase".into(),
                    None,
                    &steps,
                ));
            } else if raw.eq_ignore_ascii_case("rough_jump_all") {
                let steps = jump_showcase_steps();
                let commands = steps.iter().map(|s| s.command).collect();
                for col_seq in expand_rough_columns(&shared.env_cfg.terrain, commands) {
                    sequences.push(JumpRecordHook::from_steps(
                        col_seq.name,
                        col_seq.tile_override,
                        &steps,
                    ));
                }
            } else if let Some(parsed) = parse_velocity_clip(raw, &shared.env_cfg, &grid)? {
                sequences.extend(parsed.into_iter().map(|seq| {
                    let hook = JumpRecordHook::without_triggers(seq.commands.len());
                    (seq, hook)
                }));
            } else {
                let available: Vec<&str> = [
                    "showcase",
                    "jump_showcase",
                    "rough_all",
                    "rough_jump_all",
                    "fwd_climb",
                ]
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
