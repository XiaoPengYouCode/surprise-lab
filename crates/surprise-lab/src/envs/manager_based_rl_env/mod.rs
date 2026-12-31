//! Isaac Lab-aligned [`crate::envs::VecEnv`] and [`crate::envs::DiffVecEnv`] runtime environment.
//!
//! [`ManagerBasedRlEnv`] is the single unified runtime for all manager-based RL environments
//! (locomotion, jump, stand-up, RMA, motion tracking, and custom user tasks). It directly
//! composes all nine peer managers ([`CommandManager`], [`ActionManager`], [`ObsManager`],
//! [`InteractiveScene`], [`EventManager`], [`RewardManager`], [`TerminationManager`],
//! [`CurriculumManager`], [`MetricsManager`]), per-group [`ObsHistory`] ring buffers,
//! optional [`BaseController`] residual policies, per-world [`PhysicsDrBatch`], and a
//! pluggable [`PhysicsBackend`] supporting exact multi-step BPTT.

mod backend;
mod diff;
mod reset;
mod step;
#[cfg(test)]
mod tests;

pub use backend::{Domain, Physics, PhysicsBackend, PhysicsDr, StepResult};
pub use diff::{ManagerBasedCotangent, ManagerBasedRlEnvTape};

use crate::assets::model::Model;
use crate::envs::env_state::EnvState;
use crate::envs::env_view::{
    ClearanceTarget, EnvView, KinematicsLeaves, compile_clearance_targets,
};
use crate::envs::manager_based_rl_env_cfg::{EventMode, ManagerBasedRlEnvCfg};
use crate::envs::mdp::commands::UniformVelocityCommand;
use crate::envs::vec_env::{
    ActionSpec, CurriculumSnapshot, Mode, ObsBatch, ObsGroupsSpec, StepOutput, VecEnv,
};
use crate::error::{Error, Result};
use crate::managers::action_manager::{ActionManager, ActionState, BaseController};
use crate::managers::command_manager::CommandManager;
use crate::managers::curriculum_cfg::CurriculumState;
use crate::managers::curriculum_manager::CurriculumManager;
use crate::managers::custom_terms::{CustomEventEntry, CustomTerms};
use crate::managers::event_manager::EventManager;
use crate::managers::metrics_manager::{DeferredMetrics, MetricsManager};
use crate::managers::observation_manager::{ObsHistory, ObsManager};
use crate::managers::reward_manager::{CompiledRewardTerm, RewardManager};
use crate::managers::term_registry::{self, CompileContext, SensorUsage};
use crate::managers::termination_manager::{CompiledTerminationTerm, TerminationManager};
use crate::scene::{InteractiveScene, SceneData, SceneEntitiesState, SceneState};
use crate::terrains::{GeneratedTerrain, TerrainCfg, TerrainSampler};
use crate::utils::geometry::Kinematics;
use crate::utils::randomization::PhysicsDrBatch;
use burn::tensor::{Bool, Device, Tensor, TensorData};
use diff::{LastReset, PrevSceneStep, StepProvenance};
use reset::{ResetPool, TerrainProgress};
use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;
use surprise_kernel::random::Key;

/// Episode termination reset behavior during [`VecEnv::step`] and
/// [`crate::envs::DiffVecEnv::step_diff`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResetPolicy {
    /// Automatically reset completed worlds at the end of each step (training default).
    #[default]
    Auto,
    /// Leave completed worlds un-reset until explicitly reset and mask dead worlds out of
    /// drained metrics (evaluation and trajectory recording).
    Manual,
}

/// Whether reward terms are evaluated during forward steps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RewardEval {
    /// Evaluate all configured reward terms (required for differentiable
    /// [`crate::envs::DiffVecEnv::step_diff`]).
    #[default]
    Enabled,
    /// Skip reward evaluation and return zeros (lean survival/termination probes; rejected by
    /// [`crate::envs::DiffVecEnv::step_diff`] to prevent forward/VJP gradient mismatch).
    Skipped,
}

/// Optional runtime extensions, execution policy, and user hooks passed to
/// [`ManagerBasedRlEnv::with_options`].
#[derive(Default)]
pub struct EnvBuildOptions {
    /// Open extension bag forwarded to [`CompileContext::extras`] so downstream task plugins
    /// can inject domain-specific runtime resources.
    pub extras: BTreeMap<String, Arc<dyn Any + Send + Sync>>,
    /// User-supplied differentiable observation, reward, termination, and event closures.
    pub custom: CustomTerms,
    /// Optional frozen/residual base controller supplying dynamic per-step PD setpoints.
    pub base_controller: Option<Box<dyn BaseController>>,
    /// Whether completed worlds auto-reset on step or remain frozen until explicit reset.
    pub reset_policy: ResetPolicy,
    /// Optional observation group name omitted during resets and steps (e.g., `"critic"` during
    /// evaluation or rollout recording).
    pub skip_obs_group: Option<String>,
    /// Whether reward terms are evaluated during forward steps.
    pub reward_eval: RewardEval,
}

impl EnvBuildOptions {
    /// Configures standard evaluation / trajectory-recording defaults: manual resets and skipping
    /// the `"critic"` observation group.
    #[must_use]
    pub fn for_eval(mut self) -> Self {
        self.reset_policy = ResetPolicy::Manual;
        self.skip_obs_group = Some("critic".to_owned());
        self
    }

    /// Sets [`Self::reset_policy`].
    #[must_use]
    pub fn with_reset_policy(mut self, policy: ResetPolicy) -> Self {
        self.reset_policy = policy;
        self
    }

    /// Sets [`Self::skip_obs_group`].
    #[must_use]
    pub fn with_skip_obs_group(mut self, group: impl Into<String>) -> Self {
        self.skip_obs_group = Some(group.into());
        self
    }

    /// Sets [`Self::reward_eval`].
    #[must_use]
    pub fn with_reward_eval(mut self, reward_eval: RewardEval) -> Self {
        self.reward_eval = reward_eval;
        self
    }
}

fn sanitize(t: Tensor<1>) -> Tensor<1> {
    let invalid = t.clone().is_finite().bool_not();
    t.mask_fill(invalid, 0.0)
}

/// Domain-separation child indices ("salts") for deterministic stateless PRNG derivation
/// (`surprise_kernel::random::Key::child`).
///
/// Forward and VJP paths MUST share the exact same salt for any stochastic stage
/// (`STEP_SENSORS`, `STEP_OBS`) so reverse-mode differentiation aligns with forward noise.
mod rng_salts {
    // Top-level epoch streams derived from `env.seed`:
    pub const EPOCH_RESET: u32 = 1000;
    pub const EPOCH_STEP: u32 = 2000;

    // Sub-streams derived from `reset_key` (`initialize_or_reset_all` / `apply_masked_reset`):
    pub const RESET_STATE: u32 = 0;
    pub const RESET_ACTION: u32 = 1;
    pub const RESET_SENSORS: u32 = 2;
    pub const RESET_PHYSICS_DR: u32 = 3;
    pub const RESET_OBS: u32 = 4;
    pub const RESET_CUSTOM_STARTUP: u32 = 5;
    pub const RESET_CUSTOM: u32 = 6;
    pub const RESET_COMMANDS: u32 = 7;

    // Sub-streams derived from `pool_key` (`prepare_reset_pool`):
    pub const POOL_STATE: u32 = 1;
    pub const POOL_ACTION: u32 = 2;
    pub const POOL_SENSORS: u32 = 3;
    pub const POOL_PHYSICS_DR: u32 = 4;
    pub const POOL_OBS: u32 = 5;
    pub const POOL_COMMANDS: u32 = 7;

    // Sub-streams derived from `step_key` (`finish_step` / `step_vjp`):
    pub const STEP_SENSORS: u32 = 0;
    pub const STEP_COMMANDS: u32 = 1;
    pub const STEP_INTERVAL_PUSH: u32 = 2;
    pub const STEP_AUTO_RESET: u32 = 3;
    pub const STEP_OBS: u32 = 4;
    pub const STEP_CUSTOM_INTERVAL: u32 = 5;

    // Sub-streams inside `apply_custom_interval_events`:
    pub const CUSTOM_INTERVAL_FIRE: u32 = 109;
    pub const CUSTOM_INTERVAL_BODY: u32 = 113;
}

fn epoch_key(seed: u64, salt: u32, counter: u64) -> Key {
    Key::seed(seed)
        .child(salt)
        .child((counter >> 32) as u32)
        .child(counter as u32)
}

fn bool_vec(mask: &Tensor<1, Bool>) -> Result<Vec<bool>> {
    Ok(mask.clone().try_into_data()?.try_into_vec_as::<bool>()?)
}

fn param_row(values: &[f64], device: &Device) -> Tensor<2> {
    let data: Vec<f32> = values.iter().map(|&v| v as f32).collect();
    Tensor::from_data(TensorData::new(data, [1, values.len()]), device)
}

fn splice_tensor_2(mask: &Tensor<1, Bool>, fresh: &Tensor<2>, current: Tensor<2>) -> Tensor<2> {
    if let Some(fast) = surprise_kernel::history::splice_rows_2d_metal(mask, fresh, &current) {
        return fast;
    }
    let m = mask.clone().unsqueeze_dim::<2>(1).expand(current.dims());
    current.mask_where(m, fresh.clone())
}

fn fk_to_leaves(fk: &surprise_engine::Kinematics) -> KinematicsLeaves {
    KinematicsLeaves {
        xpos: fk.xpos.clone(),
        xquat: fk.xquat.clone(),
        cvel: fk.cvel.clone(),
        subtree_com: fk.subtree_com.clone(),
    }
}

fn to_engine_dr(dr: Option<&PhysicsDrBatch>) -> Option<PhysicsDr> {
    dr.map(|b| PhysicsDr {
        params: b.params.clone(),
    })
}

fn max_episode_steps_from_cfg(cfg: &ManagerBasedRlEnvCfg) -> u32 {
    cfg.terminations
        .terms
        .iter()
        .find_map(|entry| {
            entry
                .params
                .get("max_steps")
                .and_then(|v| v.as_u64())
                .and_then(|n| u32::try_from(n).ok())
        })
        .unwrap_or(cfg.sim.episode_max_steps)
}

/// Unified Isaac Lab-aligned manager-based vectorized RL environment implementing [`VecEnv`]
/// and [`crate::envs::DiffVecEnv`].
///
/// Directly composes the [`InteractiveScene`] with all MDP managers (`commands`, `actions`, `obs`,
/// `events`, `rewards`, `terminations`, `curriculum`, `metrics`) alongside batched simulation,
/// action, scene, observation-history, and domain-randomization state.
pub struct ManagerBasedRlEnv<B: PhysicsBackend> {
    backend: B,
    model: Model,
    env_cfg: ManagerBasedRlEnvCfg,
    device: Device,
    mode: Mode,
    num_envs: usize,
    seed: u64,
    step_count: u64,
    reset_epoch: u64,
    reset_policy: ResetPolicy,
    skip_obs_group: Option<String>,
    reward_eval: RewardEval,
    nominal_z: f64,
    nominal_qpos: Tensor<2>,
    soft_lo: Tensor<2>,
    soft_hi: Tensor<2>,
    max_episode_steps: u32,
    action_spec: ActionSpec,
    kin: Kinematics,
    clearance_targets: Vec<ClearanceTarget>,
    needs_kinematics: bool,
    // The 9 peer managers:
    commands: CommandManager,
    actions: ActionManager,
    base_controller: Option<Box<dyn BaseController>>,
    obs: ObsManager,
    histories: BTreeMap<String, ObsHistory>,
    scene: InteractiveScene,
    events: EventManager,
    custom_events: Vec<CustomEventEntry>,
    rewards: RewardManager,
    terminations: TerminationManager,
    curriculum: CurriculumManager,
    metrics: MetricsManager,
    deferred_metrics: DeferredMetrics,
    // Runtime state & caches:
    state: EnvState,
    action_state: ActionState,
    scene_state: SceneState,
    dr: Option<PhysicsDrBatch>,
    active_mask: Option<Tensor<1, Bool>>,
    terrain_progress: Option<TerrainProgress>,
    reset_pool: Option<ResetPool>,
    provenance: StepProvenance,
}

impl<B: PhysicsBackend> ManagerBasedRlEnv<B> {
    /// Builds a [`ManagerBasedRlEnv`] with default [`EnvBuildOptions`].
    pub fn new(
        backend: B,
        model: Model,
        env_cfg: ManagerBasedRlEnvCfg,
        num_envs: usize,
        mode: Mode,
        seed: u64,
        device: &Device,
    ) -> Result<Self> {
        Self::with_options(
            backend,
            model,
            env_cfg,
            num_envs,
            mode,
            seed,
            device,
            EnvBuildOptions::default(),
        )
    }

    /// Builds a [`ManagerBasedRlEnv`] with explicit [`EnvBuildOptions`] (custom closures,
    /// plugin `extras`, and optional [`BaseController`]).
    #[allow(clippy::too_many_arguments)]
    pub fn with_options(
        backend: B,
        model: Model,
        env_cfg: ManagerBasedRlEnvCfg,
        num_envs: usize,
        mode: Mode,
        seed: u64,
        device: &Device,
        options: EnvBuildOptions,
    ) -> Result<Self> {
        if num_envs == 0 {
            return Err(Error::InvalidConfig {
                field: "num_envs",
                reason: "ManagerBasedRlEnv requires num_envs >= 1".into(),
            });
        }
        env_cfg.validate()?;
        if env_cfg.scene.articulations.len() != 1 {
            return Err(Error::InvalidConfig {
                field: "scene",
                reason: "multi-articulation simulation is not yet supported; scene must declare exactly 1 articulation".into(),
            });
        }
        let active_entity_name = env_cfg
            .scene
            .primary_articulation()
            .map_or("robot", |a| a.name.as_str());

        for entry in &options.custom.events {
            if entry.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "custom_event.name",
                    reason: "custom event name must be non-empty".into(),
                });
            }
            if let EventMode::Interval { prob_per_step } = entry.mode
                && (!prob_per_step.is_finite() || prob_per_step <= 0.0 || prob_per_step > 1.0)
            {
                return Err(Error::InvalidConfig {
                    field: "custom_event.mode.prob_per_step",
                    reason: format!("expected value in (0, 1], got {prob_per_step}"),
                });
            }
        }

        let generated_terrain = env_cfg.scene.terrain.generate()?;
        let terrain = generated_terrain
            .as_ref()
            .map(|t| TerrainSampler::from_generated(t, device))
            .transpose()?;
        let (terrain_rows, terrain_cols) = match &env_cfg.scene.terrain {
            TerrainCfg::Generator(g) => (g.num_rows, g.num_cols),
            _ => (1, 1),
        };

        // Compile all 9 peer managers in Isaac Lab order:
        // 1. Actions
        let actions = ActionManager::compile_for_entity(
            &env_cfg.actions,
            &model,
            active_entity_name,
            device,
        )?;
        // 2. InteractiveScene (terrain, render context, sensors)
        let mut scene = InteractiveScene::compile(
            &env_cfg.scene,
            &model,
            terrain,
            generated_terrain,
            env_cfg.sim.control_dt,
            device,
        )?;
        // 3. Events
        let events = EventManager::compile(&env_cfg.events)?;
        // 4. Curriculum
        let curriculum =
            CurriculumManager::new(&env_cfg.curriculum, num_envs, terrain_rows, terrain_cols)?;
        // 5. Metrics
        let metrics = MetricsManager::new(&env_cfg.metrics)?;

        let sensor_usage = SensorUsage::new();
        let has_opaque_consumers = !options.custom.obs.is_empty()
            || !options.custom.rewards.is_empty()
            || !options.custom.terminations.is_empty()
            || !options.custom.events.is_empty()
            || options.base_controller.is_some();

        // 6. Commands
        let mut commands = CommandManager::new();
        for entry in &env_cfg.commands.terms {
            let cmd_ctx = CompileContext {
                model: &model,
                device,
                active_entity_name,
                actions: &actions,
                scene: &scene,
                terrain: scene.terrain(),
                commands: &commands,
                dt: env_cfg.sim.control_dt,
                extras: &options.extras,
                sensor_usage: Some(&sensor_usage),
            };
            let compiled =
                term_registry::compile_command_term(&cmd_ctx, &entry.func, &entry.params)?;
            commands.insert(entry.name.clone(), compiled);
        }

        // Shared compile context for observations, rewards, and terminations.
        let ctx = CompileContext {
            model: &model,
            device,
            active_entity_name,
            actions: &actions,
            scene: &scene,
            terrain: scene.terrain(),
            commands: &commands,
            dt: env_cfg.sim.control_dt,
            extras: &options.extras,
            sensor_usage: Some(&sensor_usage),
        };
        // 7. Observations + custom obs
        let mut obs = ObsManager::compile_with_skip(
            &env_cfg.observations,
            &ctx,
            options.skip_obs_group.as_deref(),
        )?;
        let has_custom_obs = !options.custom.obs.is_empty();
        for entry in options.custom.obs {
            obs.add_custom_term(&entry.group, entry.name, entry.dim, entry.func)?;
        }
        if !has_custom_obs
            && let Some(fused) = term_registry::compile_fused_obs(&ctx, &env_cfg.observations)?
        {
            obs.set_fused_evaluator(fused);
        }
        // 8. Rewards + custom rewards
        let untracked_reward_ctx;
        let reward_ctx = if options.reward_eval == RewardEval::Enabled {
            &ctx
        } else {
            untracked_reward_ctx = ctx.without_sensor_tracking();
            &untracked_reward_ctx
        };
        let mut compiled_rewards =
            Vec::with_capacity(env_cfg.rewards.terms.len() + options.custom.rewards.len());
        let mut any_reward_needs_kin = false;
        for entry in &env_cfg.rewards.terms {
            let (func, scale_by_dt, needs_kin) =
                term_registry::compile_reward_term(reward_ctx, &entry.func, &entry.params)?;
            any_reward_needs_kin |= needs_kin;
            compiled_rewards.push(CompiledRewardTerm {
                name: entry.name.clone(),
                weight: entry.weight,
                scale_by_dt,
                func,
            });
        }
        let mut rewards = RewardManager::new(compiled_rewards)?;
        let has_custom_rewards = !options.custom.rewards.is_empty();
        for entry in options.custom.rewards {
            rewards.add_term(CompiledRewardTerm {
                name: entry.name,
                weight: entry.weight,
                scale_by_dt: entry.scale_by_dt,
                func: entry.func,
            })?;
        }
        if !has_custom_rewards
            && let Some(fused) =
                term_registry::compile_fused_reward(reward_ctx, &env_cfg.rewards.terms)?
        {
            rewards.set_fused_evaluator(fused);
        }
        // 9. Terminations + custom terminations
        let mut compiled_terms = Vec::with_capacity(
            env_cfg.terminations.terms.len() + options.custom.terminations.len(),
        );
        let mut any_term_needs_kin = false;
        for entry in &env_cfg.terminations.terms {
            let (func, needs_kin) =
                term_registry::compile_termination_term(&ctx, &entry.func, &entry.params)?;
            any_term_needs_kin |= needs_kin;
            compiled_terms.push(CompiledTerminationTerm {
                name: entry.name.clone(),
                kind: entry.kind,
                func,
            });
        }
        let mut terminations = TerminationManager::new(compiled_terms)?;
        for entry in options.custom.terminations {
            terminations.add_term(CompiledTerminationTerm {
                name: entry.name,
                kind: entry.kind,
                func: entry.func,
            })?;
        }

        // Metrics contact logging reads the default contact sensor when enabled.
        if metrics.tracks_contact()
            && let Some((name, _)) = scene.resolve_contact(None)
        {
            sensor_usage.record(name);
        }
        // Prune dead sensors that no active command, observation, reward, termination, or metric
        // references. Opaque custom closures / base controllers keep all sensors intact.
        if !has_opaque_consumers {
            let active_sensors = sensor_usage.into_inner();
            scene.retain_sensors(&active_sensors);
        }

        let needs_kinematics = obs.needs_kinematics()
            || (options.reward_eval == RewardEval::Enabled && any_reward_needs_kin)
            || any_term_needs_kin;

        let kin = Kinematics::new(&model, device)?;
        let clearance_targets = compile_clearance_targets(&model, device);
        let nominal_z = model.nominal_standing_z();
        let total_qpos = scene.total_qpos();
        let total_qvel = scene.total_qvel();
        let mut q0 = vec![0.0f32; total_qpos];
        q0[2] = nominal_z as f32;
        q0[3] = 1.0;
        for (dst, &src) in q0[7..model.qpos()].iter_mut().zip(&model.offset) {
            *dst = src as f32;
        }
        for obj in scene.rigid_objects().values() {
            if let Some(s) = obj.slice() {
                let pos = obj.init_pos();
                let quat = obj.init_quat();
                q0[s.qpos_range.start..s.qpos_range.start + 3].copy_from_slice(&pos);
                q0[s.qpos_range.start + 3..s.qpos_range.start + 7].copy_from_slice(&quat);
            }
        }
        let nominal_qpos = Tensor::from_data(TensorData::new(q0, [1, total_qpos]), device);
        let soft_lo = param_row(&model.soft[0], device);
        let soft_hi = param_row(&model.soft[1], device);
        let max_episode_steps = max_episode_steps_from_cfg(&env_cfg);
        let action_spec = actions.action_spec();

        let placeholder_state = EnvState {
            qpos: nominal_qpos.clone().repeat_dim(0, num_envs),
            qvel: Tensor::zeros([num_envs, total_qvel], device),
            warm: Tensor::zeros([num_envs, total_qvel], device),
            previous: Tensor::zeros([num_envs, actions.action_dim()], device),
            prev_previous: Tensor::zeros([num_envs, actions.action_dim()], device),
            friction: Tensor::ones([num_envs], device) * 0.75,
            com: Tensor::zeros([num_envs, 3], device),
            bias: Tensor::zeros([num_envs, model.joints()], device),
            terrain_tiles: vec![0; num_envs],
            steps: Tensor::zeros([num_envs], device),
        };
        let placeholder_action = actions.reset(num_envs, Key::seed(seed))?;
        let placeholder_scene = scene.reset(
            &placeholder_state.qpos,
            &placeholder_state.qvel,
            mode == Mode::Train,
            Key::seed(seed),
        )?;

        let terrain_progress = env_cfg
            .curriculum
            .has_terrain_levels()
            .then(|| TerrainProgress::new(num_envs, device));

        let mut env = Self {
            backend,
            model,
            env_cfg,
            device: device.clone(),
            mode,
            num_envs,
            seed,
            step_count: 0,
            reset_epoch: 0,
            reset_policy: options.reset_policy,
            skip_obs_group: options.skip_obs_group,
            reward_eval: options.reward_eval,
            nominal_z,
            nominal_qpos,
            soft_lo,
            soft_hi,
            max_episode_steps,
            action_spec,
            kin,
            clearance_targets,
            needs_kinematics,
            commands,
            actions,
            base_controller: options.base_controller,
            obs,
            histories: BTreeMap::new(),
            scene,
            events,
            custom_events: options.custom.events,
            rewards,
            terminations,
            curriculum,
            metrics,
            deferred_metrics: DeferredMetrics::default(),
            state: placeholder_state,
            action_state: placeholder_action,
            scene_state: placeholder_scene,
            dr: None,
            active_mask: None,
            terrain_progress,
            reset_pool: None,
            provenance: StepProvenance::new(seed),
        };

        let init_key = Key::seed(seed);
        let _ = env.initialize_or_reset_all(init_key, true, None, None)?;
        Ok(env)
    }

    // -----------------------------------------------------------------------
    // Public ergonomic accessors & controls
    // -----------------------------------------------------------------------

    #[must_use]
    pub fn backend(&self) -> &B {
        &self.backend
    }

    #[must_use]
    pub fn model(&self) -> &Model {
        &self.model
    }

    #[must_use]
    pub fn env_cfg(&self) -> &ManagerBasedRlEnvCfg {
        &self.env_cfg
    }

    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }

    #[must_use]
    pub fn mode(&self) -> Mode {
        self.mode
    }

    #[must_use]
    pub fn state(&self) -> &EnvState {
        &self.state
    }

    #[must_use]
    pub fn commands(&self) -> &CommandManager {
        &self.commands
    }

    /// Returns mutable access to [`CommandManager`] for task-specific command scheduling
    /// (e.g., motion clip start selection or jump triggers), invalidating any cached reset pool.
    pub fn commands_mut(&mut self) -> &mut CommandManager {
        self.reset_pool = None;
        &mut self.commands
    }

    #[must_use]
    pub fn actions(&self) -> &ActionManager {
        &self.actions
    }

    #[must_use]
    pub fn obs(&self) -> &ObsManager {
        &self.obs
    }

    #[must_use]
    pub fn scene(&self) -> &InteractiveScene {
        &self.scene
    }

    /// Returns per-environment origin coordinates `[N, 3]` from [`InteractiveScene::env_origins`].
    #[must_use]
    pub fn env_origins(&self) -> Tensor<2> {
        self.scene
            .env_origins(self.num_envs, &self.state.terrain_tiles)
    }

    /// Exports a unified Isaac Lab-aligned snapshot of all scene entities (articulations +
    /// dynamic rigid objects).
    pub fn get_scene_state(&self, is_relative: bool) -> Result<SceneEntitiesState> {
        let origins = is_relative.then(|| self.env_origins());
        self.scene.get_state(
            &self.state.qpos,
            &self.state.qvel,
            origins.as_ref(),
            is_relative,
        )
    }

    /// Restores scene entities from a [`SceneEntitiesState`] snapshot for all environments
    /// (`env_ids == None`) or a subset (`env_ids == Some(ids)`), and re-synchronizes sensors.
    pub fn reset_to_scene_state(
        &mut self,
        state: &SceneEntitiesState,
        env_ids: Option<&[usize]>,
        is_relative: bool,
    ) -> Result<()> {
        let origins = is_relative.then(|| self.env_origins());
        let (qpos, qvel) = self.scene.apply_state(
            state,
            self.state.qpos.clone(),
            self.state.qvel.clone(),
            env_ids,
            origins.as_ref(),
            is_relative,
        )?;
        self.state.qpos = qpos;
        self.state.qvel = qvel;
        let zeros_warm = Tensor::zeros([self.num_envs, self.scene.total_qvel()], &self.device);
        self.state.warm = match env_ids {
            None => zeros_warm,
            Some(ids) => {
                let mut mask_vec = vec![false; self.num_envs];
                for &id in ids {
                    mask_vec[id] = true;
                }
                let mask_1d: Tensor<1, Bool> =
                    Tensor::from_data(TensorData::new(mask_vec, [self.num_envs]), &self.device);
                splice_tensor_2(&mask_1d, &zeros_warm, self.state.warm.clone())
            }
        };
        let reset_key = self.next_reset_key().child(rng_salts::RESET_SENSORS);
        let noisy = self.mode == Mode::Train;
        self.scene_state = match env_ids {
            None => self
                .scene
                .reset(&self.state.qpos, &self.state.qvel, noisy, reset_key)?,
            Some(ids) => {
                let mut done_vec = vec![false; self.num_envs];
                for &id in ids {
                    done_vec[id] = true;
                }
                let prev = std::mem::take(&mut self.scene_state);
                self.scene.reset_subset(
                    &self.state.qpos,
                    &self.state.qvel,
                    &done_vec,
                    noisy,
                    reset_key,
                    prev,
                )?
            }
        };
        Ok(())
    }

    #[must_use]
    pub fn events(&self) -> &EventManager {
        &self.events
    }

    #[must_use]
    pub fn rewards(&self) -> &RewardManager {
        &self.rewards
    }

    #[must_use]
    pub fn terminations(&self) -> &TerminationManager {
        &self.terminations
    }

    #[must_use]
    pub fn curriculum(&self) -> &CurriculumManager {
        &self.curriculum
    }

    #[must_use]
    pub fn metrics(&self) -> &MetricsManager {
        &self.metrics
    }

    #[must_use]
    pub fn action_state(&self) -> &ActionState {
        &self.action_state
    }

    #[must_use]
    pub fn scene_state(&self) -> &SceneState {
        &self.scene_state
    }

    #[must_use]
    pub fn dr(&self) -> Option<&PhysicsDrBatch> {
        self.dr.as_ref()
    }

    #[must_use]
    pub fn nominal_z(&self) -> f64 {
        self.nominal_z
    }

    #[must_use]
    pub fn max_episode_steps(&self) -> u32 {
        self.max_episode_steps
    }

    #[must_use]
    pub fn generated_terrain(&self) -> Option<&GeneratedTerrain> {
        self.scene.generated_terrain()
    }

    #[must_use]
    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    #[must_use]
    pub fn action_scales(&self) -> &[f64] {
        self.actions.action_scales()
    }

    #[must_use]
    pub fn action_velocity_flags(&self) -> &[bool] {
        self.actions.action_velocity_flags()
    }

    /// Returns the current batched generalized coordinates `[num_envs, nq]`.
    #[must_use]
    pub fn current_qpos(&self) -> &Tensor<2> {
        &self.state.qpos
    }

    pub fn set_terrain_level_all(&mut self, level: usize) {
        self.curriculum.set_terrain_level_all(level);
        self.reset_pool = None;
    }

    /// Randomizes initial episode ages in `0..max_episode_steps` (matching `rsl_rl`
    /// `OnPolicyRunner`) so parallel worlds do not time out in lockstep during training.
    fn randomize_episode_lengths(&mut self, key: Key) -> Result<()> {
        let max_steps = self.max_episode_steps.max(1);
        let vals: Vec<i32> = key
            .randints(u32::try_from(self.num_envs)?, max_steps)
            .map(i32::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        self.state.steps = Tensor::from_data(TensorData::new(vals, [self.num_envs]), &self.device);
        Ok(())
    }

    /// Overwrites the active velocity commands `[num_envs, 3]` on the first registered
    /// [`UniformVelocityCommand`]. Call [`Self::refresh_current_obs`] if you want
    /// [`VecEnv::current_obs`] to reflect the new command immediately before the next step.
    pub fn set_velocity_commands(&mut self, cmd: Tensor<2>) -> Result<()> {
        let [rows, cols] = cmd.dims();
        if rows != self.num_envs || cols != 3 {
            return Err(Error::ShapeMismatch {
                context: "ManagerBasedRlEnv::set_velocity_commands",
                expected: format!("[{}, 3]", self.num_envs),
                actual: format!("[{rows}, {cols}]"),
            });
        }
        let (_, vel_cmd) = self
            .commands
            .first_of_type_mut::<UniformVelocityCommand>()
            .ok_or_else(|| Error::InvalidConfig {
                field: "commands",
                reason: "no UniformVelocityCommand registered in CommandManager".into(),
            })?;
        vel_cmd.set_commands(cmd)?;
        vel_cmd.sync_reference(&self.state.qpos, None)
    }

    /// Resets all worlds with an explicit `[num_envs, 3]` velocity command tensor and optional
    /// terrain tile spawn override (used by deterministic evaluation and trajectory recording).
    pub fn reset_with_velocity_commands(
        &mut self,
        cmd: Tensor<2>,
        tile_override: Option<usize>,
    ) -> Result<ObsBatch> {
        let [rows, cols] = cmd.dims();
        if rows != self.num_envs || cols != 3 {
            return Err(Error::ShapeMismatch {
                context: "ManagerBasedRlEnv::reset_with_velocity_commands",
                expected: format!("[{}, 3]", self.num_envs),
                actual: format!("[{rows}, {cols}]"),
            });
        }
        let reset_key = self.next_reset_key();
        self.initialize_or_reset_all(reset_key, false, Some(cmd), tile_override)
    }

    /// Re-evaluates all observation groups from the current state/commands/sensors without
    /// advancing physics, replacing the newest frame in each history buffer.
    pub fn refresh_current_obs(&mut self, key: Key) -> Result<ObsBatch> {
        let (frames, fk_full) =
            self.eval_static_obs(&self.state, &self.commands, &self.scene_state.data, key)?;
        for (name, frame) in frames {
            if let Some(hist) = self.histories.get_mut(&name) {
                *hist = hist.replace_latest(frame);
            } else {
                let len = self.obs.group(&name).map_or(1, |g| g.history_len);
                self.histories.insert(name, ObsHistory::reset(frame, len)?);
            }
        }
        self.provenance.last_fk = fk_full;
        self.provenance.last_obs_key = key;
        Ok(self.obs_batch_from_buffers())
    }

    // -----------------------------------------------------------------------

    // Shared internal helpers

    // -----------------------------------------------------------------------

    fn all_active_mask(num_envs: usize, device: &Device) -> Tensor<1, Bool> {
        Tensor::from_data(TensorData::new(vec![true; num_envs], [num_envs]), device)
    }

    fn compute_state_fk(&self, state: &EnvState) -> Result<Option<surprise_engine::Kinematics>> {
        if !self.needs_kinematics {
            return Ok(None);
        }
        let phys = Physics {
            qpos: state.qpos.clone().inner(),
            qvel: state.qvel.clone().inner(),
            warm: state.warm.clone().inner(),
        };
        let domain = Domain {
            friction: state.friction.clone().inner(),
            com: state.com.clone().inner(),
        };
        self.backend.kinematics(&phys, &domain)
    }

    fn next_reset_key(&mut self) -> Key {
        self.reset_epoch = self.reset_epoch.wrapping_add(1);
        epoch_key(self.seed, rng_salts::EPOCH_RESET, self.reset_epoch)
    }

    fn next_step_key(&mut self) -> Key {
        self.step_count = self.step_count.wrapping_add(1);
        epoch_key(self.seed, rng_salts::EPOCH_STEP, self.step_count)
    }

    fn eval_obs_with_fk(
        &self,
        state: &EnvState,
        actions: &Tensor<2>,
        ctrl: &Tensor<2>,
        commands: &CommandManager,
        scene: &SceneData,
        obs_key: Key,
    ) -> Result<(ObsBatch, Option<surprise_engine::Kinematics>)> {
        let fk_full = self.compute_state_fk(state)?;
        let fk_leaves = fk_full.as_ref().map(fk_to_leaves);
        let view = self.make_view(
            state,
            state,
            actions,
            ctrl,
            commands,
            Some(scene),
            obs_key,
            fk_leaves.as_ref(),
            false,
        );
        let frames = self
            .obs
            .compute_filtered(&view, obs_key, self.skip_obs_group.as_deref())?;
        Ok((frames, fk_full))
    }

    fn eval_static_obs(
        &self,
        state: &EnvState,
        commands: &CommandManager,
        scene: &SceneData,
        obs_key: Key,
    ) -> Result<(ObsBatch, Option<surprise_engine::Kinematics>)> {
        let zero_act = Tensor::zeros([self.num_envs, self.actions.action_dim()], &self.device);
        let zero_ctrl = Tensor::zeros([self.num_envs, self.actions.num_actuators()], &self.device);
        self.eval_obs_with_fk(state, &zero_act, &zero_ctrl, commands, scene, obs_key)
    }

    #[allow(clippy::too_many_arguments)]
    fn make_view<'a>(
        &'a self,
        prev: &'a EnvState,
        next: &'a EnvState,
        action: &'a Tensor<2>,
        ctrl: &'a Tensor<2>,
        commands: &'a CommandManager,
        scene: Option<&'a SceneData>,
        obs_key: Key,
        fk_leaves: Option<&'a KinematicsLeaves>,
        is_post_step: bool,
    ) -> EnvView<'a> {
        EnvView::new(
            &self.model,
            &self.device,
            self.mode,
            self.env_cfg.sim.control_dt,
            self.max_episode_steps,
            prev,
            next,
            action,
            ctrl,
            &self.actions,
            commands,
            scene,
            self.scene.terrain(),
            obs_key,
            &self.clearance_targets,
            Some(&self.backend),
            fk_leaves,
            &self.kin,
        )
        .with_post_step(is_post_step)
    }

    fn init_histories_from_frames(&self, frames: ObsBatch) -> Result<BTreeMap<String, ObsHistory>> {
        let mut histories = BTreeMap::new();
        for (name, frame) in frames {
            let len = self.obs.group(&name).map_or(1, |g| g.history_len);
            histories.insert(name, ObsHistory::reset(frame, len)?);
        }
        Ok(histories)
    }

    fn push_histories(
        &self,
        histories: &BTreeMap<String, ObsHistory>,
        frames: ObsBatch,
    ) -> Result<BTreeMap<String, ObsHistory>> {
        let mut next = BTreeMap::new();
        for (name, frame) in frames {
            let updated = match histories.get(&name) {
                Some(hist) => hist.push(frame),
                None => {
                    let len = self.obs.group(&name).map_or(1, |g| g.history_len);
                    ObsHistory::reset(frame, len)?
                }
            };
            next.insert(name, updated);
        }
        Ok(next)
    }

    fn flatten_histories(histories: &BTreeMap<String, ObsHistory>) -> ObsBatch {
        histories
            .iter()
            .map(|(name, hist)| (name.clone(), hist.flatten()))
            .collect()
    }

    fn splice_histories(
        current: &BTreeMap<String, ObsHistory>,
        mask: &Tensor<1, Bool>,
        reset: &BTreeMap<String, ObsHistory>,
    ) -> BTreeMap<String, ObsHistory> {
        current
            .iter()
            .map(|(name, hist)| {
                let spliced = match reset.get(name) {
                    Some(rst) => hist.splice(mask, rst),
                    None => hist.clone(),
                };
                (name.clone(), spliced)
            })
            .collect()
    }

    fn obs_batch_from_buffers(&self) -> ObsBatch {
        Self::flatten_histories(&self.histories)
    }
}

impl<B: PhysicsBackend> VecEnv for ManagerBasedRlEnv<B> {
    fn num_envs(&self) -> usize {
        self.num_envs
    }

    fn obs_spec(&self) -> &ObsGroupsSpec {
        self.obs.spec()
    }

    fn action_spec(&self) -> &ActionSpec {
        &self.action_spec
    }

    fn reset(&mut self, env_mask: Option<&Tensor<1, Bool>>) -> Result<ObsBatch> {
        let reset_key = self.next_reset_key();
        match env_mask {
            None => self.initialize_or_reset_all(reset_key, false, None, None),
            Some(mask) => {
                if let Some(active) = self.active_mask.take() {
                    self.active_mask = Some(active.bool_or(mask.clone()));
                }
                if self.terrain_progress.is_some() {
                    let zero_act =
                        Tensor::zeros([self.num_envs, self.actions.action_dim()], &self.device);
                    let zero_ctrl =
                        Tensor::zeros([self.num_envs, self.actions.num_actuators()], &self.device);
                    let view = self.make_view(
                        &self.state,
                        &self.state,
                        &zero_act,
                        &zero_ctrl,
                        &self.commands,
                        Some(&self.scene_state.data),
                        reset_key,
                        None,
                        false,
                    );
                    let (term, _) = self.terminations.compute(&view)?;
                    if let Some(progress) = &mut self.terrain_progress {
                        progress.record_done(mask, &term, &self.state.qpos);
                    }
                }
                if self.can_use_gpu_reset_pool() {
                    let (obs, reset_obs_key) = self.apply_masked_reset_pool_gpu(mask)?;
                    if let Some(progress) = &mut self.terrain_progress {
                        progress.splice_reset(mask, &self.state.qpos);
                    }
                    self.provenance.merge_reset(mask, reset_obs_key);
                    Ok(obs)
                } else {
                    let done_vec = bool_vec(mask)?;
                    let (obs, reset_obs_key) =
                        self.apply_masked_reset(mask, &done_vec, reset_key)?;
                    if let Some(rk) = reset_obs_key {
                        self.provenance.merge_reset(mask, rk);
                    }
                    Ok(obs)
                }
            }
        }
    }

    fn step(&mut self, actions: &Tensor<2>) -> Result<StepOutput> {
        let step_key = self.next_step_key();
        let domain = Domain {
            friction: self.state.friction.clone(),
            com: self.state.com.clone(),
        };
        let phys = Physics {
            qpos: self.state.qpos.clone(),
            qvel: self.state.qvel.clone(),
            warm: self.state.warm.clone(),
        };
        let base_ctrl = self
            .base_controller
            .as_ref()
            .and_then(|bc| bc.current_base_ctrl().cloned());
        let (ctrl, next_action_state) =
            self.actions
                .process_with_base(&self.action_state, actions, base_ctrl.as_ref())?;
        let dr = to_engine_dr(self.dr.as_ref());
        let step_res = self
            .backend
            .forward_with_dr(&phys, &ctrl, &domain, dr.as_ref())?;
        let finished =
            self.finish_step(actions, &ctrl, next_action_state, step_res, step_key, false)?;
        Ok(finished.out)
    }

    fn update_curriculum(
        &mut self,
        update_idx: u64,
        metrics: &BTreeMap<String, f64>,
    ) -> CurriculumSnapshot {
        let _ = self.flush_terrain_progress();
        self.curriculum.on_update(update_idx, metrics)
    }

    fn curriculum_state(&self) -> Option<CurriculumState> {
        Some(self.curriculum.state_dict())
    }

    fn load_curriculum_state(&mut self, state: &CurriculumState) -> Result<()> {
        self.curriculum.load_state_dict(state)?;
        self.reset_pool = None;
        let reset_key = self.next_reset_key();
        let _ = self.initialize_or_reset_all(reset_key, true, None, None)?;
        Ok(())
    }

    fn drain_metrics(&mut self) -> BTreeMap<String, f64> {
        let _ = self.flush_terrain_progress();
        let _ = self.deferred_metrics.flush_into(&mut self.metrics);
        self.metrics.drain()
    }

    fn action_scale(&self, _device: &Device) -> Tensor<1> {
        self.actions.action_scale_tensor()
    }

    fn has_curriculum(&self) -> bool {
        !self.env_cfg.curriculum.terms.is_empty()
    }

    fn current_obs(&mut self) -> Result<ObsBatch> {
        Ok(self.obs_batch_from_buffers())
    }

    fn on_training_start(&mut self, key: Key) -> Result<()> {
        self.randomize_episode_lengths(key)
    }

    fn prepare_rollout(&mut self, key: Key) -> Result<()> {
        self.prepare_reset_pool(key)
    }

    fn resolved_config_json(&self) -> Option<serde_json::Value> {
        serde_json::to_value(&self.env_cfg).ok()
    }

    fn drop_work_scratch(&self) {
        self.backend.drop_work_scratch();
    }

    fn release_scratch(&self) {
        self.backend.release_scratch();
    }
}
