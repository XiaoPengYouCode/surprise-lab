//! Forward control-step post-processing, interval events, and deferred metric recording.

use super::{
    ManagerBasedRlEnv, PhysicsBackend, PrevSceneStep, ResetPolicy, RewardEval, StepResult,
    bool_vec, fk_to_leaves, rng_salts, sanitize,
};
use crate::envs::env_state::EnvState;
use crate::envs::env_view::DetachedStepCache;
use crate::envs::manager_based_rl_env_cfg::EventMode;
use crate::envs::mdp::commands::JumpCommand;
use crate::envs::vec_env::{Mode, StepOutput};
use crate::error::Result;
use crate::managers::action_manager::ActionState;
use crate::managers::command_manager::CommandSnapshot;
use crate::managers::metrics_manager::{masked_max_1d, masked_mean_1d, masked_mean_rows};
use crate::scene::{SceneData, SceneState};
use crate::utils::geometry::part;
use burn::tensor::{Bool, Tensor};
use std::collections::BTreeMap;
use surprise_kernel::random::{Key, Keys};

pub(super) struct FinishStepResult {
    pub(super) out: StepOutput,
    pub(super) next_scene_data: SceneData,
    pub(super) done: Tensor<1, Bool>,
    pub(super) post_cmd_snap: Option<BTreeMap<String, CommandSnapshot>>,
    pub(super) reached_fk: Option<surprise_engine::Kinematics>,
    pub(super) detached_cache: DetachedStepCache,
}

impl<B: PhysicsBackend> ManagerBasedRlEnv<B> {
    fn relative_root_z(&self, qpos: &Tensor<2>) -> Tensor<1> {
        let z = part(qpos, 2, 1);
        match self.scene.terrain() {
            Some(t) => (z - t.root_ground_z(qpos)).squeeze_dim::<1>(1),
            None => z.squeeze_dim::<1>(1),
        }
    }

    fn has_custom_interval_events(&self) -> bool {
        self.custom_events.iter().any(|e| {
            matches!(e.mode, EventMode::Interval { .. })
                && (self.mode == Mode::Train || e.preserve_on_play)
        })
    }

    fn apply_custom_interval_events(
        &self,
        state: &mut EnvState,
        done: &Tensor<1, Bool>,
        key: Key,
    ) -> Result<()> {
        if !self.has_custom_interval_events() {
            return Ok(());
        }
        let n = state.num_envs();
        let not_done = done.clone().bool_not();
        let keys = Keys::root(key.child(rng_salts::CUSTOM_INTERVAL_FIRE), &self.device).split(n)?;
        for (idx, entry) in self.custom_events.iter().enumerate() {
            if let EventMode::Interval { prob_per_step } = entry.mode
                && (self.mode == Mode::Train || entry.preserve_on_play)
            {
                let idx_u32 = u32::try_from(idx)?;
                let fire = if prob_per_step >= 1.0 {
                    not_done.clone()
                } else {
                    keys.child(idx_u32)?
                        .uniform(1)?
                        .squeeze_dim::<1>(1)
                        .lower_elem(f64::from(prob_per_step))
                        .bool_and(not_done.clone())
                };
                (entry.func)(
                    state,
                    Some(&fire),
                    key.child(rng_salts::CUSTOM_INTERVAL_BODY).child(idx_u32),
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn advance_state(
        prev: &EnvState,
        actions: &Tensor<2>,
        physics: (Tensor<2>, Tensor<2>, Tensor<2>),
    ) -> EnvState {
        let (qpos, qvel, warm) = physics;
        EnvState {
            qpos,
            qvel,
            warm,
            previous: actions.clone(),
            prev_previous: prev.previous.clone(),
            friction: prev.friction.clone(),
            com: prev.com.clone(),
            bias: prev.bias.clone(),
            terrain_tiles: prev.terrain_tiles.clone(),
            steps: prev.steps.clone() + 1,
        }
    }

    fn record_step_metrics(
        &mut self,
        next_state: &EnvState,
        next_scene_state: &SceneState,
        actions: &Tensor<2>,
        reward_terms: Vec<(String, Tensor<1>)>,
        reward_matrix: Option<(Vec<String>, Tensor<2>)>,
    ) {
        let active_mask = self.active_mask.as_ref();
        if self.metrics.tracks_reward_breakdown() {
            if let Some((raw_names, stacked)) = reward_matrix {
                let names = raw_names
                    .into_iter()
                    .map(|name| format!("reward/{name}"))
                    .collect();
                let means = masked_mean_rows(&stacked, active_mask);
                self.deferred_metrics.record_mean_batch(names, means);
            } else if !reward_terms.is_empty() {
                let mut names = Vec::with_capacity(reward_terms.len());
                let mut vals = Vec::with_capacity(reward_terms.len());
                for (name, contrib) in reward_terms {
                    names.push(format!("reward/{name}"));
                    vals.push(contrib.inner());
                }
                let stacked: Tensor<2> = Tensor::stack(vals, 0);
                let means = masked_mean_rows(&stacked, active_mask);
                self.deferred_metrics.record_mean_batch(names, means);
            }
        }

        // Delegate command-owned metrics (vel/lin_err, vel/ang_err, jump/*, tracking/*).
        self.commands.record_metrics(
            next_state,
            active_mask,
            &self.metrics,
            &mut self.deferred_metrics,
        );

        // If JumpStats metrics are enabled without a JumpCommand, still record root height stats.
        if self.metrics.tracks_jump() && self.commands.first_of_type::<JumpCommand>().is_none() {
            let root_h = self.relative_root_z(&next_state.qpos);
            self.deferred_metrics.record_mean_tensor(
                "jump/root_height_mean",
                masked_mean_1d(&root_h, active_mask),
            );
            self.deferred_metrics
                .record_max_tensor("jump/root_height_max", masked_max_1d(&root_h, active_mask));
        }

        if self.metrics.tracks_contact()
            && let Some(c) = next_scene_state.data.contact(None)
        {
            let forces = c.forces.clone().mean_dim(1).squeeze_dim::<1>(1).inner();
            let in_contact = c.in_contact.clone().mean_dim(1).squeeze_dim::<1>(1).inner();
            let air_time = c
                .current_air_time
                .clone()
                .mean_dim(1)
                .squeeze_dim::<1>(1)
                .inner();
            let stacked: Tensor<2> = Tensor::stack(vec![forces, in_contact, air_time], 0);
            let means = masked_mean_rows(&stacked, active_mask);
            self.deferred_metrics.record_mean_batch(
                vec![
                    "contact/force_mean".to_owned(),
                    "contact/frac".to_owned(),
                    "contact/air_time_mean".to_owned(),
                ],
                means,
            );
        }

        if self.metrics.tracks_action_energy() {
            let action_rate_sq = (actions.clone() - self.state.previous.clone())
                .square()
                .mean_dim(1)
                .squeeze_dim::<1>(1);
            self.deferred_metrics.record_mean_tensor(
                "energy/action_rate_sq",
                masked_mean_1d(&action_rate_sq, active_mask),
            );
        }

        if self.metrics.tracks_curriculum() {
            let c = self.curriculum.snapshot();
            self.metrics
                .record_scalar("curriculum/mean_terrain_level", c.mean_terrain_level);
            self.metrics
                .record_scalar("curriculum/command_vel_scale", c.command_vel_scale);
            self.metrics
                .record_scalar("curriculum/dr_scale", c.dr_scale);
            self.metrics
                .record_max_scalar("curriculum/max_terrain_level", c.max_terrain_level as f64);
        }

        const MAX_DEFERRED_METRIC_TENSORS: usize = 256;
        if self.deferred_metrics.pending_tensors() >= MAX_DEFERRED_METRIC_TENSORS {
            let _ = self.deferred_metrics.flush_into(&mut self.metrics);
        }
    }

    pub(super) fn finish_step(
        &mut self,
        actions: &Tensor<2>,
        ctrl: &Tensor<2>,
        next_action_state: ActionState,
        step_res: StepResult,
        step_key: Key,
        capture_post_cmd_snap: bool,
    ) -> Result<FinishStepResult> {
        let next_state = Self::advance_state(
            &self.state,
            actions,
            (
                step_res.state.qpos,
                step_res.state.qvel,
                step_res.state.warm,
            ),
        );
        let sensor_key = step_key.child(rng_salts::STEP_SENSORS);
        let obs_key = step_key.child(rng_salts::STEP_OBS);
        let next_scene_state = self.scene.update(
            &self.scene_state,
            &next_state.qpos,
            &next_state.qvel,
            Some(&step_res.contact_forces),
            self.mode == Mode::Train,
            sensor_key,
        )?;
        let next_scene_data = next_scene_state.data.detached();

        let pre_fk_full = self.compute_state_fk(&next_state)?;
        let pre_fk_leaves = pre_fk_full.as_ref().map(fk_to_leaves);
        let (reward, reward_terms, reward_matrix, terminated, truncated, pre_fk, detached_cache) = {
            let mut pre_view = self.make_view(
                &self.state,
                &next_state,
                actions,
                ctrl,
                &self.commands,
                Some(&next_scene_state.data),
                obs_key,
                pre_fk_leaves.as_ref(),
                true,
            );
            let (reward, reward_terms, reward_matrix) = match self.reward_eval {
                RewardEval::Skipped => (
                    Tensor::zeros([self.num_envs], &self.device),
                    Vec::new(),
                    None,
                ),
                RewardEval::Enabled => {
                    let rew_out = self.rewards.compute(
                        &pre_view,
                        Some(self.curriculum.reward_multipliers()),
                        self.metrics.tracks_reward_breakdown(),
                    )?;
                    (
                        sanitize(rew_out.total),
                        rew_out.breakdown,
                        rew_out.breakdown_matrix,
                    )
                }
            };
            let (term, trunc) = self.terminations.compute(&pre_view)?;
            let pre_fk = pre_view.take_kinematics_leaves();
            let detached_cache = if capture_post_cmd_snap {
                pre_view.take_detached_cache()
            } else {
                DetachedStepCache::default()
            };
            (
                reward,
                reward_terms,
                reward_matrix,
                term,
                trunc,
                pre_fk,
                detached_cache,
            )
        };
        let done = terminated.clone().bool_or(truncated.clone());

        if let Some(progress) = &mut self.terrain_progress
            && let Some(vel_cmd) = self.commands.terrain_progress_velocity()
        {
            let dt = self.env_cfg.sim.control_dt as f32;
            progress.accumulate_cmd(&vel_cmd, dt);
        }

        self.record_step_metrics(
            &next_state,
            &next_scene_state,
            actions,
            reward_terms,
            reward_matrix,
        );
        if let Some(prev) = self.active_mask.take() {
            self.active_mask = Some(prev.bool_and(done.clone().bool_not()));
        }

        self.provenance.prev_scene = Some(PrevSceneStep {
            state: self.scene_state.detached(),
            key: sensor_key,
        });
        self.state = next_state;
        self.action_state = next_action_state;
        self.scene_state = next_scene_state;

        // Advance command generators (resampling, heading/carrot integration, jump phase tick,
        // motion frame advance) and optional residual base controller on the post-physics state.
        self.commands.step_with_state(
            &done,
            self.mode,
            self.curriculum.command_vel_scale(),
            step_key.child(rng_salts::STEP_COMMANDS),
            &self.device,
            &self.state.qpos,
            self.env_cfg.sim.control_dt,
        )?;
        let post_cmd_snap = capture_post_cmd_snap.then(|| self.commands.snapshot());

        if let Some(bc) = &mut self.base_controller {
            let _ = bc.step(
                &self.state.qpos,
                &self.state.qvel,
                &self.commands,
                &self.device,
            )?;
        }

        // Compute pre-reset post-step observations once (reused directly for `obs` whenever
        // neither an interval push nor an auto-reset mutates state!).
        let pre_frames = {
            let obs_view = self.make_view(
                &self.state,
                &self.state,
                actions,
                ctrl,
                &self.commands,
                Some(&self.scene_state.data),
                obs_key,
                pre_fk.as_ref(),
                false,
            );
            self.obs
                .compute_filtered(&obs_view, obs_key, self.skip_obs_group.as_deref())?
        };
        let pre_histories = self.push_histories(&self.histories, pre_frames)?;
        let pre_reset_obs = Self::flatten_histories(&pre_histories);

        // Apply optional interval perturbations (PushRobot & custom interval events).
        let mut state_mutated_by_interval = false;
        let mut qpos_mutated_by_interval = false;
        if self.mode == Mode::Train && !self.events.interval_pushes().is_empty() {
            let rel_z = self.relative_root_z(&self.state.qpos);
            self.state.qvel = self.events.apply_interval_pushes(
                &self.state.qvel,
                &self.state.qpos,
                &done,
                Some(&rel_z),
                self.model.height_scale as f32,
                step_key.child(rng_salts::STEP_INTERVAL_PUSH),
                &self.device,
            )?;
            state_mutated_by_interval = true;
        }
        if self.has_custom_interval_events() {
            let mut next_state_mut = self.state.clone();
            self.apply_custom_interval_events(
                &mut next_state_mut,
                &done,
                step_key.child(rng_salts::STEP_CUSTOM_INTERVAL),
            )?;
            self.state = next_state_mut;
            state_mutated_by_interval = true;
            qpos_mutated_by_interval = true;
        }

        if state_mutated_by_interval {
            if let Some(prev_scene) = &self.provenance.prev_scene {
                self.scene.refresh_kinematics_in_place(
                    &mut self.scene_state,
                    &prev_scene.state,
                    &self.state.qpos,
                    &self.state.qvel,
                    qpos_mutated_by_interval,
                    self.mode == Mode::Train,
                    sensor_key,
                )?;
            }
            let (post_frames, post_fk_full) = self.eval_obs_with_fk(
                &self.state,
                actions,
                ctrl,
                &self.commands,
                &self.scene_state.data,
                obs_key,
            )?;
            self.histories = self.push_histories(&self.histories, post_frames)?;
            self.provenance.last_fk = post_fk_full;
        } else {
            // Zero-overhead reuse of `pre_histories` and `pre_fk_full` (no double `observe` or FK).
            self.histories = pre_histories;
            self.provenance.last_fk = pre_fk_full.clone();
        }
        self.provenance.last_obs_key = obs_key;

        let obs = match self.reset_policy {
            ResetPolicy::Auto => {
                if let Some(progress) = &mut self.terrain_progress {
                    progress.record_done(&done, &terminated, &self.state.qpos);
                }
                if self.can_use_gpu_reset_pool() {
                    let (obs, reset_obs_key) = self.apply_masked_reset_pool_gpu(&done)?;
                    if let Some(progress) = &mut self.terrain_progress {
                        progress.splice_reset(&done, &self.state.qpos);
                    }
                    self.provenance.set_reset(done.clone(), reset_obs_key);
                    obs
                } else {
                    let done_vec = bool_vec(&done)?;
                    if done_vec.iter().any(|&d| d) {
                        let (obs, reset_obs_key) = self.apply_masked_reset(
                            &done,
                            &done_vec,
                            step_key.child(rng_salts::STEP_AUTO_RESET),
                        )?;
                        if let Some(rk) = reset_obs_key {
                            self.provenance.set_reset(done.clone(), rk);
                        }
                        obs
                    } else {
                        self.provenance.clear_reset();
                        if state_mutated_by_interval {
                            self.obs_batch_from_buffers()
                        } else {
                            pre_reset_obs.clone()
                        }
                    }
                }
            }
            ResetPolicy::Manual => {
                self.provenance.clear_reset();
                if state_mutated_by_interval {
                    self.obs_batch_from_buffers()
                } else {
                    pre_reset_obs.clone()
                }
            }
        };

        Ok(FinishStepResult {
            out: StepOutput {
                obs,
                pre_reset_obs,
                reward,
                terminated,
                truncated,
                metrics: BTreeMap::new(),
            },
            next_scene_data,
            done,
            post_cmd_snap,
            reached_fk: pre_fk_full,
            detached_cache,
        })
    }
}
