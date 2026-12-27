//! Reset sampling, masked reset splicing, and pre-sampled GPU reset pool management.

use super::{
    LastReset, ManagerBasedRlEnv, PhysicsBackend, ResetPolicy, StepProvenance, bool_vec, rng_salts,
    splice_tensor_2,
};
use crate::envs::env_state::EnvState;
use crate::envs::manager_based_rl_env_cfg::{EventMode, StartupRandomizationParams};
use crate::envs::vec_env::{Mode, ObsBatch};
use crate::error::{Error, Result};
use crate::managers::action_manager::ActionState;
use crate::managers::command_manager::{CommandResetPose, CommandSnapshot};
use crate::managers::curriculum_manager::EpisodeTerrainStats;
use crate::managers::observation_manager::ObsHistory;
use crate::sensors::sensor_manager::SensorState;
use crate::utils::geometry::part;
use crate::utils::randomization::{PhysicsDrBatch, Randomization};
use burn::tensor::{Bool, Tensor, TensorData};
use std::collections::BTreeMap;
use surprise_kernel::random::{Key, Keys};

fn read_xy(qpos: &Tensor<2>) -> Result<Vec<[f32; 2]>> {
    let flat = part(qpos, 0, 2).try_into_data()?.try_into_vec_as::<f32>()?;
    Ok(flat.as_chunks::<2>().0.to_vec())
}

fn splice_tensor_3(mask: &Tensor<1, Bool>, fresh: &Tensor<3>, current: Tensor<3>) -> Tensor<3> {
    let m = mask
        .clone()
        .unsqueeze_dim::<2>(1)
        .unsqueeze_dim::<3>(2)
        .expand(current.dims());
    current.mask_where(m, fresh.clone())
}

fn splice_kinematics(
    mask: &Tensor<1, Bool>,
    fresh: &surprise_engine::Kinematics,
    current: surprise_engine::Kinematics,
) -> surprise_engine::Kinematics {
    surprise_engine::Kinematics {
        qpos: splice_tensor_2(mask, &fresh.qpos, current.qpos),
        xpos: splice_tensor_3(mask, &fresh.xpos, current.xpos),
        xquat: splice_tensor_3(mask, &fresh.xquat, current.xquat),
        cvel: splice_tensor_3(mask, &fresh.cvel, current.cvel),
        subtree_com: splice_tensor_3(mask, &fresh.subtree_com, current.subtree_com),
    }
}

fn splice_env_state(
    done: &Tensor<1, Bool>,
    done_vec: Option<&[bool]>,
    startup: &StartupRandomizationParams,
    preserve_custom_startup: bool,
    reset: &EnvState,
    mut next: EnvState,
) -> EnvState {
    if let Some(done_flags) = done_vec {
        for (i, &is_done) in done_flags.iter().enumerate() {
            if is_done {
                next.terrain_tiles[i] = reset.terrain_tiles[i];
            }
        }
    }
    next.steps = next.steps.mask_where(done.clone(), reset.steps.clone());
    next.qpos = splice_tensor_2(done, &reset.qpos, next.qpos);
    next.qvel = splice_tensor_2(done, &reset.qvel, next.qvel);
    next.warm = splice_tensor_2(done, &reset.warm, next.warm);
    next.previous = splice_tensor_2(done, &reset.previous, next.previous);
    next.prev_previous = splice_tensor_2(done, &reset.prev_previous, next.prev_previous);
    if startup.com.is_none() && !preserve_custom_startup {
        next.com = splice_tensor_2(done, &reset.com, next.com);
    }
    if startup.encoder_bias.is_none() && !preserve_custom_startup {
        next.bias = splice_tensor_2(done, &reset.bias, next.bias);
    }
    if startup.friction.is_none() && !preserve_custom_startup {
        next.friction = next
            .friction
            .mask_where(done.clone(), reset.friction.clone());
    }
    next
}

/// Per-world horizontal progress tracked only when terrain-level curriculum is active.
pub(super) struct TerrainProgress {
    pub(super) spawn_xy: Vec<[f32; 2]>,
    pub(super) cmd_dist: Vec<f32>,
}

impl TerrainProgress {
    pub(super) fn new(num_envs: usize) -> Self {
        Self {
            spawn_xy: vec![[0.0, 0.0]; num_envs],
            cmd_dist: vec![0.0; num_envs],
        }
    }
}

/// Pre-sampled reset bundle cached for one training rollout window to avoid repeated GPU resets
/// whenever a subset of worlds finishes within the horizon.
pub(super) struct ResetPool {
    state: EnvState,
    action_state: ActionState,
    sensor_state: SensorState,
    dr: Option<PhysicsDrBatch>,
    obs_frames: BTreeMap<String, ObsHistory>,
    fk: Option<surprise_engine::Kinematics>,
    reset_obs_key: Key,
    command_snap: BTreeMap<String, CommandSnapshot>,
    base_ctrl_snap: Option<CommandSnapshot>,
    spawn_xy: Vec<[f32; 2]>,
}

impl<B: PhysicsBackend> ManagerBasedRlEnv<B> {
    /// Pre-samples one reset batch on the current curriculum tiles to reuse across `done` splices
    /// within the upcoming rollout window, eliminating redundant GPU resets whenever a world's
    /// curriculum tile has not changed mid-window.
    pub(super) fn prepare_reset_pool(&mut self, key: Key) -> Result<()> {
        let spawn_tiles: Vec<usize> = (0..self.num_envs)
            .map(|w| self.curriculum.spawn_tile_index(w))
            .collect();
        let mut pool_commands = self.commands.at_snapshot(&self.commands.snapshot())?;
        let pose_override = pool_commands.reset_all(
            self.num_envs,
            &self.model,
            self.mode,
            self.curriculum.command_vel_scale(),
            key.child(rng_salts::POOL_COMMANDS),
            &self.device,
        )?;
        let mut state = self.sample_reset_state(
            &spawn_tiles,
            pose_override,
            self.curriculum.dr_scale(),
            key.child(rng_salts::POOL_STATE),
        )?;

        self.preserve_startup_fields(&mut state);
        pool_commands.sync_post_reset(&state.qpos, None)?;

        let base_ctrl_snap = if let Some(bc) = &self.base_controller {
            let mut pool_bc = bc.clone_with_snapshot(&bc.snapshot())?;
            let _ = pool_bc.reset_all(&state.qpos, &state.qvel, &pool_commands, &self.device)?;
            Some(pool_bc.snapshot())
        } else {
            None
        };

        let action_state = self
            .actions
            .reset(self.num_envs, key.child(rng_salts::POOL_ACTION))?;
        let sensor_state = self.sensors.reset(
            &state.qpos,
            &state.qvel,
            self.mode,
            key.child(rng_salts::POOL_SENSORS),
        )?;
        let reset_obs_key = key.child(rng_salts::POOL_OBS);
        let (raw_frames, pool_fk) = self.eval_static_obs(
            &state,
            &pool_commands,
            &sensor_state.readings,
            reset_obs_key,
        )?;
        let obs_frames = self.init_histories_from_frames(raw_frames)?;
        let dr = self
            .events
            .sample_reset_physics_dr(
                self.num_envs,
                self.mode,
                self.curriculum.dr_scale(),
                key.child(rng_salts::POOL_PHYSICS_DR),
                &self.device,
            )?
            .map(|d| PhysicsDrBatch { params: d.params });
        let command_snap = pool_commands.snapshot();
        let spawn_xy = if self.terrain_progress.is_some() {
            read_xy(&state.qpos)?
        } else {
            Vec::new()
        };

        self.reset_pool = Some(ResetPool {
            state,
            action_state,
            sensor_state,
            dr,
            obs_frames,
            fk: pool_fk,
            reset_obs_key,
            command_snap,
            base_ctrl_snap,
            spawn_xy,
        });
        Ok(())
    }

    fn preserve_startup_fields(&self, target: &mut EnvState) {
        let startup = self.events.startup_params();
        let preserve_custom = self.has_custom_startup_events();
        if startup.friction.is_some() || preserve_custom {
            target.friction = self.state.friction.clone();
        }
        if startup.com.is_some() || preserve_custom {
            target.com = self.state.com.clone();
        }
        if startup.encoder_bias.is_some() || preserve_custom {
            target.bias = self.state.bias.clone();
        }
    }

    fn supports_gpu_reset_pool_splice(&self) -> bool {
        self.commands.supports_gpu_splice()
            && self
                .base_controller
                .as_ref()
                .is_none_or(|bc| bc.supports_gpu_splice())
    }

    pub(super) fn can_use_gpu_reset_pool(&self) -> bool {
        self.reset_pool.is_some()
            && self.terrain_progress.is_none()
            && !self.has_custom_reset_events()
            && self.supports_gpu_reset_pool_splice()
    }

    fn splice_from_reset_pool(
        &mut self,
        mask: &Tensor<1, Bool>,
        done_vec: Option<&[bool]>,
        all_done: bool,
    ) -> Result<Key> {
        let Some(pool) = &self.reset_pool else {
            return Err(Error::Invalid(
                "splice_from_reset_pool called without reset_pool".into(),
            ));
        };
        let startup = *self.events.startup_params();
        let preserve_custom = self.has_custom_startup_events();

        self.state = splice_env_state(
            mask,
            done_vec,
            &startup,
            preserve_custom,
            &pool.state,
            self.state.clone(),
        );
        if all_done {
            self.commands = self.commands.at_snapshot(&pool.command_snap)?;
            if let (Some(bc), Some(snap)) = (&mut self.base_controller, &pool.base_ctrl_snap) {
                *bc = bc.clone_with_snapshot(snap)?;
            }
        } else {
            self.commands
                .splice_from_snapshot(mask, &pool.command_snap, &self.device)?;
            if let (Some(bc), Some(bc_snap)) = (&mut self.base_controller, &pool.base_ctrl_snap) {
                let spliced = bc.splice_from_snapshot(mask, bc_snap, &self.device)?;
                if !spliced {
                    return Err(Error::Invalid(
                        "base_controller claimed supports_gpu_splice but returned false".into(),
                    ));
                }
            }
        }
        self.action_state =
            self.actions
                .splice(mask, &pool.action_state, self.action_state.clone())?;
        self.sensor_state =
            self.sensors
                .splice(mask, &pool.sensor_state, self.sensor_state.clone())?;
        if startup.physics.is_none() {
            self.dr = match (&self.dr, &pool.dr) {
                (Some(cur), Some(fresh)) => Some(PhysicsDrBatch {
                    params: splice_tensor_2(mask, &fresh.params, cur.params.clone()),
                }),
                (_, Some(fresh)) => Some(fresh.clone()),
                _ => None,
            };
        }
        self.histories = Self::splice_histories(&self.histories, mask, &pool.obs_frames);
        let reset_obs_key = pool.reset_obs_key;
        self.provenance.last_fk = match (self.provenance.last_fk.take(), &pool.fk) {
            (Some(cur_fk), Some(pool_fk)) => Some(splice_kinematics(mask, pool_fk, cur_fk)),
            _ => None,
        };
        Ok(reset_obs_key)
    }

    pub(super) fn apply_masked_reset_pool_gpu(
        &mut self,
        mask: &Tensor<1, Bool>,
    ) -> Result<(ObsBatch, Key)> {
        let reset_obs_key = self.splice_from_reset_pool(mask, None, false)?;
        Ok((self.obs_batch_from_buffers(), reset_obs_key))
    }

    fn has_custom_startup_events(&self) -> bool {
        self.custom_events
            .iter()
            .any(|e| matches!(e.mode, EventMode::Startup))
    }

    fn has_custom_reset_events(&self) -> bool {
        self.custom_events
            .iter()
            .any(|e| matches!(e.mode, EventMode::Reset))
    }

    fn apply_custom_startup_events(&self, state: &mut EnvState, key: Key) -> Result<()> {
        for (idx, entry) in self.custom_events.iter().enumerate() {
            if matches!(entry.mode, EventMode::Startup)
                && (self.mode == Mode::Train || entry.preserve_on_play)
            {
                (entry.func)(state, None, key.child(u32::try_from(idx)?))?;
            }
        }
        Ok(())
    }

    fn apply_custom_reset_events(
        &self,
        state: &mut EnvState,
        env_mask: Option<&Tensor<1, Bool>>,
        key: Key,
    ) -> Result<()> {
        for (idx, entry) in self.custom_events.iter().enumerate() {
            if matches!(entry.mode, EventMode::Reset)
                && (self.mode == Mode::Train || entry.preserve_on_play)
            {
                (entry.func)(state, env_mask, key.child(u32::try_from(idx)?))?;
            }
        }
        Ok(())
    }

    fn sample_reset_state(
        &self,
        tile_indices: &[usize],
        pose_override: Option<CommandResetPose>,
        dr_scale: f32,
        key: Key,
    ) -> Result<EnvState> {
        let count = self.num_envs;
        let d = &self.device;
        let joints = self.model.joints();
        let action_dim = self.actions.action_dim();

        let (base_qpos, base_qvel) = match pose_override {
            Some(pose) => (pose.qpos, pose.qvel),
            None => {
                let qpos = if let Some(terrain) = &self.generated_terrain
                    && !terrain.spawns.is_empty()
                {
                    let nq = self.model.qpos();
                    let mut rows = Vec::with_capacity(count * nq);
                    let n_spawns = terrain.spawns.len();
                    for &tile in tile_indices.iter().take(count) {
                        let sp = terrain.spawns[tile % n_spawns];
                        rows.push(sp[0] as f32);
                        rows.push(sp[1] as f32);
                        rows.push((sp[2] + self.nominal_z) as f32);
                        rows.push(1.0);
                        rows.push(0.0);
                        rows.push(0.0);
                        rows.push(0.0);
                        for &v in &self.model.offset {
                            rows.push(v as f32);
                        }
                    }
                    Tensor::from_data(TensorData::new(rows, [count, nq]), d)
                } else {
                    self.nominal_qpos.clone().repeat_dim(0, count)
                };
                let qvel = Tensor::zeros([count, self.model.qvel()], d);
                (qpos, qvel)
            }
        };

        let keys = Keys::root(key, d).split(count)?;
        let (qpos, qvel, friction, com, bias) = match self.mode {
            Mode::Train => {
                let mut params = self.events.reset_params().scaled(dr_scale);
                let startup = self.events.startup_params().scaled(dr_scale);
                if let Some(f) = startup.friction {
                    params.friction = f;
                }
                if let Some(c) = startup.com {
                    params.com = c;
                }
                if let Some(b) = startup.encoder_bias {
                    params.encoder_bias = b;
                }
                if self.model.has_closed_chain {
                    // Preserve exact closed-chain joint closure on reset; root pose/vel/DR still randomize.
                    params.joints = 0.0;
                }
                let r = Randomization::sample(
                    &keys,
                    base_qpos,
                    base_qvel,
                    &self.soft_lo,
                    &self.soft_hi,
                    self.model.height_scale as f32,
                    &params,
                )?;
                (r.qpos, r.qvel, r.friction, r.com, r.bias)
            }
            Mode::Eval => {
                if let Some(eval_params) = self.events.eval_reset_params() {
                    let mut params = *eval_params;
                    if self.model.has_closed_chain {
                        params.joints = 0.0;
                    }
                    let r = Randomization::sample(
                        &keys,
                        base_qpos,
                        base_qvel,
                        &self.soft_lo,
                        &self.soft_hi,
                        self.model.height_scale as f32,
                        &params,
                    )?;
                    (r.qpos, r.qvel, r.friction, r.com, r.bias)
                } else {
                    (
                        base_qpos,
                        base_qvel,
                        Tensor::ones([count], d) * 0.75,
                        Tensor::zeros([count, 3], d),
                        Tensor::zeros([count, joints], d),
                    )
                }
            }
        };

        Ok(EnvState {
            qpos,
            qvel,
            warm: Tensor::zeros([count, self.model.qvel()], d),
            previous: Tensor::zeros([count, action_dim], d),
            prev_previous: Tensor::zeros([count, action_dim], d),
            friction,
            com,
            bias,
            terrain_tiles: tile_indices.to_vec(),
            steps: Tensor::zeros([count], d),
        })
    }

    pub(super) fn initialize_or_reset_all(
        &mut self,
        reset_key: Key,
        run_startup: bool,
        vel_cmd_override: Option<Tensor<2>>,
        tile_override: Option<usize>,
    ) -> Result<ObsBatch> {
        let tile_indices: Vec<usize> = if let Some(tile_idx) = tile_override
            && let Some(terrain) = &self.generated_terrain
            && !terrain.spawns.is_empty()
        {
            vec![tile_idx.min(terrain.spawns.len() - 1); self.num_envs]
        } else {
            (0..self.num_envs)
                .map(|w| self.curriculum.spawn_tile_index(w))
                .collect()
        };

        let pose_override = self.commands.reset_all(
            self.num_envs,
            &self.model,
            self.mode,
            self.curriculum.command_vel_scale(),
            reset_key.child(rng_salts::RESET_COMMANDS),
            &self.device,
        )?;
        if let Some(cmd) = vel_cmd_override {
            self.set_velocity_commands(cmd)?;
        }

        let mut fresh = self.sample_reset_state(
            &tile_indices,
            pose_override,
            self.curriculum.dr_scale(),
            reset_key.child(rng_salts::RESET_STATE),
        )?;

        let startup = *self.events.startup_params();
        let dr = if run_startup {
            self.apply_custom_startup_events(
                &mut fresh,
                reset_key.child(rng_salts::RESET_CUSTOM_STARTUP),
            )?;
            self.events
                .sample_startup_physics_dr(
                    self.num_envs,
                    self.mode,
                    self.curriculum.dr_scale(),
                    reset_key.child(rng_salts::RESET_PHYSICS_DR),
                    &self.device,
                )?
                .map(|d| PhysicsDrBatch { params: d.params })
        } else {
            self.preserve_startup_fields(&mut fresh);
            if startup.physics.is_some() {
                self.dr.clone()
            } else if self.mode == Mode::Eval {
                None
            } else {
                self.events
                    .sample_reset_physics_dr(
                        self.num_envs,
                        self.mode,
                        self.curriculum.dr_scale(),
                        reset_key.child(rng_salts::RESET_PHYSICS_DR),
                        &self.device,
                    )?
                    .map(|d| PhysicsDrBatch { params: d.params })
            }
        };

        self.apply_custom_reset_events(&mut fresh, None, reset_key.child(rng_salts::RESET_CUSTOM))?;
        self.commands.sync_post_reset(&fresh.qpos, None)?;

        if let Some(bc) = &mut self.base_controller {
            let _ = bc.reset_all(&fresh.qpos, &fresh.qvel, &self.commands, &self.device)?;
        }

        let action_state = self
            .actions
            .reset(self.num_envs, reset_key.child(rng_salts::RESET_ACTION))?;
        let sensor_state = self.sensors.reset(
            &fresh.qpos,
            &fresh.qvel,
            self.mode,
            reset_key.child(rng_salts::RESET_SENSORS),
        )?;
        let spawn_xy = if self.terrain_progress.is_some() {
            Some(read_xy(&fresh.qpos)?)
        } else {
            None
        };

        let obs_key = reset_key.child(rng_salts::RESET_OBS);
        let (raw_frames, reset_fk) =
            self.eval_static_obs(&fresh, &self.commands, &sensor_state.readings, obs_key)?;
        let histories = self.init_histories_from_frames(raw_frames)?;

        self.state = fresh;
        self.action_state = action_state;
        self.sensor_state = sensor_state;
        self.dr = dr;
        if let (Some(progress), Some(xy)) = (&mut self.terrain_progress, spawn_xy) {
            progress.spawn_xy = xy;
            progress.cmd_dist.fill(0.0);
        }
        self.histories = histories;
        self.provenance = StepProvenance {
            prev_sensor: None,
            last_fk: reset_fk,
            last_obs_key: obs_key,
            last_reset: Some(LastReset {
                mask: Self::all_active_mask(self.num_envs, &self.device),
                obs_key,
            }),
        };
        self.metrics.clear();
        self.deferred_metrics.clear();
        self.active_mask = match self.reset_policy {
            ResetPolicy::Auto => None,
            ResetPolicy::Manual => Some(Self::all_active_mask(self.num_envs, &self.device)),
        };
        Ok(self.obs_batch_from_buffers())
    }

    pub(super) fn apply_masked_reset(
        &mut self,
        mask: &Tensor<1, Bool>,
        done_vec: &[bool],
        fell_flags: Option<&[bool]>,
        reset_key: Key,
    ) -> Result<(ObsBatch, Option<Key>)> {
        if !done_vec.iter().any(|&d| d) {
            return Ok((self.obs_batch_from_buffers(), None));
        }

        let completed_terrain = if let Some(progress) = &self.terrain_progress {
            let cur_xy = read_xy(&self.state.qpos)?;
            let fell_owned;
            let fell_slice = match fell_flags {
                Some(f) => f,
                None => {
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
                        Some(&self.sensor_state.readings),
                        reset_key,
                        None,
                        false,
                    );
                    let (term, _) = self.terminations.compute(&view)?;
                    fell_owned = bool_vec(&term)?;
                    &fell_owned
                }
            };
            let mut completed = Vec::new();
            for (w, &is_done) in done_vec.iter().enumerate() {
                if is_done {
                    let dx = cur_xy[w][0] - progress.spawn_xy[w][0];
                    let dy = cur_xy[w][1] - progress.spawn_xy[w][1];
                    completed.push((
                        w,
                        EpisodeTerrainStats {
                            distance_traveled: (dx * dx + dy * dy).sqrt(),
                            commanded_distance: progress.cmd_dist[w],
                            fell: fell_slice.get(w).copied().unwrap_or(false),
                        },
                    ));
                }
            }
            completed
        } else {
            Vec::new()
        };

        let all_done = done_vec.iter().all(|&d| d);
        let can_splice_all = all_done || self.supports_gpu_reset_pool_splice();
        let use_reset_pool =
            !self.has_custom_reset_events() && can_splice_all && self.reset_pool.is_some();

        let startup = *self.events.startup_params();
        let preserve_custom = self.has_custom_startup_events();

        let reset_obs_key = if use_reset_pool {
            let pool_obs_key = self.splice_from_reset_pool(mask, Some(done_vec), all_done)?;
            if let Some(progress) = &mut self.terrain_progress {
                if let Some(pool) = &self.reset_pool
                    && pool.spawn_xy.len() == self.num_envs
                {
                    for (w, &is_done) in done_vec.iter().enumerate() {
                        if is_done {
                            progress.spawn_xy[w] = pool.spawn_xy[w];
                            progress.cmd_dist[w] = 0.0;
                        }
                    }
                }
                if !completed_terrain.is_empty() {
                    self.curriculum.on_episode_end(&completed_terrain);
                }
            }
            pool_obs_key
        } else {
            if !completed_terrain.is_empty() {
                self.curriculum.on_episode_end(&completed_terrain);
            }
            let tile_indices: Vec<usize> = (0..self.num_envs)
                .map(|w| self.curriculum.spawn_tile_index(w))
                .collect();
            let pose_override = self.commands.reset_masked(
                mask,
                done_vec,
                &self.model,
                self.mode,
                self.curriculum.command_vel_scale(),
                reset_key.child(rng_salts::RESET_COMMANDS),
                &self.device,
            )?;
            let fresh_state = self.sample_reset_state(
                &tile_indices,
                pose_override,
                self.curriculum.dr_scale(),
                reset_key.child(rng_salts::RESET_STATE),
            )?;
            let fresh_action = self
                .actions
                .reset(self.num_envs, reset_key.child(rng_salts::RESET_ACTION))?;

            let mut next_state = splice_env_state(
                mask,
                Some(done_vec),
                &startup,
                preserve_custom,
                &fresh_state,
                self.state.clone(),
            );
            self.apply_custom_reset_events(
                &mut next_state,
                Some(mask),
                reset_key.child(rng_salts::RESET_CUSTOM),
            )?;
            self.state = next_state;
            self.commands
                .sync_post_reset(&self.state.qpos, Some(mask))?;

            if let Some(bc) = &mut self.base_controller {
                let _ = bc.reset_masked(
                    mask,
                    done_vec,
                    &self.state.qpos,
                    &self.state.qvel,
                    &self.commands,
                    &self.device,
                )?;
            }

            self.action_state =
                self.actions
                    .splice(mask, &fresh_action, self.action_state.clone())?;
            self.sensor_state = self.sensors.reset_subset(
                &self.state.qpos,
                &self.state.qvel,
                done_vec,
                self.mode,
                reset_key.child(rng_salts::RESET_SENSORS),
                self.sensor_state.clone(),
            )?;

            if startup.physics.is_none() {
                if let Some(fresh_dr) = self.events.sample_reset_physics_dr(
                    self.num_envs,
                    self.mode,
                    self.curriculum.dr_scale(),
                    reset_key.child(rng_salts::RESET_PHYSICS_DR),
                    &self.device,
                )? {
                    match &mut self.dr {
                        Some(cur_dr) => {
                            cur_dr.params =
                                splice_tensor_2(mask, &fresh_dr.params, cur_dr.params.clone());
                        }
                        None => {
                            self.dr = Some(PhysicsDrBatch {
                                params: fresh_dr.params,
                            });
                        }
                    }
                } else {
                    self.dr = None;
                }
            }

            let reset_obs_key = reset_key.child(rng_salts::RESET_OBS);
            let (raw_frames, reset_fk) = self.eval_static_obs(
                &self.state,
                &self.commands,
                &self.sensor_state.readings,
                reset_obs_key,
            )?;
            let fresh_histories = self.init_histories_from_frames(raw_frames)?;
            self.histories = Self::splice_histories(&self.histories, mask, &fresh_histories);
            self.provenance.last_fk = reset_fk;

            if let Some(progress) = &mut self.terrain_progress {
                let updated_xy = read_xy(&self.state.qpos)?;
                for (w, &is_done) in done_vec.iter().enumerate() {
                    if is_done {
                        progress.spawn_xy[w] = updated_xy[w];
                        progress.cmd_dist[w] = 0.0;
                    }
                }
            }
            reset_obs_key
        };

        Ok((self.obs_batch_from_buffers(), Some(reset_obs_key)))
    }
}
