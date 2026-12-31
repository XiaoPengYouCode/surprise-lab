//! Reset sampling, masked reset splicing, and pre-sampled GPU reset pool management.

use super::{
    LastReset, ManagerBasedRlEnv, PhysicsBackend, ResetPolicy, StepProvenance, rng_salts,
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
use crate::scene::SceneState;
use crate::utils::geometry::match_device;
use crate::utils::geometry::{cat, part};
use crate::utils::randomization::{PhysicsDrBatch, Randomization};
use burn::tensor::{Bool, Device, Tensor, TensorData};
use std::collections::BTreeMap;
use surprise_kernel::random::{Key, Keys};

/// Minimum commanded horizontal distance (m) matching `CurriculumManager::on_episode_end`.
const TERRAIN_MIN_CMD_DIST: f32 = 0.25;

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

/// GPU-resident per-world horizontal progress tracked only when terrain-level curriculum is active.
///
/// Keeps spawn coordinates, commanded horizontal distance, and completed-episode accumulators
/// strictly on-device so `step()` never triggers GPU↔CPU stalls. Completed episode stats are
/// read back in a single batched transfer during `flush_terrain_progress()`.
pub(super) struct TerrainProgress {
    base_dev: Device,
    spawn_xy: Tensor<2>,
    cmd_dist: Tensor<1>,
    done_moved_sum: Tensor<1>,
    done_cmd_sum: Tensor<1>,
    done_ok_count: Tensor<1>,
    done_fall_count: Tensor<1>,
    has_pending: bool,
}

impl TerrainProgress {
    pub(super) fn new(num_envs: usize, device: &Device) -> Self {
        let base_dev = device.clone().without_autodiff();
        Self {
            spawn_xy: Tensor::zeros([num_envs, 2], &base_dev),
            cmd_dist: Tensor::zeros([num_envs], &base_dev),
            done_moved_sum: Tensor::zeros([num_envs], &base_dev),
            done_cmd_sum: Tensor::zeros([num_envs], &base_dev),
            done_ok_count: Tensor::zeros([num_envs], &base_dev),
            done_fall_count: Tensor::zeros([num_envs], &base_dev),
            base_dev,
            has_pending: false,
        }
    }

    pub(super) fn reset_all(&mut self, qpos: &Tensor<2>) {
        let n = qpos.dims()[0];
        self.spawn_xy = part(qpos, 0, 2).without_autodiff();
        self.cmd_dist = Tensor::zeros([n], &self.base_dev);
        self.clear_accumulators(n);
    }

    fn clear_accumulators(&mut self, n: usize) {
        self.done_moved_sum = Tensor::zeros([n], &self.base_dev);
        self.done_cmd_sum = Tensor::zeros([n], &self.base_dev);
        self.done_ok_count = Tensor::zeros([n], &self.base_dev);
        self.done_fall_count = Tensor::zeros([n], &self.base_dev);
        self.has_pending = false;
    }

    pub(super) fn accumulate_cmd(&mut self, vel_cmd: &Tensor<2>, dt: f32) {
        let xy = part(vel_cmd, 0, 2).without_autodiff();
        let speed = xy.square().sum_dim(1).squeeze_dim::<1>(1).sqrt();
        self.cmd_dist = self.cmd_dist.clone() + speed * dt;
    }

    pub(super) fn record_done(
        &mut self,
        done: &Tensor<1, Bool>,
        fell: &Tensor<1, Bool>,
        qpos: &Tensor<2>,
    ) {
        let done_raw = done.clone().without_autodiff();
        let fell_raw = fell.clone().without_autodiff();
        let cur_xy = part(qpos, 0, 2).without_autodiff();
        let diff = cur_xy - self.spawn_xy.clone();
        let moved = diff.square().sum_dim(1).squeeze_dim::<1>(1).sqrt();
        let valid_cmd = self.cmd_dist.clone().greater_elem(TERRAIN_MIN_CMD_DIST);
        let done_valid = done_raw.bool_and(valid_cmd);
        let done_fell = done_valid.clone().bool_and(fell_raw.clone());
        let done_ok = done_valid.bool_and(fell_raw.bool_not());

        let ok_f = done_ok.float();
        let fell_f = done_fell.float();
        self.done_moved_sum = self.done_moved_sum.clone() + moved * ok_f.clone();
        self.done_cmd_sum = self.done_cmd_sum.clone() + self.cmd_dist.clone() * ok_f.clone();
        self.done_ok_count = self.done_ok_count.clone() + ok_f;
        self.done_fall_count = self.done_fall_count.clone() + fell_f;
        self.has_pending = true;
    }

    pub(super) fn splice_reset(&mut self, mask: &Tensor<1, Bool>, post_reset_qpos: &Tensor<2>) {
        let m1 = mask.clone().without_autodiff();
        let m2 = m1
            .clone()
            .unsqueeze_dim::<2>(1)
            .expand(self.spawn_xy.dims());
        let fresh_xy = part(post_reset_qpos, 0, 2).without_autodiff();
        self.spawn_xy = self.spawn_xy.clone().mask_where(m2, fresh_xy);
        self.cmd_dist = self.cmd_dist.clone().mask_fill(m1, 0.0);
    }

    pub(super) fn drain_completed(&mut self) -> Result<Vec<(usize, EpisodeTerrainStats)>> {
        if !self.has_pending {
            return Ok(Vec::new());
        }
        let n = self.cmd_dist.dims()[0];
        let packed: Tensor<2> = Tensor::stack(
            vec![
                self.done_moved_sum.clone(),
                self.done_cmd_sum.clone(),
                self.done_ok_count.clone(),
                self.done_fall_count.clone(),
            ],
            0,
        );
        let flat = packed.try_into_data()?.try_into_vec_as::<f32>()?;
        self.clear_accumulators(n);

        let (moved_s, rest) = flat.split_at(n);
        let (cmd_s, rest) = rest.split_at(n);
        let (ok_s, fall_s) = rest.split_at(n);
        let mut completed = Vec::new();
        for w in 0..n {
            let ok_n = ok_s[w].round().max(0.0) as usize;
            if ok_n > 0 {
                let denom = ok_n as f32;
                let stats = EpisodeTerrainStats {
                    distance_traveled: moved_s[w] / denom,
                    commanded_distance: cmd_s[w] / denom,
                    fell: false,
                };
                for _ in 0..ok_n {
                    completed.push((w, stats));
                }
            }
            let fall_n = fall_s[w].round().max(0.0) as usize;
            if fall_n > 0 {
                let stats = EpisodeTerrainStats {
                    distance_traveled: 0.0,
                    commanded_distance: 1.0,
                    fell: true,
                };
                for _ in 0..fall_n {
                    completed.push((w, stats));
                }
            }
        }
        Ok(completed)
    }
}

/// Pre-sampled reset bundle cached for one training rollout window to avoid repeated GPU resets
/// whenever a subset of worlds finishes within the horizon.
pub(super) struct ResetPool {
    state: EnvState,
    action_state: ActionState,
    scene_state: SceneState,
    dr: Option<PhysicsDrBatch>,
    obs_frames: BTreeMap<String, ObsHistory>,
    fk: Option<surprise_engine::Kinematics>,
    reset_obs_key: Key,
    command_snap: BTreeMap<String, CommandSnapshot>,
    base_ctrl_snap: Option<CommandSnapshot>,
}

impl<B: PhysicsBackend> ManagerBasedRlEnv<B> {
    /// Flushes GPU-accumulated episode terrain progress into [`CurriculumManager::on_episode_end`].
    pub(super) fn flush_terrain_progress(&mut self) -> Result<()> {
        let Some(progress) = &mut self.terrain_progress else {
            return Ok(());
        };
        let completed = progress.drain_completed()?;
        if !completed.is_empty() {
            self.curriculum.on_episode_end(&completed);
        }
        Ok(())
    }

    /// Pre-samples one reset batch on the current curriculum tiles to reuse across `done` splices
    /// within the upcoming rollout window, eliminating redundant GPU resets whenever a world's
    /// curriculum tile has not changed mid-window.
    pub(super) fn prepare_reset_pool(&mut self, key: Key) -> Result<()> {
        self.flush_terrain_progress()?;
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
        let scene_state = self.scene.reset(
            &state.qpos,
            &state.qvel,
            self.mode == Mode::Train,
            key.child(rng_salts::POOL_SENSORS),
        )?;
        let reset_obs_key = key.child(rng_salts::POOL_OBS);
        let (raw_frames, pool_fk) =
            self.eval_static_obs(&state, &pool_commands, &scene_state.data, reset_obs_key)?;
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

        self.reset_pool = Some(ResetPool {
            state,
            action_state,
            scene_state,
            dr,
            obs_frames,
            fk: if self.obs.has_fused_evaluator() {
                None
            } else {
                pool_fk
            },
            reset_obs_key,
            command_snap,
            base_ctrl_snap,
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
        self.scene_state = self
            .scene
            .splice(mask, &pool.scene_state, self.scene_state.clone())?;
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
        self.provenance.last_fk = if self.obs.has_fused_evaluator() {
            None
        } else {
            match (self.provenance.last_fk.take(), &pool.fk) {
                (Some(cur_fk), Some(pool_fk)) => Some(splice_kinematics(mask, pool_fk, cur_fk)),
                _ => None,
            }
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
            Some(pose) => {
                let qpos = if self.commands.anchors_reset_pose_to_terrain()
                    && let Some(terrain) = self.scene.generated_terrain()
                    && !terrain.spawns.is_empty()
                {
                    let nq = self.model.qpos();
                    let n_spawns = terrain.spawns.len();
                    let mut xy_rows = Vec::with_capacity(count * 2);
                    let mut z_rows = Vec::with_capacity(count);
                    for &tile in tile_indices.iter().take(count) {
                        let sp = terrain.spawns[tile % n_spawns];
                        xy_rows.push(sp[0] as f32);
                        xy_rows.push(sp[1] as f32);
                        z_rows.push(sp[2] as f32);
                    }
                    let spawn_xy = Tensor::from_data(TensorData::new(xy_rows, [count, 2]), d);
                    let spawn_z = Tensor::from_data(TensorData::new(z_rows, [count, 1]), d);
                    cat(vec![
                        spawn_xy,
                        part(&pose.qpos, 2, 1) + spawn_z,
                        part(&pose.qpos, 3, nq - 3),
                    ])
                } else {
                    pose.qpos
                };
                (qpos, pose.qvel)
            }
            None => {
                let qpos = if let Some(terrain) = self.scene.generated_terrain()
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
                    part(&self.nominal_qpos, 0, self.model.qpos()).repeat_dim(0, count)
                };
                let qvel = Tensor::zeros([count, self.model.qvel()], d);
                (qpos, qvel)
            }
        };

        let base_x = part(&base_qpos, 0, 1);
        let base_y = part(&base_qpos, 1, 1);
        let keys = Keys::root(key, d).split(count)?;
        let (qpos, qvel, friction, com, bias, xy_perturbed) = match self.mode {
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
                let xy_perturbed = params.pos[0] > 0.0 || params.pos[1] > 0.0;
                let r = Randomization::sample(
                    &keys,
                    base_qpos,
                    base_qvel,
                    &self.soft_lo,
                    &self.soft_hi,
                    self.model.height_scale as f32,
                    &params,
                )?;
                (r.qpos, r.qvel, r.friction, r.com, r.bias, xy_perturbed)
            }
            Mode::Eval => {
                if let Some(eval_params) = self.events.eval_reset_params() {
                    let mut params = *eval_params;
                    if self.model.has_closed_chain {
                        params.joints = 0.0;
                    }
                    let xy_perturbed = params.pos[0] > 0.0 || params.pos[1] > 0.0;
                    let r = Randomization::sample(
                        &keys,
                        base_qpos,
                        base_qvel,
                        &self.soft_lo,
                        &self.soft_hi,
                        self.model.height_scale as f32,
                        &params,
                    )?;
                    (r.qpos, r.qvel, r.friction, r.com, r.bias, xy_perturbed)
                } else {
                    (
                        base_qpos,
                        base_qvel,
                        Tensor::ones([count], d) * 0.75,
                        Tensor::zeros([count, 3], d),
                        Tensor::zeros([count, joints], d),
                        false,
                    )
                }
            }
        };

        // Re-sample terrain height on GPU after XY perturbation so robots never spawn clipped
        // into slopes, curbs, or stairs.
        let qpos = if xy_perturbed && let Some(terrain) = self.scene.terrain() {
            let h_spawn = terrain.sample_xy_raw(base_x, base_y);
            let h_new = terrain.sample_xy_raw(part(&qpos, 0, 1), part(&qpos, 1, 1));
            let delta_z = match_device(h_new - h_spawn, &qpos.device());
            let nq = qpos.dims()[1];
            cat(vec![
                part(&qpos, 0, 2),
                part(&qpos, 2, 1) + delta_z,
                part(&qpos, 3, nq - 3),
            ])
        } else {
            qpos
        };

        // Append dynamic rigid object DOFs (translated by each world's env origin) when present.
        let (qpos, qvel) = if self.scene.has_dynamic_rigid_objects() {
            let dyn_q_width = self.scene.total_qpos() - self.model.qpos();
            let dyn_v_width = self.scene.total_qvel() - self.model.qvel();
            let origins = self.scene.env_origins(count, &tile_indices[..count]);
            let mut dyn_q_blocks: Vec<(usize, Tensor<2>)> = Vec::new();
            for obj in self.scene.rigid_objects().values() {
                if let Some(s) = obj.slice() {
                    let init_pos =
                        Tensor::from_data(TensorData::new(obj.init_pos().to_vec(), [1, 3]), d);
                    let init_quat =
                        Tensor::from_data(TensorData::new(obj.init_quat().to_vec(), [1, 4]), d)
                            .repeat_dim(0, count);
                    let world_pos = origins.clone() + init_pos;
                    dyn_q_blocks.push((s.qpos_range.start, cat(vec![world_pos, init_quat])));
                }
            }
            dyn_q_blocks.sort_by_key(|(start, _)| *start);
            let mut all_q = Vec::with_capacity(1 + dyn_q_blocks.len());
            all_q.push(qpos);
            all_q.extend(dyn_q_blocks.into_iter().map(|(_, t)| t));
            debug_assert_eq!(
                dyn_q_width,
                all_q[1..].iter().map(|t| t.dims()[1]).sum::<usize>()
            );
            (
                cat(all_q),
                cat(vec![qvel, Tensor::zeros([count, dyn_v_width], d)]),
            )
        } else {
            (qpos, qvel)
        };

        Ok(EnvState {
            qpos,
            qvel,
            warm: Tensor::zeros([count, self.scene.total_qvel()], d),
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
            && let Some(terrain) = self.scene.generated_terrain()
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
        let scene_state = self.scene.reset(
            &fresh.qpos,
            &fresh.qvel,
            self.mode == Mode::Train,
            reset_key.child(rng_salts::RESET_SENSORS),
        )?;
        let obs_key = reset_key.child(rng_salts::RESET_OBS);
        let (raw_frames, reset_fk) =
            self.eval_static_obs(&fresh, &self.commands, &scene_state.data, obs_key)?;
        let histories = self.init_histories_from_frames(raw_frames)?;

        if let Some(progress) = &mut self.terrain_progress {
            progress.reset_all(&fresh.qpos);
        }
        self.state = fresh;
        self.action_state = action_state;
        self.scene_state = scene_state;
        self.dr = dr;
        self.histories = histories;
        self.provenance = StepProvenance {
            prev_scene: None,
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
        reset_key: Key,
    ) -> Result<(ObsBatch, Option<Key>)> {
        if !done_vec.iter().any(|&d| d) {
            return Ok((self.obs_batch_from_buffers(), None));
        }

        let all_done = done_vec.iter().all(|&d| d);
        let can_splice_all = all_done || self.supports_gpu_reset_pool_splice();
        let use_reset_pool =
            !self.has_custom_reset_events() && can_splice_all && self.reset_pool.is_some();

        let startup = *self.events.startup_params();
        let preserve_custom = self.has_custom_startup_events();

        let reset_obs_key = if use_reset_pool {
            let pool_obs_key = self.splice_from_reset_pool(mask, Some(done_vec), all_done)?;
            if let Some(progress) = &mut self.terrain_progress {
                progress.splice_reset(mask, &self.state.qpos);
            }
            pool_obs_key
        } else {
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
            self.scene_state = self.scene.reset_subset(
                &self.state.qpos,
                &self.state.qvel,
                done_vec,
                self.mode == Mode::Train,
                reset_key.child(rng_salts::RESET_SENSORS),
                self.scene_state.clone(),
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
                &self.scene_state.data,
                reset_obs_key,
            )?;
            let fresh_histories = self.init_histories_from_frames(raw_frames)?;
            self.histories = Self::splice_histories(&self.histories, mask, &fresh_histories);
            self.provenance.last_fk = reset_fk;

            if let Some(progress) = &mut self.terrain_progress {
                progress.splice_reset(mask, &self.state.qpos);
            }
            reset_obs_key
        };

        Ok((self.obs_batch_from_buffers(), Some(reset_obs_key)))
    }
}
