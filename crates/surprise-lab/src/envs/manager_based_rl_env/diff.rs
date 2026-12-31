//! First-order differentiable BPTT tape, state cotangent, and VJP implementation.

use super::{
    Domain, ManagerBasedRlEnv, Physics, PhysicsBackend, PhysicsDr, RewardEval, fk_to_leaves,
    rng_salts, sanitize, splice_tensor_2, to_engine_dr,
};
use crate::envs::env_state::EnvState;
use crate::envs::env_view::{DetachedStepCache, KinematicsLeaves};
use crate::envs::vec_env::{DiffVecEnv, Mode, ObsBatch, StepGrads, StepOutput};
use crate::error::{Error, Result};
use crate::managers::action_manager::ActionState;
use crate::managers::command_manager::CommandSnapshot;
use crate::scene::{SceneData, SceneState};
use crate::utils::geometry::cat;
use burn::tensor::{Bool, Device, Gradients, Tensor};
use std::collections::BTreeMap;
use surprise_kernel::random::Key;

fn leaf<const D: usize>(t: &Tensor<D>) -> Tensor<D> {
    t.clone().inner().autodiff().require_grad()
}

fn gradient_opt<const D: usize>(t: &Tensor<D>, g: Option<&Gradients>) -> Tensor<D> {
    g.and_then(|grads| t.grad(grads))
        .unwrap_or_else(|| t.zeros_like().inner())
}

fn dot<const D: usize>(lhs: Tensor<D>, rhs: Tensor<D>) -> Tensor<1> {
    (lhs * rhs).sum()
}

fn fk_to_diff_leaves(fk: &surprise_engine::Kinematics) -> KinematicsLeaves {
    KinematicsLeaves {
        xpos: leaf(&fk.xpos),
        xquat: leaf(&fk.xquat),
        cvel: leaf(&fk.cvel),
        subtree_com: leaf(&fk.subtree_com),
    }
}

/// Optional cotangent components on forward-kinematics outputs `(xpos, xquat, cvel, subtree_com)`.
struct FkGrads {
    xpos: Option<Tensor<3>>,
    xquat: Option<Tensor<3>>,
    cvel: Option<Tensor<3>>,
    subtree_com: Option<Tensor<3>>,
}

impl FkGrads {
    fn from_autodiff(leaves: &KinematicsLeaves, grads: Option<&Gradients>) -> Self {
        Self {
            xpos: grads.and_then(|g| leaves.xpos.grad(g)),
            xquat: grads.and_then(|g| leaves.xquat.grad(g)),
            cvel: grads.and_then(|g| leaves.cvel.grad(g)),
            subtree_com: grads.and_then(|g| leaves.subtree_com.grad(g)),
        }
    }

    fn is_empty(&self) -> bool {
        self.xpos.is_none()
            && self.xquat.is_none()
            && self.cvel.is_none()
            && self.subtree_com.is_none()
    }

    fn add_tensor(dst: &mut Option<Tensor<3>>, src: Option<Tensor<3>>) {
        if let Some(g) = src {
            *dst = Some(match dst.take() {
                Some(acc) => acc + g,
                None => g,
            });
        }
    }

    fn add_assign(&mut self, other: Self) {
        Self::add_tensor(&mut self.xpos, other.xpos);
        Self::add_tensor(&mut self.xquat, other.xquat);
        Self::add_tensor(&mut self.cvel, other.cvel);
        Self::add_tensor(&mut self.subtree_com, other.subtree_com);
    }
}

fn mask_rows_zero(mask: &Tensor<1, Bool>, t: &Tensor<2>) -> Tensor<2> {
    let rows = mask.clone().unsqueeze_dim::<2>(1).expand(t.dims());
    t.clone().mask_fill(rows, 0.0)
}

/// Folds a stacked observation gradient (`[N, L * D]`) together with contiguous pending gradients
/// from future steps (`pending`: `[N, (L - 1) * D]`, oldest-to-newest) into:
/// - `d_current_frame`: total sensitivity on the current frame `f_t` (`[N, D]`)
/// - `next_pending`: updated contiguous pending gradients `[N, (L - 1) * D]` for frames
///   `[f_{t-(L-1)} .. f_{t-1}]`
///
/// When `was_reset` is `Some(mask)`, worlds where `mask[i]` is true had all `L` history slots
/// filled with `f_t` via [`ObsHistory::reset`], so all `L` slices accumulate into `f_t` and
/// their carried `next_pending` slices are zeroed out.
pub(super) fn fold_history_grad(
    stacked_grad: Option<&Tensor<2>>,
    pending: Option<Tensor<2>>,
    history_len: usize,
    frame_dim: usize,
    was_reset: Option<&Tensor<1, Bool>>,
    num_envs: usize,
    device: &Device,
) -> (Option<Tensor<2>>, Option<Tensor<2>>) {
    if history_len <= 1 {
        return (stacked_grad.cloned(), None);
    }
    let slots = history_len - 1;
    let pend_cols = slots * frame_dim;
    let pending = pending.filter(|p| p.dims() == [num_envs, pend_cols]);
    if stacked_grad.is_none() && pending.is_none() {
        return (None, None);
    }

    if let Some((d_frame, next_pending)) = surprise_kernel::history::fold_history_grad_metal(
        stacked_grad,
        pending.as_ref(),
        was_reset,
        history_len,
        frame_dim,
        num_envs,
    ) {
        return (Some(d_frame), Some(next_pending));
    }

    // Generic Burn fallback (CPU / Flex / autodiff-tracked inputs).
    let zero_frame = || Tensor::zeros([num_envs, frame_dim], device);
    let newest_pending = pending
        .as_ref()
        .map(|p| p.clone().slice_dim(1, (slots - 1) * frame_dim..pend_cols));
    let older_pending = (slots > 1)
        .then(|| {
            pending
                .as_ref()
                .map(|p| p.clone().slice_dim(1, 0..(slots - 1) * frame_dim))
        })
        .flatten();

    let (d_current, next_pending) = match stacked_grad {
        Some(grad) => {
            let mut d_frame = grad
                .clone()
                .slice_dim(1, slots * frame_dim..history_len * frame_dim);
            if let Some(p) = &newest_pending {
                d_frame = d_frame + p.clone();
            }

            let mut np = grad.clone().slice_dim(1, 0..pend_cols);
            if let Some(older) = &older_pending {
                let first = np.clone().slice_dim(1, 0..frame_dim);
                let rest = np.slice_dim(1, frame_dim..pend_cols) + older.clone();
                np = cat(vec![first, rest]);
            }

            if let Some(reset_mask) = was_reset {
                let mut reset_sum = grad.clone().slice_dim(1, 0..frame_dim);
                for slot in 1..history_len {
                    reset_sum = reset_sum
                        + grad
                            .clone()
                            .slice_dim(1, slot * frame_dim..(slot + 1) * frame_dim);
                }
                if let Some(p) = &pending {
                    for slot in 0..slots {
                        reset_sum = reset_sum
                            + p.clone()
                                .slice_dim(1, slot * frame_dim..(slot + 1) * frame_dim);
                    }
                }
                d_frame = splice_tensor_2(reset_mask, &reset_sum, d_frame);
                np = mask_rows_zero(reset_mask, &np);
            }

            (Some(d_frame), np)
        }
        None => {
            let mut d_frame = newest_pending;
            let mut np = match older_pending {
                Some(older) => cat(vec![zero_frame(), older]),
                None => zero_frame(),
            };
            if let Some(reset_mask) = was_reset {
                let mut reset_sum = d_frame.clone().unwrap_or_else(zero_frame);
                if let Some(p) = &pending {
                    for slot in 0..slots.saturating_sub(1) {
                        reset_sum = reset_sum
                            + p.clone()
                                .slice_dim(1, slot * frame_dim..(slot + 1) * frame_dim);
                    }
                }
                d_frame = Some(match d_frame {
                    Some(cur) => splice_tensor_2(reset_mask, &reset_sum, cur),
                    None => reset_sum,
                });
                np = mask_rows_zero(reset_mask, &np);
            }
            (d_frame, np)
        }
    };

    (d_current, Some(next_pending))
}

/// Pre-step sensor snapshot and RNG key recorded right after physics so `obs_vjp` can
/// differentiate kinematic IMU readings back through the previous step's velocity.
#[derive(Clone)]
pub(super) struct PrevSceneStep {
    pub(super) state: SceneState,
    pub(super) key: Key,
}

/// Mask and observation RNG key of the most recent reset applied to the current state.
#[derive(Clone)]
pub(super) struct LastReset {
    pub(super) mask: Tensor<1, Bool>,
    pub(super) obs_key: Key,
}

/// Coupled step-to-step provenance carried between forward steps and BPTT `obs_vjp`.
#[derive(Clone)]
pub(super) struct StepProvenance {
    pub(super) prev_scene: Option<PrevSceneStep>,
    pub(super) last_fk: Option<surprise_engine::Kinematics>,
    pub(super) last_obs_key: Key,
    pub(super) last_reset: Option<LastReset>,
}

impl StepProvenance {
    pub(super) fn new(seed: u64) -> Self {
        Self {
            prev_scene: None,
            last_fk: None,
            last_obs_key: Key::seed(seed),
            last_reset: None,
        }
    }

    pub(super) fn set_reset(&mut self, mask: Tensor<1, Bool>, obs_key: Key) {
        self.last_reset = Some(LastReset { mask, obs_key });
    }

    pub(super) fn merge_reset(&mut self, mask: &Tensor<1, Bool>, obs_key: Key) {
        let merged = match self.last_reset.take() {
            Some(prev) => prev.mask.bool_or(mask.clone()),
            None => mask.clone(),
        };
        self.last_reset = Some(LastReset {
            mask: merged,
            obs_key,
        });
    }

    pub(super) fn clear_reset(&mut self) {
        self.last_reset = None;
    }

    pub(super) fn reset_mask(&self) -> Option<&Tensor<1, Bool>> {
        self.last_reset.as_ref().map(|r| &r.mask)
    }

    pub(super) fn has_distinct_reset_obs_key(&self) -> bool {
        self.last_reset
            .as_ref()
            .is_some_and(|r| r.obs_key != self.last_obs_key)
    }
}

/// Differentiable state cotangent carried backward across time steps in [`ManagerBasedRlEnv`].
#[derive(Clone)]
pub struct ManagerBasedCotangent {
    qpos: Tensor<2>,
    qvel: Tensor<2>,
    previous: Tensor<2>,
    prev_previous: Tensor<2>,
    action_delay_grad: Vec<Tensor<2>>,
    action_filter_grad: Tensor<2>,
    /// Contiguous pending observation history frame gradients `[N, (L - 1) * D]`
    /// (oldest-to-newest) keyed by observation group name (for any group with `history_len > 1`).
    history_grads: BTreeMap<String, Tensor<2>>,
    /// Per-IMU world-frame previous linear velocity gradients `[N, 3]` carried from step `t + 1`'s
    /// `obs_vjp` (`ImuLinAcc`) back into step `t`'s `prev_state` kinematics.
    imu_prev_vel_grad: BTreeMap<String, Tensor<2>>,
}

impl ManagerBasedCotangent {
    /// Generalized position cotangent `[num_envs, nq]`.
    #[must_use]
    pub fn qpos(&self) -> &Tensor<2> {
        &self.qpos
    }

    /// Generalized velocity cotangent `[num_envs, nv]`.
    #[must_use]
    pub fn qvel(&self) -> &Tensor<2> {
        &self.qvel
    }

    fn leaves(s: &EnvState) -> EnvState {
        EnvState {
            qpos: leaf(&s.qpos),
            qvel: leaf(&s.qvel),
            previous: leaf(&s.previous),
            prev_previous: leaf(&s.prev_previous),
            ..s.clone()
        }
    }

    fn contribute_action(&self, act: &ActionState, done: &Tensor<1, Bool>) -> Tensor<1> {
        let mut obj = dot(
            act.last_filtered.clone(),
            mask_rows_zero(done, &self.action_filter_grad),
        );
        for (buf_t, dbuf) in act.delay_buffer.iter().zip(self.action_delay_grad.iter()) {
            obj = obj + dot(buf_t.clone(), mask_rows_zero(done, dbuf));
        }
        obj
    }
}

/// Tape recorded by [`ManagerBasedRlEnv::step_diff`] for [`DiffVecEnv::step_vjp`] and
/// [`DiffVecEnv::obs_vjp`].
pub struct ManagerBasedRlEnvTape<T> {
    prev_state: EnvState,
    prev_action_state: ActionState,
    prev_scene_state: SceneState,
    prev_scene_data: SceneData,
    next_scene_data: SceneData,
    prev_command_snap: BTreeMap<String, CommandSnapshot>,
    post_command_snap: BTreeMap<String, CommandSnapshot>,
    base_ctrl: Option<Tensor<2>>,
    raw_action: Tensor<2>,
    ctrl: Tensor<2>,
    reached: Physics,
    physics_tape: T,
    dr: Option<PhysicsDr>,
    done: Tensor<1, Bool>,
    pub(super) prev_provenance: StepProvenance,
    pub(super) reached_fk: Option<surprise_engine::Kinematics>,
    detached_cache: DetachedStepCache,
    step_key: Key,
}

impl<B: PhysicsBackend> ManagerBasedRlEnv<B> {
    fn accumulate_fk_vjp(
        &self,
        phys: &Physics,
        domain: &Domain,
        fk: &surprise_engine::Kinematics,
        grads: FkGrads,
        d_qpos: &mut Tensor<2>,
        d_qvel: &mut Tensor<2>,
    ) -> Result<()> {
        if grads.is_empty() {
            return Ok(());
        }
        let fk_grad = surprise_engine::Kinematics {
            qpos: fk.qpos.zeros_like().inner(),
            xpos: grads.xpos.unwrap_or_else(|| fk.xpos.zeros_like().inner()),
            xquat: grads.xquat.unwrap_or_else(|| fk.xquat.zeros_like().inner()),
            cvel: grads.cvel.unwrap_or_else(|| fk.cvel.zeros_like().inner()),
            subtree_com: grads
                .subtree_com
                .unwrap_or_else(|| fk.subtree_com.zeros_like().inner()),
        };
        let (dq_fk, dv_fk) = self
            .backend
            .kinematics_vjp(phys, domain, &fk_grad)?
            .ok_or_else(|| {
                Error::Invalid("backend returned kinematics without kinematics_vjp".into())
            })?;
        *d_qpos = d_qpos.clone() + dq_fk;
        *d_qvel = d_qvel.clone() + dv_fk;
        Ok(())
    }

    fn group_needs_reset_obs_splice(
        &self,
        group_name: &str,
        grp_corruption: bool,
        distinct_reset_key: bool,
    ) -> bool {
        // Additive observation noise only affects derivatives when a term also clips;
        // otherwise d/dx(scale * (obs + eps)) is independent of eps.
        let has_clipped_noise = self
            .obs
            .group(group_name)
            .is_some_and(|g| g.terms.iter().any(|t| t.noise > 0.0 && t.clip.is_some()));
        self.mode == Mode::Train
            && self.obs.enable_corruption()
            && grp_corruption
            && has_clipped_noise
            && distinct_reset_key
    }
}

impl<B: PhysicsBackend> DiffVecEnv for ManagerBasedRlEnv<B> {
    type Tape = ManagerBasedRlEnvTape<B::Tape>;
    type StateCotangent = ManagerBasedCotangent;

    fn step_diff(&mut self, actions: &Tensor<2>) -> Result<(StepOutput, Self::Tape)> {
        if self.reward_eval == RewardEval::Skipped {
            return Err(Error::UnsupportedDiffFeature {
                feature: "RewardEval::Skipped",
                reason: "differentiable step_diff requires RewardEval::Enabled so forward rewards and VJP stay consistent",
            });
        }
        if self.skip_obs_group.is_some() {
            return Err(Error::UnsupportedDiffFeature {
                feature: "skip_obs_group",
                reason: "differentiable step_diff requires all observation groups to be active",
            });
        }
        if self.scene.has_delayed_imu() {
            return Err(Error::UnsupportedDiffFeature {
                feature: "Imu(delay_steps > 0)",
                reason: "delayed IMU BPTT cotangent buffering is not yet implemented; set delay_steps: 0 for differentiable training",
            });
        }
        let step_key = self.next_step_key();
        let prev_state = self.state.detached();
        let prev_action_state = self.action_state.clone();
        let prev_scene_state = self.scene_state.detached();
        let prev_scene_data = self.scene_state.data.detached();
        let prev_command_snap = self.commands.snapshot();
        let base_ctrl = self
            .base_controller
            .as_ref()
            .and_then(|bc| bc.current_base_ctrl().map(|t| t.clone().inner()));
        let mut prev_provenance = self.provenance.clone();
        if self.obs.has_fused_evaluator() {
            prev_provenance.last_fk = None;
        }
        let dr = to_engine_dr(self.dr.as_ref());
        let domain = Domain {
            friction: prev_state.friction.clone(),
            com: prev_state.com.clone(),
        };
        let phys = Physics {
            qpos: prev_state.qpos.clone(),
            qvel: prev_state.qvel.clone(),
            warm: prev_state.warm.clone(),
        };
        let (ctrl, next_action_state) =
            self.actions
                .process_with_base(&prev_action_state, actions, base_ctrl.as_ref())?;
        let (step_res, physics_tape) =
            self.backend
                .step_with_dr(&phys, &ctrl, &domain, dr.as_ref())?;
        let reached = step_res.state.clone();
        let finished =
            self.finish_step(actions, &ctrl, next_action_state, step_res, step_key, true)?;
        let post_command_snap = finished.post_cmd_snap.ok_or_else(|| {
            Error::Invalid("missing post-step command snapshot in step_diff".into())
        })?;
        let tape = ManagerBasedRlEnvTape {
            prev_state,
            prev_action_state,
            prev_scene_state,
            prev_scene_data,
            next_scene_data: finished.next_scene_data,
            prev_command_snap,
            post_command_snap,
            base_ctrl,
            raw_action: actions.clone(),
            ctrl: ctrl.inner().autodiff(),
            reached,
            physics_tape,
            dr,
            done: finished.done,
            prev_provenance,
            reached_fk: finished.reached_fk,
            detached_cache: finished.detached_cache,
            step_key,
        };
        Ok((finished.out, tape))
    }

    fn step_vjp(
        &self,
        tape: &Self::Tape,
        grads: &StepGrads,
        next_state_grad: Option<&Self::StateCotangent>,
    ) -> Result<(Tensor<2>, Self::StateCotangent)> {
        let domain = Domain {
            friction: tape.prev_state.friction.clone(),
            com: tape.prev_state.com.clone(),
        };
        let fk_raw = if self.needs_kinematics {
            match &tape.reached_fk {
                Some(fk) => Some(fk.clone()),
                None => self.backend.kinematics(&tape.reached, &domain)?,
            }
        } else {
            None
        };

        let prev_commands = self.commands.at_snapshot(&tape.prev_command_snap)?;
        let raw_next = Self::advance_state(
            &tape.prev_state,
            &tape.raw_action,
            (
                tape.reached.qpos.clone(),
                tape.reached.qvel.clone(),
                tape.reached.warm.clone(),
            ),
        );
        let step_obs_key = tape.step_key.child(rng_salts::STEP_OBS);
        let step_sensor_key = tape.step_key.child(rng_salts::STEP_SENSORS);
        let raw_fk_leaves = fk_raw.as_ref().map(fk_to_leaves);
        let fused_rew_vjp = if self.rewards.has_fused_evaluator() {
            let raw_reward_view = self.make_view(
                &tape.prev_state,
                &raw_next,
                &tape.raw_action,
                &tape.ctrl,
                &prev_commands,
                Some(&tape.next_scene_data),
                step_obs_key,
                raw_fk_leaves.as_ref(),
                true,
            );
            self.rewards.compute_vjp(
                &raw_reward_view,
                Some(self.curriculum.reward_multipliers()),
                &grads.d_reward,
            )?
        } else {
            None
        };

        let post_commands = if grads.d_obs.is_empty() {
            None
        } else {
            Some(self.commands.at_snapshot(&tape.post_command_snap)?)
        };

        let has_imu_carry = next_state_grad.is_some_and(|c| !c.imu_prev_vel_grad.is_empty());
        let fused_post_obs = if !grads.d_obs.is_empty()
            && !has_imu_carry
            && fused_rew_vjp.is_some()
            && self.obs.has_fused_evaluator()
            && !self.scene.has_differentiable_kinematics()
            && let Some(cmds) = &post_commands
        {
            let mut d_frames: BTreeMap<String, Tensor<2>> = BTreeMap::new();
            let mut carried_fast: BTreeMap<String, Tensor<2>> = BTreeMap::new();
            for group_name in self.obs.group_names() {
                let Some(grp) = self.obs.group(group_name) else {
                    continue;
                };
                let mut carried = next_state_grad
                    .and_then(|c| c.history_grads.get(group_name))
                    .map(|p| mask_rows_zero(&tape.done, p));
                if let Some(d_grp) = grads.d_obs.get(group_name) {
                    if grp.history_len <= 1 {
                        d_frames.insert(group_name.clone(), d_grp.clone().inner());
                    } else {
                        let slots = grp.history_len - 1;
                        let pend_cols = slots * grp.step_dim;
                        let d_newest = d_grp.clone().slice_dim(1, pend_cols..grp.total_dim).inner();
                        let d_older = d_grp.clone().slice_dim(1, 0..pend_cols);
                        d_frames.insert(group_name.clone(), d_newest);
                        carried = Some(match carried {
                            Some(prev) => prev + d_older,
                            None => d_older,
                        });
                    }
                }
                if let Some(c) = carried {
                    carried_fast.insert(group_name.clone(), c);
                }
            }
            let raw_post_view = self.make_view(
                &raw_next,
                &raw_next,
                &tape.raw_action,
                &tape.ctrl,
                cmds,
                Some(&tape.next_scene_data),
                step_obs_key,
                raw_fk_leaves.as_ref(),
                false,
            );
            self.obs
                .compute_vjp(&raw_post_view, &d_frames)?
                .map(|v| (v, carried_fast))
        } else {
            None
        };

        let (
            mut d_qpos,
            mut d_qvel,
            mut d_action_direct,
            d_ctrl_direct,
            s_qpos_grad,
            s_qvel_grad,
            mut s_prev_grad,
            s_prev_prev_grad,
            carried_history_grads,
        ) = if !has_imu_carry
            && (grads.d_obs.is_empty() || fused_post_obs.is_some())
            && let Some(fused) = fused_rew_vjp
        {
            // Pure analytical fast path: zero Burn autodiff graph construction or backward pass.
            let (fused_obs_opt, carried_history_grads) = match fused_post_obs {
                Some((obs_vjp, carried)) => (Some(obs_vjp), carried),
                None => {
                    let mut carried_history_grads: BTreeMap<String, Tensor<2>> = BTreeMap::new();
                    if let Some(carry) = next_state_grad {
                        for group_name in self.obs.group_names() {
                            if let Some(pending) = carry.history_grads.get(group_name) {
                                carried_history_grads.insert(
                                    group_name.clone(),
                                    mask_rows_zero(&tape.done, pending),
                                );
                            }
                        }
                    }
                    (None, carried_history_grads)
                }
            };

            let mut d_qpos = fused.d_qpos;
            let mut d_qvel = tape.reached.qvel.zeros_like();
            let mut d_action_direct = fused.d_action;
            let d_ctrl_direct = tape.ctrl.zeros_like();

            let mut fk_grads = FkGrads {
                xpos: Some(fused.d_xpos.inner()),
                xquat: Some(fused.d_xquat.inner()),
                cvel: Some(fused.d_cvel.inner()),
                subtree_com: Some(fused.d_subtree_com.inner()),
            };

            if let Some(obs_vjp) = fused_obs_opt {
                d_qpos = d_qpos + obs_vjp.d_qpos;
                d_qvel = d_qvel + obs_vjp.d_qvel;
                d_action_direct = d_action_direct + obs_vjp.d_previous;
                fk_grads.add_assign(FkGrads {
                    xpos: obs_vjp.d_xpos.map(Tensor::inner),
                    xquat: obs_vjp.d_xquat.map(Tensor::inner),
                    cvel: obs_vjp.d_cvel.map(Tensor::inner),
                    subtree_com: obs_vjp.d_subtree_com.map(Tensor::inner),
                });
            }

            if let Some(fk) = &fk_raw {
                self.accumulate_fk_vjp(
                    &tape.reached,
                    &domain,
                    fk,
                    fk_grads,
                    &mut d_qpos,
                    &mut d_qvel,
                )?;
            }

            (
                d_qpos,
                d_qvel,
                d_action_direct,
                d_ctrl_direct,
                tape.prev_state.qpos.zeros_like(),
                tape.prev_state.qvel.zeros_like(),
                fused.d_prev_action,
                tape.prev_state.prev_previous.zeros_like(),
                carried_history_grads,
            )
        } else {
            let s = ManagerBasedCotangent::leaves(&tape.prev_state);
            let a = leaf(&tape.raw_action);
            let ctrl_leaf = leaf(&tape.ctrl);
            let q = leaf(&tape.reached.qpos);
            let v = leaf(&tape.reached.qvel);
            let next =
                Self::advance_state(&s, &a, (q.clone(), v.clone(), tape.reached.warm.clone()));

            let prev_imu_vels = if self.scene.has_differentiable_kinematics() {
                Some(self.scene.eval_imu_lin_vels(&s.qpos, &s.qvel))
            } else {
                None
            };
            let next_scene_data = if self.scene.has_differentiable_kinematics() {
                self.scene.recompute_kinematic_readings(
                    &tape.prev_scene_state,
                    &next.qpos,
                    &next.qvel,
                    &tape.next_scene_data,
                    prev_imu_vels.as_ref(),
                    self.mode == Mode::Train,
                    step_sensor_key,
                )?
            } else {
                tape.next_scene_data.clone()
            };

            let fk_diff_leaves = fk_raw.as_ref().map(fk_to_diff_leaves);
            let fk_ref = fk_diff_leaves.as_ref();

            let mut objective: Option<Tensor<1>> = if fused_rew_vjp.is_none() {
                let reward_view = self
                    .make_view(
                        &s,
                        &next,
                        &a,
                        &ctrl_leaf,
                        &prev_commands,
                        Some(&next_scene_data),
                        step_obs_key,
                        fk_ref,
                        true,
                    )
                    .with_detached_cache(tape.detached_cache.clone());
                let rew_out = self.rewards.compute(
                    &reward_view,
                    Some(self.curriculum.reward_multipliers()),
                    false,
                )?;
                let rew = sanitize(rew_out.total);
                Some(dot(rew, grads.d_reward.clone().inner()))
            } else {
                None
            };

            // Evaluate ONLY observation groups present in `grads.d_obs` and carry generalized
            // history gradients for every group with `history_len > 1`.
            let post_obs_view = post_commands.as_ref().map(|cmds| {
                self.make_view(
                    &next,
                    &next,
                    &a,
                    &ctrl_leaf,
                    cmds,
                    Some(&next_scene_data),
                    step_obs_key,
                    fk_ref,
                    false,
                )
            });

            let mut carried_history_grads: BTreeMap<String, Tensor<2>> = BTreeMap::new();
            for (idx, group_name) in self.obs.group_names().iter().enumerate() {
                let Some(grp) = self.obs.group(group_name) else {
                    continue;
                };
                let mut carried: Option<Tensor<2>> = next_state_grad
                    .and_then(|c| c.history_grads.get(group_name))
                    .map(|pending| mask_rows_zero(&tape.done, pending));

                if let Some(d_grp) = grads.d_obs.get(group_name)
                    && let Some(obs_view) = &post_obs_view
                {
                    let (d_newest, d_older) = if grp.history_len <= 1 {
                        (d_grp.clone().inner(), None)
                    } else {
                        let pend_cols = (grp.history_len - 1) * grp.step_dim;
                        (
                            d_grp.clone().slice_dim(1, pend_cols..grp.total_dim).inner(),
                            Some(d_grp.clone().slice_dim(1, 0..pend_cols)),
                        )
                    };
                    let grp_key = step_obs_key.child(u32::try_from(idx)?);
                    let obs_dot = self
                        .obs
                        .compute_group_vjp_dot(group_name, obs_view, grp_key, d_newest)?;
                    objective = Some(match objective {
                        Some(acc) => acc + obs_dot,
                        None => obs_dot,
                    });
                    if let Some(older) = d_older {
                        carried = Some(match carried {
                            Some(prev) => prev + older,
                            None => older,
                        });
                    }
                }

                if let Some(c) = carried {
                    carried_history_grads.insert(group_name.clone(), c);
                }
            }

            // Carry step `t + 1` `obs_vjp` (`ImuLinAcc`) previous-velocity sensitivity back into
            // step `t`'s `prev_state` IMU linear velocity `v_imu(s.qpos, s.qvel)`.
            if let Some(carry) = next_state_grad
                && !carry.imu_prev_vel_grad.is_empty()
                && let Some(prev_vels) = &prev_imu_vels
            {
                for (name, d_prev_vel) in &carry.imu_prev_vel_grad {
                    if let Some(v_prev) = prev_vels.get(name) {
                        let term = dot(v_prev.clone(), mask_rows_zero(&tape.done, d_prev_vel));
                        objective = Some(match objective {
                            Some(acc) => acc + term,
                            None => term,
                        });
                    }
                }
            }

            let direct = objective.and_then(|o| o.is_tracked().then(|| o.backward()));
            let mut d_qpos = gradient_opt(&q, direct.as_ref());
            let mut d_qvel = gradient_opt(&v, direct.as_ref());
            let mut d_action_direct = gradient_opt(&a, direct.as_ref());
            let d_ctrl_direct = gradient_opt(&ctrl_leaf, direct.as_ref());
            let s_qpos_grad = gradient_opt(&s.qpos, direct.as_ref());
            let s_qvel_grad = gradient_opt(&s.qvel, direct.as_ref());
            let mut s_prev_grad = gradient_opt(&s.previous, direct.as_ref());
            let s_prev_prev_grad = gradient_opt(&s.prev_previous, direct.as_ref());

            if let Some((fk, leaves)) = fk_raw.as_ref().zip(fk_diff_leaves.as_ref()) {
                let mut fk_grads = FkGrads::from_autodiff(leaves, direct.as_ref());
                if let Some(fused) = fused_rew_vjp {
                    d_qpos = d_qpos + fused.d_qpos;
                    d_action_direct = d_action_direct + fused.d_action;
                    s_prev_grad = s_prev_grad + fused.d_prev_action;
                    fk_grads.add_assign(FkGrads {
                        xpos: Some(fused.d_xpos.inner()),
                        xquat: Some(fused.d_xquat.inner()),
                        cvel: Some(fused.d_cvel.inner()),
                        subtree_com: Some(fused.d_subtree_com.inner()),
                    });
                }
                self.accumulate_fk_vjp(
                    &tape.reached,
                    &domain,
                    fk,
                    fk_grads,
                    &mut d_qpos,
                    &mut d_qvel,
                )?;
            } else if let Some(fused) = fused_rew_vjp {
                d_qpos = d_qpos + fused.d_qpos;
                d_action_direct = d_action_direct + fused.d_action;
                s_prev_grad = s_prev_grad + fused.d_prev_action;
            }

            (
                d_qpos,
                d_qvel,
                d_action_direct,
                d_ctrl_direct,
                s_qpos_grad,
                s_qvel_grad,
                s_prev_grad,
                s_prev_prev_grad,
                carried_history_grads,
            )
        };

        // Carry masked state cotangent from step `t + 1` analytically (`next.qpos = q`,
        // `next.qvel = v`, `next.previous = a`).
        if let Some(carry) = next_state_grad {
            d_qpos = d_qpos + mask_rows_zero(&tape.done, &carry.qpos);
            d_qvel = d_qvel + mask_rows_zero(&tape.done, &carry.qvel);
            d_action_direct = d_action_direct + mask_rows_zero(&tape.done, &carry.previous);
            s_prev_grad = s_prev_grad + mask_rows_zero(&tape.done, &carry.prev_previous);
        }

        let (dq_in, dv_in, d_ctrl_phys) = self.backend.vjp_with_dr(
            &tape.physics_tape,
            &domain,
            tape.dr.as_ref(),
            &d_qpos,
            &d_qvel,
        )?;
        let d_ctrl = d_ctrl_phys + d_ctrl_direct;

        // Backpropagate through ActionManager: analytical fast path when stateless (no delay or
        // low-pass filter), otherwise full Burn autodiff through delay ring & EMA filter.
        let (d_action, action_filter_grad, action_delay_grad) = if self.actions.is_direct_linear() {
            let d_act_ctrl = self.actions.vjp_direct_with_base(
                &tape.raw_action,
                tape.base_ctrl.as_ref(),
                &d_ctrl,
            )?;
            let action_filter_grad = tape.prev_action_state.last_filtered.zeros_like().inner();
            let action_delay_grad = tape
                .prev_action_state
                .delay_buffer
                .iter()
                .map(|b| b.zeros_like().inner())
                .collect();
            (
                d_action_direct + d_act_ctrl,
                action_filter_grad,
                action_delay_grad,
            )
        } else {
            let a_ctrl = leaf(&tape.raw_action);
            let act_leaves = ActionState {
                last_filtered: leaf(&tape.prev_action_state.last_filtered),
                delay_buffer: tape
                    .prev_action_state
                    .delay_buffer
                    .iter()
                    .map(leaf)
                    .collect(),
                world_delays: tape.prev_action_state.world_delays.clone(),
            };
            let (ctrl, next_act_state) =
                self.actions
                    .process_with_base(&act_leaves, &a_ctrl, tape.base_ctrl.as_ref())?;
            let mut control_obj = dot(ctrl, d_ctrl.inner());
            if let Some(carry) = next_state_grad {
                control_obj = control_obj + carry.contribute_action(&next_act_state, &tape.done);
            }
            let control = control_obj.is_tracked().then(|| control_obj.backward());

            let d_action = d_action_direct + gradient_opt(&a_ctrl, control.as_ref());
            let action_filter_grad = gradient_opt(&act_leaves.last_filtered, control.as_ref());
            let action_delay_grad = act_leaves
                .delay_buffer
                .iter()
                .map(|b| gradient_opt(b, control.as_ref()))
                .collect();
            (d_action, action_filter_grad, action_delay_grad)
        };

        let state_grad = ManagerBasedCotangent {
            qpos: s_qpos_grad + dq_in,
            qvel: s_qvel_grad + dv_in,
            previous: s_prev_grad,
            prev_previous: s_prev_prev_grad,
            action_delay_grad,
            action_filter_grad,
            history_grads: carried_history_grads,
            imu_prev_vel_grad: BTreeMap::new(),
        };
        Ok((d_action, state_grad))
    }

    fn obs_vjp(
        &self,
        tape: &Self::Tape,
        d_obs: &ObsBatch,
        mut state_grad: Self::StateCotangent,
    ) -> Result<Self::StateCotangent> {
        // Fold generalized history gradients for EVERY group that has either an incoming
        // `d_obs` entry or pending `history_grads` from future steps (zero work on untouched groups).
        let mut active_groups: Vec<(usize, &str, bool, Tensor<2>)> = Vec::new();
        for (idx, group_name) in self.obs.group_names().iter().enumerate() {
            let Some(grp) = self.obs.group(group_name) else {
                continue;
            };
            let incoming = d_obs.get(group_name);
            let pending = state_grad.history_grads.remove(group_name);
            if incoming.is_none() && pending.is_none() {
                continue;
            }
            let (d_frame, next_pending) = fold_history_grad(
                incoming,
                pending,
                grp.history_len,
                grp.step_dim,
                tape.prev_provenance.reset_mask(),
                self.num_envs,
                &self.device,
            );
            if let Some(np) = next_pending {
                state_grad.history_grads.insert(group_name.clone(), np);
            }
            if let Some(d_f) = d_frame {
                active_groups.push((idx, group_name.as_str(), grp.enable_corruption, d_f));
            }
        }

        if active_groups.is_empty() {
            return Ok(state_grad);
        }

        let any_obs_needs_kin = active_groups
            .iter()
            .any(|(_, name, _, _)| self.obs.group(name).is_some_and(|g| g.needs_kinematics));
        let prev_phys = Physics {
            qpos: tape.prev_state.qpos.clone(),
            qvel: tape.prev_state.qvel.clone(),
            warm: tape.prev_state.warm.clone(),
        };
        let prev_domain = Domain {
            friction: tape.prev_state.friction.clone(),
            com: tape.prev_state.com.clone(),
        };
        let prev_commands = self.commands.at_snapshot(&tape.prev_command_snap)?;
        let zero_act = Tensor::zeros([self.num_envs, self.actions.action_dim()], &self.device);
        let zero_ctrl = Tensor::zeros([self.num_envs, self.actions.num_actuators()], &self.device);

        // Pure analytical zero-autodiff obs_vjp fast path when fused evaluator is attached.
        // Defer full-body `prev_fk_raw` computation until actually needed (e.g., `FusedTrackingObs::vjp`
        // folds torso orientation gradients analytically via `torso_chain` and never touches `fk`).
        let distinct_reset_key = tape.prev_provenance.has_distinct_reset_obs_key();
        let any_needs_reset_splice = active_groups.iter().any(|(_, group_name, grp_corr, _)| {
            self.group_needs_reset_obs_splice(group_name, *grp_corr, distinct_reset_key)
        });
        if self.obs.has_fused_evaluator()
            && !self.scene.has_differentiable_kinematics()
            && !any_needs_reset_splice
        {
            let raw_fk_leaves = tape.prev_provenance.last_fk.as_ref().map(fk_to_leaves);
            let raw_view = self.make_view(
                &tape.prev_state,
                &tape.prev_state,
                &zero_act,
                &zero_ctrl,
                &prev_commands,
                Some(&tape.prev_scene_data),
                tape.prev_provenance.last_obs_key,
                raw_fk_leaves.as_ref(),
                false,
            );
            let d_frames: BTreeMap<String, Tensor<2>> = active_groups
                .iter()
                .map(|(_, name, _, d_f)| ((*name).to_owned(), d_f.clone().inner()))
                .collect();
            if let Some(fused) = self.obs.compute_vjp(&raw_view, &d_frames)? {
                state_grad.qpos = state_grad.qpos + fused.d_qpos;
                state_grad.qvel = state_grad.qvel + fused.d_qvel;
                state_grad.previous = state_grad.previous + fused.d_previous;
                let fk_grads = FkGrads {
                    xpos: fused.d_xpos.map(Tensor::inner),
                    xquat: fused.d_xquat.map(Tensor::inner),
                    cvel: fused.d_cvel.map(Tensor::inner),
                    subtree_com: fused.d_subtree_com.map(Tensor::inner),
                };
                if !fk_grads.is_empty() {
                    let fk_for_vjp = match &tape.prev_provenance.last_fk {
                        Some(fk) => Some(fk.clone()),
                        None => self.backend.kinematics(&prev_phys, &prev_domain)?,
                    };
                    if let Some(fk) = &fk_for_vjp {
                        self.accumulate_fk_vjp(
                            &prev_phys,
                            &prev_domain,
                            fk,
                            fk_grads,
                            &mut state_grad.qpos,
                            &mut state_grad.qvel,
                        )?;
                    }
                }
                return Ok(state_grad);
            }
        }

        let prev_fk_raw = if any_obs_needs_kin {
            match &tape.prev_provenance.last_fk {
                Some(fk) => Some(fk.clone()),
                None => self.backend.kinematics(&prev_phys, &prev_domain)?,
            }
        } else {
            None
        };

        let s = ManagerBasedCotangent::leaves(&tape.prev_state);
        let mut prev_vel_leaves: BTreeMap<String, Tensor<2>> = BTreeMap::new();
        let prev_scene_data = if self.scene.has_differentiable_kinematics() {
            if let Some(prev_scene) = &tape.prev_provenance.prev_scene {
                for name in self.scene.zero_delay_imu_names() {
                    if let Some(v_prev) = prev_scene.state.imu_prev_vel(name) {
                        prev_vel_leaves.insert(name.to_owned(), leaf(v_prev));
                    }
                }
                let stepped = self.scene.recompute_kinematic_readings(
                    &prev_scene.state,
                    &s.qpos,
                    &s.qvel,
                    &tape.prev_scene_data,
                    Some(&prev_vel_leaves),
                    self.mode == Mode::Train,
                    prev_scene.key,
                )?;
                if let Some(reset_mask) = tape.prev_provenance.reset_mask() {
                    let static_r = self.scene.recompute_static_kinematic_readings(
                        &tape.prev_scene_state,
                        &s.qpos,
                        &s.qvel,
                        &tape.prev_scene_data,
                    )?;
                    stepped.splice(reset_mask, &static_r)
                } else {
                    stepped
                }
            } else {
                self.scene.recompute_static_kinematic_readings(
                    &tape.prev_scene_state,
                    &s.qpos,
                    &s.qvel,
                    &tape.prev_scene_data,
                )?
            }
        } else {
            tape.prev_scene_data.clone()
        };

        let fk_diff_leaves = prev_fk_raw.as_ref().map(fk_to_diff_leaves);
        let fk_ref = fk_diff_leaves.as_ref();

        let view = self.make_view(
            &s,
            &s,
            &zero_act,
            &zero_ctrl,
            &prev_commands,
            Some(&prev_scene_data),
            tape.prev_provenance.last_obs_key,
            fk_ref,
            false,
        );

        let mut obj: Option<Tensor<1>> = None;
        for (idx, group_name, grp_corruption, d_frame) in active_groups {
            let idx_u32 = u32::try_from(idx)?;
            let step_grp_key = tape.prev_provenance.last_obs_key.child(idx_u32);
            let needs_reset_splice =
                self.group_needs_reset_obs_splice(group_name, grp_corruption, distinct_reset_key);
            let contrib = if needs_reset_splice
                && let Some(last_reset) = &tape.prev_provenance.last_reset
            {
                let stepped = self.obs.compute_group(group_name, &view, step_grp_key)?;
                let reset_grp_key = last_reset.obs_key.child(idx_u32);
                let reset_f = self.obs.compute_group(group_name, &view, reset_grp_key)?;
                let frame = splice_tensor_2(&last_reset.mask, &reset_f, stepped);
                dot(frame, d_frame.inner())
            } else {
                self.obs
                    .compute_group_vjp_dot(group_name, &view, step_grp_key, d_frame.inner())?
            };
            obj = Some(match obj {
                Some(acc) => acc + contrib,
                None => contrib,
            });
        }

        let Some(objective) = obj else {
            return Ok(state_grad);
        };
        if !objective.is_tracked() {
            return Ok(state_grad);
        }
        let obs_grads = objective.backward();
        if let Some(g) = s.qpos.grad(&obs_grads) {
            state_grad.qpos = state_grad.qpos + g;
        }
        if let Some(g) = s.qvel.grad(&obs_grads) {
            state_grad.qvel = state_grad.qvel + g;
        }
        if let Some(g) = s.previous.grad(&obs_grads) {
            state_grad.previous = state_grad.previous + g;
        }

        if let Some((fk, leaves)) = prev_fk_raw.as_ref().zip(fk_diff_leaves.as_ref()) {
            let fk_grads = FkGrads::from_autodiff(leaves, Some(&obs_grads));
            self.accumulate_fk_vjp(
                &prev_phys,
                &prev_domain,
                fk,
                fk_grads,
                &mut state_grad.qpos,
                &mut state_grad.qvel,
            )?;
        }

        for (name, v_leaf) in prev_vel_leaves {
            if let Some(mut g) = v_leaf.grad(&obs_grads) {
                if let Some(reset_mask) = tape.prev_provenance.reset_mask() {
                    g = mask_rows_zero(reset_mask, &g);
                }
                state_grad
                    .imu_prev_vel_grad
                    .entry(name)
                    .and_modify(|acc| *acc = acc.clone() + g.clone())
                    .or_insert(g);
            }
        }
        Ok(state_grad)
    }
}
