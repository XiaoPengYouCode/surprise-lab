//! Generic NablaPO [`Learner`] parameterized over any [`ActorPolicy`].

use crate::nn::{Critic, compute_batch_mean_var, mean_loss_tensor, sanitize_2d, sanitize_grad_2d};
use crate::optim::{Accumulator, LrScheduleCfg, Optimizer, ema};
use crate::policy::{ActorPolicy, BuiltinPolicy, PolicySpec, PolicyStep, RegressionCtx, VjpOutput};
use crate::random::Key;
use crate::window::{ActionLayout, action_targets_grouped, indices};
use crate::{Error, Result, RobotMetadata, td_lambda};
use burn::tensor::{Bool, DType, Device, Tensor, TensorData};
use surprise_lab::envs::ObsBatch;

const REGRESSION_ROWS: u32 = 8192;
const ACTOR_STEPS: u32 = 8;
const CRITIC_EPOCHS: u32 = 5;
const CRITIC_MINIBATCHES: usize = 4;

/// A time-major rollout window consumed by [`Learner::update`], parameterized by the policy's
/// compact observation window `W`.
pub struct RolloutWindow<W> {
    pub actor_obs: W,
    pub action: Tensor<3>,
    pub raw_loss_action_grad: Tensor<3>,
    pub critic_pre: Tensor<3>,
    pub critic_post: Tensor<3>,
    pub reward: Tensor<2>,
    pub terminal: Tensor<2, Bool>,
    pub done: Tensor<2, Bool>,
    pub next_value: Tensor<2>,
}

impl<W> RolloutWindow<W> {
    fn validate_dims(&self, critic_dim: usize, joints: usize) -> Result<(usize, usize, u32)> {
        let [h, n] = self.reward.dims();
        let rows = h
            .checked_mul(n)
            .and_then(|m| u32::try_from(m).ok())
            .filter(|m| *m > 0 && m.is_multiple_of(CRITIC_MINIBATCHES as u32))
            .ok_or_else(|| {
                Error::Invalid("window must contain four equal nonempty critic minibatches".into())
            })?;
        for &(context, tensor, width) in &[
            ("window action", &self.action, joints),
            (
                "window raw_loss_action_grad",
                &self.raw_loss_action_grad,
                joints,
            ),
            ("window critic_pre", &self.critic_pre, critic_dim),
            ("window critic_post", &self.critic_post, critic_dim),
        ] {
            if tensor.dims() != [h, n, width] {
                return Err(Error::ShapeMismatch {
                    context,
                    expected: format!("[{h}, {n}, {width}]"),
                    actual: format!("{:?}", tensor.dims()),
                });
            }
        }
        for (context, shape) in [
            ("window terminal", self.terminal.dims()),
            ("window done", self.done.dims()),
            ("window next_value", self.next_value.dims()),
        ] {
            if shape != [h, n] {
                return Err(Error::ShapeMismatch {
                    context,
                    expected: format!("[{h}, {n}]"),
                    actual: format!("{shape:?}"),
                });
            }
        }
        Ok((h, n, rows))
    }
}

/// Summary returned by one [`Learner::update`] step.
#[derive(Clone)]
pub struct Update {
    pub targets: Tensor<2>,
    pub actor_loss: f32,
    pub critic_loss: f32,
}

fn rollout_precision(device: &Device) -> DType {
    if device.supports_dtype(DType::BF16) {
        DType::BF16
    } else {
        DType::F32
    }
}

/// Owns the live [`ActorPolicy`], its evaluation EMA, the value [`Critic`], and optimizer states.
///
/// Completely decoupled from concrete network topologies: any custom type implementing
/// [`ActorPolicy`] plugs directly into `Learner<P>`, [`crate::collector::BpttRolloutCollector`],
/// [`crate::runner::OnPolicyRunner`], and [`crate::Checkpoint`].
#[derive(Clone)]
pub struct Learner<P: ActorPolicy = BuiltinPolicy> {
    pub(crate) spec: PolicySpec<P::Spec>,
    pub(crate) action_layout: ActionLayout,
    pub(crate) lr_schedule: LrScheduleCfg,
    pub(crate) robot: Option<RobotMetadata>,
    pub(crate) actor: P,
    pub(crate) ema: P,
    pub(crate) critic: Critic,
    pub(crate) actor_opt: Optimizer,
    pub(crate) critic_opt: Optimizer,
    pub(crate) seed: u64,
    pub(crate) key: Key,
    pub(crate) iteration: u32,
    pub(crate) env_steps: u64,
    precision: DType,
}

impl<P: ActorPolicy> Learner<P> {
    /// Initializes a learner from any validated [`PolicySpec<P::Spec>`].
    pub fn with_spec(seed: u64, spec: PolicySpec<P::Spec>, device: &Device) -> Result<Self> {
        spec.validate_for::<P>()?;
        let action_layout = ActionLayout::uniform_position(spec.joints)?;
        let device = device.clone().without_autodiff();
        let precision = rollout_precision(&device);
        let root = Key::seed(seed);
        let actor = P::from_spec(spec.actor.clone(), spec.joints, root.child(1), &device)?;
        let critic = Critic::new(&spec.critic, root.child(2), &device)?;
        let ema = actor.clone();
        let actor_opt = Optimizer::new(actor.params(), true);
        let critic_opt = Optimizer::new(critic.net.params(), false);
        Ok(Self {
            spec,
            action_layout,
            lr_schedule: LrScheduleCfg::from_scratch(),
            robot: None,
            actor,
            ema,
            critic,
            actor_opt,
            critic_opt,
            seed,
            key: root.child(0).child(0).child(0),
            iteration: 0,
            env_steps: 0,
            precision,
        })
    }

    /// Initializes a learner from a caller-constructed [`ActorPolicy`] instance.
    pub fn from_policy(
        seed: u64,
        actor: P,
        critic_spec: crate::CriticSpec,
        joints: usize,
        device: &Device,
    ) -> Result<Self> {
        let spec = PolicySpec::new(actor.spec().clone(), critic_spec, joints);
        spec.validate_for::<P>()?;
        let action_layout = ActionLayout::uniform_position(joints)?;
        let device = device.clone().without_autodiff();
        let precision = rollout_precision(&device);
        let root = Key::seed(seed);
        let critic = Critic::new(&spec.critic, root.child(2), &device)?;
        let ema = actor.clone();
        let actor_opt = Optimizer::new(actor.params(), true);
        let critic_opt = Optimizer::new(critic.net.params(), false);
        Ok(Self {
            spec,
            action_layout,
            lr_schedule: LrScheduleCfg::from_scratch(),
            robot: None,
            actor,
            ema,
            critic,
            actor_opt,
            critic_opt,
            seed,
            key: root.child(0).child(0).child(0),
            iteration: 0,
            env_steps: 0,
            precision,
        })
    }

    #[must_use]
    pub fn with_robot_metadata(mut self, metadata: RobotMetadata) -> Self {
        self.robot = Some(metadata);
        self
    }

    pub fn set_robot_metadata(&mut self, metadata: RobotMetadata) {
        self.robot = Some(metadata);
    }

    pub fn with_action_layout(mut self, layout: ActionLayout) -> Result<Self> {
        self.set_action_layout(layout)?;
        Ok(self)
    }

    pub fn set_action_layout(&mut self, layout: ActionLayout) -> Result<()> {
        if layout.joints() != self.spec.joints {
            return Err(Error::ShapeMismatch {
                context: "action_layout dim",
                expected: self.spec.joints.to_string(),
                actual: layout.joints().to_string(),
            });
        }
        self.action_layout = layout;
        Ok(())
    }

    #[must_use]
    pub const fn action_layout(&self) -> &ActionLayout {
        &self.action_layout
    }

    pub fn with_lr_schedule(mut self, schedule: LrScheduleCfg) -> Result<Self> {
        self.set_lr_schedule(schedule)?;
        Ok(self)
    }

    pub fn set_lr_schedule(&mut self, schedule: LrScheduleCfg) -> Result<()> {
        schedule.validate()?;
        self.lr_schedule = schedule;
        Ok(())
    }

    #[must_use]
    pub const fn lr_schedule(&self) -> &LrScheduleCfg {
        &self.lr_schedule
    }

    #[must_use]
    pub const fn spec(&self) -> &PolicySpec<P::Spec> {
        &self.spec
    }

    #[must_use]
    pub const fn policy(&self) -> &P {
        &self.actor
    }

    #[must_use]
    pub const fn ema_policy(&self) -> &P {
        &self.ema
    }

    #[must_use]
    pub const fn robot_metadata(&self) -> Option<&RobotMetadata> {
        self.robot.as_ref()
    }

    #[must_use]
    pub fn actor_step_key(&self) -> Key {
        self.key.child(1)
    }

    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    #[must_use]
    pub const fn iteration(&self) -> u32 {
        self.iteration
    }

    #[must_use]
    pub const fn env_steps(&self) -> u64 {
        self.env_steps
    }

    #[must_use]
    pub const fn precision(&self) -> DType {
        self.precision
    }

    #[must_use]
    pub fn arch_label(&self) -> &'static str {
        P::arch_label(&self.spec.actor)
    }

    #[must_use]
    pub fn obs_normalization_enabled(&self) -> bool {
        P::obs_norm_enabled(&self.spec.actor)
    }

    /// Initializes the policy hidden state for `batch` parallel environments.
    pub fn init_hidden(&self, batch: usize, device: &Device) -> Result<P::Hidden> {
        self.actor.init_hidden(batch, device)
    }

    /// Zeros hidden state rows where `done` is `true`.
    #[must_use]
    pub fn mask_done_hidden(&self, hidden: P::Hidden, done: &Tensor<1, Bool>) -> P::Hidden {
        self.actor.mask_done_hidden(hidden, done)
    }

    /// Evaluates the EMA actor deterministically at F32 precision.
    pub fn eval_act(&self, obs: &ObsBatch, hidden: &P::Hidden) -> Result<(Tensor<2>, P::Hidden)> {
        self.ema.act_eval(obs, hidden, DType::F32)
    }

    /// Runs one differentiable rollout forward step on the live actor.
    pub fn act_bptt_step(
        &self,
        obs: &ObsBatch,
        hidden: &P::Hidden,
        need_vjp_cache: bool,
    ) -> Result<PolicyStep<P::Hidden, P::StepCache>> {
        self.actor
            .act_bptt_step(obs, hidden, need_vjp_cache, self.precision)
    }

    /// Reverse-mode VJP through one live actor step.
    pub fn actor_bptt_vjp(
        &self,
        cache: &P::StepCache,
        hidden_prev: &P::Hidden,
        d_action: &Tensor<2>,
        d_hidden_next: Option<&P::Hidden>,
        done: &Tensor<1, Bool>,
    ) -> Result<VjpOutput<P::Hidden>> {
        self.actor.bptt_vjp(
            cache,
            hidden_prev,
            d_action,
            d_hidden_next,
            done,
            self.precision,
        )
    }

    /// Estimates values for critic observations.
    pub fn value(&self, obs: &Tensor<2>) -> Result<Tensor<1>> {
        if obs.dims()[1] != self.spec.critic.obs_dim {
            return Err(Error::ShapeMismatch {
                context: "critic obs",
                expected: format!("[B, {}]", self.spec.critic.obs_dim),
                actual: format!("{:?}", obs.dims()),
            });
        }
        Ok(self.critic.value(obs, self.precision))
    }

    /// Returns the critic value cotangent projected into the critic observation input.
    ///
    /// Uses double-where sanitization: non-finite inputs and cotangents are replaced with zero
    /// before differentiation, and any row with non-finite inputs, predictions, cotangents, or
    /// gradients is zeroed out.
    pub fn value_vjp(&self, obs: &Tensor<2>, cotangent: &Tensor<1>) -> Result<Tensor<2>> {
        let batch = obs.dims()[0];
        if obs.dims()[1] != self.spec.critic.obs_dim {
            return Err(Error::ShapeMismatch {
                context: "critic obs",
                expected: format!("[{batch}, {}]", self.spec.critic.obs_dim),
                actual: format!("{:?}", obs.dims()),
            });
        }
        if cotangent.dims() != [batch] {
            return Err(Error::ShapeMismatch {
                context: "value cotangent",
                expected: format!("[{batch}]"),
                actual: format!("{:?}", cotangent.dims()),
            });
        }
        let (obs_safe, bad_obs_row) = sanitize_2d(obs.clone().without_autodiff());
        let cot_raw = cotangent.clone().without_autodiff();
        let bad_cot = cot_raw.clone().is_finite().bool_not();
        let cot_safe = cot_raw.mask_fill(bad_cot.clone(), 0.0);

        let x = obs_safe.autodiff().require_grad();
        let v = self.critic.value(&x, self.precision);
        let bad_row = bad_obs_row
            .bool_or(v.clone().inner().is_finite().bool_not())
            .bool_or(bad_cot);
        let v = v.mask_fill(bad_row.clone().autodiff(), 0.0);
        let mut grads = (v * cot_safe.autodiff()).sum().backward();
        let grad = x
            .grad_remove(&mut grads)
            .unwrap_or_else(|| x.zeros_like().inner());
        Ok(sanitize_grad_2d(grad, &bad_row))
    }

    /// Performs one Muon/Adam actor + TD(λ) critic update using default `REGRESSION_ROWS`.
    pub fn update_default(
        &mut self,
        batch: &RolloutWindow<P::WindowObs>,
        action_scale: &Tensor<1>,
        chunk_rows: usize,
    ) -> Result<Update> {
        self.update(batch, action_scale, chunk_rows, REGRESSION_ROWS)
    }

    /// Performs one transactional Muon/Adam actor + TD(λ) critic update with caller-specified
    /// `regression_rows`. If any error occurs mid-update, `self` remains unchanged.
    pub fn update(
        &mut self,
        batch: &RolloutWindow<P::WindowObs>,
        action_scale: &Tensor<1>,
        chunk_rows: usize,
        regression_rows: u32,
    ) -> Result<Update> {
        let mut candidate = self.clone();
        let update = candidate.fit_window(batch, action_scale, chunk_rows, regression_rows)?;
        *self = candidate;
        Ok(update)
    }

    fn begin_window(&self, rows: u32, chunk_rows: usize) -> Result<u64> {
        if chunk_rows == 0 {
            return Err(Error::Invalid(
                "optimizer chunk rows must be positive".into(),
            ));
        }
        if self.iteration >= u32::MAX / (CRITIC_EPOCHS * CRITIC_MINIBATCHES as u32) {
            return Err(Error::Invalid("learner step count exhausted".into()));
        }
        self.env_steps
            .checked_add(u64::from(rows))
            .ok_or_else(|| Error::Invalid("environment step count exhausted".into()))
    }

    fn regression_weight(&self, scale: &Tensor<1>, device: &Device) -> Tensor<1> {
        if self.action_layout.is_single_default_position() {
            scale.clone()
        } else {
            let factors = Tensor::from_data(
                TensorData::new(
                    self.action_layout.regression_scale_factors(),
                    [self.spec.joints],
                ),
                device,
            );
            scale.clone() * factors
        }
    }

    fn fit_window(
        &mut self,
        batch: &RolloutWindow<P::WindowObs>,
        action_scale: &Tensor<1>,
        chunk_rows: usize,
        regression_rows: u32,
    ) -> Result<Update> {
        let (history, worlds, rows) =
            batch.validate_dims(self.spec.critic.obs_dim, self.spec.joints)?;
        if regression_rows == 0 {
            return Err(Error::Invalid(
                "optimizer chunk and regression rows must be positive".into(),
            ));
        }
        let env_steps = self.begin_window(rows, chunk_rows)?;
        let m = history * worlds;
        let joints = self.spec.joints;
        let device = batch.action.device().without_autodiff();
        let scale = action_scale.clone().without_autodiff();
        let (target_flat, live_flat) = action_targets_grouped(
            &batch.action.clone().without_autodiff().reshape([m, joints]),
            &batch
                .raw_loss_action_grad
                .clone()
                .without_autodiff()
                .reshape([m, joints]),
            &scale,
            self.iteration,
            &self.action_layout,
            &self.lr_schedule,
        )?;
        let reg_weight = self.regression_weight(&scale, &device);
        let ctx = RegressionCtx {
            target: target_flat.reshape([history, worlds, joints]),
            live: live_flat.reshape([history, worlds]),
            done: batch.done.clone().without_autodiff(),
            reg_weight,
            history,
            worlds,
            joints,
            chunk_rows,
            regression_rows,
            actor_steps: ACTOR_STEPS,
            reg_key: self.key.child(1).child(2),
            lr_schedule: &self.lr_schedule,
            precision: self.precision,
            device: &device,
        };
        let actor_loss = self
            .actor
            .fit_regression(&batch.actor_obs, &ctx, &mut self.actor_opt)?;
        let ema_decay =
            0.999f64.min((1. + f64::from(self.iteration)) / (10. + f64::from(self.iteration)));
        self.ema.sync_ema_from(&self.actor, ema_decay);

        self.finish_critic_and_step(
            &batch.critic_pre,
            &batch.critic_post,
            &batch.reward,
            &batch.terminal,
            &batch.done,
            &batch.next_value,
            rows,
            m,
            chunk_rows,
            env_steps,
            actor_loss,
            &device,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_critic_and_step(
        &mut self,
        critic_pre: &Tensor<3>,
        critic_post: &Tensor<3>,
        reward: &Tensor<2>,
        terminal: &Tensor<2, Bool>,
        done: &Tensor<2, Bool>,
        next_value: &Tensor<2>,
        rows: u32,
        m: usize,
        chunk_rows: usize,
        env_steps: u64,
        actor_loss: Tensor<1>,
        device: &Device,
    ) -> Result<Update> {
        let targets = td_lambda(
            &reward.clone().without_autodiff(),
            &terminal.clone().without_autodiff(),
            &done.clone().without_autodiff(),
            &next_value.clone().without_autodiff(),
        )?;
        let y_raw = targets.clone().reshape([m]);
        let y_bad = y_raw.clone().is_finite().bool_not();
        let y = y_raw.mask_fill(y_bad.clone(), 0.0);
        let (pre_safe, pre_bad) = sanitize_2d(
            critic_pre
                .clone()
                .without_autodiff()
                .reshape([m, self.spec.critic.obs_dim])
                .cast(DType::F32),
        );
        let valid_critic = pre_bad.bool_or(y_bad).bool_not().float();
        let pre_norm = self.critic.normalize(&pre_safe).cast(self.precision);
        let post = critic_post
            .clone()
            .without_autodiff()
            .reshape([m, self.spec.critic.obs_dim]);
        let critic_key = self.key.child(2);
        let mini = m / CRITIC_MINIBATCHES;
        let critic_chunk = chunk_rows.max(65536).min(mini.max(1));
        let mut losses = Vec::new();
        for epoch in 0..CRITIC_EPOCHS {
            let perm = critic_key.child(epoch).fast_permutation(rows);
            for ids in perm.chunks_exact(mini) {
                let model = self.critic.trainable(self.precision);
                let ids_t = indices(ids, device);
                let mask = valid_critic.clone().select(0, ids_t.clone());
                let divisor = mask.clone().sum().clamp_min(1.0);
                let mut gradients = Accumulator::default();
                for (chunk, subset) in ids.chunks(critic_chunk).enumerate() {
                    let row = chunk * critic_chunk;
                    let ix = if subset.len() == ids.len() {
                        ids_t.clone()
                    } else {
                        ids_t.clone().slice_dim(0, row..row + subset.len())
                    };
                    let pred = model
                        .value_normalized(&pre_norm.clone().select(0, ix.clone()), self.precision);
                    let err = (pred - y.clone().select(0, ix)).square();
                    let chunk_mask = if subset.len() == ids.len() {
                        mask.clone()
                    } else {
                        mask.clone().slice_dim(0, row..row + subset.len())
                    };
                    let loss = (err * chunk_mask).sum() / divisor.clone();
                    gradients.add(&loss, model.net.params())?;
                    losses.push(loss.without_autodiff());
                }
                self.critic_opt.step(
                    self.critic.net.params_mut(),
                    gradients,
                    &self.lr_schedule,
                    self.precision,
                )?;
            }
        }
        let critic_loss =
            mean_loss_tensor(losses, f64::from(CRITIC_EPOCHS) * CRITIC_MINIBATCHES as f64);
        let (mean, var) = compute_batch_mean_var(
            &post,
            chunk_rows.max(65536),
            &self.critic.mean,
            &self.critic.var,
        );
        self.critic.mean = ema(&self.critic.mean, &mean, 0.99);
        self.critic.var = ema(&self.critic.var, &var, 0.99);
        let loss_pair = Tensor::cat(vec![actor_loss, critic_loss], 0)
            .try_into_data()?
            .try_into_vec::<f32>()
            .map_err(|err| Error::Invalid(format!("failed to read learner losses: {err:?}")))?;
        let [actor_loss, critic_loss] = loss_pair.as_slice() else {
            return Err(Error::Invalid(format!(
                "expected 2 scalar losses, got {}",
                loss_pair.len()
            )));
        };
        self.key = self.key.child(0);
        self.iteration += 1;
        self.env_steps = env_steps;
        Ok(Update {
            targets,
            actor_loss: *actor_loss,
            critic_loss: *critic_loss,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PolicySpec;

    #[test]
    fn value_vjp_matches_finite_differences_and_masks_non_finite() -> Result<()> {
        let device = Device::flex();
        let spec = PolicySpec::feed_forward(4, 4, 2)
            .with_actor_hidden([8, 0, 0])
            .with_critic_hidden([8, 0, 0]);
        let mut learner = Learner::<BuiltinPolicy>::with_spec(5, spec, &device)?;
        learner.precision = DType::F32;
        let obs = Tensor::<2>::from_data(
            TensorData::new(
                vec![0.3f32, -0.5, 0.7, 0.1, f32::NAN, 0.2, 0.3, 0.4],
                [2, 4],
            ),
            &device,
        );
        let cot = Tensor::<1>::from_data(TensorData::new(vec![0.6f32, 1.0], [2]), &device);
        let grad = learner
            .value_vjp(&obs, &cot)?
            .try_into_data()?
            .try_into_vec::<f32>()?;
        // Row 1 had NaN input -> entire gradient row must be sanitized to 0.
        assert!(grad[4..8].iter().all(|&v| v == 0.0));
        // Row 0 matches finite differences.
        let eps = 1e-3f32;
        let base = vec![0.3f32, -0.5, 0.7, 0.1];
        for i in 0..4 {
            let (mut p, mut m) = (base.clone(), base.clone());
            p[i] += eps;
            m[i] -= eps;
            let vp: f32 = learner
                .value(&Tensor::from_data(TensorData::new(p, [1, 4]), &device))?
                .into_scalar();
            let vm: f32 = learner
                .value(&Tensor::from_data(TensorData::new(m, [1, 4]), &device))?
                .into_scalar();
            let fd = 0.6 * (vp - vm) / (2.0 * eps);
            assert!((grad[i] - fd).abs() < 2e-2, "col {i}: {} vs {fd}", grad[i]);
        }
        Ok(())
    }
}
