//! Single-stream feed-forward MLP [`ActorPolicy`].

use crate::checkpoint::restore_weight_1d;
use crate::collector::required_obs;
use crate::nn::{
    DEFAULT_FF_ACTOR_HIDDEN, Mlp, ObsNormalizer, Parameter, mean_loss_tensor, sanitize_2d,
    sanitize_grad_2d,
};
use crate::optim::{Accumulator, Optimizer, ema};
use crate::policy::{ActorPolicy, PolicyStep, RegressionCtx, VjpOutput};
use crate::random::Key;
use crate::window::indices;
use crate::{Error, Result};
use burn::store::burn_pack::Tensor as PackTensor;
use burn::tensor::{Bool, DType, Device, FloatDType, Tensor};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use surprise_lab::envs::ObsBatch;

/// Resolved specification for a feed-forward MLP actor (`obs_group -> hidden -> actions`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlpSpec {
    pub obs_group: String,
    pub obs_dim: usize,
    pub hidden: [usize; 3],
    pub obs_norm: bool,
}

impl MlpSpec {
    #[must_use]
    pub fn new(obs_group: impl Into<String>, obs_dim: usize) -> Self {
        Self {
            obs_group: obs_group.into(),
            obs_dim,
            hidden: DEFAULT_FF_ACTOR_HIDDEN,
            obs_norm: false,
        }
    }

    #[must_use]
    pub fn mlp_dims(&self, joints: usize) -> Vec<usize> {
        let mut dims = Vec::with_capacity(5);
        dims.push(self.obs_dim);
        for &w in &self.hidden {
            if w > 0 {
                dims.push(w);
            }
        }
        dims.push(joints);
        dims
    }
}

/// Time-major observation window for [`MlpPolicy`].
pub struct MlpWindowObs {
    pub obs: Tensor<3>,
}

/// Single-stream feed-forward MLP policy with optional EMA observation normalization.
#[derive(Clone)]
pub struct MlpPolicy {
    spec: MlpSpec,
    joints: usize,
    net: Mlp,
    obs_norm: Option<ObsNormalizer>,
}

impl MlpPolicy {
    #[must_use]
    fn normalize(&self, obs: &Tensor<2>) -> Tensor<2> {
        match &self.obs_norm {
            Some(norm) => norm.normalize(obs),
            None => obs.clone(),
        }
    }

    #[must_use]
    fn apply_obs(&self, obs: &Tensor<2>, precision: DType) -> Tensor<2> {
        let x = self.normalize(obs);
        self.net.apply(&x, precision)
    }

    #[must_use]
    fn trainable(&self, precision: DType) -> Self {
        Self {
            spec: self.spec.clone(),
            joints: self.joints,
            net: self.net.trainable(precision),
            obs_norm: self.obs_norm.clone(),
        }
    }

    /// Direct forward helper for single-tensor callers and unit tests.
    pub fn forward_obs(&self, obs: &Tensor<2>, precision: DType) -> Result<Tensor<2>> {
        let [_, w] = obs.dims();
        if w != self.spec.obs_dim {
            return Err(Error::ShapeMismatch {
                context: "policy obs",
                expected: format!("[batch, {}]", self.spec.obs_dim),
                actual: format!("{:?}", obs.dims()),
            });
        }
        Ok(self.apply_obs(obs, precision))
    }
}

impl ActorPolicy for MlpPolicy {
    type Spec = MlpSpec;
    type Hidden = ();
    type StepCache = Tensor<2>;
    type WindowObs = MlpWindowObs;

    fn from_spec(spec: Self::Spec, joints: usize, key: Key, device: &Device) -> Result<Self> {
        Self::validate_spec(&spec, joints)?;
        let dims = spec.mlp_dims(joints);
        let net = Mlp::new("['net']", &dims, 0., true, key.child(0), device)?;
        let obs_norm = spec
            .obs_norm
            .then(|| ObsNormalizer::new(spec.obs_dim, device));
        Ok(Self {
            spec,
            joints,
            net,
            obs_norm,
        })
    }

    fn spec(&self) -> &Self::Spec {
        &self.spec
    }

    fn set_spec(&mut self, spec: Self::Spec) {
        self.spec = spec;
    }

    fn arch_label(_spec: &Self::Spec) -> &'static str {
        "feed_forward"
    }

    fn obs_norm_enabled(spec: &Self::Spec) -> bool {
        spec.obs_norm
    }

    fn primary_obs_group(spec: &Self::Spec) -> &str {
        &spec.obs_group
    }

    fn summary_banner(spec: &Self::Spec, critic_dim: usize) -> String {
        format!("{}/{critic_dim}", spec.obs_dim)
    }

    fn validate_spec(spec: &Self::Spec, joints: usize) -> Result<()> {
        if joints == 0 {
            return Err(Error::Invalid("action dimension must be positive".into()));
        }
        if spec.obs_dim == 0 {
            return Err(Error::Invalid(
                "feed-forward actor obs_dim must be positive".into(),
            ));
        }
        Ok(())
    }

    fn weights_compatible(a: &Self::Spec, b: &Self::Spec) -> bool {
        a.obs_dim == b.obs_dim && a.hidden == b.hidden && a.obs_norm == b.obs_norm
    }

    fn init_hidden(&self, _batch: usize, _device: &Device) -> Result<Self::Hidden> {
        Ok(())
    }

    fn mask_done_hidden(&self, _hidden: Self::Hidden, _done: &Tensor<1, Bool>) -> Self::Hidden {}

    fn act_eval(
        &self,
        obs: &ObsBatch,
        _hidden: &Self::Hidden,
        precision: DType,
    ) -> Result<(Tensor<2>, Self::Hidden)> {
        let x = required_obs(obs, &self.spec.obs_group)?;
        Ok((self.forward_obs(x, precision)?, ()))
    }

    fn act_bptt_step(
        &self,
        obs: &ObsBatch,
        _hidden: &Self::Hidden,
        _need_vjp_cache: bool,
        precision: DType,
    ) -> Result<PolicyStep<Self::Hidden, Self::StepCache>> {
        let x = required_obs(obs, &self.spec.obs_group)?.clone();
        let action = self.forward_obs(&x, precision)?.without_autodiff();
        Ok(PolicyStep {
            action,
            next_hidden: (),
            cache: x,
        })
    }

    fn bptt_vjp(
        &self,
        cache: &Self::StepCache,
        _hidden_prev: &Self::Hidden,
        d_action: &Tensor<2>,
        _d_hidden_next: Option<&Self::Hidden>,
        _done: &Tensor<1, Bool>,
        precision: DType,
    ) -> Result<VjpOutput<Self::Hidden>> {
        let [batch, obs_w] = cache.dims();
        if obs_w != self.spec.obs_dim {
            return Err(Error::ShapeMismatch {
                context: "actor_vjp obs",
                expected: format!("[{batch}, {}]", self.spec.obs_dim),
                actual: format!("{:?}", cache.dims()),
            });
        }
        if d_action.dims() != [batch, self.joints] {
            return Err(Error::ShapeMismatch {
                context: "actor_vjp cotangent",
                expected: format!("[{batch}, {}]", self.joints),
                actual: format!("{:?}", d_action.dims()),
            });
        }
        let (safe_obs, bad_obs) = sanitize_2d(cache.clone().without_autodiff().cast(DType::F32));
        let (safe_cot, bad_cot) = sanitize_2d(d_action.clone().without_autodiff().cast(DType::F32));
        let bad_row = bad_obs.bool_or(bad_cot);
        let obs_in = safe_obs.autodiff().require_grad();
        let act = self.apply_obs(&obs_in, precision);
        let grads = (act * safe_cot.autodiff()).sum().backward();
        let d_obs = obs_in
            .grad(&grads)
            .ok_or(Error::MissingGradient("feed-forward actor obs"))?;
        let d_obs = sanitize_grad_2d(d_obs, &bad_row);
        Ok(VjpOutput {
            d_obs: BTreeMap::from([(self.spec.obs_group.clone(), d_obs)]),
            d_hidden_prev: None,
        })
    }

    fn pack_window(
        &self,
        caches: &[Self::StepCache],
        _initial_hidden: Self::Hidden,
        storage: FloatDType,
    ) -> Result<Self::WindowObs> {
        let obs_seq: Vec<Tensor<2>> = caches.iter().map(|c| c.clone().cast(storage)).collect();
        Ok(MlpWindowObs {
            obs: Tensor::stack(obs_seq, 0),
        })
    }

    fn fit_regression(
        &mut self,
        window: &Self::WindowObs,
        ctx: &RegressionCtx<'_>,
        opt: &mut Optimizer,
    ) -> Result<Tensor<1>> {
        let expected = [ctx.history, ctx.worlds, self.spec.obs_dim];
        if window.obs.dims() != expected {
            return Err(Error::ShapeMismatch {
                context: "mlp window obs",
                expected: format!("{expected:?}"),
                actual: format!("{:?}", window.obs.dims()),
            });
        }
        let m = ctx.history * ctx.worlds;
        let t = u32::try_from(ctx.history)
            .map_err(|_| Error::Invalid("too many rollout frames".into()))?;
        let w = u32::try_from(ctx.worlds)
            .map_err(|_| Error::Invalid("too many rollout worlds".into()))?;
        let target = ctx.target.clone().reshape([m, ctx.joints]);
        let live = ctx.live.clone().reshape([m]);
        let obs_raw = window
            .obs
            .clone()
            .without_autodiff()
            .reshape([m, self.spec.obs_dim])
            .cast(DType::F32);
        let (obs_f32, bad_obs) = sanitize_2d(obs_raw.clone());
        let live = live.mask_fill(bad_obs, 0.0);
        let obs = if self.spec.obs_norm {
            obs_f32
        } else {
            obs_f32.cast(ctx.precision)
        };
        let mut losses = Vec::new();
        for step in 0..ctx.actor_steps {
            let model = self.trainable(ctx.precision);
            let ids = ctx
                .reg_key
                .child(step)
                .regression_indices(ctx.regression_rows, t, w);
            let ids_t = indices(&ids, ctx.device);
            let mask = live.clone().select(0, ids_t.clone());
            let divisor = mask.clone().sum().clamp_min(1.);
            let mut gradients = Accumulator::default();
            for (chunk, subset) in ids.chunks(ctx.chunk_rows).enumerate() {
                let row = chunk * ctx.chunk_rows;
                let ix = ids_t.clone().slice_dim(0, row..row + subset.len());
                let x = obs.clone().select(0, ix.clone());
                let y = target.clone().select(0, ix);
                let err = ((model.apply_obs(&x, ctx.precision) - y)
                    * ctx.reg_weight.clone().unsqueeze_dim(0))
                .square()
                .mean_dim(1)
                .squeeze_dim::<1>(1);
                let loss = (err * mask.clone().slice_dim(0, row..row + subset.len())).sum()
                    / divisor.clone();
                gradients.add(&loss, model.params())?;
                losses.push(loss.without_autodiff());
            }
            opt.step(self.params_mut(), gradients, ctx.lr_schedule, ctx.precision)?;
        }
        if let Some(norm) = &mut self.obs_norm {
            norm.update_from_batch(&obs_raw, ctx.chunk_rows);
        }
        Ok(mean_loss_tensor(losses, f64::from(ctx.actor_steps)))
    }

    fn params(&self) -> Vec<&Parameter> {
        self.net.params().collect()
    }

    fn params_mut(&mut self) -> Vec<&mut Parameter> {
        self.net.params_mut().collect()
    }

    fn extra_state_tensors(&self) -> Vec<(&'static str, Tensor<1>)> {
        match &self.obs_norm {
            Some(norm) => vec![
                ("obs_mean", norm.mean.clone()),
                ("obs_var", norm.var.clone()),
            ],
            None => Vec::new(),
        }
    }

    fn restore_extra_state(
        &mut self,
        prefix: &str,
        files: &BTreeMap<String, PackTensor>,
    ) -> Result<()> {
        if let Some(norm) = &mut self.obs_norm {
            restore_weight_1d(files, &format!("{prefix}/obs_mean"), &mut norm.mean)?;
            restore_weight_1d(files, &format!("{prefix}/obs_var"), &mut norm.var)?;
        }
        Ok(())
    }

    fn sync_ema_from(&mut self, live: &Self, decay: f64) {
        for (dst, src) in self.params_mut().into_iter().zip(live.params()) {
            dst.value = ema(&dst.value, &src.value, decay);
        }
        if let (Some(dst), Some(src)) = (&mut self.obs_norm, &live.obs_norm) {
            dst.sync_from(src);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CriticSpec, Learner, RolloutWindow};
    use burn::tensor::TensorData;

    #[test]
    fn mlp_vjp_matches_finite_differences_and_obs_norm_round_trips() -> Result<()> {
        let device = Device::flex();
        let mut spec = MlpSpec::new("policy", 4);
        spec.hidden = [16, 8, 0];
        spec.obs_norm = true;
        let policy_spec =
            crate::PolicySpec::new(spec, CriticSpec::new(4).with_hidden([8, 0, 0]), 3);
        let mut learner = Learner::<MlpPolicy>::with_spec(11, policy_spec, &device)?;

        // Update once with shifted observations so obs_norm stats move away from (0, 1).
        let obs_w = Tensor::<3>::from_data(
            TensorData::new(
                (0..32).map(|i| 5.0 + (i as f32) * 0.1).collect::<Vec<_>>(),
                [2, 4, 4],
            ),
            &device,
        );
        let batch = RolloutWindow {
            actor_obs: MlpWindowObs { obs: obs_w.clone() },
            action: Tensor::zeros([2, 4, 3], &device),
            raw_loss_action_grad: Tensor::ones([2, 4, 3], &device) * 0.05,
            critic_pre: obs_w.clone(),
            critic_post: obs_w,
            reward: Tensor::ones([2, 4], &device),
            terminal: Tensor::zeros([2, 4], &device),
            done: Tensor::zeros([2, 4], &device),
            next_value: Tensor::zeros([2, 4], &device),
        };
        let scale = Tensor::ones([3], &device);
        let _ = learner.update(&batch, &scale, 4, 4)?;

        // Finite-difference VJP check.
        let obs = Tensor::<2>::from_data(
            TensorData::new(vec![1.0f32, -0.5, 0.3, 2.0, -1.0, 0.2, 0.7, -0.4], [2, 4]),
            &device,
        );
        let cot = Tensor::<2>::from_data(
            TensorData::new(vec![0.4f32, -0.2, 0.7, -0.5, 0.3, 0.1], [2, 3]),
            &device,
        );
        let done = Tensor::<1, Bool>::zeros([2], &device);
        let vjp = learner
            .policy()
            .bptt_vjp(&obs, &(), &cot, None, &done, DType::F32)?;
        let analytic = vjp
            .d_obs
            .get("policy")
            .expect("policy grad")
            .clone()
            .try_into_data()?
            .try_into_vec::<f32>()?;
        let eps = 1e-3f32;
        let obs_vec = obs.clone().try_into_data()?.try_into_vec::<f32>()?;
        let cot_vec = cot.try_into_data()?.try_into_vec::<f32>()?;
        for idx in 0..obs_vec.len() {
            let mut plus = obs_vec.clone();
            let mut minus = obs_vec.clone();
            plus[idx] += eps;
            minus[idx] -= eps;
            let f = |v: Vec<f32>| -> Result<f32> {
                let x = Tensor::<2>::from_data(TensorData::new(v, [2, 4]), &device);
                let y = learner
                    .policy()
                    .forward_obs(&x, DType::F32)?
                    .try_into_data()?
                    .try_into_vec::<f32>()?;
                Ok(y.iter().zip(&cot_vec).map(|(a, b)| a * b).sum())
            };
            let fd = (f(plus)? - f(minus)?) / (2.0 * eps);
            assert!(
                (analytic[idx] - fd).abs() < 1e-3,
                "idx {idx}: analytic={} fd={fd}",
                analytic[idx]
            );
        }

        // Checkpoint round-trip preserves weights + obs_norm stats.
        let dir = tempfile::tempdir()?;
        let ckpt = dir.path().join("mlp.bpk");
        learner.save(&ckpt)?;
        let restored = Learner::<MlpPolicy>::load(&ckpt, &device)?;
        let obs_batch = BTreeMap::from([("policy".into(), obs)]);
        let (a0, ()) = learner.eval_act(&obs_batch, &())?;
        let (a1, ()) = restored.eval_act(&obs_batch, &())?;
        let diff: f32 = (a0 - a1).abs().max().into_scalar();
        assert!(diff < 1e-6, "checkpoint round-trip mismatch: {diff}");
        Ok(())
    }
}
