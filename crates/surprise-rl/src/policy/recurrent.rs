//! Recurrent GRU + MLP [`ActorPolicy`] with optional pluggable [`Conv2dEncoder`].

use crate::checkpoint::restore_weight_1d;
use crate::collector::required_obs;
use crate::nn::{
    Conv2dEncoder, DEFAULT_FF_ACTOR_HIDDEN, GruCell, Mlp, ObsNormalizer, Parameter,
    VisualEncoderSpec, cast_if_needed, mean_loss_tensor, sanitize_2d, sanitize_grad_2d,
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

/// Resolved specification for a recurrent GRU + MLP actor with an optional 2D CNN visual stream.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecurrentSpec {
    pub obs_group: String,
    pub obs_dim: usize,
    pub hidden: [usize; 3],
    pub recurrent_hidden: usize,
    pub obs_norm: bool,
    pub visual: Option<VisualEncoderSpec>,
}

impl RecurrentSpec {
    #[must_use]
    pub fn new(obs_group: impl Into<String>, obs_dim: usize, recurrent_hidden: usize) -> Self {
        Self {
            obs_group: obs_group.into(),
            obs_dim,
            hidden: DEFAULT_FF_ACTOR_HIDDEN,
            recurrent_hidden,
            obs_norm: false,
            visual: None,
        }
    }

    #[must_use]
    pub fn head_dims(&self, joints: usize) -> Vec<usize> {
        let mut dims = Vec::with_capacity(5);
        dims.push(self.recurrent_hidden);
        for &w in &self.hidden {
            if w > 0 {
                dims.push(w);
            }
        }
        dims.push(joints);
        dims
    }
}

/// Per-step cache saved during BPTT forward for [`RecurrentPolicy`].
#[derive(Clone)]
pub struct RecurrentStepCache {
    pub obs: Tensor<2>,
    pub visual_raw: Option<Tensor<2>>,
    pub visual_latent: Option<Tensor<2>>,
}

/// Time-major observation window for [`RecurrentPolicy`].
pub struct RecurrentWindowObs {
    pub obs: Tensor<3>,
    pub visual: Option<Tensor<3>>,
    pub initial_hidden: Tensor<2>,
}

/// Recurrent GRU + MLP policy with an optional configurable [`Conv2dEncoder`] visual stream.
#[derive(Clone)]
pub struct RecurrentPolicy {
    spec: RecurrentSpec,
    joints: usize,
    visual_cnn: Option<Box<Conv2dEncoder>>,
    gru: Box<GruCell>,
    head: Mlp,
    obs_norm: Option<ObsNormalizer>,
}

impl RecurrentPolicy {
    #[must_use]
    fn normalize(&self, obs: &Tensor<2>) -> Tensor<2> {
        match &self.obs_norm {
            Some(norm) => norm.normalize(obs),
            None => obs.clone(),
        }
    }

    #[must_use]
    fn trainable(&self, precision: DType) -> Self {
        Self {
            spec: self.spec.clone(),
            joints: self.joints,
            visual_cnn: self
                .visual_cnn
                .as_ref()
                .map(|cnn| Box::new(cnn.trainable())),
            gru: Box::new(self.gru.trainable(precision)),
            head: self.head.trainable(precision),
            obs_norm: self.obs_norm.clone(),
        }
    }

    fn apply_with_visual(
        &self,
        obs: &Tensor<2>,
        visual: Option<&Tensor<2>>,
        hidden: &Tensor<2>,
        precision: DType,
    ) -> Result<(Tensor<2>, Tensor<2>, Option<Tensor<2>>)> {
        match &self.visual_cnn {
            Some(cnn) => {
                let vis = visual.ok_or_else(|| {
                    Error::Invalid(
                        "visual input required when visual CNN encoder is enabled".into(),
                    )
                })?;
                let norm_obs = cast_if_needed(self.normalize(obs), DType::F32);
                let z = cnn.forward(vis);
                let gru_in = Tensor::cat(vec![norm_obs, z.clone()], 1);
                let h_next = self.gru.step(&gru_in, hidden, precision);
                Ok((self.head.apply(&h_next, precision), h_next, Some(z)))
            }
            None => {
                let x = self.normalize(obs);
                let h_next = self.gru.step(&x, hidden, precision);
                Ok((self.head.apply(&h_next, precision), h_next, None))
            }
        }
    }

    fn apply_from_visual_latent(
        &self,
        obs: &Tensor<2>,
        visual_latent: Option<&Tensor<2>>,
        hidden: &Tensor<2>,
        precision: DType,
    ) -> (Tensor<2>, Tensor<2>) {
        let norm_obs = self.normalize(obs);
        let gru_in = match visual_latent {
            Some(z) => Tensor::cat(
                vec![
                    cast_if_needed(norm_obs, DType::F32),
                    cast_if_needed(z.clone(), DType::F32),
                ],
                1,
            ),
            None => norm_obs,
        };
        self.step_encoded(&gru_in, hidden, precision)
    }

    fn encode_sequence(
        &self,
        obs_seq: &Tensor<3>,
        visual_seq: Option<&Tensor<3>>,
    ) -> Result<Tensor<3>> {
        let [horizon, batch, obs_dim] = obs_seq.dims();
        let flat = obs_seq.clone().reshape([horizon * batch, obs_dim]);
        match &self.visual_cnn {
            Some(cnn) => {
                let vis = visual_seq.ok_or_else(|| {
                    Error::Invalid(
                        "visual sequence required when visual CNN encoder is enabled".into(),
                    )
                })?;
                let vis_dim = vis.dims()[2];
                let flat_vis = vis.clone().reshape([horizon * batch, vis_dim]);
                let norm_obs = cast_if_needed(self.normalize(&flat), DType::F32);
                let z = cnn.forward(&flat_vis);
                let latent_dim = z.dims()[1];
                Ok(Tensor::cat(vec![norm_obs, z], 1).reshape([
                    horizon,
                    batch,
                    obs_dim + latent_dim,
                ]))
            }
            None => Ok(self.normalize(&flat).reshape([horizon, batch, obs_dim])),
        }
    }

    fn step_encoded(
        &self,
        gru_in: &Tensor<2>,
        hidden: &Tensor<2>,
        precision: DType,
    ) -> (Tensor<2>, Tensor<2>) {
        let h_next = self.gru.step(gru_in, hidden, precision);
        (self.head.apply(&h_next, precision), h_next)
    }

    fn validate_step_inputs(
        &self,
        obs: &Tensor<2>,
        visual: Option<&Tensor<2>>,
        hidden: &Tensor<2>,
    ) -> Result<usize> {
        let [batch, obs_w] = obs.dims();
        if obs_w != self.spec.obs_dim {
            return Err(Error::ShapeMismatch {
                context: "recurrent obs",
                expected: format!("[{batch}, {}]", self.spec.obs_dim),
                actual: format!("{:?}", obs.dims()),
            });
        }
        if hidden.dims() != [batch, self.spec.recurrent_hidden] {
            return Err(Error::ShapeMismatch {
                context: "recurrent hidden",
                expected: format!("[{batch}, {}]", self.spec.recurrent_hidden),
                actual: format!("{:?}", hidden.dims()),
            });
        }
        match (&self.spec.visual, visual) {
            (Some(vis_spec), Some(vis)) => {
                if vis.dims() != [batch, vis_spec.dim()] {
                    return Err(Error::ShapeMismatch {
                        context: "recurrent visual obs",
                        expected: format!("[{batch}, {}]", vis_spec.dim()),
                        actual: format!("{:?}", vis.dims()),
                    });
                }
            }
            (Some(_), None) => {
                return Err(Error::Invalid(
                    "missing visual observation for recurrent visual policy".into(),
                ));
            }
            (None, Some(_)) => {
                return Err(Error::Invalid(
                    "unexpected visual observation for non-visual recurrent policy".into(),
                ));
            }
            (None, None) => {}
        }
        Ok(batch)
    }
}

impl ActorPolicy for RecurrentPolicy {
    type Spec = RecurrentSpec;
    type Hidden = Tensor<2>;
    type StepCache = RecurrentStepCache;
    type WindowObs = RecurrentWindowObs;

    fn from_spec(spec: Self::Spec, joints: usize, key: Key, device: &Device) -> Result<Self> {
        Self::validate_spec(&spec, joints)?;
        let (gru_in_dim, visual_cnn) = match &spec.visual {
            Some(vis) => {
                let cnn =
                    Conv2dEncoder::new(vis, Conv2dEncoder::DEFAULT_PREFIX, key.child(2), device)?;
                (spec.obs_dim + vis.latent_dim(), Some(Box::new(cnn)))
            }
            None => (spec.obs_dim, None),
        };
        let gru = GruCell::new(gru_in_dim, spec.recurrent_hidden, key.child(0), device)?;
        let head = Mlp::new(
            "['head']",
            &spec.head_dims(joints),
            0.,
            true,
            key.child(1),
            device,
        )?;
        let obs_norm = spec
            .obs_norm
            .then(|| ObsNormalizer::new(spec.obs_dim, device));
        Ok(Self {
            spec,
            joints,
            visual_cnn,
            gru: Box::new(gru),
            head,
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
        "recurrent"
    }

    fn obs_norm_enabled(spec: &Self::Spec) -> bool {
        spec.obs_norm
    }

    fn primary_obs_group(spec: &Self::Spec) -> &str {
        &spec.obs_group
    }

    fn summary_banner(spec: &Self::Spec, critic_dim: usize) -> String {
        match &spec.visual {
            Some(vis) => format!(
                "{}/{critic_dim}, visual({}): {}x{}x{}->{}",
                spec.obs_dim,
                vis.obs_group,
                vis.channels(),
                vis.height(),
                vis.width(),
                vis.latent_dim()
            ),
            None => format!("{}/{critic_dim}", spec.obs_dim),
        }
    }

    fn validate_spec(spec: &Self::Spec, joints: usize) -> Result<()> {
        if joints == 0 {
            return Err(Error::Invalid("action dimension must be positive".into()));
        }
        if spec.obs_dim == 0 {
            return Err(Error::Invalid(
                "recurrent actor obs_dim must be positive".into(),
            ));
        }
        if spec.recurrent_hidden == 0 {
            return Err(Error::Invalid(
                "recurrent hidden dimension must be positive".into(),
            ));
        }
        if let Some(vis) = &spec.visual {
            vis.validate()?;
        }
        Ok(())
    }

    fn weights_compatible(a: &Self::Spec, b: &Self::Spec) -> bool {
        a.obs_dim == b.obs_dim
            && a.hidden == b.hidden
            && a.recurrent_hidden == b.recurrent_hidden
            && a.obs_norm == b.obs_norm
            && match (&a.visual, &b.visual) {
                (Some(x), Some(y)) => x.weights_compatible(y),
                (None, None) => true,
                _ => false,
            }
    }

    fn init_hidden(&self, batch: usize, device: &Device) -> Result<Self::Hidden> {
        Ok(Tensor::zeros(
            [batch, self.spec.recurrent_hidden],
            (device, DType::F32),
        ))
    }

    fn mask_done_hidden(&self, hidden: Self::Hidden, done: &Tensor<1, Bool>) -> Self::Hidden {
        let rows = done.clone().unsqueeze_dim::<2>(1).expand(hidden.dims());
        hidden.mask_fill(rows, 0.0)
    }

    fn act_eval(
        &self,
        obs: &ObsBatch,
        hidden: &Self::Hidden,
        precision: DType,
    ) -> Result<(Tensor<2>, Self::Hidden)> {
        let policy_obs = required_obs(obs, &self.spec.obs_group)?;
        let vis_obs = self
            .spec
            .visual
            .as_ref()
            .map(|v| required_obs(obs, &v.obs_group))
            .transpose()?;
        self.validate_step_inputs(policy_obs, vis_obs, hidden)?;
        let (action, next_h, _) = self.apply_with_visual(policy_obs, vis_obs, hidden, precision)?;
        Ok((action, next_h))
    }

    fn act_bptt_step(
        &self,
        obs: &ObsBatch,
        hidden: &Self::Hidden,
        _need_vjp_cache: bool,
        precision: DType,
    ) -> Result<PolicyStep<Self::Hidden, Self::StepCache>> {
        let policy_obs = required_obs(obs, &self.spec.obs_group)?.clone();
        let vis_obs = self
            .spec
            .visual
            .as_ref()
            .map(|v| required_obs(obs, &v.obs_group).cloned())
            .transpose()?;
        self.validate_step_inputs(&policy_obs, vis_obs.as_ref(), hidden)?;
        let (action, next_hidden, visual_latent) =
            self.apply_with_visual(&policy_obs, vis_obs.as_ref(), hidden, precision)?;
        Ok(PolicyStep {
            action: action.without_autodiff(),
            next_hidden: next_hidden.without_autodiff(),
            cache: RecurrentStepCache {
                obs: policy_obs,
                visual_raw: vis_obs,
                visual_latent: visual_latent.map(|z| z.without_autodiff()),
            },
        })
    }

    fn bptt_vjp(
        &self,
        cache: &Self::StepCache,
        hidden_prev: &Self::Hidden,
        d_action: &Tensor<2>,
        d_hidden_next: Option<&Self::Hidden>,
        done: &Tensor<1, Bool>,
        precision: DType,
    ) -> Result<VjpOutput<Self::Hidden>> {
        let [batch, obs_w] = cache.obs.dims();
        if obs_w != self.spec.obs_dim {
            return Err(Error::ShapeMismatch {
                context: "actor_vjp_recurrent obs",
                expected: format!("[{batch}, {}]", self.spec.obs_dim),
                actual: format!("{:?}", cache.obs.dims()),
            });
        }
        if hidden_prev.dims() != [batch, self.spec.recurrent_hidden] {
            return Err(Error::ShapeMismatch {
                context: "actor_vjp_recurrent hidden",
                expected: format!("[{batch}, {}]", self.spec.recurrent_hidden),
                actual: format!("{:?}", hidden_prev.dims()),
            });
        }
        if d_action.dims() != [batch, self.joints] {
            return Err(Error::ShapeMismatch {
                context: "actor_vjp_recurrent action_cotangent",
                expected: format!("[{batch}, {}]", self.joints),
                actual: format!("{:?}", d_action.dims()),
            });
        }
        let d_next_h = match d_hidden_next {
            Some(dh) => {
                if dh.dims() != [batch, self.spec.recurrent_hidden] {
                    return Err(Error::ShapeMismatch {
                        context: "actor_vjp_recurrent hidden_cotangent",
                        expected: format!("[{batch}, {}]", self.spec.recurrent_hidden),
                        actual: format!("{:?}", dh.dims()),
                    });
                }
                let rows = done.clone().unsqueeze_dim::<2>(1).expand(dh.dims());
                dh.clone().mask_fill(rows, 0.0)
            }
            None => hidden_prev.zeros_like(),
        };

        let (safe_obs, bad_obs) =
            sanitize_2d(cache.obs.clone().without_autodiff().cast(DType::F32));
        let (safe_h, bad_h) = sanitize_2d(hidden_prev.clone().without_autodiff().cast(DType::F32));
        let (safe_act_cot, bad_act) =
            sanitize_2d(d_action.clone().without_autodiff().cast(DType::F32));
        let (safe_h_cot, bad_hc) = sanitize_2d(d_next_h.without_autodiff().cast(DType::F32));
        let mut bad_row = bad_obs.bool_or(bad_h).bool_or(bad_act).bool_or(bad_hc);

        let safe_z = match (&self.spec.visual, &cache.visual_latent) {
            (Some(vis_spec), Some(z)) => {
                if z.dims() != [batch, vis_spec.latent_dim()] {
                    return Err(Error::ShapeMismatch {
                        context: "actor_vjp_recurrent visual_latent",
                        expected: format!("[{batch}, {}]", vis_spec.latent_dim()),
                        actual: format!("{:?}", z.dims()),
                    });
                }
                let (sz, bad_z) = sanitize_2d(z.clone().without_autodiff().cast(DType::F32));
                bad_row = bad_row.bool_or(bad_z);
                Some(sz.autodiff())
            }
            (Some(_), None) => {
                return Err(Error::Invalid(
                    "missing cached visual latent for recurrent visual policy".into(),
                ));
            }
            (None, Some(_)) => {
                return Err(Error::Invalid(
                    "unexpected visual latent for non-visual recurrent policy".into(),
                ));
            }
            (None, None) => None,
        };

        let obs_in = safe_obs.autodiff().require_grad();
        let h_in = safe_h.autodiff().require_grad();
        let (act, h_next) =
            self.apply_from_visual_latent(&obs_in, safe_z.as_ref(), &h_in, precision);
        let obj = (act * safe_act_cot.autodiff()).sum() + (h_next * safe_h_cot.autodiff()).sum();
        let grads = obj.backward();
        let d_obs = obs_in
            .grad(&grads)
            .ok_or(Error::MissingGradient("recurrent actor obs"))?;
        let d_h = h_in
            .grad(&grads)
            .ok_or(Error::MissingGradient("recurrent actor hidden"))?;
        Ok(VjpOutput {
            d_obs: BTreeMap::from([(
                self.spec.obs_group.clone(),
                sanitize_grad_2d(d_obs, &bad_row),
            )]),
            d_hidden_prev: Some(sanitize_grad_2d(d_h, &bad_row)),
        })
    }

    fn pack_window(
        &self,
        caches: &[Self::StepCache],
        initial_hidden: Self::Hidden,
        storage: FloatDType,
    ) -> Result<Self::WindowObs> {
        let obs_seq: Vec<Tensor<2>> = caches.iter().map(|c| c.obs.clone().cast(storage)).collect();
        let visual = if self.spec.visual.is_some() {
            let mut vis_seq = Vec::with_capacity(caches.len());
            for c in caches {
                let v = c
                    .visual_raw
                    .as_ref()
                    .ok_or_else(|| Error::Invalid("missing visual observation in cache".into()))?;
                vis_seq.push(v.clone().cast(storage));
            }
            Some(Tensor::stack(vis_seq, 0))
        } else {
            None
        };
        Ok(RecurrentWindowObs {
            obs: Tensor::stack(obs_seq, 0),
            visual,
            initial_hidden,
        })
    }

    fn fit_regression(
        &mut self,
        window: &Self::WindowObs,
        ctx: &RegressionCtx<'_>,
        opt: &mut Optimizer,
    ) -> Result<Tensor<1>> {
        if window.obs.dims() != [ctx.history, ctx.worlds, self.spec.obs_dim] {
            return Err(Error::ShapeMismatch {
                context: "recurrent window obs",
                expected: format!("[{}, {}, {}]", ctx.history, ctx.worlds, self.spec.obs_dim),
                actual: format!("{:?}", window.obs.dims()),
            });
        }
        if window.initial_hidden.dims() != [ctx.worlds, self.spec.recurrent_hidden] {
            return Err(Error::ShapeMismatch {
                context: "recurrent initial_hidden",
                expected: format!("[{}, {}]", ctx.worlds, self.spec.recurrent_hidden),
                actual: format!("{:?}", window.initial_hidden.dims()),
            });
        }
        match (&self.spec.visual, &window.visual) {
            (Some(vis_spec), Some(vis)) => {
                if vis.dims() != [ctx.history, ctx.worlds, vis_spec.dim()] {
                    return Err(Error::ShapeMismatch {
                        context: "recurrent window visual",
                        expected: format!("[{}, {}, {}]", ctx.history, ctx.worlds, vis_spec.dim()),
                        actual: format!("{:?}", vis.dims()),
                    });
                }
            }
            (Some(_), None) => {
                return Err(Error::Invalid(
                    "missing visual batch for recurrent visual policy".into(),
                ));
            }
            (None, Some(_)) => {
                return Err(Error::Invalid(
                    "unexpected visual batch for non-visual recurrent policy".into(),
                ));
            }
            (None, None) => {}
        }

        let m = ctx.history * ctx.worlds;
        let obs_flat_raw = window
            .obs
            .clone()
            .without_autodiff()
            .reshape([m, self.spec.obs_dim])
            .cast(DType::F32);
        let (obs_flat_safe, bad_obs) = sanitize_2d(obs_flat_raw.clone());
        let (initial_hidden, bad_init_h) = sanitize_2d(
            window
                .initial_hidden
                .clone()
                .without_autodiff()
                .cast(DType::F32),
        );
        let obs = obs_flat_safe
            .clone()
            .reshape([ctx.history, ctx.worlds, self.spec.obs_dim]);
        let visual_storage = window.visual.as_ref().map(|v| v.clone().without_autodiff());
        let bad_obs_hw = bad_obs.reshape([ctx.history, ctx.worlds]);
        let bad_init_hw = bad_init_h
            .unsqueeze_dim::<2>(0)
            .expand([ctx.history, ctx.worlds]);
        let mut bad_hw = bad_obs_hw.bool_or(bad_init_hw);
        if let Some(vis) = &visual_storage {
            let bad_vis = vis
                .clone()
                .is_finite()
                .bool_not()
                .any_dim(2)
                .squeeze_dim::<2>(2);
            bad_hw = bad_hw.bool_or(bad_vis);
        }
        let live = ctx.live.clone().mask_fill(bad_hw, 0.0);
        let full_divisor = live.clone().sum().clamp_min(1.0);

        let mb_worlds = (ctx.regression_rows as usize / ctx.history.max(1)).clamp(1, ctx.worlds);
        let use_minibatch = mb_worlds < ctx.worlds;
        let batches_per_epoch = ctx.worlds.div_ceil(mb_worlds);
        let worlds_u32 = u32::try_from(ctx.worlds)
            .map_err(|_| Error::Invalid("too many rollout worlds".into()))?;
        let mut cached_epoch: Option<(usize, Vec<u32>)> = None;
        let mut world_chunk = ctx.chunk_rows.max(1);
        if let Some(vis_spec) = &self.spec.visual {
            let max_worlds =
                (20_000_000usize / ctx.history.saturating_mul(vis_spec.dim()).max(1)).max(1);
            world_chunk = world_chunk.min(max_worlds);
        }

        let mut losses = Vec::new();
        for step in 0..ctx.actor_steps {
            let (
                obs_step,
                visual_step,
                target_step,
                live_step,
                done_step,
                init_h_step,
                step_worlds,
                divisor,
            ) = if use_minibatch {
                let step_idx = step as usize;
                let epoch = step_idx / batches_per_epoch;
                let slot = step_idx % batches_per_epoch;
                if cached_epoch.as_ref().is_none_or(|(e, _)| *e != epoch) {
                    let epoch_u32 = u32::try_from(epoch)
                        .map_err(|_| Error::Invalid("too many regression epochs".into()))?;
                    cached_epoch =
                        Some((epoch, ctx.reg_key.child(epoch_u32).permutation(worlds_u32)));
                }
                let (_, perm) = cached_epoch
                    .as_ref()
                    .ok_or_else(|| Error::Invalid("missing cached epoch permutation".into()))?;
                let start = slot * mb_worlds;
                let end = (start + mb_worlds).min(ctx.worlds);
                let mb_ids = indices(&perm[start..end], ctx.device);
                let live_mb = live.clone().select(1, mb_ids.clone());
                let mb_divisor = live_mb.clone().sum().clamp_min(1.0);
                (
                    obs.clone().select(1, mb_ids.clone()),
                    visual_storage
                        .as_ref()
                        .map(|v| v.clone().select(1, mb_ids.clone())),
                    ctx.target.clone().select(1, mb_ids.clone()),
                    live_mb,
                    ctx.done.clone().select(1, mb_ids.clone()),
                    initial_hidden.clone().select(0, mb_ids),
                    end - start,
                    mb_divisor,
                )
            } else {
                (
                    obs.clone(),
                    visual_storage.clone(),
                    ctx.target.clone(),
                    live.clone(),
                    ctx.done.clone(),
                    initial_hidden.clone(),
                    ctx.worlds,
                    full_divisor.clone(),
                )
            };

            let model = self.trainable(ctx.precision);
            let mut gradients = Accumulator::default();
            for w0 in (0..step_worlds).step_by(world_chunk) {
                let w1 = (w0 + world_chunk).min(step_worlds);
                let cw = w1 - w0;
                let obs_chunk = obs_step.clone().slice_dim(1, w0..w1);
                let visual_chunk = visual_step.as_ref().map(|v| {
                    let chunk = v.clone().slice_dim(1, w0..w1).cast(DType::F32);
                    let bad = chunk.clone().is_finite().bool_not();
                    chunk.mask_fill(bad, 0.0)
                });
                let gru_in_chunk = model.encode_sequence(&obs_chunk, visual_chunk.as_ref())?;
                let target_chunk = target_step.clone().slice_dim(1, w0..w1);
                let live_chunk = live_step.clone().slice_dim(1, w0..w1);
                let done_chunk = done_step.clone().slice_dim(1, w0..w1);
                let mut h = init_h_step.clone().slice_dim(0, w0..w1);
                let mut chunk_loss: Option<Tensor<1>> = None;
                for t in 0..ctx.history {
                    if t > 0 {
                        let done_prev = done_chunk
                            .clone()
                            .slice_dim(0, (t - 1)..t)
                            .transpose()
                            .expand([cw, self.spec.recurrent_hidden]);
                        h = h.mask_fill(done_prev, 0.0);
                    }
                    let gru_in_t = gru_in_chunk
                        .clone()
                        .slice_dim(0, t..t + 1)
                        .squeeze_dim::<2>(0);
                    let target_t = target_chunk
                        .clone()
                        .slice_dim(0, t..t + 1)
                        .squeeze_dim::<2>(0);
                    let live_t = live_chunk
                        .clone()
                        .slice_dim(0, t..t + 1)
                        .squeeze_dim::<1>(0);
                    let (pred, h_next) = model.step_encoded(&gru_in_t, &h, ctx.precision);
                    let err = ((pred - target_t) * ctx.reg_weight.clone().unsqueeze_dim(0))
                        .square()
                        .mean_dim(1)
                        .squeeze_dim::<1>(1);
                    let step_loss = (err * live_t).sum() / divisor.clone();
                    chunk_loss = Some(match chunk_loss {
                        Some(acc) => acc + step_loss,
                        None => step_loss,
                    });
                    h = h_next;
                }
                if let Some(loss) = chunk_loss {
                    gradients.add(&loss, model.params())?;
                    losses.push(loss.without_autodiff());
                }
            }
            opt.step(self.params_mut(), gradients, ctx.lr_schedule, ctx.precision)?;
        }
        if let Some(norm) = &mut self.obs_norm {
            norm.update_from_batch(&obs_flat_raw, ctx.chunk_rows);
        }
        Ok(mean_loss_tensor(losses, f64::from(ctx.actor_steps)))
    }

    fn params(&self) -> Vec<&Parameter> {
        self.visual_cnn
            .iter()
            .flat_map(|cnn| cnn.params())
            .chain(self.gru.params())
            .chain(self.head.params())
            .collect()
    }

    fn params_mut(&mut self) -> Vec<&mut Parameter> {
        self.visual_cnn
            .iter_mut()
            .flat_map(|cnn| cnn.params_mut())
            .chain(self.gru.params_mut())
            .chain(self.head.params_mut())
            .collect()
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
    fn recurrent_vjp_matches_finite_differences_and_round_trips_checkpoint() -> Result<()> {
        let device = Device::flex();
        let mut spec = RecurrentSpec::new("policy", 3, 4);
        spec.hidden = [8, 0, 0];
        spec.obs_norm = true;
        spec.visual = Some(VisualEncoderSpec::depth_default("depth", 4, 4, 4));
        let policy_spec =
            crate::PolicySpec::new(spec, CriticSpec::new(3).with_hidden([8, 0, 0]), 2);
        let mut learner = Learner::<RecurrentPolicy>::with_spec(17, policy_spec, &device)?;

        // Run one update with done masking and visual CNN.
        let obs_w = Tensor::<3>::from_data(
            TensorData::new(
                (0..24).map(|i| (i as f32) * 0.05).collect::<Vec<_>>(),
                [2, 4, 3],
            ),
            &device,
        );
        let vis_w = Tensor::<3>::ones([2, 4, 16], &device) * 0.5;
        let done_w = Tensor::<2, Bool>::from_data(
            TensorData::new(
                vec![true, false, false, true, false, false, false, false],
                [2, 4],
            ),
            &device,
        );
        let batch = RolloutWindow {
            actor_obs: RecurrentWindowObs {
                obs: obs_w.clone(),
                visual: Some(vis_w),
                initial_hidden: learner.init_hidden(4, &device)?,
            },
            action: Tensor::zeros([2, 4, 2], &device),
            raw_loss_action_grad: Tensor::ones([2, 4, 2], &device) * 0.05,
            critic_pre: obs_w.clone(),
            critic_post: obs_w,
            reward: Tensor::ones([2, 4], &device),
            terminal: Tensor::zeros([2, 4], &device),
            done: done_w,
            next_value: Tensor::zeros([2, 4], &device),
        };
        let _ = learner.update(&batch, &Tensor::ones([2], &device), 4, 4)?;

        // Finite-difference check in FP32 (so BF16 quantization does not alias eps).
        let obs = Tensor::<2>::from_data(
            TensorData::new(vec![0.3f32, -0.4, 0.8, -0.2, 0.5, -0.1], [2, 3]),
            &device,
        );
        let vis = Tensor::<2>::ones([2, 16], &device) * 0.25;
        let h_prev = Tensor::<2>::from_data(
            TensorData::new(vec![0.1f32, -0.2, 0.3, -0.1, 0.2, 0.1, -0.3, 0.4], [2, 4]),
            &device,
        );
        let obs_batch = BTreeMap::from([("policy".into(), obs.clone()), ("depth".into(), vis)]);
        let step = learner
            .policy()
            .act_bptt_step(&obs_batch, &h_prev, true, DType::F32)?;
        let d_act = Tensor::<2>::from_data(
            TensorData::new(vec![0.5f32, -0.3, -0.2, 0.4], [2, 2]),
            &device,
        );
        let d_h_next = Tensor::<2>::from_data(
            TensorData::new(vec![0.2f32, 0.1, -0.1, 0.3, -0.2, 0.4, 0.1, -0.3], [2, 4]),
            &device,
        );
        let done = Tensor::<1, Bool>::zeros([2], &device);
        let vjp = learner.policy().bptt_vjp(
            &step.cache,
            &h_prev,
            &d_act,
            Some(&d_h_next),
            &done,
            DType::F32,
        )?;
        let d_obs = vjp
            .d_obs
            .get("policy")
            .expect("policy grad")
            .clone()
            .try_into_data()?
            .try_into_vec::<f32>()?;
        let d_h = vjp
            .d_hidden_prev
            .expect("hidden grad")
            .try_into_data()?
            .try_into_vec::<f32>()?;

        let d_act_v = d_act.try_into_data()?.try_into_vec::<f32>()?;
        let d_hn_v = d_h_next.try_into_data()?.try_into_vec::<f32>()?;
        let eval_obj = |o: Vec<f32>, h: Vec<f32>| -> Result<f32> {
            let ot = Tensor::<2>::from_data(TensorData::new(o, [2, 3]), &device);
            let ht = Tensor::<2>::from_data(TensorData::new(h, [2, 4]), &device);
            let (a, hn) = learner.policy().apply_from_visual_latent(
                &ot,
                step.cache.visual_latent.as_ref(),
                &ht,
                DType::F32,
            );
            let av = a.try_into_data()?.try_into_vec::<f32>()?;
            let hv = hn.try_into_data()?.try_into_vec::<f32>()?;
            Ok(av.iter().zip(&d_act_v).map(|(x, y)| x * y).sum::<f32>()
                + hv.iter().zip(&d_hn_v).map(|(x, y)| x * y).sum::<f32>())
        };
        let eps = 1e-3f32;
        let obs_v = obs.try_into_data()?.try_into_vec::<f32>()?;
        let h_v = h_prev.clone().try_into_data()?.try_into_vec::<f32>()?;
        for i in 0..obs_v.len() {
            let (mut p, mut m) = (obs_v.clone(), obs_v.clone());
            p[i] += eps;
            m[i] -= eps;
            let fd = (eval_obj(p, h_v.clone())? - eval_obj(m, h_v.clone())?) / (2.0 * eps);
            assert!(
                (d_obs[i] - fd).abs() < 1e-3,
                "obs[{i}]: {} vs {fd}",
                d_obs[i]
            );
        }
        for i in 0..h_v.len() {
            let (mut p, mut m) = (h_v.clone(), h_v.clone());
            p[i] += eps;
            m[i] -= eps;
            let fd = (eval_obj(obs_v.clone(), p)? - eval_obj(obs_v.clone(), m)?) / (2.0 * eps);
            assert!((d_h[i] - fd).abs() < 1e-3, "h[{i}]: {} vs {fd}", d_h[i]);
        }

        // Checkpoint round-trip preserves CNN + GRU + Head + obs_norm.
        let dir = tempfile::tempdir()?;
        let ckpt = dir.path().join("rec.bpk");
        learner.save(&ckpt)?;
        let restored = Learner::<RecurrentPolicy>::load(&ckpt, &device)?;
        let (a0, _) = learner.eval_act(&obs_batch, &h_prev)?;
        let (a1, _) = restored.eval_act(&obs_batch, &h_prev)?;
        let diff: f32 = (a0 - a1).abs().max().into_scalar();
        assert!(
            diff < 1e-6,
            "recurrent checkpoint round-trip mismatch: {diff}"
        );
        Ok(())
    }
}
