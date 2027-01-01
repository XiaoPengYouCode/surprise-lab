//! Motion-tracking two-stream [`ActorPolicy`] (goal encoder + history-conditioned action decoder
//! with optional 4-knot `linear-frames` interpolation folding).
//!
//! Lives in `surprise-tasks::tracking` rather than `surprise-rl`, demonstrating how task-specific
//! network topologies plug directly into [`surprise_rl::Learner`],
//! [`surprise_rl::collector::BpttRolloutCollector`], and [`surprise_rl::runner::OnPolicyRunner`]
//! without modifying `surprise-rl` core.

use burn::tensor::{Bool, DType, Device, FloatDType, Tensor};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use surprise_lab::envs::{ActionSpec, ObsBatch, ObsGroupsSpec};
use surprise_rl::collector::required_obs;
use surprise_rl::config::RunnerCfg;
use surprise_rl::nn::{
    Mlp, Parameter, cast_if_needed, mean_loss_tensor, sanitize_2d, sanitize_grad_2d,
};
use surprise_rl::optim::{Accumulator, Optimizer};
use surprise_rl::policy::{ActorPolicy, PolicySpec, PolicyStep, RegressionCtx, VjpOutput};
use surprise_rl::random::Key;
use surprise_rl::window::indices;
use surprise_rl::{Error, Result};

/// Canonical observation group name for dual-stream proprioceptive history observations.
pub const OBS_HISTORY: &str = "history";
/// Canonical observation group name for dual-stream motion-tracking goal observations.
pub const OBS_GOAL: &str = "goal";

pub const GOAL_FRAMES: usize = 4;
pub const LATENT: usize = 32;
pub const TAIL: usize = 6;
/// Hidden widths shared by the reference encoder and action decoder.
pub const ACTOR_HIDDEN: [usize; 4] = [2048, 1024, 512, 256];

const FRAMES: usize = if cfg!(feature = "linear-frames") {
    4
} else {
    10
};
const KNOTS: [usize; 4] = [0, 3, 6, 9];

const fn actor_dims(input: usize, hidden: [usize; 4], output: usize) -> [usize; 6] {
    let [a, b, c, d] = hidden;
    [input, a, b, c, d, output]
}

const fn default_actor_hidden() -> [usize; 4] {
    ACTOR_HIDDEN
}

fn policy_frames(input: &Tensor<2>, channels: usize) -> Tensor<2> {
    if cfg!(feature = "linear-frames") {
        Tensor::cat(
            KNOTS
                .iter()
                .map(|&t| input.clone().narrow(1, t * channels, channels))
                .collect(),
            1,
        )
    } else {
        input.clone()
    }
}

fn expand_policy_frame_grad(
    compact_grad: &Tensor<2>,
    channels: usize,
    zeros_gap: &Tensor<2>,
) -> Tensor<2> {
    if cfg!(feature = "linear-frames") {
        Tensor::cat(
            vec![
                compact_grad.clone().narrow(1, 0, channels),
                zeros_gap.clone(),
                compact_grad.clone().narrow(1, channels, channels),
                zeros_gap.clone(),
                compact_grad.clone().narrow(1, 2 * channels, channels),
                zeros_gap.clone(),
                compact_grad.clone().narrow(1, 3 * channels, channels),
            ],
            1,
        )
    } else {
        compact_grad.clone()
    }
}

/// For the ten-frame interpolant P x, (P x) W = x (Pᵀ W). Fold the initial
/// weights once; all later forwards, input gradients and updates use four knots.
#[cfg(feature = "linear-frames")]
fn fold_interpolation(w: &Tensor<2>, prefix: usize, channels: usize, suffix: usize) -> Tensor<2> {
    let mut parts = Vec::new();
    if prefix > 0 {
        parts.push(w.clone().narrow(0, 0, prefix));
    }
    let frame = |t| w.clone().narrow(0, prefix + t * channels, channels);
    for t in KNOTS {
        let mut knot = frame(t);
        for other in t.saturating_sub(2)..=(t + 2).min(9) {
            if other != t {
                let coefficient = if t.abs_diff(other) == 1 {
                    2. / 3.
                } else {
                    1. / 3.
                };
                knot = knot + frame(other) * coefficient;
            }
        }
        parts.push(knot);
    }
    if suffix > 0 {
        parts.push(w.clone().narrow(0, prefix + 10 * channels, suffix));
    }
    Tensor::cat(parts, 0)
}

/// Resolved specification for the two-stream motion-tracking actor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DualStreamSpec {
    pub history_group: String,
    pub history_dim: usize,
    pub goal_group: String,
    pub goal_dim: usize,
    #[serde(default = "default_actor_hidden")]
    pub hidden: [usize; 4],
}

impl<'de> Deserialize<'de> for DualStreamSpec {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Raw {
            history_group: String,
            history_dim: usize,
            goal_group: String,
            goal_dim: usize,
            #[serde(default = "default_actor_hidden")]
            hidden: [usize; 4],
        }
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Wire {
            Direct(Raw),
            Legacy {
                #[serde(rename = "DualStream")]
                dual: Raw,
            },
        }
        let raw = match Wire::deserialize(deserializer)? {
            Wire::Direct(r) | Wire::Legacy { dual: r } => r,
        };
        Ok(Self {
            history_group: raw.history_group,
            history_dim: raw.history_dim,
            goal_group: raw.goal_group,
            goal_dim: raw.goal_dim,
            hidden: raw.hidden,
        })
    }
}

impl DualStreamSpec {
    /// Resolves a [`PolicySpec<DualStreamSpec>`] from environment observation/action specs and
    /// `runner_cfg`'s critic configuration.
    pub fn policy_spec(
        obs_spec: &ObsGroupsSpec,
        action_spec: &ActionSpec,
        runner_cfg: &RunnerCfg,
    ) -> Result<PolicySpec<Self>> {
        let hist = obs_spec.get(OBS_HISTORY).ok_or_else(|| {
            Error::Invalid(format!(
                "environment missing dual-stream history observation group `{OBS_HISTORY}`"
            ))
        })?;
        let goal = obs_spec.get(OBS_GOAL).ok_or_else(|| {
            Error::Invalid(format!(
                "environment missing dual-stream goal observation group `{OBS_GOAL}`"
            ))
        })?;
        let critic = runner_cfg.build_critic_spec(obs_spec)?;
        let spec = PolicySpec::new(
            Self {
                history_group: OBS_HISTORY.into(),
                history_dim: hist.dim,
                goal_group: OBS_GOAL.into(),
                goal_dim: goal.dim,
                hidden: ACTOR_HIDDEN,
            },
            critic,
            action_spec.dim,
        );
        spec.validate_for::<DualStreamPolicy>()?;
        Ok(spec)
    }

    #[must_use]
    pub const fn hist_channels(&self) -> usize {
        self.history_dim / 10
    }

    #[must_use]
    pub const fn static_goal_dim(&self) -> usize {
        self.goal_dim.saturating_sub(TAIL)
    }
}

/// Per-step cache saved during BPTT forward for [`DualStreamPolicy`].
pub struct DualStreamStepCache {
    pub history_frames: Tensor<2>,
    pub goal_compact: Tensor<2>,
    pub dynamic_goal: Tensor<2>,
    pub latent: Tensor<2>,
    pub decoder_prods: Option<Vec<(Tensor<2>, Option<Tensor<2>>)>>,
}

/// Time-major compact observation window for [`DualStreamPolicy`].
pub struct DualStreamWindowObs {
    pub history: Tensor<3>,
    pub goal: Tensor<3>,
}

/// Two-stream motion-tracking actor: static-goal MLP encoder (`tanh` latent) + history/latent/tail
/// action decoder.
#[derive(Clone)]
pub struct DualStreamPolicy {
    spec: DualStreamSpec,
    joints: usize,
    encoder: Mlp,
    decoder: Mlp,
}

impl DualStreamPolicy {
    #[must_use]
    fn trainable(&self, precision: DType) -> Self {
        Self {
            spec: self.spec.clone(),
            joints: self.joints,
            encoder: self.encoder.trainable(precision),
            decoder: self.decoder.trainable(precision),
        }
    }

    #[must_use]
    pub fn encode(&self, static_goal: &Tensor<2>, precision: DType) -> Tensor<2> {
        self.encoder.apply(static_goal, precision).tanh()
    }

    #[must_use]
    fn decode_frames(
        &self,
        latent: &Tensor<2>,
        hist_frames: &Tensor<2>,
        tail: &Tensor<2>,
        precision: DType,
    ) -> Tensor<2> {
        self.decoder.apply(
            &Tensor::cat(
                vec![
                    cast_if_needed(latent.clone(), precision),
                    cast_if_needed(hist_frames.clone(), precision),
                    cast_if_needed(tail.clone(), precision),
                ],
                1,
            ),
            precision,
        )
    }

    #[must_use]
    fn decode_frames_saving_prods(
        &self,
        latent: &Tensor<2>,
        hist_frames: &Tensor<2>,
        tail: &Tensor<2>,
        precision: DType,
    ) -> (Tensor<2>, Vec<(Tensor<2>, Option<Tensor<2>>)>) {
        self.decoder.apply_saving_prods(
            &Tensor::cat(
                vec![
                    cast_if_needed(latent.clone(), precision),
                    cast_if_needed(hist_frames.clone(), precision),
                    cast_if_needed(tail.clone(), precision),
                ],
                1,
            ),
            precision,
        )
    }

    #[must_use]
    fn apply_compact(
        &self,
        hist_frames: &Tensor<2>,
        goal: &Tensor<2>,
        precision: DType,
    ) -> Tensor<2> {
        let static_dim = self.spec.static_goal_dim();
        let goal_dim = goal.dims()[1];
        let latent = self.encode(&goal.clone().slice_dim(1, 0..static_dim), precision);
        self.decode_frames(
            &latent,
            hist_frames,
            &goal.clone().slice_dim(1, static_dim..goal_dim),
            precision,
        )
    }

    #[must_use]
    pub fn apply(&self, history: &Tensor<2>, goal: &Tensor<2>, precision: DType) -> Tensor<2> {
        let hist_frames = policy_frames(history, self.spec.hist_channels());
        self.apply_compact(&hist_frames, goal, precision)
    }

    fn check_inputs(&self, history: &Tensor<2>, goal: &Tensor<2>) -> Result<()> {
        let [batch, hist_w] = history.dims();
        if hist_w != self.spec.history_dim {
            return Err(Error::ShapeMismatch {
                context: "dual_stream history",
                expected: format!("[{batch}, {}]", self.spec.history_dim),
                actual: format!("{:?}", history.dims()),
            });
        }
        if goal.dims() != [batch, self.spec.goal_dim] {
            return Err(Error::ShapeMismatch {
                context: "dual_stream goal",
                expected: format!("[{batch}, {}]", self.spec.goal_dim),
                actual: format!("{:?}", goal.dims()),
            });
        }
        Ok(())
    }
}

impl ActorPolicy for DualStreamPolicy {
    type Spec = DualStreamSpec;
    type Hidden = ();
    type StepCache = DualStreamStepCache;
    type WindowObs = DualStreamWindowObs;

    fn from_spec(spec: Self::Spec, joints: usize, key: Key, device: &Device) -> Result<Self> {
        Self::validate_spec(&spec, joints)?;
        let enc_dims = actor_dims(spec.static_goal_dim(), spec.hidden, LATENT);
        let dec_dims = actor_dims(LATENT + spec.history_dim + TAIL, spec.hidden, joints);
        let encoder = Mlp::new("['enc']", &enc_dims, 1., true, key.child(0), device)?;
        let mut decoder = Mlp::new("['dec']", &dec_dims, 0., true, key.child(1), device)?;
        #[cfg(feature = "linear-frames")]
        if let Some(w) = decoder.first_layer_weight_mut() {
            *w = fold_interpolation(w, LATENT, spec.hist_channels(), TAIL);
        }
        Ok(Self {
            spec,
            joints,
            encoder,
            decoder,
        })
    }

    fn spec(&self) -> &Self::Spec {
        &self.spec
    }

    fn set_spec(&mut self, spec: Self::Spec) {
        self.spec = spec;
    }

    fn arch_label(_spec: &Self::Spec) -> &'static str {
        "mimic_dual_stream"
    }

    fn primary_obs_group(spec: &Self::Spec) -> &str {
        &spec.history_group
    }

    fn summary_banner(spec: &Self::Spec, critic_dim: usize) -> String {
        format!("{}/{}/{critic_dim}", spec.history_dim, spec.goal_dim)
    }

    fn validate_spec(spec: &Self::Spec, joints: usize) -> Result<()> {
        if joints == 0 {
            return Err(Error::Invalid("action dimension must be positive".into()));
        }
        if spec.history_dim == 0 || !spec.history_dim.is_multiple_of(10) {
            return Err(Error::Invalid(format!(
                "dual-stream history_dim must be a positive multiple of 10, got {}",
                spec.history_dim
            )));
        }
        if spec.goal_dim <= TAIL {
            return Err(Error::Invalid(format!(
                "dual-stream goal_dim must exceed {TAIL}, got {}",
                spec.goal_dim
            )));
        }
        if spec.hidden.contains(&0) {
            return Err(Error::Invalid(format!(
                "dual-stream hidden widths must all be positive, got {:?}",
                spec.hidden
            )));
        }
        Ok(())
    }

    fn weights_compatible(a: &Self::Spec, b: &Self::Spec) -> bool {
        a.history_dim == b.history_dim && a.goal_dim == b.goal_dim && a.hidden == b.hidden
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
        let history = required_obs(obs, &self.spec.history_group)?;
        let goal = required_obs(obs, &self.spec.goal_group)?;
        self.check_inputs(history, goal)?;
        Ok((self.apply(history, goal, precision), ()))
    }

    fn act_bptt_step(
        &self,
        obs: &ObsBatch,
        _hidden: &Self::Hidden,
        need_vjp_cache: bool,
        precision: DType,
    ) -> Result<PolicyStep<Self::Hidden, Self::StepCache>> {
        let history = required_obs(obs, &self.spec.history_group)?;
        let goal = required_obs(obs, &self.spec.goal_group)?;
        self.check_inputs(history, goal)?;
        let static_dim = self.spec.static_goal_dim();
        let goal_dim = self.spec.goal_dim;
        let static_goal = goal.clone().slice_dim(1, 0..static_dim);
        let dynamic_goal = goal.clone().slice_dim(1, static_dim..goal_dim);
        let history_frames = policy_frames(history, self.spec.hist_channels());
        let latent = self.encode(&static_goal, precision);
        let (action, decoder_prods) = if need_vjp_cache {
            let (act, prods) =
                self.decode_frames_saving_prods(&latent, &history_frames, &dynamic_goal, precision);
            (act, Some(prods))
        } else {
            (
                self.decode_frames(&latent, &history_frames, &dynamic_goal, precision),
                None,
            )
        };
        Ok(PolicyStep {
            action: action.without_autodiff(),
            next_hidden: (),
            cache: DualStreamStepCache {
                history_frames,
                goal_compact: goal.clone(),
                dynamic_goal,
                latent: latent.without_autodiff(),
                decoder_prods,
            },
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
        let [batch, compact_w] = cache.history_frames.dims();
        let channels = self.spec.hist_channels();
        let expected_compact = FRAMES * channels;
        if compact_w != expected_compact {
            return Err(Error::ShapeMismatch {
                context: "dual_stream compact history",
                expected: format!("[{batch}, {expected_compact}]"),
                actual: format!("{:?}", cache.history_frames.dims()),
            });
        }
        if d_action.dims() != [batch, self.joints] {
            return Err(Error::ShapeMismatch {
                context: "dual_stream cotangent",
                expected: format!("[{batch}, {}]", self.joints),
                actual: format!("{:?}", d_action.dims()),
            });
        }

        let (safe_hist, bad_hist) = sanitize_2d(
            cache
                .history_frames
                .clone()
                .without_autodiff()
                .cast(DType::F32),
        );
        let (safe_lat, bad_lat) =
            sanitize_2d(cache.latent.clone().without_autodiff().cast(DType::F32));
        let (safe_dyn, bad_dyn) = sanitize_2d(
            cache
                .dynamic_goal
                .clone()
                .without_autodiff()
                .cast(DType::F32),
        );
        let (safe_cot, bad_cot) = sanitize_2d(d_action.clone().without_autodiff().cast(DType::F32));
        let bad_row = bad_hist.bool_or(bad_lat).bool_or(bad_dyn).bool_or(bad_cot);

        let (d_hist_compact, d_dyn_goal) = if let Some(prods) = cache.decoder_prods.as_deref()
            && let Some(d_in) = self
                .decoder
                .input_vjp_from_prods(prods, &safe_cot, precision)
        {
            let d_hist = d_in.clone().slice_dim(1, LATENT..LATENT + expected_compact);
            let d_dyn = d_in.slice_dim(
                1,
                LATENT + expected_compact..LATENT + expected_compact + TAIL,
            );
            (d_hist, d_dyn)
        } else {
            let h_in = safe_hist.autodiff().require_grad();
            let dyn_in = safe_dyn.autodiff().require_grad();
            let act = self.decode_frames(&safe_lat.autodiff(), &h_in, &dyn_in, precision);
            let grads = (act * safe_cot.autodiff()).sum().backward();
            let d_hist = h_in
                .grad(&grads)
                .ok_or(Error::MissingGradient("dual_stream history"))?;
            let d_dyn = dyn_in
                .grad(&grads)
                .ok_or(Error::MissingGradient("dual_stream dynamic goal"))?;
            (d_hist, d_dyn)
        };

        let d_hist_compact = sanitize_grad_2d(d_hist_compact, &bad_row);
        let d_dyn_goal = sanitize_grad_2d(d_dyn_goal, &bad_row);

        let device = d_hist_compact.device();
        let gap_zeros = Tensor::<2>::zeros([batch, 2 * channels], (&device, DType::F32));
        let d_hist = expand_policy_frame_grad(&d_hist_compact, channels, &gap_zeros);
        let d_static =
            Tensor::<2>::zeros([batch, self.spec.static_goal_dim()], (&device, DType::F32));
        let d_goal = Tensor::cat(vec![d_static, d_dyn_goal], 1);

        Ok(VjpOutput {
            d_obs: BTreeMap::from([
                (self.spec.history_group.clone(), d_hist),
                (self.spec.goal_group.clone(), d_goal),
            ]),
            d_hidden_prev: None,
        })
    }

    fn pack_window(
        &self,
        caches: &[Self::StepCache],
        _initial_hidden: Self::Hidden,
        storage: FloatDType,
    ) -> Result<Self::WindowObs> {
        let hist_seq: Vec<Tensor<2>> = caches
            .iter()
            .map(|c| c.history_frames.clone().cast(storage))
            .collect();
        let goal_seq: Vec<Tensor<2>> = caches
            .iter()
            .map(|c| c.goal_compact.clone().cast(storage))
            .collect();
        Ok(DualStreamWindowObs {
            history: Tensor::stack(hist_seq, 0),
            goal: Tensor::stack(goal_seq, 0),
        })
    }

    fn fit_regression(
        &mut self,
        window: &Self::WindowObs,
        ctx: &RegressionCtx<'_>,
        opt: &mut Optimizer,
    ) -> Result<Tensor<1>> {
        let hist_channels = self.spec.hist_channels();
        let compact_hist = FRAMES * hist_channels;
        let hist_w = window.history.dims()[2];
        let expected_hist = if hist_w == compact_hist {
            compact_hist
        } else {
            self.spec.history_dim
        };
        if window.history.dims() != [ctx.history, ctx.worlds, expected_hist] {
            return Err(Error::ShapeMismatch {
                context: "dual_stream window history",
                expected: format!("[{}, {}, {expected_hist}]", ctx.history, ctx.worlds),
                actual: format!("{:?}", window.history.dims()),
            });
        }
        if window.goal.dims() != [ctx.history, ctx.worlds, self.spec.goal_dim] {
            return Err(Error::ShapeMismatch {
                context: "dual_stream window goal",
                expected: format!("[{}, {}, {}]", ctx.history, ctx.worlds, self.spec.goal_dim),
                actual: format!("{:?}", window.goal.dims()),
            });
        }

        let m = ctx.history * ctx.worlds;
        let t = u32::try_from(ctx.history)
            .map_err(|_| Error::Invalid("too many rollout frames".into()))?;
        let w = u32::try_from(ctx.worlds)
            .map_err(|_| Error::Invalid("too many rollout worlds".into()))?;
        let target = ctx.target.clone().reshape([m, ctx.joints]);
        let live = ctx.live.clone().reshape([m]);

        let history_raw = window
            .history
            .clone()
            .without_autodiff()
            .reshape([m, hist_w]);
        let history_raw = cast_if_needed(history_raw, ctx.precision);
        let history = if hist_w == compact_hist {
            history_raw
        } else {
            policy_frames(&history_raw, hist_channels)
        };
        let goal_raw = window
            .goal
            .clone()
            .without_autodiff()
            .reshape([m, self.spec.goal_dim]);
        let goal = cast_if_needed(goal_raw, ctx.precision);

        let mut losses = Vec::new();
        for step in 0..ctx.actor_steps {
            let model = self.trainable(ctx.precision);
            let ids = ctx
                .reg_key
                .child(step)
                .regression_indices(ctx.regression_rows, t, w);
            let ids_t = indices(&ids, ctx.device);
            let (x_step, bad_x) = sanitize_2d(history.clone().select(0, ids_t.clone()));
            let (g_step, bad_g) = sanitize_2d(goal.clone().select(0, ids_t.clone()));
            let y_step = target.clone().select(0, ids_t.clone());
            let mask = live
                .clone()
                .select(0, ids_t)
                .mask_fill(bad_x.bool_or(bad_g), 0.0);
            let divisor = mask.clone().sum().clamp_min(1.);
            let mut gradients = Accumulator::default();
            for (chunk, subset) in ids.chunks(ctx.chunk_rows).enumerate() {
                let row = chunk * ctx.chunk_rows;
                let end = row + subset.len();
                let x = if subset.len() == ids.len() {
                    x_step.clone()
                } else {
                    x_step.clone().slice_dim(0, row..end)
                };
                let g = if subset.len() == ids.len() {
                    g_step.clone()
                } else {
                    g_step.clone().slice_dim(0, row..end)
                };
                let y = if subset.len() == ids.len() {
                    y_step.clone()
                } else {
                    y_step.clone().slice_dim(0, row..end)
                };
                let err = ((model.apply_compact(&x, &g, ctx.precision) - y)
                    * ctx.reg_weight.clone().unsqueeze_dim(0))
                .square()
                .mean_dim(1)
                .squeeze_dim::<1>(1);
                let chunk_mask = if subset.len() == ids.len() {
                    mask.clone()
                } else {
                    mask.clone().slice_dim(0, row..end)
                };
                let loss = (err * chunk_mask).sum() / divisor.clone();
                gradients.add(&loss, model.params())?;
                losses.push(loss.without_autodiff());
            }
            opt.step(self.params_mut(), gradients, ctx.lr_schedule, ctx.precision)?;
        }
        Ok(mean_loss_tensor(losses, f64::from(ctx.actor_steps)))
    }

    fn params(&self) -> Vec<&Parameter> {
        self.encoder.params().chain(self.decoder.params()).collect()
    }

    fn params_mut(&mut self) -> Vec<&mut Parameter> {
        self.encoder
            .params_mut()
            .chain(self.decoder.params_mut())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;
    use surprise_rl::{CriticSpec, Learner, RolloutWindow};

    #[test]
    fn dual_stream_external_policy_vjp_update_and_legacy_spec_compat() -> Result<()> {
        let device = Device::flex();
        let spec = DualStreamSpec {
            history_group: OBS_HISTORY.into(),
            history_dim: 20, // 10 frames * 2 channels
            goal_group: OBS_GOAL.into(),
            goal_dim: 14, // 8 static + 6 tail
            hidden: [16, 16, 8, 8],
        };
        let policy_spec = PolicySpec::new(spec, CriticSpec::new(6).with_hidden([8, 0, 0]), 2);
        let mut learner = Learner::<DualStreamPolicy>::with_spec(3, policy_spec, &device)?;

        let history = Tensor::<2>::from_data(
            TensorData::new(
                (0..40).map(|i| (i as f32) * 0.02).collect::<Vec<_>>(),
                [2, 20],
            ),
            &device,
        );
        let goal = Tensor::<2>::from_data(
            TensorData::new(
                (0..28)
                    .map(|i| -0.3 + (i as f32) * 0.03)
                    .collect::<Vec<_>>(),
                [2, 14],
            ),
            &device,
        );
        let obs_batch = BTreeMap::from([
            (OBS_HISTORY.into(), history.clone()),
            (OBS_GOAL.into(), goal.clone()),
        ]);
        let step = learner.act_bptt_step(&obs_batch, &(), true)?;
        let d_act = Tensor::<2>::from_data(
            TensorData::new(vec![0.4f32, -0.2, 0.1, 0.5], [2, 2]),
            &device,
        );
        let done = Tensor::<1, Bool>::zeros([2], &device);
        let vjp = learner.actor_bptt_vjp(&step.cache, &(), &d_act, None, &done)?;
        assert_eq!(vjp.d_obs.get(OBS_HISTORY).expect("d_hist").dims(), [2, 20]);
        assert_eq!(vjp.d_obs.get(OBS_GOAL).expect("d_goal").dims(), [2, 14]);
        assert!(vjp.d_hidden_prev.is_none());

        // Pack window + Learner::update + checkpoint round-trip.
        let win_obs = learner
            .policy()
            .pack_window(&[step.cache], (), FloatDType::F32)?;
        let hist_w = Tensor::cat(vec![win_obs.history.clone(), win_obs.history], 0);
        let goal_w = Tensor::cat(vec![win_obs.goal.clone(), win_obs.goal], 0);
        let batch = RolloutWindow {
            actor_obs: DualStreamWindowObs {
                history: hist_w,
                goal: goal_w,
            },
            action: Tensor::zeros([2, 2, 2], &device),
            raw_loss_action_grad: Tensor::ones([2, 2, 2], &device) * 0.05,
            critic_pre: Tensor::zeros([2, 2, 6], &device),
            critic_post: Tensor::zeros([2, 2, 6], &device),
            reward: Tensor::ones([2, 2], &device),
            terminal: Tensor::zeros([2, 2], &device),
            done: Tensor::zeros([2, 2], &device),
            next_value: Tensor::zeros([2, 2], &device),
        };
        let _ = learner.update(&batch, &Tensor::ones([2], &device), 4, 4)?;

        let dir = tempfile::tempdir()?;
        let ckpt = dir.path().join("dual.bpk");
        learner.save(&ckpt)?;
        let restored = Learner::<DualStreamPolicy>::load(&ckpt, &device)?;
        let (a0, ()) = learner.eval_act(&obs_batch, &())?;
        let (a1, ()) = restored.eval_act(&obs_batch, &())?;
        let diff: f32 = (a0 - a1).abs().max().into_scalar();
        assert!(diff < 1e-6, "dual_stream checkpoint mismatch: {diff}");

        // Legacy ActorArch::DualStream JSON deserializes cleanly into DualStreamSpec.
        let legacy_json = r#"{"DualStream":{"history_group":"history","history_dim":930,"goal_group":"goal","goal_dim":278}}"#;
        let parsed: DualStreamSpec = serde_json::from_str(legacy_json).expect("legacy json");
        assert_eq!(parsed.history_dim, 930);
        assert_eq!(parsed.goal_dim, 278);
        Ok(())
    }

    #[cfg(feature = "linear-frames")]
    #[test]
    fn four_knots_match_explicit_interpolation() {
        let device = Device::flex();
        let channels = 3;
        let w = Tensor::<2>::from_data(
            TensorData::new(
                (0..(LATENT + 10 * channels + TAIL) * 2)
                    .map(|i| (i as f32) * 0.01)
                    .collect::<Vec<_>>(),
                [LATENT + 10 * channels + TAIL, 2],
            ),
            &device,
        );
        let folded = fold_interpolation(&w, LATENT, channels, TAIL);
        let knots = Tensor::<2>::from_data(
            TensorData::new(
                (0..4 * channels)
                    .map(|i| (i as f32) * 0.1)
                    .collect::<Vec<_>>(),
                [1, 4 * channels],
            ),
            &device,
        );
        // Build explicit linear interpolation across all 10 frames from the 4 knots [0, 3, 6, 9].
        let k = |idx: usize| knots.clone().narrow(1, idx * channels, channels);
        let interp = Tensor::cat(
            vec![
                k(0),
                k(0) * (2.0 / 3.0) + k(1) * (1.0 / 3.0),
                k(0) * (1.0 / 3.0) + k(1) * (2.0 / 3.0),
                k(1),
                k(1) * (2.0 / 3.0) + k(2) * (1.0 / 3.0),
                k(1) * (1.0 / 3.0) + k(2) * (2.0 / 3.0),
                k(2),
                k(2) * (2.0 / 3.0) + k(3) * (1.0 / 3.0),
                k(2) * (1.0 / 3.0) + k(3) * (2.0 / 3.0),
                k(3),
            ],
            1,
        );
        let lat = Tensor::<2>::ones([1, LATENT], &device);
        let tail = Tensor::<2>::ones([1, TAIL], &device) * 0.5;
        let y_explicit = Tensor::cat(vec![lat.clone(), interp, tail.clone()], 1).matmul(w);
        let y_folded = Tensor::cat(vec![lat, knots, tail], 1).matmul(folded);
        let diff: f32 = (y_explicit - y_folded).abs().max().into_scalar();
        assert!(diff < 1e-4, "folded interpolation mismatch: {diff}");
    }
}
