use burn::tensor::{DType, Tensor};
use serde::{Deserialize, Serialize};

use crate::nn::{Parameter, ParameterRole};
use crate::{Error, Result};

/// Optimizer rule applied to non-Muon leaf parameters (input/output projections and critic matrices).
/// Decoupled weight decay in [`LeafOptim::AdamW`] is applied only to 2D weight matrices (`is_matrix`),
/// never to 1D biases or normalization gains.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LeafOptim {
    /// Standard pure Adam (Nesterov-Adam on actor leaves, default upstream NablaPO behavior).
    #[default]
    Adam,
    /// Decoupled weight decay (AdamW) on 2D non-Muon weight matrices (e.g. actor output head).
    AdamW { weight_decay: f64 },
}

impl LeafOptim {
    /// Returns the decoupled weight decay coefficient (`0.0` for [`LeafOptim::Adam`]).
    #[must_use]
    pub const fn weight_decay(self) -> f64 {
        match self {
            Self::Adam => 0.0,
            Self::AdamW { weight_decay } => weight_decay,
        }
    }
}

/// Configurable learning-rate and policy trust-region schedule for [`crate::Learner`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LrScheduleCfg {
    pub actor_lr: f64,
    pub critic_lr: f64,
    pub warmup_updates: f64,
    /// Peak actor boost multiplier during early updates (`3.0` from scratch, `1.5` for finetuning).
    pub boost_factor: f64,
    pub boost_hold: f64,
    pub boost_ramp: f64,
    pub decay_start: f64,
    pub decay_end: f64,
    pub lr_floor: f64,
    /// Optional late-stage actor LR cap `(start_update, cap_ratio)`.
    pub late_drop: Option<(f64, f64)>,
    /// Minimum trust-region step-size ratio applied to `action_targets`.
    pub trust_step_floor: f64,
    /// Optimizer variant for non-Muon leaf parameters (defaults to pure [`LeafOptim::Adam`]).
    #[serde(default)]
    pub leaf_optim: LeafOptim,
}

impl Default for LrScheduleCfg {
    fn default() -> Self {
        Self::from_scratch()
    }
}

impl LrScheduleCfg {
    /// Upstream NablaPO 24k-update from-scratch schedule (bit-for-bit identical to legacy constants).
    #[must_use]
    pub const fn from_scratch() -> Self {
        Self {
            actor_lr: 6e-4,
            critic_lr: 2e-4,
            warmup_updates: 100.0,
            boost_factor: 3.0,
            boost_hold: 500.0,
            boost_ramp: 300.0,
            decay_start: 1000.0,
            decay_end: 16000.0,
            lr_floor: 0.1,
            late_drop: Some((16000.0, 0.02)),
            trust_step_floor: 0.3,
            leaf_optim: LeafOptim::Adam,
        }
    }

    #[must_use]
    pub fn from_scratch_for(total_updates: usize) -> Self {
        let total = (total_updates.max(100)) as f64;
        let warmup = (total * 0.05).clamp(20.0, 100.0);
        let boost_hold = (total * 0.25).clamp(50.0, 500.0);
        let boost_ramp = (total * 0.10).clamp(30.0, 300.0);
        let decay_start = (boost_hold + boost_ramp).min(total * 0.5);
        Self {
            actor_lr: 6e-4,
            critic_lr: 2e-4,
            warmup_updates: warmup,
            boost_factor: 3.0,
            boost_hold,
            boost_ramp,
            decay_start,
            decay_end: total,
            lr_floor: 0.1,
            late_drop: Some(((total * 2.0 / 3.0).round(), 0.02)),
            trust_step_floor: 0.3,
            leaf_optim: LeafOptim::Adam,
        }
    }

    /// Fine-tuning schedule matched to `total_updates` (mild `1.5x` early boost + smooth cosine
    /// decay across the final ~73% of updates so high-precision landing/tracking polishes cleanly).
    #[must_use]
    pub fn finetune(total_updates: usize) -> Self {
        let total = (total_updates.max(100)) as f64;
        let warmup = (total * 0.035).clamp(20.0, 100.0);
        let boost_hold = (total * 0.1667).clamp(50.0, 500.0);
        let boost_ramp = (total * 0.10).clamp(30.0, 300.0);
        let decay_start = (boost_hold + boost_ramp).min(total * 0.5);
        Self {
            actor_lr: 6e-4,
            critic_lr: 2e-4,
            warmup_updates: warmup,
            boost_factor: 1.5,
            boost_hold,
            boost_ramp,
            decay_start,
            decay_end: total,
            lr_floor: 0.1,
            late_drop: None,
            trust_step_floor: 0.3,
            leaf_optim: LeafOptim::Adam,
        }
    }

    /// Selects the optimizer variant for non-Muon leaf parameters (e.g. [`LeafOptim::AdamW`]).
    #[must_use]
    pub const fn with_leaf_optim(mut self, leaf_optim: LeafOptim) -> Self {
        self.leaf_optim = leaf_optim;
        self
    }

    pub fn validate(&self) -> Result<()> {
        for (name, v) in [
            ("actor_lr", self.actor_lr),
            ("critic_lr", self.critic_lr),
            ("warmup_updates", self.warmup_updates),
            ("boost_factor", self.boost_factor),
            ("boost_ramp", self.boost_ramp),
            ("decay_start", self.decay_start),
            ("decay_end", self.decay_end),
            ("lr_floor", self.lr_floor),
            ("trust_step_floor", self.trust_step_floor),
        ] {
            if !v.is_finite() {
                return Err(Error::Invalid(format!(
                    "non-finite LrScheduleCfg.{name}: {v}"
                )));
            }
        }
        if self.actor_lr <= 0.0 || self.critic_lr <= 0.0 {
            return Err(Error::Invalid(
                "actor_lr and critic_lr must be positive".into(),
            ));
        }
        if self.warmup_updates <= 0.0 || self.boost_ramp <= 0.0 {
            return Err(Error::Invalid(
                "warmup_updates and boost_ramp must be positive".into(),
            ));
        }
        if self.boost_factor < 1.0 {
            return Err(Error::Invalid("boost_factor must be >= 1.0".into()));
        }
        if self.decay_end <= self.decay_start {
            return Err(Error::Invalid(format!(
                "decay_end ({}) must exceed decay_start ({})",
                self.decay_end, self.decay_start
            )));
        }
        if !(0.0..=1.0).contains(&self.lr_floor) || !(0.0..=1.0).contains(&self.trust_step_floor) {
            return Err(Error::Invalid(
                "lr_floor and trust_step_floor must lie in [0, 1]".into(),
            ));
        }
        let wd = self.leaf_optim.weight_decay();
        if !wd.is_finite() || wd < 0.0 {
            return Err(Error::Invalid(format!(
                "leaf_optim.weight_decay must be finite and >= 0: {wd}"
            )));
        }
        Ok(())
    }

    #[must_use]
    pub fn decay_fraction(&self, update: f64, floor: f64) -> f64 {
        let span = (self.decay_end - self.decay_start).max(1.0);
        let t = ((update - self.decay_start) / span).clamp(0.0, 1.0);
        floor + (1.0 - floor) * (1.0 + (std::f64::consts::PI * t).cos()) / 2.0
    }

    #[must_use]
    pub fn rate(&self, count: u32, actor: bool) -> f64 {
        let steps = if actor { 8.0 } else { 20.0 };
        let update = f64::from(count) / steps;
        let ratio =
            (update / self.warmup_updates).min(1.0) * self.decay_fraction(update, self.lr_floor);
        if actor {
            let capped = match self.late_drop {
                Some((start, cap)) if update >= start => ratio.min(cap),
                _ => ratio,
            };
            let extra = self.boost_factor - 1.0;
            self.actor_lr
                * capped
                * (1.0
                    + extra * (1.0 - (update - self.boost_hold) / self.boost_ramp).clamp(0.0, 1.0))
        } else {
            self.critic_lr * ratio
        }
    }
}

pub fn ema<const D: usize>(old: &Tensor<D>, new: &Tensor<D>, decay: f64) -> Tensor<D> {
    if let Some(out) = surprise_kernel::ops::try_ema(old, new, decay) {
        return out;
    }
    old.clone() * decay + new.clone() * (1.0 - decay)
}

fn nesterov(m: &Tensor<2>, g: &Tensor<2>, beta: f64, t: f64) -> Tensor<2> {
    m.clone() * (beta / (1. - beta.powf(t + 1.))) + g.clone() * ((1. - beta) / (1. - beta.powf(t)))
}

fn orthogonalize(moment: Tensor<2>, precision: DType) -> Tensor<2> {
    let [rows, cols] = moment.dims();
    let transposed = rows > cols;
    let x = if transposed {
        moment.transpose()
    } else {
        moment
    };
    let norm = x.clone().square().sum().sqrt().unsqueeze_dim(0);
    let mut x = x / (norm + 1e-8);
    if precision != DType::F32 {
        x = x.cast(precision);
        for _ in 0..5 {
            let a = x.clone().matmul(x.clone().transpose());
            let aa = a.clone().matmul(a.clone());
            let b = (a.cast(DType::F32) * -4.775 + aa.cast(DType::F32) * 2.0315).cast(precision);
            let bx = b.matmul(x.clone());
            x = (x.cast(DType::F32) * 3.4445 + bx.cast(DType::F32)).cast(precision);
        }
        x = x.cast(DType::F32);
    } else {
        for _ in 0..5 {
            let a = x.clone().matmul(x.clone().transpose());
            let b = a.clone() * -4.775 + a.clone().matmul(a) * 2.0315;
            x = x.clone() * 3.4445 + b.matmul(x);
        }
    }
    let scale = 0.1 * (rows.max(cols) as f64).sqrt();
    if transposed {
        x.transpose() * scale
    } else {
        x * scale
    }
}

#[derive(Clone)]
pub(crate) enum Moment {
    Muon(Tensor<2>),
    Adam(Tensor<2>, Box<Tensor<2>>),
}

#[derive(Clone)]
pub struct Optimizer {
    pub(crate) state: Vec<Moment>,
    pub(crate) count: u32,
    actor: bool,
}

#[derive(Default)]
pub struct Accumulator {
    sums: Vec<Tensor<2>>,
}

impl Accumulator {
    pub fn add<'a>(
        &mut self,
        loss: &Tensor<1>,
        params: impl IntoIterator<Item = &'a Parameter>,
    ) -> Result<()> {
        let mut grads = loss.backward();
        let incoming = params.into_iter().map(|p| {
            p.value
                .grad_remove(&mut grads)
                .map(|g| g.cast(DType::F32))
                .ok_or_else(|| {
                    Error::Invalid(format!("no gradient retained for parameter {}", p.name))
                })
        });
        if self.sums.is_empty() {
            self.sums = incoming.collect::<Result<Vec<_>>>()?;
        } else {
            for (sum, add) in self.sums.iter_mut().zip(incoming) {
                *sum = sum.clone() + add?;
            }
        }
        Ok(())
    }
}

impl Optimizer {
    pub fn new<'a>(params: impl IntoIterator<Item = &'a Parameter>, actor: bool) -> Self {
        let state = params
            .into_iter()
            .map(|p| {
                let zero = p.value.zeros_like();
                match p.role {
                    ParameterRole::Muon => Moment::Muon(zero),
                    ParameterRole::Adam(_) => Moment::Adam(zero.clone(), Box::new(zero)),
                }
            })
            .collect();
        Self {
            state,
            count: 0,
            actor,
        }
    }

    pub fn step<'a>(
        &mut self,
        params: impl IntoIterator<Item = &'a mut Parameter>,
        grad: Accumulator,
        schedule: &LrScheduleCfg,
        precision: DType,
    ) -> Result<()> {
        self.step_with_grads(params, grad.sums, schedule, precision, true)
    }

    pub(crate) fn step_with_grads<'a>(
        &mut self,
        params: impl IntoIterator<Item = &'a mut Parameter>,
        grad_sums: Vec<Tensor<2>>,
        schedule: &LrScheduleCfg,
        precision: DType,
        #[allow(unused_variables)] allow_fused_metal: bool,
    ) -> Result<()> {
        let lr = schedule.rate(self.count, self.actor);
        if allow_fused_metal
            && matches!(precision, DType::F32 | DType::BF16)
            && let Some(norm_cube) = surprise_kernel::ops::global_grad_norm(&grad_sums)
        {
            self.count += 1;
            let t = f64::from(self.count);
            for ((p, g), slot) in params.into_iter().zip(grad_sums).zip(&mut self.state) {
                match (slot, p.role) {
                    (Moment::Muon(m), ParameterRole::Muon) => {
                        let (p_new, m_new) = surprise_kernel::ops::muon_step_fused(
                            &p.value, &g, m, &norm_cube, t, lr, precision,
                        );
                        *m = m_new;
                        p.value = p_new;
                    }
                    (Moment::Adam(m, v), ParameterRole::Adam(mult)) => {
                        let b1 = 0.9f64;
                        let b2 = if self.actor { 0.95f64 } else { 0.999f64 };
                        let wd = if p.is_matrix {
                            schedule.leaf_optim.weight_decay()
                        } else {
                            0.0
                        };
                        let (p_new, m_new, v_new) = surprise_kernel::ops::adam_step_fused(
                            &p.value, &g, m, v, &norm_cube, b1, b2, t, lr, mult, wd, self.actor,
                        );
                        *m = m_new;
                        **v = v_new;
                        p.value = p_new;
                    }
                    _ => {
                        return Err(Error::Invalid(format!(
                            "inconsistent optimizer state for {}",
                            p.name
                        )));
                    }
                }
            }
            return Ok(());
        }

        let norms = grad_sums.iter().map(|g| g.clone().square().sum()).collect();
        let norm = Tensor::cat(norms, 0)
            .sum()
            .sqrt()
            .clamp_min(1.)
            .unsqueeze_dim(0);
        self.count += 1;
        let t = f64::from(self.count);
        for ((p, g), slot) in params.into_iter().zip(grad_sums).zip(&mut self.state) {
            let mut g = g / norm.clone();
            if self.actor {
                g = g.clamp(-0.1, 0.1);
            }
            let (update, decay_factor) = match (slot, p.role) {
                (Moment::Muon(m), ParameterRole::Muon) => {
                    *m = ema(m, &g, 0.95);
                    (orthogonalize(nesterov(m, &g, 0.95, t), precision), 1.0)
                }
                (Moment::Adam(m, v), ParameterRole::Adam(mult)) => {
                    let b1 = 0.9f64;
                    let b2 = if self.actor { 0.95f64 } else { 0.999f64 };
                    *m = ema(m, &g, b1);
                    **v = ema(v, &g.clone().square(), b2);
                    let m_hat = if self.actor {
                        nesterov(m, &g, b1, t)
                    } else {
                        m.clone() / (1. - b1.powf(t))
                    };
                    let wd = if p.is_matrix {
                        schedule.leaf_optim.weight_decay()
                    } else {
                        0.0
                    };
                    let decay = (1.0 - lr * mult * wd).clamp(0.0, 1.0);
                    (
                        m_hat / ((v.as_ref().clone() / (1. - b2.powf(t))).sqrt() + 1e-8) * mult,
                        decay,
                    )
                }
                _ => {
                    return Err(Error::Invalid(format!(
                        "inconsistent optimizer state for {}",
                        p.name
                    )));
                }
            };
            let base = if decay_factor < 1.0 {
                p.value.clone() * decay_factor
            } else {
                p.value.clone()
            };
            p.value = base - update * lr;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::Device;

    use super::*;

    #[test]
    fn muon_orthogonalize_preserves_invariants_across_wide_and_tall() {
        let d = &Device::flex();
        // Wide matrix (2x3) and its tall transpose (3x2) exercise both branches of `orthogonalize`.
        let wide = Tensor::from_data([[0.248f32, -0.177, 0.39], [0.116, 0.71, -0.32]], d);
        let tall = wide.clone().transpose();

        let orth_wide = orthogonalize(wide.clone(), DType::F32);
        let orth_tall = orthogonalize(tall, DType::F32);

        // 1. Transpose equivariance: orthogonalize(M^T) == orthogonalize(M)^T.
        let transpose_diff: f32 = (orth_tall.transpose() - orth_wide.clone())
            .abs()
            .max()
            .into_scalar();
        assert!(
            transpose_diff < 1e-6,
            "transpose equivariance diff={transpose_diff}"
        );

        // 2. Positive scale invariance: Frobenius normalization makes output invariant to c > 0.
        let orth_scaled = orthogonalize(wide * 7.5, DType::F32);
        let scale_diff: f32 = (orth_scaled - orth_wide.clone()).abs().max().into_scalar();
        assert!(scale_diff < 1e-5, "scale invariance diff={scale_diff}");

        // 3. Orthonormal rows stay strictly orthogonal with equal singular values, scaled by 0.1 * sqrt(max(r,c)).
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let q = Tensor::from_data([[s, s, 0.0f32], [0.0, 0.0, 1.0]], d);
        let scale = 0.1 * (3.0f32).sqrt();
        let norm_q = orthogonalize(q, DType::F32) / scale;
        let gram = norm_q
            .clone()
            .matmul(norm_q.transpose())
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        assert!(
            (gram[0] - gram[3]).abs() < 1e-5,
            "equal singular values drifted: {gram:?}"
        );
        assert!(
            gram[1].abs() < 1e-5 && gram[2].abs() < 1e-5,
            "orthonormal rows lost orthogonality: {gram:?}"
        );
        assert!(
            gram[0] > 0.5 && gram[0] < 1.5,
            "unexpected Newton-Schulz fixed-point norm: {gram:?}"
        );
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    #[test]
    fn fused_optimizer_step_matches_reference_on_metal() {
        use burn::tensor::TensorData;
        let device = surprise_kernel::default_metal_device().expect("native Metal device");
        let schedule = LrScheduleCfg::from_scratch();
        let make_tensor = |rows: usize, cols: usize, seed: f32| {
            let data: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32 + seed) * 0.19).sin() * 0.4)
                .collect();
            Tensor::<2>::from_data(TensorData::new(data, [rows, cols]), &device)
        };
        for actor in [true, false] {
            for precision in [DType::F32, DType::BF16] {
                let mut params_fused = vec![
                    Parameter {
                        name: "w_muon".into(),
                        value: make_tensor(64, 128, 1.0),
                        role: if actor {
                            ParameterRole::Muon
                        } else {
                            ParameterRole::Adam(1.0)
                        },
                        is_matrix: true,
                    },
                    Parameter {
                        name: "w_muon_tall".into(),
                        value: make_tensor(96, 48, 2.0),
                        role: if actor {
                            ParameterRole::Muon
                        } else {
                            ParameterRole::Adam(0.5)
                        },
                        is_matrix: true,
                    },
                    Parameter {
                        name: "bias".into(),
                        value: make_tensor(1, 128, 3.0),
                        role: ParameterRole::Adam(1.0),
                        is_matrix: false,
                    },
                ];
                let mut params_ref = params_fused.clone();
                let mut opt_fused = Optimizer::new(params_fused.iter(), actor);
                let mut opt_ref = Optimizer::new(params_ref.iter(), actor);

                for step_i in 0..3 {
                    let grads: Vec<Tensor<2>> = vec![
                        make_tensor(64, 128, 10.0 + step_i as f32),
                        make_tensor(96, 48, 20.0 + step_i as f32),
                        make_tensor(1, 128, 30.0 + step_i as f32),
                    ];
                    opt_fused
                        .step_with_grads(
                            params_fused.iter_mut(),
                            grads.clone(),
                            &schedule,
                            precision,
                            true,
                        )
                        .expect("fused step");
                    opt_ref
                        .step_with_grads(params_ref.iter_mut(), grads, &schedule, precision, false)
                        .expect("ref step");
                }
                for (pf, pr) in params_fused.iter().zip(params_ref.iter()) {
                    let err = (pf.value.clone() - pr.value.clone())
                        .abs()
                        .max()
                        .into_scalar::<f32>();
                    let tol = if precision == DType::BF16 { 5e-5 } else { 1e-6 };
                    assert!(
                        err < tol,
                        "actor={actor} precision={precision:?} param={} err={err}",
                        pf.name
                    );
                }
            }
        }
    }
}
