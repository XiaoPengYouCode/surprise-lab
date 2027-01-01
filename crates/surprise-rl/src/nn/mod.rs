//! Reusable neural network building blocks for NablaPO policies and critics.
//!
//! External crates (such as `surprise-tasks`) can compose [`Mlp`], [`GruCell`],
//! [`Conv2dEncoder`], and [`ObsNormalizer`] to build custom [`crate::policy::ActorPolicy`]
//! implementations without duplicating Burn/Muon/autodiff plumbing.

pub mod cnn;

pub use cnn::{CnnActivation, CnnCfg, CnnNorm, Conv2dEncoder, VisualEncoderSpec};

use crate::{
    CriticSpec, Result,
    random::{Key, Keys},
};
use burn::tensor::{Bool, DType, Device, Tensor, activation};
use std::sync::OnceLock;

/// Default feed-forward / recurrent actor MLP hidden layer widths.
pub const DEFAULT_FF_ACTOR_HIDDEN: [usize; 3] = [512, 256, 128];
/// Default critic MLP hidden layer widths (`0` terminates unused slots).
pub const DEFAULT_CRITIC_HIDDEN: [usize; 3] = [256, 128, 0];

const OBS_NORM_DECAY: f64 = 0.99;

/// Optimizer update role assigned to a trainable [`Parameter`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum ParameterRole {
    /// AdamW update with per-parameter learning-rate multiplier.
    Adam(f64),
    /// Muon orthogonalized momentum update for hidden weight matrices.
    Muon,
}

/// A named trainable 2D tensor parameter with its optimizer role.
#[derive(Clone)]
pub struct Parameter {
    pub name: String,
    pub value: Tensor<2>,
    pub role: ParameterRole,
    pub is_matrix: bool,
}

#[derive(Clone)]
struct Layer {
    weight: Parameter,
    weight_bf16: OnceLock<Tensor<2>>,
    bias: Parameter,
    norm: Option<(Parameter, Parameter)>,
}

/// Multi-layer perceptron with fused LayerNorm + SiLU hidden activations and optional BF16 weight
/// caching.
#[derive(Clone)]
pub struct Mlp(Vec<Layer>);

/// Initializes a `[input, output]` matrix from a truncated normal distribution scaled by
/// `sqrt(variance / input) / 0.8796257`, or zeros when `variance == 0.0`.
pub fn truncated_matrix(
    input: usize,
    output: usize,
    variance: f32,
    key: Key,
    device: &Device,
) -> Result<Tensor<2>> {
    let shape = [input, output];
    if variance == 0. {
        return Ok(Tensor::zeros(shape, (device, DType::F32)));
    }
    let scale = (variance / input as f32).sqrt() / 0.8796257;
    let weights = Keys::root(key, device)
        .truncated_normal(input * output)
        .map_err(|source| crate::Error::Initialization {
            input,
            output,
            source,
        })?;
    Ok(weights.reshape(shape) * f64::from(scale))
}

/// Casts a 2D tensor to `precision` only when its current dtype differs.
#[must_use]
pub fn cast_if_needed(tensor: Tensor<2>, precision: DType) -> Tensor<2> {
    if tensor.dtype() == precision {
        tensor
    } else {
        tensor.cast(precision)
    }
}

impl Layer {
    fn weight_for(&self, precision: DType) -> Tensor<2> {
        if self.weight.value.dtype() == precision {
            self.weight.value.clone()
        } else if precision == DType::BF16 && !self.weight.value.is_autodiff() {
            self.weight_bf16
                .get_or_init(|| self.weight.value.clone().cast(DType::BF16))
                .clone()
        } else {
            self.weight.value.clone().cast(precision)
        }
    }
}

impl Mlp {
    /// Builds an MLP with layer widths `dims` (`dims.len() >= 2`), output layer scale `out_scale`,
    /// and Muon hidden-layer assignment when `actor == true`.
    pub fn new(
        name: &str,
        dims: &[usize],
        out_scale: f32,
        actor: bool,
        key: Key,
        device: &Device,
    ) -> Result<Self> {
        if dims.len() < 2 {
            return Err(crate::Error::Invalid(
                "MLP requires at least input and output dimensions".into(),
            ));
        }
        if dims.contains(&0) {
            return Err(crate::Error::Invalid(format!(
                "MLP layer dimensions must all be positive, got {dims:?}"
            )));
        }
        let layers = dims
            .windows(2)
            .enumerate()
            .map(|(index, pair)| {
                let (input, output) = (pair[0], pair[1]);
                let last = index + 2 == dims.len();
                let muon = actor && index > 0 && !last;
                let weight_role = if muon {
                    ParameterRole::Muon
                } else {
                    ParameterRole::Adam(if index == 0 { 1. } else { 256. / input as f64 })
                };
                let variance = if index == 0 {
                    2.
                } else if last {
                    out_scale * out_scale
                } else {
                    1.
                };
                let param = |slot, value, role| Parameter {
                    name: format!("{name}[{index}][{slot}]"),
                    value,
                    role,
                    is_matrix: slot == 0,
                };
                let index = u32::try_from(index)
                    .map_err(|_| crate::Error::Invalid("MLP depth exceeds u32".into()))?;
                let bias_role = ParameterRole::Adam(1.);
                Ok(Layer {
                    weight: param(
                        0,
                        truncated_matrix(input, output, variance, key.child(index), device)?,
                        weight_role,
                    ),
                    weight_bf16: OnceLock::new(),
                    bias: param(
                        1,
                        Tensor::zeros([1, output], (device, DType::F32)),
                        bias_role,
                    ),
                    norm: (!last).then(|| {
                        (
                            param(
                                2,
                                Tensor::ones([1, output], (device, DType::F32)),
                                bias_role,
                            ),
                            param(
                                3,
                                Tensor::zeros([1, output], (device, DType::F32)),
                                bias_role,
                            ),
                        )
                    }),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self(layers))
    }

    /// Mutable reference to the first linear layer's weight matrix (clearing its BF16 cache).
    pub fn first_layer_weight_mut(&mut self) -> Option<&mut Tensor<2>> {
        let first = self.0.first_mut()?;
        first.weight_bf16 = OnceLock::new();
        Some(&mut first.weight.value)
    }

    /// Iterates over all parameters in deterministic layer order.
    pub fn params(&self) -> impl Iterator<Item = &Parameter> {
        self.0.iter().flat_map(|layer| {
            [&layer.weight, &layer.bias]
                .into_iter()
                .chain(layer.norm.iter().flat_map(|(gain, bias)| [gain, bias]))
        })
    }

    /// Iterates mutably over all parameters, invalidating cached BF16 weights.
    pub fn params_mut(&mut self) -> impl Iterator<Item = &mut Parameter> {
        for layer in &mut self.0 {
            layer.weight_bf16 = OnceLock::new();
        }
        self.0.iter_mut().flat_map(|layer| {
            [&mut layer.weight, &mut layer.bias]
                .into_iter()
                .chain(layer.norm.iter_mut().flat_map(|(gain, bias)| [gain, bias]))
        })
    }

    /// Returns an autodiff-enabled clone whose matrix weights are cast once to `precision`.
    #[must_use]
    pub fn trainable(&self, precision: DType) -> Self {
        let mut model = self.clone();
        for param in model.params_mut() {
            if param.is_matrix {
                param.value = param.value.clone().cast(precision);
            }
            param.value = param.value.clone().autodiff().require_grad();
        }
        model
    }

    /// Forward pass returning the F32 output tensor.
    #[must_use]
    pub fn apply(&self, input: &Tensor<2>, precision: DType) -> Tensor<2> {
        let mut x = input.clone();
        for layer in &self.0 {
            let prod = cast_if_needed(x, precision).matmul(layer.weight_for(precision));
            x = if let Some((gain, bias)) = &layer.norm {
                normalized_silu_fused(prod, &layer.bias.value, &gain.value, &bias.value, precision)
            } else {
                cast_if_needed(prod, DType::F32) + layer.bias.value.clone()
            };
        }
        x
    }

    /// Forward pass that also saves pre-activation products and LayerNorm stats for fast fused
    /// input VJP via [`Self::input_vjp_from_prods`].
    #[must_use]
    pub fn apply_saving_prods(
        &self,
        input: &Tensor<2>,
        precision: DType,
    ) -> (Tensor<2>, Vec<(Tensor<2>, Option<Tensor<2>>)>) {
        let mut x = input.clone();
        let mut prods = Vec::with_capacity(self.0.len().saturating_sub(1));
        for layer in &self.0 {
            let prod = cast_if_needed(x, precision).matmul(layer.weight_for(precision));
            x = if let Some((gain, bias)) = &layer.norm {
                let prod_saved = prod.clone().without_autodiff();
                let (out, stats) = normalized_silu_fused_saving_stats(
                    prod,
                    &layer.bias.value,
                    &gain.value,
                    &bias.value,
                    precision,
                );
                prods.push((prod_saved, stats));
                out
            } else {
                cast_if_needed(prod, DType::F32) + layer.bias.value.clone()
            };
        }
        (x, prods)
    }

    /// Computes exact input VJP (`dL/d_input`) directly from saved forward products without
    /// rebuilding an autodiff graph.
    #[must_use]
    pub fn input_vjp_from_prods(
        &self,
        prods: &[(Tensor<2>, Option<Tensor<2>>)],
        cotangent: &Tensor<2>,
        precision: DType,
    ) -> Option<Tensor<2>> {
        let mut g = cast_if_needed(cotangent.clone().without_autodiff(), precision);
        let mut prod_idx = prods.len();
        for layer in self.0.iter().rev() {
            if layer.weight.value.is_autodiff() {
                return None;
            }
            if let Some((gain, bias)) = &layer.norm {
                prod_idx = prod_idx.checked_sub(1)?;
                let (prod, stats) = &prods[prod_idx];
                if prod.dims() != g.dims() {
                    return None;
                }
                g = surprise_kernel::activation::input_vjp_fused(
                    prod,
                    &layer.bias.value,
                    &gain.value,
                    &bias.value,
                    &g,
                    stats.as_ref(),
                )?;
            }
            g = cast_if_needed(g, precision).matmul(layer.weight_for(precision).transpose());
        }
        if prod_idx != 0 {
            return None;
        }
        Some(cast_if_needed(g, DType::F32))
    }
}

pub(crate) fn normalized_silu_fused_saving_stats(
    prod: Tensor<2>,
    lin_bias: &Tensor<2>,
    gain: &Tensor<2>,
    norm_bias: &Tensor<2>,
    out_dtype: DType,
) -> (Tensor<2>, Option<Tensor<2>>) {
    if let Some((out, stats)) = surprise_kernel::activation::apply_fused_saving_stats(
        prod.clone(),
        lin_bias.clone(),
        gain.clone(),
        norm_bias.clone(),
        out_dtype,
    ) {
        return (out, Some(stats));
    }
    (
        normalized_silu_fused(prod, lin_bias, gain, norm_bias, out_dtype),
        None,
    )
}

/// Fused bias + LayerNorm + SiLU activation with automatic CPU fallback.
#[must_use]
pub fn normalized_silu_fused(
    prod: Tensor<2>,
    lin_bias: &Tensor<2>,
    gain: &Tensor<2>,
    norm_bias: &Tensor<2>,
    out_dtype: DType,
) -> Tensor<2> {
    if let Some(out) = surprise_kernel::activation::apply_fused(
        prod.clone(),
        lin_bias.clone(),
        gain.clone(),
        norm_bias.clone(),
        out_dtype,
    ) {
        return out;
    }
    let h = cast_if_needed(prod, DType::F32) + lin_bias.clone();
    reference_activation(h, gain, norm_bias)
}

fn reference_activation(h: Tensor<2>, gain: &Tensor<2>, bias: &Tensor<2>) -> Tensor<2> {
    let mean = h.clone().mean_dim(1);
    let var = (h.clone().square().mean_dim(1) - mean.clone().square()).clamp_min(0.);
    activation::silu((h - mean) / (var + 1e-5).sqrt() * gain.clone() + bias.clone())
}

/// Single-layer GRU cell (`x_t, h_{t-1} -> h_t`).
#[derive(Clone)]
pub struct GruCell {
    w_ih: Parameter,
    w_hh: Parameter,
    b_ih: Parameter,
    b_hh: Parameter,
    hidden_dim: usize,
}

impl GruCell {
    /// Creates a GRU cell with `input_dim` input width and `hidden_dim` state width.
    pub fn new(input_dim: usize, hidden_dim: usize, key: Key, device: &Device) -> Result<Self> {
        if input_dim == 0 || hidden_dim == 0 {
            return Err(crate::Error::Invalid(format!(
                "GRU dimensions must be positive, got input_dim={input_dim}, hidden_dim={hidden_dim}"
            )));
        }
        let gates = 3 * hidden_dim;
        Ok(Self {
            w_ih: Parameter {
                name: "['gru'][0]".into(),
                value: truncated_matrix(input_dim, gates, 1.0, key.child(0), device)?,
                role: ParameterRole::Adam(1.0),
                is_matrix: true,
            },
            w_hh: Parameter {
                name: "['gru'][1]".into(),
                value: truncated_matrix(hidden_dim, gates, 1.0, key.child(1), device)?,
                role: ParameterRole::Adam(256.0 / hidden_dim as f64),
                is_matrix: true,
            },
            b_ih: Parameter {
                name: "['gru'][2]".into(),
                value: Tensor::zeros([1, gates], (device, DType::F32)),
                role: ParameterRole::Adam(1.0),
                is_matrix: false,
            },
            b_hh: Parameter {
                name: "['gru'][3]".into(),
                value: Tensor::zeros([1, gates], (device, DType::F32)),
                role: ParameterRole::Adam(1.0),
                is_matrix: false,
            },
            hidden_dim,
        })
    }

    #[must_use]
    pub const fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    pub fn params(&self) -> impl Iterator<Item = &Parameter> {
        [&self.w_ih, &self.w_hh, &self.b_ih, &self.b_hh].into_iter()
    }

    pub fn params_mut(&mut self) -> impl Iterator<Item = &mut Parameter> {
        [
            &mut self.w_ih,
            &mut self.w_hh,
            &mut self.b_ih,
            &mut self.b_hh,
        ]
        .into_iter()
    }

    #[must_use]
    pub fn trainable(&self, precision: DType) -> Self {
        let mut cell = self.clone();
        for param in cell.params_mut() {
            if param.is_matrix {
                param.value = param.value.clone().cast(precision);
            }
            param.value = param.value.clone().autodiff().require_grad();
        }
        cell
    }

    /// Computes one GRU step `h_next = GRU(x, h)`.
    #[must_use]
    pub fn step(&self, x: &Tensor<2>, h: &Tensor<2>, precision: DType) -> Tensor<2> {
        let h_dim = self.hidden_dim;
        let gi = cast_if_needed(
            cast_if_needed(x.clone(), precision)
                .matmul(cast_if_needed(self.w_ih.value.clone(), precision)),
            DType::F32,
        ) + self.b_ih.value.clone();
        let gh = cast_if_needed(
            cast_if_needed(h.clone(), precision)
                .matmul(cast_if_needed(self.w_hh.value.clone(), precision)),
            DType::F32,
        ) + self.b_hh.value.clone();
        let i_r = gi.clone().slice_dim(1, 0..h_dim);
        let i_z = gi.clone().slice_dim(1, h_dim..2 * h_dim);
        let i_n = gi.slice_dim(1, 2 * h_dim..3 * h_dim);
        let h_r = gh.clone().slice_dim(1, 0..h_dim);
        let h_z = gh.clone().slice_dim(1, h_dim..2 * h_dim);
        let h_n = gh.slice_dim(1, 2 * h_dim..3 * h_dim);
        let r = activation::sigmoid(i_r + h_r);
        let z = activation::sigmoid(i_z + h_z);
        let n = (i_n + r * h_n).tanh();
        (z.clone().neg() + 1.0) * n + z * h.clone()
    }
}

/// Running EMA observation normalizer (`(x - mean) / sqrt(var + 1e-5)`, clamped to `[-10, 10]`).
#[derive(Clone)]
pub struct ObsNormalizer {
    pub mean: Tensor<1>,
    pub var: Tensor<1>,
}

impl ObsNormalizer {
    #[must_use]
    pub fn new(dim: usize, device: &Device) -> Self {
        Self {
            mean: Tensor::zeros([dim], (device, DType::F32)),
            var: Tensor::ones([dim], (device, DType::F32)),
        }
    }

    #[must_use]
    pub fn normalize(&self, obs: &Tensor<2>) -> Tensor<2> {
        let x = cast_if_needed(obs.clone(), DType::F32);
        ((x - self.mean.clone().unsqueeze_dim(0))
            / (self.var.clone().unsqueeze_dim(0) + 1e-5).sqrt())
        .clamp(-10., 10.)
    }

    /// Updates running mean and variance from finite rows of `obs_flat` using EMA decay `0.99`.
    pub fn update_from_batch(&mut self, obs_flat: &Tensor<2>, chunk_rows: usize) {
        let (mean, var) = compute_batch_mean_var(obs_flat, chunk_rows, &self.mean, &self.var);
        self.mean = crate::optim::ema(&self.mean, &mean, OBS_NORM_DECAY);
        self.var = crate::optim::ema(&self.var, &var, OBS_NORM_DECAY);
    }

    /// Copies statistics from another normalizer (used to sync EMA actor normalizer).
    pub fn sync_from(&mut self, other: &Self) {
        self.mean = other.mean.clone();
        self.var = other.var.clone();
    }
}

/// Value-function critic MLP with running observation normalization.
#[derive(Clone)]
pub struct Critic {
    pub net: Mlp,
    pub mean: Tensor<1>,
    pub var: Tensor<1>,
}

impl Critic {
    pub fn new(spec: &CriticSpec, key: Key, device: &Device) -> Result<Self> {
        if spec.obs_dim == 0 {
            return Err(crate::Error::Invalid(
                "critic observation dimension must be positive".into(),
            ));
        }
        let dims = spec.mlp_dims();
        Ok(Self {
            net: Mlp::new("", &dims, 0., false, key, device)?,
            mean: Tensor::zeros([spec.obs_dim], (device, DType::F32)),
            var: Tensor::ones([spec.obs_dim], (device, DType::F32)),
        })
    }

    #[must_use]
    pub fn trainable(&self, precision: DType) -> Self {
        Self {
            net: self.net.trainable(precision),
            mean: self.mean.clone(),
            var: self.var.clone(),
        }
    }

    #[must_use]
    pub fn normalize(&self, obs: &Tensor<2>) -> Tensor<2> {
        let x = (obs.clone() - self.mean.clone().unsqueeze_dim(0))
            / (self.var.clone().unsqueeze_dim(0) + 1e-5).sqrt();
        x.clamp(-10., 10.)
    }

    #[must_use]
    pub fn value_normalized(&self, obs_norm: &Tensor<2>, precision: DType) -> Tensor<1> {
        self.net.apply(obs_norm, precision).squeeze_dim(1)
    }

    #[must_use]
    pub fn value(&self, obs: &Tensor<2>, precision: DType) -> Tensor<1> {
        self.value_normalized(&self.normalize(obs), precision)
    }
}

/// Replaces non-finite elements with `0.0` and returns `(sanitized, row_is_bad)`.
#[must_use]
pub fn sanitize_2d(x: Tensor<2>) -> (Tensor<2>, Tensor<1, Bool>) {
    let finite = x.clone().is_finite();
    let bad_row = finite.clone().bool_not().any_dim(1).squeeze_dim::<1>(1);
    let safe = x.mask_fill(finite.bool_not(), 0.0);
    (safe, bad_row)
}

/// Zeros rows in `grad` that are non-finite or correspond to `bad_row`.
#[must_use]
pub fn sanitize_grad_2d(grad: Tensor<2>, bad_row: &Tensor<1, Bool>) -> Tensor<2> {
    let finite = grad.clone().is_finite();
    let bad = bad_row.clone().unsqueeze_dim::<2>(1).expand(grad.dims());
    grad.mask_fill(finite.bool_not().bool_or(bad), 0.0)
}

/// Computes per-feature mean and variance over finite rows of `data` in chunks on device without
/// host readback, falling back to `prev_mean` / `prev_var` if no finite rows exist.
#[must_use]
pub fn compute_batch_mean_var(
    data: &Tensor<2>,
    chunk_rows: usize,
    prev_mean: &Tensor<1>,
    prev_var: &Tensor<1>,
) -> (Tensor<1>, Tensor<1>) {
    let [m, cols] = data.dims();
    let chunk = chunk_rows.max(1);
    let device = prev_mean.device();
    let mut sum = prev_mean.zeros_like();
    let mut square = sum.clone();
    let mut valid_count = Tensor::<1>::zeros([1], &device);
    for offset in (0..m).step_by(chunk) {
        let end = (offset + chunk).min(m);
        let values = data.clone().slice_dim(0, offset..end).cast(DType::F32);
        let bad_elem = values.clone().is_finite().bool_not();
        let valid_row = bad_elem.clone().any_dim(1).bool_not().float();
        let safe = values.mask_fill(bad_elem, 0.0) * valid_row.clone();
        sum = sum + safe.clone().sum_dim(0).squeeze_dim(0);
        square = square + safe.square().sum_dim(0).squeeze_dim(0);
        valid_count = valid_count + valid_row.sum();
    }
    let has_valid = valid_count.clone().greater_elem(0.5);
    let denom = valid_count.clamp_min(1.0);
    let mean = sum / denom.clone();
    let var = (square / denom - mean.clone().square()).clamp_min(1e-6);
    let mean_ok = mean
        .clone()
        .is_finite()
        .bool_and(has_valid.clone().expand([cols]));
    let var_ok = var.clone().is_finite().bool_and(has_valid.expand([cols]));
    let safe_mean = prev_mean.clone().mask_where(mean_ok, mean);
    let safe_var = prev_var.clone().mask_where(var_ok, var);
    (safe_mean, safe_var)
}

/// Sums scalar loss tensors and divides by `count`.
#[must_use]
pub fn mean_loss_tensor(losses: Vec<Tensor<1>>, count: f64) -> Tensor<1> {
    Tensor::cat(losses, 0).sum() / count
}
