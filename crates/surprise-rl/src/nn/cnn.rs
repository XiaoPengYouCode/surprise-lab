//! Configurable 2D convolutional visual encoder (aligned with Isaac Lab's `RslRlCNNModelCfg.CNNCfg`).

use crate::nn::{
    Parameter, ParameterRole, cast_if_needed, normalized_silu_fused, truncated_matrix,
};
use crate::{Error, Result, random::Key};
use burn::tensor::{DType, Device, Tensor, activation, module::conv2d, ops::ConvOptions};
use serde::{Deserialize, Serialize};

/// Activation function used between 2D convolutional layers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum CnnActivation {
    #[default]
    SiLu,
    ReLu,
    Elu,
}

impl CnnActivation {
    #[must_use]
    fn apply(self, x: Tensor<4>) -> Tensor<4> {
        match self {
            Self::SiLu => activation::silu(x),
            Self::ReLu => activation::relu(x),
            Self::Elu => activation::elu(x, 1.0),
        }
    }
}

/// Normalization applied after the CNN linear projection layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum CnnNorm {
    None,
    #[default]
    Layer,
}

/// Declarative, dimension-free 2D CNN architecture configuration.
///
/// Mirrors Isaac Lab's `RslRlCNNModelCfg.CNNCfg`: each entry in `output_channels`, `kernel_size`,
/// `stride`, and `padding` configures one `Conv2d` layer, followed by flatten + linear projection
/// to `latent_dim` with optional LayerNorm.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CnnCfg {
    pub output_channels: Vec<usize>,
    pub kernel_size: Vec<usize>,
    pub stride: Vec<usize>,
    pub padding: Vec<usize>,
    pub activation: CnnActivation,
    pub norm: CnnNorm,
    pub latent_dim: usize,
}

impl CnnCfg {
    /// Standard 3-layer stride-2 3x3 CNN (`16 -> 32 -> 32`, SiLU, LayerNorm) used for perceptive
    /// locomotion depth images.
    #[must_use]
    pub fn depth_default(latent_dim: usize) -> Self {
        Self {
            output_channels: vec![16, 32, 32],
            kernel_size: vec![3, 3, 3],
            stride: vec![2, 2, 2],
            padding: vec![1, 1, 1],
            activation: CnnActivation::SiLu,
            norm: CnnNorm::Layer,
            latent_dim,
        }
    }

    /// Validates that all layer vectors are non-empty, equal length, and strictly positive.
    pub fn validate(&self) -> Result<()> {
        let n = self.output_channels.len();
        if n == 0 {
            return Err(Error::Invalid(
                "CNN must specify at least one convolutional layer".into(),
            ));
        }
        if self.kernel_size.len() != n || self.stride.len() != n || self.padding.len() != n {
            return Err(Error::Invalid(format!(
                "CNN layer vectors must have equal length (channels={n}, kernel_size={}, stride={}, padding={})",
                self.kernel_size.len(),
                self.stride.len(),
                self.padding.len()
            )));
        }
        for i in 0..n {
            if self.output_channels[i] == 0 {
                return Err(Error::Invalid(format!(
                    "CNN layer {i} output_channels must be positive"
                )));
            }
            if self.kernel_size[i] == 0 {
                return Err(Error::Invalid(format!(
                    "CNN layer {i} kernel_size must be positive"
                )));
            }
            if self.stride[i] == 0 {
                return Err(Error::Invalid(format!(
                    "CNN layer {i} stride must be positive"
                )));
            }
        }
        if self.latent_dim == 0 {
            return Err(Error::Invalid("CNN latent_dim must be positive".into()));
        }
        Ok(())
    }

    /// Computes `[out_h, out_w]` after all convolutional layers for an `[in_h, in_w]` input.
    pub fn output_hw(&self, in_h: usize, in_w: usize) -> Result<[usize; 2]> {
        self.validate()?;
        let mut h = in_h;
        let mut w = in_w;
        for i in 0..self.output_channels.len() {
            let k = self.kernel_size[i];
            let s = self.stride[i];
            let p = self.padding[i];
            let padded_h = h.saturating_add(2 * p);
            let padded_w = w.saturating_add(2 * p);
            if padded_h < k || padded_w < k {
                return Err(Error::Invalid(format!(
                    "CNN layer {i} kernel_size={k} exceeds padded spatial size ({padded_h}x{padded_w})"
                )));
            }
            h = (padded_h - k) / s + 1;
            w = (padded_w - k) / s + 1;
        }
        Ok([h, w])
    }
}

/// Resolved 2D CNN visual encoder specification bound to an observation group.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct VisualEncoderSpec {
    pub obs_group: String,
    /// Input spatial shape `[channels, height, width]`.
    pub shape: [usize; 3],
    pub cnn: CnnCfg,
}

impl<'de> Deserialize<'de> for VisualEncoderSpec {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Direct {
            obs_group: String,
            shape: [usize; 3],
            cnn: CnnCfg,
        }
        #[derive(Deserialize)]
        struct Legacy {
            obs_group: String,
            shape: [usize; 2],
            latent_dim: usize,
        }
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Wire {
            Direct(Direct),
            Legacy(Legacy),
        }
        match Wire::deserialize(deserializer)? {
            Wire::Direct(d) => Ok(Self {
                obs_group: d.obs_group,
                shape: d.shape,
                cnn: d.cnn,
            }),
            Wire::Legacy(l) => Ok(Self::depth_default(
                l.obs_group,
                l.shape[0],
                l.shape[1],
                l.latent_dim,
            )),
        }
    }
}

impl VisualEncoderSpec {
    /// Creates a visual encoder spec bound to `obs_group` with `[channels, height, width]` input
    /// and a configurable [`CnnCfg`].
    #[must_use]
    pub fn new(
        obs_group: impl Into<String>,
        channels: usize,
        height: usize,
        width: usize,
        cnn: CnnCfg,
    ) -> Self {
        Self {
            obs_group: obs_group.into(),
            shape: [channels, height, width],
            cnn,
        }
    }

    /// Convenience constructor for a single-channel `[1, height, width]` depth encoder using
    /// [`CnnCfg::depth_default`].
    #[must_use]
    pub fn depth_default(
        obs_group: impl Into<String>,
        height: usize,
        width: usize,
        latent_dim: usize,
    ) -> Self {
        Self::new(
            obs_group,
            1,
            height,
            width,
            CnnCfg::depth_default(latent_dim),
        )
    }

    #[must_use]
    pub const fn channels(&self) -> usize {
        self.shape[0]
    }

    #[must_use]
    pub const fn height(&self) -> usize {
        self.shape[1]
    }

    #[must_use]
    pub const fn width(&self) -> usize {
        self.shape[2]
    }

    #[must_use]
    pub const fn latent_dim(&self) -> usize {
        self.cnn.latent_dim
    }

    /// Flattened input element count `channels * height * width`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.shape[0]
            .saturating_mul(self.shape[1])
            .saturating_mul(self.shape[2])
    }

    pub fn validate(&self) -> Result<()> {
        if self.obs_group.is_empty() {
            return Err(Error::Invalid(
                "visual encoder obs_group must be non-empty".into(),
            ));
        }
        if self.shape[0] == 0 || self.shape[1] == 0 || self.shape[2] == 0 {
            return Err(Error::Invalid(format!(
                "visual encoder shape {:?} must have positive dimensions",
                self.shape
            )));
        }
        let _ = self.cnn.output_hw(self.shape[1], self.shape[2])?;
        Ok(())
    }

    /// Returns `true` when CNN weights have identical input/output shapes and layer configuration
    /// (ignoring `obs_group`).
    #[must_use]
    pub fn weights_compatible(&self, other: &Self) -> bool {
        self.shape == other.shape && self.cnn == other.cnn
    }
}

#[derive(Clone)]
struct ConvLayer {
    in_c: usize,
    out_c: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    weight: Parameter,
    bias: Parameter,
}

/// Configurable multi-layer 2D CNN encoder mapping flattened `[batch, C*H*W]` visual observations
/// to `[batch, latent_dim]`.
#[derive(Clone)]
pub struct Conv2dEncoder {
    in_channels: usize,
    height: usize,
    width: usize,
    flat_dim: usize,
    activation: CnnActivation,
    conv_layers: Vec<ConvLayer>,
    fc_w: Parameter,
    fc_b: Parameter,
    ln: Option<(Parameter, Parameter)>,
}

impl Conv2dEncoder {
    /// Default parameter name prefix preserving checkpoint compatibility with legacy depth CNNs.
    pub const DEFAULT_PREFIX: &str = "['depth_cnn']";

    /// Builds a [`Conv2dEncoder`] from a validated [`VisualEncoderSpec`].
    pub fn new(spec: &VisualEncoderSpec, prefix: &str, key: Key, device: &Device) -> Result<Self> {
        spec.validate()?;
        let [in_channels, height, width] = spec.shape;
        let [out_h, out_w] = spec.cnn.output_hw(height, width)?;
        let last_c = *spec
            .cnn
            .output_channels
            .last()
            .ok_or_else(|| Error::Invalid("CNN must have at least one layer".into()))?;
        let flat_dim = last_c.saturating_mul(out_h).saturating_mul(out_w);

        let mut conv_layers = Vec::with_capacity(spec.cnn.output_channels.len());
        let mut cur_c = in_channels;
        for i in 0..spec.cnn.output_channels.len() {
            let out_c = spec.cnn.output_channels[i];
            let k = spec.cnn.kernel_size[i];
            let s = spec.cnn.stride[i];
            let p = spec.cnn.padding[i];
            let child =
                u32::try_from(i).map_err(|_| Error::Invalid("CNN depth exceeds u32".into()))?;
            let weight = Parameter {
                name: format!("{prefix}[{i}][0]"),
                value: truncated_matrix(cur_c * k * k, out_c, 2.0, key.child(child), device)?
                    .transpose(),
                role: ParameterRole::Adam(1.0),
                is_matrix: false,
            };
            let bias = Parameter {
                name: format!("{prefix}[{i}][1]"),
                value: Tensor::zeros([1, out_c], (device, DType::F32)),
                role: ParameterRole::Adam(1.0),
                is_matrix: false,
            };
            conv_layers.push(ConvLayer {
                in_c: cur_c,
                out_c,
                kernel_size: k,
                stride: s,
                padding: p,
                weight,
                bias,
            });
            cur_c = out_c;
        }

        let fc_child = u32::try_from(conv_layers.len())
            .map_err(|_| Error::Invalid("CNN depth exceeds u32".into()))?;
        let latent_dim = spec.cnn.latent_dim;
        let fc_w = Parameter {
            name: format!("{prefix}[fc][0]"),
            value: truncated_matrix(flat_dim, latent_dim, 2.0, key.child(fc_child), device)?,
            role: ParameterRole::Adam(1.0),
            is_matrix: false,
        };
        let fc_b = Parameter {
            name: format!("{prefix}[fc][1]"),
            value: Tensor::zeros([1, latent_dim], (device, DType::F32)),
            role: ParameterRole::Adam(1.0),
            is_matrix: false,
        };
        let ln = match spec.cnn.norm {
            CnnNorm::Layer => Some((
                Parameter {
                    name: format!("{prefix}[fc][2]"),
                    value: Tensor::ones([1, latent_dim], (device, DType::F32)),
                    role: ParameterRole::Adam(1.0),
                    is_matrix: false,
                },
                Parameter {
                    name: format!("{prefix}[fc][3]"),
                    value: Tensor::zeros([1, latent_dim], (device, DType::F32)),
                    role: ParameterRole::Adam(1.0),
                    is_matrix: false,
                },
            )),
            CnnNorm::None => None,
        };

        Ok(Self {
            in_channels,
            height,
            width,
            flat_dim,
            activation: spec.cnn.activation,
            conv_layers,
            fc_w,
            fc_b,
            ln,
        })
    }

    pub fn params(&self) -> impl Iterator<Item = &Parameter> {
        self.conv_layers
            .iter()
            .flat_map(|l| [&l.weight, &l.bias])
            .chain([&self.fc_w, &self.fc_b])
            .chain(self.ln.iter().flat_map(|(w, b)| [w, b]))
    }

    pub fn params_mut(&mut self) -> impl Iterator<Item = &mut Parameter> {
        self.conv_layers
            .iter_mut()
            .flat_map(|l| [&mut l.weight, &mut l.bias])
            .chain([&mut self.fc_w, &mut self.fc_b])
            .chain(self.ln.iter_mut().flat_map(|(w, b)| [w, b]))
    }

    #[must_use]
    pub fn trainable(&self) -> Self {
        let mut cnn = self.clone();
        for param in cnn.params_mut() {
            param.value = param.value.clone().autodiff().require_grad();
        }
        cnn
    }

    /// Encodes flattened `[batch, channels * height * width]` visual input into `[batch, latent_dim]`.
    #[must_use]
    pub fn forward(&self, visual_flat: &Tensor<2>) -> Tensor<2> {
        let [batch, _] = visual_flat.dims();
        let mut x = cast_if_needed(visual_flat.clone(), DType::F32).reshape([
            batch,
            self.in_channels,
            self.height,
            self.width,
        ]);
        if let Some(first) = self.conv_layers.first()
            && first.weight.value.is_autodiff()
            && !x.is_autodiff()
        {
            x = x.autodiff();
        }
        for layer in &self.conv_layers {
            let opts = ConvOptions::new(
                [layer.stride, layer.stride],
                [layer.padding, layer.padding],
                [1, 1],
                1,
            );
            let w = layer.weight.value.clone().reshape([
                layer.out_c,
                layer.in_c,
                layer.kernel_size,
                layer.kernel_size,
            ]);
            let b = layer.bias.value.clone().reshape([layer.out_c]);
            x = self.activation.apply(conv2d(x, w, Some(b), opts));
        }
        let prod = x
            .reshape([batch, self.flat_dim])
            .matmul(self.fc_w.value.clone());
        match (&self.ln, self.activation) {
            (Some((ln_w, ln_b)), CnnActivation::SiLu) => {
                normalized_silu_fused(prod, &self.fc_b.value, &ln_w.value, &ln_b.value, DType::F32)
            }
            (Some((ln_w, ln_b)), act) => {
                let h = prod + self.fc_b.value.clone();
                let mean = h.clone().mean_dim(1);
                let var = (h.clone().square().mean_dim(1) - mean.clone().square()).clamp_min(0.);
                let normed =
                    (h - mean) / (var + 1e-5).sqrt() * ln_w.value.clone() + ln_b.value.clone();
                match act {
                    CnnActivation::SiLu => activation::silu(normed),
                    CnnActivation::ReLu => activation::relu(normed),
                    CnnActivation::Elu => activation::elu(normed, 1.0),
                }
            }
            (None, act) => {
                let h = prod + self.fc_b.value.clone();
                match act {
                    CnnActivation::SiLu => activation::silu(h),
                    CnnActivation::ReLu => activation::relu(h),
                    CnnActivation::Elu => activation::elu(h, 1.0),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::resolve_visual_shape;
    use surprise_lab::envs::{ObsGroupSpec, ObsModality, ObsTermSpec};

    #[test]
    fn conv2d_encoder_supports_multichannel_and_custom_layer_cfg() -> Result<()> {
        let device = Device::flex();
        // 3-channel RGB-like [3, 8, 8] with 2 custom conv layers, ReLU, no LayerNorm.
        let cnn = CnnCfg {
            output_channels: vec![8, 16],
            kernel_size: vec![3, 3],
            stride: vec![2, 2],
            padding: vec![1, 1],
            activation: CnnActivation::ReLu,
            norm: CnnNorm::None,
            latent_dim: 12,
        };
        let spec = VisualEncoderSpec::new("rgb", 3, 8, 8, cnn);
        let enc = Conv2dEncoder::new(&spec, "['rgb_cnn']", Key::seed(7), &device)?;
        let trainable = enc.trainable();
        let x = Tensor::<2>::ones([2, 3 * 8 * 8], (&device, DType::F32));
        let z = trainable.forward(&x);
        assert_eq!(z.dims(), [2, 12]);
        let grads = z.sum().backward();
        for p in trainable.params() {
            assert!(
                p.value.grad(&grads).is_some(),
                "missing grad for {}",
                p.name
            );
        }

        // resolve_visual_shape accepts stereo 2D terms and 3D [C, H, W] without DepthImage hardcoding.
        let stereo = ObsGroupSpec::from_terms(
            "stereo",
            1,
            vec![
                ObsTermSpec::with_shape("left", [4, 6], ObsModality::DepthImage),
                ObsTermSpec::with_shape("right", [4, 6], ObsModality::DepthImage),
            ],
        );
        assert_eq!(resolve_visual_shape(&stereo)?, [2, 4, 6]);

        let rgb = ObsGroupSpec::from_terms(
            "rgb",
            1,
            vec![ObsTermSpec::with_shape(
                "cam",
                [3, 8, 8],
                ObsModality::RgbImage,
            )],
        );
        assert_eq!(resolve_visual_shape(&rgb)?, [3, 8, 8]);

        // Legacy VisualEncoderSpec JSON (`shape: [H, W]`, `latent_dim`) deserializes cleanly.
        let legacy_json = r#"{"obs_group":"depth","shape":[48,64],"latent_dim":64}"#;
        let parsed: VisualEncoderSpec = serde_json::from_str(legacy_json).expect("legacy visual");
        assert_eq!(
            parsed,
            VisualEncoderSpec::depth_default("depth", 48, 64, 64)
        );

        // CnnNorm::Layer respects non-SiLU activation (ReLU outputs must be >= 0).
        let relu_ln_spec = VisualEncoderSpec::new(
            "rgb",
            3,
            8,
            8,
            CnnCfg {
                output_channels: vec![8],
                kernel_size: vec![3],
                stride: vec![2],
                padding: vec![1],
                activation: CnnActivation::ReLu,
                norm: CnnNorm::Layer,
                latent_dim: 8,
            },
        );
        let relu_ln_enc = Conv2dEncoder::new(&relu_ln_spec, "['relu_ln']", Key::seed(9), &device)?;
        let out_relu = relu_ln_enc
            .forward(&x)
            .try_into_data()?
            .try_into_vec::<f32>()?;
        assert!(out_relu.iter().all(|&v| v >= 0.0));
        Ok(())
    }
}
