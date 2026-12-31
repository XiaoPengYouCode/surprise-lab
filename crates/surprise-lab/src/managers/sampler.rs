//! Pluggable discrete-bucket adaptive samplers (`lab::boltzmann`, `lab::discounted_thompson`,
//! and user-registered implementations) shared across motion-tracking bins, velocity sub-modes,
//! and multi-terrain curricula.

use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

/// Built-in Boltzmann softmax bucket sampler kind (`softmax(temperature * stat)`).
pub const SAMPLER_BOLTZMANN: &str = "lab::boltzmann";
/// Built-in discounted Beta Thompson sampler kind (`theta ~ Beta(alpha, beta)`).
pub const SAMPLER_DISCOUNTED_THOMPSON: &str = "lab::discounted_thompson";

/// Declarative configuration for a pluggable [`BucketSampler`] resolved via the global registry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BucketSamplerCfg {
    pub kind: String,
    #[serde(default)]
    pub params: Value,
}

impl Default for BucketSamplerCfg {
    fn default() -> Self {
        Self::boltzmann(-25.0)
    }
}

impl BucketSamplerCfg {
    /// Classic Boltzmann softmax adaptive sampler (`softmax(temperature * ema_return)`).
    #[must_use]
    pub fn boltzmann(temperature: f32) -> Self {
        Self {
            kind: SAMPLER_BOLTZMANN.into(),
            params: json!({ "temperature": temperature }),
        }
    }

    /// Discounted Beta Thompson sampler for non-stationary failure/difficulty curricula.
    ///
    /// - `gamma`: exponential forgetting factor in `(0, 1]` (e.g. `0.995`)
    /// - `min_prob`: minimum uniform floor mass in `[0, 1)` mixed across active buckets (e.g. `0.05`)
    /// - `prior_alpha` / `prior_beta`: Beta prior pseudo-counts (e.g. `1.0, 1.0`)
    #[must_use]
    pub fn discounted_thompson(
        gamma: f32,
        min_prob: f32,
        prior_alpha: f32,
        prior_beta: f32,
    ) -> Self {
        Self {
            kind: SAMPLER_DISCOUNTED_THOMPSON.into(),
            params: json!({
                "gamma": gamma,
                "min_prob": min_prob,
                "prior_alpha": prior_alpha,
                "prior_beta": prior_beta,
            }),
        }
    }

    /// Custom registered sampler kind with arbitrary JSON parameters.
    #[must_use]
    pub fn custom(kind: impl Into<String>, params: Value) -> Self {
        Self {
            kind: kind.into(),
            params,
        }
    }
}

/// Task-agnostic adaptive bucket sampler interface.
pub trait BucketSampler: Send + Sync {
    /// Registered kind identifier (e.g. `"lab::discounted_thompson"`).
    fn kind(&self) -> &str;

    /// Total number of tracked buckets.
    fn num_buckets(&self) -> usize;

    /// Computes a normalized sampling distribution across `num_buckets()` for the given `active`
    /// mask, optional `prior` weights, and deterministic RNG `seed`.
    fn weights(&self, active: &[bool], prior: Option<&[f32]>, seed: u64) -> Vec<f32>;

    /// Updates bucket statistics from `(bucket_idx, score)` observations where higher `score`
    /// denotes better performance (`[0, 1]` for Beta Thompson sampling).
    fn update(&mut self, observations: &[(usize, f32)]);

    /// Records an explicit failure / difficulty event on `bucket` (e.g. probe fall).
    fn record_failure(&mut self, bucket: usize, weight: f32);

    /// Doubles internal bucket state by duplicating the lower half into the upper half (used when
    /// resuming a non-mirrored checkpoint with runtime sagittal mirroring enabled).
    fn expand_mirrored(&mut self);

    /// Exports named state vectors for checkpoint persistence.
    fn state_vectors(&self) -> Vec<(&'static str, Vec<f32>)>;

    /// Restores named state vectors from a checkpoint (unknown/missing optional keys are ignored).
    fn load_state_vectors(&mut self, vectors: &[(&str, &[f32])]) -> Result<()>;
}

/// Factory function constructing a [`BucketSampler`] from `(num_buckets, params)`.
pub type BucketSamplerFactory = fn(usize, &Value) -> Result<Box<dyn BucketSampler>>;

fn registry() -> &'static RwLock<HashMap<String, BucketSamplerFactory>> {
    static REGISTRY: OnceLock<RwLock<HashMap<String, BucketSamplerFactory>>> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let mut map: HashMap<String, BucketSamplerFactory> = HashMap::new();
        map.insert(SAMPLER_BOLTZMANN.into(), build_boltzmann);
        map.insert(
            SAMPLER_DISCOUNTED_THOMPSON.into(),
            build_discounted_thompson,
        );
        RwLock::new(map)
    })
}

/// Registers a custom [`BucketSampler`] factory under `kind` (replaces any existing entry).
pub fn register_bucket_sampler(kind: impl Into<String>, factory: BucketSamplerFactory) {
    if let Ok(mut guard) = registry().write() {
        guard.insert(kind.into(), factory);
    }
}

/// Instantiates a registered [`BucketSampler`] for `num_buckets` from `cfg`.
pub fn build_bucket_sampler(
    cfg: &BucketSamplerCfg,
    num_buckets: usize,
) -> Result<Box<dyn BucketSampler>> {
    if num_buckets == 0 {
        return Err(Error::Invalid(
            "BucketSampler requires num_buckets > 0".into(),
        ));
    }
    let factory = registry()
        .read()
        .map_err(|_| Error::Invalid("bucket sampler registry lock poisoned".into()))?
        .get(&cfg.kind)
        .copied()
        .ok_or_else(|| Error::Invalid(format!("unknown bucket sampler kind `{}`", cfg.kind)))?;
    factory(num_buckets, &cfg.params)
}

#[derive(Clone, Debug, Deserialize)]
struct BoltzmannParams {
    #[serde(default = "default_boltzmann_temp")]
    temperature: f32,
}

const fn default_boltzmann_temp() -> f32 {
    -25.0
}

struct BoltzmannBucketSampler {
    temperature: f32,
    stat: Vec<f32>,
}

fn build_boltzmann(num_buckets: usize, params: &Value) -> Result<Box<dyn BucketSampler>> {
    let parsed: BoltzmannParams = if params.is_null() {
        BoltzmannParams {
            temperature: default_boltzmann_temp(),
        }
    } else {
        serde_json::from_value(params.clone())
            .map_err(|e| Error::Invalid(format!("invalid lab::boltzmann params: {e}")))?
    };
    if !parsed.temperature.is_finite() {
        return Err(Error::Invalid(
            "lab::boltzmann temperature must be finite".into(),
        ));
    }
    Ok(Box::new(BoltzmannBucketSampler {
        temperature: parsed.temperature,
        stat: vec![1.0; num_buckets],
    }))
}

impl BucketSampler for BoltzmannBucketSampler {
    fn kind(&self) -> &str {
        SAMPLER_BOLTZMANN
    }

    fn num_buckets(&self) -> usize {
        self.stat.len()
    }

    fn weights(&self, active: &[bool], prior: Option<&[f32]>, _seed: u64) -> Vec<f32> {
        let n = self.stat.len();
        let prior = prior.filter(|p| p.len() == n);
        let max_logit = self
            .stat
            .iter()
            .enumerate()
            .filter(|&(b, _)| {
                active.get(b).copied().unwrap_or(false) && prior.is_none_or(|p| p[b] > 0.0)
            })
            .map(|(_, &v)| self.temperature * v)
            .fold(f32::NEG_INFINITY, f32::max);
        let mut weights: Vec<f32> = self
            .stat
            .iter()
            .enumerate()
            .map(|(b, &v)| {
                let p = prior.map_or(1.0, |ps| ps[b]);
                if active.get(b).copied().unwrap_or(false) && p > 0.0 {
                    p * (self.temperature * v - max_logit).exp()
                } else {
                    0.0
                }
            })
            .collect();
        normalize_weights(&mut weights, active);
        weights
    }

    fn update(&mut self, observations: &[(usize, f32)]) {
        let n = self.stat.len();
        let mut sum = vec![0.0f32; n];
        let mut visits = vec![0u32; n];
        for &(b, score) in observations {
            if b < n && score.is_finite() {
                sum[b] += score;
                visits[b] += 1;
            }
        }
        for ((v, s), cnt) in self.stat.iter_mut().zip(sum).zip(visits) {
            if cnt > 0 {
                *v = 0.9 * *v + 0.1 * s / cnt as f32;
            }
        }
    }

    fn record_failure(&mut self, bucket: usize, _weight: f32) {
        if let Some(v) = self.stat.get_mut(bucket) {
            *v *= 0.9;
        }
    }

    fn expand_mirrored(&mut self) {
        let copy = self.stat.clone();
        self.stat.extend_from_slice(&copy);
    }

    fn state_vectors(&self) -> Vec<(&'static str, Vec<f32>)> {
        vec![("sampler.stat", self.stat.clone())]
    }

    fn load_state_vectors(&mut self, vectors: &[(&str, &[f32])]) -> Result<()> {
        if let Some((_, stat)) = vectors.iter().find(|(k, _)| *k == "sampler.stat") {
            if stat.len() != self.stat.len() {
                return Err(Error::Invalid(
                    "boltzmann sampler state length mismatch".into(),
                ));
            }
            self.stat.copy_from_slice(stat);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize)]
struct DiscountedThompsonParams {
    #[serde(default = "default_ts_gamma")]
    gamma: f32,
    #[serde(default = "default_ts_min_prob")]
    min_prob: f32,
    #[serde(default = "default_ts_prior")]
    prior_alpha: f32,
    #[serde(default = "default_ts_prior")]
    prior_beta: f32,
}

const fn default_ts_gamma() -> f32 {
    0.995
}

const fn default_ts_min_prob() -> f32 {
    0.05
}

const fn default_ts_prior() -> f32 {
    1.0
}

struct DiscountedThompsonSampler {
    gamma: f32,
    min_prob: f32,
    prior_alpha: f32,
    prior_beta: f32,
    alpha: Vec<f32>,
    beta: Vec<f32>,
}

fn build_discounted_thompson(num_buckets: usize, params: &Value) -> Result<Box<dyn BucketSampler>> {
    let parsed: DiscountedThompsonParams = if params.is_null() {
        DiscountedThompsonParams {
            gamma: default_ts_gamma(),
            min_prob: default_ts_min_prob(),
            prior_alpha: default_ts_prior(),
            prior_beta: default_ts_prior(),
        }
    } else {
        serde_json::from_value(params.clone())
            .map_err(|e| Error::Invalid(format!("invalid lab::discounted_thompson params: {e}")))?
    };
    if !parsed.gamma.is_finite() || parsed.gamma <= 0.0 || parsed.gamma > 1.0 {
        return Err(Error::Invalid(
            "discounted_thompson gamma must lie in (0, 1]".into(),
        ));
    }
    if !parsed.min_prob.is_finite() || !(0.0..1.0).contains(&parsed.min_prob) {
        return Err(Error::Invalid(
            "discounted_thompson min_prob must lie in [0, 1)".into(),
        ));
    }
    if !parsed.prior_alpha.is_finite()
        || parsed.prior_alpha <= 0.0
        || !parsed.prior_beta.is_finite()
        || parsed.prior_beta <= 0.0
    {
        return Err(Error::Invalid(
            "discounted_thompson prior_alpha and prior_beta must be > 0".into(),
        ));
    }
    Ok(Box::new(DiscountedThompsonSampler {
        gamma: parsed.gamma,
        min_prob: parsed.min_prob,
        prior_alpha: parsed.prior_alpha,
        prior_beta: parsed.prior_beta,
        alpha: vec![parsed.prior_alpha; num_buckets],
        beta: vec![parsed.prior_beta; num_buckets],
    }))
}

impl BucketSampler for DiscountedThompsonSampler {
    fn kind(&self) -> &str {
        SAMPLER_DISCOUNTED_THOMPSON
    }

    fn num_buckets(&self) -> usize {
        self.alpha.len()
    }

    fn weights(&self, active: &[bool], prior: Option<&[f32]>, seed: u64) -> Vec<f32> {
        let n = self.alpha.len();
        let prior = prior.filter(|p| p.len() == n);
        let mut rng = SplitMix64::new(seed ^ 0x9E37_79B9_7F4A_7C15);
        let mut weights = vec![0.0f32; n];
        let mut active_count = 0usize;
        for b in 0..n {
            if !active.get(b).copied().unwrap_or(false) {
                continue;
            }
            let p = prior.map_or(1.0, |ps| ps[b]);
            if p <= 0.0 {
                continue;
            }
            active_count += 1;
            let theta = sample_beta(&mut rng, f64::from(self.alpha[b]), f64::from(self.beta[b]));
            weights[b] = (theta as f32) * p;
        }
        normalize_weights(&mut weights, active);
        if self.min_prob > 0.0 && active_count > 0 {
            let floor_each = self.min_prob / active_count as f32;
            let keep = 1.0 - self.min_prob;
            for b in 0..n {
                if active.get(b).copied().unwrap_or(false) && prior.is_none_or(|ps| ps[b] > 0.0) {
                    weights[b] = keep * weights[b] + floor_each;
                } else {
                    weights[b] = 0.0;
                }
            }
        }
        weights
    }

    fn update(&mut self, observations: &[(usize, f32)]) {
        let n = self.alpha.len();
        let mut score_sum = vec![0.0f32; n];
        let mut visits = vec![0u32; n];
        for &(b, score) in observations {
            if b < n && score.is_finite() {
                score_sum[b] += score.clamp(0.0, 1.0);
                visits[b] += 1;
            }
        }
        let g = self.gamma;
        let one_m_g = 1.0 - g;
        for b in 0..n {
            // Discount toward prior so stale buckets gradually recover exploration uncertainty.
            self.alpha[b] = g * self.alpha[b] + one_m_g * self.prior_alpha;
            self.beta[b] = g * self.beta[b] + one_m_g * self.prior_beta;
            if visits[b] > 0 {
                let mean_success = score_sum[b] / visits[b] as f32;
                let mean_failure = 1.0 - mean_success;
                self.alpha[b] += mean_failure;
                self.beta[b] += mean_success;
            }
        }
    }

    fn record_failure(&mut self, bucket: usize, weight: f32) {
        if bucket < self.alpha.len() && weight.is_finite() && weight > 0.0 {
            self.alpha[bucket] += weight;
        }
    }

    fn expand_mirrored(&mut self) {
        let a_copy = self.alpha.clone();
        let b_copy = self.beta.clone();
        self.alpha.extend_from_slice(&a_copy);
        self.beta.extend_from_slice(&b_copy);
    }

    fn state_vectors(&self) -> Vec<(&'static str, Vec<f32>)> {
        vec![
            ("sampler.alpha", self.alpha.clone()),
            ("sampler.beta", self.beta.clone()),
        ]
    }

    fn load_state_vectors(&mut self, vectors: &[(&str, &[f32])]) -> Result<()> {
        if let Some((_, a)) = vectors.iter().find(|(k, _)| *k == "sampler.alpha") {
            if a.len() != self.alpha.len() {
                return Err(Error::Invalid(
                    "thompson sampler alpha length mismatch".into(),
                ));
            }
            if a.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                return Err(Error::Invalid(
                    "thompson sampler alpha must be positive".into(),
                ));
            }
            self.alpha.copy_from_slice(a);
        }
        if let Some((_, b)) = vectors.iter().find(|(k, _)| *k == "sampler.beta") {
            if b.len() != self.beta.len() {
                return Err(Error::Invalid(
                    "thompson sampler beta length mismatch".into(),
                ));
            }
            if b.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                return Err(Error::Invalid(
                    "thompson sampler beta must be positive".into(),
                ));
            }
            self.beta.copy_from_slice(b);
        }
        Ok(())
    }
}

fn normalize_weights(weights: &mut [f32], active: &[bool]) {
    let sum: f64 = weights.iter().map(|&v| f64::from(v)).sum();
    if sum.is_finite() && sum > 0.0 {
        for w in weights.iter_mut() {
            *w = (f64::from(*w) / sum) as f32;
        }
    } else {
        let cnt = active.iter().filter(|&&ok| ok).count();
        if cnt > 0 {
            let u = 1.0 / cnt as f32;
            for (w, &ok) in weights.iter_mut().zip(active) {
                *w = if ok { u } else { 0.0 };
            }
        }
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform_open01(&mut self) -> f64 {
        // Map top 53 bits into (0, 1) open interval.
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    fn standard_normal(&mut self) -> f64 {
        let u1 = self.uniform_open01();
        let u2 = self.uniform_open01();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// Marsaglia-Tsang Gamma(shape, 1) sampler for `shape > 0`.
fn sample_gamma(rng: &mut SplitMix64, shape: f64) -> f64 {
    let k = shape.max(1e-3);
    if k < 1.0 {
        let u = rng.uniform_open01();
        return sample_gamma(rng, k + 1.0) * u.powf(1.0 / k);
    }
    let d = k - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = rng.standard_normal();
        let v_root = 1.0 + c * x;
        if v_root <= 0.0 {
            continue;
        }
        let v = v_root * v_root * v_root;
        let u = rng.uniform_open01();
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 {
            return d * v;
        }
        if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

fn sample_beta(rng: &mut SplitMix64, alpha: f64, beta: f64) -> f64 {
    let x = sample_gamma(rng, alpha);
    let y = sample_gamma(rng, beta);
    let sum = x + y;
    if sum > 0.0 { x / sum } else { 0.5 }
}
