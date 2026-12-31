//! Shared sensor mount, sampling, and tensor-splicing helpers.

use crate::assets::Model;
use crate::sensors::ray_caster::patterns::CameraConvention;
use crate::utils::geometry::{ChainStep, Kinematics, cat, match_device, part};
use crate::{Error, Result};
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use surprise_kernel::random::{Key, Keys};

/// Generic fixed-depth FIFO delay queue shared by delayed sensors (e.g. IMU, depth camera).
#[derive(Clone)]
pub(crate) struct DelayQueue<T>(Vec<T>);

impl<T: Clone> DelayQueue<T> {
    /// Initializes a queue seeded with `initial` repeated `delay_steps.max(1)` times.
    #[must_use]
    pub fn filled(initial: T, delay_steps: usize) -> Self {
        Self(vec![initial; delay_steps.max(1)])
    }

    /// Advances the queue by one step, returning `(delayed_output, next_queue)`.
    #[must_use]
    pub fn advance(prev: Option<&Self>, current: T, delay_steps: usize) -> (T, Self) {
        if delay_steps == 0 {
            return (current.clone(), Self(vec![current]));
        }
        let prev_slice: &[T] = prev.map_or(&[], |q| q.0.as_slice());
        let delayed = prev_slice
            .first()
            .cloned()
            .unwrap_or_else(|| current.clone());
        let mut queue: Vec<T> = prev_slice.iter().skip(1).cloned().collect();
        queue.push(current);
        while queue.len() < delay_steps {
            queue.push(queue.last().cloned().unwrap_or_else(|| delayed.clone()));
        }
        (delayed, Self(queue))
    }

    /// Replaces the newest queued sample in place. Returns `Some(current)` when `delay_steps == 0`
    /// so the caller can also refresh the visible output immediately.
    pub fn replace_latest(&mut self, current: T, delay_steps: usize) -> Option<T> {
        if delay_steps == 0 {
            self.0 = vec![current.clone()];
            Some(current)
        } else {
            if let Some(last) = self.0.last_mut() {
                *last = current;
            }
            None
        }
    }

    #[must_use]
    pub fn latest(&self) -> Option<&T> {
        self.0.last()
    }

    #[must_use]
    pub fn map(&self, f: impl FnMut(&T) -> T) -> Self {
        Self(self.0.iter().map(f).collect())
    }

    #[must_use]
    pub fn zip_with(self, other: &Self, mut f: impl FnMut(T, &T) -> T) -> Self {
        if other.0.len() == self.0.len() {
            Self(
                self.0
                    .into_iter()
                    .zip(&other.0)
                    .map(|(cur, oth)| f(cur, oth))
                    .collect(),
            )
        } else {
            self
        }
    }
}

pub(crate) fn default_identity_quat() -> [f32; 4] {
    [1.0, 0.0, 0.0, 0.0]
}

/// Local position and quaternion `(w, x, y, z)` mount offset relative to a body.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OffsetCfg {
    #[serde(default)]
    pub pos: [f32; 3],
    #[serde(default = "default_identity_quat")]
    pub rot: [f32; 4],
}

impl Default for OffsetCfg {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0],
            rot: default_identity_quat(),
        }
    }
}

impl OffsetCfg {
    pub fn validate(&self, field: &'static str) -> Result<()> {
        if !self.pos.iter().all(|v| v.is_finite()) {
            return Err(Error::InvalidConfig {
                field,
                reason: format!("offset.pos must be finite, got {:?}", self.pos),
            });
        }
        let norm_sq: f32 = self.rot.iter().map(|v| v * v).sum();
        if !self.rot.iter().all(|v| v.is_finite()) || !norm_sq.is_finite() || norm_sq <= 1e-12 {
            return Err(Error::InvalidConfig {
                field,
                reason: format!("offset.rot must be finite and non-zero, got {:?}", self.rot),
            });
        }
        Ok(())
    }
}

/// Local position, orientation, and optical axis convention for a mounted camera sensor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraOffsetCfg {
    #[serde(default)]
    pub pos: [f32; 3],
    #[serde(default = "default_identity_quat")]
    pub rot: [f32; 4],
    #[serde(default)]
    pub convention: CameraConvention,
}

impl Default for CameraOffsetCfg {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0],
            rot: default_identity_quat(),
            convention: CameraConvention::World,
        }
    }
}

/// Precompiled kinematic mount for ray-based sensors.
#[derive(Clone)]
pub(crate) enum RayMount {
    World,
    Link {
        chain: Arc<Vec<ChainStep>>,
        max_qpos_idx: usize,
    },
}

impl RayMount {
    pub(crate) fn max_qpos_idx(&self) -> Option<usize> {
        match self {
            Self::World => None,
            Self::Link { max_qpos_idx, .. } => Some(*max_qpos_idx),
        }
    }
}

pub(crate) fn normalize_quat_arr(q: [f32; 4]) -> [f32; 4] {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if n2 > 1e-12 {
        let inv = n2.sqrt().recip();
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

pub(crate) fn quat_mul_arr(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

pub(crate) fn splice_tensor(
    mask_2d: &Tensor<2, Bool>,
    reset: &Tensor<2>,
    next: Tensor<2>,
) -> Tensor<2> {
    let dims = next.dims();
    next.mask_where(mask_2d.clone().expand(dims), reset.clone())
}

pub(crate) fn splice_mask_tensor<const D: usize>(
    mask: &Tensor<D, Bool>,
    reset: &Tensor<D>,
    current: &Tensor<D>,
) -> Tensor<D> {
    current
        .clone()
        .mask_where(mask.clone().expand(current.dims()), reset.clone())
}

pub(crate) fn merge_subset_tensor<const D: usize>(
    cur: &Tensor<D>,
    sub: &Tensor<D>,
    gather_idx: &Tensor<1, Int>,
) -> Tensor<D> {
    Tensor::cat(vec![cur.clone(), sub.clone()], 0).select(0, gather_idx.clone())
}

pub(crate) fn merge_subset_2d(
    cur: Tensor<2>,
    sub: &Tensor<2>,
    gather_idx: &Tensor<1, Int>,
) -> Tensor<2> {
    Tensor::cat(vec![cur, sub.clone()], 0).select(0, gather_idx.clone())
}

pub(crate) fn vec3_tensor(v: [f64; 3], device: &Device) -> Tensor<2> {
    Tensor::from_data(
        TensorData::new(v.map(|x| x as f32).to_vec(), [1, 3]),
        device,
    )
}

pub(crate) fn max_chain_qpos_idx(model: &Model, body_idx: usize) -> usize {
    let mut max_idx = 6usize;
    let mut cur = body_idx;
    while cur != 0 {
        max_idx = max_idx.max(cur + 6);
        cur = model.links[cur].parent;
    }
    max_idx
}

pub(crate) fn resolve_sensor_body(
    model: &Model,
    body_name: &str,
    sensor_name: &str,
    field: &'static str,
) -> Result<usize> {
    model
        .links
        .iter()
        .position(|l| l.name.eq_ignore_ascii_case(body_name))
        .ok_or_else(|| Error::InvalidConfig {
            field,
            reason: format!(
                "sensor `{sensor_name}` body `{body_name}` not found in `{}`",
                model.id
            ),
        })
}

pub(crate) fn build_ray_mount(
    model: &Model,
    link: Option<usize>,
    device: &Device,
) -> Result<RayMount> {
    let base_dev = device.clone().without_autodiff();
    match link {
        None => Ok(RayMount::World),
        Some(idx) => {
            if idx >= model.links.len() {
                return Err(Error::IndexOutOfRange {
                    context: "ray sensor link",
                    index: idx,
                    len: model.links.len(),
                });
            }
            Ok(RayMount::Link {
                chain: Arc::new(Kinematics::chain(model, idx, &base_dev)),
                max_qpos_idx: max_chain_qpos_idx(model, idx),
            })
        }
    }
}

pub(crate) fn eval_ray_mount(
    mount: &RayMount,
    qpos: &Tensor<2>,
    device: &Device,
) -> (Tensor<2>, Tensor<2>) {
    let [n, _] = qpos.dims();
    let base_dev = device.clone().without_autodiff();
    match mount {
        RayMount::World => {
            let pos = Tensor::zeros([n, 3], device);
            let quat = Tensor::from_data(
                TensorData::new(vec![1.0_f32, 0.0, 0.0, 0.0], [1, 4]),
                device,
            )
            .repeat_dim(0, n);
            (pos, quat)
        }
        RayMount::Link { chain, .. } => {
            let q_inner = match_device(qpos.clone().inner(), &base_dev);
            let (pos, quat) = Kinematics::eval_chain(&q_inner, chain);
            (match_device(pos, device), match_device(quat, device))
        }
    }
}

pub(crate) fn period_steps(update_period: f32, control_dt: f64) -> u64 {
    if update_period <= 0.0 {
        1
    } else {
        ((f64::from(update_period) / control_dt).round() as u64).max(1)
    }
}

pub(crate) fn sample_uniform_sym(
    n: usize,
    width: usize,
    amplitude: f32,
    key: Key,
    device: &Device,
) -> Result<Tensor<2>> {
    if n == 0 || amplitude == 0.0 {
        return Ok(Tensor::zeros([n, width], device));
    }
    let keys = Keys::root(key, device).split(n)?;
    let u = keys.uniform(width)?;
    Ok((u * 2.0 - 1.0) * f64::from(amplitude))
}

pub(crate) fn sample_drift_xy(
    n: usize,
    drift_range: [f32; 2],
    noisy: bool,
    key: Key,
    device: &Device,
) -> Result<Tensor<2>> {
    if n == 0 || !noisy || (drift_range[0] == 0.0 && drift_range[1] == 0.0) {
        return Ok(Tensor::zeros([n, 3], device));
    }
    let keys = Keys::root(key, device).split(n)?;
    let u = keys.uniform(2)?;
    let xy = u * f64::from(drift_range[1] - drift_range[0]) + f64::from(drift_range[0]);
    let z = Tensor::zeros([n, 1], device);
    Ok(cat(vec![xy, z]))
}

pub(crate) fn sample_rot_offset_quat(
    n: usize,
    rot_noise_deg: [f32; 3],
    noisy: bool,
    key: Key,
    device: &Device,
) -> Result<Tensor<2>> {
    if n == 0 {
        return Ok(Tensor::zeros([0, 4], device));
    }
    if !noisy || rot_noise_deg.iter().all(|&v| v == 0.0) {
        return Ok(Tensor::from_data(
            TensorData::new(vec![1.0_f32, 0.0, 0.0, 0.0], [1, 4]),
            device,
        )
        .repeat_dim(0, n));
    }
    let keys = Keys::root(key, device).split(n)?;
    let u = keys.uniform(3)? * 2.0 - 1.0;
    let rad = Tensor::from_data(
        TensorData::new(rot_noise_deg.map(f32::to_radians).to_vec(), [1, 3]),
        &u.device(),
    );
    let half = u * rad * 0.5;
    let (hr, hp, hy) = (part(&half, 0, 1), part(&half, 1, 1), part(&half, 2, 1));
    let (cr, sr) = (hr.clone().cos(), hr.sin());
    let (cp, sp) = (hp.clone().cos(), hp.sin());
    let (cy, sy) = (hy.clone().cos(), hy.sin());
    let w = cy.clone() * cp.clone() * cr.clone() + sy.clone() * sp.clone() * sr.clone();
    let x = cy.clone() * cp.clone() * sr.clone() - sy.clone() * sp.clone() * cr.clone();
    let y = cy.clone() * sp.clone() * cr.clone() + sy.clone() * cp.clone() * sr.clone();
    let z = sy * cp * cr - cy * sp * sr;
    Ok(match_device(cat(vec![w, x, y, z]), device))
}
