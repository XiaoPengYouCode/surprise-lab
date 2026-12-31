//! Compiled differentiable virtual IMU sensor with bias, noise, and step delay.

mod cfg;
mod data;

pub use cfg::ImuCfg;
pub use data::{ImuData, ImuState};

use crate::assets::Model;
use crate::sensors::common::{DelayQueue, normalize_quat_arr, sample_uniform_sym, vec3_tensor};
use crate::sensors::{ImuSensorMeta, Sensor, SensorData, SensorMeta, SensorState, SensorStepCtx};
use crate::utils::geometry::{
    cat, conjugate, cross, detach_keep_device, gravity, multiply, part, rotate, unit_root,
};
use crate::{Error, Result};
use burn::tensor::{Device, Tensor, TensorData};
use surprise_kernel::random::Key;

const GRAVITY_MPS2: f64 = 9.81;

#[derive(Clone)]
struct ImuStep {
    qpos_index: usize,
    qvel_index: usize,
    offset: Tensor<2>,
    rotation: Tensor<2>,
    axis: Tensor<2>,
}

/// Compiled differentiable virtual IMU sensor.
#[derive(Clone)]
pub struct Imu {
    chain: Vec<ImuStep>,
    offset_pos: Option<Tensor<2>>,
    offset_quat: Option<Tensor<2>>,
    max_qpos_idx: usize,
    max_qvel_idx: usize,
    lin_acc_noise: f32,
    ang_vel_noise: f32,
    lin_acc_bias: f32,
    ang_vel_bias: f32,
    delay_steps: usize,
}

impl Imu {
    pub fn compile(
        sensor_name: &str,
        cfg: &ImuCfg,
        model: &Model,
        device: &Device,
    ) -> Result<Self> {
        cfg.validate()?;
        let body_idx = match &cfg.body_name {
            None => 0,
            Some(name) => model
                .links
                .iter()
                .position(|l| l.name.eq_ignore_ascii_case(name))
                .ok_or_else(|| Error::InvalidConfig {
                    field: "sensors.imu.body_name",
                    reason: format!(
                        "IMU sensor `{sensor_name}` body `{name}` not found in `{}`",
                        model.id
                    ),
                })?,
        };
        let (chain, max_qpos_idx, max_qvel_idx) = build_imu_chain(model, body_idx, device);
        let offset_pos =
            cfg.offset.pos.iter().any(|&v| v != 0.0).then(|| {
                Tensor::from_data(TensorData::new(cfg.offset.pos.to_vec(), [1, 3]), device)
            });
        let norm_rot = normalize_quat_arr(cfg.offset.rot);
        let is_identity_rot = (norm_rot[0].abs() - 1.0).abs() <= 1e-6
            && norm_rot[1..].iter().all(|&v| v.abs() <= 1e-6);
        let offset_quat = (!is_identity_rot)
            .then(|| Tensor::from_data(TensorData::new(norm_rot.to_vec(), [1, 4]), device));
        Ok(Self {
            chain,
            offset_pos,
            offset_quat,
            max_qpos_idx,
            max_qvel_idx,
            lin_acc_noise: cfg.lin_acc_noise,
            ang_vel_noise: cfg.ang_vel_noise,
            lin_acc_bias: cfg.lin_acc_bias,
            ang_vel_bias: cfg.ang_vel_bias,
            delay_steps: cfg.delay_steps as usize,
        })
    }

    #[must_use]
    pub fn delay_steps(&self) -> usize {
        self.delay_steps
    }

    fn eval_static(
        &self,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        lin_bias: Tensor<2>,
        ang_bias: Tensor<2>,
    ) -> (ImuData, Tensor<2>) {
        let (q_imu, vel_world, ang_vel_body) = self.eval_kinematics(qpos, qvel);
        let projected_gravity = gravity(&q_imu);
        let lin_acc = -projected_gravity.clone() * GRAVITY_MPS2 + lin_bias;
        let ang_vel = ang_vel_body + ang_bias;
        (
            ImuData {
                lin_acc,
                ang_vel,
                projected_gravity,
            },
            vel_world,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_step(
        &self,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        prev_vel: Tensor<2>,
        lin_bias: Tensor<2>,
        ang_bias: Tensor<2>,
        control_dt: f64,
        noisy: bool,
        imu_key: Key,
        device: &Device,
    ) -> Result<(ImuData, Tensor<2>)> {
        let [n, _] = qpos.dims();
        let (q_imu, vel_world, ang_vel_body) = self.eval_kinematics(qpos, qvel);
        let a_world = (vel_world.clone() - prev_vel) / control_dt;
        let gravity_up = Tensor::from_data(
            TensorData::new(vec![0.0_f32, 0.0, GRAVITY_MPS2 as f32], [1, 3]),
            device,
        );
        let f_world = a_world + gravity_up;
        let mut lin_acc = rotate(&conjugate(&q_imu), &f_world) + lin_bias;
        let mut ang_vel = ang_vel_body + ang_bias;
        let projected_gravity = gravity(&q_imu);
        if noisy {
            if self.lin_acc_noise > 0.0 {
                lin_acc = lin_acc
                    + sample_uniform_sym(n, 3, self.lin_acc_noise, imu_key.child(0), device)?;
            }
            if self.ang_vel_noise > 0.0 {
                ang_vel = ang_vel
                    + sample_uniform_sym(n, 3, self.ang_vel_noise, imu_key.child(1), device)?;
            }
        }
        Ok((
            ImuData {
                lin_acc,
                ang_vel,
                projected_gravity,
            },
            vel_world,
        ))
    }

    fn eval_kinematics(
        &self,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
        if self.chain.is_empty() && self.offset_pos.is_none() && self.offset_quat.is_none() {
            return (unit_root(qpos), part(qvel, 0, 3), part(qvel, 3, 3));
        }
        let mut q = unit_root(qpos);
        let mut v = part(qvel, 0, 3);
        let mut w = rotate(&q, &part(qvel, 3, 3));
        for step in &self.chain {
            let delta = rotate(&q, &step.offset);
            v = v + cross(&w, &delta);
            let start = multiply(&q, &step.rotation);
            let half = part(qpos, step.qpos_index, 1) * 0.5;
            let local = cat(vec![half.clone().cos(), half.sin() * step.axis.clone()]);
            let q_next = multiply(&start, &local);
            let qd = part(qvel, step.qvel_index, 1);
            w = w + rotate(&start, &step.axis) * qd;
            q = q_next;
        }
        if let Some(pos) = &self.offset_pos {
            let lever_arm = rotate(&q, pos);
            v = v + cross(&w, &lever_arm);
        }
        if let Some(rot) = &self.offset_quat {
            q = multiply(&q, rot);
        }
        let ang_vel_body = rotate(&conjugate(&q), &w);
        (q, v, ang_vel_body)
    }
}

impl Sensor for Imu {
    fn kind_name(&self) -> &'static str {
        "imu"
    }

    fn clone_box(&self) -> Box<dyn Sensor> {
        Box::new(self.clone())
    }

    fn max_qpos_idx(&self) -> Option<usize> {
        Some(self.max_qpos_idx)
    }

    fn max_qvel_idx(&self) -> Option<usize> {
        Some(self.max_qvel_idx)
    }

    fn is_differentiable(&self) -> bool {
        true
    }

    fn reset(&self, ctx: &SensorStepCtx<'_>) -> Result<(SensorData, SensorState)> {
        let [n, _] = ctx.qpos.dims();
        let (lin_bias, ang_bias) = if ctx.noisy {
            (
                sample_uniform_sym(n, 3, self.lin_acc_bias, ctx.key.child(0), ctx.device)?,
                sample_uniform_sym(n, 3, self.ang_vel_bias, ctx.key.child(1), ctx.device)?,
            )
        } else {
            (
                Tensor::zeros([n, 3], ctx.device),
                Tensor::zeros([n, 3], ctx.device),
            )
        };
        let (reading, vel_world) =
            self.eval_static(ctx.qpos, ctx.qvel, lin_bias.clone(), ang_bias.clone());
        let delay_queue = DelayQueue::filled(reading.clone(), self.delay_steps);
        Ok((
            SensorData::imu(reading),
            SensorState::imu(ImuState {
                lin_bias,
                ang_bias,
                prev_vel: vel_world,
                delay_queue,
            }),
        ))
    }

    fn update(
        &self,
        _prev_data: Option<&SensorData>,
        prev_state: Option<&SensorState>,
        ctx: &SensorStepCtx<'_>,
    ) -> Result<(SensorData, SensorState)> {
        let [n, _] = ctx.qpos.dims();
        let prev_imu = prev_state.and_then(SensorState::as_imu);
        let prev_vel = prev_imu
            .map(|s| s.prev_vel.clone())
            .unwrap_or_else(|| part(ctx.qvel, 0, 3));
        let lin_bias = prev_imu
            .map(|s| s.lin_bias.clone())
            .unwrap_or_else(|| Tensor::zeros([n, 3], ctx.device));
        let ang_bias = prev_imu
            .map(|s| s.ang_bias.clone())
            .unwrap_or_else(|| Tensor::zeros([n, 3], ctx.device));
        let (current, vel_world) = self.eval_step(
            ctx.qpos,
            ctx.qvel,
            prev_vel,
            lin_bias.clone(),
            ang_bias.clone(),
            ctx.control_dt,
            ctx.noisy,
            ctx.key,
            ctx.device,
        )?;
        let (output_reading, delay_queue) =
            DelayQueue::advance(prev_imu.map(|s| &s.delay_queue), current, self.delay_steps);
        Ok((
            SensorData::imu(output_reading),
            SensorState::imu(ImuState {
                lin_bias,
                ang_bias,
                prev_vel: vel_world,
                delay_queue,
            }),
        ))
    }

    fn refresh_in_place(
        &self,
        data: &mut Option<SensorData>,
        state: &mut SensorState,
        prev_state: Option<&SensorState>,
        _qpos_mutated: bool,
        ctx: &SensorStepCtx<'_>,
    ) -> Result<()> {
        let Some(imu_state) = state.as_imu_mut() else {
            return Ok(());
        };
        let [n, _] = ctx.qpos.dims();
        let prev_imu = prev_state.and_then(SensorState::as_imu);
        let prev_vel = prev_imu
            .map(|s| s.prev_vel.clone())
            .unwrap_or_else(|| part(ctx.qvel, 0, 3));
        let lin_bias = prev_imu
            .map(|s| s.lin_bias.clone())
            .unwrap_or_else(|| Tensor::zeros([n, 3], ctx.device));
        let ang_bias = prev_imu
            .map(|s| s.ang_bias.clone())
            .unwrap_or_else(|| Tensor::zeros([n, 3], ctx.device));
        let (current, vel_world) = self.eval_step(
            ctx.qpos,
            ctx.qvel,
            prev_vel,
            lin_bias,
            ang_bias,
            ctx.control_dt,
            ctx.noisy,
            ctx.key,
            ctx.device,
        )?;
        imu_state.prev_vel = vel_world;
        if let Some(visible) = imu_state
            .delay_queue
            .replace_latest(current, self.delay_steps)
        {
            *data = Some(SensorData::imu(visible));
        }
        Ok(())
    }

    fn recompute_step(
        &self,
        prev_state: Option<&SensorState>,
        base_data: Option<&SensorData>,
        prev_vel_override: Option<&Tensor<2>>,
        ctx: &SensorStepCtx<'_>,
    ) -> Result<Option<SensorData>> {
        if self.delay_steps > 0 {
            return Ok(base_data.cloned());
        }
        let [n, _] = ctx.qpos.dims();
        let prev_imu = prev_state.and_then(SensorState::as_imu);
        let prev_vel = match prev_vel_override {
            Some(active) => active.clone(),
            None => prev_imu
                .map(|s| detach_keep_device(&s.prev_vel))
                .unwrap_or_else(|| detach_keep_device(&part(ctx.qvel, 0, 3))),
        };
        let lin_bias = prev_imu
            .map(|s| detach_keep_device(&s.lin_bias))
            .unwrap_or_else(|| Tensor::zeros([n, 3], ctx.device));
        let ang_bias = prev_imu
            .map(|s| detach_keep_device(&s.ang_bias))
            .unwrap_or_else(|| Tensor::zeros([n, 3], ctx.device));
        let (reading, _) = self.eval_step(
            ctx.qpos,
            ctx.qvel,
            prev_vel,
            lin_bias,
            ang_bias,
            ctx.control_dt,
            ctx.noisy,
            ctx.key,
            ctx.device,
        )?;
        Ok(Some(SensorData::imu(reading)))
    }

    fn recompute_static(
        &self,
        state: Option<&SensorState>,
        base_data: Option<&SensorData>,
        ctx: &SensorStepCtx<'_>,
    ) -> Option<SensorData> {
        if self.delay_steps > 0 {
            return base_data.cloned();
        }
        let [n, _] = ctx.qpos.dims();
        let imu_state = state.and_then(SensorState::as_imu);
        let lin_bias = imu_state
            .map(|s| detach_keep_device(&s.lin_bias))
            .unwrap_or_else(|| Tensor::zeros([n, 3], ctx.device));
        let ang_bias = imu_state
            .map(|s| detach_keep_device(&s.ang_bias))
            .unwrap_or_else(|| Tensor::zeros([n, 3], ctx.device));
        let (reading, _) = self.eval_static(ctx.qpos, ctx.qvel, lin_bias, ang_bias);
        Some(SensorData::imu(reading))
    }

    fn eval_lin_vel(&self, qpos: &Tensor<2>, qvel: &Tensor<2>) -> Option<Tensor<2>> {
        (self.delay_steps == 0).then(|| self.eval_kinematics(qpos, qvel).1)
    }

    fn meta(&self) -> SensorMeta {
        SensorMeta::Imu(ImuSensorMeta {
            delay_steps: self.delay_steps,
        })
    }
}

fn build_imu_chain(
    model: &Model,
    body_idx: usize,
    device: &Device,
) -> (Vec<ImuStep>, usize, usize) {
    let mut ids = Vec::new();
    let mut cur = body_idx;
    while cur != 0 {
        ids.push(cur);
        cur = model.links[cur].parent;
    }
    ids.reverse();
    let max_qpos_idx = ids.iter().map(|&id| id + 6).max().unwrap_or(6);
    let max_qvel_idx = ids.iter().map(|&id| id + 5).max().unwrap_or(5);
    let steps = ids
        .into_iter()
        .map(|id| {
            let link = &model.links[id];
            let anorm = link
                .axis
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt()
                .max(1e-12);
            let rnorm = link
                .rotation
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt()
                .max(1e-12);
            ImuStep {
                qpos_index: id + 6,
                qvel_index: id + 5,
                offset: vec3_tensor(link.offset, device),
                rotation: Tensor::from_data(
                    TensorData::new(link.rotation.map(|v| (v / rnorm) as f32).to_vec(), [1, 4]),
                    device,
                ),
                axis: Tensor::from_data(
                    TensorData::new(link.axis.map(|v| (v / anorm) as f32).to_vec(), [1, 3]),
                    device,
                ),
            }
        })
        .collect();
    (steps, max_qpos_idx, max_qvel_idx)
}
