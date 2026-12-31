//! Compiled contact force, binary mask, air-time, and contact-time sensor.

mod cfg;
mod data;

pub use cfg::{ContactBodyFilter, ContactSensorCfg};
pub use data::ContactSensorData;

use crate::assets::Model;
use crate::sensors::common::{max_chain_qpos_idx, vec3_tensor};
use crate::sensors::{
    ContactSensorMeta, Sensor, SensorData, SensorMeta, SensorState, SensorStepCtx,
};
use crate::terrains::TerrainSampler;
use crate::utils::geometry::{ChainStep, Kinematics, cat, part, rotate};
use crate::{Error, Result};
use burn::tensor::{Device, Int, Tensor, TensorData, activation::relu};
use std::collections::BTreeSet;
use std::sync::Arc;

const INITIAL_CONTACT_CLEARANCE_M: f64 = 0.015;
const FALLBACK_CLEARANCE_OFFSET_M: f64 = 0.012;
const FALLBACK_CONTACT_STIFFNESS: f64 = 5000.0;

struct ContactTarget {
    chain: Vec<ChainStep>,
    mid: Tensor<2>,
    radius: f64,
    engine_body_idx: usize,
    max_qpos_idx: usize,
}

impl ContactTarget {
    fn for_link(model: &Model, link_idx: usize, device: &Device) -> Self {
        Self {
            chain: Kinematics::chain(model, link_idx, device),
            mid: Tensor::zeros([1, 3], device),
            radius: 0.0,
            engine_body_idx: link_idx + 1,
            max_qpos_idx: max_chain_qpos_idx(model, link_idx),
        }
    }
}

/// Compiled contact sensor tracking normal forces and ground/air timers on selected bodies.
#[derive(Clone)]
pub struct ContactSensor {
    targets: Arc<Vec<ContactTarget>>,
    body_indices: Tensor<1, Int>,
    max_body_idx: usize,
    max_qpos_idx: usize,
    force_threshold: f64,
    track_air_time: bool,
}

impl ContactSensor {
    pub fn compile(
        sensor_name: &str,
        cfg: &ContactSensorCfg,
        model: &Model,
        active_entity_name: &str,
        device: &Device,
    ) -> Result<Self> {
        cfg.validate()?;
        let targets =
            resolve_contact_targets(sensor_name, &cfg.bodies, model, active_entity_name, device)?;
        if targets.is_empty() {
            return Err(Error::InvalidConfig {
                field: "sensors.contact.bodies",
                reason: format!(
                    "contact sensor `{sensor_name}` matched no bodies in `{}`",
                    model.id
                ),
            });
        }
        let indices: Vec<i32> = targets
            .iter()
            .map(|t| i32::try_from(t.engine_body_idx).map_err(Error::from))
            .collect::<Result<_>>()?;
        let max_body_idx = targets.iter().map(|t| t.engine_body_idx).max().unwrap_or(0);
        let max_qpos_idx = targets.iter().map(|t| t.max_qpos_idx).max().unwrap_or(6);
        let body_indices = Tensor::from_data(TensorData::new(indices, [targets.len()]), device);
        Ok(Self {
            targets: Arc::new(targets),
            body_indices,
            max_body_idx,
            max_qpos_idx,
            force_threshold: f64::from(cfg.force_threshold),
            track_air_time: cfg.track_air_time,
        })
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.targets.len()
    }

    #[must_use]
    pub fn track_air_time(&self) -> bool {
        self.track_air_time
    }

    fn reset_data(
        &self,
        qpos: &Tensor<2>,
        terrain: Option<&TerrainSampler>,
        device: &Device,
    ) -> ContactSensorData {
        let [n, _] = qpos.dims();
        let b = self.targets.len();
        let clear = self.compute_clearances(qpos, terrain);
        let in_contact = clear.lower_equal_elem(INITIAL_CONTACT_CLEARANCE_M).float();
        ContactSensorData {
            forces: Tensor::zeros([n, b], device),
            in_contact,
            current_air_time: Tensor::zeros([n, b], device),
            last_air_time: Tensor::zeros([n, b], device),
            current_contact_time: Tensor::zeros([n, b], device),
            last_contact_time: Tensor::zeros([n, b], device),
        }
    }

    fn update_data(
        &self,
        prev: Option<&ContactSensorData>,
        qpos: &Tensor<2>,
        engine_contact_forces: Option<&Tensor<2>>,
        terrain: Option<&TerrainSampler>,
        control_dt: f64,
        device: &Device,
    ) -> ContactSensorData {
        let [n, _] = qpos.dims();
        let b = self.targets.len();
        let forces = match engine_contact_forces {
            Some(f) if f.dims()[1] > self.max_body_idx => {
                f.clone().select(1, self.body_indices.clone())
            }
            _ => self.fallback_contact_forces(qpos, terrain),
        };
        let in_contact_bool = forces.clone().greater_elem(self.force_threshold);
        let in_contact = in_contact_bool.clone().float();
        let (current_air_time, last_air_time, current_contact_time, last_contact_time) = if self
            .track_air_time
        {
            let (prev_cur_air, prev_last_air, prev_cur_contact, prev_last_contact) = match prev {
                Some(prev_c) if prev_c.current_air_time.dims() == [n, b] => (
                    prev_c.current_air_time.clone(),
                    prev_c.last_air_time.clone(),
                    prev_c.current_contact_time.clone(),
                    prev_c.last_contact_time.clone(),
                ),
                _ => (
                    Tensor::zeros([n, b], device),
                    Tensor::zeros([n, b], device),
                    Tensor::zeros([n, b], device),
                    Tensor::zeros([n, b], device),
                ),
            };
            let is_first_contact = in_contact_bool
                .clone()
                .bool_and(prev_cur_air.clone().greater_elem(0.0));
            let is_first_detached = in_contact_bool
                .clone()
                .bool_not()
                .bool_and(prev_cur_contact.clone().greater_elem(0.0));
            let next_air = prev_cur_air + control_dt;
            let next_contact = prev_cur_contact + control_dt;
            let last_air_time = prev_last_air.mask_where(is_first_contact, next_air.clone());
            let last_contact_time =
                prev_last_contact.mask_where(is_first_detached, next_contact.clone());
            let zeros = Tensor::zeros([n, b], device);
            let current_contact_time = zeros
                .clone()
                .mask_where(in_contact_bool.clone(), next_contact);
            let current_air_time = next_air.mask_where(in_contact_bool, zeros);
            (
                current_air_time,
                last_air_time,
                current_contact_time,
                last_contact_time,
            )
        } else {
            (
                Tensor::zeros([n, b], device),
                Tensor::zeros([n, b], device),
                Tensor::zeros([n, b], device),
                Tensor::zeros([n, b], device),
            )
        };
        ContactSensorData {
            forces,
            in_contact,
            current_air_time,
            last_air_time,
            current_contact_time,
            last_contact_time,
        }
    }

    fn compute_clearances(&self, qpos: &Tensor<2>, terrain: Option<&TerrainSampler>) -> Tensor<2> {
        let mut cols = Vec::with_capacity(self.targets.len());
        for target in self.targets.iter() {
            let (pos, q) = Kinematics::eval_chain(qpos, &target.chain);
            let world_pt = pos + rotate(&q, &target.mid);
            let wz = part(&world_pt, 2, 1);
            let clear = match terrain {
                Some(t) => {
                    let wx = part(&world_pt, 0, 1);
                    let wy = part(&world_pt, 1, 1);
                    wz - t.sample_xy(wx, wy) - target.radius
                }
                None => wz - target.radius,
            };
            cols.push(clear);
        }
        cat(cols)
    }

    fn fallback_contact_forces(
        &self,
        qpos: &Tensor<2>,
        terrain: Option<&TerrainSampler>,
    ) -> Tensor<2> {
        let clear = self.compute_clearances(qpos, terrain);
        relu(
            clear
                .mul_scalar(-1.0)
                .add_scalar(FALLBACK_CLEARANCE_OFFSET_M),
        ) * FALLBACK_CONTACT_STIFFNESS
    }
}

impl Sensor for ContactSensor {
    fn kind_name(&self) -> &'static str {
        "contact"
    }

    fn clone_box(&self) -> Box<dyn Sensor> {
        Box::new(self.clone())
    }

    fn max_qpos_idx(&self) -> Option<usize> {
        Some(self.max_qpos_idx)
    }

    fn reset(&self, ctx: &SensorStepCtx<'_>) -> Result<(SensorData, SensorState)> {
        let data = self.reset_data(ctx.qpos, ctx.terrain, ctx.device);
        Ok((SensorData::contact(data), SensorState::None))
    }

    fn update(
        &self,
        prev_data: Option<&SensorData>,
        _prev_state: Option<&SensorState>,
        ctx: &SensorStepCtx<'_>,
    ) -> Result<(SensorData, SensorState)> {
        let prev = prev_data.and_then(SensorData::as_contact);
        let data = self.update_data(
            prev,
            ctx.qpos,
            ctx.engine_contact_forces,
            ctx.terrain,
            ctx.control_dt,
            ctx.device,
        );
        Ok((SensorData::contact(data), SensorState::None))
    }

    fn meta(&self) -> SensorMeta {
        SensorMeta::Contact(ContactSensorMeta {
            dim: self.dim(),
            track_air_time: self.track_air_time,
        })
    }
}

fn resolve_contact_targets(
    sensor_name: &str,
    filter: &ContactBodyFilter,
    model: &Model,
    active_entity_name: &str,
    device: &Device,
) -> Result<Vec<ContactTarget>> {
    match filter {
        ContactBodyFilter::Feet => model
            .feet()
            .iter()
            .map(|foot| {
                if foot.body >= model.links.len() {
                    return Err(Error::IndexOutOfRange {
                        context: "contact sensor foot body",
                        index: foot.body,
                        len: model.links.len(),
                    });
                }
                let mid = [
                    0.5 * (foot.points[0][0] + foot.points[1][0]),
                    0.5 * (foot.points[0][1] + foot.points[1][1]),
                    0.5 * (foot.points[0][2] + foot.points[1][2]),
                ];
                Ok(ContactTarget {
                    chain: Kinematics::chain(model, foot.body, device),
                    mid: vec3_tensor(mid, device),
                    radius: foot.radius,
                    engine_body_idx: foot.body + 1,
                    max_qpos_idx: max_chain_qpos_idx(model, foot.body),
                })
            })
            .collect(),
        ContactBodyFilter::NonFeet => {
            let foot_bodies: BTreeSet<usize> = model.feet().iter().map(|f| f.body).collect();
            let targets: Vec<ContactTarget> = (0..model.links.len())
                .filter(|link_idx| !foot_bodies.contains(link_idx))
                .map(|link_idx| ContactTarget::for_link(model, link_idx, device))
                .collect();
            if targets.is_empty() {
                return Err(Error::InvalidConfig {
                    field: "sensors.contact.bodies",
                    reason: format!(
                        "contact sensor `{sensor_name}` (NonFeet) matched no bodies in `{}`",
                        model.id
                    ),
                });
            }
            Ok(targets)
        }
        ContactBodyFilter::AllBodies => Ok((0..model.links.len())
            .map(|link_idx| ContactTarget::for_link(model, link_idx, device))
            .collect()),
        ContactBodyFilter::BodyNames(patterns) => {
            let lowered: Vec<String> = patterns.iter().map(|p| p.to_ascii_lowercase()).collect();
            let targets: Vec<ContactTarget> = model
                .links
                .iter()
                .enumerate()
                .filter(|(_, link)| {
                    let name = link.name.to_ascii_lowercase();
                    lowered.iter().any(|p| name.contains(p.as_str()))
                })
                .map(|(link_idx, _)| ContactTarget::for_link(model, link_idx, device))
                .collect();
            if targets.is_empty() {
                return Err(Error::InvalidConfig {
                    field: "sensors.contact.bodies",
                    reason: format!(
                        "contact sensor `{sensor_name}` matched no bodies in `{}`",
                        model.id
                    ),
                });
            }
            Ok(targets)
        }
        ContactBodyFilter::Entity(entity_cfg) => {
            let body_ids = entity_cfg.resolve_bodies_for_entity(model, active_entity_name)?;
            if body_ids.is_empty() {
                return Err(Error::InvalidConfig {
                    field: "sensors.contact.bodies",
                    reason: format!(
                        "contact sensor `{sensor_name}` entity `{}` matched no bodies in `{}`",
                        entity_cfg.name, model.id
                    ),
                });
            }
            body_ids
                .into_iter()
                .map(|body_idx| {
                    if body_idx >= model.links.len() {
                        return Err(Error::IndexOutOfRange {
                            context: "contact sensor entity body",
                            index: body_idx,
                            len: model.links.len(),
                        });
                    }
                    Ok(ContactTarget::for_link(model, body_idx, device))
                })
                .collect()
        }
    }
}
