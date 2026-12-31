//! Differentiable SE(3) relative frame-transform sensor (`FrameTransformer`).

mod cfg;
mod data;

pub use cfg::{FrameCfg, FrameTransformerCfg};
pub use data::FrameTransformerData;

use crate::assets::Model;
use crate::sensors::common::{OffsetCfg, max_chain_qpos_idx, normalize_quat_arr};
use crate::sensors::{Sensor, SensorData, SensorMeta, SensorState, SensorStepCtx};
use crate::utils::geometry::{ChainStep, Kinematics, conjugate, multiply, part, rotate};
use crate::utils::matches_name_pattern;
use crate::{Error, Result};
use burn::tensor::{Device, Tensor, TensorData};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Rigid-object pose binding passed into [`FrameTransformer::compile`] so target/source frames
/// can reference either robot links or scene rigid objects.
#[derive(Clone, Debug)]
pub enum FrameRigidBinding {
    /// Static rigid object with constant world pose.
    Static { pos: [f32; 3], quat: [f32; 4] },
    /// Dynamic free-body rigid object at `qpos[qpos_start..qpos_start + 7]`.
    Dynamic { qpos_start: usize },
}

#[derive(Clone)]
enum FrameAnchor {
    Link {
        chain: Arc<Vec<ChainStep>>,
        max_qpos_idx: usize,
    },
    Static(Box<(Tensor<2>, Tensor<2>)>),
    DynamicRigid {
        qpos_start: usize,
    },
}

impl FrameAnchor {
    fn max_qpos_idx(&self) -> Option<usize> {
        match self {
            Self::Link { max_qpos_idx, .. } => Some(*max_qpos_idx),
            Self::Static { .. } => None,
            Self::DynamicRigid { qpos_start } => Some(qpos_start + 6),
        }
    }

    fn eval(&self, qpos: &Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        let [n, _] = qpos.dims();
        match self {
            Self::Link { chain, .. } => Kinematics::eval_chain(qpos, chain),
            Self::Static(b) => {
                let (pos, quat) = b.as_ref();
                (pos.clone().repeat_dim(0, n), quat.clone().repeat_dim(0, n))
            }
            Self::DynamicRigid { qpos_start } => {
                let pos = part(qpos, *qpos_start, 3);
                let q_raw = part(qpos, *qpos_start + 3, 4);
                let q = q_raw.clone() / q_raw.square().sum_dim(1).clamp_min(1e-40).sqrt();
                (pos, q)
            }
        }
    }
}

#[derive(Clone)]
struct CompiledFrame {
    name: String,
    anchor: FrameAnchor,
    offset_pos: Option<Tensor<2>>,
    offset_quat: Option<Tensor<2>>,
}

impl CompiledFrame {
    fn eval(&self, qpos: &Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        let (mut pos, mut quat) = self.anchor.eval(qpos);
        if let Some(off_p) = &self.offset_pos {
            pos = pos + rotate(&quat, off_p);
        }
        if let Some(off_q) = &self.offset_quat {
            quat = multiply(&quat, off_q);
        }
        (pos, quat)
    }
}

fn compile_offset(offset: &OffsetCfg, device: &Device) -> (Option<Tensor<2>>, Option<Tensor<2>>) {
    let pos = offset
        .pos
        .iter()
        .any(|&v| v != 0.0)
        .then(|| Tensor::from_data(TensorData::new(offset.pos.to_vec(), [1, 3]), device));
    let norm_rot = normalize_quat_arr(offset.rot);
    let is_identity =
        (norm_rot[0].abs() - 1.0).abs() <= 1e-6 && norm_rot[1..].iter().all(|&v| v.abs() <= 1e-6);
    let quat = (!is_identity)
        .then(|| Tensor::from_data(TensorData::new(norm_rot.to_vec(), [1, 4]), device));
    (pos, quat)
}

fn resolve_rigid_anchor(
    name: &str,
    binding: &FrameRigidBinding,
    device: &Device,
) -> (FrameAnchor, String) {
    let anchor = match binding {
        FrameRigidBinding::Static { pos, quat } => FrameAnchor::Static(Box::new((
            Tensor::from_data(TensorData::new(pos.to_vec(), [1, 3]), device),
            Tensor::from_data(
                TensorData::new(normalize_quat_arr(*quat).to_vec(), [1, 4]),
                device,
            ),
        ))),
        FrameRigidBinding::Dynamic { qpos_start } => FrameAnchor::DynamicRigid {
            qpos_start: *qpos_start,
        },
    };
    (anchor, name.to_owned())
}

fn resolve_frame_anchors(
    sensor_name: &str,
    field: &'static str,
    body_pattern: Option<&str>,
    model: &Model,
    rigid_bindings: &BTreeMap<String, FrameRigidBinding>,
    device: &Device,
) -> Result<Vec<(FrameAnchor, String)>> {
    let Some(pattern) = body_pattern else {
        return Ok(vec![(
            FrameAnchor::Link {
                chain: Arc::new(Vec::new()),
                max_qpos_idx: 6,
            },
            model
                .links
                .first()
                .map_or_else(|| "root".to_owned(), |l| l.name.clone()),
        )]);
    };
    // Exact / case-insensitive single match first (fast path, preserves exact ordering).
    if let Some(idx) = model
        .links
        .iter()
        .position(|l| l.name.eq_ignore_ascii_case(pattern))
    {
        return Ok(vec![(
            FrameAnchor::Link {
                chain: Arc::new(Kinematics::chain(model, idx, device)),
                max_qpos_idx: max_chain_qpos_idx(model, idx),
            },
            model.links[idx].name.clone(),
        )]);
    }
    if let Some((key, binding)) = rigid_bindings.get_key_value(pattern).or_else(|| {
        rigid_bindings
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(pattern))
    }) {
        return Ok(vec![resolve_rigid_anchor(key, binding, device)]);
    }
    // Pattern expansion (glob / `.*` regex) across robot links and scene rigid objects.
    let mut matches = Vec::new();
    for (idx, link) in model.links.iter().enumerate() {
        if matches_name_pattern(pattern, &link.name) {
            matches.push((
                FrameAnchor::Link {
                    chain: Arc::new(Kinematics::chain(model, idx, device)),
                    max_qpos_idx: max_chain_qpos_idx(model, idx),
                },
                link.name.clone(),
            ));
        }
    }
    for (key, binding) in rigid_bindings {
        if matches_name_pattern(pattern, key) {
            matches.push(resolve_rigid_anchor(key, binding, device));
        }
    }
    if matches.is_empty() {
        return Err(Error::InvalidConfig {
            field,
            reason: format!(
                "frame_transformer `{sensor_name}` body pattern `{pattern}` matched no link in `{}` or scene rigid_objects",
                model.id
            ),
        });
    }
    Ok(matches)
}

/// Compiled differentiable SE(3) frame-transform sensor.
#[derive(Clone)]
pub struct FrameTransformer {
    source: CompiledFrame,
    targets: Vec<CompiledFrame>,
    target_names: Vec<String>,
    max_qpos_idx: Option<usize>,
}

impl FrameTransformer {
    pub fn compile(
        sensor_name: &str,
        cfg: &FrameTransformerCfg,
        model: &Model,
        rigid_bindings: &BTreeMap<String, FrameRigidBinding>,
        device: &Device,
    ) -> Result<Self> {
        cfg.validate()?;
        let mut src_matches = resolve_frame_anchors(
            sensor_name,
            "sensors.frame_transformer.source_body",
            cfg.source_body.as_deref(),
            model,
            rigid_bindings,
            device,
        )?;
        if src_matches.len() != 1 {
            return Err(Error::InvalidConfig {
                field: "sensors.frame_transformer.source_body",
                reason: format!(
                    "frame_transformer `{sensor_name}` source_body must match exactly 1 body, matched {}",
                    src_matches.len()
                ),
            });
        }
        let (src_anchor, src_default_name) = src_matches.remove(0);
        let (src_off_p, src_off_q) = compile_offset(&cfg.source_frame_offset, device);
        let mut max_qpos_idx = src_anchor.max_qpos_idx();
        let source = CompiledFrame {
            name: src_default_name,
            anchor: src_anchor,
            offset_pos: src_off_p,
            offset_quat: src_off_q,
        };

        let mut targets = Vec::with_capacity(cfg.target_frames.len());
        let mut target_names = Vec::with_capacity(cfg.target_frames.len());
        for frame_cfg in &cfg.target_frames {
            let resolved = resolve_frame_anchors(
                sensor_name,
                "sensors.frame_transformer.target_frames.body_name",
                frame_cfg.body_name.as_deref(),
                model,
                rigid_bindings,
                device,
            )?;
            let multi = resolved.len() > 1;
            let (offset_pos, offset_quat) = compile_offset(&frame_cfg.offset, device);
            for (anchor, default_name) in resolved {
                if let Some(m) = anchor.max_qpos_idx() {
                    max_qpos_idx = Some(max_qpos_idx.map_or(m, |cur| cur.max(m)));
                }
                let name = match (&frame_cfg.name, multi) {
                    (Some(prefix), true) => format!("{prefix}_{default_name}"),
                    (Some(exact), false) => exact.clone(),
                    (None, _) => default_name,
                };
                target_names.push(name.clone());
                targets.push(CompiledFrame {
                    name,
                    anchor,
                    offset_pos: offset_pos.clone(),
                    offset_quat: offset_quat.clone(),
                });
            }
        }

        Ok(Self {
            source,
            targets,
            target_names,
            max_qpos_idx,
        })
    }

    #[must_use]
    pub fn num_targets(&self) -> usize {
        self.targets.len()
    }

    #[must_use]
    pub fn source_name(&self) -> &str {
        &self.source.name
    }

    #[must_use]
    pub fn target_names(&self) -> &[String] {
        &self.target_names
    }

    #[must_use]
    pub fn eval(&self, qpos: &Tensor<2>) -> FrameTransformerData {
        let (source_pos_w, source_quat_w) = self.source.eval(qpos);
        let q_src_inv = conjugate(&source_quat_w);
        let m = self.targets.len();

        let mut tgt_pos_w_list = Vec::with_capacity(m);
        let mut tgt_quat_w_list = Vec::with_capacity(m);
        let mut tgt_pos_src_list = Vec::with_capacity(m);
        let mut tgt_quat_src_list = Vec::with_capacity(m);

        for target in &self.targets {
            let (pos_w, quat_w) = target.eval(qpos);
            let rel_pos = rotate(&q_src_inv, &(pos_w.clone() - source_pos_w.clone()));
            let rel_quat = multiply(&q_src_inv, &quat_w);
            tgt_pos_w_list.push(pos_w.unsqueeze_dim::<3>(1));
            tgt_quat_w_list.push(quat_w.unsqueeze_dim::<3>(1));
            tgt_pos_src_list.push(rel_pos.unsqueeze_dim::<3>(1));
            tgt_quat_src_list.push(rel_quat.unsqueeze_dim::<3>(1));
        }

        FrameTransformerData {
            target_frame_names: self.target_names.clone(),
            source_pos_w,
            source_quat_w,
            target_pos_w: Tensor::cat(tgt_pos_w_list, 1),
            target_quat_w: Tensor::cat(tgt_quat_w_list, 1),
            target_pos_source: Tensor::cat(tgt_pos_src_list, 1),
            target_quat_source: Tensor::cat(tgt_quat_src_list, 1),
        }
    }
}

impl Sensor for FrameTransformer {
    fn kind_name(&self) -> &'static str {
        "frame_transformer"
    }

    fn clone_box(&self) -> Box<dyn Sensor> {
        Box::new(self.clone())
    }

    fn max_qpos_idx(&self) -> Option<usize> {
        self.max_qpos_idx
    }

    fn is_differentiable(&self) -> bool {
        true
    }

    fn reset(&self, ctx: &SensorStepCtx<'_>) -> Result<(SensorData, SensorState)> {
        Ok((
            SensorData::frame_transformer(self.eval(ctx.qpos)),
            SensorState::None,
        ))
    }

    fn update(
        &self,
        _prev_data: Option<&SensorData>,
        _prev_state: Option<&SensorState>,
        ctx: &SensorStepCtx<'_>,
    ) -> Result<(SensorData, SensorState)> {
        Ok((
            SensorData::frame_transformer(self.eval(ctx.qpos)),
            SensorState::None,
        ))
    }

    fn refresh_in_place(
        &self,
        data: &mut Option<SensorData>,
        _state: &mut SensorState,
        _prev_state: Option<&SensorState>,
        qpos_mutated: bool,
        ctx: &SensorStepCtx<'_>,
    ) -> Result<()> {
        if qpos_mutated {
            *data = Some(SensorData::frame_transformer(self.eval(ctx.qpos)));
        }
        Ok(())
    }

    fn recompute_step(
        &self,
        _prev_state: Option<&SensorState>,
        _base_data: Option<&SensorData>,
        _prev_vel_override: Option<&Tensor<2>>,
        ctx: &SensorStepCtx<'_>,
    ) -> Result<Option<SensorData>> {
        Ok(Some(SensorData::frame_transformer(self.eval(ctx.qpos))))
    }

    fn recompute_static(
        &self,
        _state: Option<&SensorState>,
        _base_data: Option<&SensorData>,
        ctx: &SensorStepCtx<'_>,
    ) -> Option<SensorData> {
        Some(SensorData::frame_transformer(self.eval(ctx.qpos)))
    }

    fn meta(&self) -> SensorMeta {
        SensorMeta::FrameTransformer {
            num_targets: self.targets.len(),
        }
    }
}
