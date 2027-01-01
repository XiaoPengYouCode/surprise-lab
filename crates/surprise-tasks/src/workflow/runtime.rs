//! Shared runtime assembly, checkpoint loading, terrain export, and evaluation report helpers.

use crate::Result;
use crate::workflow::RobotConfig;
use serde_json::json;
use std::path::Path;
use std::sync::Arc;
use surprise_engine::ForestEngine;
use surprise_lab::envs::{ManagerBasedRlEnv, ManagerBasedRlEnvCfg};
use surprise_lab::runtime::{SharedRuntime, build_shared_runtime};
use surprise_lab::terrains::TerrainGeometry;
use surprise_rl::config::RunnerCfg;
use surprise_rl::io::put_json;
use surprise_rl::policy::{ActorPolicy, BuiltinPolicy, PolicySpec};
use surprise_rl::runner::BackendInfo;
use surprise_rl::{Learner, RobotMetadata};

/// Assembles the Metal physics runtime for a fully prepared [`ManagerBasedRlEnvCfg`].
///
/// Always passes `play = false` so play-mode conversion happens only once in
/// [`crate::workflow::resolve_task`] before driver-specific overrides run.
pub(crate) fn build_shared_runtime_for(
    robot: RobotConfig<'_>,
    env_cfg: ManagerBasedRlEnvCfg,
) -> Result<SharedRuntime> {
    Ok(build_shared_runtime(
        robot.load_spec(),
        env_cfg,
        false,
        |_| Ok(()),
    )?)
}

#[must_use]
pub fn forest_robot_metadata(forest: &ForestEngine) -> RobotMetadata {
    RobotMetadata {
        robot_id: forest.robot_id().to_owned(),
        model_hash: forest.model_hash().to_owned(),
        layout_hash: forest.layout_hash().to_owned(),
        substeps: forest.substeps(),
    }
}

#[must_use]
pub(crate) fn forest_backend_info(forest: &ForestEngine) -> BackendInfo {
    BackendInfo::new(
        format!("SurpriseEngine Forest CubeCL Metal ({})", forest.robot_id()),
        forest_robot_metadata(forest),
    )
}

#[must_use]
pub fn command_funcs(env_cfg: &ManagerBasedRlEnvCfg) -> Vec<String> {
    env_cfg
        .commands
        .terms
        .iter()
        .map(|c| c.func.clone())
        .collect()
}

/// Returns the rounded control frequency in Hz (`>= 1`).
#[must_use]
pub fn control_hz(env_cfg: &ManagerBasedRlEnvCfg) -> u64 {
    (1.0 / env_cfg.sim.control_dt).round().max(1.0) as u64
}

pub struct EvalLearner<P: ActorPolicy = BuiltinPolicy> {
    pub learner: Learner<P>,
    pub meta: RobotMetadata,
    pub backend_label: String,
}

/// Builds a [`Learner<P>`] matching `spec` and loads the saved policy weights from `checkpoint`.
pub fn load_eval_learner_for<P: ActorPolicy>(
    env: &ManagerBasedRlEnv<Arc<ForestEngine>>,
    spec: PolicySpec<P::Spec>,
    checkpoint: &Path,
) -> Result<EvalLearner<P>> {
    let meta = forest_robot_metadata(env.backend());
    let backend_label = forest_backend_info(env.backend()).label;
    let mut learner =
        Learner::<P>::with_spec(0, spec, env.device())?.with_robot_metadata(meta.clone());
    learner.load_policy(checkpoint)?;
    Ok(EvalLearner {
        learner,
        meta,
        backend_label,
    })
}

/// Builds a built-in [`Learner`] matching `env` and loads the saved policy weights from
/// `checkpoint`.
pub fn load_eval_learner(
    env: &ManagerBasedRlEnv<Arc<ForestEngine>>,
    runner_cfg: &RunnerCfg,
    checkpoint: &Path,
) -> Result<EvalLearner<BuiltinPolicy>> {
    let spec = runner_cfg.policy_spec_for_env(env)?;
    load_eval_learner_for(env, spec, checkpoint)
}

/// Exports `terrain.json` under `output_dir` when `env` uses a procedurally generated terrain.
pub fn write_terrain_json(
    env: &ManagerBasedRlEnv<Arc<ForestEngine>>,
    output_dir: &Path,
) -> Result<()> {
    let Some(terrain) = env.generated_terrain() else {
        return Ok(());
    };
    let terrain_json = match &terrain.geometry {
        TerrainGeometry::HeightField {
            nrow,
            ncol,
            size,
            pos,
            data,
        } => json!({
            "kind": "hfield",
            "nrow": nrow,
            "ncol": ncol,
            "size": size,
            "pos": pos,
            "spawns": terrain.spawns,
            "data": data,
        }),
        TerrainGeometry::Boxes {
            boxes,
            half_extents_xy,
            min_z,
            max_z,
            ..
        } => {
            let packed: Vec<[f64; 6]> = boxes
                .iter()
                .map(|b| {
                    [
                        b.pos[0],
                        b.pos[1],
                        b.pos[2],
                        b.half_extents[0],
                        b.half_extents[1],
                        b.half_extents[2],
                    ]
                })
                .collect();
            json!({
                "kind": "boxes",
                "boxes": packed,
                "half_extents_xy": half_extents_xy,
                "base_z": min_z - 0.5,
                "min_z": min_z,
                "max_z": max_z,
                "spawns": terrain.spawns,
            })
        }
        TerrainGeometry::Hybrid { hfield, boxes } => {
            let packed: Vec<[f64; 6]> = boxes
                .boxes
                .iter()
                .map(|b| {
                    [
                        b.pos[0],
                        b.pos[1],
                        b.pos[2],
                        b.half_extents[0],
                        b.half_extents[1],
                        b.half_extents[2],
                    ]
                })
                .collect();
            json!({
                "kind": "hybrid",
                "hfield": {
                    "nrow": hfield.nrow,
                    "ncol": hfield.ncol,
                    "size": hfield.size,
                    "pos": hfield.pos,
                    "data": hfield.data,
                },
                "boxes": packed,
                "half_extents_xy": boxes.half_extents_xy,
                "base_z": boxes.min_z - 0.5,
                "min_z": boxes.min_z,
                "max_z": boxes.max_z,
                "spawns": terrain.spawns,
            })
        }
    };
    Ok(put_json(&output_dir.join("terrain.json"), &terrain_json)?)
}

#[must_use]
pub fn eval_report_envelope(
    backend_label: &str,
    env_cfg: &ManagerBasedRlEnvCfg,
    policy_arch: &str,
    meta: &RobotMetadata,
    horizon: usize,
    checkpoint: &Path,
) -> serde_json::Value {
    json!({
        "backend": backend_label,
        "device": "metal",
        "task_id": env_cfg.task_id,
        "commands": command_funcs(env_cfg),
        "policy_arch": policy_arch,
        "robot_id": meta.robot_id,
        "model_hash": meta.model_hash,
        "layout_hash": meta.layout_hash,
        "substeps": meta.substeps,
        "horizon": horizon,
        "checkpoint": checkpoint.file_name().and_then(|p| p.to_str()),
    })
}
