//! Direct runtime assembly bridging [`surprise_model::EngineModel`],
//! [`surprise_engine::ForestEngine`], procedural terrain injection, and [`crate::assets::Model`].

use crate::assets::{Model, RobotSpec};
use crate::envs::ManagerBasedRlEnvCfg;
use crate::terrains::{GeneratedTerrain, TerrainGeometry};
use crate::{Error, Result};
use burn::tensor::Device;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use surprise_engine::ForestEngine;
use surprise_engine::layout::Layout;
use surprise_model::{BoxTerrainData, EngineModel, GeomType, HFieldData, RobotProfile};

/// Default control period (50 Hz) used when normalizing model substeps outside a specific env.
pub const DEFAULT_CONTROL_DT: f64 = 0.02;

/// Robot asset paths and identifier used to load an [`EngineModel`] and optional [`RobotProfile`].
#[derive(Clone, Copy, Debug, Default)]
pub struct RobotLoadSpec<'a> {
    pub robot: Option<&'a str>,
    pub model_json: Option<&'a Path>,
    pub robot_config: Option<&'a Path>,
}

impl RobotLoadSpec<'_> {
    #[must_use]
    pub fn robot_name(&self) -> &str {
        self.robot.unwrap_or("g1")
    }
}

/// Assembled GPU physics engine, robot model, and resolved environment config ready to construct a
/// [`crate::envs::ManagerBasedRlEnv`].
pub struct SharedRuntime {
    pub device: Device,
    pub engine_model: EngineModel,
    pub env_cfg: ManagerBasedRlEnvCfg,
    pub forest: Arc<ForestEngine>,
    pub model: Model,
}

fn find_workspace_path(rel: &Path) -> Option<PathBuf> {
    if rel.exists() {
        return Some(rel.to_path_buf());
    }
    let ws = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel);
    ws.exists().then_some(ws)
}

/// Normalizes `model.substeps_per_control_step` to match `control_dt`.
pub fn normalize_control_substeps(model: &mut EngineModel, control_dt: f64) -> Result<()> {
    let dt = model.options.timestep;
    if !dt.is_finite() || dt <= 0.0 {
        return Err(Error::Invalid(format!("invalid model timestep {dt}")));
    }
    if !control_dt.is_finite() || control_dt <= 0.0 {
        return Err(Error::Invalid(format!(
            "invalid environment control_dt {control_dt}"
        )));
    }
    let expected = (control_dt / dt).round().max(1.0) as usize;
    if (dt * model.substeps_per_control_step as f64 - control_dt).abs() > 1e-4 {
        model.substeps_per_control_step = expected;
    }
    Ok(())
}

/// Loads an [`EngineModel`] from an explicit JSON path, `runs/models/<id>.json`, or (with the
/// `mujoco` feature) directly from `assets/robots`.
pub fn load_engine_model(spec: RobotLoadSpec<'_>) -> Result<EngineModel> {
    let model: EngineModel = if let Some(path) = spec.model_json {
        let text = fs::read_to_string(path)?;
        let mut model: EngineModel = serde_json::from_str(&text)?;
        if let Some(name) = spec.robot {
            model.robot = name.to_owned();
        }
        model
    } else {
        let name = spec.robot_name();
        let canonical = surprise_model::preset(name).map_or(name, |p| p.id);
        let rel_cached = Path::new("runs/models").join(format!("{canonical}.json"));
        if let Some(cached) = find_workspace_path(&rel_cached).filter(|p| p.is_file()) {
            let text = fs::read_to_string(&cached)?;
            serde_json::from_str(&text)?
        } else if cfg!(feature = "mujoco")
            && let Some(assets_root) = find_workspace_path(Path::new("assets/robots"))
        {
            surprise_model::export_known_robot(canonical, &assets_root)?
        } else {
            return Err(Error::Invalid(format!(
                "robot {name:?} requires --model PATH or a cached runs/models/{canonical}.json (generate via `cargo x export --robot {canonical}` with --features mujoco)"
            )));
        }
    };
    Ok(model)
}

/// Loads a declarative per-robot TOML profile (`configs/robots/<id>.toml`) when available.
pub fn load_robot_profile(
    spec: RobotLoadSpec<'_>,
    model: &EngineModel,
) -> Result<Option<RobotProfile>> {
    if let Some(path) = spec.robot_config {
        Ok(Some(RobotProfile::load_from_path(path)?))
    } else {
        Ok(RobotProfile::load_for_robot(&model.robot)?)
    }
}

/// Picks a sensible default torso / CoM body name when no `RobotProfile` specifies one.
pub fn default_com_body(model: &EngineModel) -> Result<&str> {
    let preferred = [
        "torso_link",
        "torso",
        "trunk",
        "chest",
        "base_link",
        "pelvis",
    ];
    for candidate in preferred {
        if let Some(body) = model
            .bodies
            .iter()
            .skip(1)
            .find(|b| b.name.split('/').next_back() == Some(candidate))
        {
            return Ok(body.name.split('/').next_back().unwrap_or(&body.name));
        }
    }
    if let Some(body) = model.bodies.iter().skip(1).find(|b| {
        let lower = b.name.to_lowercase();
        lower.contains("torso") || lower.contains("trunk") || lower.contains("chest")
    }) {
        return Ok(body.name.split('/').next_back().unwrap_or(&body.name));
    }
    if let Some(shoulder) = model
        .bodies
        .iter()
        .skip(1)
        .find(|b| b.name.to_lowercase().contains("shoulder"))
        && let Some(parent) = model.bodies.get(shoulder.parent)
        && shoulder.parent > 0
    {
        return Ok(parent.name.split('/').next_back().unwrap_or(&parent.name));
    }
    model
        .bodies
        .get(1)
        .map(|b| b.name.split('/').next_back().unwrap_or(&b.name))
        .ok_or_else(|| Error::Invalid("EngineModel has no movable root body".into()))
}

/// Replaces the world floor `Plane` geom in `model` with a generated procedural terrain.
pub fn inject_terrain(model: &mut EngineModel, terrain: &GeneratedTerrain) -> Result<()> {
    let floor_idx = model
        .geoms
        .iter()
        .position(|g| g.body == 0 && g.kind == GeomType::Plane)
        .ok_or_else(|| {
            Error::Invalid("cannot inject terrain: model has no world Plane floor".into())
        })?;
    match &terrain.geometry {
        TerrainGeometry::HeightField {
            nrow,
            ncol,
            size,
            pos,
            data,
        } => {
            let hf_id = model.hfields.len();
            model.hfields.push(HFieldData {
                name: "terrain_hfield".into(),
                nrow: *nrow,
                ncol: *ncol,
                size: *size,
                data: data.iter().map(|&v| f64::from(v)).collect(),
            });
            let floor = &mut model.geoms[floor_idx];
            floor.kind = GeomType::Hfield;
            floor.dataid = i32::try_from(hf_id)?;
            floor.pos = *pos;
            floor.quat = [1.0, 0.0, 0.0, 0.0];
            floor.size = [size[0], size[1], size[2]];
        }
        TerrainGeometry::Boxes {
            boxes,
            half_extents_xy,
            min_z,
            max_z,
            ..
        } => {
            let bt_id = model.box_terrains.len();
            let aabbs: Vec<[f64; 6]> = boxes.iter().map(|b| b.to_aabb()).collect();
            model.box_terrains.push(BoxTerrainData::from_aabbs(
                "terrain_boxes",
                aabbs,
                0.5,
                min_z - 0.5,
            ));
            let floor = &mut model.geoms[floor_idx];
            floor.kind = GeomType::BoxTerrain;
            floor.dataid = i32::try_from(bt_id)?;
            floor.pos = [0.0, 0.0, 0.0];
            floor.quat = [1.0, 0.0, 0.0, 0.0];
            floor.size = [
                half_extents_xy[0],
                half_extents_xy[1],
                (max_z - min_z).max(1.0),
            ];
        }
        TerrainGeometry::Hybrid { hfield, boxes } => {
            let hf_id = model.hfields.len();
            model.hfields.push(HFieldData {
                name: "terrain_hfield".into(),
                nrow: hfield.nrow,
                ncol: hfield.ncol,
                size: hfield.size,
                data: hfield.data.iter().map(|&v| f64::from(v)).collect(),
            });
            let floor_template = model.geoms[floor_idx].clone();
            {
                let floor = &mut model.geoms[floor_idx];
                floor.kind = GeomType::Hfield;
                floor.dataid = i32::try_from(hf_id)?;
                floor.pos = hfield.pos;
                floor.quat = [1.0, 0.0, 0.0, 0.0];
                floor.size = [hfield.size[0], hfield.size[1], hfield.size[2]];
            }

            let bt_id = model.box_terrains.len();
            let aabbs: Vec<[f64; 6]> = boxes.boxes.iter().map(|b| b.to_aabb()).collect();
            model.box_terrains.push(BoxTerrainData::from_aabbs(
                "terrain_boxes",
                aabbs,
                0.5,
                boxes.min_z - 0.5,
            ));
            let mut box_floor = floor_template;
            box_floor.name = if box_floor.name.is_empty() {
                "terrain_boxes".into()
            } else {
                format!("{}_boxes", box_floor.name)
            };
            box_floor.kind = GeomType::BoxTerrain;
            box_floor.dataid = i32::try_from(bt_id)?;
            box_floor.pos = [0.0, 0.0, 0.0];
            box_floor.quat = [1.0, 0.0, 0.0, 0.0];
            box_floor.size = [
                boxes.half_extents_xy[0],
                boxes.half_extents_xy[1],
                (boxes.max_z - boxes.min_z).max(1.0),
            ];
            let box_floor_idx = model.geoms.len();
            model.geoms.push(box_floor);

            let orig_pair_count = model.pairs.len();
            let mut cloned_pairs = Vec::new();
            let mut cloned_foot_pairs = Vec::new();
            for pair_idx in 0..orig_pair_count {
                let pair = &model.pairs[pair_idx];
                if pair.geom1 == floor_idx || pair.geom2 == floor_idx {
                    let mut cloned = pair.clone();
                    if cloned.geom1 == floor_idx {
                        cloned.geom1 = box_floor_idx;
                    }
                    if cloned.geom2 == floor_idx {
                        cloned.geom2 = box_floor_idx;
                    }
                    if !cloned.name.is_empty() {
                        cloned.name = format!("{}_boxes", cloned.name);
                    }
                    let new_pair_idx = orig_pair_count + cloned_pairs.len();
                    if model.foot_pairs.contains(&pair_idx) {
                        cloned_foot_pairs.push(new_pair_idx);
                    }
                    cloned_pairs.push(cloned);
                }
            }
            model.pairs.extend(cloned_pairs);
            model.foot_pairs.extend(cloned_foot_pairs);
        }
    }
    Ok(())
}

/// Builds the Metal [`ForestEngine`], robot [`Model`], and terrain-injected [`EngineModel`] for a
/// resolved [`ManagerBasedRlEnvCfg`].
///
/// When `play` is `true`, calls `env_cfg.into_play()` first, then runs `post_play_override` so
/// callers can re-apply explicit eval/record overrides (such as `--mirror`).
pub fn build_shared_runtime(
    spec: RobotLoadSpec<'_>,
    env_cfg: ManagerBasedRlEnvCfg,
    play: bool,
    post_play_override: impl FnOnce(&mut ManagerBasedRlEnvCfg) -> Result<()>,
) -> Result<SharedRuntime> {
    if !cfg!(target_os = "macos") {
        return Err(Error::Invalid(
            "Differentiable physics requires an Apple Metal GPU".into(),
        ));
    }
    let device = ForestEngine::default_device()?;
    let mut engine_model = load_engine_model(spec)?;
    let profile = load_robot_profile(spec, &engine_model)?;
    let mut env_cfg = if play { env_cfg.into_play() } else { env_cfg };
    post_play_override(&mut env_cfg)?;
    normalize_control_substeps(&mut engine_model, env_cfg.sim.control_dt)?;
    if let Some(terrain) = env_cfg.scene.terrain.generate()? {
        inject_terrain(&mut engine_model, &terrain)?;
    }
    if let Some(p) = &profile {
        p.apply_cameras_to_model(&mut engine_model)?;
    }
    let com_body = if let Some(p) = &profile {
        p.robot.com_body.clone()
    } else {
        default_com_body(&engine_model)?.to_owned()
    };
    let robot_layout = Layout::from_model(&engine_model, &com_body)?;
    let base = RobotSpec::from_engine_model(&engine_model, &robot_layout, &[])?;
    let robot_spec = if let Some(p) = &profile {
        base.with_profile(p)?
    } else {
        base
    };
    let model = Model::from_spec(&robot_spec)?;
    crate::scene::inject_scene_entities(&mut engine_model, &env_cfg.scene)?;
    let layout = if env_cfg.scene.rigid_objects.is_empty() {
        robot_layout
    } else {
        Layout::from_model(&engine_model, &com_body)?
    };
    let forest = Arc::new(ForestEngine::from_model(&device, &engine_model, &layout)?);
    Ok(SharedRuntime {
        device,
        engine_model,
        env_cfg,
        forest,
        model,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrains::{
        MeshInvertedPyramidStairsTerrainCfg, SubTerrainCfg, SubTerrainEntry, TerrainCfg,
        TerrainGeneratorCfg,
    };
    use surprise_model::{Body, ContactPair, Geom, Options};

    fn minimal_model_with_floor() -> EngineModel {
        let floor = Geom {
            name: "floor".into(),
            kind: GeomType::Plane,
            body: 0,
            size: [0.0, 0.0, 1.0],
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            rbound: 0.0,
            friction: [0.9, 0.01, 0.002],
            condim: 3,
            solmix: 1.0,
            solref: [0.015, 1.0],
            solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
            margin: 0.0,
            gap: 0.0,
            priority: 1,
            contype: 3,
            conaffinity: 7,
            group: 0,
            dataid: -1,
        };
        let foot = Geom {
            name: "left_foot".into(),
            kind: GeomType::Sphere,
            body: 1,
            size: [0.05, 0.0, 0.0],
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            rbound: 0.05,
            friction: [0.8, 0.005, 0.0001],
            condim: 3,
            solmix: 1.0,
            solref: [0.02, 1.0],
            solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
            margin: 0.0,
            gap: 0.0,
            priority: 0,
            contype: 1,
            conaffinity: 1,
            group: 0,
            dataid: -1,
        };
        EngineModel {
            robot: "test".into(),
            source: "unit_test".into(),
            bodies: vec![Body {
                name: "world".into(),
                parent: 0,
                pos: [0.0; 3],
                quat: [1.0, 0.0, 0.0, 0.0],
                ipos: [0.0; 3],
                iquat: [1.0, 0.0, 0.0, 0.0],
                mass: 0.0,
                inertia: [0.0; 3],
                gravcomp: 0.0,
                jntnum: 0,
                jntadr: 0,
                dofnum: 0,
                dofadr: 0,
                geomnum: 1,
                geomadr: 0,
                rootid: 0,
                weldid: 0,
            }],
            joints: Vec::new(),
            dofs: Vec::new(),
            geoms: vec![floor, foot],
            pairs: vec![ContactPair {
                name: "floor_left_foot".into(),
                geom1: 0,
                geom2: 1,
                dim: 3,
                friction: [0.9, 0.9, 0.005, 0.0001, 0.0001],
                solref: [0.015, 1.0],
                solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
                margin: 0.0,
                gap: 0.0,
            }],
            actuators: Vec::new(),
            options: Options {
                timestep: 0.002,
                gravity: [0.0, 0.0, -9.81],
                integrator: 0,
                solver: 2,
                cone: 0,
                iterations: 4,
                ls_iterations: 4,
                tolerance: 1e-8,
                ls_tolerance: 1e-2,
                impratio: 1.0,
                ccd_iterations: 0,
                disableflags: 0,
                enableflags: 0,
                noslip_iterations: 0,
                noslip_tolerance: 1e-6,
            },
            init_qpos: Vec::new(),
            foot_pairs: vec![0],
            foot_geoms: vec!["left_foot".into()],
            com_body: "world".into(),
            substeps_per_control_step: 10,
            mujoco_version: "test".into(),
            meshes: Vec::new(),
            hfields: Vec::new(),
            box_terrains: Vec::new(),
            equalities: Vec::new(),
            tendons: Vec::new(),
            cameras: Vec::new(),
        }
    }

    #[test]
    fn inject_terrain_hybrid_clones_floor_geom_and_contact_pairs() -> Result<()> {
        let mut model = minimal_model_with_floor();
        let cfg = TerrainCfg::Generator(TerrainGeneratorCfg {
            seed: 5,
            num_rows: 1,
            num_cols: 2,
            tile_size: [6.0, 6.0],
            horizontal_scale: 0.1,
            border_width: 1.0,
            curriculum: false,
            difficulty_range: [0.0, 1.0],
            difficulty_jitter: false,
            sampler_resolution: Some(0.05),
            sub_terrains: vec![
                SubTerrainEntry {
                    name: "wave".into(),
                    proportion: 0.5,
                    cfg: SubTerrainCfg::Wave {
                        amplitude: 0.08,
                        num_waves: 2.0,
                        platform_width: 1.5,
                        border_width: 0.2,
                    },
                },
                SubTerrainEntry {
                    name: "inv_stairs".into(),
                    proportion: 0.5,
                    cfg: SubTerrainCfg::MeshInvertedPyramidStairs(
                        MeshInvertedPyramidStairsTerrainCfg {
                            border_width: 0.5,
                            step_height_range: [0.05, 0.15],
                            step_width: 0.35,
                            platform_width: 1.5,
                            holes: false,
                        },
                    ),
                },
            ],
        });
        let terrain = cfg.generate()?.expect("hybrid");
        inject_terrain(&mut model, &terrain)?;

        assert_eq!(model.hfields.len(), 1);
        assert_eq!(model.box_terrains.len(), 1);
        assert_eq!(model.geoms.len(), 3);
        assert_eq!(model.geoms[0].kind, GeomType::Hfield);
        assert_eq!(model.geoms[0].dataid, 0);
        assert_eq!(model.geoms[2].kind, GeomType::BoxTerrain);
        assert_eq!(model.geoms[2].dataid, 0);
        assert_eq!(model.geoms[2].friction, model.geoms[0].friction);
        assert_eq!(model.geoms[2].solref, model.geoms[0].solref);
        assert_eq!(model.geoms[2].solimp, model.geoms[0].solimp);
        assert_eq!(model.geoms[2].contype, model.geoms[0].contype);
        assert_eq!(model.geoms[2].conaffinity, model.geoms[0].conaffinity);

        assert_eq!(model.pairs.len(), 2);
        assert_eq!(model.pairs[0].geom1, 0);
        assert_eq!(model.pairs[0].geom2, 1);
        assert_eq!(model.pairs[1].geom1, 2);
        assert_eq!(model.pairs[1].geom2, 1);
        assert_eq!(model.foot_pairs, vec![0, 1]);
        Ok(())
    }
}
