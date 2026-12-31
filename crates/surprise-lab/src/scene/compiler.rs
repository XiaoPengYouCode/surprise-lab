//! Multi-entity scene compiler bridging [`InteractiveSceneCfg`] into [`surprise_model::EngineModel`].
//!
//! Appends static collision geoms (body `0`) and dynamic free-body rigid objects (independent
//! kinematic trees with `JointType::Free` and analytical solid-body inertia) so
//! [`surprise_engine::ForestEngine`] simulates multi-entity scenes natively.

use crate::Result;
use crate::scene::{InteractiveSceneCfg, RigidObjectShape, SCENE_GROUP_ROBOT, SCENE_GROUP_STATIC};
use surprise_model::{Body, ContactPair, Dof, EngineModel, Geom, GeomType, Joint, JointType};

fn normalize_quat_f64(q: [f32; 4]) -> [f64; 4] {
    let q = [
        f64::from(q[0]),
        f64::from(q[1]),
        f64::from(q[2]),
        f64::from(q[3]),
    ];
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if n2 > 1e-12 {
        let inv = n2.sqrt().recip();
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

fn shape_geom_and_inertia(
    shape: RigidObjectShape,
    mass: f64,
) -> (GeomType, [f64; 3], f64, [f64; 3]) {
    match shape {
        RigidObjectShape::Box { half_extents } => {
            let hx = f64::from(half_extents[0]);
            let hy = f64::from(half_extents[1]);
            let hz = f64::from(half_extents[2]);
            let rbound = (hx * hx + hy * hy + hz * hz).sqrt();
            // Solid box with side lengths (2*hx, 2*hy, 2*hz): I_x = m/12 * (4*hy^2 + 4*hz^2) = m/3 * (hy^2 + hz^2).
            let ixx = (mass / 3.0) * (hy * hy + hz * hz);
            let iyy = (mass / 3.0) * (hx * hx + hz * hz);
            let izz = (mass / 3.0) * (hx * hx + hy * hy);
            (GeomType::Box, [hx, hy, hz], rbound, [ixx, iyy, izz])
        }
        RigidObjectShape::Sphere { radius } => {
            let r = f64::from(radius);
            let i = 0.4 * mass * r * r;
            (GeomType::Sphere, [r, 0.0, 0.0], r, [i, i, i])
        }
        RigidObjectShape::Cylinder {
            radius,
            half_height,
        } => {
            let r = f64::from(radius);
            let hh = f64::from(half_height);
            let rbound = (r * r + hh * hh).sqrt();
            // Solid cylinder of radius r and height h = 2*hh: I_xy = m/12*(3r^2 + 4hh^2), I_z = 0.5*m*r^2.
            let ixy = (mass / 12.0) * (3.0 * r * r + 4.0 * hh * hh);
            let izz = 0.5 * mass * r * r;
            (GeomType::Cylinder, [r, hh, 0.0], rbound, [ixy, ixy, izz])
        }
    }
}

fn default_contact_pair(name: String, geom1: usize, geom2: usize) -> ContactPair {
    ContactPair {
        name,
        geom1,
        geom2,
        dim: 3,
        friction: [0.8, 0.8, 0.005, 0.0001, 0.0001],
        solref: [0.02, 1.0],
        solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
        margin: 0.0,
        gap: 0.0,
    }
}

/// Injects all static and dynamic [`crate::scene::RigidObjectCfg`] entities declared in `scene_cfg`
/// into `model` so [`surprise_engine::ForestEngine`] simulates multi-entity contacts natively.
///
/// Static objects are attached to world body `0`. Dynamic objects are appended as independent
/// free-joint trees (`JointType::Free`, 7 `qpos` + 6 `qvel` DOFs each) in `scene_cfg.rigid_objects`
/// order, matching [`crate::scene::InteractiveScene`]'s [`crate::scene::EntitySlice`] layout.
pub fn inject_scene_entities(
    model: &mut EngineModel,
    scene_cfg: &InteractiveSceneCfg,
) -> Result<()> {
    scene_cfg.validate()?;
    if scene_cfg.rigid_objects.is_empty() {
        return Ok(());
    }

    let existing_world_geoms: Vec<usize> = model
        .geoms
        .iter()
        .enumerate()
        .filter_map(|(idx, g)| (g.body == 0 && !g.is_visual()).then_some(idx))
        .collect();
    let existing_robot_geoms: Vec<usize> = model
        .geoms
        .iter()
        .enumerate()
        .filter_map(|(idx, g)| (g.body > 0 && !g.is_visual()).then_some(idx))
        .collect();

    let mut injected_static_geoms = Vec::new();
    let mut injected_dynamic_geoms = Vec::new();

    for obj in &scene_cfg.rigid_objects {
        let pos = [
            f64::from(obj.init_pos[0]),
            f64::from(obj.init_pos[1]),
            f64::from(obj.init_pos[2]),
        ];
        let quat = normalize_quat_f64(obj.init_quat);
        let mass = f64::from(obj.mass.max(1e-6));
        let (kind, size, rbound, inertia) = shape_geom_and_inertia(obj.shape, mass);

        if obj.is_static {
            let geom_idx = model.geoms.len();
            model.geoms.push(Geom {
                name: obj.name.clone(),
                kind,
                body: 0,
                size,
                pos,
                quat,
                rbound,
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
                group: SCENE_GROUP_STATIC,
                dataid: -1,
            });
            for &rg in &existing_robot_geoms {
                model.pairs.push(default_contact_pair(
                    format!("{}_robot_{rg}", obj.name),
                    geom_idx,
                    rg,
                ));
            }
            for &dg in &injected_dynamic_geoms {
                model.pairs.push(default_contact_pair(
                    format!("{}_dyn_{dg}", obj.name),
                    geom_idx,
                    dg,
                ));
            }
            injected_static_geoms.push(geom_idx);
        } else {
            let body_idx = model.bodies.len();
            let jnt_idx = model.joints.len();
            let dof_idx = model.dofs.len();
            let qpos_idx = model.init_qpos.len();
            let geom_idx = model.geoms.len();

            model.bodies.push(Body {
                name: obj.name.clone(),
                parent: 0,
                pos: [0.0; 3],
                quat: [1.0, 0.0, 0.0, 0.0],
                ipos: [0.0; 3],
                iquat: [1.0, 0.0, 0.0, 0.0],
                mass,
                inertia,
                gravcomp: 0.0,
                jntnum: 1,
                jntadr: jnt_idx,
                dofnum: 6,
                dofadr: dof_idx,
                geomnum: 1,
                geomadr: geom_idx,
                rootid: body_idx,
                weldid: body_idx,
            });
            model.joints.push(Joint {
                name: format!("{}_free", obj.name),
                kind: JointType::Free,
                body: body_idx,
                qposadr: qpos_idx,
                dofadr: dof_idx,
                axis: [0.0, 0.0, 1.0],
                pos: [0.0; 3],
                range: [0.0, 0.0],
                limited: false,
                solref: [0.02, 1.0],
                solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
                margin: 0.0,
                stiffness: 0.0,
                actfrcrange: [0.0, 0.0],
                actfrclimited: false,
            });
            let inv_m = 1.0 / mass;
            for k in 0..6 {
                let parent = if k == 0 { usize::MAX } else { dof_idx + k - 1 };
                let diag_inv = if k < 3 {
                    inv_m
                } else {
                    1.0 / inertia[k - 3].max(1e-6)
                };
                model.dofs.push(Dof {
                    body: body_idx,
                    joint: jnt_idx,
                    parent,
                    armature: 0.0,
                    damping: 0.0,
                    frictionloss: 0.0,
                    solref: [0.02, 1.0],
                    solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
                    invweight0: [diag_inv, diag_inv],
                    m0: if k < 3 { mass } else { inertia[k - 3] },
                });
            }
            model.geoms.push(Geom {
                name: obj.name.clone(),
                kind,
                body: body_idx,
                size,
                pos: [0.0; 3],
                quat: [1.0, 0.0, 0.0, 0.0],
                rbound,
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
                group: SCENE_GROUP_ROBOT,
                dataid: -1,
            });
            model
                .init_qpos
                .extend_from_slice(&[pos[0], pos[1], pos[2], quat[0], quat[1], quat[2], quat[3]]);

            // Contact pairs: dynamic object vs terrain/floor, static objects, robot geoms, and other dynamic objects.
            for &wg in &existing_world_geoms {
                model.pairs.push(default_contact_pair(
                    format!("{}_world_{wg}", obj.name),
                    wg,
                    geom_idx,
                ));
            }
            for &sg in &injected_static_geoms {
                model.pairs.push(default_contact_pair(
                    format!("{}_static_{sg}", obj.name),
                    sg,
                    geom_idx,
                ));
            }
            for &rg in &existing_robot_geoms {
                model.pairs.push(default_contact_pair(
                    format!("{}_robot_{rg}", obj.name),
                    rg,
                    geom_idx,
                ));
            }
            for &dg in &injected_dynamic_geoms {
                model.pairs.push(default_contact_pair(
                    format!("{}_dyn_{dg}", obj.name),
                    dg,
                    geom_idx,
                ));
            }
            injected_dynamic_geoms.push(geom_idx);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::RigidObjectCfg;
    use surprise_engine::layout::Layout;
    use surprise_model::Options;

    fn minimal_robot_engine_model() -> EngineModel {
        let world_body = Body {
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
        };
        let robot_body = Body {
            name: "pelvis".into(),
            parent: 0,
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            ipos: [0.0; 3],
            iquat: [1.0, 0.0, 0.0, 0.0],
            mass: 5.0,
            inertia: [0.1, 0.1, 0.1],
            gravcomp: 0.0,
            jntnum: 1,
            jntadr: 0,
            dofnum: 6,
            dofadr: 0,
            geomnum: 1,
            geomadr: 1,
            rootid: 1,
            weldid: 1,
        };
        let free_jnt = Joint {
            name: "root_free".into(),
            kind: JointType::Free,
            body: 1,
            qposadr: 0,
            dofadr: 0,
            axis: [0.0, 0.0, 1.0],
            pos: [0.0; 3],
            range: [0.0, 0.0],
            limited: false,
            solref: [0.02, 1.0],
            solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
            margin: 0.0,
            stiffness: 0.0,
            actfrcrange: [0.0, 0.0],
            actfrclimited: false,
        };
        let dofs = (0..6)
            .map(|k| Dof {
                body: 1,
                joint: 0,
                parent: if k == 0 { usize::MAX } else { k - 1 },
                armature: 0.0,
                damping: 0.0,
                frictionloss: 0.0,
                solref: [0.02, 1.0],
                solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
                invweight0: [0.2, 0.2],
                m0: 5.0,
            })
            .collect();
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
        let pelvis_geom = Geom {
            name: "pelvis_sphere".into(),
            kind: GeomType::Sphere,
            body: 1,
            size: [0.1, 0.0, 0.0],
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            rbound: 0.1,
            ..floor.clone()
        };
        EngineModel {
            robot: "minimal".into(),
            source: "test".into(),
            bodies: vec![world_body, robot_body],
            joints: vec![free_jnt],
            dofs,
            geoms: vec![floor, pelvis_geom],
            pairs: Vec::new(),
            actuators: Vec::new(),
            options: Options {
                timestep: 0.005,
                gravity: [0.0, 0.0, -9.81],
                impratio: 1.0,
                cone: 0,
                solver: 2,
                integrator: 0,
                iterations: 50,
                ls_iterations: 20,
                ccd_iterations: 35,
                tolerance: 1e-8,
                ls_tolerance: 1e-2,
                disableflags: 0,
                enableflags: 0,
                noslip_iterations: 0,
                noslip_tolerance: 1e-6,
            },
            init_qpos: vec![0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0],
            foot_pairs: Vec::new(),
            foot_geoms: Vec::new(),
            com_body: "pelvis".into(),
            substeps_per_control_step: 4,
            mujoco_version: "3.0".into(),
            meshes: Vec::new(),
            hfields: Vec::new(),
            box_terrains: Vec::new(),
            equalities: Vec::new(),
            tendons: Vec::new(),
            cameras: Vec::new(),
        }
    }

    #[test]
    fn inject_scene_entities_compiles_multi_tree_engine_model_for_forest() -> Result<()> {
        let mut model = minimal_robot_engine_model();
        let mut scene_cfg = InteractiveSceneCfg::single_robot();
        scene_cfg.upsert_rigid_object(RigidObjectCfg {
            name: "table".into(),
            shape: RigidObjectShape::Box {
                half_extents: [0.5, 0.5, 0.4],
            },
            init_pos: [1.0, 0.0, 0.4],
            init_quat: [1.0, 0.0, 0.0, 0.0],
            is_static: true,
            mass: 0.0,
        });
        scene_cfg.upsert_rigid_object(RigidObjectCfg {
            name: "ball".into(),
            shape: RigidObjectShape::Sphere { radius: 0.08 },
            init_pos: [1.0, 0.0, 0.9],
            init_quat: [1.0, 0.0, 0.0, 0.0],
            is_static: false,
            mass: 0.5,
        });

        inject_scene_entities(&mut model, &scene_cfg)?;
        assert_eq!(model.nbody(), 3); // world + pelvis + ball
        assert_eq!(model.nq(), 14); // 7 + 7
        assert_eq!(model.nv(), 12); // 6 + 6
        assert_eq!(model.geoms.len(), 4); // floor + pelvis + table + ball
        assert!(!model.pairs.is_empty());

        // Layout::from_model + ForestEngine::from_model + actual physics step on Metal!
        let layout = Layout::from_model(&model, "pelvis")?;
        assert_eq!(layout.nq, 14);
        assert_eq!(layout.nv, 12);

        if let Ok(device) = surprise_engine::ForestEngine::default_device() {
            let engine = surprise_engine::ForestEngine::from_model(&device, &model, &layout)?;
            let q0: Vec<f32> = model.init_qpos.iter().map(|&v| v as f32).collect();
            let qpos = burn::tensor::Tensor::<2>::from_data(
                burn::tensor::TensorData::new(q0, [1, 14]),
                &device,
            );
            let qvel = burn::tensor::Tensor::<2>::zeros([1, 12], &device);
            let warm = burn::tensor::Tensor::<2>::zeros([1, 12], &device);
            let ctrl = burn::tensor::Tensor::<2>::zeros([1, 0], &device);
            let state = surprise_engine::State { qpos, qvel, warm };
            let domain = surprise_engine::Domain {
                friction: burn::tensor::Tensor::<1>::ones([1], &device),
                com: burn::tensor::Tensor::<2>::zeros([1, 3], &device),
            };
            let (step_res, _tape) = engine.step_with_dr(&state, &ctrl, &domain, None)?;
            let next_q: Vec<f32> = step_res
                .state
                .qpos
                .try_into_data()?
                .try_into_vec_as::<f32>()?;
            // Both pelvis (z=0.8) and dynamic ball (z=0.9) should fall slightly under gravity.
            assert!(
                next_q[2] < 0.8 && next_q[2].is_finite(),
                "pelvis z={}",
                next_q[2]
            );
            assert!(
                next_q[9] < 0.9 && next_q[9].is_finite(),
                "ball z={}",
                next_q[9]
            );
        }
        Ok(())
    }
}
