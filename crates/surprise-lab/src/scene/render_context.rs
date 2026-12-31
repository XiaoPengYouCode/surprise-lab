//! Scene-level raycast / depth [`RenderContext`] builder.
//!
//! Converts procedural [`GeneratedTerrain`] and static [`RigidObjectCfg`] scene entities into a
//! shared [`surprise_engine::RenderContext`] consumed by ray-based sensors.

use crate::scene::{RigidObjectCfg, RigidObjectShape};
use crate::terrains::{GeneratedTerrain, TerrainBox, TerrainGeometry};
use crate::{Error, Result};
use burn::tensor::Device;
use surprise_engine::{RayGeom, RenderContext, RenderContextCfg};
use surprise_model::{GeomType, HFieldData, MeshData};

/// `RayGeom::group` for procedural terrain and ground planes.
pub const SCENE_GROUP_TERRAIN: i32 = 0;
/// `RayGeom::group` for static scene rigid objects.
pub const SCENE_GROUP_STATIC: i32 = 1;
/// `RayGeom::group` for dynamic articulated robot links and meshes.
pub const SCENE_GROUP_ROBOT: i32 = 2;

fn push_boxes_mesh_geom(
    boxes: &[TerrainBox],
    meshes: &mut Vec<MeshData>,
    geoms: &mut Vec<RayGeom>,
) -> Result<()> {
    if boxes.is_empty() {
        return Ok(());
    }
    let mut vert = Vec::with_capacity(boxes.len() * 8);
    let mut face = Vec::with_capacity(boxes.len() * 12);
    for b in boxes {
        let [x0, y0, z0, x1, y1, z1] = b.to_aabb();
        let base = vert.len();
        vert.extend_from_slice(&[
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ]);
        face.extend_from_slice(&[
            [base + 4, base + 5, base + 6],
            [base + 4, base + 6, base + 7],
            [base, base + 3, base + 2],
            [base, base + 2, base + 1],
            [base, base + 1, base + 5],
            [base, base + 5, base + 4],
            [base + 3, base + 7, base + 6],
            [base + 3, base + 6, base + 2],
            [base, base + 4, base + 7],
            [base, base + 7, base + 3],
            [base + 1, base + 2, base + 6],
            [base + 1, base + 6, base + 5],
        ]);
    }
    let mesh_id = i32::try_from(meshes.len())?;
    meshes.push(MeshData {
        name: "terrain_boxes".into(),
        vert,
        face,
    });
    geoms.push(RayGeom {
        kind: GeomType::Mesh,
        body: 0,
        pos: [0.0; 3],
        quat: [1.0, 0.0, 0.0, 0.0],
        size: [1.0; 3],
        rbound: 0.0,
        group: SCENE_GROUP_TERRAIN,
        dataid: mesh_id,
    });
    Ok(())
}

/// Compiles scene terrain and static rigid objects into a batched [`RenderContext`].
pub fn build_scene_render_context(
    terrain: Option<&GeneratedTerrain>,
    rigid_objects: &[RigidObjectCfg],
    extra_geoms: &[RayGeom],
    device: &Device,
) -> Result<RenderContext> {
    build_scene_render_context_with_robot(terrain, rigid_objects, &[], &[], extra_geoms, device)
}

/// Compiles scene terrain, static rigid objects, and dynamic robot/rigid-object geoms/meshes into
/// a batched [`RenderContext`].
pub fn build_scene_render_context_with_robot(
    terrain: Option<&GeneratedTerrain>,
    rigid_objects: &[RigidObjectCfg],
    robot_geoms: &[RayGeom],
    robot_meshes: &[MeshData],
    extra_geoms: &[RayGeom],
    device: &Device,
) -> Result<RenderContext> {
    let base_dev = device.clone().without_autodiff();
    let mut geoms =
        Vec::with_capacity(2 + rigid_objects.len() + robot_geoms.len() + extra_geoms.len());
    let mut meshes = Vec::with_capacity(1 + robot_meshes.len());
    let mut hfields = Vec::new();
    match terrain {
        Some(t) => match &t.geometry {
            TerrainGeometry::HeightField {
                nrow,
                ncol,
                size,
                pos,
                data,
            } => {
                let hf_id = i32::try_from(hfields.len())?;
                hfields.push(HFieldData {
                    name: "terrain".into(),
                    nrow: *nrow,
                    ncol: *ncol,
                    size: *size,
                    data: data.iter().map(|&v| f64::from(v)).collect(),
                });
                geoms.push(RayGeom {
                    kind: GeomType::Hfield,
                    body: 0,
                    pos: [pos[0] as f32, pos[1] as f32, pos[2] as f32],
                    quat: [1.0, 0.0, 0.0, 0.0],
                    size: [size[0] as f32, size[1] as f32, size[2] as f32],
                    rbound: 0.0,
                    group: SCENE_GROUP_TERRAIN,
                    dataid: hf_id,
                });
            }
            TerrainGeometry::Boxes { boxes, min_z, .. } => {
                push_boxes_mesh_geom(boxes, &mut meshes, &mut geoms)?;
                geoms.push(RayGeom {
                    kind: GeomType::Plane,
                    body: 0,
                    pos: [0.0, 0.0, (*min_z - 0.5) as f32],
                    quat: [1.0, 0.0, 0.0, 0.0],
                    size: [0.0, 0.0, 1.0],
                    rbound: 0.0,
                    group: SCENE_GROUP_TERRAIN,
                    dataid: -1,
                });
            }
            TerrainGeometry::Hybrid { hfield, boxes } => {
                let hf_id = i32::try_from(hfields.len())?;
                hfields.push(HFieldData {
                    name: "terrain".into(),
                    nrow: hfield.nrow,
                    ncol: hfield.ncol,
                    size: hfield.size,
                    data: hfield.data.iter().map(|&v| f64::from(v)).collect(),
                });
                geoms.push(RayGeom {
                    kind: GeomType::Hfield,
                    body: 0,
                    pos: [
                        hfield.pos[0] as f32,
                        hfield.pos[1] as f32,
                        hfield.pos[2] as f32,
                    ],
                    quat: [1.0, 0.0, 0.0, 0.0],
                    size: [
                        hfield.size[0] as f32,
                        hfield.size[1] as f32,
                        hfield.size[2] as f32,
                    ],
                    rbound: 0.0,
                    group: SCENE_GROUP_TERRAIN,
                    dataid: hf_id,
                });
                push_boxes_mesh_geom(&boxes.boxes, &mut meshes, &mut geoms)?;
            }
        },
        None => {
            geoms.push(RayGeom {
                kind: GeomType::Plane,
                body: 0,
                pos: [0.0, 0.0, 0.0],
                quat: [1.0, 0.0, 0.0, 0.0],
                size: [0.0, 0.0, 0.0],
                rbound: 0.0,
                group: SCENE_GROUP_TERRAIN,
                dataid: -1,
            });
        }
    }
    for obj in rigid_objects {
        if !obj.is_static {
            continue;
        }
        let (kind, size) = match obj.shape {
            RigidObjectShape::Box { half_extents } => (GeomType::Box, half_extents),
            RigidObjectShape::Sphere { radius } => (GeomType::Sphere, [radius, 0.0, 0.0]),
            RigidObjectShape::Cylinder {
                radius,
                half_height,
            } => (GeomType::Cylinder, [radius, half_height, 0.0]),
        };
        geoms.push(RayGeom {
            kind,
            body: 0,
            pos: obj.init_pos,
            quat: obj.init_quat,
            size,
            rbound: 0.0,
            group: SCENE_GROUP_STATIC,
            dataid: -1,
        });
    }
    if !robot_geoms.is_empty() {
        let mesh_offset = i32::try_from(meshes.len())?;
        meshes.extend_from_slice(robot_meshes);
        for g in robot_geoms {
            let mut remapped = g.clone();
            remapped.group = SCENE_GROUP_ROBOT;
            if remapped.kind == GeomType::Mesh && remapped.dataid >= 0 {
                remapped.dataid = remapped
                    .dataid
                    .checked_add(mesh_offset)
                    .ok_or_else(|| Error::Invalid("robot mesh dataid overflow".into()))?;
            }
            geoms.push(remapped);
        }
    }
    geoms.extend_from_slice(extra_geoms);
    RenderContext::from_parts(
        geoms,
        meshes,
        hfields,
        Vec::new(),
        RenderContextCfg::default(),
        &base_dev,
    )
    .map_err(|err| Error::Backend(Box::new(err)))
}
