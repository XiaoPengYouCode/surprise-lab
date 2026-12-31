//! Host-side packing of [`EngineModel`] + [`Layout`] into flat GPU model buffers.

use crate::layout::{Layout, deduce_feature_flags};
use crate::model_init::{compute_body_invweight0, eval_kbimp};
use cubecl::prelude::*;
use cubecl::server::Handle;
use surprise_model::{EngineModel, EqualityType, GeomType, JointType, TendonType};

use super::dims::{
    ForestDims, GEOM_BOX, GEOM_BOX_TERRAIN, GEOM_CAPSULE, GEOM_CYLINDER, GEOM_ELLIPSOID,
    GEOM_HFIELD, GEOM_MESH, GEOM_PLANE, GEOM_SPHERE, JTYPE_FREE, NONE_U32, geom_kind_tag,
};

/// Packed device model buffers for `ForestEngine`.
pub(crate) struct PackedForestModel {
    pub dims: ForestDims,
    pub model_u32: Handle,
    pub model_f32: Handle,
}

impl PackedForestModel {
    pub(crate) fn upload(client: &Client, model: &EngineModel, layout: &Layout) -> Self {
        let nb = model.nbody();
        let nq = model.nq();
        let nv = model.nv();
        let nu = model.nu();
        let ngeom = model.geoms.len();
        let npair = model.pairs.len();
        let flags = deduce_feature_flags(model);
        let has_slide = model
            .joints
            .iter()
            .any(|j| matches!(j.kind, JointType::Slide));
        let has_ball = flags.has_ball;
        let mut has_plane_sphere = false;
        let mut has_plane_capsule = false;
        let mut has_plane_box = false;
        let mut has_plane_cylinder = false;
        let mut has_sphere_sphere = false;
        let mut has_sphere_capsule = false;
        let mut has_capsule_capsule = false;
        let mut has_sphere_box = false;
        let mut has_sphere_cylinder = false;
        for pair in &model.pairs {
            let k1 = geom_kind_tag(model.geoms[pair.geom1].kind);
            let k2 = geom_kind_tag(model.geoms[pair.geom2].kind);
            let (a, b) = if k1 <= k2 { (k1, k2) } else { (k2, k1) };
            match (a, b) {
                (GEOM_PLANE, GEOM_SPHERE) => has_plane_sphere = true,
                (GEOM_PLANE, GEOM_CAPSULE) => has_plane_capsule = true,
                (GEOM_PLANE, GEOM_BOX) => has_plane_box = true,
                (GEOM_PLANE, GEOM_CYLINDER) => has_plane_cylinder = true,
                (GEOM_SPHERE, GEOM_SPHERE) => has_sphere_sphere = true,
                (GEOM_SPHERE, GEOM_CAPSULE) => has_sphere_capsule = true,
                (GEOM_CAPSULE, GEOM_CAPSULE | GEOM_CYLINDER) => has_capsule_capsule = true,
                (GEOM_SPHERE, GEOM_BOX) => has_sphere_box = true,
                (GEOM_SPHERE, GEOM_CYLINDER) => has_sphere_cylinder = true,
                _ => {}
            }
        }
        let has_ellipsoid = flags.has_plane_ellipsoid || flags.has_ellipsoid_pair;
        let has_mesh = flags.has_plane_mesh || flags.has_convex_pair;
        let has_hfield = flags.has_hfield;
        let has_box_terrain = flags.has_box_terrain;
        let has_elliptic_cone = flags.has_elliptic_cone;
        let has_noslip = flags.has_noslip;
        let has_equality = flags.has_equality;
        let has_tendon = flags.has_tendon;
        let has_muscle = flags.has_muscle;
        let has_free_root = nb > 1 && layout.jtype[1] == JTYPE_FREE;
        let root_free_qadr = if has_free_root {
            layout.qadr[1] as usize
        } else {
            0
        };
        let neq = model.equalities.len();
        let ntendon = model.tendons.len();
        let noslip_iterations = model.options.noslip_iterations.max(0) as usize;

        let max_con = (npair * 2).clamp(16, 64);
        let max_rows = max_con * 4 + nv + neq * 6 + ntendon * 2;
        let max_ec = if has_elliptic_cone { max_con } else { 0 };

        // Pack `model_u32`.
        let mut u = Vec::new();
        let u_parent = u.len();
        u.extend(layout.topology.parents().iter().map(|&x| x as u32));
        let u_jtype = u.len();
        u.extend_from_slice(&layout.jtype);
        let u_qadr = u.len();
        u.extend_from_slice(&layout.qadr);
        let u_dadr = u.len();
        u.extend_from_slice(&layout.dadr);
        let u_dof_body = u.len();
        u.extend(model.dofs.iter().map(|d| d.body as u32));
        let u_dof_parent = u.len();
        let dof_parents = layout.dof_parents();
        u.extend(dof_parents.iter().map(|p| p.map_or(NONE_U32, |v| v as u32)));

        // Pack exact tree-Cholesky sparsity pattern (`crate::layout::SparsePattern`).
        let sparse = layout.sparse_pattern();
        let nnz = sparse.nnz();
        let u_sp_row_ptr = u.len();
        u.extend(sparse.row_ptr.iter().map(|&v| v as u32));
        let u_sp_col_ind = u.len();
        u.extend(sparse.col_ind.iter().map(|&v| v as u32));
        let mut desc_ptr = Vec::with_capacity(nv + 1);
        let mut desc_ind = Vec::new();
        let mut desc_csr = Vec::new();
        desc_ptr.push(0u32);
        for (j, descs) in sparse.descendants.iter().enumerate() {
            for &i in descs {
                if let Some(csr_idx) = sparse.index_of(i, j) {
                    desc_ind.push(i as u32);
                    desc_csr.push(csr_idx as u32);
                }
            }
            desc_ptr.push(desc_ind.len() as u32);
        }
        let ndesc = desc_ind.len();
        if desc_ind.is_empty() {
            desc_ind.push(0);
            desc_csr.push(0);
        }
        let u_sp_desc_ptr = u.len();
        u.extend_from_slice(&desc_ptr);
        let u_sp_desc_ind = u.len();
        u.extend_from_slice(&desc_ind);
        let u_sp_desc_csr = u.len();
        u.extend_from_slice(&desc_csr);

        // Symmetric CSR index table for `nv <= 64` 32-lane register-resident sparse Cholesky solve:
        // lower `(i, j)` (`i > j`) and upper `(j, i)` (`j < i`) both store `csr_idx(i, j)` so both
        // `L^T y = rhs` and `L x = z` perform O(1) coalesced lane reads with zero Shared writes.
        let u_sp_csr_map = u.len();
        if nv <= 64 {
            let mut sp_map = vec![NONE_U32; nv * nv];
            for i in 0..nv {
                let rs = sparse.row_ptr[i];
                let re = sparse.row_ptr[i + 1];
                for p in rs..re {
                    let j = sparse.col_ind[p];
                    sp_map[i * nv + j] = p as u32;
                    sp_map[j * nv + i] = p as u32;
                }
            }
            u.extend_from_slice(&sp_map);
        } else {
            u.push(NONE_U32);
        }

        // Pack body depth levels and child adjacency for lock-free 32-lane tree sweeps.
        let depths = layout.topology.depths();
        let max_depth = depths.iter().copied().max().unwrap_or(0);
        let mut level_buckets: Vec<Vec<u32>> = vec![Vec::new(); max_depth + 1];
        for (b, &dep) in depths.iter().enumerate() {
            level_buckets[dep].push(b as u32);
        }
        let mut level_ptr = Vec::with_capacity(max_depth + 2);
        let mut level_bodies = Vec::with_capacity(nb);
        level_ptr.push(0u32);
        for bucket in &level_buckets {
            level_bodies.extend_from_slice(bucket);
            level_ptr.push(level_bodies.len() as u32);
        }
        let u_level_ptr = u.len();
        u.extend_from_slice(&level_ptr);
        let u_level_bodies = u.len();
        u.extend_from_slice(&level_bodies);

        let parents = layout.topology.parents();
        let mut child_buckets: Vec<Vec<u32>> = vec![Vec::new(); nb];
        for b in 1..nb {
            child_buckets[parents[b]].push(b as u32);
        }
        let mut child_ptr = Vec::with_capacity(nb + 1);
        let mut child_ids = Vec::with_capacity(nb);
        child_ptr.push(0u32);
        for bucket in &child_buckets {
            child_ids.extend_from_slice(bucket);
            child_ptr.push(child_ids.len() as u32);
        }
        if child_ids.is_empty() {
            child_ids.push(0);
        }
        let u_child_ptr = u.len();
        u.extend_from_slice(&child_ptr);
        let u_child_ids = u.len();
        u.extend_from_slice(&child_ids);

        // Pack DOF depth levels (`depth = row_len - 1`) for parallel tree-sparse L^T D L solves.
        let mut dof_depths = Vec::with_capacity(nv);
        for i in 0..nv {
            let row_len = sparse.row_ptr[i + 1] - sparse.row_ptr[i];
            dof_depths.push(row_len.saturating_sub(1));
        }
        let max_dof_depth = dof_depths.iter().copied().max().unwrap_or(0);
        let mut dof_buckets: Vec<Vec<u32>> = vec![Vec::new(); max_dof_depth + 1];
        for (i, &dep) in dof_depths.iter().enumerate() {
            dof_buckets[dep].push(i as u32);
        }
        let mut dof_lvl_ptr = Vec::with_capacity(max_dof_depth + 2);
        let mut dof_lvl_ids = Vec::with_capacity(nv);
        dof_lvl_ptr.push(0u32);
        for bucket in &dof_buckets {
            dof_lvl_ids.extend_from_slice(bucket);
            dof_lvl_ptr.push(dof_lvl_ids.len() as u32);
        }
        if dof_lvl_ids.is_empty() {
            dof_lvl_ids.push(0);
        }
        let u_dof_lvl_ptr = u.len();
        u.extend_from_slice(&dof_lvl_ptr);
        let u_dof_lvl_ids = u.len();
        u.extend_from_slice(&dof_lvl_ids);

        let mut jnt_limited = vec![0u32; nv];
        let mut jnt_range = vec![0.0f32; nv * 2];
        let mut jnt_solref = vec![0.02f32; nv * 2];
        let mut jnt_solimp = vec![0.0f32; nv * 5];
        let mut jnt_margin = vec![0.0f32; nv];
        for j in &model.joints {
            if matches!(j.kind, JointType::Hinge | JointType::Slide) && j.dofadr < nv {
                let d = j.dofadr;
                jnt_limited[d] = u32::from(j.limited);
                jnt_range[d * 2] = j.range[0] as f32;
                jnt_range[d * 2 + 1] = j.range[1] as f32;
                jnt_solref[d * 2] = j.solref[0] as f32;
                jnt_solref[d * 2 + 1] = j.solref[1] as f32;
                for k in 0..5 {
                    jnt_solimp[d * 5 + k] = j.solimp[k] as f32;
                }
                jnt_margin[d] = j.margin as f32;
            }
        }
        let u_jnt_limited = u.len();
        u.extend_from_slice(&jnt_limited);

        let mut act_idx = vec![NONE_U32; nv];
        let mut act_qadr = vec![0u32; nv];
        let mut act_flags = vec![0u32; nv];
        let mut act_kp = vec![0.0f32; nv];
        let mut act_kq = vec![0.0f32; nv];
        let mut act_kv = vec![0.0f32; nv];
        let mut act_gear = vec![1.0f32; nv];
        let mut act_ctrlr = vec![-1e30f32; nv * 2];
        for d in 0..nv {
            act_ctrlr[d * 2 + 1] = 1e30;
        }
        let mut act_afrc = vec![1e30f32; nv * 2];
        for d in 0..nv {
            act_afrc[d * 2] = -1e30;
        }
        let mut act_frclim = vec![1e30f32; nv * 2];
        for d in 0..nv {
            act_frclim[d * 2] = -1e30;
        }
        let mut xact_meta: Vec<u32> = Vec::new();
        let mut xact_prm: Vec<f32> = Vec::new();
        for (a, act) in model.actuators.iter().enumerate() {
            let is_extra = act.trntype == 3 || act.gaintype == 2 || act.biastype == 2;
            if is_extra {
                let target_id = if act.trntype == 3 {
                    act.tendon_target.map_or(NONE_U32, |v| v as u32)
                } else {
                    act.target.map_or(NONE_U32, |v| {
                        let j = &model.joints[v];
                        ((j.qposadr as u32) << 16) | (j.dofadr as u32)
                    })
                };
                let mut aflags = 0u32;
                if act.ctrllimited {
                    aflags |= 1;
                }
                if act.forcelimited {
                    aflags |= 2;
                }
                xact_meta.push(a as u32);
                xact_meta.push(act.trntype as u32);
                xact_meta.push(target_id);
                xact_meta.push(act.gaintype as u32);
                xact_meta.push(act.biastype as u32);
                xact_meta.push(aflags);
                // 25 floats: [gear, ctrl_lo, ctrl_hi, frc_lo, frc_hi, lr0, lr1, gainprm[0..9], biasprm[0..9]]
                xact_prm.push(act.gear[0] as f32);
                xact_prm.push(act.ctrlrange[0] as f32);
                xact_prm.push(act.ctrlrange[1] as f32);
                xact_prm.push(act.forcerange[0] as f32);
                xact_prm.push(act.forcerange[1] as f32);
                xact_prm.push(act.lengthrange[0] as f32);
                xact_prm.push(act.lengthrange[1] as f32);
                for k in 0..9 {
                    xact_prm.push(act.gainprm.get(k).copied().unwrap_or(0.0) as f32);
                }
                for k in 0..9 {
                    xact_prm.push(act.biasprm.get(k).copied().unwrap_or(0.0) as f32);
                }
                continue;
            }
            let Some(target) = act.target else { continue };
            let j = &model.joints[target];
            let d = j.dofadr;
            if d >= nv {
                continue;
            }
            act_idx[d] = a as u32;
            act_qadr[d] = j.qposadr as u32;
            let mut flags = 0u32;
            if act.ctrllimited {
                flags |= 1;
                act_ctrlr[d * 2] = act.ctrlrange[0] as f32;
                act_ctrlr[d * 2 + 1] = act.ctrlrange[1] as f32;
            }
            if act.forcelimited {
                flags |= 2;
                act_afrc[d * 2] = act.forcerange[0] as f32;
                act_afrc[d * 2 + 1] = act.forcerange[1] as f32;
            }
            if j.actfrclimited {
                flags |= 4;
                act_frclim[d * 2] = j.actfrcrange[0] as f32;
                act_frclim[d * 2 + 1] = j.actfrcrange[1] as f32;
            }
            if act.biastype == 1 {
                flags |= 8;
            }
            act_flags[d] = flags;
            act_kp[d] = act.gainprm.first().copied().unwrap_or(1.0) as f32;
            act_kq[d] = -act.biasprm.get(1).copied().unwrap_or(0.0) as f32;
            act_kv[d] = -act.biasprm.get(2).copied().unwrap_or(0.0) as f32;
            act_gear[d] = act.gear[0] as f32;
        }
        let n_extra_act = xact_meta.len() / 6;

        let u_act_idx = u.len();
        u.extend_from_slice(&act_idx);
        let u_act_qadr = u.len();
        u.extend_from_slice(&act_qadr);
        let u_act_flags = u.len();
        u.extend_from_slice(&act_flags);

        let u_geom_body = u.len();
        u.extend(model.geoms.iter().map(|g| g.body as u32));
        let u_geom_kind = u.len();
        u.extend(model.geoms.iter().map(|g| match g.kind {
            GeomType::Plane => GEOM_PLANE,
            GeomType::Sphere => GEOM_SPHERE,
            GeomType::Capsule => GEOM_CAPSULE,
            GeomType::Box => GEOM_BOX,
            GeomType::Cylinder => GEOM_CYLINDER,
            GeomType::Ellipsoid => GEOM_ELLIPSOID,
            GeomType::Mesh => GEOM_MESH,
            GeomType::Hfield => GEOM_HFIELD,
            GeomType::BoxTerrain => GEOM_BOX_TERRAIN,
            _ => 99,
        }));
        let u_geom_dataid = u.len();
        u.extend(
            model
                .geoms
                .iter()
                .map(|g| u32::try_from(g.dataid).unwrap_or(NONE_U32)),
        );

        // Sort collision pairs by normalized `(min(k1, k2), max(k1, k2))` so each 32-lane
        // narrowphase wave processes homogeneous geometry pairs without SIMD branch divergence.
        let mut sorted_pair_order: Vec<usize> = (0..model.pairs.len()).collect();
        sorted_pair_order.sort_by_key(|&idx| {
            let p = &model.pairs[idx];
            let k1 = model
                .geoms
                .get(p.geom1)
                .map_or(99u32, |g| geom_kind_tag(g.kind));
            let k2 = model
                .geoms
                .get(p.geom2)
                .map_or(99u32, |g| geom_kind_tag(g.kind));
            (k1.min(k2), k1.max(k2), k1, idx)
        });
        let sorted_pairs: Vec<&_> = sorted_pair_order
            .iter()
            .map(|&idx| &model.pairs[idx])
            .collect();

        let u_pair_g1 = u.len();
        u.extend(sorted_pairs.iter().map(|p| p.geom1 as u32));
        let u_pair_g2 = u.len();
        u.extend(sorted_pairs.iter().map(|p| p.geom2 as u32));
        let u_pair_dim = u.len();
        u.extend(sorted_pairs.iter().map(|p| p.dim.max(1) as u32));

        // Pack mesh vertex ranges, hfield descriptors, equalities, tendons, extra actuators.
        let mut mesh_vadr = Vec::with_capacity(model.meshes.len().max(1));
        let mut mesh_vnum = Vec::with_capacity(model.meshes.len().max(1));
        let mut mesh_verts: Vec<f32> = Vec::new();
        for m in &model.meshes {
            mesh_vadr.push((mesh_verts.len() / 3) as u32);
            mesh_vnum.push(m.vert.len() as u32);
            for v in &m.vert {
                mesh_verts.push(v[0] as f32);
                mesh_verts.push(v[1] as f32);
                mesh_verts.push(v[2] as f32);
            }
        }
        if mesh_vadr.is_empty() {
            mesh_vadr.push(0);
            mesh_vnum.push(0);
        }
        if mesh_verts.is_empty() {
            mesh_verts.extend_from_slice(&[0.0; 3]);
        }
        let u_mesh_vadr = u.len();
        u.extend_from_slice(&mesh_vadr);
        let u_mesh_vnum = u.len();
        u.extend_from_slice(&mesh_vnum);

        let mut hf_meta: Vec<u32> = Vec::new();
        let mut hf_size: Vec<f32> = Vec::new();
        let mut hf_data: Vec<f32> = Vec::new();
        for hf in &model.hfields {
            hf_meta.push(hf.nrow as u32);
            hf_meta.push(hf.ncol as u32);
            hf_meta.push(hf_data.len() as u32);
            for &s in &hf.size {
                hf_size.push(s as f32);
            }
            for &v in &hf.data {
                hf_data.push(v as f32);
            }
        }
        if hf_meta.is_empty() {
            hf_meta.extend_from_slice(&[0, 0, 0]);
            hf_size.extend_from_slice(&[1.0; 4]);
            hf_data.push(0.0);
        }
        let u_hf_meta = u.len();
        u.extend_from_slice(&hf_meta);

        let mut bt_meta: Vec<u32> = Vec::new();
        let mut bt_cell_ptr: Vec<u32> = Vec::new();
        let mut bt_cell_boxes: Vec<u32> = Vec::new();
        let mut bt_hdr: Vec<f32> = Vec::new();
        let mut bt_boxes: Vec<f32> = Vec::new();
        for bt in &model.box_terrains {
            let cell_ptr_off = bt_cell_ptr.len() as u32;
            let cell_boxes_off = bt_cell_boxes.len() as u32;
            let boxes_f32_off = bt_boxes.len() as u32;
            bt_meta.extend_from_slice(&[
                bt.nx as u32,
                bt.ny as u32,
                cell_ptr_off,
                cell_boxes_off,
                boxes_f32_off,
                bt.boxes.len() as u32,
            ]);
            bt_cell_ptr.extend_from_slice(&bt.cell_ptr);
            bt_cell_boxes.extend_from_slice(&bt.cell_boxes);
            let inv_cs = if bt.cell_size.is_finite() && bt.cell_size > 1e-6 {
                1.0 / bt.cell_size
            } else {
                2.0
            };
            bt_hdr.extend_from_slice(&[
                bt.origin_xy[0] as f32,
                bt.origin_xy[1] as f32,
                inv_cs as f32,
                bt.base_z as f32,
            ]);
            for b in &bt.boxes {
                for &v in b {
                    bt_boxes.push(v as f32);
                }
            }
        }
        if bt_meta.is_empty() {
            bt_meta.extend_from_slice(&[0; 6]);
            bt_hdr.extend_from_slice(&[0.0, 0.0, 1.0, 0.0]);
        }
        if bt_cell_ptr.is_empty() {
            bt_cell_ptr.extend_from_slice(&[0, 0]);
        }
        if bt_cell_boxes.is_empty() {
            bt_cell_boxes.push(0);
        }
        if bt_boxes.is_empty() {
            bt_boxes.extend_from_slice(&[0.0; 6]);
        }
        let u_bt_meta = u.len();
        u.extend_from_slice(&bt_meta);
        let u_bt_cell_ptr = u.len();
        u.extend_from_slice(&bt_cell_ptr);
        let u_bt_cell_boxes = u.len();
        u.extend_from_slice(&bt_cell_boxes);

        let mut eq_meta: Vec<u32> = Vec::new();
        let mut eq_data: Vec<f32> = Vec::new();
        let mut eq_solref: Vec<f32> = Vec::new();
        let mut eq_solimp: Vec<f32> = Vec::new();
        for eq in &model.equalities {
            let kind_u = match eq.kind {
                EqualityType::Connect => 0u32,
                EqualityType::Weld => 1u32,
                EqualityType::Joint => 2u32,
            };
            let (o1, o2) = match eq.kind {
                EqualityType::Joint => {
                    let p1 = model
                        .joints
                        .get(eq.obj1)
                        .map_or(NONE_U32, |j| ((j.qposadr as u32) << 16) | (j.dofadr as u32));
                    let p2 = if eq.obj2 == usize::MAX {
                        NONE_U32
                    } else {
                        model
                            .joints
                            .get(eq.obj2)
                            .map_or(NONE_U32, |j| ((j.qposadr as u32) << 16) | (j.dofadr as u32))
                    };
                    (p1, p2)
                }
                EqualityType::Connect | EqualityType::Weld => (
                    eq.obj1 as u32,
                    if eq.obj2 == usize::MAX {
                        NONE_U32
                    } else {
                        eq.obj2 as u32
                    },
                ),
            };
            eq_meta.push(kind_u);
            eq_meta.push(u32::from(eq.active));
            eq_meta.push(o1);
            eq_meta.push(o2);
            for &v in &eq.data {
                eq_data.push(v as f32);
            }
            eq_solref.push(eq.solref[0] as f32);
            eq_solref.push(eq.solref[1] as f32);
            for &v in &eq.solimp {
                eq_solimp.push(v as f32);
            }
        }
        if eq_meta.is_empty() {
            eq_meta.extend_from_slice(&[0; 4]);
            eq_data.extend_from_slice(&[0.0; 11]);
            eq_solref.extend_from_slice(&[0.02, 1.0]);
            eq_solimp.extend_from_slice(&[0.9, 0.95, 0.001, 0.5, 2.0]);
        }
        let u_eq_meta = u.len();
        u.extend_from_slice(&eq_meta);

        let mut tendon_meta: Vec<u32> = Vec::new();
        let mut tendon_item_id: Vec<u32> = Vec::new();
        let mut tendon_prm: Vec<f32> = Vec::new();
        let mut tendon_item_f: Vec<f32> = Vec::new();
        for t in &model.tendons {
            let adr = tendon_item_id.len() as u32;
            let (kind_u, num) = match t.kind {
                TendonType::Fixed => {
                    for &(j_idx, coef) in &t.joints {
                        let qadr = model.joints.get(j_idx).map_or(0, |j| j.qposadr);
                        let dadr = model.joints.get(j_idx).map_or(0, |j| j.dofadr);
                        // Pack `(qadr << 16) | dadr` for Fixed tendon items.
                        tendon_item_id.push(((qadr as u32) << 16) | (dadr as u32));
                        tendon_item_f.extend_from_slice(&[coef as f32, 0.0, 0.0]);
                    }
                    (0u32, t.joints.len() as u32)
                }
                TendonType::Spatial => {
                    for &(b_idx, local) in &t.sites {
                        tendon_item_id.push(b_idx as u32);
                        tendon_item_f.extend_from_slice(&[
                            local[0] as f32,
                            local[1] as f32,
                            local[2] as f32,
                        ]);
                    }
                    (1u32, t.sites.len() as u32)
                }
            };
            tendon_meta.extend_from_slice(&[kind_u, adr, num, u32::from(t.limited)]);
            tendon_prm.extend_from_slice(&[
                t.stiffness as f32,
                t.damping as f32,
                t.lengthspring as f32,
                t.range[0] as f32,
                t.range[1] as f32,
                t.margin as f32,
                t.solref_lim[0] as f32,
                t.solref_lim[1] as f32,
                t.solimp_lim[0] as f32,
                t.solimp_lim[1] as f32,
                t.solimp_lim[2] as f32,
                t.solimp_lim[3] as f32,
                t.solimp_lim[4] as f32,
            ]);
        }
        if tendon_meta.is_empty() {
            tendon_meta.extend_from_slice(&[0; 4]);
            tendon_prm.extend_from_slice(&[0.0; 13]);
        }
        if tendon_item_id.is_empty() {
            tendon_item_id.push(0);
            tendon_item_f.extend_from_slice(&[0.0; 3]);
        }
        let u_tendon_meta = u.len();
        u.extend_from_slice(&tendon_meta);
        let u_tendon_item_id = u.len();
        u.extend_from_slice(&tendon_item_id);

        if xact_meta.is_empty() {
            xact_meta.extend_from_slice(&[0; 6]);
            xact_prm.extend_from_slice(&[0.0; 25]);
        }
        let u_xact_meta = u.len();
        u.extend_from_slice(&xact_meta);

        // Pack `model_f32`.
        let body_invw = compute_body_invweight0(model, layout);
        let mut f = Vec::new();
        let f_pos = f.len();
        for b in &model.bodies {
            f.extend(b.pos.iter().map(|&v| v as f32));
        }
        let f_quat = f.len();
        for b in &model.bodies {
            f.extend(b.quat.iter().map(|&v| v as f32));
        }
        let f_axis = f.len();
        for a in &layout.axis {
            f.extend_from_slice(a);
        }
        let mut jpos_buf = vec![0.0f32; nb * 3];
        let mut has_jpos = false;
        for (b, info) in model.bodies.iter().enumerate().skip(1) {
            if let Some(j) = model.joints.get(info.jntadr)
                && matches!(j.kind, JointType::Hinge | JointType::Ball)
            {
                for k in 0..3 {
                    let v = j.pos[k] as f32;
                    jpos_buf[b * 3 + k] = v;
                    if v.abs() > 1e-12 {
                        has_jpos = true;
                    }
                }
            }
        }
        let f_jpos = f.len();
        if has_jpos {
            f.extend_from_slice(&jpos_buf);
        } else {
            f.push(0.0);
        }
        let has_frictionloss = (model.options.disableflags & (1 << 2)) == 0
            && model.dofs.iter().any(|dof| dof.frictionloss > 0.0);
        let f_ipos = f.len();
        for b in &model.bodies {
            f.extend(b.ipos.iter().map(|&v| v as f32));
        }
        let f_iquat = f.len();
        for b in &model.bodies {
            f.extend(b.iquat.iter().map(|&v| v as f32));
        }
        let f_mass = f.len();
        f.extend(model.bodies.iter().map(|b| b.mass as f32));
        let f_inert = f.len();
        for b in &model.bodies {
            f.extend(b.inertia.iter().map(|&v| v as f32));
        }
        let f_gravcomp = f.len();
        f.extend(model.bodies.iter().map(|b| b.gravcomp as f32));
        let f_body_invw = f.len();
        f.extend(body_invw.iter().map(|&v| v as f32));

        let f_armature = f.len();
        f.extend(model.dofs.iter().map(|d| d.armature as f32));
        let f_damping = f.len();
        f.extend(model.dofs.iter().map(|d| d.damping as f32));
        let f_dof_invw = f.len();
        f.extend(model.dofs.iter().map(|d| d.invweight0[0].max(1e-12) as f32));
        let dt_f64 = model.options.timestep;
        let refsafe = (model.options.disableflags & (1 << 11)) == 0;
        let mut floss_buf = Vec::new();
        let mut floss_b_buf = Vec::new();
        let mut floss_dw_buf = Vec::new();
        if has_frictionloss {
            for dof in &model.dofs {
                if dof.frictionloss > 0.0 {
                    let (_, b, imp) = eval_kbimp(dof.solref, dof.solimp, 0.0, dt_f64, refsafe);
                    let iw = dof.invweight0[0].max(1e-12);
                    let r = (iw * (1.0 - imp) / imp).max(1e-15);
                    floss_buf.push(dof.frictionloss as f32);
                    floss_b_buf.push(b as f32);
                    floss_dw_buf.push((1.0 / r) as f32);
                } else {
                    floss_buf.push(0.0);
                    floss_b_buf.push(0.0);
                    floss_dw_buf.push(1.0);
                }
            }
        } else {
            floss_buf.push(0.0);
            floss_b_buf.push(0.0);
            floss_dw_buf.push(1.0);
        }
        let f_floss = f.len();
        f.extend_from_slice(&floss_buf);
        let f_floss_b = f.len();
        f.extend_from_slice(&floss_b_buf);
        let f_floss_dw = f.len();
        f.extend_from_slice(&floss_dw_buf);

        let f_jnt_range = f.len();
        f.extend_from_slice(&jnt_range);
        let f_jnt_solref = f.len();
        f.extend_from_slice(&jnt_solref);
        let f_jnt_solimp = f.len();
        f.extend_from_slice(&jnt_solimp);
        let f_jnt_margin = f.len();
        f.extend_from_slice(&jnt_margin);

        let f_act_kp = f.len();
        f.extend_from_slice(&act_kp);
        let f_act_kq = f.len();
        f.extend_from_slice(&act_kq);
        let f_act_kv = f.len();
        f.extend_from_slice(&act_kv);
        let f_act_gear = f.len();
        f.extend_from_slice(&act_gear);
        let f_act_ctrlr = f.len();
        f.extend_from_slice(&act_ctrlr);
        let f_act_afrc = f.len();
        f.extend_from_slice(&act_afrc);
        let f_act_frclim = f.len();
        f.extend_from_slice(&act_frclim);

        let f_geom_pos = f.len();
        for g in &model.geoms {
            f.extend(g.pos.iter().map(|&v| v as f32));
        }
        let f_geom_quat = f.len();
        for g in &model.geoms {
            f.extend(g.quat.iter().map(|&v| v as f32));
        }
        let f_geom_size = f.len();
        for g in &model.geoms {
            f.extend(g.size.iter().map(|&v| v as f32));
        }
        let f_geom_rbound = f.len();
        for g in &model.geoms {
            let rb = if g.rbound.is_finite() && g.rbound > 0.0 {
                g.rbound
            } else {
                match g.kind {
                    GeomType::Plane => 0.0,
                    GeomType::Sphere => g.size[0],
                    GeomType::Capsule => g.size[0] + g.size[1],
                    GeomType::Ellipsoid => g.size[0].max(g.size[1]).max(g.size[2]),
                    GeomType::Cylinder => (g.size[0] * g.size[0] + g.size[1] * g.size[1]).sqrt(),
                    GeomType::Box => {
                        (g.size[0] * g.size[0] + g.size[1] * g.size[1] + g.size[2] * g.size[2])
                            .sqrt()
                    }
                    _ => 1e6,
                }
            };
            f.push(rb as f32);
        }

        let f_pair_fric = f.len();
        for p in &sorted_pairs {
            f.push(p.friction[0] as f32);
            f.push(p.friction[1] as f32);
        }
        let f_pair_solref = f.len();
        for p in &sorted_pairs {
            f.push(p.solref[0] as f32);
            f.push(p.solref[1] as f32);
        }
        let f_pair_solimp = f.len();
        for p in &sorted_pairs {
            for &s in &p.solimp {
                f.push(s as f32);
            }
        }
        let f_pair_margin = f.len();
        f.extend(sorted_pairs.iter().map(|p| p.margin as f32));
        let f_pair_gap = f.len();
        f.extend(sorted_pairs.iter().map(|p| p.gap as f32));

        let f_mesh_verts = f.len();
        f.extend_from_slice(&mesh_verts);
        let f_hf_size = f.len();
        f.extend_from_slice(&hf_size);
        let f_hf_data = f.len();
        f.extend_from_slice(&hf_data);
        let f_bt_hdr = f.len();
        f.extend_from_slice(&bt_hdr);
        let f_bt_boxes = f.len();
        f.extend_from_slice(&bt_boxes);
        let f_eq_data = f.len();
        f.extend_from_slice(&eq_data);
        let f_eq_solref = f.len();
        f.extend_from_slice(&eq_solref);
        let f_eq_solimp = f.len();
        f.extend_from_slice(&eq_solimp);
        let f_tendon_prm = f.len();
        f.extend_from_slice(&tendon_prm);
        let f_tendon_item_f = f.len();
        f.extend_from_slice(&tendon_item_f);
        let f_xact_prm = f.len();
        f.extend_from_slice(&xact_prm);

        let f_opts = f.len();
        f.push(model.options.gravity[0] as f32);
        f.push(model.options.gravity[1] as f32);
        f.push(model.options.gravity[2] as f32);
        f.push(model.options.timestep as f32);
        f.push(model.options.impratio.max(1e-12) as f32);
        f.push(model.options.noslip_tolerance.max(1e-12) as f32);

        // Compute hot matrix/vector scratch layout (lives in on-chip Shared<[f32]> when nv <= 64).
        // Ordered by kernel stage so each kernel allocates only the Shared prefix it touches,
        // keeping every stage below Apple GPU threadgroup memory occupancy cliffs:
        //   - For G1 (`nv=35, nnz=341, hess=630, !has_noslip, !has_tendon`):
        //       `m_q_cur` aliases the unused upper tail of `m_hess` (`m_hess[chol_len..]`),
        //       `m_qacc_sm` aliases `m_wdir` (`m_bias`), `m_qacc_con` aliases `m_dir` (VJP) or
        //       `m_wdir` (step_post), and `floss_act` lives in 2 lane registers (`nv <= 64`).
        //       Result: `sh_len_step_pre = sh_len_vjp_pre = 3,308 B` (8 TG/core on M5) and
        //       `sh_len = sh_len_vjp_post = 4,600 B <= 4,608 B` (7 TG/core on M5!).
        let mut ms = 0usize;
        let mut alloc_m = |len: usize| -> usize {
            let at = ms;
            ms += len;
            at
        };
        let m_sp_mass = alloc_m(nnz.max(1));
        let m_v_cur = alloc_m(nv.max(1));
        let m_rhs = alloc_m(nv.max(32));
        // `m_scan` (32 f32) is only used inside `detect_and_build_constraints` (after `m_rhs` is
        // consumed by `sparse_chol_solve_32` in `k_step_pre`, and unused in `k_vjp_pre`).
        let m_scan = m_rhs;
        let m_aux = alloc_m(4);
        let m_wdir = alloc_m(nv.max(1));
        let m_bias = m_wdir;
        // `m_qacc_sm` is only written after `m_bias` is consumed in `k_step_pre`, never used in
        // `k_step_post`, and holds `lam2` in `k_vjp_post` (where `m_wdir` is unused).
        let m_qacc_sm = m_wdir;
        let hess_len = ((nv * (nv + 1)) / 2).max(1);
        let chol_len = nnz.max(1);
        let m_sp_chol = alloc_m(chol_len);
        let alias_q_in_hess = !has_tendon && !has_noslip && hess_len >= chol_len + nq.max(1);
        let m_hess = if has_noslip {
            alloc_m(hess_len)
        } else {
            if hess_len > chol_len {
                let _ = alloc_m(hess_len - chol_len);
            }
            m_sp_chol
        };
        let m_qacc = alloc_m(nv);
        let m_dir = alloc_m(nv);
        // In `k_vjp_post`, `m_dir` is unused so `m_qacc_con` aliases `m_dir`.
        // In `k_step_post`, `qacc_con` (warm start / post-Newton) uses `m_wdir`.
        let m_qacc_con = m_dir;
        // For `nv <= 64 && !has_noslip`, `m_row_buf` and `m_grad` are disjoint from `m_rhs`.
        let m_row_buf = if nv <= 64 && !has_noslip {
            m_rhs
        } else {
            alloc_m(nv.max(32))
        };
        let m_grad = if !has_noslip { m_rhs } else { alloc_m(nv) };
        let m_q_cur = if alias_q_in_hess {
            m_sp_chol + chol_len
        } else {
            alloc_m(nq.max(1))
        };

        let sh_step_pre_ms = if alias_q_in_hess {
            m_q_cur + nq.max(1)
        } else {
            ms
        };
        let sh_vjp_pre_ms = sh_step_pre_ms;
        let sh_vjp_post_ms = ms;
        let r_base = nv.max(32);
        let nb6 = nb * 6;
        let r_cacc = r_base;
        let r_cfrc = r_cacc + nb6;
        let r_bar_cfrc = r_cfrc + nb6;
        let r_bar_cacc = r_bar_cfrc + nb6;
        let r_bar_cvel = r_bar_cacc + nb6;
        let rnea_sh_total = r_bar_cvel + nb6;

        let use_shared = nv <= 64 && ms <= 4096;
        // Promote all 5 hot body-6 RNEA scratch arrays into Shared when total stays <= 4,096 B
        // (Apple M5 8 TG/core maximum occupancy bucket: 3,860 B for G1!).
        let use_rnea_shared = use_shared && !has_tendon && rnea_sh_total <= 1024;
        let sh_vjp_rnea_ms = if use_rnea_shared {
            rnea_sh_total
        } else if has_tendon {
            ms
        } else {
            nv.max(32)
        };
        let sh_len = if use_shared { ms } else { 32 };
        let sh_len_step_pre = if use_shared { sh_step_pre_ms } else { 32 };
        let sh_len_vjp_pre = if use_shared { sh_vjp_pre_ms } else { 32 };
        let sh_len_vjp_post = if use_shared { sh_vjp_post_ms } else { 32 };
        let sh_len_vjp_rnea = if use_shared { sh_vjp_rnea_ms } else { 32 };

        // Compute per-world device scratch offsets (split forward vs VJP stride so forward
        // never allocates or touches the 12 adjoint-only buffers).
        let mut ws = 0usize;
        let mut alloc = |len: usize| -> usize {
            let at = ws;
            ws += len;
            at
        };
        let w_xpos = alloc(nb * 3);
        let w_xquat = alloc(nb * 4);
        let w_xipos = alloc(nb * 3);
        let w_ximat = alloc(nb * 9);
        let w_cvel = alloc(nb * 6);
        let w_cdof = alloc(nv * 6);
        let w_cdof_dot = alloc(nv * 6);
        let w_cinert = alloc(nb * 10);
        let w_crb = alloc(nb * 10);
        let w_cacc = alloc(nb * 6);
        let w_cfrc = alloc(nb * 6);
        let w_gpos = alloc(ngeom.max(1) * 3);
        let w_gmat = alloc(ngeom.max(1) * 9);
        let w_con_pos = alloc(max_con * 3);
        let w_con_norm = alloc(max_con * 3);
        let w_con_t1 = alloc(max_con * 3);
        let w_con_t2 = alloc(max_con * 3);
        let w_con_dist = alloc(max_con);
        let w_con_meta = alloc(max_con * 4);
        let w_row_j = alloc((max_rows * nv).max(1280));
        let w_row_aref = alloc(max_rows);
        let w_row_d = alloc(max_rows);
        let w_row_bilat = alloc(max_rows);
        let w_row_meta = alloc(max_rows * 6);
        let w_row_aux = alloc(max_rows * 2);
        let w_row_act = alloc(max_rows);
        let w_floss_act = alloc(if has_frictionloss { nv } else { 1 });
        let w_ec_j = alloc((max_ec * 3 * nv).max(1));
        let w_ec_meta = alloc((max_ec * 6).max(1));
        let w_ec_aux = alloc((max_ec * 6).max(1));
        let w_ec_ci = alloc(max_ec.max(1));
        let w_t_j = alloc(if has_tendon { nv } else { 1 });
        let w_handoff_mass = alloc(nnz.max(1));
        let w_handoff_chol = alloc(if has_noslip { nnz.max(1) } else { 1 });
        let w_handoff_qacc_sm = alloc(nv);
        let w_handoff_aux = alloc(4);
        let work_fwd_stride = alloc(0);
        let w_dir = alloc(nv);
        let w_qacc = alloc(nv);
        let w_lam1 = alloc(nv);
        let w_lam2 = alloc(nv);
        let w_qacc_con = alloc(nv);
        let w_bar_cfrc = alloc(nb * 6);
        let w_bar_cacc = alloc(nb * 6);
        let w_bar_cvel = alloc(nb * 6);
        let w_bar_cdof = alloc(nv * 6);
        let w_bar_xpos = alloc(nb * 3);
        let w_bar_trq = alloc(nb * 3);
        let w_v_u1 = alloc(nb * 6);
        let w_v_u2 = alloc(nb * 6);
        let work_vjp_stride = ws;

        // Tape per substep stores: qpos_in(nq) + qvel_in(nv) + ctrl(nu) + qacc(nv) + qacc_con(nv) + qvel_out(nv)
        let tape_stride = nq + nv + nu + nv + nv + nv;

        // Avoid 0-len GPU buffers if empty.
        if u.is_empty() {
            u.push(0);
        }
        if f.is_empty() {
            f.push(0.0);
        }

        let dims = ForestDims {
            nb,
            nq,
            nv,
            nu,
            nnz,
            ndesc,
            max_depth,
            max_dof_depth,
            ngeom,
            npair,
            max_con,
            max_rows,
            max_ec,
            neq,
            ntendon,
            n_extra_act,
            noslip_iterations,
            has_slide,
            has_ball,
            has_jpos,
            has_frictionloss,
            has_plane_sphere,
            has_plane_capsule,
            has_plane_box,
            has_plane_cylinder,
            has_sphere_sphere,
            has_sphere_capsule,
            has_capsule_capsule,
            has_sphere_box,
            has_sphere_cylinder,
            has_ellipsoid,
            has_mesh,
            has_hfield,
            has_box_terrain,
            has_elliptic_cone,
            has_noslip,
            has_equality,
            has_tendon,
            has_muscle,
            has_free_root,
            root_free_qadr,
            torso: layout.torso,
            integrator: model.options.integrator as u32,
            iterations: model.options.iterations.clamp(1, 50) as usize,
            ls_iterations: model.options.ls_iterations.clamp(4, 24) as usize,
            disableflags: model.options.disableflags as u32,
            substeps: model.substeps_per_control_step.max(1),
            tape_stride,
            work_fwd_stride,
            work_vjp_stride,
            mat_stride: ms,
            use_shared,
            sh_len,
            sh_len_step_pre,
            sh_len_vjp_pre,
            sh_len_vjp_post,
            sh_len_vjp_rnea,
            use_rnea_shared,
            r_cacc,
            r_cfrc,
            r_bar_cfrc,
            r_bar_cacc,
            r_bar_cvel,
            model_u32_len: u.len(),
            model_f32_len: f.len(),
            u_parent,
            u_jtype,
            u_qadr,
            u_dadr,
            u_dof_body,
            u_dof_parent,
            u_sp_row_ptr,
            u_sp_col_ind,
            u_sp_desc_ptr,
            u_sp_desc_ind,
            u_sp_desc_csr,
            u_sp_csr_map,
            u_level_ptr,
            u_level_bodies,
            u_child_ptr,
            u_child_ids,
            u_dof_lvl_ptr,
            u_dof_lvl_ids,
            u_jnt_limited,
            u_act_idx,
            u_act_qadr,
            u_act_flags,
            u_geom_body,
            u_geom_kind,
            u_geom_dataid,
            u_pair_g1,
            u_pair_g2,
            u_pair_dim,
            u_mesh_vadr,
            u_mesh_vnum,
            u_hf_meta,
            u_bt_meta,
            u_bt_cell_ptr,
            u_bt_cell_boxes,
            u_eq_meta,
            u_tendon_meta,
            u_tendon_item_id,
            u_xact_meta,
            f_pos,
            f_quat,
            f_axis,
            f_jpos,
            f_ipos,
            f_iquat,
            f_mass,
            f_inert,
            f_gravcomp,
            f_body_invw,
            f_armature,
            f_damping,
            f_dof_invw,
            f_floss,
            f_floss_b,
            f_floss_dw,
            f_jnt_range,
            f_jnt_solref,
            f_jnt_solimp,
            f_jnt_margin,
            f_act_kp,
            f_act_kq,
            f_act_kv,
            f_act_gear,
            f_act_ctrlr,
            f_act_afrc,
            f_act_frclim,
            f_geom_pos,
            f_geom_quat,
            f_geom_size,
            f_geom_rbound,
            f_pair_fric,
            f_pair_solref,
            f_pair_solimp,
            f_pair_margin,
            f_pair_gap,
            f_mesh_verts,
            f_hf_size,
            f_hf_data,
            f_bt_hdr,
            f_bt_boxes,
            f_eq_data,
            f_eq_solref,
            f_eq_solimp,
            f_tendon_prm,
            f_tendon_item_f,
            f_xact_prm,
            f_opts,
            m_sp_mass,
            m_sp_chol,
            m_hess,
            m_qacc,
            m_qacc_sm,
            m_qacc_con,
            m_rhs,
            m_grad,
            m_dir,
            m_q_cur,
            m_v_cur,
            m_row_buf,
            m_scan,
            m_aux,
            m_wdir,
            m_bias,
            w_xpos,
            w_xquat,
            w_xipos,
            w_ximat,
            w_cvel,
            w_cdof,
            w_cdof_dot,
            w_cinert,
            w_crb,
            w_cacc,
            w_cfrc,
            w_dir,
            w_gpos,
            w_gmat,
            w_con_pos,
            w_con_norm,
            w_con_t1,
            w_con_t2,
            w_con_dist,
            w_con_meta,
            w_row_j,
            w_row_aref,
            w_row_d,
            w_row_bilat,
            w_row_meta,
            w_row_aux,
            w_row_act,
            w_floss_act,
            w_ec_j,
            w_ec_meta,
            w_ec_aux,
            w_ec_ci,
            w_t_j,
            w_handoff_mass,
            w_handoff_chol,
            w_handoff_qacc_sm,
            w_handoff_aux,
            w_qacc,
            w_lam1,
            w_lam2,
            w_qacc_con,
            w_bar_cfrc,
            w_bar_cacc,
            w_bar_cvel,
            w_bar_cdof,
            w_bar_xpos,
            w_bar_trq,
            w_v_u1,
            w_v_u2,
        };

        let model_u32 = client.create_from_slice(u32::as_bytes(&u));
        let model_f32 = client.create_from_slice(f32::as_bytes(&f));
        Self {
            dims,
            model_u32,
            model_f32,
        }
    }
}
