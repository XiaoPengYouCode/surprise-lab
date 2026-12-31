//! Compile-time dimensions, buffer offsets, and numeric tag constants for the forest solver.

use surprise_model::GeomType;

/// Geom type numeric tags stored in `model_u32`.
pub(super) const GEOM_PLANE: u32 = 0;
pub(super) const GEOM_SPHERE: u32 = 1;
pub(super) const GEOM_CAPSULE: u32 = 2;
pub(super) const GEOM_BOX: u32 = 3;
pub(super) const GEOM_CYLINDER: u32 = 4;
pub(super) const GEOM_ELLIPSOID: u32 = 5;
pub(super) const GEOM_MESH: u32 = 6;
pub(super) const GEOM_HFIELD: u32 = 7;
pub(super) const GEOM_BOX_TERRAIN: u32 = 8;

pub(super) fn geom_kind_tag(kind: GeomType) -> u32 {
    match kind {
        GeomType::Plane => GEOM_PLANE,
        GeomType::Sphere => GEOM_SPHERE,
        GeomType::Capsule => GEOM_CAPSULE,
        GeomType::Box => GEOM_BOX,
        GeomType::Cylinder => GEOM_CYLINDER,
        GeomType::Ellipsoid => GEOM_ELLIPSOID,
        GeomType::Mesh => GEOM_MESH,
        GeomType::Hfield => GEOM_HFIELD,
        GeomType::Sdf => GEOM_MESH,
        GeomType::BoxTerrain => GEOM_BOX_TERRAIN,
    }
}

/// Joint type numeric tags stored in `model_u32`.
pub(super) const JTYPE_FREE: u32 = 0;
pub(super) const JTYPE_HINGE: u32 = 1;
// Tag 2 is slide (handled via the fallthrough branch when d.has_slide is true).
pub(super) const JTYPE_BALL: u32 = 3;

/// Sentinel for "no parent" / "no actuator" in `u32` tables.
pub(super) const NONE_U32: u32 = 0xffff_ffff;

/// Compile-time layout and buffer offsets shared by forward and adjoint kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ForestDims {
    pub nb: usize,
    pub nq: usize,
    pub nv: usize,
    pub nu: usize,
    pub nnz: usize,
    pub ndesc: usize,
    pub max_depth: usize,
    pub max_dof_depth: usize,
    pub ngeom: usize,
    pub npair: usize,
    pub max_con: usize,
    pub max_rows: usize,
    pub max_ec: usize,
    pub neq: usize,
    pub ntendon: usize,
    pub n_extra_act: usize,
    pub noslip_iterations: usize,
    // Static feature specialization flags (CubeCL comptime DCE).
    pub has_slide: bool,
    pub has_ball: bool,
    pub has_jpos: bool,
    pub has_frictionloss: bool,
    pub has_plane_sphere: bool,
    pub has_plane_capsule: bool,
    pub has_plane_box: bool,
    pub has_plane_cylinder: bool,
    pub has_sphere_sphere: bool,
    pub has_sphere_capsule: bool,
    pub has_capsule_capsule: bool,
    pub has_sphere_box: bool,
    pub has_sphere_cylinder: bool,
    pub has_ellipsoid: bool,
    pub has_mesh: bool,
    pub has_hfield: bool,
    pub has_box_terrain: bool,
    pub has_elliptic_cone: bool,
    pub has_noslip: bool,
    pub has_equality: bool,
    pub has_tendon: bool,
    pub has_muscle: bool,
    pub has_free_root: bool,
    pub root_free_qadr: usize,
    pub torso: usize,
    pub integrator: u32,
    pub iterations: usize,
    pub ls_iterations: usize,
    pub disableflags: u32,
    pub substeps: usize,
    pub tape_stride: usize,
    pub work_fwd_stride: usize,
    pub work_vjp_stride: usize,
    pub mat_stride: usize,
    pub use_shared: bool,
    pub sh_len: usize,
    pub sh_len_step_pre: usize,
    pub sh_len_vjp_pre: usize,
    pub sh_len_vjp_post: usize,
    pub sh_len_vjp_rnea: usize,
    pub use_rnea_shared: bool,
    pub r_cacc: usize,
    pub r_cfrc: usize,
    pub r_bar_cfrc: usize,
    pub r_bar_cacc: usize,
    pub r_bar_cvel: usize,
    pub model_u32_len: usize,
    pub model_f32_len: usize,

    // Offsets into `model_u32`.
    pub u_parent: usize,
    pub u_jtype: usize,
    pub u_qadr: usize,
    pub u_dadr: usize,
    pub u_dof_body: usize,
    pub u_dof_parent: usize,
    pub u_sp_row_ptr: usize,
    pub u_sp_col_ind: usize,
    pub u_sp_desc_ptr: usize,
    pub u_sp_desc_ind: usize,
    pub u_sp_desc_csr: usize,
    pub u_sp_csr_map: usize,
    pub u_level_ptr: usize,
    pub u_level_bodies: usize,
    pub u_child_ptr: usize,
    pub u_child_ids: usize,
    pub u_dof_lvl_ptr: usize,
    pub u_dof_lvl_ids: usize,
    pub u_jnt_limited: usize,
    pub u_act_idx: usize,
    pub u_act_qadr: usize,
    pub u_act_flags: usize,
    pub u_geom_body: usize,
    pub u_geom_kind: usize,
    pub u_geom_dataid: usize,
    pub u_pair_g1: usize,
    pub u_pair_g2: usize,
    pub u_pair_dim: usize,
    pub u_mesh_vadr: usize,
    pub u_mesh_vnum: usize,
    pub u_hf_meta: usize,
    pub u_bt_meta: usize,
    pub u_bt_cell_ptr: usize,
    pub u_bt_cell_boxes: usize,
    pub u_eq_meta: usize,
    pub u_tendon_meta: usize,
    pub u_tendon_item_id: usize,
    pub u_xact_meta: usize,

    // Offsets into `model_f32`.
    pub f_pos: usize,
    pub f_quat: usize,
    pub f_axis: usize,
    pub f_jpos: usize,
    pub f_ipos: usize,
    pub f_iquat: usize,
    pub f_mass: usize,
    pub f_inert: usize,
    pub f_gravcomp: usize,
    pub f_body_invw: usize,
    pub f_armature: usize,
    pub f_damping: usize,
    pub f_dof_invw: usize,
    pub f_floss: usize,
    pub f_floss_b: usize,
    pub f_floss_dw: usize,
    pub f_jnt_range: usize,
    pub f_jnt_solref: usize,
    pub f_jnt_solimp: usize,
    pub f_jnt_margin: usize,
    pub f_act_kp: usize,
    pub f_act_kq: usize,
    pub f_act_kv: usize,
    pub f_act_gear: usize,
    pub f_act_ctrlr: usize,
    pub f_act_afrc: usize,
    pub f_act_frclim: usize,
    pub f_geom_pos: usize,
    pub f_geom_quat: usize,
    pub f_geom_size: usize,
    pub f_geom_rbound: usize,
    pub f_pair_fric: usize,
    pub f_pair_solref: usize,
    pub f_pair_solimp: usize,
    pub f_pair_margin: usize,
    pub f_pair_gap: usize,
    pub f_mesh_verts: usize,
    pub f_hf_size: usize,
    pub f_hf_data: usize,
    pub f_bt_hdr: usize,
    pub f_bt_boxes: usize,
    pub f_eq_data: usize,
    pub f_eq_solref: usize,
    pub f_eq_solimp: usize,
    pub f_tendon_prm: usize,
    pub f_tendon_item_f: usize,
    pub f_xact_prm: usize,
    pub f_opts: usize, // [gx, gy, gz, dt, impratio, noslip_tol]

    // Offsets into on-chip `Shared<[f32]>` (or `work + w_mat_fallback` when `nv > 64`).
    pub m_sp_mass: usize,  // nnz
    pub m_sp_chol: usize,  // nnz
    pub m_hess: usize,     // nv * (nv + 1) / 2 (packed lower-triangular H and in-place L_H)
    pub m_qacc: usize,     // nv
    pub m_qacc_sm: usize,  // nv
    pub m_qacc_con: usize, // nv
    pub m_rhs: usize,      // nv
    pub m_grad: usize,     // nv
    pub m_dir: usize,      // nv
    pub m_q_cur: usize,    // nq (current substep qpos in Shared)
    pub m_v_cur: usize,    // nv (current substep qvel in Shared)
    pub m_row_buf: usize,  // nv (cached active Jacobian row in Shared)
    pub m_scan: usize,     // 32 (32-lane prefix-sum scan buffer)
    pub m_aux: usize,      // 32 scalars (broadcasts: nrow, inv_diag, etc.)
    pub m_wdir: usize,     // nv (Newton M*(qacc-qacc_sm); aliased as m_bias in k_pre)
    pub m_bias: usize,     // nv (aliased to m_wdir)

    // Offsets into per-world device scratch `work: &mut [f32]`.
    pub w_xpos: usize,            // nb * 3
    pub w_xquat: usize,           // nb * 4
    pub w_xipos: usize,           // nb * 3
    pub w_ximat: usize,           // nb * 9
    pub w_cvel: usize,            // nb * 6
    pub w_cdof: usize,            // nv * 6
    pub w_cdof_dot: usize,        // nv * 6
    pub w_cinert: usize,          // nb * 10 ([Ixx, Iyy, Izz, Ixy, Ixz, Iyz, hx, hy, hz, m])
    pub w_crb: usize,             // nb * 10
    pub w_cacc: usize,            // nb * 6
    pub w_cfrc: usize,            // nb * 6
    pub w_gpos: usize,            // ngeom * 3
    pub w_gmat: usize,            // ngeom * 9
    pub w_con_pos: usize,         // max_con * 3
    pub w_con_norm: usize,        // max_con * 3
    pub w_con_t1: usize,          // max_con * 3
    pub w_con_t2: usize,          // max_con * 3
    pub w_con_dist: usize,        // max_con
    pub w_con_meta: usize,        // max_con * 4
    pub w_row_j: usize,           // max_rows * nv
    pub w_row_aref: usize,        // max_rows
    pub w_row_d: usize,           // max_rows
    pub w_row_bilat: usize,       // max_rows (1.0 = bilateral equality, 0.0 = unilateral)
    pub w_row_meta: usize,        // max_rows * 6
    pub w_row_aux: usize,         // max_rows * 2
    pub w_row_act: usize,         // max_rows (previous Newton active-set flags)
    pub w_floss_act: usize,       // nv when has_frictionloss else 1
    pub w_ec_j: usize,            // max_ec * 3 * nv
    pub w_ec_meta: usize,         // max_ec * 6 ([aref0, aref1, aref2, d0, mu1, mu2])
    pub w_ec_aux: usize,          // max_ec * 6 ([rb0..2, dr0..2])
    pub w_ec_ci: usize,           // max_ec (contact index ci for elliptic contacts)
    pub w_t_j: usize,             // nv (scratch tendon Jacobian)
    pub w_handoff_mass: usize,    // nnz (M_sp handoff k_pre -> k_post)
    pub w_handoff_chol: usize,    // nnz when has_noslip else 1
    pub w_handoff_qacc_sm: usize, // nv (qacc_smooth handoff k_pre -> k_post)
    pub w_handoff_aux: usize,     // 4 ([nrow, nec, 0, 0])
    // Extra adjoint scratch (allocated only in VJP `work_vjp_stride`):
    pub w_dir: usize,      // nv
    pub w_qacc: usize,     // nv
    pub w_lam1: usize,     // nv
    pub w_lam2: usize,     // nv
    pub w_qacc_con: usize, // nv
    pub w_bar_cfrc: usize, // nb * 6
    pub w_bar_cacc: usize, // nb * 6
    pub w_bar_cvel: usize, // nb * 6
    pub w_bar_cdof: usize, // nv * 6
    pub w_bar_xpos: usize, // nb * 3
    pub w_bar_trq: usize,  // nb * 3
    pub w_v_u1: usize,     // nb * 6
    pub w_v_u2: usize,     // nb * 6
}
