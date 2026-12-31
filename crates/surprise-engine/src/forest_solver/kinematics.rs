//! 32-lane cooperative forward kinematics, CRBA mass matrix, RNEA bias, and geom poses.

use cubecl::prelude::*;
use surprise_kernel::math::{Quat, Vec3};

use super::dims::{ForestDims, JTYPE_BALL, JTYPE_FREE, JTYPE_HINGE};
use super::linalg::{
    cross_motion_store, joint_dof_width, sparse_chol_factor_32, spatial_origin_q,
    store_mat3_from_quat,
};

/// Compute kinematics, spatial inertias (at world origin O=0), cdof, cdof_dot,
/// tree-sparse CRBA `M(q)` + `L` into `mat[mat_base..]`, RNEA `bias(q, v)`, and
/// world geom poses into `work[base..]`, cooperating across 32 lanes.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_kin_and_dyn(
    model_u: &[u32],
    model_f: &[f32],
    com: &[f32],
    com_off: usize,
    mass_scale: f32,
    work: &mut [f32],
    base: usize,
    mat: &mut [f32],
    mat_base: usize,
    lane: usize,
    #[comptime] for_vjp: bool,
    #[comptime] d: ForestDims,
) {
    let q_off = mat_base + d.m_q_cur;
    let v_off = mat_base + d.m_v_cur;
    if lane == 0 {
        // World body 0.
        Vec3::zero().store(work, base + d.w_xpos);
        Quat::identity().store(work, base + d.w_xquat);
        Vec3::zero().store(work, base + d.w_xipos);
        store_mat3_from_quat(Quat::identity(), work, base + d.w_ximat);
        let mut k0 = 0usize;
        while k0 < 6 {
            work[base + d.w_cvel + k0] = 0.0f32;
            k0 += 1;
        }
    }
    sync_cube();

    // 1. 32-lane level-parallel forward kinematics + cdof + cdof_dot + cvel
    // (spatial Plücker quantities expressed at floating root origin `o` to avoid FP32
    // parallel-axis cancellation at large world coordinates).
    let o = spatial_origin_q(mat, q_off, d);
    let mut lv = 1usize;
    while lv <= d.max_depth {
        let ls = model_u[d.u_level_ptr + lv] as usize;
        let le = model_u[d.u_level_ptr + lv + 1] as usize;
        let mut idx = ls + lane;
        while idx < le {
            let b = model_u[d.u_level_bodies + idx] as usize;
            let p = model_u[d.u_parent + b] as usize;
            let jt = model_u[d.u_jtype + b];
            let qa = model_u[d.u_qadr + b] as usize;
            let da = model_u[d.u_dadr + b] as usize;

            let mut xb = Vec3::zero();
            let mut qb = Quat::identity();

            if jt == JTYPE_FREE {
                xb = Vec3::load_mut(mat, q_off + qa);
                qb = Quat::load_mut(mat, q_off + qa + 3).normalized();
                xb.store(work, base + d.w_xpos + b * 3);
                qb.store(work, base + d.w_xquat + b * 4);

                // Linear DOFs 0..3: cdof = [0; e_k], cdof_dot = 0.
                let mut k = 0usize;
                while k < 3 {
                    let c_at = base + d.w_cdof + (da + k) * 6;
                    let cd_at = base + d.w_cdof_dot + (da + k) * 6;
                    let mut m = 0usize;
                    while m < 6 {
                        work[c_at + m] = 0.0f32;
                        work[cd_at + m] = 0.0f32;
                        m += 1;
                    }
                    work[c_at + 3 + k] = 1.0f32;
                    k += 1;
                }
                // Angular DOFs 3..6: axis = R_b * e_k, lin = axis × (-xb) = xb × axis.
                let v_lin = Vec3::load_mut(mat, v_off + da);
                let mut k = 0usize;
                while k < 3 {
                    let mut e = Vec3::new(0.0, 0.0, 1.0);
                    if k == 0 {
                        e = Vec3::new(1.0, 0.0, 0.0);
                    } else if k == 1 {
                        e = Vec3::new(0.0, 1.0, 0.0);
                    }
                    let axis = qb.rotate(e);
                    let lin = xb.sub(o).cross(axis);
                    let c_at = base + d.w_cdof + (da + 3 + k) * 6;
                    axis.store(work, c_at);
                    lin.store(work, c_at + 3);
                    let cd_at = base + d.w_cdof_dot + (da + 3 + k) * 6;
                    Vec3::zero().store(work, cd_at);
                    v_lin.cross(axis).store(work, cd_at + 3);
                    k += 1;
                }
                // cvel[b] = Σ cdof[da..da+6] * qvel[da..da+6].
                let mut m = 0usize;
                while m < 6 {
                    let mut s = 0.0f32;
                    let mut k = 0usize;
                    while k < 6 {
                        s += work[base + d.w_cdof + (da + k) * 6 + m] * mat[v_off + da + k];
                        k += 1;
                    }
                    work[base + d.w_cvel + b * 6 + m] = s;
                    m += 1;
                }
            } else if jt == JTYPE_HINGE {
                let qp = Quat::load_mut(work, base + d.w_xquat + p * 4);
                let xp = Vec3::load_mut(work, base + d.w_xpos + p * 3);
                let bpos = Vec3::load(model_f, d.f_pos + b * 3);
                let bquat = Quat::load(model_f, d.f_quat + b * 4);
                let laxis = Vec3::load(model_f, d.f_axis + b * 3);
                let half = 0.5f32 * mat[q_off + qa];
                let qj = Quat::from_vector(half.cos(), laxis.scale(half.sin()));
                let q_pref = qp.mul(bquat);
                qb = q_pref.mul(qj);
                let mut anchor = xp.add(qp.rotate(bpos));
                if d.has_jpos {
                    let jpos = Vec3::load(model_f, d.f_jpos + b * 3);
                    anchor = anchor.add(q_pref.rotate(jpos));
                    xb = anchor.sub(qb.rotate(jpos));
                } else {
                    xb = anchor;
                }
                xb.store(work, base + d.w_xpos + b * 3);
                qb.store(work, base + d.w_xquat + b * 4);

                let axis = qb.rotate(laxis);
                let lin = anchor.sub(o).cross(axis);
                let c_at = base + d.w_cdof + da * 6;
                axis.store(work, c_at);
                lin.store(work, c_at + 3);
                cross_motion_store(
                    work,
                    base + d.w_cvel + p * 6,
                    c_at,
                    base + d.w_cdof_dot + da * 6,
                );

                let qd = mat[v_off + da];
                let mut m = 0usize;
                while m < 6 {
                    work[base + d.w_cvel + b * 6 + m] =
                        work[base + d.w_cvel + p * 6 + m] + work[c_at + m] * qd;
                    m += 1;
                }
            } else if d.has_ball && jt == JTYPE_BALL {
                let qp = Quat::load_mut(work, base + d.w_xquat + p * 4);
                let xp = Vec3::load_mut(work, base + d.w_xpos + p * 3);
                let bpos = Vec3::load(model_f, d.f_pos + b * 3);
                let bquat = Quat::load(model_f, d.f_quat + b * 4);
                let q_pref = qp.mul(bquat);
                let q_ball = Quat::load_mut(mat, q_off + qa).normalized();
                qb = q_pref.mul(q_ball).normalized();
                let mut anchor = xp.add(qp.rotate(bpos));
                if d.has_jpos {
                    let jpos = Vec3::load(model_f, d.f_jpos + b * 3);
                    anchor = anchor.add(q_pref.rotate(jpos));
                    xb = anchor.sub(qb.rotate(jpos));
                } else {
                    xb = anchor;
                }
                xb.store(work, base + d.w_xpos + b * 3);
                qb.store(work, base + d.w_xquat + b * 4);

                let mut m = 0usize;
                while m < 6 {
                    work[base + d.w_cvel + b * 6 + m] = work[base + d.w_cvel + p * 6 + m];
                    m += 1;
                }
                let mut k = 0usize;
                while k < 3 {
                    let mut e = Vec3::new(0.0, 0.0, 1.0);
                    if k == 0 {
                        e = Vec3::new(1.0, 0.0, 0.0);
                    } else if k == 1 {
                        e = Vec3::new(0.0, 1.0, 0.0);
                    }
                    let axis = qb.rotate(e);
                    let lin = anchor.sub(o).cross(axis);
                    let c_at = base + d.w_cdof + (da + k) * 6;
                    axis.store(work, c_at);
                    lin.store(work, c_at + 3);
                    cross_motion_store(
                        work,
                        base + d.w_cvel + p * 6,
                        c_at,
                        base + d.w_cdof_dot + (da + k) * 6,
                    );
                    let qd = mat[v_off + da + k];
                    let mut m2 = 0usize;
                    while m2 < 6 {
                        work[base + d.w_cvel + b * 6 + m2] =
                            work[base + d.w_cvel + b * 6 + m2] + work[c_at + m2] * qd;
                        m2 += 1;
                    }
                    k += 1;
                }
            } else if d.has_slide {
                // Slide joint.
                let qp = Quat::load_mut(work, base + d.w_xquat + p * 4);
                let xp = Vec3::load_mut(work, base + d.w_xpos + p * 3);
                let bpos = Vec3::load(model_f, d.f_pos + b * 3);
                let bquat = Quat::load(model_f, d.f_quat + b * 4);
                let laxis = Vec3::load(model_f, d.f_axis + b * 3);
                qb = qp.mul(bquat);
                let axis = qb.rotate(laxis);
                let disp = mat[q_off + qa];
                xb = xp.add(qp.rotate(bpos)).add(axis.scale(disp));
                xb.store(work, base + d.w_xpos + b * 3);
                qb.store(work, base + d.w_xquat + b * 4);

                let c_at = base + d.w_cdof + da * 6;
                Vec3::zero().store(work, c_at);
                axis.store(work, c_at + 3);
                cross_motion_store(
                    work,
                    base + d.w_cvel + p * 6,
                    c_at,
                    base + d.w_cdof_dot + da * 6,
                );

                let qd = mat[v_off + da];
                let mut m = 0usize;
                while m < 6 {
                    work[base + d.w_cvel + b * 6 + m] =
                        work[base + d.w_cvel + p * 6 + m] + work[c_at + m] * qd;
                    m += 1;
                }
            }
            idx += 32;
        }
        sync_cube();
        lv += 1;
    }

    // 1b. 32-lane parallel body COM, inertia frame, and 6x6 spatial inertia (cinert + crb).
    let mut b = 1usize + lane;
    while b < d.nb {
        let xb = Vec3::load_mut(work, base + d.w_xpos + b * 3);
        let qb = Quat::load_mut(work, base + d.w_xquat + b * 4);
        let mut ipos = Vec3::load(model_f, d.f_ipos + b * 3);
        if b == d.torso {
            ipos = ipos.add(Vec3::load(com, com_off));
        }
        let xip = xb.add(qb.rotate(ipos));
        xip.store(work, base + d.w_xipos + b * 3);
        let q_inert = qb.mul(Quat::load(model_f, d.f_iquat + b * 4));
        store_mat3_from_quat(q_inert, work, base + d.w_ximat + b * 9);

        let mass = model_f[d.f_mass + b] * mass_scale;
        let in0 = model_f[d.f_inert + b * 3] * mass_scale;
        let in1 = model_f[d.f_inert + b * 3 + 1] * mass_scale;
        let in2 = model_f[d.f_inert + b * 3 + 2] * mass_scale;
        let r_at = base + d.w_ximat + b * 9;
        let ci_at = base + d.w_cinert + b * 10;
        let crb_at = base + d.w_crb + b * 10;

        let c_rel = xip.sub(o);
        let cx = c_rel.x;
        let cy = c_rel.y;
        let cz = c_rel.z;
        let r00 = work[r_at];
        let r01 = work[r_at + 1];
        let r02 = work[r_at + 2];
        let r10 = work[r_at + 3];
        let r11 = work[r_at + 4];
        let r12 = work[r_at + 5];
        let r20 = work[r_at + 6];
        let r21 = work[r_at + 7];
        let r22 = work[r_at + 8];

        let ixx = r00 * in0 * r00 + r01 * in1 * r01 + r02 * in2 * r02 + mass * (cy * cy + cz * cz);
        let iyy = r10 * in0 * r10 + r11 * in1 * r11 + r12 * in2 * r12 + mass * (cx * cx + cz * cz);
        let izz = r20 * in0 * r20 + r21 * in1 * r21 + r22 * in2 * r22 + mass * (cx * cx + cy * cy);
        let ixy = r00 * in0 * r10 + r01 * in1 * r11 + r02 * in2 * r12 - mass * cx * cy;
        let ixz = r00 * in0 * r20 + r01 * in1 * r21 + r02 * in2 * r22 - mass * cx * cz;
        let iyz = r10 * in0 * r20 + r11 * in1 * r21 + r12 * in2 * r22 - mass * cy * cz;
        let hx = mass * cx;
        let hy = mass * cy;
        let hz = mass * cz;

        work[ci_at] = ixx;
        work[ci_at + 1] = iyy;
        work[ci_at + 2] = izz;
        work[ci_at + 3] = ixy;
        work[ci_at + 4] = ixz;
        work[ci_at + 5] = iyz;
        work[ci_at + 6] = hx;
        work[ci_at + 7] = hy;
        work[ci_at + 8] = hz;
        work[ci_at + 9] = mass;

        work[crb_at] = ixx;
        work[crb_at + 1] = iyy;
        work[crb_at + 2] = izz;
        work[crb_at + 3] = ixy;
        work[crb_at + 4] = ixz;
        work[crb_at + 5] = iyz;
        work[crb_at + 6] = hx;
        work[crb_at + 7] = hy;
        work[crb_at + 8] = hz;
        work[crb_at + 9] = mass;
        b += 32;
    }
    sync_cube();

    // 2a. 32-lane level-parallel CRBA: accumulate packed 10-float composite inertias leaves-to-root.
    if d.max_depth > 1 {
        let mut step = 0usize;
        while step < d.max_depth - 1 {
            let parent_lv = d.max_depth - 1 - step;
            let ls = model_u[d.u_level_ptr + parent_lv] as usize;
            let le = model_u[d.u_level_ptr + parent_lv + 1] as usize;
            let total = (le - ls) * 10;
            let mut idx = lane;
            while idx < total {
                let p = model_u[d.u_level_bodies + ls + (idx / 10)] as usize;
                let elem = idx % 10;
                let cs = model_u[d.u_child_ptr + p] as usize;
                let ce = model_u[d.u_child_ptr + p + 1] as usize;
                if cs < ce {
                    let mut acc = work[base + d.w_crb + p * 10 + elem];
                    let mut ci = cs;
                    while ci < ce {
                        let child = model_u[d.u_child_ids + ci] as usize;
                        acc += work[base + d.w_crb + child * 10 + elem];
                        ci += 1;
                    }
                    work[base + d.w_crb + p * 10 + elem] = acc;
                }
                idx += 32;
            }
            sync_cube();
            step += 1;
        }
    }

    // 2b. 32-lane parallel tree-sparse CRBA assembly directly into CSR `mat[m_sp_mass]`.
    let mut i = lane;
    while i < d.nv {
        let body = model_u[d.u_dof_body + i] as usize;
        let crb_at = base + d.w_crb + body * 10;
        let cd_i = base + d.w_cdof + i * 6;
        let ixx = work[crb_at];
        let iyy = work[crb_at + 1];
        let izz = work[crb_at + 2];
        let ixy = work[crb_at + 3];
        let ixz = work[crb_at + 4];
        let iyz = work[crb_at + 5];
        let hx = work[crb_at + 6];
        let hy = work[crb_at + 7];
        let hz = work[crb_at + 8];
        let mass = work[crb_at + 9];
        let wx = work[cd_i];
        let wy = work[cd_i + 1];
        let wz = work[cd_i + 2];
        let vx = work[cd_i + 3];
        let vy = work[cd_i + 4];
        let vz = work[cd_i + 5];
        let b0 = ixx * wx + ixy * wy + ixz * wz + (hy * vz - hz * vy);
        let b1 = ixy * wx + iyy * wy + iyz * wz + (hz * vx - hx * vz);
        let b2 = ixz * wx + iyz * wy + izz * wz + (hx * vy - hy * vx);
        let b3 = (wy * hz - wz * hy) + mass * vx;
        let b4 = (wz * hx - wx * hz) + mass * vy;
        let b5 = (wx * hy - wy * hx) + mass * vz;
        let rs = model_u[d.u_sp_row_ptr + i] as usize;
        let re = model_u[d.u_sp_row_ptr + i + 1] as usize;
        let mut p = rs;
        while p < re {
            let j = model_u[d.u_sp_col_ind + p] as usize;
            let cd_j = base + d.w_cdof + j * 6;
            let mut val = if j == i {
                model_f[d.f_armature + i]
            } else {
                0.0f32
            };
            val += work[cd_j] * b0
                + work[cd_j + 1] * b1
                + work[cd_j + 2] * b2
                + work[cd_j + 3] * b3
                + work[cd_j + 4] * b4
                + work[cd_j + 5] * b5;
            mat[mat_base + d.m_sp_mass + p] = val;
            p += 1;
        }
        i += 32;
    }
    sync_cube();
    if !for_vjp {
        sparse_chol_factor_32(
            model_u,
            mat,
            mat_base + d.m_sp_mass,
            mat_base + d.m_sp_chol,
            lane,
            d,
        );

        // 3. 32-lane level-parallel RNEA for bias forces (gravity + Coriolis + centrifugal).
        let grav_disabled = (d.disableflags & (1u32 << 6u32)) != 0u32;
        if lane < 6 {
            let mut v = 0.0f32;
            if lane >= 3 && !grav_disabled {
                v = -model_f[d.f_opts + (lane - 3)];
            }
            work[base + d.w_cacc + lane] = v;
        }
        sync_cube();
        let mut lv = 1usize;
        while lv <= d.max_depth {
            let ls = model_u[d.u_level_ptr + lv] as usize;
            let le = model_u[d.u_level_ptr + lv + 1] as usize;
            let total = (le - ls) * 6;
            let mut idx = lane;
            while idx < total {
                let b = model_u[d.u_level_bodies + ls + (idx / 6)] as usize;
                let m = idx % 6;
                let p = model_u[d.u_parent + b] as usize;
                let jt = model_u[d.u_jtype + b];
                let da = model_u[d.u_dadr + b] as usize;
                let width = joint_dof_width(jt, d.has_ball);
                let mut a_val = work[base + d.w_cacc + p * 6 + m];
                let mut k = 0usize;
                while k < width {
                    a_val += work[base + d.w_cdof_dot + (da + k) * 6 + m] * mat[v_off + da + k];
                    k += 1;
                }
                work[base + d.w_cacc + b * 6 + m] = a_val;
                idx += 32;
            }
            sync_cube();
            lv += 1;
        }

        // 3b. 32-lane parallel per-body cfrc[b] = I_b * cacc[b] + cvel[b] x_f (I_b * cvel[b]).
        let mut b = 1usize + lane;
        while b < d.nb {
            let ci_at = base + d.w_cinert + b * 10;
            let ca_at = base + d.w_cacc + b * 6;
            let cv_at = base + d.w_cvel + b * 6;
            let cf_at = base + d.w_cfrc + b * 6;

            let ixx = work[ci_at];
            let iyy = work[ci_at + 1];
            let izz = work[ci_at + 2];
            let ixy = work[ci_at + 3];
            let ixz = work[ci_at + 4];
            let iyz = work[ci_at + 5];
            let hx = work[ci_at + 6];
            let hy = work[ci_at + 7];
            let hz = work[ci_at + 8];
            let mass = work[ci_at + 9];

            let vwx = work[cv_at];
            let vwy = work[cv_at + 1];
            let vwz = work[cv_at + 2];
            let vvx = work[cv_at + 3];
            let vvy = work[cv_at + 4];
            let vvz = work[cv_at + 5];
            let pm0 = ixx * vwx + ixy * vwy + ixz * vwz + (hy * vvz - hz * vvy);
            let pm1 = ixy * vwx + iyy * vwy + iyz * vwz + (hz * vvx - hx * vvz);
            let pm2 = ixz * vwx + iyz * vwy + izz * vwz + (hx * vvy - hy * vvx);
            let pm3 = (vwy * hz - vwz * hy) + mass * vvx;
            let pm4 = (vwz * hx - vwx * hz) + mass * vvy;
            let pm5 = (vwx * hy - vwy * hx) + mass * vvz;
            let vw = Vec3::new(vwx, vwy, vwz);
            let vv = Vec3::new(vvx, vvy, vvz);
            let p_tau = Vec3::new(pm0, pm1, pm2);
            let p_lin = Vec3::new(pm3, pm4, pm5);
            let xf_tau = vw.cross(p_tau).add(vv.cross(p_lin));
            let xf_lin = vw.cross(p_lin);

            let awx = work[ca_at];
            let awy = work[ca_at + 1];
            let awz = work[ca_at + 2];
            let avx = work[ca_at + 3];
            let avy = work[ca_at + 4];
            let avz = work[ca_at + 5];
            let mut f0 = ixx * awx + ixy * awy + ixz * awz + (hy * avz - hz * avy) + xf_tau.x;
            let mut f1 = ixy * awx + iyy * awy + iyz * awz + (hz * avx - hx * avz) + xf_tau.y;
            let mut f2 = ixz * awx + iyz * awy + izz * awz + (hx * avy - hy * avx) + xf_tau.z;
            let mut f3 = (awy * hz - awz * hy) + mass * avx + xf_lin.x;
            let mut f4 = (awz * hx - awx * hz) + mass * avy + xf_lin.y;
            let mut f5 = (awx * hy - awy * hx) + mass * avz + xf_lin.z;

            let gcomp = model_f[d.f_gravcomp + b];
            if !grav_disabled && gcomp != 0.0f32 {
                let f_comp = Vec3::new(
                    model_f[d.f_opts] * mass * gcomp,
                    model_f[d.f_opts + 1] * mass * gcomp,
                    model_f[d.f_opts + 2] * mass * gcomp,
                );
                let t_comp = Vec3::load_mut(work, base + d.w_xipos + b * 3)
                    .sub(o)
                    .cross(f_comp);
                f0 += t_comp.x;
                f1 += t_comp.y;
                f2 += t_comp.z;
                f3 += f_comp.x;
                f4 += f_comp.y;
                f5 += f_comp.z;
            }
            work[cf_at] = f0;
            work[cf_at + 1] = f1;
            work[cf_at + 2] = f2;
            work[cf_at + 3] = f3;
            work[cf_at + 4] = f4;
            work[cf_at + 5] = f5;
            b += 32;
        }
        sync_cube();

        if d.max_depth > 1 {
            let mut step = 0usize;
            while step < d.max_depth - 1 {
                let parent_lv = d.max_depth - 1 - step;
                let ls = model_u[d.u_level_ptr + parent_lv] as usize;
                let le = model_u[d.u_level_ptr + parent_lv + 1] as usize;
                let total = (le - ls) * 6;
                let mut idx = lane;
                while idx < total {
                    let p = model_u[d.u_level_bodies + ls + (idx / 6)] as usize;
                    let m = idx % 6;
                    let cs = model_u[d.u_child_ptr + p] as usize;
                    let ce = model_u[d.u_child_ptr + p + 1] as usize;
                    if cs < ce {
                        let mut acc = work[base + d.w_cfrc + p * 6 + m];
                        let mut ci = cs;
                        while ci < ce {
                            let child = model_u[d.u_child_ids + ci] as usize;
                            acc += work[base + d.w_cfrc + child * 6 + m];
                            ci += 1;
                        }
                        work[base + d.w_cfrc + p * 6 + m] = acc;
                    }
                    idx += 32;
                }
                sync_cube();
                step += 1;
            }
        }

        let mut i = lane;
        while i < d.nv {
            let body = model_u[d.u_dof_body + i] as usize;
            let mut s = 0.0f32;
            let mut m = 0usize;
            while m < 6 {
                s += work[base + d.w_cdof + i * 6 + m] * work[base + d.w_cfrc + body * 6 + m];
                m += 1;
            }
            mat[mat_base + d.m_bias + i] = s;
            i += 32;
        }
    }

    // 4. 32-lane parallel world-frame geom poses.
    let mut g = lane;
    while g < d.ngeom {
        let gb = model_u[d.u_geom_body + g] as usize;
        let xb = Vec3::load_mut(work, base + d.w_xpos + gb * 3);
        let qb = Quat::load_mut(work, base + d.w_xquat + gb * 4);
        let gp = xb.add(qb.rotate(Vec3::load(model_f, d.f_geom_pos + g * 3)));
        let gq = qb.mul(Quat::load(model_f, d.f_geom_quat + g * 4));
        gp.store(work, base + d.w_gpos + g * 3);
        store_mat3_from_quat(gq, work, base + d.w_gmat + g * 9);
        g += 32;
    }
    sync_cube();
}
