//! Reverse-mode VJP substep stage 2b: dual reverse-RNEA and contact/actuator/kinematic adjoints.

use cubecl::prelude::*;
use surprise_kernel::math::{Quat, Vec3};

use super::dims::{
    ForestDims, GEOM_BOX_TERRAIN, GEOM_CYLINDER, GEOM_HFIELD, GEOM_PLANE, GEOM_SPHERE, JTYPE_BALL,
    JTYPE_FREE, JTYPE_HINGE, NONE_U32,
};
use super::linalg::{joint_dof_width, mat3_col, spatial_origin_work};
use super::physics_eval::{
    eval_dimp_dpos_gpu, eval_muscle_bias_gpu, eval_muscle_gain_gpu, eval_tendon_gpu,
};

#[cube]
fn r_get(
    mat: &mut [f32],
    work: &mut [f32],
    s_at: usize,
    w_at: usize,
    #[comptime] use_sh: bool,
) -> f32 {
    if use_sh { mat[s_at] } else { work[w_at] }
}

#[cube]
fn r_set(
    mat: &mut [f32],
    work: &mut [f32],
    s_at: usize,
    w_at: usize,
    v: f32,
    #[comptime] use_sh: bool,
) {
    if use_sh {
        mat[s_at] = v;
    } else {
        work[w_at] = v;
    }
}

#[cube]
fn r_add(
    mat: &mut [f32],
    work: &mut [f32],
    s_at: usize,
    w_at: usize,
    v: f32,
    #[comptime] use_sh: bool,
) {
    if use_sh {
        mat[s_at] = mat[s_at] + v;
    } else {
        work[w_at] = work[w_at] + v;
    }
}

#[cube]
fn r_vec3(
    mat: &mut [f32],
    work: &mut [f32],
    s_at: usize,
    w_at: usize,
    #[comptime] use_sh: bool,
) -> Vec3 {
    if use_sh {
        Vec3::load_mut(mat, s_at)
    } else {
        Vec3::load_mut(work, w_at)
    }
}

/// Analytical reverse-mode RNEA helper accumulating into `(bar_xpos, bar_trq, bar_v)`.
///
/// Differentiates `Σ_d (-lam[d]) * RNEA(q, v_eff, a_eff)[d]` where `use_vel_grav`
/// selects whether `v_eff = qvel_in` and gravity are active (true for `lam1`,
/// false for `lam2` where `M(q)(qacc - qacc_con)` has `v = 0, g = 0`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn accumulate_vjp_rnea(
    model_u: &[u32],
    model_f: &[f32],
    qvel_in: &mut [f32],
    v_off: usize,
    a_at: usize,
    lam_at: usize,
    mass_scale: f32,
    work: &mut [f32],
    base: usize,
    bar_v: &mut [f32],
    bv_off: usize,
    lane: usize,
    #[comptime] use_vel_grav: bool,
    #[comptime] d: ForestDims,
) {
    let sh = d.use_rnea_shared;
    // 1a. 32-lane level-parallel forward RNEA cacc for `(v_eff, a_eff)`.
    let grav_disabled = (d.disableflags & (1u32 << 6u32)) != 0u32;
    if lane < 6 {
        let mut v = 0.0f32;
        if use_vel_grav && !grav_disabled && lane >= 3 {
            v = -model_f[d.f_opts + (lane - 3)];
        }
        r_set(
            qvel_in,
            work,
            d.r_cacc + lane,
            base + d.w_cacc + lane,
            v,
            sh,
        );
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
            let mut a_val = r_get(
                qvel_in,
                work,
                d.r_cacc + p * 6 + m,
                base + d.w_cacc + p * 6 + m,
                sh,
            );
            let mut k = 0usize;
            while k < width {
                a_val += work[base + d.w_cdof + (da + k) * 6 + m] * work[a_at + da + k];
                if use_vel_grav {
                    a_val += work[base + d.w_cdof_dot + (da + k) * 6 + m] * qvel_in[v_off + da + k];
                }
                k += 1;
            }
            r_set(
                qvel_in,
                work,
                d.r_cacc + b * 6 + m,
                base + d.w_cacc + b * 6 + m,
                a_val,
                sh,
            );
            idx += 32;
        }
        sync_cube();
        lv += 1;
    }

    // 1b. 32-lane parallel per-body cfrc[b] = I_b * cacc[b] + [cvel[b] x_f (I_b * cvel[b])].
    let mut b = 1usize + lane;
    while b < d.nb {
        let ci_at = base + d.w_cinert + b * 10;
        let ca_s = d.r_cacc + b * 6;
        let ca_w = base + d.w_cacc + b * 6;
        let cf_s = d.r_cfrc + b * 6;
        let cf_w = base + d.w_cfrc + b * 6;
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

        let awx = r_get(qvel_in, work, ca_s, ca_w, sh);
        let awy = r_get(qvel_in, work, ca_s + 1, ca_w + 1, sh);
        let awz = r_get(qvel_in, work, ca_s + 2, ca_w + 2, sh);
        let avx = r_get(qvel_in, work, ca_s + 3, ca_w + 3, sh);
        let avy = r_get(qvel_in, work, ca_s + 4, ca_w + 4, sh);
        let avz = r_get(qvel_in, work, ca_s + 5, ca_w + 5, sh);
        let mut f0 = ixx * awx + ixy * awy + ixz * awz + (hy * avz - hz * avy);
        let mut f1 = ixy * awx + iyy * awy + iyz * awz + (hz * avx - hx * avz);
        let mut f2 = ixz * awx + iyz * awy + izz * awz + (hx * avy - hy * avx);
        let mut f3 = (awy * hz - awz * hy) + mass * avx;
        let mut f4 = (awz * hx - awx * hz) + mass * avy;
        let mut f5 = (awx * hy - awy * hx) + mass * avz;

        if use_vel_grav {
            let cv_at = base + d.w_cvel + b * 6;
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
            f0 += xf_tau.x;
            f1 += xf_tau.y;
            f2 += xf_tau.z;
            f3 += xf_lin.x;
            f4 += xf_lin.y;
            f5 += xf_lin.z;
        }
        r_set(qvel_in, work, cf_s, cf_w, f0, sh);
        r_set(qvel_in, work, cf_s + 1, cf_w + 1, f1, sh);
        r_set(qvel_in, work, cf_s + 2, cf_w + 2, f2, sh);
        r_set(qvel_in, work, cf_s + 3, cf_w + 3, f3, sh);
        r_set(qvel_in, work, cf_s + 4, cf_w + 4, f4, sh);
        r_set(qvel_in, work, cf_s + 5, cf_w + 5, f5, sh);
        b += 32;
    }
    sync_cube();

    // 1c. 32-lane level-parallel leaves-to-root cfrc accumulation.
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
                    let mut acc = r_get(
                        qvel_in,
                        work,
                        d.r_cfrc + p * 6 + m,
                        base + d.w_cfrc + p * 6 + m,
                        sh,
                    );
                    let mut ci = cs;
                    while ci < ce {
                        let child = model_u[d.u_child_ids + ci] as usize;
                        acc += r_get(
                            qvel_in,
                            work,
                            d.r_cfrc + child * 6 + m,
                            base + d.w_cfrc + child * 6 + m,
                            sh,
                        );
                        ci += 1;
                    }
                    r_set(
                        qvel_in,
                        work,
                        d.r_cfrc + p * 6 + m,
                        base + d.w_cfrc + p * 6 + m,
                        acc,
                        sh,
                    );
                }
                idx += 32;
            }
            sync_cube();
            step += 1;
        }
    }

    // 2a. 32-lane level-parallel root-to-leaves `bar_cfrc[b]` & `bar_cdof[d]`.
    if lane < 6 {
        r_set(
            qvel_in,
            work,
            d.r_bar_cfrc + lane,
            base + d.w_bar_cfrc + lane,
            0.0f32,
            sh,
        );
        r_set(
            qvel_in,
            work,
            d.r_bar_cacc + lane,
            base + d.w_bar_cacc + lane,
            0.0f32,
            sh,
        );
        r_set(
            qvel_in,
            work,
            d.r_bar_cvel + lane,
            base + d.w_bar_cvel + lane,
            0.0f32,
            sh,
        );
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
            let mut bf = r_get(
                qvel_in,
                work,
                d.r_bar_cfrc + p * 6 + m,
                base + d.w_bar_cfrc + p * 6 + m,
                sh,
            );
            let cfrc_bm = r_get(
                qvel_in,
                work,
                d.r_cfrc + b * 6 + m,
                base + d.w_cfrc + b * 6 + m,
                sh,
            );
            let mut k = 0usize;
            while k < width {
                let w_tau = -work[lam_at + da + k];
                bf += w_tau * work[base + d.w_cdof + (da + k) * 6 + m];
                work[base + d.w_bar_cdof + (da + k) * 6 + m] =
                    work[base + d.w_bar_cdof + (da + k) * 6 + m] + (w_tau * cfrc_bm);
                k += 1;
            }
            r_set(
                qvel_in,
                work,
                d.r_bar_cfrc + b * 6 + m,
                base + d.w_bar_cfrc + b * 6 + m,
                bf,
                sh,
            );
            r_set(
                qvel_in,
                work,
                d.r_bar_cvel + b * 6 + m,
                base + d.w_bar_cvel + b * 6 + m,
                0.0f32,
                sh,
            );
            idx += 32;
        }
        sync_cube();
        lv += 1;
    }

    // 2b. 32-lane parallel per-body spatial inertia adjoint -> bar_cacc, bar_cvel, bar_xpos, bar_trq.
    let o = spatial_origin_work(work, base, d);
    let mut b = 1usize + lane;
    while b < d.nb {
        let ci_at = base + d.w_cinert + b * 10;
        let bf_s = d.r_bar_cfrc + b * 6;
        let bf_w = base + d.w_bar_cfrc + b * 6;
        let ca_s = d.r_cacc + b * 6;
        let ca_w = base + d.w_cacc + b * 6;
        let bca_s = d.r_bar_cacc + b * 6;
        let bca_w = base + d.w_bar_cacc + b * 6;
        let bcv_s = d.r_bar_cvel + b * 6;
        let bcv_w = base + d.w_bar_cvel + b * 6;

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

        let uw = r_vec3(qvel_in, work, bf_s, bf_w, sh);
        let uv = r_vec3(qvel_in, work, bf_s + 3, bf_w + 3, sh);
        r_set(
            qvel_in,
            work,
            bca_s,
            bca_w,
            ixx * uw.x + ixy * uw.y + ixz * uw.z + (hy * uv.z - hz * uv.y),
            sh,
        );
        r_set(
            qvel_in,
            work,
            bca_s + 1,
            bca_w + 1,
            ixy * uw.x + iyy * uw.y + iyz * uw.z + (hz * uv.x - hx * uv.z),
            sh,
        );
        r_set(
            qvel_in,
            work,
            bca_s + 2,
            bca_w + 2,
            ixz * uw.x + iyz * uw.y + izz * uw.z + (hx * uv.y - hy * uv.x),
            sh,
        );
        r_set(
            qvel_in,
            work,
            bca_s + 3,
            bca_w + 3,
            (uw.y * hz - uw.z * hy) + mass * uv.x,
            sh,
        );
        r_set(
            qvel_in,
            work,
            bca_s + 4,
            bca_w + 4,
            (uw.z * hx - uw.x * hz) + mass * uv.y,
            sh,
        );
        r_set(
            qvel_in,
            work,
            bca_s + 5,
            bca_w + 5,
            (uw.x * hy - uw.y * hx) + mass * uv.z,
            sh,
        );

        // Differentiate `bf^T I_b(c, R) cacc[b]` w.r.t. `(xipos[b], ximat[b])`.
        let xip = Vec3::load_mut(work, base + d.w_xipos + b * 3);
        let xb = Vec3::load_mut(work, base + d.w_xpos + b * 3);
        let r_at = base + d.w_ximat + b * 9;
        let in0 = model_f[d.f_inert + b * 3] * mass_scale;
        let in1 = model_f[d.f_inert + b * 3 + 1] * mass_scale;
        let in2 = model_f[d.f_inert + b * 3 + 2] * mass_scale;

        let zw = r_vec3(qvel_in, work, ca_s, ca_w, sh);
        let zv = r_vec3(qvel_in, work, ca_s + 3, ca_w + 3, sh);
        let xip_rel = xip.sub(o);
        let pu = uv.add(uw.cross(xip_rel));
        let pz = zv.add(zw.cross(xip_rel));
        let mut bar_xip = pz.cross(uw).add(pu.cross(zw)).scale(mass);
        let r0 = mat3_col(work, r_at, 0);
        let r1 = mat3_col(work, r_at, 1);
        let r2 = mat3_col(work, r_at, 2);
        let mut bar_trq_i = r0
            .cross(uw)
            .scale(in0 * zw.dot(r0))
            .add(r0.cross(zw).scale(in0 * uw.dot(r0)))
            .add(r1.cross(uw).scale(in1 * zw.dot(r1)))
            .add(r1.cross(zw).scale(in1 * uw.dot(r1)))
            .add(r2.cross(uw).scale(in2 * zw.dot(r2)))
            .add(r2.cross(zw).scale(in2 * uw.dot(r2)));

        if use_vel_grav {
            let cv_at = base + d.w_cvel + b * 6;
            let vw = Vec3::load_mut(work, cv_at);
            let vv = Vec3::load_mut(work, cv_at + 3);
            let pm0 = ixx * vw.x + ixy * vw.y + ixz * vw.z + (hy * vv.z - hz * vv.y);
            let pm1 = ixy * vw.x + iyy * vw.y + iyz * vw.z + (hz * vv.x - hx * vv.z);
            let pm2 = ixz * vw.x + iyz * vw.y + izz * vw.z + (hx * vv.y - hy * vv.x);
            let pm3 = (vw.y * hz - vw.z * hy) + mass * vv.x;
            let pm4 = (vw.z * hx - vw.x * hz) + mass * vv.y;
            let pm5 = (vw.x * hy - vw.y * hx) + mass * vv.z;
            let p_tau = Vec3::new(pm0, pm1, pm2);
            let p_lin = Vec3::new(pm3, pm4, pm5);
            let bvw = p_tau.cross(uw).add(p_lin.cross(uv));
            let bvv = p_lin.cross(uw);
            let bpm_w = uw.cross(vw);
            let bpm_v = uv.cross(vw).add(uw.cross(vv));
            r_set(
                qvel_in,
                work,
                bcv_s,
                bcv_w,
                ixx * bpm_w.x
                    + ixy * bpm_w.y
                    + ixz * bpm_w.z
                    + (hy * bpm_v.z - hz * bpm_v.y)
                    + bvw.x,
                sh,
            );
            r_set(
                qvel_in,
                work,
                bcv_s + 1,
                bcv_w + 1,
                ixy * bpm_w.x
                    + iyy * bpm_w.y
                    + iyz * bpm_w.z
                    + (hz * bpm_v.x - hx * bpm_v.z)
                    + bvw.y,
                sh,
            );
            r_set(
                qvel_in,
                work,
                bcv_s + 2,
                bcv_w + 2,
                ixz * bpm_w.x
                    + iyz * bpm_w.y
                    + izz * bpm_w.z
                    + (hx * bpm_v.y - hy * bpm_v.x)
                    + bvw.z,
                sh,
            );
            r_set(
                qvel_in,
                work,
                bcv_s + 3,
                bcv_w + 3,
                (bpm_w.y * hz - bpm_w.z * hy) + mass * bpm_v.x + bvv.x,
                sh,
            );
            r_set(
                qvel_in,
                work,
                bcv_s + 4,
                bcv_w + 4,
                (bpm_w.z * hx - bpm_w.x * hz) + mass * bpm_v.y + bvv.y,
                sh,
            );
            r_set(
                qvel_in,
                work,
                bcv_s + 5,
                bcv_w + 5,
                (bpm_w.x * hy - bpm_w.y * hx) + mass * bpm_v.z + bvv.z,
                sh,
            );

            let pu2 = bpm_v.add(bpm_w.cross(xip_rel));
            let pz2 = vv.add(vw.cross(xip_rel));
            bar_xip = bar_xip.add(pz2.cross(bpm_w).add(pu2.cross(vw)).scale(mass));
            bar_trq_i = bar_trq_i
                .add(r0.cross(bpm_w).scale(in0 * vw.dot(r0)))
                .add(r0.cross(vw).scale(in0 * bpm_w.dot(r0)))
                .add(r1.cross(bpm_w).scale(in1 * vw.dot(r1)))
                .add(r1.cross(vw).scale(in1 * bpm_w.dot(r1)))
                .add(r2.cross(bpm_w).scale(in2 * vw.dot(r2)))
                .add(r2.cross(vw).scale(in2 * bpm_w.dot(r2)));
        }

        let old_bx = Vec3::load_mut(work, base + d.w_bar_xpos + b * 3);
        let old_bt = Vec3::load_mut(work, base + d.w_bar_trq + b * 3);
        old_bx.add(bar_xip).store(work, base + d.w_bar_xpos + b * 3);
        old_bt
            .add(xip.sub(xb).cross(bar_xip))
            .add(bar_trq_i)
            .store(work, base + d.w_bar_trq + b * 3);
        b += 32;
    }
    sync_cube();

    // 3. 32-lane level-parallel leaves-to-root propagation of `bar_cacc` and `bar_cvel`.
    if d.max_depth >= 1 {
        let mut step = 0usize;
        while step < d.max_depth {
            let lv = d.max_depth - step;
            let ls = model_u[d.u_level_ptr + lv] as usize;
            let le = model_u[d.u_level_ptr + lv + 1] as usize;
            let mut idx = ls + lane;
            while idx < le {
                let body = model_u[d.u_level_bodies + idx] as usize;
                let p = model_u[d.u_parent + body] as usize;
                let jt = model_u[d.u_jtype + body];
                let da = model_u[d.u_dadr + body] as usize;
                let width = joint_dof_width(jt, d.has_ball);
                let bca_s = d.r_bar_cacc + body * 6;
                let bca_w = base + d.w_bar_cacc + body * 6;
                let bcv_s = d.r_bar_cvel + body * 6;
                let bcv_w = base + d.w_bar_cvel + body * 6;

                let mut dm1_w_sum = Vec3::zero();
                let mut dm1_v_sum = Vec3::zero();
                let mut k = 0usize;
                while k < width {
                    let dof = da + k;
                    let a_val = work[a_at + dof];
                    let mut m = 0usize;
                    while m < 6 {
                        let bca_m = r_get(qvel_in, work, bca_s + m, bca_w + m, sh);
                        work[base + d.w_bar_cdof + dof * 6 + m] =
                            work[base + d.w_bar_cdof + dof * 6 + m] + (a_val * bca_m);
                        if use_vel_grav {
                            let bcv_m = r_get(qvel_in, work, bcv_s + m, bcv_w + m, sh);
                            work[base + d.w_bar_cdof + dof * 6 + m] = work
                                [base + d.w_bar_cdof + dof * 6 + m]
                                + (qvel_in[v_off + dof] * bcv_m);
                        }
                        m += 1;
                    }
                    if use_vel_grav {
                        let mut dv = 0.0f32;
                        let mut m = 0usize;
                        while m < 6 {
                            let bca_m = r_get(qvel_in, work, bca_s + m, bca_w + m, sh);
                            let bcv_m = r_get(qvel_in, work, bcv_s + m, bcv_w + m, sh);
                            dv += bca_m * work[base + d.w_cdof_dot + dof * 6 + m]
                                + bcv_m * work[base + d.w_cdof + dof * 6 + m];
                            m += 1;
                        }
                        bar_v[bv_off + dof] = bar_v[bv_off + dof] + (dv);

                        let qd = qvel_in[v_off + dof];
                        let bcw = r_vec3(qvel_in, work, bca_s, bca_w, sh).scale(qd);
                        let bcv = r_vec3(qvel_in, work, bca_s + 3, bca_w + 3, sh).scale(qd);
                        if jt == JTYPE_FREE {
                            if k >= 3 {
                                let w_d = Vec3::load_mut(work, base + d.w_cdof + dof * 6);
                                let v_lin = Vec3::load_mut(qvel_in, v_off + da);
                                let d_vlin = w_d.cross(bcv);
                                bar_v[bv_off + da] = bar_v[bv_off + da] + (d_vlin.x);
                                bar_v[bv_off + da + 1] = bar_v[bv_off + da + 1] + (d_vlin.y);
                                bar_v[bv_off + da + 2] = bar_v[bv_off + da + 2] + (d_vlin.z);
                                let d_wd = bcv.cross(v_lin);
                                work[base + d.w_bar_cdof + dof * 6] =
                                    work[base + d.w_bar_cdof + dof * 6] + (d_wd.x);
                                work[base + d.w_bar_cdof + dof * 6 + 1] =
                                    work[base + d.w_bar_cdof + dof * 6 + 1] + (d_wd.y);
                                work[base + d.w_bar_cdof + dof * 6 + 2] =
                                    work[base + d.w_bar_cdof + dof * 6 + 2] + (d_wd.z);
                            }
                        } else {
                            let wp = Vec3::load_mut(work, base + d.w_cvel + p * 6);
                            let vp = Vec3::load_mut(work, base + d.w_cvel + p * 6 + 3);
                            let w2 = Vec3::load_mut(work, base + d.w_cdof + dof * 6);
                            let v2 = Vec3::load_mut(work, base + d.w_cdof + dof * 6 + 3);
                            dm1_w_sum = dm1_w_sum.add(w2.cross(bcw).add(v2.cross(bcv)));
                            dm1_v_sum = dm1_v_sum.add(w2.cross(bcv));

                            let dm2_w = bcw.cross(wp).add(bcv.cross(vp));
                            let dm2_v = bcv.cross(wp);
                            work[base + d.w_bar_cdof + dof * 6] =
                                work[base + d.w_bar_cdof + dof * 6] + (dm2_w.x);
                            work[base + d.w_bar_cdof + dof * 6 + 1] =
                                work[base + d.w_bar_cdof + dof * 6 + 1] + (dm2_w.y);
                            work[base + d.w_bar_cdof + dof * 6 + 2] =
                                work[base + d.w_bar_cdof + dof * 6 + 2] + (dm2_w.z);
                            work[base + d.w_bar_cdof + dof * 6 + 3] =
                                work[base + d.w_bar_cdof + dof * 6 + 3] + (dm2_v.x);
                            work[base + d.w_bar_cdof + dof * 6 + 4] =
                                work[base + d.w_bar_cdof + dof * 6 + 4] + (dm2_v.y);
                            work[base + d.w_bar_cdof + dof * 6 + 5] =
                                work[base + d.w_bar_cdof + dof * 6 + 5] + (dm2_v.z);
                        }
                    }
                    k += 1;
                }
                if use_vel_grav && p > 0 && jt != JTYPE_FREE {
                    r_add(qvel_in, work, bcv_s, bcv_w, dm1_w_sum.x, sh);
                    r_add(qvel_in, work, bcv_s + 1, bcv_w + 1, dm1_w_sum.y, sh);
                    r_add(qvel_in, work, bcv_s + 2, bcv_w + 2, dm1_w_sum.z, sh);
                    r_add(qvel_in, work, bcv_s + 3, bcv_w + 3, dm1_v_sum.x, sh);
                    r_add(qvel_in, work, bcv_s + 4, bcv_w + 4, dm1_v_sum.y, sh);
                    r_add(qvel_in, work, bcv_s + 5, bcv_w + 5, dm1_v_sum.z, sh);
                }
                idx += 32;
            }
            sync_cube();
            // 3b. Parents at `lv - 1` gather children's `bar_cacc` & `bar_cvel` lock-free.
            if lv > 1 {
                let parent_lv = lv - 1;
                let pls = model_u[d.u_level_ptr + parent_lv] as usize;
                let ple = model_u[d.u_level_ptr + parent_lv + 1] as usize;
                let total = (ple - pls) * 6;
                let mut pidx = lane;
                while pidx < total {
                    let p = model_u[d.u_level_bodies + pls + (pidx / 6)] as usize;
                    let m = pidx % 6;
                    let cs = model_u[d.u_child_ptr + p] as usize;
                    let ce = model_u[d.u_child_ptr + p + 1] as usize;
                    if cs < ce {
                        let mut acc_a = r_get(
                            qvel_in,
                            work,
                            d.r_bar_cacc + p * 6 + m,
                            base + d.w_bar_cacc + p * 6 + m,
                            sh,
                        );
                        let mut acc_v = r_get(
                            qvel_in,
                            work,
                            d.r_bar_cvel + p * 6 + m,
                            base + d.w_bar_cvel + p * 6 + m,
                            sh,
                        );
                        let mut ci = cs;
                        while ci < ce {
                            let child = model_u[d.u_child_ids + ci] as usize;
                            acc_a += r_get(
                                qvel_in,
                                work,
                                d.r_bar_cacc + child * 6 + m,
                                base + d.w_bar_cacc + child * 6 + m,
                                sh,
                            );
                            if use_vel_grav {
                                acc_v += r_get(
                                    qvel_in,
                                    work,
                                    d.r_bar_cvel + child * 6 + m,
                                    base + d.w_bar_cvel + child * 6 + m,
                                    sh,
                                );
                            }
                            ci += 1;
                        }
                        r_set(
                            qvel_in,
                            work,
                            d.r_bar_cacc + p * 6 + m,
                            base + d.w_bar_cacc + p * 6 + m,
                            acc_a,
                            sh,
                        );
                        if use_vel_grav {
                            r_set(
                                qvel_in,
                                work,
                                d.r_bar_cvel + p * 6 + m,
                                base + d.w_bar_cvel + p * 6 + m,
                                acc_v,
                                sh,
                            );
                        }
                    }
                    pidx += 32;
                }
                sync_cube();
            }
            step += 1;
        }
    }
}

/// Stage 2b of a reverse-mode VJP substep: actuator/passive VJP, dual reverse-RNEA adjoints,
/// active contact/limit/equality/tendon VJP, and leaves-to-root kinematic propagation.
/// Requires ZERO Hessian/mass matrices in Shared (`140 B` for G1 -> max 8 TG/core occupancy).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_forest_substep_vjp_rnea(
    model_u: &[u32],
    model_f: &[f32],
    tape_buf: &[f32],
    friction: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat: &mut [f32],
    mat_base: usize,
    v_sh_off: usize,
    bar_qpos_in: &mut [f32],
    bar_qvel_in: &mut [f32],
    bar_ctrl_acc: &mut [f32],
    w: usize,
    lane: usize,
    substep: u32,
    #[comptime] d: ForestDims,
) {
    let base = w * d.work_vjp_stride;
    let q_off = w * d.nq;
    let v_off = w * d.nv;
    let u_off = w * d.nu;
    let dr_off = w * 6;
    let mass_scale = dr_params[dr_off];
    let kp_scale = dr_params[dr_off + 1];
    let kv_scale = dr_params[dr_off + 2];
    let motor_strength = dr_params[dr_off + 3];
    let jfric_scale = dr_params[dr_off + 4];
    let fric_scale = friction[w];

    let t_at = (w * d.substeps + (substep as usize)) * d.tape_stride;
    let t_qpos = t_at;
    let t_qvel = t_qpos + d.nq;
    let t_ctrl = t_qvel + d.nv;

    if d.has_tendon {
        let mut i = lane;
        while i < d.nq {
            mat[mat_base + d.m_q_cur + i] = tape_buf[t_qpos + i];
            i += 32;
        }
    }
    let mut i = lane;
    while i < d.nv {
        mat[v_sh_off + i] = tape_buf[t_qvel + i];
        i += 32;
    }
    sync_cube();

    let nrow = work[base + d.w_handoff_aux] as usize;
    let passive_disabled = (d.disableflags & (1u32 << 5u32)) != 0u32;
    let eulerdamp_disabled = (d.disableflags & (1u32 << 16u32)) != 0u32;
    let implicit_damp = (d.integrator == 3u32) || (d.integrator == 0u32 && !eulerdamp_disabled);

    // 3. 32-lane parallel analytical actuator & passive force VJPs -> bar_ctrl_acc, bar_qpos_in, bar_qvel_in.
    let act_disabled = (d.disableflags & (1u32 << 10u32)) != 0u32;
    let clampctrl_disabled = (d.disableflags & (1u32 << 7u32)) != 0u32;
    let mut i = lane;
    while i < d.nv {
        let l1 = work[base + d.w_lam1 + i];
        if !passive_disabled {
            bar_qvel_in[v_off + i] =
                bar_qvel_in[v_off + i] - ((model_f[d.f_damping + i] * jfric_scale) * l1);
        }
        let act_id = model_u[d.u_act_idx + i];
        if !act_disabled && act_id != NONE_U32 {
            let flags = model_u[d.u_act_flags + i];
            let qa = model_u[d.u_act_qadr + i] as usize;
            let raw_u = tape_buf[t_ctrl + (act_id as usize)];
            let mut ctrl_sat = false;
            let mut u = raw_u;
            if (flags & 1u32) != 0u32 && !clampctrl_disabled {
                let lo = model_f[d.f_act_ctrlr + i * 2];
                let hi = model_f[d.f_act_ctrlr + i * 2 + 1];
                if raw_u < lo || raw_u > hi {
                    ctrl_sat = true;
                }
                u = min(max(raw_u, lo), hi);
            }
            let gear = model_f[d.f_act_gear + i];
            let gain = model_f[d.f_act_kp + i] * kp_scale;
            let kq = model_f[d.f_act_kq + i] * kp_scale;
            let kv = model_f[d.f_act_kv + i] * kv_scale;
            let mut raw_force = gain * u;
            if (flags & 8u32) != 0u32 {
                raw_force -= kq * (gear * tape_buf[t_qpos + qa]);
                raw_force -= kv * (gear * tape_buf[t_qvel + i]);
            }
            let mut force_sat = false;
            if (flags & 2u32) != 0u32 {
                let lo = model_f[d.f_act_afrc + i * 2] * motor_strength;
                let hi = model_f[d.f_act_afrc + i * 2 + 1] * motor_strength;
                if raw_force < lo || raw_force > hi {
                    force_sat = true;
                }
                raw_force = min(max(raw_force, lo), hi);
            }
            let raw_tau = gear * raw_force;
            if (flags & 4u32) != 0u32 {
                let lo = model_f[d.f_act_frclim + i * 2] * motor_strength;
                let hi = model_f[d.f_act_frclim + i * 2 + 1] * motor_strength;
                if raw_tau < lo || raw_tau > hi {
                    force_sat = true;
                }
            }
            if !force_sat {
                if !ctrl_sat {
                    bar_ctrl_acc[u_off + (act_id as usize)] =
                        bar_ctrl_acc[u_off + (act_id as usize)] + (gear * gain * l1);
                }
                if (flags & 8u32) != 0u32 {
                    bar_qpos_in[q_off + qa] = bar_qpos_in[q_off + qa] - (gear * gear * kq * l1);
                    bar_qvel_in[v_off + i] = bar_qvel_in[v_off + i] - (gear * gear * kv * l1);
                }
            }
        }
        i += 32;
    }
    // Extra (tendon/muscle) actuator analytical VJP -> bar_ctrl_acc.
    if (d.has_tendon || d.has_muscle) && d.n_extra_act > 0 && !act_disabled && lane == 0 {
        let mut xa = 0usize;
        while xa < d.n_extra_act {
            let act_id = model_u[d.u_xact_meta + xa * 6] as usize;
            let trntype = model_u[d.u_xact_meta + xa * 6 + 1];
            let target = model_u[d.u_xact_meta + xa * 6 + 2];
            let gtype = model_u[d.u_xact_meta + xa * 6 + 3];
            let btype = model_u[d.u_xact_meta + xa * 6 + 4];
            let aflags = model_u[d.u_xact_meta + xa * 6 + 5];
            let p_at = d.f_xact_prm + xa * 25;
            let gear = model_f[p_at];
            let raw_u = tape_buf[t_ctrl + act_id];
            let mut u = raw_u;
            let mut ctrl_sat = false;
            if (aflags & 1u32) != 0u32 && !clampctrl_disabled {
                let lo = model_f[p_at + 1];
                let hi = model_f[p_at + 2];
                if raw_u < lo || raw_u > hi {
                    ctrl_sat = true;
                }
                u = min(max(raw_u, lo), hi);
            }
            if gtype == 2u32 {
                if u < 0.0f32 || u > 1.0f32 {
                    ctrl_sat = true;
                }
                u = min(max(u, 0.0f32), 1.0f32);
            }
            let lr0 = model_f[p_at + 5];
            let lr1 = model_f[p_at + 6];
            let gp_at = p_at + 7;
            let bp_at = p_at + 16;

            let mut length = 0.0f32;
            let mut velocity = 0.0f32;
            let mut j_lam = 0.0f32;
            let mut valid = false;
            if trntype == 3u32 && target != NONE_U32 && d.has_tendon {
                let tv = eval_tendon_gpu(
                    model_u,
                    model_f,
                    mat,
                    mat_base,
                    work,
                    base,
                    target as usize,
                    d,
                );
                length = gear * tv.x;
                velocity = gear * tv.y;
                let mut k = 0usize;
                while k < d.nv {
                    j_lam += work[base + d.w_t_j + k] * work[base + d.w_lam1 + k];
                    k += 1;
                }
                valid = true;
            } else if trntype == 0u32 && target != NONE_U32 {
                let qa = (target >> 16u32) as usize;
                let da = (target & 0xffffu32) as usize;
                length = gear * tape_buf[t_qpos + qa];
                velocity = gear * tape_buf[t_qvel + da];
                j_lam = work[base + d.w_lam1 + da];
                valid = true;
            }
            if valid && !ctrl_sat {
                let mut gain = 0.0f32;
                gain = model_f[gp_at] * kp_scale;
                if gtype == 1u32 {
                    gain = model_f[gp_at]
                        + model_f[gp_at + 1] * length
                        + model_f[gp_at + 2] * velocity;
                } else if gtype == 2u32 {
                    gain = eval_muscle_gain_gpu(model_f, gp_at, lr0, lr1, length, velocity);
                }
                let mut bias = 0.0f32;
                if btype == 1u32 {
                    bias = model_f[bp_at]
                        + (model_f[bp_at + 1] * kp_scale) * length
                        + (model_f[bp_at + 2] * kv_scale) * velocity;
                } else if btype == 2u32 {
                    bias = eval_muscle_bias_gpu(model_f, bp_at, lr0, lr1, length);
                }
                let raw_force = gain * u + bias;
                let mut force_sat = false;
                if (aflags & 2u32) != 0u32
                    && (raw_force < model_f[p_at + 3] * motor_strength
                        || raw_force > model_f[p_at + 4] * motor_strength)
                {
                    force_sat = true;
                }
                if !force_sat {
                    bar_ctrl_acc[u_off + act_id] =
                        bar_ctrl_acc[u_off + act_id] + gear * gain * j_lam;
                }
            }
            xa += 1;
        }
    }

    // 4. 32-lane parallel zeroing of body/cdof cotangent accumulators.
    let mut b = lane;
    while b < d.nb {
        Vec3::zero().store(work, base + d.w_bar_xpos + b * 3);
        Vec3::zero().store(work, base + d.w_bar_trq + b * 3);
        b += 32;
    }
    let mut k = lane;
    while k < d.nv * 6 {
        work[base + d.w_bar_cdof + k] = 0.0f32;
        k += 32;
    }
    sync_cube();

    // 5. 32-lane parallel Reverse-RNEA (reads `qvel` from on-chip Shared `v_sh_off`).
    accumulate_vjp_rnea(
        model_u,
        model_f,
        mat,
        v_sh_off,
        base + d.w_qacc_con,
        base + d.w_lam1,
        mass_scale,
        work,
        base,
        bar_qvel_in,
        v_off,
        lane,
        true,
        d,
    );
    if implicit_damp {
        // Store a_diff = qacc - qacc_con in w_dir.
        let mut i = lane;
        while i < d.nv {
            work[base + d.w_dir + i] = work[base + d.w_qacc + i] - work[base + d.w_qacc_con + i];
            i += 32;
        }
        sync_cube();
        accumulate_vjp_rnea(
            model_u,
            model_f,
            mat,
            v_sh_off,
            base + d.w_dir,
            base + d.w_lam2,
            mass_scale,
            work,
            base,
            bar_qvel_in,
            v_off,
            lane,
            false,
            d,
        );
    }

    // 6. 32-lane parallel analytical active contact & joint-limit VJP.
    //    Reuses dead scratch `cacc`, `cfrc`, `bar_cfrc` (on-chip Shared when `d.use_rnea_shared`)
    //    to accumulate per-body contact wrenches in O(1) per unique contacting body via
    //    ballot-by-body `plane_sum`, then sweeps leaves-to-root ONCE into `bar_cdof`.
    if nrow > 0 || d.has_tendon {
        let sh = d.use_rnea_shared;
        if lane < 6 {
            r_set(
                mat,
                work,
                d.r_bar_cacc + lane,
                base + d.w_v_u1 + lane,
                0.0f32,
                sh,
            );
            r_set(
                mat,
                work,
                d.r_bar_cvel + lane,
                base + d.w_v_u2 + lane,
                0.0f32,
                sh,
            );
        }
        let mut k = lane;
        while k < d.nb * 6 {
            r_set(mat, work, d.r_cacc + k, base + d.w_cacc + k, 0.0f32, sh);
            r_set(mat, work, d.r_cfrc + k, base + d.w_cfrc + k, 0.0f32, sh);
            r_set(
                mat,
                work,
                d.r_bar_cfrc + k,
                base + d.w_bar_cfrc + k,
                0.0f32,
                sh,
            );
            k += 32;
        }
        sync_cube();

        // Precompute spatial motions V_b(qacc_con) (`v_u1` / `r_bar_cacc`) and V_b(lam1) (`v_u2` / `r_bar_cvel`).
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
                let mut v1 = r_get(
                    mat,
                    work,
                    d.r_bar_cacc + p * 6 + m,
                    base + d.w_v_u1 + p * 6 + m,
                    sh,
                );
                let mut v2 = r_get(
                    mat,
                    work,
                    d.r_bar_cvel + p * 6 + m,
                    base + d.w_v_u2 + p * 6 + m,
                    sh,
                );
                let mut k = 0usize;
                while k < width {
                    let cd = work[base + d.w_cdof + (da + k) * 6 + m];
                    v1 += cd * work[base + d.w_qacc_con + da + k];
                    v2 += cd * work[base + d.w_lam1 + da + k];
                    k += 1;
                }
                r_set(
                    mat,
                    work,
                    d.r_bar_cacc + b * 6 + m,
                    base + d.w_v_u1 + b * 6 + m,
                    v1,
                    sh,
                );
                r_set(
                    mat,
                    work,
                    d.r_bar_cvel + b * 6 + m,
                    base + d.w_v_u2 + b * 6 + m,
                    v2,
                    sh,
                );
                idx += 32;
            }
            sync_cube();
            lv += 1;
        }

        let mut lam1_0 = 0.0f32;
        let mut lam1_1 = 0.0f32;
        let mut bv0 = 0.0f32;
        let mut bv1 = 0.0f32;
        if d.nv <= 64usize {
            if lane < d.nv {
                lam1_0 = work[base + d.w_lam1 + lane];
            }
            if lane + 32usize < d.nv {
                lam1_1 = work[base + d.w_lam1 + lane + 32usize];
            }
        }
        let mut any_contact_row = false;
        let mut has_parallel_contact = false;
        let mut r = 0usize;
        while r < nrow {
            let res = work[base + d.w_row_aux + r * 2];
            let bilat = work[base + d.w_row_bilat + r] > 0.5f32;
            if bilat || res < 0.0f32 {
                let j_at = base + d.w_row_j + r * d.nv;
                let dw = work[base + d.w_row_d + r];
                let m_at = base + d.w_row_meta + r * 6;
                let tag = work[m_at];
                let k_val = work[m_at + 2];
                let b_val = work[m_at + 3];
                let imp = work[m_at + 4];
                let pos_pen = work[m_at + 5];

                let mut j_lam_p = 0.0f32;
                if d.nv <= 64usize {
                    let lane1 = lane + 32usize;
                    let mut j0 = 0.0f32;
                    let mut j1 = 0.0f32;
                    if lane < d.nv {
                        j0 = work[j_at + lane];
                        j_lam_p += j0 * lam1_0;
                    }
                    if lane1 < d.nv {
                        j1 = work[j_at + lane1];
                        j_lam_p += j1 * lam1_1;
                    }
                    let j_lam = plane_sum(j_lam_p);
                    let v_coeff = -dw * j_lam * b_val;
                    bv0 += v_coeff * j0;
                    bv1 += v_coeff * j1;
                    j_lam_p = j_lam;
                } else {
                    let mut k = lane;
                    while k < d.nv {
                        let jk = work[j_at + k];
                        mat[mat_base + d.m_row_buf + k] = jk;
                        j_lam_p += jk * work[base + d.w_lam1 + k];
                        k += 32;
                    }
                    let j_lam = plane_sum(j_lam_p);
                    let v_coeff = -dw * j_lam * b_val;
                    let mut k = lane;
                    while k < d.nv {
                        let jk = mat[mat_base + d.m_row_buf + k];
                        if jk != 0.0f32 {
                            bar_qvel_in[v_off + k] = bar_qvel_in[v_off + k] + (v_coeff * jk);
                        }
                        k += 32;
                    }
                    j_lam_p = j_lam;
                }
                let j_lam = j_lam_p;

                if tag >= 0.0f32 {
                    any_contact_row = true;
                    has_parallel_contact = true;
                    if lane == 0 {
                        work[base + d.w_row_aux + r * 2 + 1] = j_lam;
                    }
                } else if d.has_equality && tag <= -19999.5f32 {
                    any_contact_row = true;
                    if lane == 0 {
                        let ei = (-(tag + 20000.0f32) + 0.5f32) as usize;
                        let ax = (work[m_at + 1] + 0.5f32) as usize;
                        let o1 = model_u[d.u_eq_meta + ei * 4 + 2];
                        let o2 = model_u[d.u_eq_meta + ei * 4 + 3];
                        let b1 = o1 as usize;
                        let b2 = if o2 == NONE_U32 { 0usize } else { o2 as usize };
                        let d_at = d.f_eq_data + ei * 11;
                        let xb1 = Vec3::load_mut(work, base + d.w_xpos + b1 * 3);
                        let xb2 = Vec3::load_mut(work, base + d.w_xpos + b2 * 3);
                        let q1 = Quat::load_mut(work, base + d.w_xquat + b1 * 4);
                        let q2 = Quat::load_mut(work, base + d.w_xquat + b2 * 4);
                        let p1 = xb1.add(q1.rotate(Vec3::load(model_f, d_at)));
                        let p2 = xb2.add(q2.rotate(Vec3::load(model_f, d_at + 3)));
                        let err = p1.sub(p2);
                        let mut axis = Vec3::new(0.0f32, 0.0f32, 1.0f32);
                        let mut err_k = err.z;
                        if ax == 0 {
                            axis = Vec3::new(1.0f32, 0.0f32, 0.0f32);
                            err_k = err.x;
                        } else if ax == 1 {
                            axis = Vec3::new(0.0f32, 1.0f32, 0.0f32);
                            err_k = err.y;
                        }

                        let c1 = -dw * j_lam;
                        let c1b = c1 * b_val;
                        let c2 = -dw * res;
                        let o = spatial_origin_work(work, base, d);
                        let tau1 = p1.sub(o).cross(axis);
                        let tau2 = p2.sub(o).cross(axis);
                        if b1 > 0 {
                            let s1 = b1 * 6;
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s1,
                                base + d.w_cacc + s1,
                                c1 * tau1.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s1 + 1,
                                base + d.w_cacc + s1 + 1,
                                c1 * tau1.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s1 + 2,
                                base + d.w_cacc + s1 + 2,
                                c1 * tau1.z,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s1 + 3,
                                base + d.w_cacc + s1 + 3,
                                c1 * axis.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s1 + 4,
                                base + d.w_cacc + s1 + 4,
                                c1 * axis.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s1 + 5,
                                base + d.w_cacc + s1 + 5,
                                c1 * axis.z,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s1,
                                base + d.w_cfrc + s1,
                                c1b * tau1.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s1 + 1,
                                base + d.w_cfrc + s1 + 1,
                                c1b * tau1.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s1 + 2,
                                base + d.w_cfrc + s1 + 2,
                                c1b * tau1.z,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s1 + 3,
                                base + d.w_cfrc + s1 + 3,
                                c1b * axis.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s1 + 4,
                                base + d.w_cfrc + s1 + 4,
                                c1b * axis.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s1 + 5,
                                base + d.w_cfrc + s1 + 5,
                                c1b * axis.z,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s1,
                                base + d.w_bar_cfrc + s1,
                                c2 * tau1.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s1 + 1,
                                base + d.w_bar_cfrc + s1 + 1,
                                c2 * tau1.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s1 + 2,
                                base + d.w_bar_cfrc + s1 + 2,
                                c2 * tau1.z,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s1 + 3,
                                base + d.w_bar_cfrc + s1 + 3,
                                c2 * axis.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s1 + 4,
                                base + d.w_bar_cfrc + s1 + 4,
                                c2 * axis.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s1 + 5,
                                base + d.w_bar_cfrc + s1 + 5,
                                c2 * axis.z,
                                sh,
                            );
                        }
                        if b2 > 0 {
                            let s2 = b2 * 6;
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s2,
                                base + d.w_cacc + s2,
                                -c1 * tau2.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s2 + 1,
                                base + d.w_cacc + s2 + 1,
                                -c1 * tau2.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s2 + 2,
                                base + d.w_cacc + s2 + 2,
                                -c1 * tau2.z,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s2 + 3,
                                base + d.w_cacc + s2 + 3,
                                -c1 * axis.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s2 + 4,
                                base + d.w_cacc + s2 + 4,
                                -c1 * axis.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s2 + 5,
                                base + d.w_cacc + s2 + 5,
                                -c1 * axis.z,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s2,
                                base + d.w_cfrc + s2,
                                -c1b * tau2.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s2 + 1,
                                base + d.w_cfrc + s2 + 1,
                                -c1b * tau2.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s2 + 2,
                                base + d.w_cfrc + s2 + 2,
                                -c1b * tau2.z,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s2 + 3,
                                base + d.w_cfrc + s2 + 3,
                                -c1b * axis.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s2 + 4,
                                base + d.w_cfrc + s2 + 4,
                                -c1b * axis.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s2 + 5,
                                base + d.w_cfrc + s2 + 5,
                                -c1b * axis.z,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s2,
                                base + d.w_bar_cfrc + s2,
                                -c2 * tau2.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s2 + 1,
                                base + d.w_bar_cfrc + s2 + 1,
                                -c2 * tau2.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s2 + 2,
                                base + d.w_bar_cfrc + s2 + 2,
                                -c2 * tau2.z,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s2 + 3,
                                base + d.w_bar_cfrc + s2 + 3,
                                -c2 * axis.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s2 + 4,
                                base + d.w_bar_cfrc + s2 + 4,
                                -c2 * axis.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s2 + 5,
                                base + d.w_bar_cfrc + s2 + 5,
                                -c2 * axis.z,
                                sh,
                            );
                        }

                        let mut f_err = axis.scale(-dw * j_lam * k_val * imp);
                        if pos_pen > 1e-10f32 {
                            let dimp = eval_dimp_dpos_gpu(
                                model_f[d.f_eq_solimp + ei * 5],
                                model_f[d.f_eq_solimp + ei * 5 + 1],
                                model_f[d.f_eq_solimp + ei * 5 + 2],
                                model_f[d.f_eq_solimp + ei * 5 + 3],
                                model_f[d.f_eq_solimp + ei * 5 + 4],
                                pos_pen,
                            );
                            let dd_dimp = dw / max(imp * (1.0f32 - imp), 1e-12f32);
                            let bar_pimp =
                                -dw * j_lam * k_val * err_k * dimp - dd_dimp * dimp * res * j_lam;
                            f_err = f_err.add(err.scale(bar_pimp / pos_pen));
                        }
                        if b1 > 0 {
                            let w1_b1 = r_vec3(
                                mat,
                                work,
                                d.r_bar_cacc + b1 * 6,
                                base + d.w_v_u1 + b1 * 6,
                                sh,
                            )
                            .add(Vec3::load_mut(work, base + d.w_cvel + b1 * 6).scale(b_val));
                            let w2_b1 = r_vec3(
                                mat,
                                work,
                                d.r_bar_cvel + b1 * 6,
                                base + d.w_v_u2 + b1 * 6,
                                sh,
                            );
                            let bar_p1_j =
                                axis.cross(w1_b1).scale(c1).add(axis.cross(w2_b1).scale(c2));
                            let f_pt1 = f_err.add(bar_p1_j);
                            let old_x = Vec3::load_mut(work, base + d.w_bar_xpos + b1 * 3);
                            let old_t = Vec3::load_mut(work, base + d.w_bar_trq + b1 * 3);
                            old_x.add(f_pt1).store(work, base + d.w_bar_xpos + b1 * 3);
                            old_t
                                .add(p1.sub(xb1).cross(f_pt1))
                                .store(work, base + d.w_bar_trq + b1 * 3);
                        }
                        if b2 > 0 {
                            let w1_b2 = r_vec3(
                                mat,
                                work,
                                d.r_bar_cacc + b2 * 6,
                                base + d.w_v_u1 + b2 * 6,
                                sh,
                            )
                            .add(Vec3::load_mut(work, base + d.w_cvel + b2 * 6).scale(b_val));
                            let w2_b2 = r_vec3(
                                mat,
                                work,
                                d.r_bar_cvel + b2 * 6,
                                base + d.w_v_u2 + b2 * 6,
                                sh,
                            );
                            let bar_p2_j = axis
                                .cross(w1_b2)
                                .scale(-c1)
                                .add(axis.cross(w2_b2).scale(-c2));
                            let f_pt2 = bar_p2_j.sub(f_err);
                            let old_x = Vec3::load_mut(work, base + d.w_bar_xpos + b2 * 3);
                            let old_t = Vec3::load_mut(work, base + d.w_bar_trq + b2 * 3);
                            old_x.add(f_pt2).store(work, base + d.w_bar_xpos + b2 * 3);
                            old_t
                                .add(p2.sub(xb2).cross(f_pt2))
                                .store(work, base + d.w_bar_trq + b2 * 3);
                        }
                    }
                } else if tag > -5000.0f32 && tag < 0.0f32 && lane == 0 {
                    let da = (-(tag + 1.0f32) + 0.5f32) as usize;
                    let sign = work[m_at + 1];
                    let dimp = eval_dimp_dpos_gpu(
                        model_f[d.f_jnt_solimp + da * 5],
                        model_f[d.f_jnt_solimp + da * 5 + 1],
                        model_f[d.f_jnt_solimp + da * 5 + 2],
                        model_f[d.f_jnt_solimp + da * 5 + 3],
                        model_f[d.f_jnt_solimp + da * 5 + 4],
                        pos_pen,
                    );
                    let dd_dimp = dw / max(imp * (1.0f32 - imp), 1e-12f32);
                    let bar_pos = dw * j_lam * (-k_val * imp - k_val * pos_pen * dimp)
                        - dd_dimp * dimp * res * j_lam;
                    let body = model_u[d.u_dof_body + da] as usize;
                    let qa = model_u[d.u_qadr + body] as usize;
                    bar_qpos_in[q_off + qa] = bar_qpos_in[q_off + qa] + (bar_pos * sign);
                }
            }
            r += 1;
        }
        if d.nv <= 64usize {
            if lane < d.nv && bv0 != 0.0f32 {
                bar_qvel_in[v_off + lane] = bar_qvel_in[v_off + lane] + bv0;
            }
            let lane1 = lane + 32usize;
            if lane1 < d.nv && bv1 != 0.0f32 {
                bar_qvel_in[v_off + lane1] = bar_qvel_in[v_off + lane1] + bv1;
            }
        }

        // 32-lane parallel active contact derivatives + ballot-by-body `plane_sum` reduction.
        if has_parallel_contact {
            sync_cube();
            let lane_bit = 1u32 << (lane as u32);
            let mut base_r = 0usize;
            while base_r < nrow {
                let rr = base_r + lane;
                let mut b2_u32 = 0u32;
                let mut b1_u32 = 0u32;
                let mut c1 = 0.0f32;
                let mut c1b = 0.0f32;
                let mut c2 = 0.0f32;
                let mut f_tau = Vec3::zero();
                let mut axis = Vec3::zero();
                let mut f_pt2 = Vec3::zero();
                let mut t_pt2 = Vec3::zero();
                let mut f_pt1 = Vec3::zero();
                let mut t_pt1 = Vec3::zero();

                if rr < nrow {
                    let res = work[base + d.w_row_aux + rr * 2];
                    let bilat = work[base + d.w_row_bilat + rr] > 0.5f32;
                    let m_at = base + d.w_row_meta + rr * 6;
                    let tag = work[m_at];
                    if (bilat || res < 0.0f32) && tag >= 0.0f32 {
                        let j_lam = work[base + d.w_row_aux + rr * 2 + 1];
                        let dw = work[base + d.w_row_d + rr];
                        let k_val = work[m_at + 2];
                        let b_val = work[m_at + 3];
                        let imp = work[m_at + 4];
                        let pos_pen = work[m_at + 5];
                        let ci = (tag + 0.5f32) as usize;
                        let fi = (work[m_at + 1] + 0.5f32) as usize;
                        let p = work[base + d.w_con_meta + ci * 4] as usize;
                        let b1 = work[base + d.w_con_meta + ci * 4 + 1] as usize;
                        let b2 = work[base + d.w_con_meta + ci * 4 + 2] as usize;
                        b1_u32 = b1 as u32;
                        b2_u32 = b2 as u32;
                        let cpos = Vec3::load_mut(work, base + d.w_con_pos + ci * 3);
                        let cn = Vec3::load_mut(work, base + d.w_con_norm + ci * 3);
                        let ct1 = Vec3::load_mut(work, base + d.w_con_t1 + ci * 3);
                        let ct2 = Vec3::load_mut(work, base + d.w_con_t2 + ci * 3);
                        let dim = model_u[d.u_pair_dim + p];
                        let mu1 = model_f[d.f_pair_fric + p * 2] * fric_scale;
                        let mu2 = model_f[d.f_pair_fric + p * 2 + 1] * fric_scale;
                        axis = cn;
                        if dim > 1u32 {
                            if fi == 0 {
                                axis = cn.add(ct1.scale(mu1));
                            } else if fi == 1 {
                                axis = cn.sub(ct1.scale(mu1));
                            } else if fi == 2 {
                                axis = cn.add(ct2.scale(mu2));
                            } else {
                                axis = cn.sub(ct2.scale(mu2));
                            }
                        }

                        let dimp = eval_dimp_dpos_gpu(
                            model_f[d.f_pair_solimp + p * 5],
                            model_f[d.f_pair_solimp + p * 5 + 1],
                            model_f[d.f_pair_solimp + p * 5 + 2],
                            model_f[d.f_pair_solimp + p * 5 + 3],
                            model_f[d.f_pair_solimp + p * 5 + 4],
                            pos_pen,
                        );
                        let dd_dimp = dw / max(imp * (1.0f32 - imp), 1e-12f32);
                        let bar_dist = dw * j_lam * (-k_val * imp - k_val * pos_pen * dimp)
                            - dd_dimp * dimp * res * j_lam;

                        c1 = -dw * j_lam;
                        c1b = c1 * b_val;
                        c2 = -dw * res;
                        let o = spatial_origin_work(work, base, d);
                        let cpos_rel = cpos.sub(o);
                        f_tau = cpos_rel.cross(axis);

                        let w1_diff = r_vec3(
                            mat,
                            work,
                            d.r_bar_cacc + b2 * 6,
                            base + d.w_v_u1 + b2 * 6,
                            sh,
                        )
                        .sub(r_vec3(
                            mat,
                            work,
                            d.r_bar_cacc + b1 * 6,
                            base + d.w_v_u1 + b1 * 6,
                            sh,
                        ))
                        .add(
                            Vec3::load_mut(work, base + d.w_cvel + b2 * 6)
                                .sub(Vec3::load_mut(work, base + d.w_cvel + b1 * 6))
                                .scale(b_val),
                        );
                        let w2_diff = r_vec3(
                            mat,
                            work,
                            d.r_bar_cvel + b2 * 6,
                            base + d.w_v_u2 + b2 * 6,
                            sh,
                        )
                        .sub(r_vec3(
                            mat,
                            work,
                            d.r_bar_cvel + b1 * 6,
                            base + d.w_v_u2 + b1 * 6,
                            sh,
                        ));
                        let bar_cpos = axis
                            .cross(w1_diff)
                            .scale(c1)
                            .add(axis.cross(w2_diff).scale(c2));

                        f_pt2 = cn
                            .scale(bar_dist)
                            .add(bar_cpos.sub(cn.scale(0.5f32 * bar_cpos.dot(cn))));
                        if b2 == 0 {
                            f_pt1 = cn
                                .scale(-bar_dist)
                                .add(bar_cpos.sub(cn.scale(0.5f32 * bar_cpos.dot(cn))));
                        } else {
                            f_pt1 = cn.scale(-bar_dist).add(bar_cpos.scale(0.5f32));
                        }
                        if d.has_sphere_cylinder && b1 > 0 && b2 > 0 {
                            let g1 = model_u[d.u_pair_g1 + p] as usize;
                            let g2 = model_u[d.u_pair_g2 + p] as usize;
                            let k1 = model_u[d.u_geom_kind + g1];
                            let k2 = model_u[d.u_geom_kind + g2];
                            if (k1 == GEOM_SPHERE && k2 == GEOM_CYLINDER)
                                || (k1 == GEOM_CYLINDER && k2 == GEOM_SPHERE)
                            {
                                let v1_diff = r_vec3(
                                    mat,
                                    work,
                                    d.r_bar_cacc + b2 * 6 + 3,
                                    base + d.w_v_u1 + b2 * 6 + 3,
                                    sh,
                                )
                                .sub(r_vec3(
                                    mat,
                                    work,
                                    d.r_bar_cacc + b1 * 6 + 3,
                                    base + d.w_v_u1 + b1 * 6 + 3,
                                    sh,
                                ))
                                .add(
                                    Vec3::load_mut(work, base + d.w_cvel + b2 * 6 + 3)
                                        .sub(Vec3::load_mut(work, base + d.w_cvel + b1 * 6 + 3))
                                        .scale(b_val),
                                )
                                .add(w1_diff.cross(cpos_rel));
                                let v2_diff = r_vec3(
                                    mat,
                                    work,
                                    d.r_bar_cvel + b2 * 6 + 3,
                                    base + d.w_v_u2 + b2 * 6 + 3,
                                    sh,
                                )
                                .sub(r_vec3(
                                    mat,
                                    work,
                                    d.r_bar_cvel + b1 * 6 + 3,
                                    base + d.w_v_u2 + b1 * 6 + 3,
                                    sh,
                                ))
                                .add(w2_diff.cross(cpos_rel));
                                let bar_axis = v1_diff.scale(c1).add(v2_diff.scale(c2));
                                let p1 = Vec3::load_mut(work, base + d.w_gpos + g1 * 3);
                                let p2 = Vec3::load_mut(work, base + d.w_gpos + g2 * 3);
                                let s_r1 = model_f[d.f_geom_size + g1 * 3];
                                let s_r2 = model_f[d.f_geom_size + g2 * 3];
                                let r_sum = max(s_r1 + s_r2, 1e-4f32);
                                let bc_n = cn.scale(0.5f32 * bar_cpos.dot(cn));
                                let bc_t = bar_cpos.sub(cn.scale(bar_cpos.dot(cn)));
                                let frac2 = s_r1 / r_sum;
                                let frac1 = s_r2 / r_sum;
                                let dist_c = max(p2.sub(p1).dot(cn).abs(), s_r1);
                                let ba_t = bar_axis.sub(cn.scale(bar_axis.dot(cn)));
                                let f_curv = ba_t.div(max(dist_c, 1e-3f32));
                                f_pt2 = cn
                                    .scale(bar_dist)
                                    .add(bc_n)
                                    .add(bc_t.scale(frac2))
                                    .add(f_curv);
                                f_pt1 = cn
                                    .scale(-bar_dist)
                                    .add(bc_n)
                                    .add(bc_t.scale(frac1))
                                    .sub(f_curv);
                            }
                        }
                        if b2 > 0 {
                            let xb2 = Vec3::load_mut(work, base + d.w_xpos + b2 * 3);
                            let mut lever2 = cpos.sub(xb2);
                            if d.has_plane_cylinder
                                || d.has_sphere_cylinder
                                || d.has_hfield
                                || d.has_box_terrain
                            {
                                let g1 = model_u[d.u_pair_g1 + p] as usize;
                                let g2 = model_u[d.u_pair_g2 + p] as usize;
                                let k1 = model_u[d.u_geom_kind + g1];
                                let k2 = model_u[d.u_geom_kind + g2];
                                if (k1 == GEOM_PLANE
                                    || k1 == GEOM_SPHERE
                                    || k1 == GEOM_HFIELD
                                    || k1 == GEOM_BOX_TERRAIN)
                                    && k2 == GEOM_CYLINDER
                                {
                                    let p2 = Vec3::load_mut(work, base + d.w_gpos + g2 * 3);
                                    let cyl_ax = mat3_col(work, base + d.w_gmat + g2 * 9, 2);
                                    let rel = cpos.sub(p2);
                                    let axial = cyl_ax.scale(rel.dot(cyl_ax));
                                    lever2 = p2.add(axial).sub(xb2);
                                } else if k1 == GEOM_CYLINDER && k2 == GEOM_SPHERE {
                                    let p2 = Vec3::load_mut(work, base + d.w_gpos + g2 * 3);
                                    lever2 = p2.sub(xb2);
                                }
                            }
                            t_pt2 = lever2.cross(f_pt2);
                        }
                        if b1 > 0 {
                            let xb1 = Vec3::load_mut(work, base + d.w_xpos + b1 * 3);
                            let mut lever1 = cpos.sub(xb1);
                            if d.has_sphere_cylinder || d.has_hfield || d.has_box_terrain {
                                let g1 = model_u[d.u_pair_g1 + p] as usize;
                                let g2 = model_u[d.u_pair_g2 + p] as usize;
                                let k1 = model_u[d.u_geom_kind + g1];
                                let k2 = model_u[d.u_geom_kind + g2];
                                if k1 == GEOM_SPHERE && k2 == GEOM_CYLINDER {
                                    let p1 = Vec3::load_mut(work, base + d.w_gpos + g1 * 3);
                                    lever1 = p1.sub(xb1);
                                } else if k1 == GEOM_CYLINDER
                                    && (k2 == GEOM_SPHERE
                                        || k2 == GEOM_HFIELD
                                        || k2 == GEOM_BOX_TERRAIN)
                                {
                                    let p1 = Vec3::load_mut(work, base + d.w_gpos + g1 * 3);
                                    let cyl_ax = mat3_col(work, base + d.w_gmat + g1 * 9, 2);
                                    let rel = cpos.sub(p1);
                                    let axial = cyl_ax.scale(rel.dot(cyl_ax));
                                    lever1 = p1.add(axial).sub(xb1);
                                }
                            }
                            t_pt1 = lever1.cross(f_pt1);
                        }
                    }
                }

                // Ballot-by-body reduction for `b2 > 0` (typically 1-2 unique foot bodies!).
                let mut pend_b2 = b2_u32 != 0u32;
                let mut mask_b2 = plane_sum(if pend_b2 { lane_bit } else { 0u32 });
                while mask_b2 != 0u32 {
                    let leader = mask_b2.trailing_zeros();
                    let target_b = plane_shuffle(b2_u32, leader);
                    let m = if pend_b2 && b2_u32 == target_b {
                        1.0f32
                    } else {
                        0.0f32
                    };
                    let c1_m = c1 * m;
                    let c1b_m = c1b * m;
                    let c2_m = c2 * m;
                    let sa0 = plane_sum(c1_m * f_tau.x);
                    let sa1 = plane_sum(c1_m * f_tau.y);
                    let sa2 = plane_sum(c1_m * f_tau.z);
                    let sa3 = plane_sum(c1_m * axis.x);
                    let sa4 = plane_sum(c1_m * axis.y);
                    let sa5 = plane_sum(c1_m * axis.z);
                    let sf0 = plane_sum(c1b_m * f_tau.x);
                    let sf1 = plane_sum(c1b_m * f_tau.y);
                    let sf2 = plane_sum(c1b_m * f_tau.z);
                    let sf3 = plane_sum(c1b_m * axis.x);
                    let sf4 = plane_sum(c1b_m * axis.y);
                    let sf5 = plane_sum(c1b_m * axis.z);
                    let sg0 = plane_sum(c2_m * f_tau.x);
                    let sg1 = plane_sum(c2_m * f_tau.y);
                    let sg2 = plane_sum(c2_m * f_tau.z);
                    let sg3 = plane_sum(c2_m * axis.x);
                    let sg4 = plane_sum(c2_m * axis.y);
                    let sg5 = plane_sum(c2_m * axis.z);
                    let sfx = plane_sum(f_pt2.x * m);
                    let sfy = plane_sum(f_pt2.y * m);
                    let sfz = plane_sum(f_pt2.z * m);
                    let stx = plane_sum(t_pt2.x * m);
                    let sty = plane_sum(t_pt2.y * m);
                    let stz = plane_sum(t_pt2.z * m);
                    if lane == 0 {
                        let tb = target_b as usize;
                        let s6 = tb * 6;
                        r_add(mat, work, d.r_cacc + s6, base + d.w_cacc + s6, sa0, sh);
                        r_add(
                            mat,
                            work,
                            d.r_cacc + s6 + 1,
                            base + d.w_cacc + s6 + 1,
                            sa1,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cacc + s6 + 2,
                            base + d.w_cacc + s6 + 2,
                            sa2,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cacc + s6 + 3,
                            base + d.w_cacc + s6 + 3,
                            sa3,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cacc + s6 + 4,
                            base + d.w_cacc + s6 + 4,
                            sa4,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cacc + s6 + 5,
                            base + d.w_cacc + s6 + 5,
                            sa5,
                            sh,
                        );
                        r_add(mat, work, d.r_cfrc + s6, base + d.w_cfrc + s6, sf0, sh);
                        r_add(
                            mat,
                            work,
                            d.r_cfrc + s6 + 1,
                            base + d.w_cfrc + s6 + 1,
                            sf1,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cfrc + s6 + 2,
                            base + d.w_cfrc + s6 + 2,
                            sf2,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cfrc + s6 + 3,
                            base + d.w_cfrc + s6 + 3,
                            sf3,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cfrc + s6 + 4,
                            base + d.w_cfrc + s6 + 4,
                            sf4,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cfrc + s6 + 5,
                            base + d.w_cfrc + s6 + 5,
                            sf5,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6,
                            base + d.w_bar_cfrc + s6,
                            sg0,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6 + 1,
                            base + d.w_bar_cfrc + s6 + 1,
                            sg1,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6 + 2,
                            base + d.w_bar_cfrc + s6 + 2,
                            sg2,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6 + 3,
                            base + d.w_bar_cfrc + s6 + 3,
                            sg3,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6 + 4,
                            base + d.w_bar_cfrc + s6 + 4,
                            sg4,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6 + 5,
                            base + d.w_bar_cfrc + s6 + 5,
                            sg5,
                            sh,
                        );
                        let bx_at = base + d.w_bar_xpos + tb * 3;
                        let bt_at = base + d.w_bar_trq + tb * 3;
                        work[bx_at] = work[bx_at] + sfx;
                        work[bx_at + 1] = work[bx_at + 1] + sfy;
                        work[bx_at + 2] = work[bx_at + 2] + sfz;
                        work[bt_at] = work[bt_at] + stx;
                        work[bt_at + 1] = work[bt_at + 1] + sty;
                        work[bt_at + 2] = work[bt_at + 2] + stz;
                    }
                    if pend_b2 && b2_u32 == target_b {
                        pend_b2 = false;
                    }
                    mask_b2 = plane_sum(if pend_b2 { lane_bit } else { 0u32 });
                }

                // Ballot-by-body reduction for `b1 > 0` (0 iterations for ground contacts!).
                let mut pend_b1 = b1_u32 != 0u32;
                let mut mask_b1 = plane_sum(if pend_b1 { lane_bit } else { 0u32 });
                while mask_b1 != 0u32 {
                    let leader = mask_b1.trailing_zeros();
                    let target_b = plane_shuffle(b1_u32, leader);
                    let m = if pend_b1 && b1_u32 == target_b {
                        1.0f32
                    } else {
                        0.0f32
                    };
                    let c1_m = -c1 * m;
                    let c1b_m = -c1b * m;
                    let c2_m = -c2 * m;
                    let sa0 = plane_sum(c1_m * f_tau.x);
                    let sa1 = plane_sum(c1_m * f_tau.y);
                    let sa2 = plane_sum(c1_m * f_tau.z);
                    let sa3 = plane_sum(c1_m * axis.x);
                    let sa4 = plane_sum(c1_m * axis.y);
                    let sa5 = plane_sum(c1_m * axis.z);
                    let sf0 = plane_sum(c1b_m * f_tau.x);
                    let sf1 = plane_sum(c1b_m * f_tau.y);
                    let sf2 = plane_sum(c1b_m * f_tau.z);
                    let sf3 = plane_sum(c1b_m * axis.x);
                    let sf4 = plane_sum(c1b_m * axis.y);
                    let sf5 = plane_sum(c1b_m * axis.z);
                    let sg0 = plane_sum(c2_m * f_tau.x);
                    let sg1 = plane_sum(c2_m * f_tau.y);
                    let sg2 = plane_sum(c2_m * f_tau.z);
                    let sg3 = plane_sum(c2_m * axis.x);
                    let sg4 = plane_sum(c2_m * axis.y);
                    let sg5 = plane_sum(c2_m * axis.z);
                    let sfx = plane_sum(f_pt1.x * m);
                    let sfy = plane_sum(f_pt1.y * m);
                    let sfz = plane_sum(f_pt1.z * m);
                    let stx = plane_sum(t_pt1.x * m);
                    let sty = plane_sum(t_pt1.y * m);
                    let stz = plane_sum(t_pt1.z * m);
                    if lane == 0 {
                        let tb = target_b as usize;
                        let s6 = tb * 6;
                        r_add(mat, work, d.r_cacc + s6, base + d.w_cacc + s6, sa0, sh);
                        r_add(
                            mat,
                            work,
                            d.r_cacc + s6 + 1,
                            base + d.w_cacc + s6 + 1,
                            sa1,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cacc + s6 + 2,
                            base + d.w_cacc + s6 + 2,
                            sa2,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cacc + s6 + 3,
                            base + d.w_cacc + s6 + 3,
                            sa3,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cacc + s6 + 4,
                            base + d.w_cacc + s6 + 4,
                            sa4,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cacc + s6 + 5,
                            base + d.w_cacc + s6 + 5,
                            sa5,
                            sh,
                        );
                        r_add(mat, work, d.r_cfrc + s6, base + d.w_cfrc + s6, sf0, sh);
                        r_add(
                            mat,
                            work,
                            d.r_cfrc + s6 + 1,
                            base + d.w_cfrc + s6 + 1,
                            sf1,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cfrc + s6 + 2,
                            base + d.w_cfrc + s6 + 2,
                            sf2,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cfrc + s6 + 3,
                            base + d.w_cfrc + s6 + 3,
                            sf3,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cfrc + s6 + 4,
                            base + d.w_cfrc + s6 + 4,
                            sf4,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cfrc + s6 + 5,
                            base + d.w_cfrc + s6 + 5,
                            sf5,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6,
                            base + d.w_bar_cfrc + s6,
                            sg0,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6 + 1,
                            base + d.w_bar_cfrc + s6 + 1,
                            sg1,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6 + 2,
                            base + d.w_bar_cfrc + s6 + 2,
                            sg2,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6 + 3,
                            base + d.w_bar_cfrc + s6 + 3,
                            sg3,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6 + 4,
                            base + d.w_bar_cfrc + s6 + 4,
                            sg4,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6 + 5,
                            base + d.w_bar_cfrc + s6 + 5,
                            sg5,
                            sh,
                        );
                        let bx_at = base + d.w_bar_xpos + tb * 3;
                        let bt_at = base + d.w_bar_trq + tb * 3;
                        work[bx_at] = work[bx_at] + sfx;
                        work[bx_at + 1] = work[bx_at + 1] + sfy;
                        work[bx_at + 2] = work[bx_at + 2] + sfz;
                        work[bt_at] = work[bt_at] + stx;
                        work[bt_at + 1] = work[bt_at + 1] + sty;
                        work[bt_at + 2] = work[bt_at + 2] + stz;
                    }
                    if pend_b1 && b1_u32 == target_b {
                        pend_b1 = false;
                    }
                    mask_b1 = plane_sum(if pend_b1 { lane_bit } else { 0u32 });
                }

                base_r += 32;
            }
        }
        if d.has_tendon && !act_disabled {
            let mut xa = 0usize;
            while xa < d.n_extra_act {
                let trntype = model_u[d.u_xact_meta + xa * 6 + 1];
                let target = model_u[d.u_xact_meta + xa * 6 + 2];
                if trntype == 3u32 && target != NONE_U32 {
                    let ti = target as usize;
                    let tkind = model_u[d.u_tendon_meta + ti * 4];
                    if tkind != 0u32 {
                        any_contact_row = true;
                        if lane == 0 {
                            let act_id = model_u[d.u_xact_meta + xa * 6] as usize;
                            let gtype = model_u[d.u_xact_meta + xa * 6 + 3];
                            let btype = model_u[d.u_xact_meta + xa * 6 + 4];
                            let aflags = model_u[d.u_xact_meta + xa * 6 + 5];
                            let p_at = d.f_xact_prm + xa * 25;
                            let gear = model_f[p_at];
                            let mut u = tape_buf[t_ctrl + act_id];
                            if (aflags & 1u32) != 0u32 && !clampctrl_disabled {
                                u = min(max(u, model_f[p_at + 1]), model_f[p_at + 2]);
                            }
                            if gtype == 2u32 {
                                u = min(max(u, 0.0f32), 1.0f32);
                            }
                            let lr0 = model_f[p_at + 5];
                            let lr1 = model_f[p_at + 6];
                            let gp_at = p_at + 7;
                            let bp_at = p_at + 16;
                            let tv =
                                eval_tendon_gpu(model_u, model_f, mat, mat_base, work, base, ti, d);
                            let length = gear * tv.x;
                            let velocity = gear * tv.y;
                            let mut gain = 0.0f32;
                            gain = model_f[gp_at] * kp_scale;
                            if gtype == 1u32 {
                                gain = model_f[gp_at]
                                    + model_f[gp_at + 1] * length
                                    + model_f[gp_at + 2] * velocity;
                            } else if gtype == 2u32 {
                                gain = eval_muscle_gain_gpu(
                                    model_f, gp_at, lr0, lr1, length, velocity,
                                );
                            }
                            let mut bias = 0.0f32;
                            if btype == 1u32 {
                                bias = model_f[bp_at]
                                    + (model_f[bp_at + 1] * kp_scale) * length
                                    + (model_f[bp_at + 2] * kv_scale) * velocity;
                            } else if btype == 2u32 {
                                bias = eval_muscle_bias_gpu(model_f, bp_at, lr0, lr1, length);
                            }
                            let mut force = gain * u + bias;
                            if (aflags & 2u32) != 0u32 {
                                force = min(
                                    max(force, model_f[p_at + 3] * motor_strength),
                                    model_f[p_at + 4] * motor_strength,
                                );
                            }
                            let tau = gear * force;
                            let adr = model_u[d.u_tendon_meta + ti * 4 + 1] as usize;
                            let num = model_u[d.u_tendon_meta + ti * 4 + 2] as usize;
                            let mut si = 0usize;
                            while si + 1 < num {
                                let b0 = model_u[d.u_tendon_item_id + adr + si] as usize;
                                let b1 = model_u[d.u_tendon_item_id + adr + si + 1] as usize;
                                let xb0 = Vec3::load_mut(work, base + d.w_xpos + b0 * 3);
                                let xb1 = Vec3::load_mut(work, base + d.w_xpos + b1 * 3);
                                let q0 = Quat::load_mut(work, base + d.w_xquat + b0 * 4);
                                let q1 = Quat::load_mut(work, base + d.w_xquat + b1 * 4);
                                let p0 = xb0.add(q0.rotate(Vec3::load(
                                    model_f,
                                    d.f_tendon_item_f + (adr + si) * 3,
                                )));
                                let p1 = xb1.add(q1.rotate(Vec3::load(
                                    model_f,
                                    d.f_tendon_item_f + (adr + si + 1) * 3,
                                )));
                                let diff = p1.sub(p0);
                                let seg_len = diff.dot(diff).sqrt();
                                if seg_len > 1e-10f32 {
                                    let dir = diff.div(seg_len);
                                    let w0 = Vec3::load_mut(work, base + d.w_v_u2 + b0 * 6);
                                    let v0 = Vec3::load_mut(work, base + d.w_v_u2 + b0 * 6 + 3);
                                    let w1 = Vec3::load_mut(work, base + d.w_v_u2 + b1 * 6);
                                    let v1 = Vec3::load_mut(work, base + d.w_v_u2 + b1 * 6 + 3);
                                    let o = spatial_origin_work(work, base, d);
                                    let p0_rel = p0.sub(o);
                                    let p1_rel = p1.sub(o);
                                    let vp0 = v0.add(w0.cross(p0_rel));
                                    let vp1 = v1.add(w1.cross(p1_rel));
                                    let dv = vp1.sub(vp0);
                                    let bar_diff =
                                        dv.sub(dir.scale(dir.dot(dv))).scale(tau / seg_len);
                                    if b1 > 0 {
                                        let tau1 = p1_rel.cross(dir);
                                        let g1 = base + d.w_bar_cfrc + b1 * 6;
                                        work[g1] = work[g1] + tau * tau1.x;
                                        work[g1 + 1] = work[g1 + 1] + tau * tau1.y;
                                        work[g1 + 2] = work[g1 + 2] + tau * tau1.z;
                                        work[g1 + 3] = work[g1 + 3] + tau * dir.x;
                                        work[g1 + 4] = work[g1 + 4] + tau * dir.y;
                                        work[g1 + 5] = work[g1 + 5] + tau * dir.z;
                                        let f_p1 = bar_diff.add(dir.cross(w1).scale(tau));
                                        let ox = Vec3::load_mut(work, base + d.w_bar_xpos + b1 * 3);
                                        let ot = Vec3::load_mut(work, base + d.w_bar_trq + b1 * 3);
                                        ox.add(f_p1).store(work, base + d.w_bar_xpos + b1 * 3);
                                        ot.add(p1.sub(xb1).cross(f_p1))
                                            .store(work, base + d.w_bar_trq + b1 * 3);
                                    }
                                    if b0 > 0 {
                                        let tau0 = p0_rel.cross(dir);
                                        let g0 = base + d.w_bar_cfrc + b0 * 6;
                                        work[g0] = work[g0] - tau * tau0.x;
                                        work[g0 + 1] = work[g0 + 1] - tau * tau0.y;
                                        work[g0 + 2] = work[g0 + 2] - tau * tau0.z;
                                        work[g0 + 3] = work[g0 + 3] - tau * dir.x;
                                        work[g0 + 4] = work[g0 + 4] - tau * dir.y;
                                        work[g0 + 5] = work[g0 + 5] - tau * dir.z;
                                        let f_p0 = dir.cross(w0).scale(-tau).sub(bar_diff);
                                        let ox = Vec3::load_mut(work, base + d.w_bar_xpos + b0 * 3);
                                        let ot = Vec3::load_mut(work, base + d.w_bar_trq + b0 * 3);
                                        ox.add(f_p0).store(work, base + d.w_bar_xpos + b0 * 3);
                                        ot.add(p0.sub(xb0).cross(f_p0))
                                            .store(work, base + d.w_bar_trq + b0 * 3);
                                    }
                                }
                                si += 1;
                            }
                        }
                    }
                }
                xa += 1;
            }
        }
        sync_cube();

        // Sweep accumulated contact wrenches leaves-to-root ONCE (depth-parallel, on-chip Shared when `sh`) -> bar_cdof.
        if any_contact_row {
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
                            let mut s1 = r_get(
                                mat,
                                work,
                                d.r_cacc + p * 6 + m,
                                base + d.w_cacc + p * 6 + m,
                                sh,
                            );
                            let mut s2 = r_get(
                                mat,
                                work,
                                d.r_cfrc + p * 6 + m,
                                base + d.w_cfrc + p * 6 + m,
                                sh,
                            );
                            let mut s3 = r_get(
                                mat,
                                work,
                                d.r_bar_cfrc + p * 6 + m,
                                base + d.w_bar_cfrc + p * 6 + m,
                                sh,
                            );
                            let mut ci = cs;
                            while ci < ce {
                                let child = model_u[d.u_child_ids + ci] as usize;
                                s1 += r_get(
                                    mat,
                                    work,
                                    d.r_cacc + child * 6 + m,
                                    base + d.w_cacc + child * 6 + m,
                                    sh,
                                );
                                s2 += r_get(
                                    mat,
                                    work,
                                    d.r_cfrc + child * 6 + m,
                                    base + d.w_cfrc + child * 6 + m,
                                    sh,
                                );
                                s3 += r_get(
                                    mat,
                                    work,
                                    d.r_bar_cfrc + child * 6 + m,
                                    base + d.w_bar_cfrc + child * 6 + m,
                                    sh,
                                );
                                ci += 1;
                            }
                            r_set(
                                mat,
                                work,
                                d.r_cacc + p * 6 + m,
                                base + d.w_cacc + p * 6 + m,
                                s1,
                                sh,
                            );
                            r_set(
                                mat,
                                work,
                                d.r_cfrc + p * 6 + m,
                                base + d.w_cfrc + p * 6 + m,
                                s2,
                                sh,
                            );
                            r_set(
                                mat,
                                work,
                                d.r_bar_cfrc + p * 6 + m,
                                base + d.w_bar_cfrc + p * 6 + m,
                                s3,
                                sh,
                            );
                        }
                        idx += 32;
                    }
                    sync_cube();
                    step += 1;
                }
            }
            let mut dof = lane;
            while dof < d.nv {
                let body = model_u[d.u_dof_body + dof] as usize;
                let qa_c = work[base + d.w_qacc_con + dof];
                let qv = tape_buf[t_qvel + dof];
                let l1 = work[base + d.w_lam1 + dof];
                let bc = base + d.w_bar_cdof + dof * 6;
                let b6 = body * 6;
                let mut m = 0usize;
                while m < 6 {
                    let va = r_get(mat, work, d.r_cacc + b6 + m, base + d.w_cacc + b6 + m, sh);
                    let vf = r_get(mat, work, d.r_cfrc + b6 + m, base + d.w_cfrc + b6 + m, sh);
                    let vg = r_get(
                        mat,
                        work,
                        d.r_bar_cfrc + b6 + m,
                        base + d.w_bar_cfrc + b6 + m,
                        sh,
                    );
                    work[bc + m] = work[bc + m] + qa_c * va + qv * vf + l1 * vg;
                    m += 1;
                }
                dof += 32;
            }
            sync_cube();
        }
    }

    // 7. 32-lane parallel conversion `bar_cdof` -> `(bar_xpos[b], bar_trq[b])`.
    let o = spatial_origin_work(work, base, d);
    let mut b = 1usize + lane;
    while b < d.nb {
        let jt = model_u[d.u_jtype + b];
        let da = model_u[d.u_dadr + b] as usize;
        let xb = Vec3::load_mut(work, base + d.w_xpos + b * 3);
        let xb_rel = xb.sub(o);
        let mut bx = Vec3::load_mut(work, base + d.w_bar_xpos + b * 3);
        let mut bt = Vec3::load_mut(work, base + d.w_bar_trq + b * 3);
        if jt == JTYPE_FREE {
            let mut k = 3usize;
            while k < 6 {
                let dof = da + k;
                let w_d = Vec3::load_mut(work, base + d.w_cdof + dof * 6);
                let bw = Vec3::load_mut(work, base + d.w_bar_cdof + dof * 6);
                let bv = Vec3::load_mut(work, base + d.w_bar_cdof + dof * 6 + 3);
                bx = bx.add(w_d.cross(bv));
                let bar_wd = bw.add(bv.cross(xb_rel));
                bt = bt.add(w_d.cross(bar_wd));
                k += 1;
            }
        } else if jt == JTYPE_HINGE {
            let w_d = Vec3::load_mut(work, base + d.w_cdof + da * 6);
            let bw = Vec3::load_mut(work, base + d.w_bar_cdof + da * 6);
            let bv = Vec3::load_mut(work, base + d.w_bar_cdof + da * 6 + 3);
            let bar_anchor = w_d.cross(bv);
            bx = bx.add(bar_anchor);
            if d.has_jpos {
                let qb = Quat::load_mut(work, base + d.w_xquat + b * 4);
                let r_anchor = qb.rotate(Vec3::load(model_f, d.f_jpos + b * 3));
                let anchor_rel = xb_rel.add(r_anchor);
                let bar_wd = bw.add(bv.cross(anchor_rel));
                bt = bt.add(r_anchor.cross(bar_anchor)).add(w_d.cross(bar_wd));
            } else {
                let bar_wd = bw.add(bv.cross(xb_rel));
                bt = bt.add(w_d.cross(bar_wd));
            }
        } else if d.has_ball && jt == JTYPE_BALL {
            let mut k = 0usize;
            while k < 3 {
                let dof = da + k;
                let w_d = Vec3::load_mut(work, base + d.w_cdof + dof * 6);
                let bw = Vec3::load_mut(work, base + d.w_bar_cdof + dof * 6);
                let bv = Vec3::load_mut(work, base + d.w_bar_cdof + dof * 6 + 3);
                let bar_anchor = w_d.cross(bv);
                bx = bx.add(bar_anchor);
                if d.has_jpos {
                    let qb = Quat::load_mut(work, base + d.w_xquat + b * 4);
                    let r_anchor = qb.rotate(Vec3::load(model_f, d.f_jpos + b * 3));
                    let anchor_rel = xb_rel.add(r_anchor);
                    let bar_wd = bw.add(bv.cross(anchor_rel));
                    bt = bt.add(r_anchor.cross(bar_anchor)).add(w_d.cross(bar_wd));
                } else {
                    let bar_wd = bw.add(bv.cross(xb_rel));
                    bt = bt.add(w_d.cross(bar_wd));
                }
                k += 1;
            }
        } else {
            let v_d = Vec3::load_mut(work, base + d.w_cdof + da * 6 + 3);
            let bv = Vec3::load_mut(work, base + d.w_bar_cdof + da * 6 + 3);
            bt = bt.add(v_d.cross(bv));
        }
        bx.store(work, base + d.w_bar_xpos + b * 3);
        bt.store(work, base + d.w_bar_trq + b * 3);
        b += 32;
    }
    sync_cube();

    // 8a. 32-lane level-parallel leaves-to-root propagation of `(bar_xpos, bar_trq)` (lock-free).
    if d.max_depth > 1 {
        let mut step = 0usize;
        while step < d.max_depth - 1 {
            let parent_lv = d.max_depth - 1 - step;
            let ls = model_u[d.u_level_ptr + parent_lv] as usize;
            let le = model_u[d.u_level_ptr + parent_lv + 1] as usize;
            let mut idx = ls + lane;
            while idx < le {
                let p = model_u[d.u_level_bodies + idx] as usize;
                let cs = model_u[d.u_child_ptr + p] as usize;
                let ce = model_u[d.u_child_ptr + p + 1] as usize;
                if cs < ce {
                    let xp = Vec3::load_mut(work, base + d.w_xpos + p * 3);
                    let mut px = Vec3::load_mut(work, base + d.w_bar_xpos + p * 3);
                    let mut pt = Vec3::load_mut(work, base + d.w_bar_trq + p * 3);
                    let mut ci = cs;
                    while ci < ce {
                        let child = model_u[d.u_child_ids + ci] as usize;
                        let jt_c = model_u[d.u_jtype + child];
                        if jt_c != JTYPE_FREE {
                            let xb = Vec3::load_mut(work, base + d.w_xpos + child * 3);
                            let bx = Vec3::load_mut(work, base + d.w_bar_xpos + child * 3);
                            let bt = Vec3::load_mut(work, base + d.w_bar_trq + child * 3);
                            px = px.add(bx);
                            pt = pt.add(bt).add(xb.sub(xp).cross(bx));
                        }
                        ci += 1;
                    }
                    px.store(work, base + d.w_bar_xpos + p * 3);
                    pt.store(work, base + d.w_bar_trq + p * 3);
                }
                idx += 32;
            }
            sync_cube();
            step += 1;
        }
    }

    // 8b. 32-lane parallel projection of finalized `(bar_xpos[b], bar_trq[b])` -> `bar_qpos_in`.
    let mut body = 1usize + lane;
    while body < d.nb {
        let p = model_u[d.u_parent + body] as usize;
        let jt = model_u[d.u_jtype + body];
        let qa = model_u[d.u_qadr + body] as usize;
        let da = model_u[d.u_dadr + body] as usize;
        let bx = Vec3::load_mut(work, base + d.w_bar_xpos + body * 3);
        let bt = Vec3::load_mut(work, base + d.w_bar_trq + body * 3);

        if jt == JTYPE_FREE {
            bar_qpos_in[q_off + qa] = bar_qpos_in[q_off + qa] + (bx.x);
            bar_qpos_in[q_off + qa + 1] = bar_qpos_in[q_off + qa + 1] + (bx.y);
            bar_qpos_in[q_off + qa + 2] = bar_qpos_in[q_off + qa + 2] + (bx.z);
            let q_raw = Quat::load(tape_buf, t_qpos + qa + 3);
            let q_norm = max(q_raw.dot(q_raw).sqrt(), 1e-12f32);
            let q_unit = q_raw.div(q_norm);
            let inc = Quat::from_vector(0.0f32, bt).mul(q_unit).scale(2.0f32);
            let dq_raw = inc.sub(q_unit.scale(q_unit.dot(inc))).div(q_norm);
            bar_qpos_in[q_off + qa + 3] = bar_qpos_in[q_off + qa + 3] + (dq_raw.w);
            bar_qpos_in[q_off + qa + 4] = bar_qpos_in[q_off + qa + 4] + (dq_raw.x);
            bar_qpos_in[q_off + qa + 5] = bar_qpos_in[q_off + qa + 5] + (dq_raw.y);
            bar_qpos_in[q_off + qa + 6] = bar_qpos_in[q_off + qa + 6] + (dq_raw.z);
        } else if jt == JTYPE_HINGE {
            let axis = Vec3::load_mut(work, base + d.w_cdof + da * 6);
            let mut bt_eff = bt;
            if d.has_jpos {
                let qb = Quat::load_mut(work, base + d.w_xquat + body * 4);
                let r_anchor = qb.rotate(Vec3::load(model_f, d.f_jpos + body * 3));
                bt_eff = bt.sub(r_anchor.cross(bx));
            }
            bar_qpos_in[q_off + qa] = bar_qpos_in[q_off + qa] + (axis.dot(bt_eff));
        } else if d.has_ball && jt == JTYPE_BALL {
            let qp = Quat::load_mut(work, base + d.w_xquat + p * 4);
            let bquat = Quat::load(model_f, d.f_quat + body * 4);
            let q_pref = qp.mul(bquat);
            let mut bt_eff = bt;
            if d.has_jpos {
                let qb = Quat::load_mut(work, base + d.w_xquat + body * 4);
                let r_anchor = qb.rotate(Vec3::load(model_f, d.f_jpos + body * 3));
                bt_eff = bt.sub(r_anchor.cross(bx));
            }
            let bt_loc = q_pref.conjugate().rotate(bt_eff);
            let q_raw = Quat::load(tape_buf, t_qpos + qa);
            let q_norm = max(q_raw.dot(q_raw).sqrt(), 1e-12f32);
            let q_unit = q_raw.div(q_norm);
            let inc = Quat::from_vector(0.0f32, bt_loc).mul(q_unit).scale(2.0f32);
            let dq_raw = inc.sub(q_unit.scale(q_unit.dot(inc))).div(q_norm);
            bar_qpos_in[q_off + qa] = bar_qpos_in[q_off + qa] + dq_raw.w;
            bar_qpos_in[q_off + qa + 1] = bar_qpos_in[q_off + qa + 1] + dq_raw.x;
            bar_qpos_in[q_off + qa + 2] = bar_qpos_in[q_off + qa + 2] + dq_raw.y;
            bar_qpos_in[q_off + qa + 3] = bar_qpos_in[q_off + qa + 3] + dq_raw.z;
        } else {
            let axis = Vec3::load_mut(work, base + d.w_cdof + da * 6 + 3);
            bar_qpos_in[q_off + qa] = bar_qpos_in[q_off + qa] + (axis.dot(bx));
        }
        body += 32;
    }
    sync_cube();
}
