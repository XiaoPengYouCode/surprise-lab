//! Reverse-mode VJP substep stages 1 & 2a: reconstruction and IFT linear solves.

use cubecl::prelude::*;
use surprise_kernel::math::{Quat, Vec3};

use super::constraints::detect_and_build_constraints;
use super::dims::{ForestDims, JTYPE_BALL, JTYPE_FREE, NONE_U32};
use super::kinematics::compute_kin_and_dyn;
use super::linalg::{
    chol_factor_32, chol_solve_32, hess_add_rank1_regs_32, scatter_sparse_to_hess_32,
    sparse_chol_factor_32, sparse_chol_solve_32, sparse_matvec_32,
};
use super::physics_eval::{eval_elliptic_gpu, eval_tendon_gpu};

/// Analytical reverse-mode physics substep VJP helper operating in-place on `(bar_qpos_in, bar_qvel_in)`.
#[cube]
/// Stage 1 of a reverse-mode VJP substep: reverse semi-implicit Euler integration,
/// kinematics/CRBA reconstruction (`for_vjp = true`), and narrowphase + constraint Jacobian
/// reconstruction. Writes compact handoff (`M_sp`, `nrow`, `nec`) into `work` for
/// `k_forest_vjp_post`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_forest_substep_vjp_pre(
    model_u: &[u32],
    model_f: &[f32],
    tape_buf: &[f32],
    friction: &[f32],
    com: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat: &mut [f32],
    mat_base: usize,
    bar_qpos_in: &mut [f32],
    bar_qvel_in: &mut [f32],
    w: usize,
    lane: usize,
    substep: u32,
    #[comptime] d: ForestDims,
) {
    let base = w * d.work_vjp_stride;
    let q_off = w * d.nq;
    let v_off = w * d.nv;
    let com_off = w * 3;
    let dr_off = w * 6;
    let mass_scale = dr_params[dr_off];
    let restitution = dr_params[dr_off + 5];
    let dt = model_f[d.f_opts + 3];
    let fric_scale = friction[w];

    let t_at = (w * d.substeps + (substep as usize)) * d.tape_stride;
    let t_qpos = t_at;
    let t_qvel = t_qpos + d.nq;
    let t_ctrl = t_qvel + d.nv;
    let t_qacc = t_ctrl + d.nu;
    let t_qacc_con = t_qacc + d.nv;
    let t_qvel_out = t_qacc_con + d.nv;

    // 1. 32-lane parallel in-place reverse semi-implicit Euler integration
    //    (every body owns disjoint `qa..` and `da..`, so updating `bar_qpos_in`/`bar_qvel_in` in-place is race-free).
    let mut b = 1usize + lane;
    while b < d.nb {
        let jt = model_u[d.u_jtype + b];
        let qa = model_u[d.u_qadr + b] as usize;
        let da = model_u[d.u_dadr + b] as usize;
        if jt == JTYPE_FREE {
            let mut k = 0usize;
            while k < 3 {
                let bq = bar_qpos_in[q_off + qa + k];
                bar_qvel_in[v_off + da + k] = bar_qvel_in[v_off + da + k] + (dt * bq);
                k += 1;
            }
            let q_raw = Quat::load(tape_buf, t_qpos + qa + 3);
            let q_norm = max(q_raw.dot(q_raw).sqrt(), 1e-12f32);
            let q_in = q_raw.div(q_norm);
            let wv = Vec3::load(tape_buf, t_qvel_out + da + 3);
            let w_norm = wv.dot(wv).sqrt();
            let angle = w_norm * dt;
            let mut dq = Quat::from_vector(1.0f32, wv.scale(0.5f32 * dt));
            if angle > 1e-6f32 {
                let half = 0.5f32 * angle;
                dq = Quat::from_vector(half.cos(), wv.scale(half.sin() / w_norm));
            }
            let prod = q_in.mul(dq);
            let p_norm = max(prod.dot(prod).sqrt(), 1e-12f32);
            let p_unit = prod.div(p_norm);
            let b_out = Quat::load_mut(bar_qpos_in, q_off + qa + 3);
            let b_prod = b_out.sub(p_unit.scale(b_out.dot(p_unit))).div(p_norm);
            let b_q_unit = b_prod.mul(dq.conjugate());
            let b_dq = q_in.conjugate().mul(b_prod);
            let b_q_raw = b_q_unit.sub(q_in.scale(b_q_unit.dot(q_in))).div(q_norm);
            b_q_raw.store(bar_qpos_in, q_off + qa + 3);

            let b_dq_v = b_dq.vector();
            let mut b_w = b_dq_v.scale(0.5f32 * dt);
            if angle > 1e-6f32 {
                let u = wv.div(w_norm);
                let half = 0.5f32 * angle;
                let c = half.cos();
                let s = half.sin();
                let k1 = s / w_norm;
                let k2 = 0.5f32 * dt * c - k1;
                b_w = u
                    .scale(-0.5f32 * dt * s * b_dq.w)
                    .add(b_dq_v.scale(k1))
                    .add(u.scale(k2 * u.dot(b_dq_v)));
            }
            bar_qvel_in[v_off + da + 3] = bar_qvel_in[v_off + da + 3] + (b_w.x);
            bar_qvel_in[v_off + da + 4] = bar_qvel_in[v_off + da + 4] + (b_w.y);
            bar_qvel_in[v_off + da + 5] = bar_qvel_in[v_off + da + 5] + (b_w.z);
        } else if d.has_ball && jt == JTYPE_BALL {
            let q_in_raw = Quat::load(tape_buf, t_qpos + qa);
            let q_in_norm = max(q_in_raw.dot(q_in_raw).sqrt(), 1e-12f32);
            let q_in = q_in_raw.div(q_in_norm);
            let wv = Vec3::load(tape_buf, t_qvel_out + da);
            let w_norm = wv.dot(wv).sqrt();
            let angle = w_norm * dt;
            let mut dq = Quat::from_vector(1.0f32, wv.scale(0.5f32 * dt));
            if angle > 1e-6f32 {
                let half = 0.5f32 * angle;
                dq = Quat::from_vector(half.cos(), wv.scale(half.sin() / w_norm));
            }
            let p_raw = q_in.mul(dq);
            let p_norm = max(p_raw.dot(p_raw).sqrt(), 1e-12f32);
            let p_unit = p_raw.div(p_norm);
            let b_qo = Quat::load_mut(bar_qpos_in, q_off + qa);
            let b_p = b_qo.sub(p_unit.scale(p_unit.dot(b_qo))).div(p_norm);
            let b_qi_u = b_p.mul(dq.conjugate());
            let b_qi = b_qi_u.sub(q_in.scale(q_in.dot(b_qi_u))).div(q_in_norm);
            bar_qpos_in[q_off + qa] = b_qi.w;
            bar_qpos_in[q_off + qa + 1] = b_qi.x;
            bar_qpos_in[q_off + qa + 2] = b_qi.y;
            bar_qpos_in[q_off + qa + 3] = b_qi.z;

            let b_dq = q_in.conjugate().mul(b_p);
            let b_dq_v = Vec3::new(b_dq.x, b_dq.y, b_dq.z);
            let mut b_w = b_dq_v.scale(0.5f32 * dt);
            if angle > 1e-6f32 {
                let u = wv.div(w_norm);
                let half = 0.5f32 * angle;
                let c = half.cos();
                let s = half.sin();
                let k1 = s / w_norm;
                let k2 = 0.5f32 * dt * c - k1;
                b_w = u
                    .scale(-0.5f32 * dt * s * b_dq.w)
                    .add(b_dq_v.scale(k1))
                    .add(u.scale(k2 * u.dot(b_dq_v)));
            }
            bar_qvel_in[v_off + da] = bar_qvel_in[v_off + da] + b_w.x;
            bar_qvel_in[v_off + da + 1] = bar_qvel_in[v_off + da + 1] + b_w.y;
            bar_qvel_in[v_off + da + 2] = bar_qvel_in[v_off + da + 2] + b_w.z;
        } else {
            let bq = bar_qpos_in[q_off + qa];
            bar_qvel_in[v_off + da] = bar_qvel_in[v_off + da] + (dt * bq);
        }
        b += 32;
    }
    sync_cube();

    // Stage qpos/qvel from tape into Shared `(m_q_cur, m_v_cur)` for 1-cycle access across kin/dyn/constraints.
    let mut i = lane;
    while i < d.nq {
        mat[mat_base + d.m_q_cur + i] = tape_buf[t_qpos + i];
        i += 32;
    }
    let mut i = lane;
    while i < d.nv {
        mat[mat_base + d.m_v_cur + i] = tape_buf[t_qvel + i];
        i += 32;
    }
    sync_cube();

    // 2. Reconstruct kinematics, tree-sparse M(q) (skipping unused RNEA/factor), contacts, and constraint rows.
    compute_kin_and_dyn(
        model_u, model_f, com, com_off, mass_scale, work, base, mat, mat_base, lane, true, d,
    );
    detect_and_build_constraints(
        model_u,
        model_f,
        fric_scale,
        restitution,
        work,
        base,
        mat,
        mat_base,
        lane,
        d,
    );

    // Spill compact handoff (`M_sp`, `nrow`, `nec`) into `work` for `k_forest_vjp_post`.
    let mut p = lane;
    while p < d.nnz {
        work[base + d.w_handoff_mass + p] = mat[mat_base + d.m_sp_mass + p];
        p += 32;
    }
    if lane == 0 {
        work[base + d.w_handoff_aux] = mat[mat_base + d.m_aux];
        work[base + d.w_handoff_aux + 1] = mat[mat_base + d.m_aux + 1];
    }
    sync_cube();
}

/// Stage 2a of a reverse-mode VJP substep: Stage 2 (`M_eff * lam2`) and Stage 1 (`H * lam1`)
/// linear solves plus frictionloss velocity cotangent update.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_forest_substep_vjp_solve(
    model_u: &[u32],
    model_f: &[f32],
    tape_buf: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat: &mut [f32],
    mat_base: usize,
    bar_qvel_in: &mut [f32],
    w: usize,
    lane: usize,
    substep: u32,
    #[comptime] d: ForestDims,
) {
    let base = w * d.work_vjp_stride;
    let v_off = w * d.nv;
    let dr_off = w * 6;
    let kv_scale = dr_params[dr_off + 2];
    let jfric_scale = dr_params[dr_off + 4];
    let dt = model_f[d.f_opts + 3];

    let t_at = (w * d.substeps + (substep as usize)) * d.tape_stride;
    let t_qpos = t_at;
    let t_qvel = t_qpos + d.nq;
    let t_ctrl = t_qvel + d.nv;
    let t_qacc = t_ctrl + d.nu;
    let t_qacc_con = t_qacc + d.nv;

    // Load handoff `M_sp` + tape state into Shared.
    let mut p = lane;
    while p < d.nnz {
        mat[mat_base + d.m_sp_mass + p] = work[base + d.w_handoff_mass + p];
        p += 32;
    }
    if d.has_tendon {
        let mut i = lane;
        while i < d.nq {
            mat[mat_base + d.m_q_cur + i] = tape_buf[t_qpos + i];
            i += 32;
        }
    }
    let mut i = lane;
    while i < d.nv {
        mat[mat_base + d.m_v_cur + i] = tape_buf[t_qvel + i];
        mat[mat_base + d.m_rhs + i] = dt * bar_qvel_in[v_off + i];
        let qa_val = tape_buf[t_qacc + i];
        let qac_val = tape_buf[t_qacc_con + i];
        work[base + d.w_qacc + i] = qa_val;
        work[base + d.w_qacc_con + i] = qac_val;
        mat[mat_base + d.m_qacc_con + i] = qac_val;
        i += 32;
    }
    sync_cube();

    let nrow = work[base + d.w_handoff_aux] as usize;
    let mut nec = 0usize;
    if d.has_elliptic_cone {
        nec = work[base + d.w_handoff_aux + 1] as usize;
    }
    let impratio = model_f[d.f_opts + 4];

    // Solve Stage 2: M_eff * lam2 = bar_qacc via tree-sparse Cholesky (stored in mat[m_qacc_sm]).
    let passive_disabled = (d.disableflags & (1u32 << 5u32)) != 0u32;
    let eulerdamp_disabled = (d.disableflags & (1u32 << 16u32)) != 0u32;
    let implicit_damp = (d.integrator == 3u32) || (d.integrator == 0u32 && !eulerdamp_disabled);
    if implicit_damp {
        // Copy M_sp -> m_sp_chol, add diagonal implicit damping, factor in-place on m_sp_chol.
        let mut p = lane;
        while p < d.nnz {
            mat[mat_base + d.m_sp_chol + p] = mat[mat_base + d.m_sp_mass + p];
            p += 32;
        }
        sync_cube();
        let mut i = lane;
        while i < d.nv {
            let diag_idx = (model_u[d.u_sp_row_ptr + i + 1] as usize) - 1;
            let mut extra = 0.0f32;
            if !passive_disabled {
                extra += dt * (model_f[d.f_damping + i] * jfric_scale);
            }
            if d.integrator == 3u32 {
                let act_id = model_u[d.u_act_idx + i];
                if act_id != NONE_U32 && (model_u[d.u_act_flags + i] & 8u32) != 0u32 {
                    let kv = model_f[d.f_act_kv + i] * kv_scale;
                    let g = model_f[d.f_act_gear + i];
                    if kv > 0.0f32 {
                        extra += dt * kv * g * g;
                    }
                }
            }
            mat[mat_base + d.m_sp_chol + diag_idx] = mat[mat_base + d.m_sp_chol + diag_idx] + extra;
            i += 32;
        }
        sync_cube();
        if d.has_tendon && !passive_disabled && lane == 0 {
            let mut ti = 0usize;
            while ti < d.ntendon {
                let damp = model_f[d.f_tendon_prm + ti * 13 + 1];
                if damp > 0.0f32 {
                    let _tv = eval_tendon_gpu(model_u, model_f, mat, mat_base, work, base, ti, d);
                    let mut ri = 0usize;
                    while ri < d.nv {
                        let ji = work[base + d.w_t_j + ri];
                        if ji != 0.0f32 {
                            let rs = model_u[d.u_sp_row_ptr + ri] as usize;
                            let re = model_u[d.u_sp_row_ptr + ri + 1] as usize;
                            let mut p = rs;
                            while p < re {
                                let cj = model_u[d.u_sp_col_ind + p] as usize;
                                mat[mat_base + d.m_sp_chol + p] = mat[mat_base + d.m_sp_chol + p]
                                    + dt * damp * ji * work[base + d.w_t_j + cj];
                                p += 1;
                            }
                        }
                        ri += 1;
                    }
                }
                ti += 1;
            }
        }
        if d.has_tendon && !passive_disabled {
            sync_cube();
        }
        sparse_chol_factor_32(
            model_u,
            mat,
            mat_base + d.m_sp_chol,
            mat_base + d.m_sp_chol,
            lane,
            d,
        );
        sparse_chol_solve_32(
            model_u,
            mat,
            mat_base + d.m_sp_chol,
            mat_base + d.m_rhs,
            mat_base + d.m_qacc_sm, // lam2
            lane,
            d,
        );
        if nrow > 0 || nec > 0 || d.has_frictionloss {
            sparse_matvec_32(
                model_u,
                mat,
                mat_base + d.m_sp_mass,
                mat_base + d.m_qacc_sm, // lam2
                mat_base + d.m_rhs,
                lane,
                d,
            );
        }
    }

    // Solve Stage 1: H * lam1 = rhs in Shared<[f32]> across 32 lanes.
    if nrow == 0 && nec == 0 && !d.has_frictionloss {
        if implicit_damp {
            // H == M => M * lam1 = M * lam2 => lam1 = lam2 directly!
            let mut i = lane;
            while i < d.nv {
                mat[mat_base + d.m_qacc + i] = mat[mat_base + d.m_qacc_sm + i];
                i += 32;
            }
            sync_cube();
        } else {
            sparse_chol_factor_32(
                model_u,
                mat,
                mat_base + d.m_sp_mass,
                mat_base + d.m_sp_chol,
                lane,
                d,
            );
            sparse_chol_solve_32(
                model_u,
                mat,
                mat_base + d.m_sp_chol,
                mat_base + d.m_rhs,
                mat_base + d.m_qacc, // lam1
                lane,
                d,
            );
        }
    } else {
        scatter_sparse_to_hess_32(
            model_u,
            mat,
            mat_base + d.m_sp_mass,
            mat_base + d.m_hess,
            lane,
            d,
        );

        if d.nv <= 64usize {
            let lane1 = lane + 32usize;
            let mut qac0 = 0.0f32;
            let mut qac1 = 0.0f32;
            if lane < d.nv {
                qac0 = mat[mat_base + d.m_qacc_con + lane];
            }
            if lane1 < d.nv {
                qac1 = mat[mat_base + d.m_qacc_con + lane1];
            }
            let mut r = 0usize;
            while r < nrow {
                let j_at = base + d.w_row_j + r * d.nv;
                let mut j0 = 0.0f32;
                let mut j1 = 0.0f32;
                let mut dot_p = 0.0f32;
                if lane < d.nv {
                    j0 = work[j_at + lane];
                    dot_p += j0 * qac0;
                }
                if lane1 < d.nv {
                    j1 = work[j_at + lane1];
                    dot_p += j1 * qac1;
                }
                let res = plane_sum(dot_p) - work[base + d.w_row_aref + r];
                let bilat = work[base + d.w_row_bilat + r] > 0.5f32;
                if lane == 0 {
                    work[base + d.w_row_aux + r * 2] = res;
                }
                if bilat || res < 0.0f32 {
                    let dw = work[base + d.w_row_d + r];
                    hess_add_rank1_regs_32(mat, mat_base + d.m_hess, dw, j0, j1, lane, d.nv);
                }
                r += 1;
            }
        } else {
            let mut r = 0usize;
            while r < nrow {
                let j_at = base + d.w_row_j + r * d.nv;
                let mut dot_p = 0.0f32;
                let mut k = lane;
                while k < d.nv {
                    let jk = work[j_at + k];
                    mat[mat_base + d.m_row_buf + k] = jk;
                    dot_p += jk * mat[mat_base + d.m_qacc_con + k];
                    k += 32;
                }
                let res = plane_sum(dot_p) - work[base + d.w_row_aref + r];
                let bilat = work[base + d.w_row_bilat + r] > 0.5f32;
                if lane == 0 {
                    work[base + d.w_row_aux + r * 2] = res; // save residual for active check
                }
                if bilat || res < 0.0f32 {
                    sync_cube();
                    let dw = work[base + d.w_row_d + r];
                    let mut i = lane;
                    while i < d.nv {
                        let ji = mat[mat_base + d.m_row_buf + i];
                        if ji != 0.0f32 {
                            let row_i = (i * (i + 1)) >> 1usize;
                            let wji = dw * ji;
                            let mut j = 0usize;
                            while j <= i {
                                let jj = mat[mat_base + d.m_row_buf + j];
                                if jj != 0.0f32 {
                                    mat[mat_base + d.m_hess + row_i + j] =
                                        mat[mat_base + d.m_hess + row_i + j] + wji * jj;
                                }
                                j += 1;
                            }
                        }
                        i += 32;
                    }
                    sync_cube();
                }
                r += 1;
            }
        }
        if d.has_elliptic_cone {
            let mut e = 0usize;
            while e < nec {
                let j0 = base + d.w_ec_j + e * 3 * d.nv;
                let j1 = j0 + d.nv;
                let j2 = j1 + d.nv;
                let mut p0 = 0.0f32;
                let mut p1 = 0.0f32;
                let mut p2 = 0.0f32;
                let mut k = lane;
                while k < d.nv {
                    let ak = mat[mat_base + d.m_qacc_con + k];
                    p0 += work[j0 + k] * ak;
                    p1 += work[j1 + k] * ak;
                    p2 += work[j2 + k] * ak;
                    k += 32;
                }
                let m_at = base + d.w_ec_meta + e * 6;
                let r0 = plane_sum(p0) - work[m_at];
                let r1 = plane_sum(p1) - work[m_at + 1];
                let r2 = plane_sum(p2) - work[m_at + 2];
                let ev = eval_elliptic_gpu(
                    r0,
                    r1,
                    r2,
                    work[m_at + 3],
                    work[m_at + 4],
                    work[m_at + 5],
                    impratio,
                );
                if ev.h00 != 0.0f32 || ev.h11 != 0.0f32 || ev.h22 != 0.0f32 {
                    let mut i = lane;
                    while i < d.nv {
                        let ji0 = work[j0 + i];
                        let ji1 = work[j1 + i];
                        let ji2 = work[j2 + i];
                        if ji0 != 0.0f32 || ji1 != 0.0f32 || ji2 != 0.0f32 {
                            let row_i = (i * (i + 1)) >> 1usize;
                            let h0 = ev.h00 * ji0 + ev.h01 * ji1 + ev.h02 * ji2;
                            let h1 = ev.h01 * ji0 + ev.h11 * ji1 + ev.h12 * ji2;
                            let h2 = ev.h02 * ji0 + ev.h12 * ji1 + ev.h22 * ji2;
                            let mut j = 0usize;
                            while j <= i {
                                let v = h0 * work[j0 + j] + h1 * work[j1 + j] + h2 * work[j2 + j];
                                if v != 0.0f32 {
                                    mat[mat_base + d.m_hess + row_i + j] =
                                        mat[mat_base + d.m_hess + row_i + j] + v;
                                }
                                j += 1;
                            }
                        }
                        i += 32;
                    }
                }
                e += 1;
            }
        }
        if d.has_frictionloss {
            let mut i = lane;
            while i < d.nv {
                let fl = model_f[d.f_floss + i] * jfric_scale;
                if fl > 0.0f32 {
                    let aref = -model_f[d.f_floss_b + i] * mat[mat_base + d.m_v_cur + i];
                    let dw = model_f[d.f_floss_dw + i];
                    let rf = fl / dw;
                    let res = mat[mat_base + d.m_qacc_con + i] - aref;
                    if res > -rf && res < rf {
                        let diag_i = ((i * (i + 1)) >> 1usize) + i;
                        mat[mat_base + d.m_hess + diag_i] = mat[mat_base + d.m_hess + diag_i] + dw;
                    }
                }
                i += 32;
            }
        }
        sync_cube();

        chol_factor_32(mat, mat_base + d.m_hess, mat_base + d.m_aux, lane, d.nv);
        chol_solve_32(
            mat,
            mat_base + d.m_hess,
            mat_base + d.m_rhs,
            mat_base + d.m_qacc, // lam1
            lane,
            d.nv,
        );
    }

    // Copy lam1 & lam2 into work[w_lam1 / w_lam2] for reverse-RNEA and contact VJP.
    let mut i = lane;
    while i < d.nv {
        work[base + d.w_lam1 + i] = mat[mat_base + d.m_qacc + i];
        work[base + d.w_lam2 + i] = mat[mat_base + d.m_qacc_sm + i];
        if d.has_frictionloss {
            let fl = model_f[d.f_floss + i] * jfric_scale;
            if fl > 0.0f32 {
                let b_val = model_f[d.f_floss_b + i];
                let aref = -b_val * mat[mat_base + d.m_v_cur + i];
                let dw = model_f[d.f_floss_dw + i];
                let rf = fl / dw;
                let res = mat[mat_base + d.m_qacc_con + i] - aref;
                if res > -rf && res < rf {
                    bar_qvel_in[v_off + i] =
                        bar_qvel_in[v_off + i] - dw * mat[mat_base + d.m_qacc + i] * b_val;
                }
            }
        }
        i += 32;
    }
    sync_cube();
}
