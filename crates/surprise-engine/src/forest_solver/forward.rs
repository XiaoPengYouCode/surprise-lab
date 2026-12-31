//! Forward physics substep stages: pre-solve, primal Newton/noslip, and integration.

use cubecl::prelude::*;
use surprise_kernel::math::{Quat, Vec3};

use super::constraints::detect_and_build_constraints;
use super::dims::{ForestDims, JTYPE_BALL, JTYPE_FREE, NONE_U32};
use super::kinematics::compute_kin_and_dyn;
use super::linalg::{
    chol_factor_32, chol_solve_32, hess_add_rank1_32, hess_add_rank1_regs_32,
    scatter_sparse_to_hess_32, sparse_chol_factor_32, sparse_chol_solve_32, sparse_matvec_32,
};
use super::physics_eval::{
    eval_elliptic_gpu, eval_muscle_bias_gpu, eval_muscle_gain_gpu, eval_tendon_gpu,
};

/// Stage 1 of a forward physics substep: FK, CRBA, RNEA, actuator/passive forces, smooth
/// unconstrained solve, collision narrowphase, and constraint Jacobian assembly.
///
/// Writes handoff state (`M_sp`, `qacc_smooth`, `nrow`, `nec`, plus `L_sp` when `has_noslip`)
/// into `work` so `k_forest_step_post` runs Primal Newton + integration with much lower register
/// pressure and higher Apple GPU occupancy.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_forest_substep_pre(
    model_u: &[u32],
    model_f: &[f32],
    ctrl: &[f32],
    friction: &[f32],
    com: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat: &mut [f32],
    mat_base: usize,
    tape_buf: &mut [f32],
    w: usize,
    lane: usize,
    substep: u32,
    #[comptime] record: bool,
    #[comptime] d: ForestDims,
) {
    let base = w * d.work_fwd_stride;
    let q_off = mat_base + d.m_q_cur;
    let v_off = mat_base + d.m_v_cur;
    let u_off = w * d.nu;
    let com_off = w * 3;
    let dr_off = w * 6;
    let mass_scale = dr_params[dr_off];
    let kp_scale = dr_params[dr_off + 1];
    let kv_scale = dr_params[dr_off + 2];
    let motor_strength = dr_params[dr_off + 3];
    let jfric_scale = dr_params[dr_off + 4];
    let restitution = dr_params[dr_off + 5];
    let fric_scale = friction[w];

    // Record pre-step qpos/qvel/ctrl into tape before integration overwrites Shared state in-place.
    if record {
        let t_at = (w * d.substeps + (substep as usize)) * d.tape_stride;
        let off_v = t_at + d.nq;
        let off_u = off_v + d.nv;
        let mut i = lane;
        while i < d.nq {
            tape_buf[t_at + i] = mat[q_off + i];
            i += 32;
        }
        let mut i = lane;
        while i < d.nv {
            tape_buf[off_v + i] = mat[v_off + i];
            i += 32;
        }
        let mut i = lane;
        while i < d.nu {
            tape_buf[off_u + i] = ctrl[u_off + i];
            i += 32;
        }
    }

    compute_kin_and_dyn(
        model_u, model_f, com, com_off, mass_scale, work, base, mat, mat_base, lane, false, d,
    );

    // 32-lane parallel actuator + passive forces -> rhs = qfrc_act + qfrc_passive - bias.
    let passive_disabled = (d.disableflags & (1u32 << 5u32)) != 0u32;
    let act_disabled = (d.disableflags & (1u32 << 10u32)) != 0u32;
    let clampctrl_disabled = (d.disableflags & (1u32 << 7u32)) != 0u32;
    let mut i = lane;
    while i < d.nv {
        let mut f_tot = -mat[mat_base + d.m_bias + i];
        if !passive_disabled {
            f_tot -= (model_f[d.f_damping + i] * jfric_scale) * mat[v_off + i];
        }
        let act_id = model_u[d.u_act_idx + i];
        if !act_disabled && act_id != NONE_U32 {
            let flags = model_u[d.u_act_flags + i];
            let qa = model_u[d.u_act_qadr + i] as usize;
            let mut u = ctrl[u_off + (act_id as usize)];
            if (flags & 1u32) != 0u32 && !clampctrl_disabled {
                u = min(
                    max(u, model_f[d.f_act_ctrlr + i * 2]),
                    model_f[d.f_act_ctrlr + i * 2 + 1],
                );
            }
            let gear = model_f[d.f_act_gear + i];
            let gain = model_f[d.f_act_kp + i] * kp_scale;
            let mut force = gain * u;
            if (flags & 8u32) != 0u32 {
                force -= (model_f[d.f_act_kq + i] * kp_scale) * (gear * mat[q_off + qa]);
                force -= (model_f[d.f_act_kv + i] * kv_scale) * (gear * mat[v_off + i]);
            }
            if (flags & 2u32) != 0u32 {
                force = min(
                    max(force, model_f[d.f_act_afrc + i * 2] * motor_strength),
                    model_f[d.f_act_afrc + i * 2 + 1] * motor_strength,
                );
            }
            let mut tau = gear * force;
            if (flags & 4u32) != 0u32 {
                tau = min(
                    max(tau, model_f[d.f_act_frclim + i * 2] * motor_strength),
                    model_f[d.f_act_frclim + i * 2 + 1] * motor_strength,
                );
            }
            f_tot += tau;
        }
        mat[mat_base + d.m_rhs + i] = f_tot;
        i += 32;
    }
    sync_cube();

    // Passive tendon spring-damper forces and extra (tendon/muscle) actuators (comptime-gated).
    if (d.has_tendon || d.has_muscle) && lane == 0 {
        if d.has_tendon && !passive_disabled {
            let mut ti = 0usize;
            while ti < d.ntendon {
                let prm = d.f_tendon_prm + ti * 13;
                let stiff = model_f[prm];
                let damp = model_f[prm + 1];
                let l0 = model_f[prm + 2];
                if stiff != 0.0f32 || damp != 0.0f32 {
                    let tv = eval_tendon_gpu(model_u, model_f, mat, mat_base, work, base, ti, d);
                    let f_pass = -stiff * (tv.x - l0) - damp * tv.y;
                    let mut k = 0usize;
                    while k < d.nv {
                        mat[mat_base + d.m_rhs + k] =
                            mat[mat_base + d.m_rhs + k] + f_pass * work[base + d.w_t_j + k];
                        k += 1;
                    }
                }
                ti += 1;
            }
        }
        if d.n_extra_act > 0 && !act_disabled {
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
                let mut u = ctrl[u_off + act_id];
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

                let mut length = 0.0f32;
                let mut velocity = 0.0f32;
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
                    valid = true;
                } else if trntype == 0u32 && target != NONE_U32 {
                    let qa = (target >> 16u32) as usize;
                    let da = (target & 0xffffu32) as usize;
                    length = gear * mat[q_off + qa];
                    velocity = gear * mat[v_off + da];
                    valid = true;
                }
                if valid {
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
                    let mut force = gain * u + bias;
                    if (aflags & 2u32) != 0u32 {
                        force = min(
                            max(force, model_f[p_at + 3] * motor_strength),
                            model_f[p_at + 4] * motor_strength,
                        );
                    }
                    let tau = gear * force;
                    if trntype == 3u32 && d.has_tendon {
                        let mut k = 0usize;
                        while k < d.nv {
                            mat[mat_base + d.m_rhs + k] =
                                mat[mat_base + d.m_rhs + k] + tau * work[base + d.w_t_j + k];
                            k += 1;
                        }
                    } else {
                        let da = (target & 0xffffu32) as usize;
                        mat[mat_base + d.m_rhs + da] = mat[mat_base + d.m_rhs + da] + tau;
                    }
                }
                xa += 1;
            }
        }
    }
    if d.has_tendon || d.has_muscle {
        sync_cube();
    }

    // Smooth unconstrained acceleration qacc_smooth = M^{-1} rhs via tree-sparse Cholesky.
    sparse_chol_solve_32(
        model_u,
        mat,
        mat_base + d.m_sp_chol,
        mat_base + d.m_rhs,
        mat_base + d.m_qacc_sm,
        lane,
        d,
    );

    // 32-lane parallel contact detection + constraint row assembly.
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

    // Spill compact handoff state (`M_sp`, `qacc_smooth`, `nrow`, `nec`) into L2-resident `work`
    // for `k_forest_step_post`.
    let mut p = lane;
    while p < d.nnz {
        work[base + d.w_handoff_mass + p] = mat[mat_base + d.m_sp_mass + p];
        if d.has_noslip {
            work[base + d.w_handoff_chol + p] = mat[mat_base + d.m_sp_chol + p];
        }
        p += 32;
    }
    let mut i = lane;
    while i < d.nv {
        work[base + d.w_handoff_qacc_sm + i] = mat[mat_base + d.m_qacc_sm + i];
        i += 32;
    }
    if lane == 0 {
        work[base + d.w_handoff_aux] = mat[mat_base + d.m_aux];
        work[base + d.w_handoff_aux + 1] = mat[mat_base + d.m_aux + 1];
    }
    sync_cube();
}

/// Stage 2a of a forward physics substep: warm-start comparison, Primal Newton + Line Search,
/// and optional noslip post-processing. Leaves `qacc_con` in `mat[mat_base + d.m_qacc]`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_forest_substep_newton(
    model_u: &[u32],
    model_f: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat: &mut [f32],
    mat_base: usize,
    w: usize,
    lane: usize,
    #[comptime] d: ForestDims,
) {
    let base = w * d.work_fwd_stride;
    let dr_off = w * 6;
    let jfric_scale = dr_params[dr_off + 4];

    // Load compact handoff state (`M_sp`, `qacc_smooth`, `nrow`, `nec`) from `work` into Shared.
    // Note: `mat[m_wdir]` holds the warm-start `qacc_con` loaded by the caller, and `mat[m_qacc]`
    // starts at `qacc_smooth`, eliminating dedicated `m_qacc_sm`/`m_qacc_con` slots in Shared.
    let mut p = lane;
    while p < d.nnz {
        mat[mat_base + d.m_sp_mass + p] = work[base + d.w_handoff_mass + p];
        if d.has_noslip {
            mat[mat_base + d.m_sp_chol + p] = work[base + d.w_handoff_chol + p];
        }
        p += 32;
    }
    let mut i = lane;
    while i < d.nv {
        mat[mat_base + d.m_qacc + i] = work[base + d.w_handoff_qacc_sm + i];
        i += 32;
    }
    sync_cube();
    let nrow = work[base + d.w_handoff_aux] as usize;
    let mut nec = 0usize;
    if d.has_elliptic_cone {
        nec = work[base + d.w_handoff_aux + 1] as usize;
    }
    let impratio = model_f[d.f_opts + 4];
    if nrow > 0 || nec > 0 || d.has_frictionloss {
        let mut cost_sm = 0.0f32;
        let mut cost_warm = 0.0f32;
        // Coalesced 32-lane dot products for warm-start vs smooth primal cost,
        // caching `ja_sm` in `w_row_aux[2*r]` and `ja_w` in `w_row_aux[2*r + 1]` for iter 0.
        if d.nv <= 64usize {
            let lane1 = lane + 32usize;
            let mut sm0 = 0.0f32;
            let mut w0 = 0.0f32;
            let mut sm1 = 0.0f32;
            let mut w1 = 0.0f32;
            if lane < d.nv {
                sm0 = mat[mat_base + d.m_qacc + lane];
                w0 = mat[mat_base + d.m_wdir + lane];
            }
            if lane1 < d.nv {
                sm1 = mat[mat_base + d.m_qacc + lane1];
                w1 = mat[mat_base + d.m_wdir + lane1];
            }
            let mut r = 0usize;
            while r < nrow {
                let j_at = base + d.w_row_j + r * d.nv;
                let mut sm_p = 0.0f32;
                let mut w_p = 0.0f32;
                if lane < d.nv {
                    let jk = work[j_at + lane];
                    sm_p += jk * sm0;
                    w_p += jk * w0;
                }
                if lane1 < d.nv {
                    let jk = work[j_at + lane1];
                    sm_p += jk * sm1;
                    w_p += jk * w1;
                }
                let aref = work[base + d.w_row_aref + r];
                let ja_sm = plane_sum(sm_p) - aref;
                let ja_w = plane_sum(w_p) - aref;
                if lane == 0 {
                    work[base + d.w_row_aux + r * 2] = ja_sm;
                    work[base + d.w_row_aux + r * 2 + 1] = ja_w;
                }
                let dw = work[base + d.w_row_d + r];
                let bilat = work[base + d.w_row_bilat + r] > 0.5f32;
                if bilat || ja_sm < 0.0f32 {
                    cost_sm += 0.5f32 * dw * ja_sm * ja_sm;
                }
                if bilat || ja_w < 0.0f32 {
                    cost_warm += 0.5f32 * dw * ja_w * ja_w;
                }
                r += 1;
            }
        } else {
            let mut r = 0usize;
            while r < nrow {
                let j_at = base + d.w_row_j + r * d.nv;
                let mut sm_p = 0.0f32;
                let mut w_p = 0.0f32;
                let mut k = lane;
                while k < d.nv {
                    let jk = work[j_at + k];
                    sm_p += jk * mat[mat_base + d.m_qacc + k];
                    w_p += jk * mat[mat_base + d.m_wdir + k];
                    k += 32;
                }
                let aref = work[base + d.w_row_aref + r];
                let ja_sm = plane_sum(sm_p) - aref;
                let ja_w = plane_sum(w_p) - aref;
                if lane == 0 {
                    work[base + d.w_row_aux + r * 2] = ja_sm;
                    work[base + d.w_row_aux + r * 2 + 1] = ja_w;
                }
                let dw = work[base + d.w_row_d + r];
                let bilat = work[base + d.w_row_bilat + r] > 0.5f32;
                if bilat || ja_sm < 0.0f32 {
                    cost_sm += 0.5f32 * dw * ja_sm * ja_sm;
                }
                if bilat || ja_w < 0.0f32 {
                    cost_warm += 0.5f32 * dw * ja_w * ja_w;
                }
                r += 1;
            }
        }
        if d.has_elliptic_cone {
            let mut cost_sm_e = 0.0f32;
            let mut cost_warm_e = 0.0f32;
            let mut e = lane;
            while e < nec {
                let j0 = base + d.w_ec_j + e * 3 * d.nv;
                let j1 = j0 + d.nv;
                let j2 = j1 + d.nv;
                let m_at = base + d.w_ec_meta + e * 6;
                let mut rs0 = -work[m_at];
                let mut rs1 = -work[m_at + 1];
                let mut rs2 = -work[m_at + 2];
                let mut rw0 = rs0;
                let mut rw1 = rs1;
                let mut rw2 = rs2;
                let mut k = 0usize;
                while k < d.nv {
                    let as_k = mat[mat_base + d.m_qacc + k];
                    let aw_k = mat[mat_base + d.m_wdir + k];
                    rs0 += work[j0 + k] * as_k;
                    rs1 += work[j1 + k] * as_k;
                    rs2 += work[j2 + k] * as_k;
                    rw0 += work[j0 + k] * aw_k;
                    rw1 += work[j1 + k] * aw_k;
                    rw2 += work[j2 + k] * aw_k;
                    k += 1;
                }
                let d0 = work[m_at + 3];
                let mu1 = work[m_at + 4];
                let mu2 = work[m_at + 5];
                cost_sm_e += eval_elliptic_gpu(rs0, rs1, rs2, d0, mu1, mu2, impratio).cost;
                cost_warm_e += eval_elliptic_gpu(rw0, rw1, rw2, d0, mu1, mu2, impratio).cost;
                e += 32;
            }
            cost_sm += plane_sum(cost_sm_e);
            cost_warm += plane_sum(cost_warm_e);
        }
        if d.has_frictionloss {
            let mut c_sm_f = 0.0f32;
            let mut c_w_f = 0.0f32;
            let mut i = lane;
            while i < d.nv {
                let fl = model_f[d.f_floss + i] * jfric_scale;
                if fl > 0.0f32 {
                    let aref = -model_f[d.f_floss_b + i] * mat[mat_base + d.m_v_cur + i];
                    let dw = model_f[d.f_floss_dw + i];
                    let rf = fl / dw;
                    let rs = mat[mat_base + d.m_qacc + i] - aref;
                    if rs <= -rf {
                        c_sm_f += fl * (-0.5f32 * rf - rs);
                    } else if rs >= rf {
                        c_sm_f += fl * (rs - 0.5f32 * rf);
                    } else {
                        c_sm_f += 0.5f32 * dw * rs * rs;
                    }
                    let rw = mat[mat_base + d.m_wdir + i] - aref;
                    if rw <= -rf {
                        c_w_f += fl * (-0.5f32 * rf - rw);
                    } else if rw >= rf {
                        c_w_f += fl * (rw - 0.5f32 * rf);
                    } else {
                        c_w_f += 0.5f32 * dw * rw * rw;
                    }
                }
                i += 32;
            }
            cost_sm += plane_sum(c_sm_f);
            cost_warm += plane_sum(c_w_f);
        }

        // Add 0.5 * (warm - qacc_sm)^T M (warm - qacc_sm) via tree-sparse matvec.
        let mut i = lane;
        while i < d.nv {
            mat[mat_base + d.m_dir + i] =
                mat[mat_base + d.m_wdir + i] - mat[mat_base + d.m_qacc + i];
            i += 32;
        }
        sync_cube();
        sparse_matvec_32(
            model_u,
            mat,
            mat_base + d.m_sp_mass,
            mat_base + d.m_dir,
            mat_base + d.m_grad,
            lane,
            d,
        );
        let mut quad_p = 0.0f32;
        let mut i = lane;
        while i < d.nv {
            quad_p += 0.5f32 * mat[mat_base + d.m_dir + i] * mat[mat_base + d.m_grad + i];
            i += 32;
        }
        cost_warm += plane_sum(quad_p);
        // Initialize `mat[m_wdir]` = `M * (qacc - qacc_sm)` and `w_row_aux[2*r]` = initial residual.
        if cost_warm < cost_sm {
            let mut i = lane;
            while i < d.nv {
                mat[mat_base + d.m_qacc + i] = mat[mat_base + d.m_wdir + i];
                mat[mat_base + d.m_wdir + i] = mat[mat_base + d.m_grad + i];
                i += 32;
            }
            let mut r = lane;
            while r < nrow {
                work[base + d.w_row_aux + r * 2] = work[base + d.w_row_aux + r * 2 + 1];
                r += 32;
            }
        } else {
            let mut i = lane;
            while i < d.nv {
                mat[mat_base + d.m_wdir + i] = 0.0f32;
                i += 32;
            }
        }
        sync_cube();

        // 32-lane cooperative incremental primal Newton iterations in Shared<[f32]>.
        // Carries `M*(qacc - qacc_sm)` in `mat[m_wdir]` and `res = J*qacc - aref` in `w_row_aux[2*r]`,
        // skipping inactive rows completely and reusing factored L when active set is unchanged.
        let mut floss_act0 = 0u32;
        let mut floss_act1 = 0u32;
        let mut iter = 0usize;
        while iter < d.iterations {
            if d.nv <= 64usize && !d.has_elliptic_cone {
                let lane1 = lane + 32usize;
                let mut g0 = 0.0f32;
                let mut g1 = 0.0f32;
                if lane < d.nv {
                    g0 = mat[mat_base + d.m_wdir + lane];
                }
                if lane1 < d.nv {
                    g1 = mat[mat_base + d.m_wdir + lane1];
                }
                let mut diff_p = 0.0f32;
                let mut r = lane;
                while r < nrow {
                    let res = work[base + d.w_row_aux + r * 2];
                    let bilat = work[base + d.w_row_bilat + r] > 0.5f32;
                    let act_f = if bilat || res < 0.0f32 {
                        1.0f32
                    } else {
                        0.0f32
                    };
                    if iter > 0 && work[base + d.w_row_act + r] != act_f {
                        diff_p = 1.0f32;
                    }
                    work[base + d.w_row_act + r] = act_f;
                    r += 32;
                }
                if d.has_frictionloss {
                    if lane < d.nv {
                        let fl = model_f[d.f_floss + lane] * jfric_scale;
                        let mut act = 0u32;
                        if fl > 0.0f32 {
                            let aref =
                                -model_f[d.f_floss_b + lane] * mat[mat_base + d.m_v_cur + lane];
                            let dw = model_f[d.f_floss_dw + lane];
                            let rf = fl / dw;
                            let res = mat[mat_base + d.m_qacc + lane] - aref;
                            if res <= -rf {
                                g0 -= fl;
                            } else if res >= rf {
                                g0 += fl;
                            } else {
                                g0 += dw * res;
                                act = 1u32;
                            }
                        }
                        if iter > 0 && floss_act0 != act {
                            diff_p = 1.0f32;
                        }
                        floss_act0 = act;
                    }
                    if lane1 < d.nv {
                        let fl = model_f[d.f_floss + lane1] * jfric_scale;
                        let mut act = 0u32;
                        if fl > 0.0f32 {
                            let aref =
                                -model_f[d.f_floss_b + lane1] * mat[mat_base + d.m_v_cur + lane1];
                            let dw = model_f[d.f_floss_dw + lane1];
                            let rf = fl / dw;
                            let res = mat[mat_base + d.m_qacc + lane1] - aref;
                            if res <= -rf {
                                g1 -= fl;
                            } else if res >= rf {
                                g1 += fl;
                            } else {
                                g1 += dw * res;
                                act = 1u32;
                            }
                        }
                        if iter > 0 && floss_act1 != act {
                            diff_p = 1.0f32;
                        }
                        floss_act1 = act;
                    }
                }
                let set_changed = iter == 0 || plane_sum(diff_p) > 0.5f32;
                if set_changed {
                    scatter_sparse_to_hess_32(
                        model_u,
                        mat,
                        mat_base + d.m_sp_mass,
                        mat_base + d.m_hess,
                        lane,
                        d,
                    );
                } else {
                    sync_cube();
                }

                // Fused Pass 1 + Pass 2: read each active Jacobian row ONCE for both
                // register-accumulated gradient `(g0, g1)` and rank-1 Hessian update.
                let mut r = 0usize;
                while r < nrow {
                    if work[base + d.w_row_act + r] > 0.5f32 {
                        let j_at = base + d.w_row_j + r * d.nv;
                        let dw = work[base + d.w_row_d + r];
                        let wr = dw * work[base + d.w_row_aux + r * 2];
                        let mut j0 = 0.0f32;
                        let mut j1 = 0.0f32;
                        if lane < d.nv {
                            j0 = work[j_at + lane];
                            g0 += wr * j0;
                        }
                        if lane1 < d.nv {
                            j1 = work[j_at + lane1];
                            g1 += wr * j1;
                        }
                        if set_changed {
                            hess_add_rank1_regs_32(
                                mat,
                                mat_base + d.m_hess,
                                dw,
                                j0,
                                j1,
                                lane,
                                d.nv,
                            );
                        }
                    }
                    r += 1;
                }
                let mut g_sq_p = 0.0f32;
                if lane < d.nv {
                    g_sq_p += g0 * g0;
                    mat[mat_base + d.m_grad + lane] = -g0;
                }
                if lane1 < d.nv {
                    g_sq_p += g1 * g1;
                    mat[mat_base + d.m_grad + lane1] = -g1;
                }
                let g_sq = plane_sum(g_sq_p);
                if g_sq < 1e-12f32 {
                    break;
                }
                if set_changed {
                    if d.has_frictionloss {
                        if lane < d.nv && floss_act0 != 0u32 {
                            let diag_i = ((lane * (lane + 1)) >> 1usize) + lane;
                            mat[mat_base + d.m_hess + diag_i] =
                                mat[mat_base + d.m_hess + diag_i] + model_f[d.f_floss_dw + lane];
                        }
                        if lane1 < d.nv && floss_act1 != 0u32 {
                            let diag_i = ((lane1 * (lane1 + 1)) >> 1usize) + lane1;
                            mat[mat_base + d.m_hess + diag_i] =
                                mat[mat_base + d.m_hess + diag_i] + model_f[d.f_floss_dw + lane1];
                        }
                    }
                    sync_cube();
                    chol_factor_32(mat, mat_base + d.m_hess, mat_base + d.m_aux, lane, d.nv);
                } else {
                    sync_cube();
                }
            } else {
                let mut i = lane;
                while i < d.nv {
                    mat[mat_base + d.m_grad + i] = mat[mat_base + d.m_wdir + i];
                    i += 32;
                }
                let mut diff_p = 0.0f32;
                let mut r = lane;
                while r < nrow {
                    let res = work[base + d.w_row_aux + r * 2];
                    let bilat = work[base + d.w_row_bilat + r] > 0.5f32;
                    let act_f = if bilat || res < 0.0f32 {
                        1.0f32
                    } else {
                        0.0f32
                    };
                    if iter > 0 && !d.has_elliptic_cone && work[base + d.w_row_act + r] != act_f {
                        diff_p = 1.0f32;
                    }
                    work[base + d.w_row_act + r] = act_f;
                    r += 32;
                }
                if d.has_frictionloss {
                    if d.nv <= 64usize {
                        if lane < d.nv {
                            let fl = model_f[d.f_floss + lane] * jfric_scale;
                            let mut act = 0u32;
                            if fl > 0.0f32 {
                                let aref =
                                    -model_f[d.f_floss_b + lane] * mat[mat_base + d.m_v_cur + lane];
                                let dw = model_f[d.f_floss_dw + lane];
                                let rf = fl / dw;
                                let res = mat[mat_base + d.m_qacc + lane] - aref;
                                if res > -rf && res < rf {
                                    act = 1u32;
                                }
                            }
                            if iter > 0 && !d.has_elliptic_cone && floss_act0 != act {
                                diff_p = 1.0f32;
                            }
                            floss_act0 = act;
                        }
                        let lane1 = lane + 32usize;
                        if lane1 < d.nv {
                            let fl = model_f[d.f_floss + lane1] * jfric_scale;
                            let mut act = 0u32;
                            if fl > 0.0f32 {
                                let aref = -model_f[d.f_floss_b + lane1]
                                    * mat[mat_base + d.m_v_cur + lane1];
                                let dw = model_f[d.f_floss_dw + lane1];
                                let rf = fl / dw;
                                let res = mat[mat_base + d.m_qacc + lane1] - aref;
                                if res > -rf && res < rf {
                                    act = 1u32;
                                }
                            }
                            if iter > 0 && !d.has_elliptic_cone && floss_act1 != act {
                                diff_p = 1.0f32;
                            }
                            floss_act1 = act;
                        }
                    } else {
                        let mut i = lane;
                        while i < d.nv {
                            let fl = model_f[d.f_floss + i] * jfric_scale;
                            let mut act_f = 0.0f32;
                            if fl > 0.0f32 {
                                let aref =
                                    -model_f[d.f_floss_b + i] * mat[mat_base + d.m_v_cur + i];
                                let dw = model_f[d.f_floss_dw + i];
                                let rf = fl / dw;
                                let res = mat[mat_base + d.m_qacc + i] - aref;
                                if res > -rf && res < rf {
                                    act_f = 1.0f32;
                                }
                            }
                            if iter > 0
                                && !d.has_elliptic_cone
                                && work[base + d.w_floss_act + i] != act_f
                            {
                                diff_p = 1.0f32;
                            }
                            work[base + d.w_floss_act + i] = act_f;
                            i += 32;
                        }
                    }
                }
                let set_changed = iter == 0 || d.has_elliptic_cone || plane_sum(diff_p) > 0.5f32;
                sync_cube();

                // Pass 1: gradient over ONLY active rows (zero global reads for inactive rows).
                let mut r = 0usize;
                while r < nrow {
                    if work[base + d.w_row_act + r] > 0.5f32 {
                        let j_at = base + d.w_row_j + r * d.nv;
                        let wr = work[base + d.w_row_d + r] * work[base + d.w_row_aux + r * 2];
                        let mut k = lane;
                        while k < d.nv {
                            let jk = work[j_at + k];
                            if jk != 0.0f32 {
                                mat[mat_base + d.m_grad + k] =
                                    mat[mat_base + d.m_grad + k] + wr * jk;
                            }
                            k += 32;
                        }
                    }
                    r += 1;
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
                            let ak = mat[mat_base + d.m_qacc + k];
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
                                    mat[mat_base + d.m_grad + i] = mat[mat_base + d.m_grad + i]
                                        - (ji0 * ev.f0 + ji1 * ev.f1 + ji2 * ev.f2);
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
                            let res = mat[mat_base + d.m_qacc + i] - aref;
                            let mut g_add = dw * res;
                            if res <= -rf {
                                g_add = -fl;
                            } else if res >= rf {
                                g_add = fl;
                            }
                            mat[mat_base + d.m_grad + i] = mat[mat_base + d.m_grad + i] + g_add;
                        }
                        i += 32;
                    }
                }
                let mut g_sq_p = 0.0f32;
                let mut i = lane;
                while i < d.nv {
                    let gi = mat[mat_base + d.m_grad + i];
                    g_sq_p += gi * gi;
                    mat[mat_base + d.m_grad + i] = -gi;
                    i += 32;
                }
                let g_sq = plane_sum(g_sq_p);
                if g_sq < 1e-12f32 {
                    break;
                }

                // Pass 2: rebuild & factor H only if active set changed (or elliptic cone).
                if set_changed {
                    scatter_sparse_to_hess_32(
                        model_u,
                        mat,
                        mat_base + d.m_sp_mass,
                        mat_base + d.m_hess,
                        lane,
                        d,
                    );
                    let mut r = 0usize;
                    while r < nrow {
                        if work[base + d.w_row_act + r] > 0.5f32 {
                            let j_at = base + d.w_row_j + r * d.nv;
                            let dw = work[base + d.w_row_d + r];
                            hess_add_rank1_32(
                                work,
                                j_at,
                                dw,
                                mat,
                                mat_base + d.m_hess,
                                mat_base + d.m_row_buf,
                                lane,
                                d.nv,
                            );
                        }
                        r += 1;
                    }
                    if d.nv > 32usize && d.nv <= 64usize {
                        sync_cube();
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
                                let ak = mat[mat_base + d.m_qacc + k];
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
                                            let v = h0 * work[j0 + j]
                                                + h1 * work[j1 + j]
                                                + h2 * work[j2 + j];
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
                        sync_cube();
                    }
                    if d.has_frictionloss {
                        if d.nv <= 64usize {
                            if lane < d.nv && floss_act0 != 0u32 {
                                let diag_i = ((lane * (lane + 1)) >> 1usize) + lane;
                                mat[mat_base + d.m_hess + diag_i] = mat
                                    [mat_base + d.m_hess + diag_i]
                                    + model_f[d.f_floss_dw + lane];
                            }
                            let lane1 = lane + 32usize;
                            if lane1 < d.nv && floss_act1 != 0u32 {
                                let diag_i = ((lane1 * (lane1 + 1)) >> 1usize) + lane1;
                                mat[mat_base + d.m_hess + diag_i] = mat
                                    [mat_base + d.m_hess + diag_i]
                                    + model_f[d.f_floss_dw + lane1];
                            }
                        } else {
                            let mut i = lane;
                            while i < d.nv {
                                let fl = model_f[d.f_floss + i] * jfric_scale;
                                if fl > 0.0f32 && work[base + d.w_floss_act + i] > 0.5f32 {
                                    let diag_i = ((i * (i + 1)) >> 1usize) + i;
                                    mat[mat_base + d.m_hess + diag_i] = mat
                                        [mat_base + d.m_hess + diag_i]
                                        + model_f[d.f_floss_dw + i];
                                }
                                i += 32;
                            }
                        }
                        sync_cube();
                    }
                    chol_factor_32(mat, mat_base + d.m_hess, mat_base + d.m_aux, lane, d.nv);
                }
            }
            chol_solve_32(
                mat,
                mat_base + d.m_hess,
                mat_base + d.m_grad,
                mat_base + d.m_dir,
                lane,
                d.nv,
            );

            // 32-lane parallel 1D line search along qacc + alpha * dir.
            sparse_matvec_32(
                model_u,
                mat,
                mat_base + d.m_sp_mass,
                mat_base + d.m_dir,
                mat_base + d.m_rhs,
                lane,
                d,
            );
            let mut g0_p = 0.0f32;
            let mut h0_p = 0.0f32;
            let mut i = lane;
            while i < d.nv {
                let di = mat[mat_base + d.m_dir + i];
                g0_p += di * mat[mat_base + d.m_wdir + i];
                h0_p += di * mat[mat_base + d.m_rhs + i];
                i += 32;
            }
            let g0 = plane_sum(g0_p);
            let h0 = plane_sum(h0_p);

            // Coalesced 32-lane `jd = J_r · dir` (`jb = res` is already stored in `w_row_aux[2*r]`).
            if d.nv <= 64usize {
                let lane1 = lane + 32usize;
                let mut dir0 = 0.0f32;
                let mut dir1 = 0.0f32;
                if lane < d.nv {
                    dir0 = mat[mat_base + d.m_dir + lane];
                }
                if lane1 < d.nv {
                    dir1 = mat[mat_base + d.m_dir + lane1];
                }
                let mut r = 0usize;
                while r < nrow {
                    let j_at = base + d.w_row_j + r * d.nv;
                    let mut jd_p = 0.0f32;
                    if lane < d.nv {
                        jd_p += work[j_at + lane] * dir0;
                    }
                    if lane1 < d.nv {
                        jd_p += work[j_at + lane1] * dir1;
                    }
                    let jd = plane_sum(jd_p);
                    if lane == 0 {
                        work[base + d.w_row_aux + r * 2 + 1] = jd;
                    }
                    r += 1;
                }
            } else {
                let mut r = 0usize;
                while r < nrow {
                    let j_at = base + d.w_row_j + r * d.nv;
                    let mut jd_p = 0.0f32;
                    let mut k = lane;
                    while k < d.nv {
                        jd_p += work[j_at + k] * mat[mat_base + d.m_dir + k];
                        k += 32;
                    }
                    let jd = plane_sum(jd_p);
                    if lane == 0 {
                        work[base + d.w_row_aux + r * 2 + 1] = jd;
                    }
                    r += 1;
                }
            }
            if d.has_elliptic_cone {
                let mut e = lane;
                while e < nec {
                    let j0 = base + d.w_ec_j + e * 3 * d.nv;
                    let j1 = j0 + d.nv;
                    let j2 = j1 + d.nv;
                    let m_at = base + d.w_ec_meta + e * 6;
                    let mut rb0 = -work[m_at];
                    let mut rb1 = -work[m_at + 1];
                    let mut rb2 = -work[m_at + 2];
                    let mut dr0 = 0.0f32;
                    let mut dr1 = 0.0f32;
                    let mut dr2 = 0.0f32;
                    let mut k = 0usize;
                    while k < d.nv {
                        let ak = mat[mat_base + d.m_qacc + k];
                        let dk = mat[mat_base + d.m_dir + k];
                        let w0 = work[j0 + k];
                        let w1 = work[j1 + k];
                        let w2 = work[j2 + k];
                        rb0 += w0 * ak;
                        rb1 += w1 * ak;
                        rb2 += w2 * ak;
                        dr0 += w0 * dk;
                        dr1 += w1 * dk;
                        dr2 += w2 * dk;
                        k += 1;
                    }
                    let ax_at = base + d.w_ec_aux + e * 6;
                    work[ax_at] = rb0;
                    work[ax_at + 1] = rb1;
                    work[ax_at + 2] = rb2;
                    work[ax_at + 3] = dr0;
                    work[ax_at + 4] = dr1;
                    work[ax_at + 5] = dr2;
                    e += 32;
                }
            }
            sync_cube();

            // Hoist loop-invariant frictionloss parameters into registers for `nv <= 64` so
            // the 8-iteration line search avoids reloading `model_f` + `Shared` every iteration.
            let mut fl0 = 0.0f32;
            let mut dw0 = 0.0f32;
            let mut rf0 = 0.0f32;
            let mut r0_base = 0.0f32;
            let mut d0 = 0.0f32;
            let mut fl1 = 0.0f32;
            let mut dw1 = 0.0f32;
            let mut rf1 = 0.0f32;
            let mut r1_base = 0.0f32;
            let mut d1_reg = 0.0f32;
            if d.has_frictionloss && d.nv <= 64 {
                if lane < d.nv {
                    fl0 = model_f[d.f_floss + lane] * jfric_scale;
                    if fl0 > 0.0f32 {
                        let aref0 = -model_f[d.f_floss_b + lane] * mat[mat_base + d.m_v_cur + lane];
                        dw0 = model_f[d.f_floss_dw + lane];
                        rf0 = fl0 / dw0;
                        r0_base = mat[mat_base + d.m_qacc + lane] - aref0;
                        d0 = mat[mat_base + d.m_dir + lane];
                    }
                }
                let lane1 = lane + 32;
                if lane1 < d.nv {
                    fl1 = model_f[d.f_floss + lane1] * jfric_scale;
                    if fl1 > 0.0f32 {
                        let aref1 =
                            -model_f[d.f_floss_b + lane1] * mat[mat_base + d.m_v_cur + lane1];
                        dw1 = model_f[d.f_floss_dw + lane1];
                        rf1 = fl1 / dw1;
                        r1_base = mat[mat_base + d.m_qacc + lane1] - aref1;
                        d1_reg = mat[mat_base + d.m_dir + lane1];
                    }
                }
            }

            let mut ls_lo = 0.0f32;
            let mut ls_hi = 2.0f32;
            let mut ls_has_hi = false;
            let mut alpha = 1.0f32;
            let mut ls = 0usize;
            while ls < d.ls_iterations {
                let mut d1_p = 0.0f32;
                let mut d2_p = 0.0f32;
                let mut r = lane;
                while r < nrow {
                    let jb = work[base + d.w_row_aux + r * 2];
                    let jd = work[base + d.w_row_aux + r * 2 + 1];
                    let res = jb + alpha * jd;
                    let bilat = work[base + d.w_row_bilat + r] > 0.5f32;
                    if bilat || res < 0.0f32 {
                        let dw = work[base + d.w_row_d + r];
                        d1_p += dw * res * jd;
                        d2_p += dw * jd * jd;
                    }
                    r += 32;
                }
                if d.has_elliptic_cone {
                    let mut e = lane;
                    while e < nec {
                        let ax_at = base + d.w_ec_aux + e * 6;
                        let m_at = base + d.w_ec_meta + e * 6;
                        let dr0 = work[ax_at + 3];
                        let dr1 = work[ax_at + 4];
                        let dr2 = work[ax_at + 5];
                        let ev = eval_elliptic_gpu(
                            work[ax_at] + alpha * dr0,
                            work[ax_at + 1] + alpha * dr1,
                            work[ax_at + 2] + alpha * dr2,
                            work[m_at + 3],
                            work[m_at + 4],
                            work[m_at + 5],
                            impratio,
                        );
                        d1_p -= ev.f0 * dr0 + ev.f1 * dr1 + ev.f2 * dr2;
                        d2_p += dr0 * (ev.h00 * dr0 + ev.h01 * dr1 + ev.h02 * dr2)
                            + dr1 * (ev.h01 * dr0 + ev.h11 * dr1 + ev.h12 * dr2)
                            + dr2 * (ev.h02 * dr0 + ev.h12 * dr1 + ev.h22 * dr2);
                        e += 32;
                    }
                }
                if d.has_frictionloss {
                    if d.nv <= 64 {
                        if fl0 > 0.0f32 {
                            let res = r0_base + alpha * d0;
                            if res <= -rf0 {
                                d1_p -= fl0 * d0;
                            } else if res >= rf0 {
                                d1_p += fl0 * d0;
                            } else {
                                d1_p += dw0 * res * d0;
                                d2_p += dw0 * d0 * d0;
                            }
                        }
                        if fl1 > 0.0f32 {
                            let res = r1_base + alpha * d1_reg;
                            if res <= -rf1 {
                                d1_p -= fl1 * d1_reg;
                            } else if res >= rf1 {
                                d1_p += fl1 * d1_reg;
                            } else {
                                d1_p += dw1 * res * d1_reg;
                                d2_p += dw1 * d1_reg * d1_reg;
                            }
                        }
                    } else {
                        let mut i = lane;
                        while i < d.nv {
                            let fl = model_f[d.f_floss + i] * jfric_scale;
                            if fl > 0.0f32 {
                                let aref =
                                    -model_f[d.f_floss_b + i] * mat[mat_base + d.m_v_cur + i];
                                let dw = model_f[d.f_floss_dw + i];
                                let rf = fl / dw;
                                let di = mat[mat_base + d.m_dir + i];
                                let res = (mat[mat_base + d.m_qacc + i] - aref) + alpha * di;
                                if res <= -rf {
                                    d1_p -= fl * di;
                                } else if res >= rf {
                                    d1_p += fl * di;
                                } else {
                                    d1_p += dw * res * di;
                                    d2_p += dw * di * di;
                                }
                            }
                            i += 32;
                        }
                    }
                }
                let d1 = g0 + alpha * h0 + plane_sum(d1_p);
                let d2 = h0 + plane_sum(d2_p);
                if f32::abs(d1) < 1e-8f32 {
                    break;
                }
                if d1 < 0.0f32 {
                    ls_lo = alpha;
                } else {
                    ls_hi = alpha;
                    ls_has_hi = true;
                }
                let mut next = min(alpha * 2.0f32, 2.0f32);
                if ls_has_hi {
                    next = 0.5f32 * (ls_lo + ls_hi);
                }
                if d2 > 1e-14f32 {
                    let cand = alpha - d1 / d2;
                    if cand > ls_lo && cand < ls_hi {
                        next = cand;
                    }
                }
                let diff = f32::abs(next - alpha);
                alpha = next;
                if diff < 1e-7f32 {
                    break;
                }
                ls += 1;
            }

            let mut step_sq_p = 0.0f32;
            let mut i = lane;
            while i < d.nv {
                let delta = alpha * mat[mat_base + d.m_dir + i];
                mat[mat_base + d.m_qacc + i] = mat[mat_base + d.m_qacc + i] + delta;
                mat[mat_base + d.m_wdir + i] =
                    mat[mat_base + d.m_wdir + i] + alpha * mat[mat_base + d.m_rhs + i];
                step_sq_p += delta * delta;
                i += 32;
            }
            let mut r = lane;
            while r < nrow {
                work[base + d.w_row_aux + r * 2] =
                    work[base + d.w_row_aux + r * 2] + alpha * work[base + d.w_row_aux + r * 2 + 1];
                r += 32;
            }
            let step_sq = plane_sum(step_sq_p);
            sync_cube();
            if step_sq < 1e-14f32 {
                break;
            }
            iter += 1;
        }
    }

    // Optional MuJoCo noslip post-processing (`options.noslip_iterations > 0`, elliptic contacts).
    if d.has_noslip && d.has_elliptic_cone && nec > 0 {
        let tol = model_f[d.f_opts + 5];
        // Initialize current tangential forces ft in work[w_ec_aux + e*6 + 0..3] = [fn_cap, f1, f2].
        let mut e = lane;
        while e < nec {
            let j0 = base + d.w_ec_j + e * 3 * d.nv;
            let j1 = j0 + d.nv;
            let j2 = j1 + d.nv;
            let m_at = base + d.w_ec_meta + e * 6;
            let mut r0 = -work[m_at];
            let mut r1 = -work[m_at + 1];
            let mut r2 = -work[m_at + 2];
            let mut k = 0usize;
            while k < d.nv {
                let ak = mat[mat_base + d.m_qacc + k];
                r0 += work[j0 + k] * ak;
                r1 += work[j1 + k] * ak;
                r2 += work[j2 + k] * ak;
                k += 1;
            }
            let ev = eval_elliptic_gpu(
                r0,
                r1,
                r2,
                work[m_at + 3],
                work[m_at + 4],
                work[m_at + 5],
                impratio,
            );
            let ax_at = base + d.w_ec_aux + e * 6;
            work[ax_at] = ev.f0;
            work[ax_at + 1] = ev.f1;
            work[ax_at + 2] = ev.f2;
            // MuJoCo `mj_solNoSlip` removes tangential regularization R while keeping
            // the original tangential reference acceleration `aref = -B * v_t`.
            work[ax_at + 3] = work[m_at + 1];
            work[ax_at + 4] = work[m_at + 2];
            e += 32;
        }
        sync_cube();
        let mut ns_it = 0usize;
        while ns_it < d.noslip_iterations {
            let mut max_d = 0.0f32;
            let mut e = 0usize;
            while e < nec {
                let ax_at = base + d.w_ec_aux + e * 6;
                let fn_cap = work[ax_at];
                if fn_cap > 1e-10f32 {
                    let j1 = base + d.w_ec_j + e * 3 * d.nv + d.nv;
                    let j2 = j1 + d.nv;
                    // Solve M^{-1} jt1 -> mat[m_grad], M^{-1} jt2 -> mat[m_dir].
                    let mut k = lane;
                    while k < d.nv {
                        mat[mat_base + d.m_rhs + k] = work[j1 + k];
                        k += 32;
                    }
                    sync_cube();
                    sparse_chol_solve_32(
                        model_u,
                        mat,
                        mat_base + d.m_sp_chol,
                        mat_base + d.m_rhs,
                        mat_base + d.m_grad,
                        lane,
                        d,
                    );
                    let mut k = lane;
                    while k < d.nv {
                        mat[mat_base + d.m_rhs + k] = work[j2 + k];
                        k += 32;
                    }
                    sync_cube();
                    sparse_chol_solve_32(
                        model_u,
                        mat,
                        mat_base + d.m_sp_chol,
                        mat_base + d.m_rhs,
                        mat_base + d.m_dir,
                        lane,
                        d,
                    );
                    let mut a11_p = 0.0f32;
                    let mut a12_p = 0.0f32;
                    let mut a22_p = 0.0f32;
                    let mut ja1_p = 0.0f32;
                    let mut ja2_p = 0.0f32;
                    let mut k = lane;
                    while k < d.nv {
                        let w1 = work[j1 + k];
                        let w2 = work[j2 + k];
                        let m1 = mat[mat_base + d.m_grad + k];
                        let m2 = mat[mat_base + d.m_dir + k];
                        let ak = mat[mat_base + d.m_qacc + k];
                        a11_p += w1 * m1;
                        a12_p += w1 * m2;
                        a22_p += w2 * m2;
                        ja1_p += w1 * ak;
                        ja2_p += w2 * ak;
                        k += 32;
                    }
                    let a11 = plane_sum(a11_p);
                    let a12 = plane_sum(a12_p);
                    let a22 = plane_sum(a22_p);
                    let f1_old = work[ax_at + 1];
                    let f2_old = work[ax_at + 2];
                    let r1 = plane_sum(ja1_p) - work[ax_at + 3] - (a11 * f1_old + a12 * f2_old);
                    let r2 = plane_sum(ja2_p) - work[ax_at + 4] - (a12 * f1_old + a22 * f2_old);
                    let det = a11 * a22 - a12 * a12;
                    let mut f1 = 0.0f32;
                    let mut f2 = 0.0f32;
                    if det > 1e-12f32 {
                        f1 = (-a22 * r1 + a12 * r2) / det;
                        f2 = (a12 * r1 - a11 * r2) / det;
                    }
                    let m_at = base + d.w_ec_meta + e * 6;
                    let mu1 = work[m_at + 4];
                    let mu2 = work[m_at + 5];
                    let s1 = f1 / mu1;
                    let s2 = f2 / mu2;
                    let nrm = (s1 * s1 + s2 * s2).sqrt();
                    if nrm > fn_cap {
                        let sc = fn_cap / nrm;
                        f1 *= sc;
                        f2 *= sc;
                    }
                    let df1 = f1 - f1_old;
                    let df2 = f2 - f2_old;
                    max_d = max(max_d, max(f32::abs(df1), f32::abs(df2)));
                    if lane == 0 {
                        work[ax_at + 1] = f1;
                        work[ax_at + 2] = f2;
                    }
                    let mut k = lane;
                    while k < d.nv {
                        mat[mat_base + d.m_qacc + k] = mat[mat_base + d.m_qacc + k]
                            + mat[mat_base + d.m_grad + k] * df1
                            + mat[mat_base + d.m_dir + k] * df2;
                        k += 32;
                    }
                    sync_cube();
                }
                e += 1;
            }
            if max_d < tol {
                break;
            }
            ns_it += 1;
        }
    }
    sync_cube();
}

/// Stage 2b of a forward physics substep: `implicitfast` / `eulerdamp` tree-sparse solve,
/// Euler velocity update, optional contact force readout, and optional tape tail.
/// Needs NO `m_hess` in Shared (`3,308 B` for G1 -> max 8 TG/core occupancy).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_forest_substep_integrate(
    model_u: &[u32],
    model_f: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat: &mut [f32],
    mat_base: usize,
    tape_buf: &mut [f32],
    contact_forces: &mut [f32],
    w: usize,
    lane: usize,
    substep: u32,
    #[comptime] record: bool,
    #[comptime] compute_contact_forces: bool,
    #[comptime] d: ForestDims,
) {
    let base = w * d.work_fwd_stride;
    let v_off = mat_base + d.m_v_cur;
    let dr_off = w * 6;
    let kv_scale = dr_params[dr_off + 2];
    let jfric_scale = dr_params[dr_off + 4];
    let dt = model_f[d.f_opts + 3];
    let impratio = model_f[d.f_opts + 4];
    let passive_disabled = (d.disableflags & (1u32 << 5u32)) != 0u32;

    let nrow = work[base + d.w_handoff_aux] as usize;
    let mut nec = 0usize;
    if d.has_elliptic_cone {
        nec = work[base + d.w_handoff_aux + 1] as usize;
    }

    // Stage 2: implicitfast / eulerdamp post-solve M_eff * qacc_int = M * qacc_con
    // via tree-sparse Cholesky (M_eff adds only diagonal entries -> exact same sparsity!).
    // Result `qacc_int` is written into `mat[mat_base + d.m_rhs]` (in-place solve).
    let eulerdamp_disabled = (d.disableflags & (1u32 << 16u32)) != 0u32;
    let implicit_damp = (d.integrator == 3u32) || (d.integrator == 0u32 && !eulerdamp_disabled);
    if implicit_damp {
        let mut p = lane;
        while p < d.nnz {
            mat[mat_base + d.m_sp_mass + p] = work[base + d.w_handoff_mass + p];
            p += 32;
        }
        sync_cube();
        sparse_matvec_32(
            model_u,
            mat,
            mat_base + d.m_sp_mass,
            mat_base + d.m_wdir,
            mat_base + d.m_rhs,
            lane,
            d,
        );
        // Add implicit damping to diagonal entries of M_sp in-place before sparse Cholesky.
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
            mat[mat_base + d.m_sp_mass + diag_idx] = mat[mat_base + d.m_sp_mass + diag_idx] + extra;
            i += 32;
        }
        sync_cube();
        // Add tree-sparse implicit tendon damping (matches MuJoCo `implicitfast` to 12 digits).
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
                                mat[mat_base + d.m_sp_mass + p] = mat[mat_base + d.m_sp_mass + p]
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
            mat_base + d.m_rhs,
            lane,
            d,
        );
    } else {
        let mut i = lane;
        while i < d.nv {
            mat[mat_base + d.m_rhs + i] = mat[mat_base + d.m_wdir + i];
            i += 32;
        }
        sync_cube();
    }

    // 32-lane parallel in-place semi-implicit Euler velocity update in Shared
    // (position integration runs directly into `qpos_out` in `k_forest_step_integrate`).
    let mut i = lane;
    while i < d.nv {
        mat[v_off + i] = mat[v_off + i] + dt * mat[mat_base + d.m_rhs + i];
        i += 32;
    }
    sync_cube();

    // Accumulate per-body normal contact force magnitudes (in Newtons) on the final substep
    // only when requested by the caller (`#[comptime] compute_contact_forces`).
    if compute_contact_forces && (substep as usize) + 1 == d.substeps {
        let mut b_cf = lane;
        while b_cf < d.nb {
            contact_forces[w * d.nb + b_cf] = 0.0f32;
            b_cf += 32;
        }
        sync_cube();
        if !d.has_noslip {
            // Pyramidal residuals `dot(J_r, qacc_con) - aref` are already up to date in
            // `work[w_row_aux + r * 2]` from warm-start + Newton line-search updates.
            if lane == 0 {
                let mut r = 0usize;
                while r < nrow {
                    let tag = work[base + d.w_row_meta + r * 6];
                    if tag >= 0.0f32 {
                        let res = work[base + d.w_row_aux + r * 2];
                        if res < 0.0f32 {
                            let f_n = -work[base + d.w_row_d + r] * res;
                            let ci = (tag + 0.5f32) as usize;
                            let b1 = work[base + d.w_con_meta + ci * 4 + 1] as usize;
                            let b2 = work[base + d.w_con_meta + ci * 4 + 2] as usize;
                            if b1 > 0 {
                                contact_forces[w * d.nb + b1] = contact_forces[w * d.nb + b1] + f_n;
                            }
                            if b2 > 0 {
                                contact_forces[w * d.nb + b2] = contact_forces[w * d.nb + b2] + f_n;
                            }
                        }
                    }
                    r += 1;
                }
            }
        } else {
            let mut r = 0usize;
            while r < nrow {
                let tag = work[base + d.w_row_meta + r * 6];
                if tag >= 0.0f32 {
                    let j_at = base + d.w_row_j + r * d.nv;
                    let mut dot_p = 0.0f32;
                    let mut k = lane;
                    while k < d.nv {
                        dot_p += work[j_at + k] * mat[mat_base + d.m_wdir + k];
                        k += 32;
                    }
                    let res = plane_sum(dot_p) - work[base + d.w_row_aref + r];
                    if lane == 0 && res < 0.0f32 {
                        let f_n = -work[base + d.w_row_d + r] * res;
                        let ci = (tag + 0.5f32) as usize;
                        let b1 = work[base + d.w_con_meta + ci * 4 + 1] as usize;
                        let b2 = work[base + d.w_con_meta + ci * 4 + 2] as usize;
                        if b1 > 0 {
                            contact_forces[w * d.nb + b1] = contact_forces[w * d.nb + b1] + f_n;
                        }
                        if b2 > 0 {
                            contact_forces[w * d.nb + b2] = contact_forces[w * d.nb + b2] + f_n;
                        }
                    }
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
                    let ak = mat[mat_base + d.m_wdir + k];
                    p0 += work[j0 + k] * ak;
                    p1 += work[j1 + k] * ak;
                    p2 += work[j2 + k] * ak;
                    k += 32;
                }
                let m_at = base + d.w_ec_meta + e * 6;
                let r0 = plane_sum(p0) - work[m_at];
                let r1 = plane_sum(p1) - work[m_at + 1];
                let r2 = plane_sum(p2) - work[m_at + 2];
                if lane == 0 {
                    let ev = eval_elliptic_gpu(
                        r0,
                        r1,
                        r2,
                        work[m_at + 3],
                        work[m_at + 4],
                        work[m_at + 5],
                        impratio,
                    );
                    if ev.f0 > 0.0f32 {
                        let ci = (work[base + d.w_ec_ci + e] + 0.5f32) as usize;
                        let b1 = work[base + d.w_con_meta + ci * 4 + 1] as usize;
                        let b2 = work[base + d.w_con_meta + ci * 4 + 2] as usize;
                        if b1 > 0 {
                            contact_forces[w * d.nb + b1] = contact_forces[w * d.nb + b1] + ev.f0;
                        }
                        if b2 > 0 {
                            contact_forces[w * d.nb + b2] = contact_forces[w * d.nb + b2] + ev.f0;
                        }
                    }
                }
                e += 1;
            }
        }
    }

    // 32-lane parallel post-step tape recording if requested.
    if record {
        let t_at = (w * d.substeps + (substep as usize)) * d.tape_stride;
        let off_a = t_at + d.nq + d.nv + d.nu;
        let off_ac = off_a + d.nv;
        let off_vo = off_ac + d.nv;
        let mut i = lane;
        while i < d.nv {
            tape_buf[off_a + i] = mat[mat_base + d.m_rhs + i];
            tape_buf[off_ac + i] = mat[mat_base + d.m_wdir + i];
            tape_buf[off_vo + i] = mat[v_off + i];
            i += 32;
        }
    }
    sync_cube();
}

/// 32-lane parallel direct semi-implicit Euler `qpos` integration into `qpos_out`
/// (eliminates staging `qpos` through Shared memory in `k_forest_step_post`).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn integrate_qpos_32(
    model_u: &[u32],
    qpos_in: &[f32],
    qpos_out: &mut [f32],
    mat: &mut [f32],
    v_off: usize,
    q_off: usize,
    dt: f32,
    lane: usize,
    #[comptime] from_out: bool,
    #[comptime] d: ForestDims,
) {
    let mut b = 1usize + lane;
    while b < d.nb {
        let jt = model_u[d.u_jtype + b];
        let qa = model_u[d.u_qadr + b] as usize;
        let da = model_u[d.u_dadr + b] as usize;
        if jt == JTYPE_FREE {
            let mut k = 0usize;
            while k < 3 {
                let cur = if from_out {
                    qpos_out[q_off + qa + k]
                } else {
                    qpos_in[q_off + qa + k]
                };
                qpos_out[q_off + qa + k] = cur + dt * mat[v_off + da + k];
                k += 1;
            }
            let q = if from_out {
                Quat::load_mut(qpos_out, q_off + qa + 3).normalized()
            } else {
                Quat::load(qpos_in, q_off + qa + 3).normalized()
            };
            let wv = Vec3::load_mut(mat, v_off + da + 3);
            let w_norm = wv.dot(wv).sqrt();
            let angle = w_norm * dt;
            let mut dq = Quat::from_vector(1.0f32, wv.scale(0.5f32 * dt)).normalized();
            if angle > 1e-7f32 {
                let half = 0.5f32 * angle;
                dq = Quat::from_vector(half.cos(), wv.scale(half.sin() / w_norm));
            }
            let qn = q.mul(dq).normalized();
            qn.store(qpos_out, q_off + qa + 3);
        } else if d.has_ball && jt == JTYPE_BALL {
            let q = if from_out {
                Quat::load_mut(qpos_out, q_off + qa).normalized()
            } else {
                Quat::load(qpos_in, q_off + qa).normalized()
            };
            let wv = Vec3::load_mut(mat, v_off + da);
            let w_norm = wv.dot(wv).sqrt();
            let angle = w_norm * dt;
            let mut dq = Quat::from_vector(1.0f32, wv.scale(0.5f32 * dt)).normalized();
            if angle > 1e-7f32 {
                let half = 0.5f32 * angle;
                dq = Quat::from_vector(half.cos(), wv.scale(half.sin() / w_norm));
            }
            let qn = q.mul(dq).normalized();
            qn.store(qpos_out, q_off + qa);
        } else {
            let cur = if from_out {
                qpos_out[q_off + qa]
            } else {
                qpos_in[q_off + qa]
            };
            qpos_out[q_off + qa] = cur + dt * mat[v_off + da];
        }
        b += 32;
    }
}
