//! GPU evaluators for elliptic friction cones, muscles, tendons, and constraint impedance.

use cubecl::prelude::*;
use surprise_kernel::math::{Quat, Vec3};

use super::dims::ForestDims;
use super::linalg::{joint_dof_width, spatial_origin_work};

/// Output of MuJoCo's exact 3-zone primal elliptic friction cone evaluation.
#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub(super) struct EllipticEval {
    pub(super) cost: f32,
    pub(super) f0: f32,
    pub(super) f1: f32,
    pub(super) f2: f32,
    pub(super) h00: f32,
    pub(super) h01: f32,
    pub(super) h02: f32,
    pub(super) h11: f32,
    pub(super) h12: f32,
    pub(super) h22: f32,
}

#[cube]
pub(super) fn eval_elliptic_gpu(
    r0: f32,
    r1: f32,
    r2: f32,
    d0: f32,
    mu1_in: f32,
    mu2_in: f32,
    impratio_in: f32,
) -> EllipticEval {
    let gamma = max(impratio_in, 1e-12f32);
    let mu1 = max(mu1_in, 1e-5f32);
    let mu2 = max(mu2_in, 1e-5f32);
    let gamma_eff = gamma / (mu1 * mu1);
    let n = r0;
    let t1 = mu1 * r1;
    let t2 = mu2 * r2;
    let t = (t1 * t1 + t2 * t2).sqrt();

    let mut cost = 0.0f32;
    let mut f0 = 0.0f32;
    let mut f1 = 0.0f32;
    let mut f2 = 0.0f32;
    let mut h00 = 0.0f32;
    let mut h01 = 0.0f32;
    let mut h02 = 0.0f32;
    let mut h11 = 0.0f32;
    let mut h12 = 0.0f32;
    let mut h22 = 0.0f32;

    if n < t {
        if n + gamma_eff * t <= 0.0f32 {
            // Zone 2: Sticking (quadratic).
            let d1 = d0 * gamma;
            let ratio = mu2 / mu1;
            let d2 = d0 * gamma * ratio * ratio;
            cost = 0.5f32 * (d0 * r0 * r0 + d1 * r1 * r1 + d2 * r2 * r2);
            f0 = -d0 * r0;
            f1 = -d1 * r1;
            f2 = -d2 * r2;
            h00 = d0;
            h11 = d1;
            h22 = d2;
        } else {
            // Zone 3: Sliding (exact cone boundary projection).
            let dm = d0 * gamma_eff / (gamma_eff + 1.0f32);
            let diff = t - n;
            cost = 0.5f32 * dm * diff * diff;
            let t_safe = max(t, 1e-12f32);
            let u1 = t1 / t_safe;
            let u2 = t2 / t_safe;
            let s = dm * diff;
            f0 = s;
            f1 = -s * mu1 * u1;
            f2 = -s * mu2 * u2;

            let c_curv = dm * diff / t_safe;
            h00 = dm;
            h01 = -dm * u1 * mu1;
            h02 = -dm * u2 * mu2;
            h11 = (dm * u1 * u1 + c_curv * (1.0f32 - u1 * u1)) * mu1 * mu1;
            h12 = (dm - c_curv) * u1 * u2 * mu1 * mu2;
            h22 = (dm * u2 * u2 + c_curv * (1.0f32 - u2 * u2)) * mu2 * mu2;
        }
    }
    EllipticEval {
        cost,
        f0,
        f1,
        f2,
        h00,
        h01,
        h02,
        h11,
        h12,
        h22,
    }
}

#[cube]
fn muscle_bump_gpu(l: f32, a: f32, mid: f32, b: f32) -> f32 {
    let left = 0.5f32 * (a + mid);
    let right = 0.5f32 * (mid + b);
    let mut out = 0.0f32;
    if l > a && l < b {
        if l < left {
            let x = (l - a) / max(left - a, 1e-12f32);
            out = 0.5f32 * x * x;
        } else if l < mid {
            let x = (mid - l) / max(mid - left, 1e-12f32);
            out = 1.0f32 - 0.5f32 * x * x;
        } else if l < right {
            let x = (l - mid) / max(right - mid, 1e-12f32);
            out = 1.0f32 - 0.5f32 * x * x;
        } else {
            let x = (b - l) / max(b - right, 1e-12f32);
            out = 0.5f32 * x * x;
        }
    }
    out
}

#[cube]
pub(super) fn eval_muscle_gain_gpu(
    model_f: &[f32],
    prm_at: usize,
    lr0: f32,
    lr1: f32,
    length: f32,
    velocity: f32,
) -> f32 {
    let r0_raw = model_f[prm_at];
    let r0 = if r0_raw > 0.0f32 { r0_raw } else { 0.75f32 };
    let r1_raw = model_f[prm_at + 1];
    let r1 = if r1_raw > r0 { r1_raw } else { 1.05f32 };
    let f_raw = model_f[prm_at + 2];
    let sc_raw = model_f[prm_at + 3];
    let scale = if sc_raw > 0.0f32 { sc_raw } else { 200.0f32 };
    let f0 = if f_raw > 0.0f32 { f_raw } else { scale };
    let lmin_r = model_f[prm_at + 4];
    let lmin = if lmin_r > 0.0f32 { lmin_r } else { 0.5f32 };
    let lmax_r = model_f[prm_at + 5];
    let lmax = if lmax_r > 1.0f32 { lmax_r } else { 1.6f32 };
    let vmax_r = model_f[prm_at + 6];
    let vmax = if vmax_r > 0.0f32 { vmax_r } else { 1.5f32 };
    let fvmax_r = model_f[prm_at + 8];
    let fvmax = if fvmax_r > 1.0f32 { fvmax_r } else { 1.2f32 };

    let mut l = 1.0f32 + length;
    let mut v = velocity / vmax;
    if lr1 > lr0 + 1e-9f32 {
        let l0 = (lr1 - lr0) / (r1 - r0);
        l = r0 + (length - lr0) / l0;
        v = velocity / (l0 * vmax);
    }
    let fl = muscle_bump_gpu(l, lmin, 1.0f32, lmax)
        + 0.15f32 * muscle_bump_gpu(l, lmin, 0.5f32 * (lmin + 0.95f32), 0.95f32);
    let y = max(fvmax - 1.0f32, 1e-12f32);
    let mut fv = fvmax;
    if v <= -1.0f32 {
        fv = 0.0f32;
    } else if v <= 0.0f32 {
        fv = (v + 1.0f32) * (v + 1.0f32);
    } else if v <= y {
        fv = fvmax - (y - v) * (y - v) / y;
    }
    -f0 * fl * fv
}

#[cube]
pub(super) fn eval_muscle_bias_gpu(
    model_f: &[f32],
    prm_at: usize,
    lr0: f32,
    lr1: f32,
    length: f32,
) -> f32 {
    let r0_raw = model_f[prm_at];
    let r0 = if r0_raw > 0.0f32 { r0_raw } else { 0.75f32 };
    let r1_raw = model_f[prm_at + 1];
    let r1 = if r1_raw > r0 { r1_raw } else { 1.05f32 };
    let f_raw = model_f[prm_at + 2];
    let sc_raw = model_f[prm_at + 3];
    let scale = if sc_raw > 0.0f32 { sc_raw } else { 200.0f32 };
    let f0 = if f_raw > 0.0f32 { f_raw } else { scale };
    let lmax_r = model_f[prm_at + 5];
    let lmax = if lmax_r > 1.0f32 { lmax_r } else { 1.6f32 };
    let fpmax_r = model_f[prm_at + 7];
    let fpmax = if fpmax_r >= 0.0f32 { fpmax_r } else { 1.3f32 };

    let mut l = 1.0f32 + length;
    if lr1 > lr0 + 1e-9f32 {
        let l0 = (lr1 - lr0) / (r1 - r0);
        l = r0 + (length - lr0) / l0;
    }
    let b = 0.5f32 * (lmax + 1.0f32);
    let mut fp = 0.0f32;
    if l > 1.0f32 {
        if l <= b {
            let x = (l - 1.0f32) / max(b - 1.0f32, 1e-12f32);
            fp = 0.25f32 * fpmax * x * x * x;
        } else {
            let x = (l - b) / max(b - 1.0f32, 1e-12f32);
            fp = 0.25f32 * fpmax * (1.0f32 + 3.0f32 * x);
        }
    }
    -f0 * fp
}

/// Evaluate tendon `t_idx` on lane 0, storing its `nv`-wide Jacobian into `work[base + d.w_t_j]`
/// and returning `Vec3(length, vel, 0.0)`.
#[cube]
pub(super) fn eval_tendon_gpu(
    model_u: &[u32],
    model_f: &[f32],
    mat: &mut [f32],
    mat_base: usize,
    work: &mut [f32],
    base: usize,
    t_idx: usize,
    #[comptime] d: ForestDims,
) -> Vec3 {
    let q_off = mat_base + d.m_q_cur;
    let v_off = mat_base + d.m_v_cur;
    let j_at = base + d.w_t_j;
    let mut k = 0usize;
    while k < d.nv {
        work[j_at + k] = 0.0f32;
        k += 1;
    }
    let kind = model_u[d.u_tendon_meta + t_idx * 4];
    let adr = model_u[d.u_tendon_meta + t_idx * 4 + 1] as usize;
    let num = model_u[d.u_tendon_meta + t_idx * 4 + 2] as usize;
    let mut length = 0.0f32;

    if kind == 0u32 {
        // Fixed tendon.
        let mut i = 0usize;
        while i < num {
            let packed = model_u[d.u_tendon_item_id + adr + i];
            let qa = (packed >> 16u32) as usize;
            let da = (packed & 0xffffu32) as usize;
            let coef = model_f[d.f_tendon_item_f + (adr + i) * 3];
            length += coef * mat[q_off + qa];
            work[j_at + da] = work[j_at + da] + coef;
            i += 1;
        }
    } else if num >= 2 {
        // Spatial polyline tendon.
        let o = spatial_origin_work(work, base, d);
        let mut i = 0usize;
        while i + 1 < num {
            let b0 = model_u[d.u_tendon_item_id + adr + i] as usize;
            let b1 = model_u[d.u_tendon_item_id + adr + i + 1] as usize;
            let l0 = Vec3::load(model_f, d.f_tendon_item_f + (adr + i) * 3);
            let l1 = Vec3::load(model_f, d.f_tendon_item_f + (adr + i + 1) * 3);
            let p0 = Vec3::load_mut(work, base + d.w_xpos + b0 * 3)
                .add(Quat::load_mut(work, base + d.w_xquat + b0 * 4).rotate(l0));
            let p1 = Vec3::load_mut(work, base + d.w_xpos + b1 * 3)
                .add(Quat::load_mut(work, base + d.w_xquat + b1 * 4).rotate(l1));
            let seg = p1.sub(p0);
            let slen = seg.dot(seg).sqrt();
            length += slen;
            if slen > 1e-10f32 {
                let dir = seg.div(slen);
                let tau1 = p1.sub(o).cross(dir);
                let mut cur = 0usize;
                cur = b1;
                while cur > 0 {
                    let jt = model_u[d.u_jtype + cur];
                    let da = model_u[d.u_dadr + cur] as usize;
                    let w = joint_dof_width(jt, d.has_ball);
                    let mut kk = 0usize;
                    while kk < w {
                        let cd = base + d.w_cdof + (da + kk) * 6;
                        let val = work[cd] * tau1.x
                            + work[cd + 1] * tau1.y
                            + work[cd + 2] * tau1.z
                            + work[cd + 3] * dir.x
                            + work[cd + 4] * dir.y
                            + work[cd + 5] * dir.z;
                        work[j_at + da + kk] = work[j_at + da + kk] + val;
                        kk += 1;
                    }
                    cur = model_u[d.u_parent + cur] as usize;
                }
                let tau0 = p0.sub(o).cross(dir);
                let mut cur = 0usize;
                cur = b0;
                while cur > 0 {
                    let jt = model_u[d.u_jtype + cur];
                    let da = model_u[d.u_dadr + cur] as usize;
                    let w = joint_dof_width(jt, d.has_ball);
                    let mut kk = 0usize;
                    while kk < w {
                        let cd = base + d.w_cdof + (da + kk) * 6;
                        let val = work[cd] * tau0.x
                            + work[cd + 1] * tau0.y
                            + work[cd + 2] * tau0.z
                            + work[cd + 3] * dir.x
                            + work[cd + 4] * dir.y
                            + work[cd + 5] * dir.z;
                        work[j_at + da + kk] = work[j_at + da + kk] - val;
                        kk += 1;
                    }
                    cur = model_u[d.u_parent + cur] as usize;
                }
            }
            i += 1;
        }
    }

    let mut vel = 0.0f32;
    let mut k = 0usize;
    while k < d.nv {
        vel += work[j_at + k] * mat[v_off + k];
        k += 1;
    }
    Vec3::new(length, vel, 0.0f32)
}

#[cube]
pub(super) fn eval_kbimp_gpu(
    sr0: f32,
    sr1: f32,
    si0: f32,
    si1: f32,
    si2: f32,
    si3: f32,
    si4: f32,
    pos_imp: f32,
    dt: f32,
    refsafe: bool,
) -> Vec3 {
    let dmin = min(max(si0, 1e-4f32), 0.9999f32);
    let dmax = min(max(si1, 1e-4f32), 0.9999f32);
    let width = max(si2, 1e-12f32);
    let mid = min(max(si3, 1e-4f32), 0.9999f32);
    let power = max(si4, 1.0f32);

    let mut k = 0.0f32;
    let mut b = 0.0f32;
    if sr0 > 0.0f32 {
        let mut tc = sr0;
        if refsafe {
            tc = max(sr0, 2.0f32 * dt);
        }
        k = 1.0f32 / max(dmax * dmax * tc * tc * sr1 * sr1, 1e-12f32);
        b = 2.0f32 / max(dmax * tc, 1e-12f32);
    } else {
        k = -sr0 / max(dmax * dmax, 1e-12f32);
        b = -sr1 / max(dmax, 1e-12f32);
    }

    let mut imp = 0.5f32 * (dmin + dmax);
    if f32::abs(dmin - dmax) > 1e-12f32 && si2 > 1e-12f32 {
        let x = f32::abs(pos_imp) / width;
        if x <= 0.0f32 {
            imp = dmin;
        } else if x >= 1.0f32 {
            imp = dmax;
        } else if f32::abs(power - 1.0f32) <= 1e-6f32 {
            imp = dmin + x * (dmax - dmin);
        } else {
            let y = if x <= mid {
                f32::powf(x, power) / f32::powf(mid, power - 1.0f32)
            } else {
                1.0f32 - f32::powf(1.0f32 - x, power) / f32::powf(1.0f32 - mid, power - 1.0f32)
            };
            let lo = min(dmin, dmax);
            let hi = max(dmin, dmax);
            imp = min(max(dmin + y * (dmax - dmin), lo), hi);
        }
    }
    Vec3::new(k, b, imp)
}

/// Derivative `d(imp) / d(pos_imp)` for `pos_imp < 0` (`|pos_imp| = -pos_imp`).
#[cube]
pub(super) fn eval_dimp_dpos_gpu(
    si0: f32,
    si1: f32,
    si2: f32,
    si3: f32,
    si4: f32,
    pos_imp: f32,
) -> f32 {
    let dmin = min(max(si0, 1e-4f32), 0.9999f32);
    let dmax = min(max(si1, 1e-4f32), 0.9999f32);
    let mut deriv = 0.0f32;
    if f32::abs(dmin - dmax) > 1e-12f32 && si2 > 1e-12f32 {
        let width = si2;
        let mid = min(max(si3, 1e-4f32), 0.9999f32);
        let power = max(si4, 1.0f32);
        let x = f32::abs(pos_imp) / width;
        if x > 0.0f32 && x < 1.0f32 {
            let dy_dx = if f32::abs(power - 1.0f32) <= 1e-6f32 {
                1.0f32
            } else if x <= mid {
                power * f32::powf(x, power - 1.0f32) / f32::powf(mid, power - 1.0f32)
            } else {
                power * f32::powf(1.0f32 - x, power - 1.0f32)
                    / f32::powf(1.0f32 - mid, power - 1.0f32)
            };
            let sign_r = if pos_imp < 0.0f32 { -1.0f32 } else { 1.0f32 };
            deriv = (dmax - dmin) * dy_dx * (sign_r / width);
        }
    }
    deriv
}
