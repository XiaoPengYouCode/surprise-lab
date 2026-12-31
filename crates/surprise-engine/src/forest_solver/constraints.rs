//! Narrowphase contact detection and cooperative constraint Jacobian assembly.

use cubecl::prelude::*;
use surprise_kernel::math::{Quat, Vec3};

use super::collision::{
    collide_box_terrain_gpu, convex_mpr_emit, emit_contact, sample_hfield_gpu, support_world_gpu,
};
use super::dims::{
    ForestDims, GEOM_BOX, GEOM_BOX_TERRAIN, GEOM_CAPSULE, GEOM_CYLINDER, GEOM_ELLIPSOID,
    GEOM_HFIELD, GEOM_MESH, GEOM_PLANE, GEOM_SPHERE, JTYPE_BALL, JTYPE_FREE, NONE_U32,
};
use super::linalg::{joint_dof_width, mat3_col, mat3_mul_vec, mat3_tmul_vec, spatial_origin_work};
use super::physics_eval::{eval_kbimp_gpu, eval_tendon_gpu};

/// Exclusive prefix sum over 32 floats in `mat[m_scan..m_scan+32]`; writes total into `mat[m_aux + 2]`.
#[cube]
fn scan_32_lane0(mat: &mut [f32], mat_base: usize, lane: usize, #[comptime] d: ForestDims) {
    if lane == 0 {
        let mut acc = 0.0f32;
        let mut k = 0usize;
        while k < 32 {
            let v = mat[mat_base + d.m_scan + k];
            mat[mat_base + d.m_scan + k] = acc;
            acc += v;
            k += 1;
        }
        mat[mat_base + d.m_aux + 2] = acc;
    }
}

/// Detect all active contacts across explicit pairs and assemble constraint rows
/// cooperatively across all 32 lanes (deterministic order, zero atomics).
#[cube]
pub(super) fn detect_and_build_constraints(
    model_u: &[u32],
    model_f: &[f32],
    friction_scale: f32,
    restitution: f32,
    work: &mut [f32],
    base: usize,
    mat: &mut [f32],
    mat_base: usize,
    lane: usize,
    #[comptime] d: ForestDims,
) {
    let q_off = mat_base + d.m_q_cur;
    let v_off = mat_base + d.m_v_cur;
    let dt = model_f[d.f_opts + 3];
    let impratio = model_f[d.f_opts + 4];
    let refsafe = (d.disableflags & (1u32 << 11u32)) == 0u32;
    let equality_disabled = (d.disableflags & (1u32 << 1u32)) != 0u32;
    let limits_disabled = (d.disableflags & (1u32 << 3u32)) != 0u32;
    let contacts_disabled = (d.disableflags & (1u32 << 4u32)) != 0u32;

    let mut ncon_total = 0usize;
    if !contacts_disabled {
        let mut p_base = 0usize;
        while p_base < d.npair {
            let mut ncon = lane << 3usize;
            let p = p_base + lane;
            if p < d.npair {
                let mut g1 = model_u[d.u_pair_g1 + p] as usize;
                let mut g2 = model_u[d.u_pair_g2 + p] as usize;
                let mut k1 = model_u[d.u_geom_kind + g1];
                let mut k2 = model_u[d.u_geom_kind + g2];
                let mut swapped = false;
                if k1 > k2 {
                    let tg = g1;
                    g1 = g2;
                    g2 = tg;
                    let tk = k1;
                    k1 = k2;
                    k2 = tk;
                    swapped = true;
                }
                let b1 = model_u[d.u_geom_body + g1] as usize;
                let b2 = model_u[d.u_geom_body + g2] as usize;
                let out_b1 = if swapped { b2 } else { b1 };
                let out_b2 = if swapped { b1 } else { b2 };
                let n_sign = if swapped { -1.0f32 } else { 1.0f32 };
                let margin = model_f[d.f_pair_margin + p];

                let p1 = Vec3::load_mut(work, base + d.w_gpos + g1 * 3);
                let p2 = Vec3::load_mut(work, base + d.w_gpos + g2 * 3);
                let m1_at = base + d.w_gmat + g1 * 9;
                let m2_at = base + d.w_gmat + g2 * 9;
                let s1 = Vec3::load(model_f, d.f_geom_size + g1 * 3);
                let s2 = Vec3::load(model_f, d.f_geom_size + g2 * 3);
                let rb1 = model_f[d.f_geom_rbound + g1];
                let rb2 = model_f[d.f_geom_rbound + g2];

                // Bounding-sphere / plane broadphase skip (matches MuJoCo midphase rbound test).
                let mut may_touch = true;
                if k1 == GEOM_PLANE {
                    let n = mat3_col(work, m1_at, 2);
                    if (!d.has_mesh || k2 != GEOM_MESH) && p2.sub(p1).dot(n) - rb2 >= margin {
                        may_touch = false;
                    }
                } else if (!d.has_hfield || (k1 != GEOM_HFIELD && k2 != GEOM_HFIELD))
                    && (!d.has_box_terrain || (k1 != GEOM_BOX_TERRAIN && k2 != GEOM_BOX_TERRAIN))
                {
                    let diff = p2.sub(p1);
                    let lim = rb1 + rb2 + margin;
                    if diff.dot(diff) >= lim * lim {
                        may_touch = false;
                    }
                }

                if may_touch {
                    if d.has_plane_sphere && k1 == GEOM_PLANE && k2 == GEOM_SPHERE {
                        let n = mat3_col(work, m1_at, 2);
                        let dist = p2.sub(p1).dot(n) - s2.x;
                        if dist < margin {
                            let pos = p2.sub(n.scale(s2.x + 0.5f32 * dist));
                            ncon = emit_contact(
                                work,
                                base,
                                ncon,
                                p,
                                out_b1,
                                out_b2,
                                pos,
                                n.scale(n_sign),
                                dist,
                                d,
                            );
                        }
                    } else if d.has_plane_capsule && k1 == GEOM_PLANE && k2 == GEOM_CAPSULE {
                        let n = mat3_col(work, m1_at, 2);
                        let axis = mat3_col(work, m2_at, 2);
                        let seg = axis.scale(s2.y);
                        let e0 = p2.sub(seg);
                        let e1 = p2.add(seg);
                        let d0 = e0.sub(p1).dot(n) - s2.x;
                        let d1 = e1.sub(p1).dot(n) - s2.x;
                        if s2.y <= 1e-9f32 {
                            if d0 < margin {
                                let pos = p2.sub(n.scale(s2.x + 0.5f32 * d0));
                                ncon = emit_contact(
                                    work,
                                    base,
                                    ncon,
                                    p,
                                    out_b1,
                                    out_b2,
                                    pos,
                                    n.scale(n_sign),
                                    d0,
                                    d,
                                );
                            }
                        } else {
                            if d0 < margin {
                                let pos = e0.sub(n.scale(s2.x + 0.5f32 * d0));
                                ncon = emit_contact(
                                    work,
                                    base,
                                    ncon,
                                    p,
                                    out_b1,
                                    out_b2,
                                    pos,
                                    n.scale(n_sign),
                                    d0,
                                    d,
                                );
                            }
                            if d1 < margin {
                                let pos = e1.sub(n.scale(s2.x + 0.5f32 * d1));
                                ncon = emit_contact(
                                    work,
                                    base,
                                    ncon,
                                    p,
                                    out_b1,
                                    out_b2,
                                    pos,
                                    n.scale(n_sign),
                                    d1,
                                    d,
                                );
                            }
                        }
                    } else if d.has_plane_box && k1 == GEOM_PLANE && k2 == GEOM_BOX {
                        let n = mat3_col(work, m1_at, 2);
                        let mut ci = 0usize;
                        let mut emitted = 0usize;
                        while ci < 8 {
                            let sx = if (ci & 1usize) == 0 { -1.0f32 } else { 1.0f32 };
                            let sy = if (ci & 2usize) == 0 { -1.0f32 } else { 1.0f32 };
                            let sz = if (ci & 4usize) == 0 { -1.0f32 } else { 1.0f32 };
                            let local = Vec3::new(sx * s2.x, sy * s2.y, sz * s2.z);
                            let world = p2.add(mat3_mul_vec(work, m2_at, local));
                            let dist = world.sub(p1).dot(n);
                            if dist < margin && emitted < 4 {
                                let pos = world.sub(n.scale(0.5f32 * dist));
                                ncon = emit_contact(
                                    work,
                                    base,
                                    ncon,
                                    p,
                                    out_b1,
                                    out_b2,
                                    pos,
                                    n.scale(n_sign),
                                    dist,
                                    d,
                                );
                                emitted += 1;
                            }
                            ci += 1;
                        }
                    } else if d.has_plane_cylinder && k1 == GEOM_PLANE && k2 == GEOM_CYLINDER {
                        let n = mat3_col(work, m1_at, 2);
                        let axis = mat3_col(work, m2_at, 2);
                        let cos_a = axis.dot(n);
                        let radial = axis.scale(cos_a).sub(n);
                        let rad_norm = radial.dot(radial).sqrt();
                        if rad_norm < 1e-5f32 {
                            let sign = if cos_a >= 0.0f32 { -1.0f32 } else { 1.0f32 };
                            let cap = p2.add(axis.scale(sign * s2.y));
                            let u = mat3_col(work, m2_at, 0).scale(s2.x);
                            let v = mat3_col(work, m2_at, 1).scale(s2.x);
                            let mut ri = 0usize;
                            while ri < 4 {
                                let mut pt = cap.sub(v);
                                if ri == 0 {
                                    pt = cap.add(u);
                                } else if ri == 1 {
                                    pt = cap.sub(u);
                                } else if ri == 2 {
                                    pt = cap.add(v);
                                }
                                let dist = pt.sub(p1).dot(n);
                                if dist < margin {
                                    let pos = pt.sub(n.scale(0.5f32 * dist));
                                    ncon = emit_contact(
                                        work,
                                        base,
                                        ncon,
                                        p,
                                        out_b1,
                                        out_b2,
                                        pos,
                                        n.scale(n_sign),
                                        dist,
                                        d,
                                    );
                                }
                                ri += 1;
                            }
                        } else {
                            let dir = radial.div(rad_norm);
                            let mut si = 0usize;
                            while si < 2 {
                                let sign = if si == 0 { -1.0f32 } else { 1.0f32 };
                                let pt = p2.add(axis.scale(sign * s2.y)).add(dir.scale(s2.x));
                                let dist = pt.sub(p1).dot(n);
                                if dist < margin {
                                    let pos = pt.sub(n.scale(0.5f32 * dist));
                                    ncon = emit_contact(
                                        work,
                                        base,
                                        ncon,
                                        p,
                                        out_b1,
                                        out_b2,
                                        pos,
                                        n.scale(n_sign),
                                        dist,
                                        d,
                                    );
                                }
                                si += 1;
                            }
                        }
                    } else if d.has_sphere_sphere && k1 == GEOM_SPHERE && k2 == GEOM_SPHERE {
                        let diff = p2.sub(p1);
                        let dist_c = diff.dot(diff).sqrt();
                        let dist = dist_c - (s1.x + s2.x);
                        if dist < margin {
                            let mut n = Vec3::new(0.0, 0.0, 1.0);
                            if dist_c > 1e-10f32 {
                                n = diff.div(dist_c);
                            }
                            let pos = p1.add(n.scale(s1.x + 0.5f32 * dist));
                            ncon = emit_contact(
                                work,
                                base,
                                ncon,
                                p,
                                out_b1,
                                out_b2,
                                pos,
                                n.scale(n_sign),
                                dist,
                                d,
                            );
                        }
                    } else if d.has_sphere_capsule && k1 == GEOM_SPHERE && k2 == GEOM_CAPSULE {
                        let axis = mat3_col(work, m2_at, 2);
                        let t = min(max(p1.sub(p2).dot(axis), -s2.y), s2.y);
                        let closest = p2.add(axis.scale(t));
                        let diff = closest.sub(p1);
                        let dist_c = diff.dot(diff).sqrt();
                        let dist = dist_c - (s1.x + s2.x);
                        if dist < margin {
                            let mut n = Vec3::new(0.0, 0.0, 1.0);
                            if dist_c > 1e-10f32 {
                                n = diff.div(dist_c);
                            }
                            let pos = p1.add(n.scale(s1.x + 0.5f32 * dist));
                            ncon = emit_contact(
                                work,
                                base,
                                ncon,
                                p,
                                out_b1,
                                out_b2,
                                pos,
                                n.scale(n_sign),
                                dist,
                                d,
                            );
                        }
                    } else if d.has_capsule_capsule
                        && k1 == GEOM_CAPSULE
                        && (k2 == GEOM_CAPSULE || k2 == GEOM_CYLINDER)
                    {
                        let u = mat3_col(work, m1_at, 2);
                        let v = mat3_col(work, m2_at, 2);
                        let w0 = p1.sub(p2);
                        let bv = u.dot(v);
                        let dv = u.dot(w0);
                        let ev = v.dot(w0);
                        let denom = 1.0f32 - bv * bv;
                        let mut s = if denom > 1e-8f32 {
                            (bv * ev - dv) / denom
                        } else {
                            0.0f32
                        };
                        s = min(max(s, -s1.y), s1.y);
                        let t = min(max(ev + bv * s, -s2.y), s2.y);
                        s = min(max(bv * t - dv, -s1.y), s1.y);
                        let c1 = p1.add(u.scale(s));
                        let c2 = p2.add(v.scale(t));
                        let diff = c2.sub(c1);
                        let dist_c = diff.dot(diff).sqrt();
                        let dist = dist_c - (s1.x + s2.x);
                        if dist < margin {
                            let mut n = Vec3::new(0.0, 0.0, 1.0);
                            if dist_c > 1e-10f32 {
                                n = diff.div(dist_c);
                            }
                            let pos = c1.add(n.scale(s1.x + 0.5f32 * dist));
                            ncon = emit_contact(
                                work,
                                base,
                                ncon,
                                p,
                                out_b1,
                                out_b2,
                                pos,
                                n.scale(n_sign),
                                dist,
                                d,
                            );
                        }
                    } else if d.has_sphere_box && k1 == GEOM_SPHERE && k2 == GEOM_BOX {
                        let local = mat3_tmul_vec(work, m2_at, p1.sub(p2));
                        let clamped = Vec3::new(
                            min(max(local.x, -s2.x), s2.x),
                            min(max(local.y, -s2.y), s2.y),
                            min(max(local.z, -s2.z), s2.z),
                        );
                        let delta = local.sub(clamped);
                        let dist_c = delta.dot(delta).sqrt();
                        if dist_c > 1e-10f32 {
                            let dist = dist_c - s1.x;
                            if dist < margin {
                                let n = mat3_mul_vec(work, m2_at, delta.div(-dist_c));
                                let pos = p1.add(n.scale(s1.x + 0.5f32 * dist));
                                ncon = emit_contact(
                                    work,
                                    base,
                                    ncon,
                                    p,
                                    out_b1,
                                    out_b2,
                                    pos,
                                    n.scale(n_sign),
                                    dist,
                                    d,
                                );
                            }
                        }
                    } else if d.has_sphere_cylinder && k1 == GEOM_SPHERE && k2 == GEOM_CYLINDER {
                        let local = mat3_tmul_vec(work, m2_at, p1.sub(p2));
                        let z_c = min(max(local.z, -s2.y), s2.y);
                        let r_xy = (local.x * local.x + local.y * local.y).sqrt();
                        let mut x_c = local.x;
                        let mut y_c = local.y;
                        if r_xy > s2.x && r_xy > 1e-10f32 {
                            let inv = s2.x / r_xy;
                            x_c = local.x * inv;
                            y_c = local.y * inv;
                        }
                        let closest = p2.add(mat3_mul_vec(work, m2_at, Vec3::new(x_c, y_c, z_c)));
                        let diff = closest.sub(p1);
                        let dist_c = diff.dot(diff).sqrt();
                        let dist = dist_c - s1.x;
                        if dist < margin {
                            let mut n = Vec3::new(0.0, 0.0, 1.0);
                            if dist_c > 1e-10f32 {
                                n = diff.div(dist_c);
                            }
                            let pos = p1.add(n.scale(s1.x + 0.5f32 * dist));
                            ncon = emit_contact(
                                work,
                                base,
                                ncon,
                                p,
                                out_b1,
                                out_b2,
                                pos,
                                n.scale(n_sign),
                                dist,
                                d,
                            );
                        }
                    } else if d.has_ellipsoid && k1 == GEOM_PLANE && k2 == GEOM_ELLIPSOID {
                        let n = mat3_col(work, m1_at, 2);
                        let n_loc = mat3_tmul_vec(work, m2_at, n);
                        let sx = max(s2.x, 1e-12f32);
                        let sy = max(s2.y, 1e-12f32);
                        let szz = max(s2.z, 1e-12f32);
                        let denom = max(
                            (sx * n_loc.x * sx * n_loc.x
                                + sy * n_loc.y * sy * n_loc.y
                                + szz * n_loc.z * szz * n_loc.z)
                                .sqrt(),
                            1e-12f32,
                        );
                        let q_loc = Vec3::new(
                            -sx * sx * n_loc.x / denom,
                            -sy * sy * n_loc.y / denom,
                            -szz * szz * n_loc.z / denom,
                        );
                        let q_world = p2.add(mat3_mul_vec(work, m2_at, q_loc));
                        let dist = q_world.sub(p1).dot(n);
                        if dist < margin {
                            let pos = q_world.sub(n.scale(0.5f32 * dist));
                            ncon = emit_contact(
                                work,
                                base,
                                ncon,
                                p,
                                out_b1,
                                out_b2,
                                pos,
                                n.scale(n_sign),
                                dist,
                                d,
                            );
                        }
                    } else if d.has_mesh && k1 == GEOM_PLANE && k2 == GEOM_MESH {
                        let mid_u = model_u[d.u_geom_dataid + g2];
                        if mid_u != NONE_U32 {
                            let mid = mid_u as usize;
                            let vadr = model_u[d.u_mesh_vadr + mid] as usize;
                            let vnum = model_u[d.u_mesh_vnum + mid] as usize;
                            let n = mat3_col(work, m1_at, 2);
                            // Keep up to 4 deepest penetrating vertices.
                            let mut b_d0 = 1e30f32;
                            let mut b_d1 = 1e30f32;
                            let mut b_d2 = 1e30f32;
                            let mut b_d3 = 1e30f32;
                            let mut b_p0 = Vec3::zero();
                            let mut b_p1 = Vec3::zero();
                            let mut b_p2 = Vec3::zero();
                            let mut b_p3 = Vec3::zero();
                            let mut vi = 0usize;
                            while vi < vnum {
                                let vv = Vec3::load(model_f, d.f_mesh_verts + (vadr + vi) * 3);
                                let world = p2.add(mat3_mul_vec(work, m2_at, vv));
                                let dist = world.sub(p1).dot(n);
                                if dist < margin {
                                    if dist < b_d0 {
                                        b_d3 = b_d2;
                                        b_p3 = b_p2;
                                        b_d2 = b_d1;
                                        b_p2 = b_p1;
                                        b_d1 = b_d0;
                                        b_p1 = b_p0;
                                        b_d0 = dist;
                                        b_p0 = world;
                                    } else if dist < b_d1 {
                                        b_d3 = b_d2;
                                        b_p3 = b_p2;
                                        b_d2 = b_d1;
                                        b_p2 = b_p1;
                                        b_d1 = dist;
                                        b_p1 = world;
                                    } else if dist < b_d2 {
                                        b_d3 = b_d2;
                                        b_p3 = b_p2;
                                        b_d2 = dist;
                                        b_p2 = world;
                                    } else if dist < b_d3 {
                                        b_d3 = dist;
                                        b_p3 = world;
                                    }
                                }
                                vi += 1;
                            }
                            if b_d0 < margin {
                                ncon = emit_contact(
                                    work,
                                    base,
                                    ncon,
                                    p,
                                    out_b1,
                                    out_b2,
                                    b_p0.sub(n.scale(0.5f32 * b_d0)),
                                    n.scale(n_sign),
                                    b_d0,
                                    d,
                                );
                            }
                            if b_d1 < margin {
                                ncon = emit_contact(
                                    work,
                                    base,
                                    ncon,
                                    p,
                                    out_b1,
                                    out_b2,
                                    b_p1.sub(n.scale(0.5f32 * b_d1)),
                                    n.scale(n_sign),
                                    b_d1,
                                    d,
                                );
                            }
                            if b_d2 < margin {
                                ncon = emit_contact(
                                    work,
                                    base,
                                    ncon,
                                    p,
                                    out_b1,
                                    out_b2,
                                    b_p2.sub(n.scale(0.5f32 * b_d2)),
                                    n.scale(n_sign),
                                    b_d2,
                                    d,
                                );
                            }
                            if b_d3 < margin {
                                ncon = emit_contact(
                                    work,
                                    base,
                                    ncon,
                                    p,
                                    out_b1,
                                    out_b2,
                                    b_p3.sub(n.scale(0.5f32 * b_d3)),
                                    n.scale(n_sign),
                                    b_d3,
                                    d,
                                );
                            }
                        }
                    } else if d.has_hfield && k2 == GEOM_HFIELD && k1 != GEOM_PLANE {
                        // Since GEOM_HFIELD == 7 is highest enum, normalized pair always has k2 == GEOM_HFIELD
                        // and k1 == other geom; contact normal from geom1->geom2 is -n_hf_world.
                        let hf_u = model_u[d.u_geom_dataid + g2];
                        if hf_u != NONE_U32 {
                            let hf_id = hf_u as usize;
                            let base_z = -model_f[d.f_hf_size + hf_id * 4 + 3];
                            if k1 == GEOM_SPHERE {
                                let loc = mat3_tmul_vec(work, m2_at, p1.sub(p2));
                                let hq =
                                    sample_hfield_gpu(model_u, model_f, hf_id, loc.x, loc.y, d);
                                if hq.z > 0.0f32 && loc.z + s1.x >= base_z {
                                    let dist = (loc.z - hq.w) * hq.z - s1.x;
                                    if dist < margin {
                                        let n_hf =
                                            mat3_mul_vec(work, m2_at, Vec3::new(hq.x, hq.y, hq.z));
                                        let pos = p1.sub(n_hf.scale(s1.x + 0.5f32 * dist));
                                        // Normal from k1(sphere) -> k2(hfield) is -n_hf; n_sign flips if original order was (hfield, sphere).
                                        ncon = emit_contact(
                                            work,
                                            base,
                                            ncon,
                                            p,
                                            out_b1,
                                            out_b2,
                                            pos,
                                            n_hf.scale(-n_sign),
                                            dist,
                                            d,
                                        );
                                    }
                                }
                            } else if k1 == GEOM_CAPSULE {
                                let axis = mat3_col(work, m1_at, 2);
                                let mut si = 0usize;
                                while si < 3 {
                                    let sc = if si == 0 {
                                        -s1.y
                                    } else if si == 1 {
                                        0.0f32
                                    } else {
                                        s1.y
                                    };
                                    let pt = p1.add(axis.scale(sc));
                                    let loc = mat3_tmul_vec(work, m2_at, pt.sub(p2));
                                    let hq =
                                        sample_hfield_gpu(model_u, model_f, hf_id, loc.x, loc.y, d);
                                    if hq.z > 0.0f32 && loc.z + s1.x >= base_z {
                                        let dist = (loc.z - hq.w) * hq.z - s1.x;
                                        if dist < margin {
                                            let n_hf = mat3_mul_vec(
                                                work,
                                                m2_at,
                                                Vec3::new(hq.x, hq.y, hq.z),
                                            );
                                            let pos = pt.sub(n_hf.scale(s1.x + 0.5f32 * dist));
                                            ncon = emit_contact(
                                                work,
                                                base,
                                                ncon,
                                                p,
                                                out_b1,
                                                out_b2,
                                                pos,
                                                n_hf.scale(-n_sign),
                                                dist,
                                                d,
                                            );
                                        }
                                    }
                                    si += 1;
                                }
                            } else if k1 == GEOM_BOX {
                                let mut ci = 0usize;
                                let mut emitted = 0usize;
                                while ci < 8 {
                                    let sx = if (ci & 1usize) == 0 { -1.0f32 } else { 1.0f32 };
                                    let sy = if (ci & 2usize) == 0 { -1.0f32 } else { 1.0f32 };
                                    let sz = if (ci & 4usize) == 0 { -1.0f32 } else { 1.0f32 };
                                    let pt = p1.add(mat3_mul_vec(
                                        work,
                                        m1_at,
                                        Vec3::new(sx * s1.x, sy * s1.y, sz * s1.z),
                                    ));
                                    let loc = mat3_tmul_vec(work, m2_at, pt.sub(p2));
                                    let hq =
                                        sample_hfield_gpu(model_u, model_f, hf_id, loc.x, loc.y, d);
                                    if hq.z > 0.0f32 && loc.z >= base_z {
                                        let dist = (loc.z - hq.w) * hq.z;
                                        if dist < margin && emitted < 4 {
                                            let n_hf = mat3_mul_vec(
                                                work,
                                                m2_at,
                                                Vec3::new(hq.x, hq.y, hq.z),
                                            );
                                            let pos = pt.sub(n_hf.scale(0.5f32 * dist));
                                            ncon = emit_contact(
                                                work,
                                                base,
                                                ncon,
                                                p,
                                                out_b1,
                                                out_b2,
                                                pos,
                                                n_hf.scale(-n_sign),
                                                dist,
                                                d,
                                            );
                                            emitted += 1;
                                        }
                                    }
                                    ci += 1;
                                }
                            } else if k1 == GEOM_CYLINDER {
                                // Smooth rolling-rim contact: project terrain normal perpendicular
                                // to cylinder axis so contact tracks tire bottom at any spin angle.
                                let axis = mat3_col(work, m1_at, 2);
                                let loc_c = mat3_tmul_vec(work, m2_at, p1.sub(p2));
                                let hq0 =
                                    sample_hfield_gpu(model_u, model_f, hf_id, loc_c.x, loc_c.y, d);
                                if hq0.z > 0.0f32 {
                                    let n0 =
                                        mat3_mul_vec(work, m2_at, Vec3::new(hq0.x, hq0.y, hq0.z));
                                    let radial = n0.sub(axis.scale(n0.dot(axis)));
                                    let r_norm = radial.dot(radial).sqrt();
                                    let fb = mat3_col(work, m1_at, 0);
                                    let mut dx = -fb.x;
                                    let mut dy = -fb.y;
                                    let mut dz = -fb.z;
                                    if r_norm > 1e-6f32 {
                                        let inv_r = -1.0f32 / r_norm;
                                        dx = radial.x * inv_r;
                                        dy = radial.y * inv_r;
                                        dz = radial.z * inv_r;
                                    }
                                    let down_dir = Vec3::new(dx, dy, dz);
                                    let mut si = 0usize;
                                    while si < 2 {
                                        let sz = if si == 0 { -s1.y } else { s1.y };
                                        let pt = p1.add(axis.scale(sz)).add(down_dir.scale(s1.x));
                                        let loc = mat3_tmul_vec(work, m2_at, pt.sub(p2));
                                        let hq = sample_hfield_gpu(
                                            model_u, model_f, hf_id, loc.x, loc.y, d,
                                        );
                                        if hq.z > 0.0f32 && loc.z >= base_z {
                                            let dist = (loc.z - hq.w) * hq.z;
                                            if dist < margin {
                                                let n_hf = mat3_mul_vec(
                                                    work,
                                                    m2_at,
                                                    Vec3::new(hq.x, hq.y, hq.z),
                                                );
                                                let pos = pt.sub(n_hf.scale(0.5f32 * dist));
                                                ncon = emit_contact(
                                                    work,
                                                    base,
                                                    ncon,
                                                    p,
                                                    out_b1,
                                                    out_b2,
                                                    pos,
                                                    n_hf.scale(-n_sign),
                                                    dist,
                                                    d,
                                                );
                                            }
                                        }
                                        si += 1;
                                    }
                                }
                            } else if k1 == GEOM_ELLIPSOID {
                                let loc_c = mat3_tmul_vec(work, m2_at, p1.sub(p2));
                                let hq0 =
                                    sample_hfield_gpu(model_u, model_f, hf_id, loc_c.x, loc_c.y, d);
                                if hq0.z > 0.0f32 {
                                    let n0 =
                                        mat3_mul_vec(work, m2_at, Vec3::new(hq0.x, hq0.y, hq0.z));
                                    let sup = support_world_gpu(
                                        model_u,
                                        model_f,
                                        work,
                                        g1,
                                        k1,
                                        p1,
                                        m1_at,
                                        s1,
                                        n0.scale(-1.0f32),
                                        d,
                                    );
                                    let loc = mat3_tmul_vec(work, m2_at, sup.sub(p2));
                                    let hq =
                                        sample_hfield_gpu(model_u, model_f, hf_id, loc.x, loc.y, d);
                                    if hq.z > 0.0f32 && loc.z >= base_z {
                                        let dist = (loc.z - hq.w) * hq.z;
                                        if dist < margin {
                                            let n_hf = mat3_mul_vec(
                                                work,
                                                m2_at,
                                                Vec3::new(hq.x, hq.y, hq.z),
                                            );
                                            let pos = sup.sub(n_hf.scale(0.5f32 * dist));
                                            ncon = emit_contact(
                                                work,
                                                base,
                                                ncon,
                                                p,
                                                out_b1,
                                                out_b2,
                                                pos,
                                                n_hf.scale(-n_sign),
                                                dist,
                                                d,
                                            );
                                        }
                                    }
                                }
                            } else if d.has_mesh && k1 == GEOM_MESH {
                                let mid_u = model_u[d.u_geom_dataid + g1];
                                if mid_u != NONE_U32 {
                                    let mid = mid_u as usize;
                                    let vadr = model_u[d.u_mesh_vadr + mid] as usize;
                                    let vnum = model_u[d.u_mesh_vnum + mid] as usize;
                                    let mut emitted = 0usize;
                                    let mut vi = 0usize;
                                    while vi < vnum {
                                        let vv =
                                            Vec3::load(model_f, d.f_mesh_verts + (vadr + vi) * 3);
                                        let pt = p1.add(mat3_mul_vec(work, m1_at, vv));
                                        let loc = mat3_tmul_vec(work, m2_at, pt.sub(p2));
                                        let hq = sample_hfield_gpu(
                                            model_u, model_f, hf_id, loc.x, loc.y, d,
                                        );
                                        if hq.z > 0.0f32 && loc.z >= base_z {
                                            let dist = (loc.z - hq.w) * hq.z;
                                            if dist < margin && emitted < 4 {
                                                let n_hf = mat3_mul_vec(
                                                    work,
                                                    m2_at,
                                                    Vec3::new(hq.x, hq.y, hq.z),
                                                );
                                                let pos = pt.sub(n_hf.scale(0.5f32 * dist));
                                                ncon = emit_contact(
                                                    work,
                                                    base,
                                                    ncon,
                                                    p,
                                                    out_b1,
                                                    out_b2,
                                                    pos,
                                                    n_hf.scale(-n_sign),
                                                    dist,
                                                    d,
                                                );
                                                emitted += 1;
                                            }
                                        }
                                        vi += 1;
                                    }
                                }
                            }
                        }
                    } else if d.has_box_terrain && k2 == GEOM_BOX_TERRAIN && k1 != GEOM_PLANE {
                        // Since GEOM_BOX_TERRAIN == 8 is highest tag, normalized pair always has k2 == GEOM_BOX_TERRAIN.
                        let bt_u = model_u[d.u_geom_dataid + g2];
                        if bt_u != NONE_U32 {
                            ncon = collide_box_terrain_gpu(
                                model_u,
                                model_f,
                                work,
                                base,
                                ncon,
                                p,
                                out_b1,
                                out_b2,
                                n_sign,
                                k1,
                                p1,
                                m1_at,
                                s1,
                                bt_u as usize,
                                margin,
                                d,
                            );
                        }
                    } else if (d.has_ellipsoid || d.has_mesh)
                        && k1 != GEOM_PLANE
                        && k2 != GEOM_HFIELD
                        && k2 != GEOM_BOX_TERRAIN
                        && (k1 == GEOM_ELLIPSOID
                            || k2 == GEOM_ELLIPSOID
                            || k1 == GEOM_MESH
                            || k2 == GEOM_MESH)
                    {
                        ncon = convex_mpr_emit(
                            model_u, model_f, work, base, ncon, p, out_b1, out_b2, n_sign, g1, k1,
                            p1, m1_at, s1, g2, k2, p2, m2_at, s2, d,
                        );
                    }
                }
            }
            let local_cnt = ncon & 7usize;
            let wave_any = plane_sum(local_cnt as f32);
            if wave_any >= 0.5f32 {
                mat[mat_base + d.m_scan + lane] = local_cnt as f32;
                sync_cube();
                scan_32_lane0(mat, mat_base, lane, d);
                sync_cube();
                let off = mat[mat_base + d.m_scan + lane] as usize;
                let added = mat[mat_base + d.m_aux + 2] as usize;
                let mut c = 0usize;
                while c < local_cnt {
                    let dst = ncon_total + off + c;
                    if dst < d.max_con {
                        let st = base + d.w_row_j + (lane * 4 + c) * 10;
                        let pos = Vec3::load_mut(work, st);
                        let normal = Vec3::load_mut(work, st + 3);
                        let dist = work[st + 6];
                        let n_len = max(normal.dot(normal).sqrt(), 1e-12f32);
                        let n = normal.div(n_len);
                        let ax = f32::abs(n.x);
                        let ay = f32::abs(n.y);
                        let az = f32::abs(n.z);
                        let mut ref_axis = Vec3::new(0.0, 0.0, 1.0);
                        if ax <= ay && ax <= az {
                            ref_axis = Vec3::new(1.0, 0.0, 0.0);
                        } else if ay <= az {
                            ref_axis = Vec3::new(0.0, 1.0, 0.0);
                        }
                        let t1_raw = ref_axis.sub(n.scale(n.dot(ref_axis)));
                        let t1 = t1_raw.div(max(t1_raw.dot(t1_raw).sqrt(), 1e-12f32));
                        let t2 = n.cross(t1);

                        pos.store(work, base + d.w_con_pos + dst * 3);
                        n.store(work, base + d.w_con_norm + dst * 3);
                        t1.store(work, base + d.w_con_t1 + dst * 3);
                        t2.store(work, base + d.w_con_t2 + dst * 3);
                        work[base + d.w_con_dist + dst] = dist;
                        work[base + d.w_con_meta + dst * 4] = work[st + 7];
                        work[base + d.w_con_meta + dst * 4 + 1] = work[st + 8];
                        work[base + d.w_con_meta + dst * 4 + 2] = work[st + 9];
                        work[base + d.w_con_meta + dst * 4 + 3] = 0.0f32;
                    }
                    c += 1;
                }
                if ncon_total + added < d.max_con {
                    ncon_total += added;
                } else {
                    ncon_total = d.max_con;
                }
                sync_cube();
            }
            p_base += 32;
        }
    }
    let ncon = ncon_total;

    // Build constraint rows (equalities + joint/tendon limits + contacts).
    let o = spatial_origin_work(work, base, d);
    let mut nrow = 0usize;
    let mut nec = 0usize;

    // 0. Bilateral equality constraints (Connect=0, Weld=1, Joint=2; comptime-gated).
    if d.has_equality && !equality_disabled {
        if lane == 0 {
            let mut ei = 0usize;
            while ei < d.neq {
                let active = model_u[d.u_eq_meta + ei * 4 + 1];
                if active != 0u32 {
                    let kind = model_u[d.u_eq_meta + ei * 4];
                    let o1 = model_u[d.u_eq_meta + ei * 4 + 2];
                    let o2 = model_u[d.u_eq_meta + ei * 4 + 3];
                    let d_at = d.f_eq_data + ei * 11;
                    let sr0 = model_f[d.f_eq_solref + ei * 2];
                    let sr1 = model_f[d.f_eq_solref + ei * 2 + 1];
                    let si0 = model_f[d.f_eq_solimp + ei * 5];
                    let si1 = model_f[d.f_eq_solimp + ei * 5 + 1];
                    let si2 = model_f[d.f_eq_solimp + ei * 5 + 2];
                    let si3 = model_f[d.f_eq_solimp + ei * 5 + 3];
                    let si4 = model_f[d.f_eq_solimp + ei * 5 + 4];

                    if kind == 2u32 {
                        // Joint polynomial equality: q1 - poly(q2) = 0.
                        if o1 != NONE_U32 && nrow < d.max_rows {
                            let qa1 = (o1 >> 16u32) as usize;
                            let da1 = (o1 & 0xffffu32) as usize;
                            let c0 = model_f[d_at];
                            let c1 = model_f[d_at + 1];
                            let c2 = model_f[d_at + 2];
                            let c3 = model_f[d_at + 3];
                            let c4 = model_f[d_at + 4];
                            let j_at = base + d.w_row_j + nrow * d.nv;
                            let mut k = 0usize;
                            while k < d.nv {
                                work[j_at + k] = 0.0f32;
                                k += 1;
                            }
                            work[j_at + da1] = 1.0f32;
                            let mut pos = mat[q_off + qa1] - c0;
                            let mut iw = model_f[d.f_dof_invw + da1];
                            let mut vel = mat[v_off + da1];
                            if o2 != NONE_U32 {
                                let qa2 = (o2 >> 16u32) as usize;
                                let da2 = (o2 & 0xffffu32) as usize;
                                let y = mat[q_off + qa2];
                                let poly = c0 + y * (c1 + y * (c2 + y * (c3 + y * c4)));
                                let dpoly =
                                    c1 + y * (2.0f32 * c2 + y * (3.0f32 * c3 + y * 4.0f32 * c4));
                                pos = mat[q_off + qa1] - poly;
                                work[j_at + da2] = work[j_at + da2] - dpoly;
                                iw += model_f[d.f_dof_invw + da2];
                                vel -= dpoly * mat[v_off + da2];
                            }
                            let kbi = eval_kbimp_gpu(
                                sr0,
                                sr1,
                                si0,
                                si1,
                                si2,
                                si3,
                                si4,
                                f32::abs(pos),
                                dt,
                                refsafe,
                            );
                            let r_val = max(max(iw, 1e-12f32) * (1.0f32 - kbi.z) / kbi.z, 1e-12f32);
                            work[base + d.w_row_aref + nrow] = -kbi.y * vel - kbi.x * kbi.z * pos;
                            work[base + d.w_row_d + nrow] = 1.0f32 / r_val;
                            work[base + d.w_row_bilat + nrow] = 1.0f32;
                            let m_at = base + d.w_row_meta + nrow * 6;
                            work[m_at] = -10000.0f32; // bilateral equality marker
                            work[m_at + 1] = 0.0f32;
                            work[m_at + 2] = kbi.x;
                            work[m_at + 3] = kbi.y;
                            work[m_at + 4] = kbi.z;
                            work[m_at + 5] = pos;
                            nrow += 1;
                        }
                    } else {
                        // Connect (kind == 0) or Weld (kind == 1).
                        let b1 = o1 as usize;
                        let b2 = if o2 == NONE_U32 { 0usize } else { o2 as usize };
                        let q1 = Quat::load_mut(work, base + d.w_xquat + b1 * 4);
                        let q2 = Quat::load_mut(work, base + d.w_xquat + b2 * 4);
                        let p1 = Vec3::load_mut(work, base + d.w_xpos + b1 * 3)
                            .add(q1.rotate(Vec3::load(model_f, d_at)));
                        let p2 = Vec3::load_mut(work, base + d.w_xpos + b2 * 3)
                            .add(q2.rotate(Vec3::load(model_f, d_at + 3)));
                        let err_p = p1.sub(p2);
                        let mut err_r = Vec3::zero();
                        let mut tscale = 1.0f32;
                        let mut pos_imp = err_p.dot(err_p).sqrt();
                        if kind == 1u32 {
                            let ts_raw = model_f[d_at + 10];
                            if ts_raw > 0.0f32 {
                                tscale = ts_raw;
                            }
                            let mut rel = Quat::load(model_f, d_at + 6);
                            let rn = rel.dot(rel).sqrt();
                            if rn > 1e-10f32 {
                                rel = rel.div(rn);
                            } else {
                                rel = Quat::identity();
                            }
                            let q_tgt = q1.mul(rel);
                            let mut q_diff = q2.conjugate().mul(q_tgt);
                            if q_diff.w < 0.0f32 {
                                q_diff = q_diff.scale(-1.0f32);
                            }
                            let vp = Vec3::new(q_diff.x, q_diff.y, q_diff.z);
                            let vn = vp.dot(vp).sqrt();
                            let mut err_r_loc = vp.scale(2.0f32);
                            if vn > 1e-10f32 {
                                err_r_loc = vp.scale(2.0f32 * f32::atan2(vn, q_diff.w) / vn);
                            }
                            err_r = q2.rotate(err_r_loc).scale(tscale);
                            pos_imp = (err_p.dot(err_p) + err_r.dot(err_r)).sqrt();
                        }
                        let kbi =
                            eval_kbimp_gpu(sr0, sr1, si0, si1, si2, si3, si4, pos_imp, dt, refsafe);
                        let iw_p = max(
                            model_f[d.f_body_invw + b1] + model_f[d.f_body_invw + b2],
                            1e-12f32,
                        );
                        let r_p = max(iw_p * (1.0f32 - kbi.z) / kbi.z, 1e-12f32);

                        // 3 translational rows.
                        let mut ax = 0usize;
                        while ax < 3 {
                            if nrow < d.max_rows {
                                let mut axis = Vec3::new(0.0f32, 0.0f32, 1.0f32);
                                let mut err_k = err_p.z;
                                if ax == 0 {
                                    axis = Vec3::new(1.0f32, 0.0f32, 0.0f32);
                                    err_k = err_p.x;
                                } else if ax == 1 {
                                    axis = Vec3::new(0.0f32, 1.0f32, 0.0f32);
                                    err_k = err_p.y;
                                }
                                let j_at = base + d.w_row_j + nrow * d.nv;
                                let mut k = 0usize;
                                while k < d.nv {
                                    work[j_at + k] = 0.0f32;
                                    k += 1;
                                }
                                let tau1 = p1.sub(o).cross(axis);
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
                                            + work[cd + 3] * axis.x
                                            + work[cd + 4] * axis.y
                                            + work[cd + 5] * axis.z;
                                        work[j_at + da + kk] = work[j_at + da + kk] + val;
                                        kk += 1;
                                    }
                                    cur = model_u[d.u_parent + cur] as usize;
                                }
                                let tau2 = p2.sub(o).cross(axis);
                                let mut cur = 0usize;
                                cur = b2;
                                while cur > 0 {
                                    let jt = model_u[d.u_jtype + cur];
                                    let da = model_u[d.u_dadr + cur] as usize;
                                    let w = joint_dof_width(jt, d.has_ball);
                                    let mut kk = 0usize;
                                    while kk < w {
                                        let cd = base + d.w_cdof + (da + kk) * 6;
                                        let val = work[cd] * tau2.x
                                            + work[cd + 1] * tau2.y
                                            + work[cd + 2] * tau2.z
                                            + work[cd + 3] * axis.x
                                            + work[cd + 4] * axis.y
                                            + work[cd + 5] * axis.z;
                                        work[j_at + da + kk] = work[j_at + da + kk] - val;
                                        kk += 1;
                                    }
                                    cur = model_u[d.u_parent + cur] as usize;
                                }
                                let mut vel = 0.0f32;
                                let mut k = 0usize;
                                while k < d.nv {
                                    vel += work[j_at + k] * mat[v_off + k];
                                    k += 1;
                                }
                                work[base + d.w_row_aref + nrow] =
                                    -kbi.y * vel - kbi.x * kbi.z * err_k;
                                work[base + d.w_row_d + nrow] = 1.0f32 / r_p;
                                work[base + d.w_row_bilat + nrow] = 1.0f32;
                                let m_at = base + d.w_row_meta + nrow * 6;
                                work[m_at] = -20000.0f32 - (ei as f32);
                                work[m_at + 1] = ax as f32;
                                work[m_at + 2] = kbi.x;
                                work[m_at + 3] = kbi.y;
                                work[m_at + 4] = kbi.z;
                                work[m_at + 5] = pos_imp;
                                nrow += 1;
                            }
                            ax += 1;
                        }
                        // 3 rotational rows for Weld.
                        if kind == 1u32 {
                            let mut ax = 0usize;
                            while ax < 3 {
                                if nrow < d.max_rows {
                                    let mut err_k = err_r.z;
                                    if ax == 0 {
                                        err_k = err_r.x;
                                    } else if ax == 1 {
                                        err_k = err_r.y;
                                    }
                                    let j_at = base + d.w_row_j + nrow * d.nv;
                                    let mut k = 0usize;
                                    while k < d.nv {
                                        work[j_at + k] = 0.0f32;
                                        k += 1;
                                    }
                                    let mut cur = 0usize;
                                    cur = b1;
                                    while cur > 0 {
                                        let jt = model_u[d.u_jtype + cur];
                                        let da = model_u[d.u_dadr + cur] as usize;
                                        let w = joint_dof_width(jt, d.has_ball);
                                        let mut kk = 0usize;
                                        while kk < w {
                                            let cd = base + d.w_cdof + (da + kk) * 6;
                                            work[j_at + da + kk] =
                                                work[j_at + da + kk] + work[cd + ax] * tscale;
                                            kk += 1;
                                        }
                                        cur = model_u[d.u_parent + cur] as usize;
                                    }
                                    let mut cur = 0usize;
                                    cur = b2;
                                    while cur > 0 {
                                        let jt = model_u[d.u_jtype + cur];
                                        let da = model_u[d.u_dadr + cur] as usize;
                                        let w = joint_dof_width(jt, d.has_ball);
                                        let mut kk = 0usize;
                                        while kk < w {
                                            let cd = base + d.w_cdof + (da + kk) * 6;
                                            work[j_at + da + kk] =
                                                work[j_at + da + kk] - work[cd + ax] * tscale;
                                            kk += 1;
                                        }
                                        cur = model_u[d.u_parent + cur] as usize;
                                    }
                                    let mut vel = 0.0f32;
                                    let mut iw_r = 0.0f32;
                                    let mut k = 0usize;
                                    while k < d.nv {
                                        let jk = work[j_at + k];
                                        vel += jk * mat[v_off + k];
                                        iw_r += jk * jk * model_f[d.f_dof_invw + k];
                                        k += 1;
                                    }
                                    let r_r = max(
                                        max(iw_r, 1e-12f32) * (1.0f32 - kbi.z) / kbi.z,
                                        1e-12f32,
                                    );
                                    work[base + d.w_row_aref + nrow] =
                                        -kbi.y * vel - kbi.x * kbi.z * err_k;
                                    work[base + d.w_row_d + nrow] = 1.0f32 / r_r;
                                    work[base + d.w_row_bilat + nrow] = 1.0f32;
                                    work[base + d.w_row_meta + nrow * 6] = -10000.0f32;
                                    work[base + d.w_row_meta + nrow * 6 + 3] = kbi.y;
                                    nrow += 1;
                                }
                                ax += 1;
                            }
                        }
                    }
                }
                ei += 1;
            }
            mat[mat_base + d.m_aux] = nrow as f32;
        }
        sync_cube();
        nrow = mat[mat_base + d.m_aux] as usize;
    }

    if !limits_disabled {
        let mut b_base = 1usize;
        while b_base < d.nb {
            let b = b_base + lane;
            let mut active = false;
            let mut da = 0usize;
            let mut dist = 0.0f32;
            let mut sign = 1.0f32;
            let mut jmargin = 0.0f32;
            if b < d.nb {
                let jt = model_u[d.u_jtype + b];
                if jt != JTYPE_FREE && (!d.has_ball || jt != JTYPE_BALL) {
                    da = model_u[d.u_dadr + b] as usize;
                    let qa = model_u[d.u_qadr + b] as usize;
                    if model_u[d.u_jnt_limited + da] != 0u32 {
                        let q = mat[q_off + qa];
                        let r_lo = model_f[d.f_jnt_range + da * 2];
                        let r_hi = model_f[d.f_jnt_range + da * 2 + 1];
                        jmargin = model_f[d.f_jnt_margin + da];
                        if q - r_lo < jmargin {
                            active = true;
                            dist = q - r_lo;
                            sign = 1.0f32;
                        } else if r_hi - q < jmargin {
                            active = true;
                            dist = r_hi - q;
                            sign = -1.0f32;
                        }
                    }
                }
            }
            let act_f = if active { 1.0f32 } else { 0.0f32 };
            let any_lim = plane_sum(act_f);
            if any_lim >= 0.5f32 {
                mat[mat_base + d.m_scan + lane] = act_f;
                sync_cube();
                scan_32_lane0(mat, mat_base, lane, d);
                sync_cube();
                let off = mat[mat_base + d.m_scan + lane] as usize;
                let added = mat[mat_base + d.m_aux + 2] as usize;
                if active {
                    let row_i = nrow + off;
                    if row_i < d.max_rows {
                        let pos = dist - jmargin;
                        let vel = sign * mat[v_off + da];
                        let kbi = eval_kbimp_gpu(
                            model_f[d.f_jnt_solref + da * 2],
                            model_f[d.f_jnt_solref + da * 2 + 1],
                            model_f[d.f_jnt_solimp + da * 5],
                            model_f[d.f_jnt_solimp + da * 5 + 1],
                            model_f[d.f_jnt_solimp + da * 5 + 2],
                            model_f[d.f_jnt_solimp + da * 5 + 3],
                            model_f[d.f_jnt_solimp + da * 5 + 4],
                            pos,
                            dt,
                            refsafe,
                        );
                        let iw = model_f[d.f_dof_invw + da];
                        let r_val = max(iw * (1.0f32 - kbi.z) / kbi.z, 1e-12f32);
                        let j_at = base + d.w_row_j + row_i * d.nv;
                        let mut k = 0usize;
                        while k < d.nv {
                            work[j_at + k] = 0.0f32;
                            k += 1;
                        }
                        work[j_at + da] = sign;
                        work[base + d.w_row_aref + row_i] = -kbi.y * vel - kbi.x * kbi.z * pos;
                        work[base + d.w_row_d + row_i] = 1.0f32 / r_val;
                        work[base + d.w_row_bilat + row_i] = 0.0f32;
                        let m_at = base + d.w_row_meta + row_i * 6;
                        work[m_at] = -1.0f32 - (da as f32);
                        work[m_at + 1] = sign;
                        work[m_at + 2] = kbi.x;
                        work[m_at + 3] = kbi.y;
                        work[m_at + 4] = kbi.z;
                        work[m_at + 5] = pos;
                    }
                }
                if nrow + added < d.max_rows {
                    nrow += added;
                } else {
                    nrow = d.max_rows;
                }
                sync_cube();
            }
            b_base += 32;
        }
        // 1b. Tendon limits (comptime-gated).
        if d.has_tendon {
            if lane == 0 {
                let mut ti = 0usize;
                while ti < d.ntendon {
                    let lim = model_u[d.u_tendon_meta + ti * 4 + 3];
                    if lim != 0u32 && nrow < d.max_rows {
                        let tv =
                            eval_tendon_gpu(model_u, model_f, mat, mat_base, work, base, ti, d);
                        let t_len = tv.x;
                        let t_vel = tv.y;
                        let prm = d.f_tendon_prm + ti * 13;
                        let r_lo = model_f[prm + 3];
                        let r_hi = model_f[prm + 4];
                        let tmargin = model_f[prm + 5];
                        let mut active = false;
                        let mut dist = 0.0f32;
                        let mut sign = 1.0f32;
                        if t_len - r_lo < tmargin {
                            active = true;
                            dist = t_len - r_lo;
                            sign = 1.0f32;
                        } else if r_hi - t_len < tmargin {
                            active = true;
                            dist = r_hi - t_len;
                            sign = -1.0f32;
                        }
                        if active {
                            let pos = dist - tmargin;
                            let vel = sign * t_vel;
                            let kbi = eval_kbimp_gpu(
                                model_f[prm + 6],
                                model_f[prm + 7],
                                model_f[prm + 8],
                                model_f[prm + 9],
                                model_f[prm + 10],
                                model_f[prm + 11],
                                model_f[prm + 12],
                                pos,
                                dt,
                                refsafe,
                            );
                            let j_at = base + d.w_row_j + nrow * d.nv;
                            let mut iw = 0.0f32;
                            let mut k = 0usize;
                            while k < d.nv {
                                let jv = work[base + d.w_t_j + k];
                                work[j_at + k] = sign * jv;
                                iw += jv * jv * model_f[d.f_dof_invw + k];
                                k += 1;
                            }
                            let r_val = max(max(iw, 1e-12f32) * (1.0f32 - kbi.z) / kbi.z, 1e-12f32);
                            work[base + d.w_row_aref + nrow] = -kbi.y * vel - kbi.x * kbi.z * pos;
                            work[base + d.w_row_d + nrow] = 1.0f32 / r_val;
                            work[base + d.w_row_bilat + nrow] = 0.0f32;
                            work[base + d.w_row_meta + nrow * 6] = -10000.0f32;
                            work[base + d.w_row_meta + nrow * 6 + 3] = kbi.y;
                            nrow += 1;
                        }
                    }
                    ti += 1;
                }
                mat[mat_base + d.m_aux] = nrow as f32;
            }
            sync_cube();
            nrow = mat[mat_base + d.m_aux] as usize;
        }
    }

    // 2. 32-lane parallel contact constraint rows (1 single ancestor walk per contact).
    let mut c_base = 0usize;
    while c_base < ncon {
        let ci = c_base + lane;
        let mut p = 0usize;
        let mut pos_pen = 1.0f32;
        let mut dim = 1u32;
        let mut row_cnt = 0usize;
        let mut ec_cnt = 0usize;
        if ci < ncon {
            p = work[base + d.w_con_meta + ci * 4] as usize;
            let cdist = work[base + d.w_con_dist + ci];
            pos_pen = cdist - (model_f[d.f_pair_margin + p] - model_f[d.f_pair_gap + p]);
            if pos_pen < 0.0f32 {
                dim = model_u[d.u_pair_dim + p];
                if d.has_elliptic_cone && dim > 1u32 {
                    ec_cnt = 1usize;
                } else if dim <= 1u32 {
                    row_cnt = 1usize;
                } else {
                    row_cnt = 4usize;
                }
            }
        }
        mat[mat_base + d.m_scan + lane] = row_cnt as f32;
        sync_cube();
        scan_32_lane0(mat, mat_base, lane, d);
        sync_cube();
        let row_off = mat[mat_base + d.m_scan + lane] as usize;
        let row_added = mat[mat_base + d.m_aux + 2] as usize;
        let mut ec_off = 0usize;
        let mut ec_added = 0usize;
        if d.has_elliptic_cone {
            sync_cube();
            mat[mat_base + d.m_scan + lane] = ec_cnt as f32;
            sync_cube();
            scan_32_lane0(mat, mat_base, lane, d);
            sync_cube();
            ec_off = mat[mat_base + d.m_scan + lane] as usize;
            ec_added = mat[mat_base + d.m_aux + 2] as usize;
        }

        if row_cnt > 0 || ec_cnt > 0 {
            let b1 = work[base + d.w_con_meta + ci * 4 + 1] as usize;
            let b2 = work[base + d.w_con_meta + ci * 4 + 2] as usize;
            let cpos = Vec3::load_mut(work, base + d.w_con_pos + ci * 3);
            let cn = Vec3::load_mut(work, base + d.w_con_norm + ci * 3);
            let ct1 = Vec3::load_mut(work, base + d.w_con_t1 + ci * 3);
            let ct2 = Vec3::load_mut(work, base + d.w_con_t2 + ci * 3);
            let sr0 = model_f[d.f_pair_solref + p * 2];
            let sr1_raw = model_f[d.f_pair_solref + p * 2 + 1];
            let mut sr1 = 0.0f32;
            sr1 = sr1_raw;
            if sr1_raw > 0.0f32 && restitution != 0.0f32 {
                sr1 = max(sr1_raw * (1.0f32 - 0.5f32 * restitution), 0.1f32);
            }
            let kbi = eval_kbimp_gpu(
                sr0,
                sr1,
                model_f[d.f_pair_solimp + p * 5],
                model_f[d.f_pair_solimp + p * 5 + 1],
                model_f[d.f_pair_solimp + p * 5 + 2],
                model_f[d.f_pair_solimp + p * 5 + 3],
                model_f[d.f_pair_solimp + p * 5 + 4],
                pos_pen,
                dt,
                refsafe,
            );
            let iw_base = max(
                model_f[d.f_body_invw + b1] + model_f[d.f_body_invw + b2],
                1e-12f32,
            );
            let mu1 = max(model_f[d.f_pair_fric + p * 2] * friction_scale, 1e-5f32);
            let mu2 = max(model_f[d.f_pair_fric + p * 2 + 1] * friction_scale, 1e-5f32);

            if d.has_elliptic_cone && ec_cnt > 0 {
                let ec_i = nec + ec_off;
                if ec_i < d.max_ec {
                    let r0 = max(iw_base * (1.0f32 - kbi.z) / kbi.z, 1e-12f32);
                    let j0 = base + d.w_ec_j + ec_i * 3 * d.nv;
                    let j1 = j0 + d.nv;
                    let j2 = j1 + d.nv;
                    let mut k = 0usize;
                    while k < d.nv {
                        work[j0 + k] = 0.0f32;
                        work[j1 + k] = 0.0f32;
                        work[j2 + k] = 0.0f32;
                        k += 1;
                    }
                    let c_rel = cpos.sub(o);
                    let tn = c_rel.cross(cn);
                    let tt1 = c_rel.cross(ct1);
                    let tt2 = c_rel.cross(ct2);
                    let mut v0 = 0.0f32;
                    let mut v1 = 0.0f32;
                    let mut v2 = 0.0f32;
                    let mut cur = 0usize;
                    cur = b2;
                    while cur > 0 {
                        let jt = model_u[d.u_jtype + cur];
                        let da = model_u[d.u_dadr + cur] as usize;
                        let width = joint_dof_width(jt, d.has_ball);
                        let mut k = 0usize;
                        while k < width {
                            let dof = da + k;
                            let cd = base + d.w_cdof + dof * 6;
                            let cw0 = work[cd];
                            let cw1 = work[cd + 1];
                            let cw2 = work[cd + 2];
                            let cv0 = work[cd + 3];
                            let cv1 = work[cd + 4];
                            let cv2 = work[cd + 5];
                            let vn = cw0 * tn.x
                                + cw1 * tn.y
                                + cw2 * tn.z
                                + cv0 * cn.x
                                + cv1 * cn.y
                                + cv2 * cn.z;
                            let vt1 = cw0 * tt1.x
                                + cw1 * tt1.y
                                + cw2 * tt1.z
                                + cv0 * ct1.x
                                + cv1 * ct1.y
                                + cv2 * ct1.z;
                            let vt2 = cw0 * tt2.x
                                + cw1 * tt2.y
                                + cw2 * tt2.z
                                + cv0 * ct2.x
                                + cv1 * ct2.y
                                + cv2 * ct2.z;
                            work[j0 + dof] = work[j0 + dof] + vn;
                            work[j1 + dof] = work[j1 + dof] + vt1;
                            work[j2 + dof] = work[j2 + dof] + vt2;
                            let qd = mat[v_off + dof];
                            v0 += vn * qd;
                            v1 += vt1 * qd;
                            v2 += vt2 * qd;
                            k += 1;
                        }
                        cur = model_u[d.u_parent + cur] as usize;
                    }
                    let mut cur = 0usize;
                    cur = b1;
                    while cur > 0 {
                        let jt = model_u[d.u_jtype + cur];
                        let da = model_u[d.u_dadr + cur] as usize;
                        let width = joint_dof_width(jt, d.has_ball);
                        let mut k = 0usize;
                        while k < width {
                            let dof = da + k;
                            let cd = base + d.w_cdof + dof * 6;
                            let cw0 = work[cd];
                            let cw1 = work[cd + 1];
                            let cw2 = work[cd + 2];
                            let cv0 = work[cd + 3];
                            let cv1 = work[cd + 4];
                            let cv2 = work[cd + 5];
                            let vn = cw0 * tn.x
                                + cw1 * tn.y
                                + cw2 * tn.z
                                + cv0 * cn.x
                                + cv1 * cn.y
                                + cv2 * cn.z;
                            let vt1 = cw0 * tt1.x
                                + cw1 * tt1.y
                                + cw2 * tt1.z
                                + cv0 * ct1.x
                                + cv1 * ct1.y
                                + cv2 * ct1.z;
                            let vt2 = cw0 * tt2.x
                                + cw1 * tt2.y
                                + cw2 * tt2.z
                                + cv0 * ct2.x
                                + cv1 * ct2.y
                                + cv2 * ct2.z;
                            work[j0 + dof] = work[j0 + dof] - vn;
                            work[j1 + dof] = work[j1 + dof] - vt1;
                            work[j2 + dof] = work[j2 + dof] - vt2;
                            let qd = mat[v_off + dof];
                            v0 -= vn * qd;
                            v1 -= vt1 * qd;
                            v2 -= vt2 * qd;
                            k += 1;
                        }
                        cur = model_u[d.u_parent + cur] as usize;
                    }
                    let ec_m = base + d.w_ec_meta + ec_i * 6;
                    work[ec_m] = -kbi.y * v0 - kbi.x * kbi.z * pos_pen;
                    work[ec_m + 1] = -kbi.y * v1;
                    work[ec_m + 2] = -kbi.y * v2;
                    work[ec_m + 3] = 1.0f32 / r0;
                    work[ec_m + 4] = mu1;
                    work[ec_m + 5] = mu2;
                    work[base + d.w_ec_ci + ec_i] = ci as f32;
                }
            } else if row_cnt == 1usize {
                let r0 = nrow + row_off;
                if r0 < d.max_rows {
                    let r_val = max(iw_base * (1.0f32 - kbi.z) / kbi.z, 1e-12f32);
                    let j0 = base + d.w_row_j + r0 * d.nv;
                    let mut k = 0usize;
                    while k < d.nv {
                        work[j0 + k] = 0.0f32;
                        k += 1;
                    }
                    let tn = cpos.sub(o).cross(cn);
                    let mut vel = 0.0f32;
                    let mut cur = 0usize;
                    cur = b2;
                    while cur > 0 {
                        let jt = model_u[d.u_jtype + cur];
                        let da = model_u[d.u_dadr + cur] as usize;
                        let width = joint_dof_width(jt, d.has_ball);
                        let mut k = 0usize;
                        while k < width {
                            let dof = da + k;
                            let cd = base + d.w_cdof + dof * 6;
                            let vn = work[cd] * tn.x
                                + work[cd + 1] * tn.y
                                + work[cd + 2] * tn.z
                                + work[cd + 3] * cn.x
                                + work[cd + 4] * cn.y
                                + work[cd + 5] * cn.z;
                            work[j0 + dof] = work[j0 + dof] + vn;
                            vel += vn * mat[v_off + dof];
                            k += 1;
                        }
                        cur = model_u[d.u_parent + cur] as usize;
                    }
                    let mut cur = 0usize;
                    cur = b1;
                    while cur > 0 {
                        let jt = model_u[d.u_jtype + cur];
                        let da = model_u[d.u_dadr + cur] as usize;
                        let width = joint_dof_width(jt, d.has_ball);
                        let mut k = 0usize;
                        while k < width {
                            let dof = da + k;
                            let cd = base + d.w_cdof + dof * 6;
                            let vn = work[cd] * tn.x
                                + work[cd + 1] * tn.y
                                + work[cd + 2] * tn.z
                                + work[cd + 3] * cn.x
                                + work[cd + 4] * cn.y
                                + work[cd + 5] * cn.z;
                            work[j0 + dof] = work[j0 + dof] - vn;
                            vel -= vn * mat[v_off + dof];
                            k += 1;
                        }
                        cur = model_u[d.u_parent + cur] as usize;
                    }
                    work[base + d.w_row_aref + r0] = -kbi.y * vel - kbi.x * kbi.z * pos_pen;
                    work[base + d.w_row_d + r0] = 1.0f32 / r_val;
                    work[base + d.w_row_bilat + r0] = 0.0f32;
                    let m_at = base + d.w_row_meta + r0 * 6;
                    work[m_at] = ci as f32;
                    work[m_at + 1] = 0.0f32;
                    work[m_at + 2] = kbi.x;
                    work[m_at + 3] = kbi.y;
                    work[m_at + 4] = kbi.z;
                    work[m_at + 5] = pos_pen;
                }
            } else if row_cnt == 4usize {
                let r0 = nrow + row_off;
                if r0 + 3 < d.max_rows {
                    let j0 = base + d.w_row_j + r0 * d.nv;
                    let j1 = j0 + d.nv;
                    let j2 = j1 + d.nv;
                    let j3 = j2 + d.nv;
                    let mut k = 0usize;
                    while k < d.nv {
                        work[j0 + k] = 0.0f32;
                        work[j1 + k] = 0.0f32;
                        work[j2 + k] = 0.0f32;
                        work[j3 + k] = 0.0f32;
                        k += 1;
                    }
                    let c_rel = cpos.sub(o);
                    let tn = c_rel.cross(cn);
                    let tt1 = c_rel.cross(ct1);
                    let tt2 = c_rel.cross(ct2);
                    let mut vn_acc = 0.0f32;
                    let mut vt1_acc = 0.0f32;
                    let mut vt2_acc = 0.0f32;
                    let mut cur = 0usize;
                    cur = b2;
                    while cur > 0 {
                        let jt = model_u[d.u_jtype + cur];
                        let da = model_u[d.u_dadr + cur] as usize;
                        let width = joint_dof_width(jt, d.has_ball);
                        let mut k = 0usize;
                        while k < width {
                            let dof = da + k;
                            let cd = base + d.w_cdof + dof * 6;
                            let cw0 = work[cd];
                            let cw1 = work[cd + 1];
                            let cw2 = work[cd + 2];
                            let cv0 = work[cd + 3];
                            let cv1 = work[cd + 4];
                            let cv2 = work[cd + 5];
                            let vn = cw0 * tn.x
                                + cw1 * tn.y
                                + cw2 * tn.z
                                + cv0 * cn.x
                                + cv1 * cn.y
                                + cv2 * cn.z;
                            let vt1 = cw0 * tt1.x
                                + cw1 * tt1.y
                                + cw2 * tt1.z
                                + cv0 * ct1.x
                                + cv1 * ct1.y
                                + cv2 * ct1.z;
                            let vt2 = cw0 * tt2.x
                                + cw1 * tt2.y
                                + cw2 * tt2.z
                                + cv0 * ct2.x
                                + cv1 * ct2.y
                                + cv2 * ct2.z;
                            let m1 = mu1 * vt1;
                            let m2 = mu2 * vt2;
                            work[j0 + dof] = work[j0 + dof] + (vn + m1);
                            work[j1 + dof] = work[j1 + dof] + (vn - m1);
                            work[j2 + dof] = work[j2 + dof] + (vn + m2);
                            work[j3 + dof] = work[j3 + dof] + (vn - m2);
                            let qd = mat[v_off + dof];
                            vn_acc += vn * qd;
                            vt1_acc += vt1 * qd;
                            vt2_acc += vt2 * qd;
                            k += 1;
                        }
                        cur = model_u[d.u_parent + cur] as usize;
                    }
                    let mut cur = 0usize;
                    cur = b1;
                    while cur > 0 {
                        let jt = model_u[d.u_jtype + cur];
                        let da = model_u[d.u_dadr + cur] as usize;
                        let width = joint_dof_width(jt, d.has_ball);
                        let mut k = 0usize;
                        while k < width {
                            let dof = da + k;
                            let cd = base + d.w_cdof + dof * 6;
                            let cw0 = work[cd];
                            let cw1 = work[cd + 1];
                            let cw2 = work[cd + 2];
                            let cv0 = work[cd + 3];
                            let cv1 = work[cd + 4];
                            let cv2 = work[cd + 5];
                            let vn = cw0 * tn.x
                                + cw1 * tn.y
                                + cw2 * tn.z
                                + cv0 * cn.x
                                + cv1 * cn.y
                                + cv2 * cn.z;
                            let vt1 = cw0 * tt1.x
                                + cw1 * tt1.y
                                + cw2 * tt1.z
                                + cv0 * ct1.x
                                + cv1 * ct1.y
                                + cv2 * ct1.z;
                            let vt2 = cw0 * tt2.x
                                + cw1 * tt2.y
                                + cw2 * tt2.z
                                + cv0 * ct2.x
                                + cv1 * ct2.y
                                + cv2 * ct2.z;
                            let m1 = mu1 * vt1;
                            let m2 = mu2 * vt2;
                            work[j0 + dof] = work[j0 + dof] - (vn + m1);
                            work[j1 + dof] = work[j1 + dof] - (vn - m1);
                            work[j2 + dof] = work[j2 + dof] - (vn + m2);
                            work[j3 + dof] = work[j3 + dof] - (vn - m2);
                            let qd = mat[v_off + dof];
                            vn_acc -= vn * qd;
                            vt1_acc -= vt1 * qd;
                            vt2_acc -= vt2 * qd;
                            k += 1;
                        }
                        cur = model_u[d.u_parent + cur] as usize;
                    }
                    let iw1 = iw_base * (1.0f32 + mu1 * mu1) * 2.0f32 * mu1 * mu1 / impratio;
                    let iw2 = iw_base * (1.0f32 + mu2 * mu2) * 2.0f32 * mu2 * mu2 / impratio;
                    let d1 = 1.0f32 / max(iw1 * (1.0f32 - kbi.z) / kbi.z, 1e-12f32);
                    let d2 = 1.0f32 / max(iw2 * (1.0f32 - kbi.z) / kbi.z, 1e-12f32);
                    let pen_term = -kbi.x * kbi.z * pos_pen;
                    let vels0 = vn_acc + mu1 * vt1_acc;
                    let vels1 = vn_acc - mu1 * vt1_acc;
                    let vels2 = vn_acc + mu2 * vt2_acc;
                    let vels3 = vn_acc - mu2 * vt2_acc;

                    work[base + d.w_row_aref + r0] = -kbi.y * vels0 + pen_term;
                    work[base + d.w_row_aref + r0 + 1] = -kbi.y * vels1 + pen_term;
                    work[base + d.w_row_aref + r0 + 2] = -kbi.y * vels2 + pen_term;
                    work[base + d.w_row_aref + r0 + 3] = -kbi.y * vels3 + pen_term;
                    work[base + d.w_row_d + r0] = d1;
                    work[base + d.w_row_d + r0 + 1] = d1;
                    work[base + d.w_row_d + r0 + 2] = d2;
                    work[base + d.w_row_d + r0 + 3] = d2;
                    let mut fi = 0usize;
                    while fi < 4 {
                        let ri = r0 + fi;
                        work[base + d.w_row_bilat + ri] = 0.0f32;
                        let m_at = base + d.w_row_meta + ri * 6;
                        work[m_at] = ci as f32;
                        work[m_at + 1] = fi as f32;
                        work[m_at + 2] = kbi.x;
                        work[m_at + 3] = kbi.y;
                        work[m_at + 4] = kbi.z;
                        work[m_at + 5] = pos_pen;
                        fi += 1;
                    }
                }
            }
        }
        if nrow + row_added < d.max_rows {
            nrow += row_added;
        } else {
            nrow = d.max_rows;
        }
        if d.has_elliptic_cone {
            if nec + ec_added < d.max_ec {
                nec += ec_added;
            } else {
                nec = d.max_ec;
            }
        }
        sync_cube();
        c_base += 32;
    }

    if lane == 0 {
        mat[mat_base + d.m_aux] = nrow as f32;
        mat[mat_base + d.m_aux + 1] = nec as f32;
    }
    sync_cube();
}
