//! GPU collision primitives: heightfield, box terrain AABB/Top4, convex support, and MPR.

use cubecl::prelude::*;
use surprise_kernel::math::{Quat, Vec3};

use super::dims::{
    ForestDims, GEOM_BOX, GEOM_CAPSULE, GEOM_CYLINDER, GEOM_ELLIPSOID, GEOM_MESH, GEOM_SPHERE,
    NONE_U32,
};
use super::linalg::{mat3_col, mat3_mul_vec, mat3_tmul_vec};

/// Sample a heightfield in local coordinates `(lx, ly)`, returning `Quat(valid_z, nx, ny, nz)`
/// where `w` is surface `z` (and `nz == 0` when out of bounds).
#[cube]
pub(super) fn sample_hfield_gpu(
    model_u: &[u32],
    model_f: &[f32],
    hf_id: usize,
    lx: f32,
    ly: f32,
    #[comptime] d: ForestDims,
) -> Quat {
    let nrow = model_u[d.u_hf_meta + hf_id * 3] as usize;
    let ncol = model_u[d.u_hf_meta + hf_id * 3 + 1] as usize;
    let data_adr = model_u[d.u_hf_meta + hf_id * 3 + 2] as usize;
    let rx = max(model_f[d.f_hf_size + hf_id * 4], 1e-12f32);
    let ry = max(model_f[d.f_hf_size + hf_id * 4 + 1], 1e-12f32);
    let elev_z = model_f[d.f_hf_size + hf_id * 4 + 2];

    let mut out = Quat::from_vector(0.0f32, Vec3::zero());
    if nrow >= 2 && ncol >= 2 && lx >= -rx && lx <= rx && ly >= -ry && ly <= ry {
        let dx = (2.0f32 * rx) / ((ncol - 1) as f32);
        let dy = (2.0f32 * ry) / ((nrow - 1) as f32);
        let fx = min(max((lx + rx) / dx, 0.0f32), ((ncol - 1) as f32) - 1e-6f32);
        let fy = min(max((ly + ry) / dy, 0.0f32), ((nrow - 1) as f32) - 1e-6f32);
        let mut c = fx as usize;
        if c >= ncol - 1 {
            c = ncol - 2;
        }
        let mut r = fy as usize;
        if r >= nrow - 1 {
            r = nrow - 2;
        }
        let u = fx - (c as f32);
        let v = fy - (r as f32);

        let z00 = model_f[d.f_hf_data + data_adr + r * ncol + c] * elev_z;
        let z10 = model_f[d.f_hf_data + data_adr + r * ncol + c + 1] * elev_z;
        let z01 = model_f[d.f_hf_data + data_adr + (r + 1) * ncol + c] * elev_z;
        let z11 = model_f[d.f_hf_data + data_adr + (r + 1) * ncol + c + 1] * elev_z;

        let mut z = 0.0f32;
        let mut dz_dx = 0.0f32;
        let mut dz_dy = 0.0f32;
        if u >= v {
            z = z00 + u * (z10 - z00) + v * (z11 - z10);
            dz_dx = (z10 - z00) / dx;
            dz_dy = (z11 - z10) / dy;
        } else {
            z = z00 + u * (z11 - z01) + v * (z01 - z00);
            dz_dx = (z11 - z01) / dx;
            dz_dy = (z01 - z00) / dy;
        }
        let nn = (dz_dx * dz_dx + dz_dy * dz_dy + 1.0f32).sqrt();
        out = Quat::from_vector(z, Vec3::new(-dz_dx / nn, -dz_dy / nn, 1.0f32 / nn));
    }
    out
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct AabbHit {
    dist: f32,
    pos: Vec3,
    n_out: Vec3,
}

impl Assign for AabbHitExpand {
    fn __expand_assign_method(&mut self, scope: &Scope, value: Self) {
        self.dist.__expand_assign_method(scope, value.dist);
        self.pos.__expand_assign_method(scope, value.pos);
        self.n_out.__expand_assign_method(scope, value.n_out);
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct Top4Contacts {
    d0: f32,
    d1: f32,
    d2: f32,
    d3: f32,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    n0: Vec3,
    n1: Vec3,
    n2: Vec3,
    n3: Vec3,
    k0: u32,
    k1: u32,
    k2: u32,
    k3: u32,
}

impl Assign for Top4ContactsExpand {
    fn __expand_assign_method(&mut self, scope: &Scope, value: Self) {
        self.d0.__expand_assign_method(scope, value.d0);
        self.d1.__expand_assign_method(scope, value.d1);
        self.d2.__expand_assign_method(scope, value.d2);
        self.d3.__expand_assign_method(scope, value.d3);
        self.p0.__expand_assign_method(scope, value.p0);
        self.p1.__expand_assign_method(scope, value.p1);
        self.p2.__expand_assign_method(scope, value.p2);
        self.p3.__expand_assign_method(scope, value.p3);
        self.n0.__expand_assign_method(scope, value.n0);
        self.n1.__expand_assign_method(scope, value.n1);
        self.n2.__expand_assign_method(scope, value.n2);
        self.n3.__expand_assign_method(scope, value.n3);
        self.k0.__expand_assign_method(scope, value.k0);
        self.k1.__expand_assign_method(scope, value.k1);
        self.k2.__expand_assign_method(scope, value.k2);
        self.k3.__expand_assign_method(scope, value.k3);
    }
}

#[cube]
fn top4_empty() -> Top4Contacts {
    Top4Contacts {
        d0: 1e30f32,
        d1: 1e30f32,
        d2: 1e30f32,
        d3: 1e30f32,
        p0: Vec3::zero(),
        p1: Vec3::zero(),
        p2: Vec3::zero(),
        p3: Vec3::zero(),
        n0: Vec3::new(0.0f32, 0.0f32, 1.0f32),
        n1: Vec3::new(0.0f32, 0.0f32, 1.0f32),
        n2: Vec3::new(0.0f32, 0.0f32, 1.0f32),
        n3: Vec3::new(0.0f32, 0.0f32, 1.0f32),
        k0: NONE_U32,
        k1: NONE_U32,
        k2: NONE_U32,
        k3: NONE_U32,
    }
}

#[cube]
fn top4_push(
    cur: Top4Contacts,
    dist: f32,
    pos: Vec3,
    n_out: Vec3,
    key: u32,
    margin: f32,
) -> Top4Contacts {
    let mut d0 = cur.d0;
    let mut d1 = cur.d1;
    let mut d2 = cur.d2;
    let mut d3 = cur.d3;
    let mut p0 = cur.p0;
    let mut p1 = cur.p1;
    let mut p2 = cur.p2;
    let mut p3 = cur.p3;
    let mut n0 = cur.n0;
    let mut n1 = cur.n1;
    let mut n2 = cur.n2;
    let mut n3 = cur.n3;
    let mut k0 = cur.k0;
    let mut k1 = cur.k1;
    let mut k2 = cur.k2;
    let mut k3 = cur.k3;

    if dist < margin && dist < d3 && key != k0 && key != k1 && key != k2 && key != k3 {
        if dist < d0 {
            d3 = d2;
            p3 = p2;
            n3 = n2;
            k3 = k2;
            d2 = d1;
            p2 = p1;
            n2 = n1;
            k2 = k1;
            d1 = d0;
            p1 = p0;
            n1 = n0;
            k1 = k0;
            d0 = dist;
            p0 = pos;
            n0 = n_out;
            k0 = key;
        } else if dist < d1 {
            d3 = d2;
            p3 = p2;
            n3 = n2;
            k3 = k2;
            d2 = d1;
            p2 = p1;
            n2 = n1;
            k2 = k1;
            d1 = dist;
            p1 = pos;
            n1 = n_out;
            k1 = key;
        } else if dist < d2 {
            d3 = d2;
            p3 = p2;
            n3 = n2;
            k3 = k2;
            d2 = dist;
            p2 = pos;
            n2 = n_out;
            k2 = key;
        } else {
            d3 = dist;
            p3 = pos;
            n3 = n_out;
            k3 = key;
        }
    }

    Top4Contacts {
        d0,
        d1,
        d2,
        d3,
        p0,
        p1,
        p2,
        p3,
        n0,
        n1,
        n2,
        n3,
        k0,
        k1,
        k2,
        k3,
    }
}

/// Sphere-vs-AABB returning `(dist, cpos, n_out)` where `n_out` points outward from the box.
#[cube]
fn sphere_vs_aabb_gpu(p: Vec3, r: f32, bmin: Vec3, bmax: Vec3) -> AabbHit {
    let qx = min(max(p.x, bmin.x), bmax.x);
    let qy = min(max(p.y, bmin.y), bmax.y);
    let qz = min(max(p.z, bmin.z), bmax.z);
    let delta = Vec3::new(p.x - qx, p.y - qy, p.z - qz);
    let d_sq = delta.dot(delta);

    let mut dist = 0.0f32;
    let mut n_out = Vec3::new(0.0f32, 0.0f32, 1.0f32);
    if d_sq > 1e-14f32 {
        let d_c = d_sq.sqrt();
        n_out = delta.div(d_c);
        dist = d_c - r;
    } else {
        let dx_lo = p.x - bmin.x;
        let dx_hi = bmax.x - p.x;
        let dy_lo = p.y - bmin.y;
        let dy_hi = bmax.y - p.y;
        let dz_lo = p.z - bmin.z;
        let dz_hi = bmax.z - p.z;
        let mut best_gap = dz_hi;
        if dx_lo < best_gap {
            best_gap = dx_lo;
            n_out = Vec3::new(-1.0f32, 0.0f32, 0.0f32);
        }
        if dx_hi < best_gap {
            best_gap = dx_hi;
            n_out = Vec3::new(1.0f32, 0.0f32, 0.0f32);
        }
        if dy_lo < best_gap {
            best_gap = dy_lo;
            n_out = Vec3::new(0.0f32, -1.0f32, 0.0f32);
        }
        if dy_hi < best_gap {
            best_gap = dy_hi;
            n_out = Vec3::new(0.0f32, 1.0f32, 0.0f32);
        }
        if dz_lo < best_gap {
            best_gap = dz_lo;
            n_out = Vec3::new(0.0f32, 0.0f32, -1.0f32);
        }
        let min_gap = max(best_gap, 0.0f32);
        dist = -(min_gap + r);
    }
    let pos = p.sub(n_out.scale(r + 0.5f32 * dist));
    AabbHit { dist, pos, n_out }
}

/// Closest parameter `t* ∈ [0, 1]` on segment `e0 + t*(e1 - e0)` to world-frame AABB `[bmin, bmax]`.
#[cube]
fn segment_aabb_closest_t_gpu(e0: Vec3, e1: Vec3, bmin: Vec3, bmax: Vec3) -> f32 {
    let seg = e1.sub(e0);
    let mut t_enter = 0.0f32;
    let mut t_exit = 1.0f32;
    let mut hit = true;

    if f32::abs(seg.x) < 1e-8f32 {
        if e0.x < bmin.x || e0.x > bmax.x {
            hit = false;
        }
    } else {
        let inv_d = 1.0f32 / seg.x;
        let t0 = (bmin.x - e0.x) * inv_d;
        let t1 = (bmax.x - e0.x) * inv_d;
        t_enter = max(t_enter, min(t0, t1));
        t_exit = min(t_exit, max(t0, t1));
    }
    if f32::abs(seg.y) < 1e-8f32 {
        if e0.y < bmin.y || e0.y > bmax.y {
            hit = false;
        }
    } else {
        let inv_d = 1.0f32 / seg.y;
        let t0 = (bmin.y - e0.y) * inv_d;
        let t1 = (bmax.y - e0.y) * inv_d;
        t_enter = max(t_enter, min(t0, t1));
        t_exit = min(t_exit, max(t0, t1));
    }
    if f32::abs(seg.z) < 1e-8f32 {
        if e0.z < bmin.z || e0.z > bmax.z {
            hit = false;
        }
    } else {
        let inv_d = 1.0f32 / seg.z;
        let t0 = (bmin.z - e0.z) * inv_d;
        let t1 = (bmax.z - e0.z) * inv_d;
        t_enter = max(t_enter, min(t0, t1));
        t_exit = min(t_exit, max(t0, t1));
    }

    let mut t = 0.5f32;
    if hit && t_enter <= t_exit {
        t = 0.5f32 * (t_enter + t_exit);
    } else {
        let mut lo = 0.0f32;
        let mut hi = 1.0f32;
        let mut it = 0usize;
        while it < 6 {
            let pt = e0.add(seg.scale(t));
            let mut g = 0.0f32;
            let mut h = 0.0f32;
            if pt.x < bmin.x {
                g += (pt.x - bmin.x) * seg.x;
                h += seg.x * seg.x;
            } else if pt.x > bmax.x {
                g += (pt.x - bmax.x) * seg.x;
                h += seg.x * seg.x;
            }
            if pt.y < bmin.y {
                g += (pt.y - bmin.y) * seg.y;
                h += seg.y * seg.y;
            } else if pt.y > bmax.y {
                g += (pt.y - bmax.y) * seg.y;
                h += seg.y * seg.y;
            }
            if pt.z < bmin.z {
                g += (pt.z - bmin.z) * seg.z;
                h += seg.z * seg.z;
            } else if pt.z > bmax.z {
                g += (pt.z - bmax.z) * seg.z;
                h += seg.z * seg.z;
            }
            if f32::abs(g) > 1e-12f32 {
                if g > 0.0f32 {
                    hi = t;
                } else {
                    lo = t;
                }
                let mut next_t = 0.5f32 * (lo + hi);
                if h > 1e-12f32 {
                    let tn = t - g / h;
                    if tn > lo && tn < hi {
                        next_t = tn;
                    }
                }
                t = next_t;
            }
            it += 1;
        }
    }
    t
}

#[cube]
fn capsule_vs_aabb_gpu(
    cur: Top4Contacts,
    e0: Vec3,
    e1: Vec3,
    r: f32,
    bmin: Vec3,
    bmax: Vec3,
    key_base: u32,
    margin: f32,
) -> Top4Contacts {
    let mut top4 = cur;
    let h0 = sphere_vs_aabb_gpu(e0, r, bmin, bmax);
    top4 = top4_push(top4, h0.dist, h0.pos, h0.n_out, key_base, margin);
    let h1 = sphere_vs_aabb_gpu(e1, r, bmin, bmax);
    top4 = top4_push(top4, h1.dist, h1.pos, h1.n_out, key_base | 1u32, margin);
    let t_star = segment_aabb_closest_t_gpu(e0, e1, bmin, bmax);
    if t_star > 0.02f32 && t_star < 0.98f32 {
        let pm = e0.add(e1.sub(e0).scale(t_star));
        let hm = sphere_vs_aabb_gpu(pm, r, bmin, bmax);
        if hm.dist < min(h0.dist, h1.dist) - 1e-5f32
            || (max(h0.dist, h1.dist) >= margin && hm.dist < margin)
        {
            top4 = top4_push(top4, hm.dist, hm.pos, hm.n_out, key_base | 2u32, margin);
        }
    }
    top4
}

/// Narrowphase collision between robot geom `k1` and static `GEOM_BOX_TERRAIN` `bt_id`.
#[cube]
pub(super) fn collide_box_terrain_gpu(
    model_u: &[u32],
    model_f: &[f32],
    work: &mut [f32],
    base: usize,
    ncon_in: usize,
    pair_idx: usize,
    out_b1: usize,
    out_b2: usize,
    n_sign: f32,
    k1: u32,
    p1: Vec3,
    m1_at: usize,
    s1: Vec3,
    bt_id: usize,
    margin: f32,
    #[comptime] d: ForestDims,
) -> usize {
    let mut ncon = ncon_in;
    let mut rb = 0.0f32;
    let mut supported = true;
    if k1 == GEOM_SPHERE {
        rb = s1.x;
    } else if k1 == GEOM_CAPSULE {
        rb = s1.x + s1.y;
    } else if k1 == GEOM_BOX {
        rb = (s1.x * s1.x + s1.y * s1.y + s1.z * s1.z).sqrt();
    } else if k1 == GEOM_CYLINDER {
        rb = (s1.x * s1.x + s1.y * s1.y).sqrt();
    } else {
        supported = false;
    }

    if supported {
        let reach = rb + max(margin, 0.0f32) + 0.02f32;
        let nx = model_u[d.u_bt_meta + bt_id * 6] as usize;
        let ny = model_u[d.u_bt_meta + bt_id * 6 + 1] as usize;
        let cell_ptr_off = model_u[d.u_bt_meta + bt_id * 6 + 2] as usize;
        let cell_boxes_off = model_u[d.u_bt_meta + bt_id * 6 + 3] as usize;
        let boxes_f32_off = model_u[d.u_bt_meta + bt_id * 6 + 4] as usize;
        let nboxes = model_u[d.u_bt_meta + bt_id * 6 + 5] as usize;
        let origin_x = model_f[d.f_bt_hdr + bt_id * 4];
        let origin_y = model_f[d.f_bt_hdr + bt_id * 4 + 1];
        let inv_cs = model_f[d.f_bt_hdr + bt_id * 4 + 2];
        let base_z = model_f[d.f_bt_hdr + bt_id * 4 + 3];

        let mut top4 = top4_empty();
        let axis = mat3_col(work, m1_at, 2);

        if nboxes > 0 && nx > 0 && ny > 0 {
            let fx0 = (p1.x - reach - origin_x) * inv_cs;
            let fx1 = (p1.x + reach - origin_x) * inv_cs;
            let fy0 = (p1.y - reach - origin_y) * inv_cs;
            let fy1 = (p1.y + reach - origin_y) * inv_cs;
            if fx1 >= 0.0f32 && fy1 >= 0.0f32 && fx0 < (nx as f32) && fy0 < (ny as f32) {
                let cx0 = min(max(f32::floor(fx0), 0.0f32), (nx - 1) as f32) as usize;
                let mut cx1 = min(max(f32::floor(fx1), 0.0f32), (nx - 1) as f32) as usize;
                let cy0 = min(max(f32::floor(fy0), 0.0f32), (ny - 1) as f32) as usize;
                let mut cy1 = min(max(f32::floor(fy1), 0.0f32), (ny - 1) as f32) as usize;
                if cx1 > cx0 + 16 {
                    cx1 = cx0 + 16;
                }
                if cy1 > cy0 + 16 {
                    cy1 = cy0 + 16;
                }

                let mut cy = cy0;
                while cy <= cy1 {
                    let row = cy * nx;
                    let mut cx = cx0;
                    while cx <= cx1 {
                        let cell = row + cx;
                        let start = model_u[d.u_bt_cell_ptr + cell_ptr_off + cell] as usize;
                        let end = model_u[d.u_bt_cell_ptr + cell_ptr_off + cell + 1] as usize;
                        let mut k = start;
                        while k < end {
                            let bi_u32 = model_u[d.u_bt_cell_boxes + cell_boxes_off + k];
                            let bi = bi_u32 as usize;
                            let bo = d.f_bt_boxes + boxes_f32_off + bi * 6;
                            let bmin = Vec3::new(model_f[bo], model_f[bo + 1], model_f[bo + 2]);
                            let bmax = Vec3::new(model_f[bo + 3], model_f[bo + 4], model_f[bo + 5]);
                            if p1.x + reach >= bmin.x
                                && p1.x - reach <= bmax.x
                                && p1.y + reach >= bmin.y
                                && p1.y - reach <= bmax.y
                                && p1.z + reach >= bmin.z
                                && p1.z - reach <= bmax.z
                            {
                                let key_base = bi_u32 << 4u32;
                                if k1 == GEOM_SPHERE {
                                    let h = sphere_vs_aabb_gpu(p1, s1.x, bmin, bmax);
                                    top4 =
                                        top4_push(top4, h.dist, h.pos, h.n_out, key_base, margin);
                                } else if k1 == GEOM_CAPSULE {
                                    if s1.y <= 1e-9f32 {
                                        let h = sphere_vs_aabb_gpu(p1, s1.x, bmin, bmax);
                                        top4 = top4_push(
                                            top4, h.dist, h.pos, h.n_out, key_base, margin,
                                        );
                                    } else {
                                        let seg = axis.scale(s1.y);
                                        top4 = capsule_vs_aabb_gpu(
                                            top4,
                                            p1.sub(seg),
                                            p1.add(seg),
                                            s1.x,
                                            bmin,
                                            bmax,
                                            key_base,
                                            margin,
                                        );
                                    }
                                } else if k1 == GEOM_BOX {
                                    let mut ci = 0usize;
                                    while ci < 8 {
                                        let sx = if (ci & 1usize) == 0 { -1.0f32 } else { 1.0f32 };
                                        let sy = if (ci & 2usize) == 0 { -1.0f32 } else { 1.0f32 };
                                        let sz = if (ci & 4usize) == 0 { -1.0f32 } else { 1.0f32 };
                                        let pt = p1.add(mat3_mul_vec(
                                            work,
                                            m1_at,
                                            Vec3::new(sx * s1.x, sy * s1.y, sz * s1.z),
                                        ));
                                        let h = sphere_vs_aabb_gpu(pt, 0.0f32, bmin, bmax);
                                        top4 = top4_push(
                                            top4,
                                            h.dist,
                                            h.pos,
                                            h.n_out,
                                            key_base | (ci as u32),
                                            margin,
                                        );
                                        ci += 1;
                                    }
                                } else if k1 == GEOM_CYLINDER {
                                    let hc = sphere_vs_aabb_gpu(p1, 0.0f32, bmin, bmax);
                                    let n_box = hc.n_out;
                                    let radial = n_box.sub(axis.scale(n_box.dot(axis)));
                                    let r_norm = radial.dot(radial).sqrt();
                                    if r_norm < 1e-5f32 {
                                        let sign = if axis.dot(n_box) >= 0.0f32 {
                                            -1.0f32
                                        } else {
                                            1.0f32
                                        };
                                        let cap = p1.add(axis.scale(sign * s1.y));
                                        let u_rad = mat3_col(work, m1_at, 0).scale(s1.x);
                                        let v_rad = mat3_col(work, m1_at, 1).scale(s1.x);
                                        let h0 =
                                            sphere_vs_aabb_gpu(cap.add(u_rad), 0.0f32, bmin, bmax);
                                        top4 = top4_push(
                                            top4, h0.dist, h0.pos, h0.n_out, key_base, margin,
                                        );
                                        let h1 =
                                            sphere_vs_aabb_gpu(cap.sub(u_rad), 0.0f32, bmin, bmax);
                                        top4 = top4_push(
                                            top4,
                                            h1.dist,
                                            h1.pos,
                                            h1.n_out,
                                            key_base | 1u32,
                                            margin,
                                        );
                                        let h2 =
                                            sphere_vs_aabb_gpu(cap.add(v_rad), 0.0f32, bmin, bmax);
                                        top4 = top4_push(
                                            top4,
                                            h2.dist,
                                            h2.pos,
                                            h2.n_out,
                                            key_base | 2u32,
                                            margin,
                                        );
                                        let h3 =
                                            sphere_vs_aabb_gpu(cap.sub(v_rad), 0.0f32, bmin, bmax);
                                        top4 = top4_push(
                                            top4,
                                            h3.dist,
                                            h3.pos,
                                            h3.n_out,
                                            key_base | 3u32,
                                            margin,
                                        );
                                    } else {
                                        let down_dir = radial.scale(-1.0f32 / r_norm);
                                        let rim = down_dir.scale(s1.x);
                                        let seg = axis.scale(s1.y);
                                        top4 = capsule_vs_aabb_gpu(
                                            top4,
                                            p1.sub(seg).add(rim),
                                            p1.add(seg).add(rim),
                                            0.0f32,
                                            bmin,
                                            bmax,
                                            key_base,
                                            margin,
                                        );
                                    }
                                }
                            }
                            k += 1;
                        }
                        cx += 1;
                    }
                    cy += 1;
                }
            }
        }

        // Fallback safety ground plane `z = base_z` (outward normal `+Z`).
        let n_up = Vec3::new(0.0f32, 0.0f32, 1.0f32);
        let base_key = 0xffff_ff00u32;
        if k1 == GEOM_SPHERE {
            let dist = (p1.z - base_z) - s1.x;
            let pos = p1.sub(n_up.scale(s1.x + 0.5f32 * dist));
            top4 = top4_push(top4, dist, pos, n_up, base_key, margin);
        } else if k1 == GEOM_CAPSULE {
            if s1.y <= 1e-9f32 {
                let dist = (p1.z - base_z) - s1.x;
                let pos = p1.sub(n_up.scale(s1.x + 0.5f32 * dist));
                top4 = top4_push(top4, dist, pos, n_up, base_key, margin);
            } else {
                let seg = axis.scale(s1.y);
                let e0 = p1.sub(seg);
                let e1 = p1.add(seg);
                let d0 = (e0.z - base_z) - s1.x;
                let d1 = (e1.z - base_z) - s1.x;
                top4 = top4_push(
                    top4,
                    d0,
                    e0.sub(n_up.scale(s1.x + 0.5f32 * d0)),
                    n_up,
                    base_key,
                    margin,
                );
                top4 = top4_push(
                    top4,
                    d1,
                    e1.sub(n_up.scale(s1.x + 0.5f32 * d1)),
                    n_up,
                    base_key | 1u32,
                    margin,
                );
            }
        } else if k1 == GEOM_BOX {
            let mut ci = 0usize;
            while ci < 8 {
                let sx = if (ci & 1usize) == 0 { -1.0f32 } else { 1.0f32 };
                let sy = if (ci & 2usize) == 0 { -1.0f32 } else { 1.0f32 };
                let sz = if (ci & 4usize) == 0 { -1.0f32 } else { 1.0f32 };
                let pt = p1.add(mat3_mul_vec(
                    work,
                    m1_at,
                    Vec3::new(sx * s1.x, sy * s1.y, sz * s1.z),
                ));
                let dist = pt.z - base_z;
                top4 = top4_push(
                    top4,
                    dist,
                    pt.sub(n_up.scale(0.5f32 * dist)),
                    n_up,
                    base_key | (ci as u32),
                    margin,
                );
                ci += 1;
            }
        } else if k1 == GEOM_CYLINDER {
            let cos_a = axis.z;
            let radial = Vec3::new(axis.x * cos_a, axis.y * cos_a, axis.z * cos_a - 1.0f32);
            let rad_norm = radial.dot(radial).sqrt();
            if rad_norm < 1e-6f32 {
                let sign = if cos_a >= 0.0f32 { -1.0f32 } else { 1.0f32 };
                let cap = p1.add(axis.scale(sign * s1.y));
                let u_rad = mat3_col(work, m1_at, 0).scale(s1.x);
                let v_rad = mat3_col(work, m1_at, 1).scale(s1.x);
                let q0 = cap.add(u_rad);
                let q1 = cap.sub(u_rad);
                let q2 = cap.add(v_rad);
                let q3 = cap.sub(v_rad);
                let dd0 = q0.z - base_z;
                let dd1 = q1.z - base_z;
                let dd2 = q2.z - base_z;
                let dd3 = q3.z - base_z;
                top4 = top4_push(
                    top4,
                    dd0,
                    q0.sub(n_up.scale(0.5f32 * dd0)),
                    n_up,
                    base_key,
                    margin,
                );
                top4 = top4_push(
                    top4,
                    dd1,
                    q1.sub(n_up.scale(0.5f32 * dd1)),
                    n_up,
                    base_key | 1u32,
                    margin,
                );
                top4 = top4_push(
                    top4,
                    dd2,
                    q2.sub(n_up.scale(0.5f32 * dd2)),
                    n_up,
                    base_key | 2u32,
                    margin,
                );
                top4 = top4_push(
                    top4,
                    dd3,
                    q3.sub(n_up.scale(0.5f32 * dd3)),
                    n_up,
                    base_key | 3u32,
                    margin,
                );
            } else {
                let rim = radial.scale(s1.x / rad_norm);
                let seg = axis.scale(s1.y);
                let q0 = p1.sub(seg).add(rim);
                let q1 = p1.add(seg).add(rim);
                let dd0 = q0.z - base_z;
                let dd1 = q1.z - base_z;
                top4 = top4_push(
                    top4,
                    dd0,
                    q0.sub(n_up.scale(0.5f32 * dd0)),
                    n_up,
                    base_key,
                    margin,
                );
                top4 = top4_push(
                    top4,
                    dd1,
                    q1.sub(n_up.scale(0.5f32 * dd1)),
                    n_up,
                    base_key | 1u32,
                    margin,
                );
            }
        }

        // Normal from k1 (robot geom) -> k2 (BoxTerrain) is `-n_out`; `n_sign` flips if original order was (BoxTerrain, robot).
        if top4.d0 < margin {
            ncon = emit_contact(
                work,
                base,
                ncon,
                pair_idx,
                out_b1,
                out_b2,
                top4.p0,
                top4.n0.scale(-n_sign),
                top4.d0,
                d,
            );
        }
        if top4.d1 < margin {
            ncon = emit_contact(
                work,
                base,
                ncon,
                pair_idx,
                out_b1,
                out_b2,
                top4.p1,
                top4.n1.scale(-n_sign),
                top4.d1,
                d,
            );
        }
        if top4.d2 < margin {
            ncon = emit_contact(
                work,
                base,
                ncon,
                pair_idx,
                out_b1,
                out_b2,
                top4.p2,
                top4.n2.scale(-n_sign),
                top4.d2,
                d,
            );
        }
        if top4.d3 < margin {
            ncon = emit_contact(
                work,
                base,
                ncon,
                pair_idx,
                out_b1,
                out_b2,
                top4.p3,
                top4.n3.scale(-n_sign),
                top4.d3,
                d,
            );
        }
    }
    ncon
}

/// World-space convex support mapping for Sphere/Capsule/Box/Cylinder/Ellipsoid/Mesh.
#[cube]
pub(super) fn support_world_gpu(
    model_u: &[u32],
    model_f: &[f32],
    work: &mut [f32],
    g: usize,
    kind: u32,
    pos: Vec3,
    m_at: usize,
    sz: Vec3,
    dir: Vec3,
    #[comptime] d: ForestDims,
) -> Vec3 {
    let nrm = dir.dot(dir).sqrt();
    let mut d_hat = Vec3::new(1.0f32, 0.0f32, 0.0f32);
    if nrm > 1e-12f32 {
        d_hat = dir.div(nrm);
    }
    let d_loc = mat3_tmul_vec(work, m_at, d_hat);
    let mut out = pos;
    if kind == GEOM_SPHERE {
        out = pos.add(d_hat.scale(sz.x));
    } else if kind == GEOM_CAPSULE {
        let axis = mat3_col(work, m_at, 2);
        let mut s = -sz.y;
        if d_hat.dot(axis) >= 0.0f32 {
            s = sz.y;
        }
        out = pos.add(axis.scale(s)).add(d_hat.scale(sz.x));
    } else if kind == GEOM_BOX {
        let mut qx = -sz.x;
        if d_loc.x >= 0.0f32 {
            qx = sz.x;
        }
        let mut qy = -sz.y;
        if d_loc.y >= 0.0f32 {
            qy = sz.y;
        }
        let mut qz = -sz.z;
        if d_loc.z >= 0.0f32 {
            qz = sz.z;
        }
        out = pos.add(mat3_mul_vec(work, m_at, Vec3::new(qx, qy, qz)));
    } else if kind == GEOM_CYLINDER {
        let r_xy = (d_loc.x * d_loc.x + d_loc.y * d_loc.y).sqrt();
        let mut cx = sz.x;
        let mut cy = 0.0f32;
        if r_xy > 1e-10f32 {
            cx = sz.x * d_loc.x / r_xy;
            cy = sz.x * d_loc.y / r_xy;
        }
        let mut cz = -sz.y;
        if d_loc.z >= 0.0f32 {
            cz = sz.y;
        }
        out = pos.add(mat3_mul_vec(work, m_at, Vec3::new(cx, cy, cz)));
    } else if d.has_ellipsoid && kind == GEOM_ELLIPSOID {
        let sx = max(sz.x, 1e-12f32);
        let sy = max(sz.y, 1e-12f32);
        let szz = max(sz.z, 1e-12f32);
        let denom = max(
            (sx * d_loc.x * sx * d_loc.x
                + sy * d_loc.y * sy * d_loc.y
                + szz * d_loc.z * szz * d_loc.z)
                .sqrt(),
            1e-12f32,
        );
        let q = Vec3::new(
            sx * sx * d_loc.x / denom,
            sy * sy * d_loc.y / denom,
            szz * szz * d_loc.z / denom,
        );
        out = pos.add(mat3_mul_vec(work, m_at, q));
    } else if d.has_mesh && kind == GEOM_MESH {
        let mid_u = model_u[d.u_geom_dataid + g];
        if mid_u != NONE_U32 {
            let mid = mid_u as usize;
            let vadr = model_u[d.u_mesh_vadr + mid] as usize;
            let vnum = model_u[d.u_mesh_vnum + mid] as usize;
            let mut best_dot = 0.0f32;
            best_dot = -1e30f32;
            let mut best_v = Vec3::zero();
            let mut vi = 0usize;
            while vi < vnum {
                let vv = Vec3::load(model_f, d.f_mesh_verts + (vadr + vi) * 3);
                let dot = vv.dot(d_loc);
                if dot > best_dot {
                    best_dot = dot;
                    best_v = vv;
                }
                vi += 1;
            }
            out = pos.add(mat3_mul_vec(work, m_at, best_v));
        }
    }
    out
}

/// Register-only 3D Minkowski Portal Refinement (MPR) convex-convex penetration detector.
/// Emits a contact if penetrating (`dist < 0`).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn convex_mpr_emit(
    model_u: &[u32],
    model_f: &[f32],
    work: &mut [f32],
    base: usize,
    ncon_in: usize,
    pair_idx: usize,
    out_b1: usize,
    out_b2: usize,
    n_sign: f32,
    g1: usize,
    k1: u32,
    p1: Vec3,
    m1_at: usize,
    s1: Vec3,
    g2: usize,
    k2: u32,
    p2: Vec3,
    m2_at: usize,
    s2: Vec3,
    #[comptime] d: ForestDims,
) -> usize {
    let mut ncon = ncon_in;
    // Interior origin of Minkowski difference A - B.
    let v0 = p1.sub(p2);
    let mut dir = Vec3::new(0.0f32, 0.0f32, 1.0f32);
    if v0.dot(v0) > 1e-12f32 {
        dir = v0.scale(-1.0f32);
    }

    let a1 = support_world_gpu(model_u, model_f, work, g1, k1, p1, m1_at, s1, dir, d);
    let b1 = support_world_gpu(
        model_u,
        model_f,
        work,
        g2,
        k2,
        p2,
        m2_at,
        s2,
        dir.scale(-1.0f32),
        d,
    );
    let mut v1 = a1.sub(b1);
    let mut a1_s = a1;
    let mut b1_s = b1;

    if v1.dot(dir) > 0.0f32 {
        // Fast path: origin lies directly on segment v0 -> v1 (collinear centers, e.g. stacked cubes/spheres).
        let dir2 = v1.cross(v0);
        if dir2.dot(dir2) < 1e-10f32 {
            let d_len = max(dir.dot(dir).sqrt(), 1e-12f32);
            let n_hat = dir.div(d_len);
            let depth = v1.dot(n_hat);
            if depth > 0.0f32 {
                let pos = a1_s.add(b1_s).scale(0.5f32);
                ncon = emit_contact(
                    work,
                    base,
                    ncon,
                    pair_idx,
                    out_b1,
                    out_b2,
                    pos,
                    n_hat.scale(n_sign),
                    -depth,
                    d,
                );
            }
        } else {
            let a2 = support_world_gpu(model_u, model_f, work, g1, k1, p1, m1_at, s1, dir2, d);
            let b2 = support_world_gpu(
                model_u,
                model_f,
                work,
                g2,
                k2,
                p2,
                m2_at,
                s2,
                dir2.scale(-1.0f32),
                d,
            );
            let mut v2 = a2.sub(b2);
            let mut a2_s = a2;
            let mut b2_s = b2;

            if v2.dot(dir2) > 0.0f32 {
                let mut dir3 = v1.sub(v0).cross(v2.sub(v0));
                if dir3.dot(v0) > 0.0f32 {
                    // Swap v1, v2 so dir3 points toward origin side.
                    let tv = v1;
                    v1 = v2;
                    v2 = tv;
                    let ta = a1_s;
                    a1_s = a2_s;
                    a2_s = ta;
                    let tb = b1_s;
                    b1_s = b2_s;
                    b2_s = tb;
                    dir3 = dir3.scale(-1.0f32);
                }
                let a3 = support_world_gpu(model_u, model_f, work, g1, k1, p1, m1_at, s1, dir3, d);
                let b3 = support_world_gpu(
                    model_u,
                    model_f,
                    work,
                    g2,
                    k2,
                    p2,
                    m2_at,
                    s2,
                    dir3.scale(-1.0f32),
                    d,
                );
                let mut v3 = a3.sub(b3);
                let mut a3_s = a3;
                let mut b3_s = b3;

                // Discover enclosing portal (up to 12 iterations), preserving winding on swap.
                let mut portal_ok = false;
                let mut p_iter = 0usize;
                while p_iter < 12 {
                    let n_12 = v1.sub(v0).cross(v2.sub(v0));
                    let n_23 = v2.sub(v0).cross(v3.sub(v0));
                    let n_31 = v3.sub(v0).cross(v1.sub(v0));
                    if v1.cross(v2).dot(v0) < 0.0f32 {
                        let sdir = n_12;
                        let an = support_world_gpu(
                            model_u, model_f, work, g1, k1, p1, m1_at, s1, sdir, d,
                        );
                        let bn = support_world_gpu(
                            model_u,
                            model_f,
                            work,
                            g2,
                            k2,
                            p2,
                            m2_at,
                            s2,
                            sdir.scale(-1.0f32),
                            d,
                        );
                        v3 = an.sub(bn);
                        a3_s = an;
                        b3_s = bn;
                        let tv = v1;
                        v1 = v2;
                        v2 = tv;
                        let ta = a1_s;
                        a1_s = a2_s;
                        a2_s = ta;
                        let tb = b1_s;
                        b1_s = b2_s;
                        b2_s = tb;
                    } else if v2.cross(v3).dot(v0) < 0.0f32 {
                        let sdir = n_23;
                        let an = support_world_gpu(
                            model_u, model_f, work, g1, k1, p1, m1_at, s1, sdir, d,
                        );
                        let bn = support_world_gpu(
                            model_u,
                            model_f,
                            work,
                            g2,
                            k2,
                            p2,
                            m2_at,
                            s2,
                            sdir.scale(-1.0f32),
                            d,
                        );
                        v1 = an.sub(bn);
                        a1_s = an;
                        b1_s = bn;
                        let tv = v2;
                        v2 = v3;
                        v3 = tv;
                        let ta = a2_s;
                        a2_s = a3_s;
                        a3_s = ta;
                        let tb = b2_s;
                        b2_s = b3_s;
                        b3_s = tb;
                    } else if v3.cross(v1).dot(v0) < 0.0f32 {
                        let sdir = n_31;
                        let an = support_world_gpu(
                            model_u, model_f, work, g1, k1, p1, m1_at, s1, sdir, d,
                        );
                        let bn = support_world_gpu(
                            model_u,
                            model_f,
                            work,
                            g2,
                            k2,
                            p2,
                            m2_at,
                            s2,
                            sdir.scale(-1.0f32),
                            d,
                        );
                        v2 = an.sub(bn);
                        a2_s = an;
                        b2_s = bn;
                        let tv = v3;
                        v3 = v1;
                        v1 = tv;
                        let ta = a3_s;
                        a3_s = a1_s;
                        a1_s = ta;
                        let tb = b3_s;
                        b3_s = b1_s;
                        b1_s = tb;
                    } else {
                        portal_ok = true;
                        break;
                    }
                    p_iter += 1;
                }

                if portal_ok {
                    // Phase 2: refine portal toward boundary (up to 16 iterations).
                    let mut hit = false;
                    let mut hit_n = Vec3::new(0.0f32, 0.0f32, 1.0f32);
                    let mut hit_depth = 0.0f32;
                    let mut r_iter = 0usize;
                    while r_iter < 16 {
                        let mut n_raw = v2.sub(v1).cross(v3.sub(v1));
                        let n_len = n_raw.dot(n_raw).sqrt();
                        if n_len < 1e-12f32 {
                            break;
                        }
                        if n_raw.dot(v1.sub(v0)) < 0.0f32 {
                            n_raw = n_raw.scale(-1.0f32);
                        }
                        let n_hat = n_raw.div(n_len);
                        let depth = n_hat.dot(v1);
                        if depth >= 0.0f32 {
                            hit = true;
                            hit_n = n_hat;
                            hit_depth = depth;
                        }
                        let a4 = support_world_gpu(
                            model_u, model_f, work, g1, k1, p1, m1_at, s1, n_hat, d,
                        );
                        let b4 = support_world_gpu(
                            model_u,
                            model_f,
                            work,
                            g2,
                            k2,
                            p2,
                            m2_at,
                            s2,
                            n_hat.scale(-1.0f32),
                            d,
                        );
                        let v4 = a4.sub(b4);
                        let ext = v4.dot(n_hat);
                        if ext < 0.0f32 {
                            hit = false;
                            break;
                        }
                        if ext - depth < 1e-5f32 {
                            hit = true;
                            hit_n = n_hat;
                            hit_depth = depth;
                            break;
                        }
                        // Replace portal vertex keeping origin inside sub-tetrahedron.
                        let x = v4.cross(v0);
                        if x.dot(v1) > 0.0f32 {
                            if x.dot(v2) > 0.0f32 {
                                v1 = v4;
                                a1_s = a4;
                                b1_s = b4;
                            } else {
                                v3 = v4;
                                a3_s = a4;
                                b3_s = b4;
                            }
                        } else if x.dot(v3) > 0.0f32 {
                            v2 = v4;
                            a2_s = a4;
                            b2_s = b4;
                        } else {
                            v1 = v4;
                            a1_s = a4;
                            b1_s = b4;
                        }
                        r_iter += 1;
                    }
                    if hit && hit_depth > 0.0f32 {
                        let b_1 = v2.sub(v0).cross(v3.sub(v0)).dot(hit_n);
                        let b_2 = v3.sub(v0).cross(v1.sub(v0)).dot(hit_n);
                        let b_3 = v1.sub(v0).cross(v2.sub(v0)).dot(hit_n);
                        let sum_b = b_1 + b_2 + b_3;
                        let mut pos = p1.add(p2).scale(0.5f32);
                        if f32::abs(sum_b) > 1e-10f32 {
                            let inv_s = 1.0f32 / sum_b;
                            let pa = a1_s
                                .scale(b_1 * inv_s)
                                .add(a2_s.scale(b_2 * inv_s))
                                .add(a3_s.scale(b_3 * inv_s));
                            let pb = b1_s
                                .scale(b_1 * inv_s)
                                .add(b2_s.scale(b_2 * inv_s))
                                .add(b3_s.scale(b_3 * inv_s));
                            pos = pa.add(pb).scale(0.5f32);
                        }
                        ncon = emit_contact(
                            work,
                            base,
                            ncon,
                            pair_idx,
                            out_b1,
                            out_b2,
                            pos,
                            hit_n.scale(n_sign),
                            -hit_depth,
                            d,
                        );
                    }
                }
            }
        }
    }
    ncon
}

/// Stage up to 4 contacts per lane into `work[w_row_j + (lane*4 + local_n)*10..+10]`
/// during a 32-lane parallel narrowphase wave.
///
/// Encoding: `ncon = (lane << 3) | local_n` (`local_n <= 4 < 8`), so `ncon >> 3`
/// always identifies the owning lane without altering existing narrowphase call sites.
#[cube]
pub(super) fn emit_contact(
    work: &mut [f32],
    base: usize,
    ncon: usize,
    pair_idx: usize,
    b1: usize,
    b2: usize,
    pos: Vec3,
    normal: Vec3,
    dist: f32,
    #[comptime] d: ForestDims,
) -> usize {
    let mut next_ncon = 0usize;
    next_ncon = ncon;
    let local_n = ncon & 7usize;
    if local_n < 4usize {
        let lane_id = ncon >> 3usize;
        let at = base + d.w_row_j + (lane_id * 4 + local_n) * 10;
        pos.store(work, at);
        normal.store(work, at + 3);
        work[at + 6] = dist;
        work[at + 7] = pair_idx as f32;
        work[at + 8] = b1 as f32;
        work[at + 9] = b2 as f32;
        next_ncon = ncon + 1;
    }
    next_ncon
}
