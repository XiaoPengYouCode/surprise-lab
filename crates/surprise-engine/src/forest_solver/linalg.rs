//! Small 3x3/spatial GPU math helpers and 32-lane sparse/dense Cholesky linear algebra.

use cubecl::prelude::*;
use surprise_kernel::math::{Quat, Vec3};

use super::dims::{ForestDims, JTYPE_BALL, JTYPE_FREE, NONE_U32};

// ---------- Small GPU math helpers ----------

#[cube]
pub(super) fn store_mat3_from_quat(q: Quat, out: &mut [f32], at: usize) {
    let xx = q.x * q.x;
    let yy = q.y * q.y;
    let zz = q.z * q.z;
    let xy = q.x * q.y;
    let xz = q.x * q.z;
    let yz = q.y * q.z;
    let wx = q.w * q.x;
    let wy = q.w * q.y;
    let wz = q.w * q.z;
    out[at] = 1.0 - 2.0 * (yy + zz);
    out[at + 1] = 2.0 * (xy - wz);
    out[at + 2] = 2.0 * (xz + wy);
    out[at + 3] = 2.0 * (xy + wz);
    out[at + 4] = 1.0 - 2.0 * (xx + zz);
    out[at + 5] = 2.0 * (yz - wx);
    out[at + 6] = 2.0 * (xz - wy);
    out[at + 7] = 2.0 * (yz + wx);
    out[at + 8] = 1.0 - 2.0 * (xx + yy);
}

#[cube]
pub(super) fn mat3_col(m: &mut [f32], at: usize, col: usize) -> Vec3 {
    Vec3::new(m[at + col], m[at + 3 + col], m[at + 6 + col])
}

#[cube]
pub(super) fn mat3_mul_vec(m: &mut [f32], at: usize, v: Vec3) -> Vec3 {
    Vec3::new(
        m[at] * v.x + m[at + 1] * v.y + m[at + 2] * v.z,
        m[at + 3] * v.x + m[at + 4] * v.y + m[at + 5] * v.z,
        m[at + 6] * v.x + m[at + 7] * v.y + m[at + 8] * v.z,
    )
}

#[cube]
pub(super) fn mat3_tmul_vec(m: &mut [f32], at: usize, v: Vec3) -> Vec3 {
    Vec3::new(
        m[at] * v.x + m[at + 3] * v.y + m[at + 6] * v.z,
        m[at + 1] * v.x + m[at + 4] * v.y + m[at + 7] * v.z,
        m[at + 2] * v.x + m[at + 5] * v.y + m[at + 8] * v.z,
    )
}

#[cube]
pub(super) fn spatial_origin_q(mat: &mut [f32], q_off: usize, #[comptime] d: ForestDims) -> Vec3 {
    if d.has_free_root {
        Vec3::load_mut(mat, q_off + d.root_free_qadr)
    } else {
        Vec3::zero()
    }
}

#[cube]
pub(super) fn spatial_origin_work(
    work: &mut [f32],
    base: usize,
    #[comptime] d: ForestDims,
) -> Vec3 {
    if d.has_free_root {
        Vec3::load_mut(work, base + d.w_xpos + 3)
    } else {
        Vec3::zero()
    }
}

#[cube]
pub(super) fn cross_motion_store(work: &mut [f32], a_at: usize, b_at: usize, dst_at: usize) {
    let wa = Vec3::new(work[a_at], work[a_at + 1], work[a_at + 2]);
    let va = Vec3::new(work[a_at + 3], work[a_at + 4], work[a_at + 5]);
    let wb = Vec3::new(work[b_at], work[b_at + 1], work[b_at + 2]);
    let vb = Vec3::new(work[b_at + 3], work[b_at + 4], work[b_at + 5]);
    let w = wa.cross(wb);
    let v = wa.cross(vb).add(va.cross(wb));
    w.store(work, dst_at);
    v.store(work, dst_at + 3);
}

/// Exact zero-fill-in leaves-first tree `L^T D L` factorization (`mj_factorM`)
/// over CSR lower triangle (`crate::layout::SparsePattern`) in on-chip `Shared<[f32]>`.
///
/// Eliminating leaves-to-root (`i = nv-1..0`) has mathematically ZERO fill-in on
/// arbitrary single-tree and multi-tree forests, and exploits the tree-prefix theorem:
/// for any strict ancestor `j` of `i`, `row(j)` (including diagonal `j`) is an exact
/// contiguous prefix of `row(i)`.
///
/// Storage after factorization:
/// - `mat[dst_at + diag_i] = D[i]` (diagonal pivot, clamped >= 1e-12)
/// - `mat[dst_at + p]      = L[i, j]` for off-diagonal `j < i` (unit-lower factor)
#[cube]
pub(super) fn sparse_chol_factor_32(
    model_u: &[u32],
    mat: &mut [f32],
    src_at: usize,
    dst_at: usize,
    lane: usize,
    #[comptime] d: ForestDims,
) {
    if src_at != dst_at {
        let mut p = lane;
        while p < d.nnz {
            mat[dst_at + p] = mat[src_at + p];
            p += 32;
        }
        sync_cube();
    }
    let mut step = 0usize;
    while step < d.nv {
        let i = d.nv - 1 - step;
        let rs = model_u[d.u_sp_row_ptr + i] as usize;
        let diag_idx = (model_u[d.u_sp_row_ptr + i + 1] as usize) - 1;
        let di = max(mat[dst_at + diag_idx], 1e-12f32);
        if lane == 0 {
            mat[dst_at + diag_idx] = di;
        }
        if rs < diag_idx {
            let inv_di = 1.0f32 / di;
            // Every ancestor `j = col_ind[p]` in `rs..diag_idx` is distinct, so
            // lanes update completely disjoint ancestor rows `js..je` with zero conflicts.
            let mut p = rs + lane;
            while p < diag_idx {
                let j = model_u[d.u_sp_col_ind + p] as usize;
                let js = model_u[d.u_sp_row_ptr + j] as usize;
                let je = model_u[d.u_sp_row_ptr + j + 1] as usize;
                let len_j = je - js;
                let scale = mat[dst_at + p] * inv_di;
                let mut t = 0usize;
                while t < len_j {
                    mat[dst_at + js + t] = mat[dst_at + js + t] - mat[dst_at + rs + t] * scale;
                    t += 1;
                }
                p += 32;
            }
            sync_cube();
            // Scale row `i` in-place; subsequent iterations `i' < i` never read row `i`,
            // so a single barrier after the loop suffices.
            let mut p = rs + lane;
            while p < diag_idx {
                mat[dst_at + p] = mat[dst_at + p] * inv_di;
                p += 32;
            }
        }
        step += 1;
    }
    sync_cube();
}

/// Exact `O(nnz)` 32-lane tree `L^T D L x = rhs` solve (`mj_solveM`)
/// using the CSR leaves-first factor produced by [`sparse_chol_factor_32`].
///
/// For `nv <= 64` (1 register per lane when `nv <= 32`, 2 registers when `32 < nv <= 64`),
/// the solution vector stays resident in registers across all 3 passes and communicates
/// via 1-cycle uniform `plane_shuffle`, collapsing `2 * max_dof_depth + 2` barriers down to 1.
#[cube]
pub(super) fn sparse_chol_solve_32(
    model_u: &[u32],
    mat: &mut [f32],
    chol_at: usize,
    rhs_at: usize,
    out_at: usize,
    lane: usize,
    #[comptime] d: ForestDims,
) {
    if d.nv <= 32usize {
        let mut y0 = 0.0f32;
        let mut inv_d0 = 0.0f32;
        if lane < d.nv {
            y0 = mat[rhs_at + lane];
            let diag0 = (model_u[d.u_sp_row_ptr + lane + 1] as usize) - 1;
            inv_d0 = 1.0f32 / mat[chol_at + diag0];
        }
        // 1. Solve L^T y = rhs (leaves-to-root, uniform across all 32 lanes, 0 barriers).
        let mut step = 0usize;
        while step < d.nv {
            let i = d.nv - 1 - step;
            let rs = model_u[d.u_sp_row_ptr + i] as usize;
            let diag_i = (model_u[d.u_sp_row_ptr + i + 1] as usize) - 1;
            if rs < diag_i {
                let yi = plane_shuffle(y0, i as u32);
                if lane < i {
                    let p = model_u[d.u_sp_csr_map + i * d.nv + lane];
                    if p != NONE_U32 {
                        y0 -= mat[chol_at + (p as usize)] * yi;
                    }
                }
            }
            step += 1;
        }
        // 2. Solve D z = y (register-only, 0 barriers).
        y0 *= inv_d0;
        // 3. Solve L x = z (root-to-leaves, uniform across all 32 lanes, 0 barriers).
        let mut j = 0usize;
        while j < d.nv {
            if model_u[d.u_sp_desc_ptr + j] < model_u[d.u_sp_desc_ptr + j + 1] {
                let xj = plane_shuffle(y0, j as u32);
                if lane > j && lane < d.nv {
                    let p = model_u[d.u_sp_csr_map + j * d.nv + lane];
                    if p != NONE_U32 {
                        y0 -= mat[chol_at + (p as usize)] * xj;
                    }
                }
            }
            j += 1;
        }
        if lane < d.nv {
            mat[out_at + lane] = y0;
        }
        sync_cube();
    } else if d.nv <= 64usize {
        let lane1 = lane + 32usize;
        let mut y0 = mat[rhs_at + lane];
        let diag0 = (model_u[d.u_sp_row_ptr + lane + 1] as usize) - 1;
        let inv_d0 = 1.0f32 / mat[chol_at + diag0];
        let mut y1 = 0.0f32;
        let mut inv_d1 = 0.0f32;
        if lane1 < d.nv {
            y1 = mat[rhs_at + lane1];
            let diag1 = (model_u[d.u_sp_row_ptr + lane1 + 1] as usize) - 1;
            inv_d1 = 1.0f32 / mat[chol_at + diag1];
        }
        // 1a. L^T y = rhs for upper block i = nv-1..32.
        let hi_cnt = d.nv - 32usize;
        let mut step = 0usize;
        while step < hi_cnt {
            let i = d.nv - 1 - step;
            let rs = model_u[d.u_sp_row_ptr + i] as usize;
            let diag_i = (model_u[d.u_sp_row_ptr + i + 1] as usize) - 1;
            if rs < diag_i {
                let yi = plane_shuffle(y1, (i - 32usize) as u32);
                let row_off = d.u_sp_csr_map + i * d.nv;
                let p0 = model_u[row_off + lane];
                if p0 != NONE_U32 {
                    y0 -= mat[chol_at + (p0 as usize)] * yi;
                }
                if lane1 < i {
                    let p1 = model_u[row_off + lane1];
                    if p1 != NONE_U32 {
                        y1 -= mat[chol_at + (p1 as usize)] * yi;
                    }
                }
            }
            step += 1;
        }
        // 1b. L^T y = rhs for lower block i = 31..0 (y1 is untouched since lane1 >= 32 > i).
        let mut step = 0usize;
        while step < 32usize {
            let i = 31usize - step;
            let rs = model_u[d.u_sp_row_ptr + i] as usize;
            let diag_i = (model_u[d.u_sp_row_ptr + i + 1] as usize) - 1;
            if rs < diag_i {
                let yi = plane_shuffle(y0, i as u32);
                if lane < i {
                    let p0 = model_u[d.u_sp_csr_map + i * d.nv + lane];
                    if p0 != NONE_U32 {
                        y0 -= mat[chol_at + (p0 as usize)] * yi;
                    }
                }
            }
            step += 1;
        }
        // 2. Solve D z = y.
        y0 *= inv_d0;
        y1 *= inv_d1;
        // 3a. L x = z for lower block j = 0..32.
        let mut j = 0usize;
        while j < 32usize {
            if model_u[d.u_sp_desc_ptr + j] < model_u[d.u_sp_desc_ptr + j + 1] {
                let xj = plane_shuffle(y0, j as u32);
                let row_off = d.u_sp_csr_map + j * d.nv;
                if lane > j {
                    let p0 = model_u[row_off + lane];
                    if p0 != NONE_U32 {
                        y0 -= mat[chol_at + (p0 as usize)] * xj;
                    }
                }
                if lane1 < d.nv {
                    let p1 = model_u[row_off + lane1];
                    if p1 != NONE_U32 {
                        y1 -= mat[chol_at + (p1 as usize)] * xj;
                    }
                }
            }
            j += 1;
        }
        // 3b. L x = z for upper block j = 32..nv (y0 is untouched since lane < 32 <= j).
        let mut j = 32usize;
        while j < d.nv {
            if model_u[d.u_sp_desc_ptr + j] < model_u[d.u_sp_desc_ptr + j + 1] {
                let xj = plane_shuffle(y1, (j - 32usize) as u32);
                if lane1 > j && lane1 < d.nv {
                    let p1 = model_u[d.u_sp_csr_map + j * d.nv + lane1];
                    if p1 != NONE_U32 {
                        y1 -= mat[chol_at + (p1 as usize)] * xj;
                    }
                }
            }
            j += 1;
        }
        mat[out_at + lane] = y0;
        if lane1 < d.nv {
            mat[out_at + lane1] = y1;
        }
        sync_cube();
    } else {
        let mut i = lane;
        while i < d.nv {
            mat[out_at + i] = mat[rhs_at + i];
            i += 32;
        }
        sync_cube();
        // 1. Solve L^T y = rhs (level-by-level leaves-to-root).
        let mut step = 1usize;
        while step <= d.max_dof_depth {
            let lv = d.max_dof_depth - step;
            let ls = model_u[d.u_dof_lvl_ptr + lv] as usize;
            let le = model_u[d.u_dof_lvl_ptr + lv + 1] as usize;
            let mut idx = ls + lane;
            while idx < le {
                let j = model_u[d.u_dof_lvl_ids + idx] as usize;
                let ds = model_u[d.u_sp_desc_ptr + j] as usize;
                let de = model_u[d.u_sp_desc_ptr + j + 1] as usize;
                let mut yj = mat[out_at + j];
                let mut q = ds;
                while q < de {
                    let desc = model_u[d.u_sp_desc_ind + q] as usize;
                    let csr = model_u[d.u_sp_desc_csr + q] as usize;
                    yj -= mat[chol_at + csr] * mat[out_at + desc];
                    q += 1;
                }
                mat[out_at + j] = yj;
                idx += 32;
            }
            sync_cube();
            step += 1;
        }
        // 2. Solve D z = y.
        let mut i = lane;
        while i < d.nv {
            let diag_idx = (model_u[d.u_sp_row_ptr + i + 1] as usize) - 1;
            mat[out_at + i] = mat[out_at + i] / mat[chol_at + diag_idx];
            i += 32;
        }
        sync_cube();
        // 3. Solve L x = z (level-by-level root-to-leaves).
        let mut lv = 1usize;
        while lv <= d.max_dof_depth {
            let ls = model_u[d.u_dof_lvl_ptr + lv] as usize;
            let le = model_u[d.u_dof_lvl_ptr + lv + 1] as usize;
            let mut idx = ls + lane;
            while idx < le {
                let i = model_u[d.u_dof_lvl_ids + idx] as usize;
                let rs = model_u[d.u_sp_row_ptr + i] as usize;
                let diag_idx = (model_u[d.u_sp_row_ptr + i + 1] as usize) - 1;
                let mut xi = mat[out_at + i];
                let mut p = rs;
                while p < diag_idx {
                    let j = model_u[d.u_sp_col_ind + p] as usize;
                    xi -= mat[chol_at + p] * mat[out_at + j];
                    p += 1;
                }
                mat[out_at + i] = xi;
                idx += 32;
            }
            sync_cube();
            lv += 1;
        }
    }
}

/// 32-lane parallel symmetric tree-sparse matrix-vector product `y = M_sp * x`.
#[cube]
pub(super) fn sparse_matvec_32(
    model_u: &[u32],
    mat: &mut [f32],
    sp_at: usize,
    x_at: usize,
    y_at: usize,
    lane: usize,
    #[comptime] d: ForestDims,
) {
    let mut i = lane;
    while i < d.nv {
        let rs = model_u[d.u_sp_row_ptr + i] as usize;
        let re = model_u[d.u_sp_row_ptr + i + 1] as usize;
        let mut sum = 0.0f32;
        let mut p = rs;
        while p < re {
            let j = model_u[d.u_sp_col_ind + p] as usize;
            sum += mat[sp_at + p] * mat[x_at + j];
            p += 1;
        }
        let ds = model_u[d.u_sp_desc_ptr + i] as usize;
        let de = model_u[d.u_sp_desc_ptr + i + 1] as usize;
        let mut q = ds;
        while q < de {
            let child = model_u[d.u_sp_desc_ind + q] as usize;
            let csr_idx = model_u[d.u_sp_desc_csr + q] as usize;
            sum += mat[sp_at + csr_idx] * mat[x_at + child];
            q += 1;
        }
        mat[y_at + i] = sum;
        i += 32;
    }
    sync_cube();
}

/// 32-lane parallel scatter of symmetric tree-sparse `M_sp` into packed
/// lower-triangular `H` (`nv * (nv + 1) / 2`), zeroing all other entries of `H`.
#[cube]
pub(super) fn scatter_sparse_to_hess_32(
    model_u: &[u32],
    mat: &mut [f32],
    sp_at: usize,
    h_at: usize,
    lane: usize,
    #[comptime] d: ForestDims,
) {
    let total = (d.nv * (d.nv + 1)) >> 1usize;
    let mut idx = lane;
    while idx < total {
        mat[h_at + idx] = 0.0f32;
        idx += 32;
    }
    sync_cube();
    let mut i = lane;
    while i < d.nv {
        let row_i = (i * (i + 1)) >> 1usize;
        let rs = model_u[d.u_sp_row_ptr + i] as usize;
        let re = model_u[d.u_sp_row_ptr + i + 1] as usize;
        let mut p = rs;
        while p < re {
            let j = model_u[d.u_sp_col_ind + p] as usize;
            mat[h_at + row_i + j] = mat[sp_at + p];
            p += 1;
        }
        i += 32;
    }
    sync_cube();
}

/// 32-lane zero-barrier rank-1 update `H += dw * j * j^T` into packed lower-triangular `H`
/// from already-loaded Jacobian registers `(j0, j1)` when `nv <= 64`.
#[cube]
pub(super) fn hess_add_rank1_regs_32(
    mat: &mut [f32],
    h_at: usize,
    dw: f32,
    j0: f32,
    j1: f32,
    lane: usize,
    #[comptime] nv: usize,
) {
    let bit = 1u32 << (lane as u32);
    if nv <= 32usize {
        let mut b0 = 0u32;
        if j0 != 0.0f32 {
            b0 = bit;
        }
        let mut mask0 = plane_sum(b0);
        let row0 = (lane * (lane + 1)) >> 1usize;
        let wj0 = dw * j0;
        while mask0 != 0u32 {
            let j_u32 = mask0.trailing_zeros();
            let j = j_u32 as usize;
            let jj = plane_shuffle(j0, j_u32);
            if wj0 != 0.0f32 && j <= lane {
                mat[h_at + row0 + j] = mat[h_at + row0 + j] + wj0 * jj;
            }
            mask0 &= mask0 - 1u32;
        }
    } else {
        let lane1 = lane + 32usize;
        let mut b0 = 0u32;
        if j0 != 0.0f32 {
            b0 = bit;
        }
        let mut b1 = 0u32;
        if j1 != 0.0f32 {
            b1 = bit;
        }
        let mut mask0 = plane_sum(b0);
        let mut mask1 = plane_sum(b1);
        let row0 = (lane * (lane + 1)) >> 1usize;
        let row1 = (lane1 * (lane1 + 1)) >> 1usize;
        let wj0 = dw * j0;
        let wj1 = dw * j1;
        while mask0 != 0u32 {
            let j_u32 = mask0.trailing_zeros();
            let j = j_u32 as usize;
            let jj = plane_shuffle(j0, j_u32);
            if wj0 != 0.0f32 && j <= lane {
                mat[h_at + row0 + j] = mat[h_at + row0 + j] + wj0 * jj;
            }
            if wj1 != 0.0f32 {
                mat[h_at + row1 + j] = mat[h_at + row1 + j] + wj1 * jj;
            }
            mask0 &= mask0 - 1u32;
        }
        while mask1 != 0u32 {
            let off_u32 = mask1.trailing_zeros();
            let j = 32usize + (off_u32 as usize);
            let jj = plane_shuffle(j1, off_u32);
            if wj1 != 0.0f32 && j <= lane1 {
                mat[h_at + row1 + j] = mat[h_at + row1 + j] + wj1 * jj;
            }
            mask1 &= mask1 - 1u32;
        }
    }
}

/// 32-lane rank-1 update `H += dw * j * j^T` from `work[j_at..j_at+nv]`.
/// Uses register + `plane_shuffle` with 0 barriers for `nv <= 64`, falling back to
/// `m_row_buf` for `nv > 64`.
#[cube]
pub(super) fn hess_add_rank1_32(
    work: &mut [f32],
    j_at: usize,
    dw: f32,
    mat: &mut [f32],
    h_at: usize,
    row_buf_at: usize,
    lane: usize,
    #[comptime] nv: usize,
) {
    if nv <= 32usize {
        let mut j0 = 0.0f32;
        if lane < nv {
            j0 = work[j_at + lane];
        }
        hess_add_rank1_regs_32(mat, h_at, dw, j0, 0.0f32, lane, nv);
    } else if nv <= 64usize {
        let j0 = work[j_at + lane];
        let lane1 = lane + 32usize;
        let mut j1 = 0.0f32;
        if lane1 < nv {
            j1 = work[j_at + lane1];
        }
        hess_add_rank1_regs_32(mat, h_at, dw, j0, j1, lane, nv);
    } else {
        let mut k = lane;
        while k < nv {
            mat[row_buf_at + k] = work[j_at + k];
            k += 32;
        }
        sync_cube();
        let mut i = lane;
        while i < nv {
            let ji = mat[row_buf_at + i];
            if ji != 0.0f32 {
                let row_i = (i * (i + 1)) >> 1usize;
                let wji = dw * ji;
                let mut j = 0usize;
                while j <= i {
                    let jj = mat[row_buf_at + j];
                    if jj != 0.0f32 {
                        mat[h_at + row_i + j] = mat[h_at + row_i + j] + wji * jj;
                    }
                    j += 1;
                }
            }
            i += 32;
        }
        sync_cube();
    }
}

/// 32-lane parallel in-place packed lower-triangular Cholesky `H -> L` in `Shared<[f32]>`.
/// Entry `(i, j)` (`j <= i`) lives at `h_at + ((i * (i + 1)) >> 1) + j`, cutting Shared
/// memory usage nearly in half to keep Apple Silicon threadgroup occupancy maximal.
///
/// For `nv <= 32`, lane `l` permanently owns row `l` (1 register `c0`), so every `H[row, col]`
/// read/write is lane-private and cross-lane communication (`inv_d`, `L[k, j]`) uses uniform
/// `plane_shuffle` — collapsing `~2 * nv` barriers down to 1. For `nv > 32`, the compact
/// sparse-skipping Shared path is used to preserve Apple Silicon register occupancy.
#[cube]
pub(super) fn chol_factor_32(
    mat: &mut [f32],
    h_at: usize,
    _aux_at: usize,
    lane: usize,
    #[comptime] nv: usize,
) {
    if nv <= 32usize {
        let row0 = (lane * (lane + 1)) >> 1usize;
        let mut j = 0usize;
        while j < nv {
            let mut inv_d_local = 0.0f32;
            if lane == j {
                let diag = max(mat[h_at + row0 + j], 1e-12f32).sqrt();
                mat[h_at + row0 + j] = diag;
                inv_d_local = 1.0f32 / diag;
            }
            let inv_d = plane_shuffle(inv_d_local, j as u32);
            let mut c0 = 0.0f32;
            let mut col_nz = 0.0f32;
            if lane > j && lane < nv {
                c0 = mat[h_at + row0 + j] * inv_d;
                mat[h_at + row0 + j] = c0;
                if c0 != 0.0f32 {
                    col_nz = 1.0f32;
                }
            }
            if plane_sum(col_nz) > 0.5f32 {
                let mut k = j + 1;
                while k < nv {
                    let lkj = plane_shuffle(c0, k as u32);
                    if lkj != 0.0f32 && c0 != 0.0f32 && k <= lane {
                        mat[h_at + row0 + k] = mat[h_at + row0 + k] - c0 * lkj;
                    }
                    k += 1;
                }
            }
            j += 1;
        }
        sync_cube();
    } else if nv <= 64usize {
        let bit = 1u32 << (lane as u32);
        let lo_mask = 0xffff_ffffu32 >> (31u32 - (lane as u32));
        let mut j = 0usize;
        while j < nv {
            let diag_idx = ((j * (j + 1)) >> 1usize) + j;
            let diag = max(mat[h_at + diag_idx], 1e-12f32).sqrt();
            let inv_d = 1.0f32 / diag;
            if lane == 0 {
                mat[h_at + diag_idx] = diag;
            }
            let i0 = j + 1 + lane;
            let mut b0 = 0u32;
            if i0 < nv {
                let row_i = (i0 * (i0 + 1)) >> 1usize;
                let v = mat[h_at + row_i + j] * inv_d;
                mat[h_at + row_i + j] = v;
                if v != 0.0f32 {
                    b0 = bit;
                }
            }
            let i1 = i0 + 32usize;
            let mut b1 = 0u32;
            if i1 < nv {
                let row_i = (i1 * (i1 + 1)) >> 1usize;
                let v = mat[h_at + row_i + j] * inv_d;
                mat[h_at + row_i + j] = v;
                if v != 0.0f32 {
                    b1 = bit;
                }
            }
            let mask0 = plane_sum(b0);
            let mask1 = plane_sum(b1);
            if (mask0 | mask1) != 0u32 {
                sync_cube();
                if i0 < nv {
                    let row_i = (i0 * (i0 + 1)) >> 1usize;
                    let lij = mat[h_at + row_i + j];
                    if lij != 0.0f32 {
                        let mut m = mask0 & lo_mask;
                        while m != 0u32 {
                            let k = j + 1 + (m.trailing_zeros() as usize);
                            let row_k = (k * (k + 1)) >> 1usize;
                            mat[h_at + row_i + k] =
                                mat[h_at + row_i + k] - lij * mat[h_at + row_k + j];
                            m &= m - 1u32;
                        }
                    }
                }
                if i1 < nv {
                    let row_i = (i1 * (i1 + 1)) >> 1usize;
                    let lij = mat[h_at + row_i + j];
                    if lij != 0.0f32 {
                        let mut m = mask0;
                        while m != 0u32 {
                            let k = j + 1 + (m.trailing_zeros() as usize);
                            let row_k = (k * (k + 1)) >> 1usize;
                            mat[h_at + row_i + k] =
                                mat[h_at + row_i + k] - lij * mat[h_at + row_k + j];
                            m &= m - 1u32;
                        }
                        let mut m1 = mask1 & lo_mask;
                        while m1 != 0u32 {
                            let k = j + 33 + (m1.trailing_zeros() as usize);
                            let row_k = (k * (k + 1)) >> 1usize;
                            mat[h_at + row_i + k] =
                                mat[h_at + row_i + k] - lij * mat[h_at + row_k + j];
                            m1 &= m1 - 1u32;
                        }
                    }
                }
                sync_cube();
            }
            j += 1;
        }
        sync_cube();
    } else {
        let mut j = 0usize;
        while j < nv {
            let diag_idx = ((j * (j + 1)) >> 1usize) + j;
            let diag = max(mat[h_at + diag_idx], 1e-12f32).sqrt();
            let inv_d = 1.0f32 / diag;
            if lane == 0 {
                mat[h_at + diag_idx] = diag;
            }
            let mut col_nz = 0.0f32;
            let mut i = j + 1 + lane;
            while i < nv {
                let row_i = (i * (i + 1)) >> 1usize;
                let v = mat[h_at + row_i + j] * inv_d;
                mat[h_at + row_i + j] = v;
                if v != 0.0f32 {
                    col_nz = 1.0f32;
                }
                i += 32;
            }
            if plane_sum(col_nz) > 0.5f32 {
                sync_cube();
                let mut i = j + 1 + lane;
                while i < nv {
                    let row_i = (i * (i + 1)) >> 1usize;
                    let lij = mat[h_at + row_i + j];
                    if lij != 0.0f32 {
                        let mut k = j + 1;
                        while k <= i {
                            let row_k = (k * (k + 1)) >> 1usize;
                            let lkj = mat[h_at + row_k + j];
                            if lkj != 0.0f32 {
                                mat[h_at + row_i + k] = mat[h_at + row_i + k] - lij * lkj;
                            }
                            k += 1;
                        }
                    }
                    i += 32;
                }
                sync_cube();
            } else {
                sync_cube();
            }
            j += 1;
        }
    }
}

/// 32-lane parallel packed lower-triangular solve `L L^T x = rhs` in `Shared<[f32]>`.
///
/// For `nv <= 64`, `y`/`x` stays in lane registers (`y0`, `y1`) across both forward and
/// coalesced column-wise backward substitution via uniform `plane_shuffle`, collapsing
/// `2 * nv + 1` barriers down to 1.
#[cube]
pub(super) fn chol_solve_32(
    mat: &mut [f32],
    l_at: usize,
    rhs_at: usize,
    out_at: usize,
    lane: usize,
    #[comptime] nv: usize,
) {
    if nv <= 32usize {
        let row0 = (lane * (lane + 1)) >> 1usize;
        let mut y0 = 0.0f32;
        let mut inv_d0 = 0.0f32;
        if lane < nv {
            y0 = mat[rhs_at + lane];
            inv_d0 = 1.0f32 / mat[l_at + row0 + lane];
        }
        // Forward substitution L y = rhs (0 barriers).
        let mut j = 0usize;
        while j < nv {
            let yj = plane_shuffle(y0 * inv_d0, j as u32);
            if lane == j {
                y0 = yj;
            } else if lane > j && lane < nv {
                y0 -= mat[l_at + row0 + j] * yj;
            }
            j += 1;
        }
        // Coalesced column-wise backward substitution L^T x = y (0 barriers, 0 plane_sum).
        let mut step = 0usize;
        while step < nv {
            let j = nv - 1 - step;
            let xj = plane_shuffle(y0 * inv_d0, j as u32);
            let row_j = (j * (j + 1)) >> 1usize;
            if lane == j {
                y0 = xj;
            } else if lane < j {
                y0 -= mat[l_at + row_j + lane] * xj;
            }
            step += 1;
        }
        if lane < nv {
            mat[out_at + lane] = y0;
        }
        sync_cube();
    } else if nv <= 64usize {
        let lane1 = lane + 32usize;
        let row0 = (lane * (lane + 1)) >> 1usize;
        let row1 = (lane1 * (lane1 + 1)) >> 1usize;
        let mut y0 = mat[rhs_at + lane];
        let inv_d0 = 1.0f32 / mat[l_at + row0 + lane];
        let mut y1 = 0.0f32;
        let mut inv_d1 = 0.0f32;
        if lane1 < nv {
            y1 = mat[rhs_at + lane1];
            inv_d1 = 1.0f32 / mat[l_at + row1 + lane1];
        }
        // Forward substitution L y = rhs: j = 0..32 then j = 32..nv (0 barriers).
        let mut j = 0usize;
        while j < 32usize {
            let yj = plane_shuffle(y0 * inv_d0, j as u32);
            if lane == j {
                y0 = yj;
            } else if lane > j {
                y0 -= mat[l_at + row0 + j] * yj;
            }
            if lane1 < nv {
                y1 -= mat[l_at + row1 + j] * yj;
            }
            j += 1;
        }
        let mut j = 32usize;
        while j < nv {
            let yj = plane_shuffle(y1 * inv_d1, (j - 32usize) as u32);
            if lane1 == j {
                y1 = yj;
            } else if lane1 > j && lane1 < nv {
                y1 -= mat[l_at + row1 + j] * yj;
            }
            j += 1;
        }
        // Coalesced column-wise backward substitution L^T x = y: j = nv-1..32 then j = 31..0.
        let hi_cnt = nv - 32usize;
        let mut step = 0usize;
        while step < hi_cnt {
            let j = nv - 1 - step;
            let xj = plane_shuffle(y1 * inv_d1, (j - 32usize) as u32);
            let row_j = (j * (j + 1)) >> 1usize;
            y0 -= mat[l_at + row_j + lane] * xj;
            if lane1 == j {
                y1 = xj;
            } else if lane1 < j {
                y1 -= mat[l_at + row_j + lane1] * xj;
            }
            step += 1;
        }
        let mut step = 0usize;
        while step < 32usize {
            let j = 31usize - step;
            let xj = plane_shuffle(y0 * inv_d0, j as u32);
            let row_j = (j * (j + 1)) >> 1usize;
            if lane == j {
                y0 = xj;
            } else if lane < j {
                y0 -= mat[l_at + row_j + lane] * xj;
            }
            step += 1;
        }
        mat[out_at + lane] = y0;
        if lane1 < nv {
            mat[out_at + lane1] = y1;
        }
        sync_cube();
    } else {
        let mut i = lane;
        while i < nv {
            mat[out_at + i] = mat[rhs_at + i];
            i += 32;
        }
        sync_cube();
        // Forward substitution L y = rhs (1 barrier per column).
        let mut j = 0usize;
        while j < nv {
            let diag_idx = ((j * (j + 1)) >> 1usize) + j;
            let yj = mat[out_at + j] / mat[l_at + diag_idx];
            if lane == 0 {
                mat[out_at + j] = yj;
            }
            let mut i = j + 1 + lane;
            while i < nv {
                let row_i = (i * (i + 1)) >> 1usize;
                mat[out_at + i] = mat[out_at + i] - mat[l_at + row_i + j] * yj;
                i += 32;
            }
            sync_cube();
            j += 1;
        }
        // Backward substitution L^T x = y (row-oriented with warp plane_sum).
        let mut step = 0usize;
        while step < nv {
            let j = nv - 1 - step;
            let mut partial = 0.0f32;
            let mut i = j + 1 + lane;
            while i < nv {
                let row_i = (i * (i + 1)) >> 1usize;
                partial += mat[l_at + row_i + j] * mat[out_at + i];
                i += 32;
            }
            let s = plane_sum(partial);
            if lane == 0 {
                let diag_idx = ((j * (j + 1)) >> 1usize) + j;
                mat[out_at + j] = (mat[out_at + j] - s) / mat[l_at + diag_idx];
            }
            sync_cube();
            step += 1;
        }
    }
}

/// Evaluate MuJoCo's `solimp` impedance + `solref` `(k, b, imp)` stored as `(k, b, imp)`.
#[cube]
pub(super) fn joint_dof_width(jt: u32, #[comptime] has_ball: bool) -> usize {
    let mut w = 1usize;
    if jt == JTYPE_FREE {
        w = 6usize;
    } else if has_ball && jt == JTYPE_BALL {
        w = 3usize;
    }
    w
}
