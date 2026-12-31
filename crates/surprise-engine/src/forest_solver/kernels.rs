//! CubeCL Metal kernel entry points and host-side launch wrappers.

use crate::{Error, Result};
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::dims::ForestDims;
use super::forward::{
    integrate_qpos_32, run_forest_substep_integrate, run_forest_substep_newton,
    run_forest_substep_pre,
};
use super::pack::PackedForestModel;
use super::vjp::{run_forest_substep_vjp_pre, run_forest_substep_vjp_solve};
use super::vjp_rnea::run_forest_substep_vjp_rnea;

/// Stage 1 forward physics kernel (FK + CRBA + RNEA + narrowphase + constraint Jacobian).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn k_forest_step_pre(
    model_u: &[u32],
    model_f: &[f32],
    qpos_src: &[f32],
    qvel_src: &[f32],
    ctrl: &[f32],
    friction: &[f32],
    com: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat_fb: &mut [f32],
    tape_buf: &mut [f32],
    nw: u32,
    substep: u32,
    #[comptime] record: bool,
    #[comptime] d: ForestDims,
) {
    let w = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if w >= (nw as usize) {
        terminate!();
    }
    let q_off = w * d.nq;
    let v_off = w * d.nv;
    let mut shared_mem = Shared::<[f32]>::new_slice(d.sh_len_step_pre);
    let shared = shared_mem.as_mut_slice();
    if d.use_shared {
        let mut i = lane;
        while i < d.nq {
            shared[d.m_q_cur + i] = qpos_src[q_off + i];
            i += 32;
        }
        let mut i = lane;
        while i < d.nv {
            shared[d.m_v_cur + i] = qvel_src[v_off + i];
            i += 32;
        }
        sync_cube();
        run_forest_substep_pre(
            model_u, model_f, ctrl, friction, com, dr_params, work, shared, 0usize, tape_buf, w,
            lane, substep, record, d,
        );
    } else {
        let mat_base = w * d.mat_stride;
        let mut i = lane;
        while i < d.nq {
            mat_fb[mat_base + d.m_q_cur + i] = qpos_src[q_off + i];
            i += 32;
        }
        let mut i = lane;
        while i < d.nv {
            mat_fb[mat_base + d.m_v_cur + i] = qvel_src[v_off + i];
            i += 32;
        }
        sync_cube();
        run_forest_substep_pre(
            model_u, model_f, ctrl, friction, com, dr_params, work, mat_fb, mat_base, tape_buf, w,
            lane, substep, record, d,
        );
    }
}

/// Stage 2a forward physics kernel (warm-start + Primal Newton + Line Search + optional noslip).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn k_forest_step_newton(
    model_u: &[u32],
    model_f: &[f32],
    qvel_src: &[f32],
    warm_in: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat_fb: &mut [f32],
    warm_out: &mut [f32],
    nw: u32,
    #[comptime] from_out: bool,
    #[comptime] d: ForestDims,
) {
    let w = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if w >= (nw as usize) {
        terminate!();
    }
    let v_off = w * d.nv;
    let mut shared_mem = Shared::<[f32]>::new_slice(d.sh_len);
    let shared = shared_mem.as_mut_slice();
    if d.use_shared {
        let mut i = lane;
        while i < d.nv {
            shared[d.m_v_cur + i] = qvel_src[v_off + i];
            shared[d.m_wdir + i] = if from_out {
                warm_out[v_off + i]
            } else {
                warm_in[v_off + i]
            };
            i += 32;
        }
        sync_cube();
        run_forest_substep_newton(
            model_u, model_f, dr_params, work, shared, 0usize, w, lane, d,
        );
        let mut i = lane;
        while i < d.nv {
            warm_out[v_off + i] = shared[d.m_qacc + i];
            i += 32;
        }
    } else {
        let mat_base = w * d.mat_stride;
        let mut i = lane;
        while i < d.nv {
            mat_fb[mat_base + d.m_v_cur + i] = qvel_src[v_off + i];
            mat_fb[mat_base + d.m_wdir + i] = if from_out {
                warm_out[v_off + i]
            } else {
                warm_in[v_off + i]
            };
            i += 32;
        }
        sync_cube();
        run_forest_substep_newton(
            model_u, model_f, dr_params, work, mat_fb, mat_base, w, lane, d,
        );
        let mut i = lane;
        while i < d.nv {
            warm_out[v_off + i] = mat_fb[mat_base + d.m_qacc + i];
            i += 32;
        }
    }
}

/// Stage 2b forward physics kernel (`implicitfast` + Euler integration + contact forces + tape tail).
/// Allocates only `sh_len_step_pre` (`3,308 B` for G1 -> max 8 TG/core occupancy).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn k_forest_step_integrate(
    model_u: &[u32],
    model_f: &[f32],
    qpos_in: &[f32],
    qvel_in: &[f32],
    warm_out: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat_fb: &mut [f32],
    qpos_out: &mut [f32],
    qvel_out: &mut [f32],
    tape_buf: &mut [f32],
    contact_forces: &mut [f32],
    nw: u32,
    substep: u32,
    #[comptime] from_out: bool,
    #[comptime] record: bool,
    #[comptime] compute_contact_forces: bool,
    #[comptime] d: ForestDims,
) {
    let w = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if w >= (nw as usize) {
        terminate!();
    }
    let q_off = w * d.nq;
    let v_off = w * d.nv;
    let mut shared_mem = Shared::<[f32]>::new_slice(d.sh_len_step_pre);
    let shared = shared_mem.as_mut_slice();
    let dt = model_f[d.f_opts + 3];
    if d.use_shared {
        if d.has_tendon {
            let mut i = lane;
            while i < d.nq {
                shared[d.m_q_cur + i] = if from_out {
                    qpos_out[q_off + i]
                } else {
                    qpos_in[q_off + i]
                };
                i += 32;
            }
        }
        let mut i = lane;
        while i < d.nv {
            shared[d.m_v_cur + i] = if from_out {
                qvel_out[v_off + i]
            } else {
                qvel_in[v_off + i]
            };
            shared[d.m_wdir + i] = warm_out[v_off + i];
            i += 32;
        }
        sync_cube();
        run_forest_substep_integrate(
            model_u,
            model_f,
            dr_params,
            work,
            shared,
            0usize,
            tape_buf,
            contact_forces,
            w,
            lane,
            substep,
            record,
            compute_contact_forces,
            d,
        );
        integrate_qpos_32(
            model_u, qpos_in, qpos_out, shared, d.m_v_cur, q_off, dt, lane, from_out, d,
        );
        let mut i = lane;
        while i < d.nv {
            qvel_out[v_off + i] = shared[d.m_v_cur + i];
            i += 32;
        }
    } else {
        let mat_base = w * d.mat_stride;
        if d.has_tendon {
            let mut i = lane;
            while i < d.nq {
                mat_fb[mat_base + d.m_q_cur + i] = if from_out {
                    qpos_out[q_off + i]
                } else {
                    qpos_in[q_off + i]
                };
                i += 32;
            }
        }
        let mut i = lane;
        while i < d.nv {
            mat_fb[mat_base + d.m_v_cur + i] = if from_out {
                qvel_out[v_off + i]
            } else {
                qvel_in[v_off + i]
            };
            mat_fb[mat_base + d.m_wdir + i] = warm_out[v_off + i];
            i += 32;
        }
        sync_cube();
        run_forest_substep_integrate(
            model_u,
            model_f,
            dr_params,
            work,
            mat_fb,
            mat_base,
            tape_buf,
            contact_forces,
            w,
            lane,
            substep,
            record,
            compute_contact_forces,
            d,
        );
        integrate_qpos_32(
            model_u,
            qpos_in,
            qpos_out,
            mat_fb,
            mat_base + d.m_v_cur,
            q_off,
            dt,
            lane,
            from_out,
            d,
        );
        let mut i = lane;
        while i < d.nv {
            qvel_out[v_off + i] = mat_fb[mat_base + d.m_v_cur + i];
            i += 32;
        }
    }
}

/// Stage 1 reverse-mode VJP kernel (reverse Euler + kinematics/CRBA + narrowphase/Jacobians).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn k_forest_vjp_pre(
    model_u: &[u32],
    model_f: &[f32],
    tape_buf: &[f32],
    friction: &[f32],
    com: &[f32],
    dr_params: &[f32],
    bar_qpos_out: &[f32],
    bar_qvel_out: &[f32],
    work: &mut [f32],
    mat_fb: &mut [f32],
    bar_qpos_in: &mut [f32],
    bar_qvel_in: &mut [f32],
    bar_ctrl_acc: &mut [f32],
    nw: u32,
    substep: u32,
    #[comptime] init_grads: bool,
    #[comptime] d: ForestDims,
) {
    let w = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if w >= (nw as usize) {
        terminate!();
    }
    if init_grads {
        let q_off = w * d.nq;
        let v_off = w * d.nv;
        let u_off = w * d.nu;
        let mut i = lane;
        while i < d.nq {
            bar_qpos_in[q_off + i] = bar_qpos_out[q_off + i];
            i += 32;
        }
        let mut i = lane;
        while i < d.nv {
            bar_qvel_in[v_off + i] = bar_qvel_out[v_off + i];
            i += 32;
        }
        let mut i = lane;
        while i < d.nu {
            bar_ctrl_acc[u_off + i] = 0.0f32;
            i += 32;
        }
        sync_cube();
    }

    let mut shared_mem = Shared::<[f32]>::new_slice(d.sh_len_vjp_pre);
    let shared = shared_mem.as_mut_slice();
    if d.use_shared {
        run_forest_substep_vjp_pre(
            model_u,
            model_f,
            tape_buf,
            friction,
            com,
            dr_params,
            work,
            shared,
            0usize,
            bar_qpos_in,
            bar_qvel_in,
            w,
            lane,
            substep,
            d,
        );
    } else {
        run_forest_substep_vjp_pre(
            model_u,
            model_f,
            tape_buf,
            friction,
            com,
            dr_params,
            work,
            mat_fb,
            w * d.mat_stride,
            bar_qpos_in,
            bar_qvel_in,
            w,
            lane,
            substep,
            d,
        );
    }
}

/// Stage 2a reverse-mode VJP kernel (Stage 2 `M_eff * lam2` and Stage 1 `H * lam1` solves).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn k_forest_vjp_solve(
    model_u: &[u32],
    model_f: &[f32],
    tape_buf: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat_fb: &mut [f32],
    bar_qvel_in: &mut [f32],
    nw: u32,
    substep: u32,
    #[comptime] d: ForestDims,
) {
    let w = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if w >= (nw as usize) {
        terminate!();
    }
    let mut shared_mem = Shared::<[f32]>::new_slice(d.sh_len_vjp_post);
    let shared = shared_mem.as_mut_slice();
    if d.use_shared {
        run_forest_substep_vjp_solve(
            model_u,
            model_f,
            tape_buf,
            dr_params,
            work,
            shared,
            0usize,
            bar_qvel_in,
            w,
            lane,
            substep,
            d,
        );
    } else {
        run_forest_substep_vjp_solve(
            model_u,
            model_f,
            tape_buf,
            dr_params,
            work,
            mat_fb,
            w * d.mat_stride,
            bar_qvel_in,
            w,
            lane,
            substep,
            d,
        );
    }
}

/// Stage 2b reverse-mode VJP kernel (dual RNEA adjoints + actuator/contact/limit/leaves-to-root).
/// Allocates only `sh_len_vjp_rnea` (`140 B` for G1) for maximum Apple GPU occupancy.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn k_forest_vjp_rnea(
    model_u: &[u32],
    model_f: &[f32],
    tape_buf: &[f32],
    friction: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat_fb: &mut [f32],
    bar_qpos_in: &mut [f32],
    bar_qvel_in: &mut [f32],
    bar_ctrl_acc: &mut [f32],
    nw: u32,
    substep: u32,
    #[comptime] d: ForestDims,
) {
    let w = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if w >= (nw as usize) {
        terminate!();
    }
    let mut shared_mem = Shared::<[f32]>::new_slice(d.sh_len_vjp_rnea);
    let shared = shared_mem.as_mut_slice();
    if d.use_shared {
        let v_sh_off = if d.has_tendon { d.m_v_cur } else { 0usize };
        run_forest_substep_vjp_rnea(
            model_u,
            model_f,
            tape_buf,
            friction,
            dr_params,
            work,
            shared,
            0usize,
            v_sh_off,
            bar_qpos_in,
            bar_qvel_in,
            bar_ctrl_acc,
            w,
            lane,
            substep,
            d,
        );
    } else {
        let mat_base = w * d.mat_stride;
        run_forest_substep_vjp_rnea(
            model_u,
            model_f,
            tape_buf,
            friction,
            dr_params,
            work,
            mat_fb,
            mat_base,
            mat_base + d.m_v_cur,
            bar_qpos_in,
            bar_qvel_in,
            bar_ctrl_acc,
            w,
            lane,
            substep,
            d,
        );
    }
}

fn buffer_f32(handle: Handle, len: usize) -> BufferArg {
    // SAFETY: Caller passes the length of a checked or allocated contiguous f32 buffer.
    unsafe { BufferArg::from_raw_parts(handle, len.max(1)) }
}

fn buffer_u32(handle: Handle, len: usize) -> BufferArg {
    // SAFETY: Caller passes the length of a checked or allocated contiguous u32 buffer.
    unsafe { BufferArg::from_raw_parts(handle, len.max(1)) }
}

fn grid_warp(nw: usize) -> Result<(CubeCount, CubeDim)> {
    const LANES: u32 = 32;
    let blocks = u32::try_from(nw).map_err(|_| Error::Invalid("world batch exceeds u32".into()))?;
    Ok((CubeCount::Static(blocks, 1, 1), CubeDim::new_1d(LANES)))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_step(
    client: &Client,
    packed: &PackedForestModel,
    qpos_in: &Handle,
    qvel_in: &Handle,
    warm_in: &Handle,
    ctrl: &Handle,
    friction: &Handle,
    com: &Handle,
    dr_params: &Handle,
    work: &Handle,
    mat_fb: &Handle,
    qpos_out: &Handle,
    qvel_out: &Handle,
    warm_out: &Handle,
    tape_buf: &Handle,
    contact_forces: &Handle,
    nw: usize,
    record: bool,
    compute_contact_forces: bool,
) -> Result<()> {
    let d = packed.dims;
    let (grid, dim) = grid_warp(nw)?;
    let nw_u32 = u32::try_from(nw).map_err(|_| Error::Invalid("world batch exceeds u32".into()))?;
    let tape_len = if record {
        nw * d.substeps * d.tape_stride
    } else {
        1
    };
    let cf_len = if compute_contact_forces { nw * d.nb } else { 1 };
    let mat_len = if d.use_shared { 1 } else { nw * d.mat_stride };
    for sub in 0..d.substeps {
        let sub_u32 = sub as u32;
        let q_src = if sub == 0 { qpos_in } else { qpos_out };
        let v_src = if sub == 0 { qvel_in } else { qvel_out };
        // SAFETY: Caller allocates all device handles to match `nw` and `packed.dims`.
        unsafe {
            k_forest_step_pre::launch_unchecked(
                client,
                grid.clone(),
                dim,
                buffer_u32(packed.model_u32.clone(), d.model_u32_len),
                buffer_f32(packed.model_f32.clone(), d.model_f32_len),
                buffer_f32(q_src.clone(), nw * d.nq),
                buffer_f32(v_src.clone(), nw * d.nv),
                buffer_f32(ctrl.clone(), (nw * d.nu).max(1)),
                buffer_f32(friction.clone(), nw),
                buffer_f32(com.clone(), nw * 3),
                buffer_f32(dr_params.clone(), nw * 6),
                buffer_f32(work.clone(), nw * d.work_fwd_stride),
                buffer_f32(mat_fb.clone(), mat_len),
                buffer_f32(tape_buf.clone(), tape_len),
                nw_u32,
                sub_u32,
                record,
                d,
            );
        }
        // SAFETY: Caller allocates all device handles to match `nw` and `packed.dims`.
        unsafe {
            k_forest_step_newton::launch_unchecked(
                client,
                grid.clone(),
                dim,
                buffer_u32(packed.model_u32.clone(), d.model_u32_len),
                buffer_f32(packed.model_f32.clone(), d.model_f32_len),
                buffer_f32(v_src.clone(), nw * d.nv),
                buffer_f32(warm_in.clone(), nw * d.nv),
                buffer_f32(dr_params.clone(), nw * 6),
                buffer_f32(work.clone(), nw * d.work_fwd_stride),
                buffer_f32(mat_fb.clone(), mat_len),
                buffer_f32(warm_out.clone(), nw * d.nv),
                nw_u32,
                sub > 0,
                d,
            );
        }
        // SAFETY: Caller allocates all device handles to match `nw` and `packed.dims`.
        unsafe {
            k_forest_step_integrate::launch_unchecked(
                client,
                grid.clone(),
                dim,
                buffer_u32(packed.model_u32.clone(), d.model_u32_len),
                buffer_f32(packed.model_f32.clone(), d.model_f32_len),
                buffer_f32(qpos_in.clone(), nw * d.nq),
                buffer_f32(qvel_in.clone(), nw * d.nv),
                buffer_f32(warm_out.clone(), nw * d.nv),
                buffer_f32(dr_params.clone(), nw * 6),
                buffer_f32(work.clone(), nw * d.work_fwd_stride),
                buffer_f32(mat_fb.clone(), mat_len),
                buffer_f32(qpos_out.clone(), nw * d.nq),
                buffer_f32(qvel_out.clone(), nw * d.nv),
                buffer_f32(tape_buf.clone(), tape_len),
                buffer_f32(contact_forces.clone(), cf_len),
                nw_u32,
                sub_u32,
                sub > 0,
                record,
                compute_contact_forces,
                d,
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_vjp(
    client: &Client,
    packed: &PackedForestModel,
    tape_buf: &Handle,
    friction: &Handle,
    com: &Handle,
    dr_params: &Handle,
    bar_qpos_out: &Handle,
    bar_qvel_out: &Handle,
    work: &Handle,
    mat_fb: &Handle,
    bar_qpos_in: &Handle,
    bar_qvel_in: &Handle,
    bar_ctrl_acc: &Handle,
    nw: usize,
) -> Result<()> {
    let d = packed.dims;
    let (grid, dim) = grid_warp(nw)?;
    let nw_u32 = u32::try_from(nw).map_err(|_| Error::Invalid("world batch exceeds u32".into()))?;
    let mat_len = if d.use_shared { 1 } else { nw * d.mat_stride };
    for step_rev in 0..d.substeps {
        let substep = (d.substeps - 1 - step_rev) as u32;
        // SAFETY: Caller allocates all device handles to match `nw` and `packed.dims`.
        unsafe {
            k_forest_vjp_pre::launch_unchecked(
                client,
                grid.clone(),
                dim,
                buffer_u32(packed.model_u32.clone(), d.model_u32_len),
                buffer_f32(packed.model_f32.clone(), d.model_f32_len),
                buffer_f32(tape_buf.clone(), nw * d.substeps * d.tape_stride),
                buffer_f32(friction.clone(), nw),
                buffer_f32(com.clone(), nw * 3),
                buffer_f32(dr_params.clone(), nw * 6),
                buffer_f32(bar_qpos_out.clone(), nw * d.nq),
                buffer_f32(bar_qvel_out.clone(), nw * d.nv),
                buffer_f32(work.clone(), nw * d.work_vjp_stride),
                buffer_f32(mat_fb.clone(), mat_len),
                buffer_f32(bar_qpos_in.clone(), nw * d.nq),
                buffer_f32(bar_qvel_in.clone(), nw * d.nv),
                buffer_f32(bar_ctrl_acc.clone(), (nw * d.nu).max(1)),
                nw_u32,
                substep,
                step_rev == 0,
                d,
            );
        }
        // SAFETY: Caller allocates all device handles to match `nw` and `packed.dims`.
        unsafe {
            k_forest_vjp_solve::launch_unchecked(
                client,
                grid.clone(),
                dim,
                buffer_u32(packed.model_u32.clone(), d.model_u32_len),
                buffer_f32(packed.model_f32.clone(), d.model_f32_len),
                buffer_f32(tape_buf.clone(), nw * d.substeps * d.tape_stride),
                buffer_f32(dr_params.clone(), nw * 6),
                buffer_f32(work.clone(), nw * d.work_vjp_stride),
                buffer_f32(mat_fb.clone(), mat_len),
                buffer_f32(bar_qvel_in.clone(), nw * d.nv),
                nw_u32,
                substep,
                d,
            );
        }
        // SAFETY: Caller allocates all device handles to match `nw` and `packed.dims`.
        unsafe {
            k_forest_vjp_rnea::launch_unchecked(
                client,
                grid.clone(),
                dim,
                buffer_u32(packed.model_u32.clone(), d.model_u32_len),
                buffer_f32(packed.model_f32.clone(), d.model_f32_len),
                buffer_f32(tape_buf.clone(), nw * d.substeps * d.tape_stride),
                buffer_f32(friction.clone(), nw),
                buffer_f32(dr_params.clone(), nw * 6),
                buffer_f32(work.clone(), nw * d.work_vjp_stride),
                buffer_f32(mat_fb.clone(), mat_len),
                buffer_f32(bar_qpos_in.clone(), nw * d.nq),
                buffer_f32(bar_qvel_in.clone(), nw * d.nv),
                buffer_f32(bar_ctrl_acc.clone(), (nw * d.nu).max(1)),
                nw_u32,
                substep,
                d,
            );
        }
    }
    Ok(())
}
