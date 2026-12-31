//! Single-dispatch Metal history ring-buffer kernels (`obs_history_shift_push` and
//! `fold_history_grad_metal`) for contiguous `[N, L * D]` observation histories.

use burn::tensor::{Bool, Tensor};

#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal {
    use burn::backend::Wgpu;
    use burn::tensor::{Bool, BoolStore, DType, Tensor};
    use burn_cubecl::{kernel::into_contiguous, tensor::CubeTensor};
    use burn_dispatch::DispatchDevice;
    use cubecl::Device as CubeDevice;
    use cubecl::prelude::*;

    fn to_f32<const D: usize>(t: &Tensor<D>) -> Option<CubeTensor> {
        if t.dtype() != DType::F32 {
            return None;
        }
        let prim = t
            .clone()
            .without_autodiff()
            .try_into_primitive::<Wgpu>()
            .ok()?;
        Some(into_contiguous(prim))
    }

    fn wrap_f32<const D: usize>(
        client: &cubecl::client::Client,
        cube_device: &CubeDevice,
        shape: [usize; D],
        handle: cubecl::server::Handle,
    ) -> Tensor<D> {
        Tensor::from_primitive::<Wgpu>(CubeTensor::new_contiguous(
            client.clone(),
            cube_device.clone(),
            shape.into(),
            handle,
            DType::F32,
        ))
    }

    /// Single-dispatch row-wise splice `out[w, c] = mask[w] ? fresh[w, c] : current[w, c]`.
    /// Avoids expanding `[N]` -> `[N, D]` and only reads the selected source tensor per row.
    #[cube(launch)]
    fn splice_rows_2d_kernel<B: Int>(
        mask: &[B],
        fresh: &[f32],
        current: &[f32],
        out: &mut [f32],
        n: u32,
        cols: u32,
    ) {
        let idx = ABSOLUTE_POS;
        let n_u = n as usize;
        let c_u = cols as usize;
        if idx >= n_u * c_u {
            terminate!();
        }
        let w = idx / c_u;
        if mask[w] != B::new(0) {
            out[idx] = fresh[idx];
        } else {
            out[idx] = current[idx];
        }
    }

    pub(super) fn splice_rows_2d(
        mask: &Tensor<1, Bool>,
        fresh: &Tensor<2>,
        current: &Tensor<2>,
    ) -> Option<Tensor<2>> {
        if fresh.is_tracked() || current.is_tracked() {
            return None;
        }
        let [n, cols] = current.dims();
        if n == 0 || cols == 0 || fresh.dims() != [n, cols] || mask.dims() != [n] {
            return None;
        }
        let device = current.device().without_autodiff();
        let DispatchDevice::Cube(cube_device @ CubeDevice::Metal(_)) = device.as_dispatch() else {
            return None;
        };
        if fresh.device().without_autodiff() != device || mask.device().without_autodiff() != device
        {
            return None;
        }
        let is_u32 = match mask.dtype() {
            DType::Bool(BoolStore::U32) => true,
            DType::Bool(BoolStore::U8) => false,
            _ => return None,
        };
        let fresh_c = to_f32(fresh)?;
        let cur_c = to_f32(current)?;
        let mask_c = into_contiguous(mask.clone().try_into_primitive::<Wgpu>().ok()?);
        let client = cur_c.client.clone();
        let elems = n.checked_mul(cols)?;
        let out_handle = client.empty(elems.checked_mul(size_of::<f32>())?.max(4));
        let blocks = u32::try_from(elems).ok()?.div_ceil(256);
        let n_u32 = u32::try_from(n).ok()?;
        let cols_u32 = u32::try_from(cols).ok()?;
        // SAFETY: All buffers are verified contiguous with exact lengths matching kernel bounds.
        unsafe {
            if is_u32 {
                splice_rows_2d_kernel::launch::<u32>(
                    &client,
                    CubeCount::Static(blocks, 1, 1),
                    CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(mask_c.handle, n),
                    BufferArg::from_raw_parts(fresh_c.handle, elems),
                    BufferArg::from_raw_parts(cur_c.handle, elems),
                    BufferArg::from_raw_parts(out_handle.clone(), elems),
                    n_u32,
                    cols_u32,
                );
            } else {
                splice_rows_2d_kernel::launch::<u8>(
                    &client,
                    CubeCount::Static(blocks, 1, 1),
                    CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(mask_c.handle, n),
                    BufferArg::from_raw_parts(fresh_c.handle, elems),
                    BufferArg::from_raw_parts(cur_c.handle, elems),
                    BufferArg::from_raw_parts(out_handle.clone(), elems),
                    n_u32,
                    cols_u32,
                );
            }
        }
        Some(wrap_f32(&client, &cube_device, [n, cols], out_handle))
    }

    /// Single-dispatch shift-left + append kernel for contiguous `[N, L * D]` observation history.
    #[cube(launch)]
    fn obs_history_shift_push_kernel(
        stacked: &[f32],
        frame: &[f32],
        out: &mut [f32],
        n: u32,
        total_dim: u32,
        frame_dim: u32,
    ) {
        let idx = ABSOLUTE_POS;
        let n_u = n as usize;
        let td = total_dim as usize;
        if idx >= n_u * td {
            terminate!();
        }
        let fd = frame_dim as usize;
        let w = idx / td;
        let c = idx - w * td;
        let shift_limit = td - fd;
        if c < shift_limit {
            out[idx] = stacked[w * td + c + fd];
        } else {
            out[idx] = frame[w * fd + (c - shift_limit)];
        }
    }

    /// Single-dispatch history-gradient folder for BPTT `obs_vjp` (`history_len = L > 1`).
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    fn fold_history_grad_kernel<B: Int>(
        incoming: &[f32],
        pending: &[f32],
        was_reset: &[B],
        out_d_frame: &mut [f32],
        out_next_pending: &mut [f32],
        n: u32,
        history_len: u32,
        frame_dim: u32,
        has_incoming: u32,
        has_pending: u32,
        has_reset: u32,
    ) {
        let idx = ABSOLUTE_POS;
        let n_u = n as usize;
        let fd = frame_dim as usize;
        if idx >= n_u * fd {
            terminate!();
        }
        let w = idx / fd;
        let c = idx - w * fd;
        let l = history_len as usize;
        let slots = l - 1usize;
        let inc_row = w * l * fd;
        let pend_row = w * slots * fd;

        let mut is_reset = false;
        if has_reset != 0u32 {
            is_reset = was_reset[w] != B::new(0);
        }

        if is_reset {
            let mut sum = 0.0f32;
            if has_incoming != 0u32 {
                for k in 0..l {
                    sum += incoming[inc_row + k * fd + c];
                }
            }
            if has_pending != 0u32 {
                for k in 0..slots {
                    sum += pending[pend_row + k * fd + c];
                }
            }
            out_d_frame[idx] = sum;
            for k in 0..slots {
                out_next_pending[pend_row + k * fd + c] = 0.0f32;
            }
        } else {
            let mut df = 0.0f32;
            if has_incoming != 0u32 {
                df += incoming[inc_row + slots * fd + c];
            }
            if has_pending != 0u32 {
                df += pending[pend_row + (slots - 1usize) * fd + c];
            }
            out_d_frame[idx] = df;

            for k in 0..slots {
                let mut v = 0.0f32;
                if has_incoming != 0u32 {
                    v += incoming[inc_row + k * fd + c];
                }
                if has_pending != 0u32 && k > 0usize {
                    v += pending[pend_row + (k - 1usize) * fd + c];
                }
                out_next_pending[pend_row + k * fd + c] = v;
            }
        }
    }

    pub(super) fn shift_push(stacked: &Tensor<2>, frame: &Tensor<2>) -> Option<Tensor<2>> {
        if stacked.is_tracked() || frame.is_tracked() {
            return None;
        }
        let [n, total_dim] = stacked.dims();
        let [nf, frame_dim] = frame.dims();
        if n == 0 || nf != n || frame_dim == 0 || total_dim <= frame_dim {
            return None;
        }
        let device = stacked.device().without_autodiff();
        let DispatchDevice::Cube(cube_device @ CubeDevice::Metal(_)) = device.as_dispatch() else {
            return None;
        };
        if frame.device().without_autodiff() != device {
            return None;
        }
        let st_c = to_f32(stacked)?;
        let fr_c = to_f32(frame)?;
        let client = st_c.client.clone();
        let elems = n.checked_mul(total_dim)?;
        let out_handle = client.empty(elems.checked_mul(size_of::<f32>())?.max(4));
        let blocks = u32::try_from(elems).ok()?.div_ceil(256);
        // SAFETY: Buffers are verified contiguous with exact lengths matching kernel bounds.
        unsafe {
            obs_history_shift_push_kernel::launch(
                &client,
                CubeCount::Static(blocks, 1, 1),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(st_c.handle, elems),
                BufferArg::from_raw_parts(fr_c.handle, n * frame_dim),
                BufferArg::from_raw_parts(out_handle.clone(), elems),
                u32::try_from(n).ok()?,
                u32::try_from(total_dim).ok()?,
                u32::try_from(frame_dim).ok()?,
            );
        }
        Some(wrap_f32(&client, cube_device, [n, total_dim], out_handle))
    }

    pub(super) fn fold_history_grad(
        incoming: Option<&Tensor<2>>,
        pending: Option<&Tensor<2>>,
        was_reset: Option<&Tensor<1, Bool>>,
        history_len: usize,
        frame_dim: usize,
        num_envs: usize,
    ) -> Option<(Tensor<2>, Tensor<2>)> {
        if history_len <= 1 || frame_dim == 0 || num_envs == 0 {
            return None;
        }
        if incoming.is_none() && pending.is_none() {
            return None;
        }
        let slots = history_len - 1;
        let inc_cols = history_len.checked_mul(frame_dim)?;
        let pend_cols = slots.checked_mul(frame_dim)?;

        let ref_device = incoming
            .map(|t| t.device().without_autodiff())
            .or_else(|| pending.map(|t| t.device().without_autodiff()))?;
        let DispatchDevice::Cube(cube_device @ CubeDevice::Metal(_)) = ref_device.as_dispatch()
        else {
            return None;
        };

        let inc_cube = match incoming {
            Some(t) => {
                if t.dims() != [num_envs, inc_cols]
                    || t.device().without_autodiff() != ref_device
                    || t.is_tracked()
                {
                    return None;
                }
                Some(to_f32(t)?)
            }
            None => None,
        };
        let pend_cube = match pending {
            Some(t) => {
                if t.dims() != [num_envs, pend_cols]
                    || t.device().without_autodiff() != ref_device
                    || t.is_tracked()
                {
                    return None;
                }
                Some(to_f32(t)?)
            }
            None => None,
        };
        let ref_cube = inc_cube.as_ref().or(pend_cube.as_ref())?;
        let client = ref_cube.client.clone();
        let dummy_ro = ref_cube.handle.clone();

        let (has_inc, inc_handle, inc_elems) = match inc_cube {
            Some(c) => (1u32, c.handle, num_envs * inc_cols),
            None => (0u32, dummy_ro.clone(), 1usize),
        };
        let (has_pend, pend_handle, pend_elems) = match pend_cube {
            Some(c) => (1u32, c.handle, num_envs * pend_cols),
            None => (0u32, dummy_ro.clone(), 1usize),
        };

        let (has_reset, reset_is_u32, reset_handle, reset_elems) = match was_reset {
            Some(m) => {
                if m.dims() != [num_envs] || m.device().without_autodiff() != ref_device {
                    return None;
                }
                let is_u32 = match m.dtype() {
                    DType::Bool(BoolStore::U32) => true,
                    DType::Bool(BoolStore::U8) => false,
                    _ => return None,
                };
                let c = into_contiguous(m.clone().try_into_primitive::<Wgpu>().ok()?);
                (1u32, is_u32, c.handle, num_envs)
            }
            None => (0u32, true, dummy_ro, 1usize),
        };

        let df_elems = num_envs.checked_mul(frame_dim)?;
        let np_elems = num_envs.checked_mul(pend_cols)?;
        let df_handle = client.empty(df_elems.checked_mul(size_of::<f32>())?.max(4));
        let np_handle = client.empty(np_elems.checked_mul(size_of::<f32>())?.max(4));
        let blocks = u32::try_from(df_elems).ok()?.div_ceil(256);

        let n_u32 = u32::try_from(num_envs).ok()?;
        let l_u32 = u32::try_from(history_len).ok()?;
        let fd_u32 = u32::try_from(frame_dim).ok()?;

        // SAFETY: All buffers are verified contiguous with exact lengths matching kernel bounds.
        unsafe {
            if reset_is_u32 {
                fold_history_grad_kernel::launch::<u32>(
                    &client,
                    CubeCount::Static(blocks, 1, 1),
                    CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(inc_handle, inc_elems),
                    BufferArg::from_raw_parts(pend_handle, pend_elems),
                    BufferArg::from_raw_parts(reset_handle, reset_elems),
                    BufferArg::from_raw_parts(df_handle.clone(), df_elems),
                    BufferArg::from_raw_parts(np_handle.clone(), np_elems),
                    n_u32,
                    l_u32,
                    fd_u32,
                    has_inc,
                    has_pend,
                    has_reset,
                );
            } else {
                fold_history_grad_kernel::launch::<u8>(
                    &client,
                    CubeCount::Static(blocks, 1, 1),
                    CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(inc_handle, inc_elems),
                    BufferArg::from_raw_parts(pend_handle, pend_elems),
                    BufferArg::from_raw_parts(reset_handle, reset_elems),
                    BufferArg::from_raw_parts(df_handle.clone(), df_elems),
                    BufferArg::from_raw_parts(np_handle.clone(), np_elems),
                    n_u32,
                    l_u32,
                    fd_u32,
                    has_inc,
                    has_pend,
                    has_reset,
                );
            }
        }

        Some((
            wrap_f32(&client, cube_device, [num_envs, frame_dim], df_handle),
            wrap_f32(&client, cube_device, [num_envs, pend_cols], np_handle),
        ))
    }
}

/// Single-dispatch Metal row-wise splice `out[w, :] = mask[w] ? fresh[w, :] : current[w, :]`.
#[must_use]
pub fn splice_rows_2d_metal(
    mask: &Tensor<1, Bool>,
    fresh: &Tensor<2>,
    current: &Tensor<2>,
) -> Option<Tensor<2>> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        metal::splice_rows_2d(mask, fresh, current)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (mask, fresh, current);
        None
    }
}

/// Single-dispatch Metal shift-left + append for contiguous `[N, L * D]` observation histories.
#[must_use]
pub fn obs_history_shift_push(stacked: &Tensor<2>, frame: &Tensor<2>) -> Option<Tensor<2>> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        metal::shift_push(stacked, frame)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (stacked, frame);
        None
    }
}

/// Single-dispatch Metal history-gradient folder for BPTT `obs_vjp` (`history_len > 1`).
#[must_use]
pub fn fold_history_grad_metal(
    incoming: Option<&Tensor<2>>,
    pending: Option<&Tensor<2>>,
    was_reset: Option<&Tensor<1, Bool>>,
    history_len: usize,
    frame_dim: usize,
    num_envs: usize,
) -> Option<(Tensor<2>, Tensor<2>)> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        metal::fold_history_grad(
            incoming,
            pending,
            was_reset,
            history_len,
            frame_dim,
            num_envs,
        )
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (
            incoming,
            pending,
            was_reset,
            history_len,
            frame_dim,
            num_envs,
        );
        None
    }
}
