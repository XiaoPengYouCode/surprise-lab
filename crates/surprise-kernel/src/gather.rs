//! Fused single-kernel Metal strided window gather clamped at per-sequence endpoints.

use burn::tensor::{Int, Tensor};

#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal {
    use burn::backend::Wgpu;
    use burn::tensor::{DType, Int, Tensor};
    use burn_cubecl::{kernel::into_contiguous, tensor::CubeTensor};
    use burn_dispatch::DispatchDevice;
    use cubecl::Device as CubeDevice;
    use cubecl::prelude::*;

    #[cube(launch)]
    fn gather_window_i32(
        table: &[f32],
        clip_end: &[i32],
        frames: &[i32],
        output: &mut [f32],
        channels: u32,
        horizon: u32,
        stride: u32,
    ) {
        let w = CUBE_POS_X as usize;
        let f0 = frames[w];
        let end = clip_end[f0 as usize];
        let ch = channels as usize;
        let total = (horizon * channels) as usize;
        let out_base = w * total;
        let mut idx = UNIT_POS as usize;
        while idx < total {
            let k = idx / ch;
            let c = idx - k * ch;
            let raw = f0 + (k as u32 * stride) as i32;
            let clamped = select(raw < end, raw, end);
            output[out_base + idx] = table[clamped as usize * ch + c];
            idx += 256;
        }
    }

    pub(super) fn gather_goal_window(
        table: &Tensor<2>,
        clip_end: &Tensor<1, Int>,
        frames: &Tensor<1, Int>,
        horizon: usize,
        stride: usize,
    ) -> Option<Tensor<2>> {
        let [lib_rows, channels] = table.dims();
        let [n] = frames.dims();
        if n == 0 || lib_rows == 0 || channels == 0 || horizon == 0 || clip_end.dims() != [lib_rows]
        {
            return None;
        }
        if table.dtype() != DType::F32
            || clip_end.dtype() != DType::I32
            || frames.dtype() != DType::I32
        {
            return None;
        }
        let device = table.device().without_autodiff();
        if clip_end.device().without_autodiff() != device
            || frames.device().without_autodiff() != device
        {
            return None;
        }
        let DispatchDevice::Cube(cube_device @ CubeDevice::Metal(_)) = device.as_dispatch() else {
            return None;
        };
        let n_u32 = u32::try_from(n).ok()?;
        let ch_u32 = u32::try_from(channels).ok()?;
        let h_u32 = u32::try_from(horizon).ok()?;
        let s_u32 = u32::try_from(stride).ok()?;
        let out_cols = horizon.checked_mul(channels)?;
        let out_elems = n.checked_mul(out_cols)?;
        let out_bytes = out_elems.checked_mul(size_of::<f32>())?;

        let lib_cube = into_contiguous(
            table
                .clone()
                .without_autodiff()
                .try_into_primitive::<Wgpu>()
                .ok()?,
        );
        let end_cube = into_contiguous(clip_end.clone().try_into_primitive::<Wgpu>().ok()?);
        let frames_cube = into_contiguous(frames.clone().try_into_primitive::<Wgpu>().ok()?);
        let client = lib_cube.client.clone();
        let out_handle = client.empty(out_bytes.max(4));
        // SAFETY: All device buffers are contiguous with verified element counts matching
        // `[lib_rows, channels]` (f32), `[lib_rows]` (i32), `[n]` (i32), and `[n, horizon * channels]` (f32).
        unsafe {
            gather_window_i32::launch(
                &client,
                CubeCount::Static(n_u32, 1, 1),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(lib_cube.handle, lib_rows * channels),
                BufferArg::from_raw_parts(end_cube.handle, lib_rows),
                BufferArg::from_raw_parts(frames_cube.handle, n),
                BufferArg::from_raw_parts(out_handle.clone(), out_elems),
                ch_u32,
                h_u32,
                s_u32,
            );
        }
        Some(Tensor::from_primitive::<Wgpu>(CubeTensor::new_contiguous(
            client,
            cube_device.clone(),
            [n, out_cols].into(),
            out_handle,
            DType::F32,
        )))
    }
}

/// Fused single-kernel Metal gather of `horizon` strided future rows clamped to `clip_end`.
///
/// Returns `None` when tensors are not Metal `F32`/`I32` so callers fall back to generic Burn ops.
#[must_use]
pub fn gather_goal_window(
    table: &Tensor<2>,
    clip_end: &Tensor<1, Int>,
    frames: &Tensor<1, Int>,
    horizon: usize,
    stride: usize,
) -> Option<Tensor<2>> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        metal::gather_goal_window(table, clip_end, frames, horizon, stride)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (table, clip_end, frames, horizon, stride);
        None
    }
}

#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorData};
    use cubecl::Device as CubeDevice;

    #[test]
    fn gather_goal_window_matches_reference_across_clip_boundaries() {
        let device =
            Device::new(CubeDevice::metal(Default::default()).expect("native Metal device"));
        let lib_rows = 25usize;
        let channels = 68usize;
        let lib_vals: Vec<f32> = (0..lib_rows * channels)
            .map(|i| ((i as f32) * 0.13).sin() + (i / channels) as f32)
            .collect();
        let goal_lib =
            Tensor::<2>::from_data(TensorData::new(lib_vals, [lib_rows, channels]), &device);
        let ends: Vec<i32> = (0..lib_rows)
            .map(|f| if f < 12 { 11 } else { 24 })
            .collect();
        let clip_end = Tensor::<1, Int>::from_data(TensorData::new(ends, [lib_rows]), &device);
        let frames_vec = vec![0i32, 5, 10, 11, 12, 18, 22, 24];
        let n = frames_vec.len();
        let frames = Tensor::<1, Int>::from_data(TensorData::new(frames_vec, [n]), &device);

        for (horizon, stride) in [(10usize, 1usize), (4usize, 3usize)] {
            let fast = gather_goal_window(&goal_lib, &clip_end, &frames, horizon, stride)
                .expect("Metal gather_goal_window");
            let offsets: Vec<i32> = (0..horizon).map(|k| (k * stride) as i32).collect();
            let offset_t =
                Tensor::<2, Int>::from_data(TensorData::new(offsets, [1, horizon]), &device);
            let ends_ref = clip_end
                .clone()
                .select(0, frames.clone())
                .unsqueeze_dim::<2>(1)
                .expand([n, horizon]);
            let flat_ids = (frames.clone().unsqueeze_dim::<2>(1) + offset_t)
                .min_pair(ends_ref)
                .reshape([n * horizon]);
            let expected = goal_lib
                .clone()
                .select(0, flat_ids)
                .reshape([n, horizon * channels]);
            let a = fast.into_data().try_into_vec::<f32>().expect("f32");
            let e = expected.into_data().try_into_vec::<f32>().expect("f32");
            assert_eq!(a, e);
        }
    }
}
