//! CubeCL Metal implementation of zero-sync GPU row-norm median clipping.

#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
mod kernels;

use burn::tensor::Tensor;

#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
mod metal {
    use super::kernels;
    use burn::backend::Wgpu;
    use burn::tensor::{DType, Tensor};
    use burn_cubecl::{kernel::into_contiguous, tensor::CubeTensor};
    use burn_dispatch::DispatchDevice;
    use cubecl::{
        Device as CubeDevice,
        prelude::{CubeCount, CubeDim},
    };

    const LANES: u32 = 256;

    pub(super) fn supported(rows: &Tensor<2>) -> bool {
        let [batch, cols] = rows.dims();
        batch > 0
            && cols > 0
            && u32::try_from(batch).is_ok()
            && u32::try_from(cols).is_ok()
            && batch.checked_mul(cols).is_some()
            && rows.dtype() == DType::F32
            && matches!(
                rows.device().without_autodiff().as_dispatch(),
                DispatchDevice::Cube(CubeDevice::Metal(_))
            )
    }

    fn empty<const D: usize>(template: &CubeTensor, shape: [usize; D]) -> CubeTensor {
        let count: usize = shape.into_iter().product();
        CubeTensor::new_contiguous(
            template.client.clone(),
            template.device.clone(),
            shape.into(),
            template.client.empty(count.max(1) * size_of::<f32>()),
            DType::F32,
        )
    }

    pub(super) fn median_cap(norms: &Tensor<2>) -> Tensor<2> {
        let batch = norms.dims()[0];
        let n = u32::try_from(batch).expect("checked batch fits in u32");
        let norms_cube = into_contiguous(
            norms
                .clone()
                .without_autodiff()
                .try_into_primitive::<Wgpu>()
                .expect("native Metal tensor"),
        );
        let cap_cube = empty(&norms_cube, [1, 1]);
        let client = norms_cube.client.clone();
        kernels::median_cap::launch(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(LANES),
            norms_cube.into_tensor_arg(),
            cap_cube.clone().into_tensor_arg(),
            n,
        );
        Tensor::from_primitive::<Wgpu>(cap_cube)
    }

    pub(super) fn clip_rows_no_autodiff(rows: &Tensor<2>) -> Tensor<2> {
        let [batch, cols] = rows.dims();
        let n_rows = u32::try_from(batch).expect("checked batch fits in u32");
        let n_cols = u32::try_from(cols).expect("checked cols fits in u32");
        let input = into_contiguous(
            rows.clone()
                .try_into_primitive::<Wgpu>()
                .expect("native Metal tensor"),
        );
        let norms = empty(&input, [batch]);
        let cap = empty(&input, [1]);
        let output = empty(&input, [batch, cols]);
        let client = input.client.clone();
        let grid = CubeCount::Static(n_rows.div_ceil(LANES), 1, 1);

        kernels::row_norms::launch(
            &client,
            grid.clone(),
            CubeDim::new_1d(LANES),
            input.clone().into_tensor_arg(),
            norms.clone().into_tensor_arg(),
            n_rows,
            n_cols,
        );
        kernels::median_cap::launch(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(LANES),
            norms.clone().into_tensor_arg(),
            cap.clone().into_tensor_arg(),
            n_rows,
        );
        kernels::scale_rows::launch(
            &client,
            grid,
            CubeDim::new_1d(LANES),
            input.into_tensor_arg(),
            norms.into_tensor_arg(),
            cap.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            n_rows,
            n_cols,
        );
        Tensor::from_primitive::<Wgpu>(output)
    }
}

/// Returns `true` when zero-sync GPU row-norm clipping supports `rows`.
#[must_use]
pub fn supported(rows: &Tensor<2>) -> bool {
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    {
        metal::supported(rows)
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "metal")))]
    {
        let _ = rows;
        false
    }
}

/// Computes the scalar `[1, 1]` GPU cap (`3 * median(positive norms)`, or `-1.0` when inactive).
#[must_use]
pub fn median_cap(norms: &Tensor<2>) -> Option<Tensor<2>> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    if metal::supported(norms) {
        return Some(metal::median_cap(norms));
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "metal")))]
    let _ = norms;
    None
}

/// Clips every row norm on Metal with zero host synchronization (non-autodiff fast path).
#[must_use]
pub fn clip_rows_no_autodiff(rows: &Tensor<2>) -> Option<Tensor<2>> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    if !rows.is_autodiff() && metal::supported(rows) {
        return Some(metal::clip_rows_no_autodiff(rows));
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "metal")))]
    let _ = rows;
    None
}
