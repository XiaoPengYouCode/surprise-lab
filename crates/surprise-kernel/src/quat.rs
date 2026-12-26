//! Fused CubeCL Metal kernels for unit quaternion geodesic squared rotation error and VJP.

use burn::tensor::Tensor;

#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal {
    use burn::backend::Wgpu;
    use burn::tensor::{DType, Tensor};
    use burn_cubecl::{kernel::into_contiguous, tensor::CubeTensor};
    use burn_dispatch::DispatchDevice;
    use cubecl::Device as CubeDevice;
    use cubecl::prelude::*;

    #[cube(launch)]
    fn angle_forward(q: &[f32], r: &[f32], output: &mut [f32], n: u32) {
        let row = ABSOLUTE_POS;
        if row < n as usize {
            let at = row * 4;
            let (qw, qx, qy, qz) = (q[at], q[at + 1], q[at + 2], q[at + 3]);
            let (rw, rx, ry, rz) = (r[at], r[at + 1], r[at + 2], r[at + 3]);
            // e = q * conj(r)
            let ew = qw * rw + qx * rx + qy * ry + qz * rz;
            let ex = -qw * rx + qx * rw - qy * rz + qz * ry;
            let ey = -qw * ry + qx * rz + qy * rw - qz * rx;
            let ez = -qw * rz - qx * ry + qy * rx + qz * rw;
            let b = f32::sqrt(ex * ex + ey * ey + ez * ez + 1e-12);
            let theta = 2.0 * f32::atan2(b, f32::abs(ew));
            output[row] = theta * theta;
        }
    }

    #[cube(launch)]
    fn angle_backward(q: &[f32], r: &[f32], grad: &[f32], dq: &mut [f32], dr: &mut [f32], n: u32) {
        let row = ABSOLUTE_POS;
        if row < n as usize {
            let at = row * 4;
            let (qw, qx, qy, qz) = (q[at], q[at + 1], q[at + 2], q[at + 3]);
            let (rw, rx, ry, rz) = (r[at], r[at + 1], r[at + 2], r[at + 3]);
            let ew = qw * rw + qx * rx + qy * ry + qz * rz;
            let ex = -qw * rx + qx * rw - qy * rz + qz * ry;
            let ey = -qw * ry + qx * rz + qy * rw - qz * rx;
            let ez = -qw * rz - qx * ry + qy * rx + qz * rw;
            let b = f32::sqrt(ex * ex + ey * ey + ez * ez + 1e-12);
            let a = f32::abs(ew);
            let scale = grad[row] * 8.0 * f32::atan2(b, a) / (a * a + b * b);
            let w = scale * (-b) * select(ew >= 0.0, 1.0, -1.0);
            let v_fac = scale * a / b;
            let (vx, vy, vz) = (ex * v_fac, ey * v_fac, ez * v_fac);

            // dq = (w * rw - dot(v, rv), rv * w + v * rw - cross(rv, v))
            dq[at] = w * rw - (vx * rx + vy * ry + vz * rz);
            dq[at + 1] = rx * w + vx * rw - (ry * vz - rz * vy);
            dq[at + 2] = ry * w + vy * rw - (rz * vx - rx * vz);
            dq[at + 3] = rz * w + vz * rw - (rx * vy - ry * vx);

            // dr = (w * qw + dot(v, qv), qv * w - v * qw - cross(v, qv))
            dr[at] = w * qw + (vx * qx + vy * qy + vz * qz);
            dr[at + 1] = qx * w - vx * qw - (vy * qz - vz * qy);
            dr[at + 2] = qy * w - vy * qw - (vz * qx - vx * qz);
            dr[at + 3] = qz * w - vz * qw - (vx * qy - vy * qx);
        }
    }

    pub(super) fn rotation_error(actual: &Tensor<2>, target: &Tensor<2>) -> Option<Tensor<1>> {
        let [n, c0] = actual.dims();
        if n == 0 || c0 != 4 || target.dims() != [n, 4] {
            return None;
        }
        if actual.dtype() != DType::F32
            || target.dtype() != DType::F32
            || actual.is_tracked()
            || target.is_tracked()
        {
            return None;
        }
        let device = actual.device().without_autodiff();
        if target.device().without_autodiff() != device {
            return None;
        }
        let DispatchDevice::Cube(cube_device @ CubeDevice::Metal(_)) = device.as_dispatch() else {
            return None;
        };
        let n_u32 = u32::try_from(n).ok()?;
        let blocks = n_u32.div_ceil(256);
        let a = into_contiguous(
            actual
                .clone()
                .without_autodiff()
                .try_into_primitive::<Wgpu>()
                .ok()?,
        );
        let t = into_contiguous(
            target
                .clone()
                .without_autodiff()
                .try_into_primitive::<Wgpu>()
                .ok()?,
        );
        let client = a.client.clone();
        let out = client.empty((n * size_of::<f32>()).max(4));
        // SAFETY: Contiguous f32 buffers match `[n, 4]` and `[n]` element counts.
        unsafe {
            angle_forward::launch(
                &client,
                CubeCount::Static(blocks, 1, 1),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(a.handle, n * 4),
                BufferArg::from_raw_parts(t.handle, n * 4),
                BufferArg::from_raw_parts(out.clone(), n),
                n_u32,
            );
        }
        Some(Tensor::from_primitive::<Wgpu>(CubeTensor::new_contiguous(
            client,
            cube_device.clone(),
            [n].into(),
            out,
            DType::F32,
        )))
    }

    pub(super) fn rotation_error_vjp(
        actual: &Tensor<2>,
        target: &Tensor<2>,
        grad_out: &Tensor<1>,
    ) -> Option<(Tensor<2>, Tensor<2>)> {
        let [n, c0] = actual.dims();
        if n == 0 || c0 != 4 || target.dims() != [n, 4] || grad_out.dims() != [n] {
            return None;
        }
        if actual.dtype() != DType::F32
            || target.dtype() != DType::F32
            || grad_out.dtype() != DType::F32
        {
            return None;
        }
        let device = actual.device().without_autodiff();
        if target.device().without_autodiff() != device
            || grad_out.device().without_autodiff() != device
        {
            return None;
        }
        let DispatchDevice::Cube(cube_device @ CubeDevice::Metal(_)) = device.as_dispatch() else {
            return None;
        };
        let n_u32 = u32::try_from(n).ok()?;
        let blocks = n_u32.div_ceil(256);
        let a = into_contiguous(
            actual
                .clone()
                .without_autodiff()
                .try_into_primitive::<Wgpu>()
                .ok()?,
        );
        let t = into_contiguous(
            target
                .clone()
                .without_autodiff()
                .try_into_primitive::<Wgpu>()
                .ok()?,
        );
        let g = into_contiguous(
            grad_out
                .clone()
                .without_autodiff()
                .try_into_primitive::<Wgpu>()
                .ok()?,
        );
        let client = a.client.clone();
        let ga = client.empty((n * 4 * size_of::<f32>()).max(4));
        let gt = client.empty((n * 4 * size_of::<f32>()).max(4));
        // SAFETY: Contiguous f32 buffers match `[n, 4]` and `[n]` element counts.
        unsafe {
            angle_backward::launch(
                &client,
                CubeCount::Static(blocks, 1, 1),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(a.handle, n * 4),
                BufferArg::from_raw_parts(t.handle, n * 4),
                BufferArg::from_raw_parts(g.handle, n),
                BufferArg::from_raw_parts(ga.clone(), n * 4),
                BufferArg::from_raw_parts(gt.clone(), n * 4),
                n_u32,
            );
        }
        Some((
            Tensor::from_primitive::<Wgpu>(CubeTensor::new_contiguous(
                client.clone(),
                cube_device.clone(),
                [n, 4].into(),
                ga,
                DType::F32,
            )),
            Tensor::from_primitive::<Wgpu>(CubeTensor::new_contiguous(
                client,
                cube_device.clone(),
                [n, 4].into(),
                gt,
                DType::F32,
            )),
        ))
    }
}

/// Geodesic squared rotation error `[N]` between `[N, 4]` `wxyz` quaternions on Metal.
#[must_use]
pub fn rotation_error(actual: &Tensor<2>, target: &Tensor<2>) -> Option<Tensor<1>> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        metal::rotation_error(actual, target)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (actual, target);
        None
    }
}

/// Analytical VJP `(d_actual, d_target)` for [`rotation_error`] on Metal.
#[must_use]
pub fn rotation_error_vjp(
    actual: &Tensor<2>,
    target: &Tensor<2>,
    grad_out: &Tensor<1>,
) -> Option<(Tensor<2>, Tensor<2>)> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        metal::rotation_error_vjp(actual, target, grad_out)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (actual, target, grad_out);
        None
    }
}

#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorData};
    use cubecl::Device as CubeDevice;

    #[test]
    fn rotation_error_and_vjp_match_finite_differences_on_metal() {
        let device =
            Device::new(CubeDevice::metal(Default::default()).expect("native Metal device"));
        let normalize = |mut q: [f32; 4]| {
            let inv = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
                .sqrt()
                .recip();
            for v in &mut q {
                *v *= inv;
            }
            q
        };
        let q_rows = [
            normalize([1.0, 0.1, -0.2, 0.3]),
            normalize([-0.7, 0.4, 0.2, -0.5]),
            normalize([0.2, -0.8, 0.3, 0.1]),
        ];
        let r_rows = [
            normalize([0.9, -0.1, 0.3, -0.2]),
            normalize([0.6, 0.2, -0.5, 0.4]),
            normalize([0.3, 0.7, -0.2, 0.5]),
        ];
        let g_vals = [1.2_f32, -0.7, 0.5];
        let q_flat: Vec<f32> = q_rows.iter().flatten().copied().collect();
        let r_flat: Vec<f32> = r_rows.iter().flatten().copied().collect();

        let q = Tensor::<2>::from_data(TensorData::new(q_flat.clone(), [3, 4]), &device);
        let r = Tensor::<2>::from_data(TensorData::new(r_flat.clone(), [3, 4]), &device);
        let g = Tensor::<1>::from_data(TensorData::new(g_vals.to_vec(), [3]), &device);

        let err = rotation_error(&q, &r)
            .expect("metal rotation_error")
            .into_data()
            .try_into_vec::<f32>()
            .expect("f32");
        let (dq, dr) = rotation_error_vjp(&q, &r, &g).expect("metal rotation_error_vjp");
        let dq = dq.into_data().try_into_vec::<f32>().expect("f32");
        let dr = dr.into_data().try_into_vec::<f32>().expect("f32");

        let eps = 1e-3_f32;
        for row in 0..3 {
            assert!(err[row] > 0.0 && err[row].is_finite());
            for c in 0..4 {
                let mut qp = q_flat.clone();
                let mut qm = q_flat.clone();
                qp[row * 4 + c] += eps;
                qm[row * 4 + c] -= eps;
                let fp = rotation_error(
                    &Tensor::<2>::from_data(TensorData::new(qp, [3, 4]), &device),
                    &r,
                )
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap()[row];
                let fm = rotation_error(
                    &Tensor::<2>::from_data(TensorData::new(qm, [3, 4]), &device),
                    &r,
                )
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap()[row];
                let fd = g_vals[row] * (fp - fm) / (2.0 * eps);
                assert!(
                    (dq[row * 4 + c] - fd).abs() < 5e-3,
                    "dq[{row},{c}]={} fd={fd}",
                    dq[row * 4 + c]
                );

                let mut rp = r_flat.clone();
                let mut rm = r_flat.clone();
                rp[row * 4 + c] += eps;
                rm[row * 4 + c] -= eps;
                let fp = rotation_error(
                    &q,
                    &Tensor::<2>::from_data(TensorData::new(rp, [3, 4]), &device),
                )
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap()[row];
                let fm = rotation_error(
                    &q,
                    &Tensor::<2>::from_data(TensorData::new(rm, [3, 4]), &device),
                )
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap()[row];
                let fd = g_vals[row] * (fp - fm) / (2.0 * eps);
                assert!(
                    (dr[row * 4 + c] - fd).abs() < 5e-3,
                    "dr[{row},{c}]={} fd={fd}",
                    dr[row * 4 + c]
                );
            }
        }
    }
}
