//! Surprise Kernel: custom GPU/CPU kernels organized as one top-level module per kernel family.

pub mod activation;
pub mod clip;
pub mod gather;
pub mod history;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod math;
pub mod ops;
pub mod quat;
pub mod random;

/// Returns `true` when `device` targets native Apple Metal via CubeCL.
#[must_use]
pub fn is_metal_device(device: &burn::tensor::Device) -> bool {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        matches!(
            device.clone().without_autodiff().as_dispatch(),
            burn_dispatch::DispatchDevice::Cube(cubecl::Device::Metal(_))
        )
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = device;
        false
    }
}

/// Returns the default native Metal Burn device when `feature = "metal"` is enabled on macOS.
#[must_use]
pub fn default_metal_device() -> Option<burn::tensor::Device> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        cubecl::Device::metal(Default::default())
            .ok()
            .map(burn::tensor::Device::new)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        None
    }
}
