//! Data container for [`crate::sensors::contact_sensor::ContactSensor`].

use crate::sensors::common::{merge_subset_2d, splice_tensor};
use crate::utils::geometry::detach_keep_device;
use burn::tensor::{Bool, Int, Tensor};

/// Per-step contact sensor data (`[N, B]` for `B` tracked bodies).
#[derive(Clone)]
pub struct ContactSensorData {
    /// Normal contact force magnitude `[N, B]` (N).
    pub forces: Tensor<2>,
    /// Binary contact indicator `{0.0, 1.0}` `[N, B]`.
    pub in_contact: Tensor<2>,
    /// Time spent in air since last detach in seconds `[N, B]`.
    pub current_air_time: Tensor<2>,
    /// Time spent in air before last contact in seconds `[N, B]`.
    pub last_air_time: Tensor<2>,
    /// Time spent in contact since last contact in seconds `[N, B]`.
    pub current_contact_time: Tensor<2>,
    /// Time spent in contact before last detach in seconds `[N, B]`.
    pub last_contact_time: Tensor<2>,
}

impl ContactSensorData {
    #[must_use]
    pub fn detached(&self) -> Self {
        Self {
            forces: detach_keep_device(&self.forces),
            in_contact: detach_keep_device(&self.in_contact),
            current_air_time: detach_keep_device(&self.current_air_time),
            last_air_time: detach_keep_device(&self.last_air_time),
            current_contact_time: detach_keep_device(&self.current_contact_time),
            last_contact_time: detach_keep_device(&self.last_contact_time),
        }
    }

    #[must_use]
    pub fn splice(self, mask_2d: &Tensor<2, Bool>, reset: &Self) -> Self {
        Self {
            forces: splice_tensor(mask_2d, &reset.forces, self.forces),
            in_contact: splice_tensor(mask_2d, &reset.in_contact, self.in_contact),
            current_air_time: splice_tensor(
                mask_2d,
                &reset.current_air_time,
                self.current_air_time,
            ),
            last_air_time: splice_tensor(mask_2d, &reset.last_air_time, self.last_air_time),
            current_contact_time: splice_tensor(
                mask_2d,
                &reset.current_contact_time,
                self.current_contact_time,
            ),
            last_contact_time: splice_tensor(
                mask_2d,
                &reset.last_contact_time,
                self.last_contact_time,
            ),
        }
    }

    #[must_use]
    pub fn merge_subset(self, sub: &Self, gather_idx: &Tensor<1, Int>) -> Self {
        Self {
            forces: merge_subset_2d(self.forces, &sub.forces, gather_idx),
            in_contact: merge_subset_2d(self.in_contact, &sub.in_contact, gather_idx),
            current_air_time: merge_subset_2d(
                self.current_air_time,
                &sub.current_air_time,
                gather_idx,
            ),
            last_air_time: merge_subset_2d(self.last_air_time, &sub.last_air_time, gather_idx),
            current_contact_time: merge_subset_2d(
                self.current_contact_time,
                &sub.current_contact_time,
                gather_idx,
            ),
            last_contact_time: merge_subset_2d(
                self.last_contact_time,
                &sub.last_contact_time,
                gather_idx,
            ),
        }
    }
}
