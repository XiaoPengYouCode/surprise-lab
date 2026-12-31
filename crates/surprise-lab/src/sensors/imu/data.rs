//! Data and per-world state containers for [`crate::sensors::imu::Imu`].

use crate::sensors::common::{DelayQueue, merge_subset_2d, splice_tensor};
use crate::utils::geometry::detach_keep_device;
use burn::tensor::{Bool, Int, Tensor};

/// Per-step virtual IMU data (`[N, 3]` each, body frame).
#[derive(Clone)]
pub struct ImuData {
    pub lin_acc: Tensor<2>,
    pub ang_vel: Tensor<2>,
    pub projected_gravity: Tensor<2>,
}

impl ImuData {
    #[must_use]
    pub fn detached(&self) -> Self {
        Self {
            lin_acc: detach_keep_device(&self.lin_acc),
            ang_vel: detach_keep_device(&self.ang_vel),
            projected_gravity: detach_keep_device(&self.projected_gravity),
        }
    }

    #[must_use]
    pub fn splice(self, mask_2d: &Tensor<2, Bool>, reset: &Self) -> Self {
        Self {
            lin_acc: splice_tensor(mask_2d, &reset.lin_acc, self.lin_acc),
            ang_vel: splice_tensor(mask_2d, &reset.ang_vel, self.ang_vel),
            projected_gravity: splice_tensor(
                mask_2d,
                &reset.projected_gravity,
                self.projected_gravity,
            ),
        }
    }

    #[must_use]
    pub fn merge_subset(self, sub: &Self, gather_idx: &Tensor<1, Int>) -> Self {
        Self {
            lin_acc: merge_subset_2d(self.lin_acc, &sub.lin_acc, gather_idx),
            ang_vel: merge_subset_2d(self.ang_vel, &sub.ang_vel, gather_idx),
            projected_gravity: merge_subset_2d(
                self.projected_gravity,
                &sub.projected_gravity,
                gather_idx,
            ),
        }
    }
}

/// Per-world stateful buffers owned by an [`crate::sensors::imu::Imu`].
#[derive(Clone)]
pub struct ImuState {
    pub lin_bias: Tensor<2>,
    pub ang_bias: Tensor<2>,
    pub prev_vel: Tensor<2>,
    pub(crate) delay_queue: DelayQueue<ImuData>,
}

impl ImuState {
    #[must_use]
    pub fn detached(&self) -> Self {
        Self {
            lin_bias: detach_keep_device(&self.lin_bias),
            ang_bias: detach_keep_device(&self.ang_bias),
            prev_vel: detach_keep_device(&self.prev_vel),
            delay_queue: self.delay_queue.map(ImuData::detached),
        }
    }

    #[must_use]
    pub fn splice(self, mask_2d: &Tensor<2, Bool>, reset: &Self) -> Self {
        Self {
            lin_bias: splice_tensor(mask_2d, &reset.lin_bias, self.lin_bias),
            ang_bias: splice_tensor(mask_2d, &reset.ang_bias, self.ang_bias),
            prev_vel: splice_tensor(mask_2d, &reset.prev_vel, self.prev_vel),
            delay_queue: self
                .delay_queue
                .zip_with(&reset.delay_queue, |c, r| c.splice(mask_2d, r)),
        }
    }

    #[must_use]
    pub fn merge_subset(self, sub: &Self, gather_idx: &Tensor<1, Int>) -> Self {
        Self {
            lin_bias: merge_subset_2d(self.lin_bias, &sub.lin_bias, gather_idx),
            ang_bias: merge_subset_2d(self.ang_bias, &sub.ang_bias, gather_idx),
            prev_vel: merge_subset_2d(self.prev_vel, &sub.prev_vel, gather_idx),
            delay_queue: self
                .delay_queue
                .zip_with(&sub.delay_queue, |c, r| c.merge_subset(r, gather_idx)),
        }
    }
}
