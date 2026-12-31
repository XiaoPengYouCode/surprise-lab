//! Data and per-world state containers for [`crate::sensors::ray_caster::RayCaster`] and
//! [`crate::sensors::ray_caster::RayCasterCamera`].

use crate::sensors::common::{
    DelayQueue, merge_subset_2d, merge_subset_tensor, splice_mask_tensor, splice_tensor,
};
use crate::utils::geometry::detach_keep_device;
use burn::tensor::{Bool, Int, Tensor};

#[derive(Clone)]
pub struct RayCasterData {
    pub pos_w: Tensor<2>,
    pub quat_w: Tensor<2>,
    pub ray_hits_w: Tensor<3>,
    pub distances: Tensor<2>,
    pub normals_w: Option<Tensor<3>>,
}

impl RayCasterData {
    #[must_use]
    pub fn detached(&self) -> Self {
        Self {
            pos_w: detach_keep_device(&self.pos_w),
            quat_w: detach_keep_device(&self.quat_w),
            ray_hits_w: detach_keep_device(&self.ray_hits_w),
            distances: detach_keep_device(&self.distances),
            normals_w: self.normals_w.as_ref().map(detach_keep_device),
        }
    }

    #[must_use]
    pub fn splice(&self, mask: &Tensor<1, Bool>, reset: &Self) -> Self {
        let m2 = mask.clone().unsqueeze_dim::<2>(1);
        let m3 = m2.clone().unsqueeze_dim::<3>(2);
        Self {
            pos_w: splice_mask_tensor(&m2, &reset.pos_w, &self.pos_w),
            quat_w: splice_mask_tensor(&m2, &reset.quat_w, &self.quat_w),
            ray_hits_w: splice_mask_tensor(&m3, &reset.ray_hits_w, &self.ray_hits_w),
            distances: splice_mask_tensor(&m2, &reset.distances, &self.distances),
            normals_w: match (&self.normals_w, &reset.normals_w) {
                (Some(cur), Some(res)) => Some(splice_mask_tensor(&m3, res, cur)),
                (cur, _) => cur.clone(),
            },
        }
    }

    #[must_use]
    pub fn merge_subset(&self, sub: &Self, gather_idx: &Tensor<1, Int>) -> Self {
        Self {
            pos_w: merge_subset_tensor(&self.pos_w, &sub.pos_w, gather_idx),
            quat_w: merge_subset_tensor(&self.quat_w, &sub.quat_w, gather_idx),
            ray_hits_w: merge_subset_tensor(&self.ray_hits_w, &sub.ray_hits_w, gather_idx),
            distances: merge_subset_tensor(&self.distances, &sub.distances, gather_idx),
            normals_w: match (&self.normals_w, &sub.normals_w) {
                (Some(cur), Some(res)) => Some(merge_subset_tensor(cur, res, gather_idx)),
                (cur, _) => cur.clone(),
            },
        }
    }
}

/// Per-world stateful buffers owned by a [`crate::sensors::ray_caster::RayCaster`].
#[derive(Clone)]
pub struct RayCasterState {
    pub drift: Tensor<2>,
    pub step: u64,
}

impl RayCasterState {
    #[must_use]
    pub fn detached(&self) -> Self {
        Self {
            drift: detach_keep_device(&self.drift),
            step: self.step,
        }
    }

    #[must_use]
    pub fn splice(self, mask_2d: &Tensor<2, Bool>, reset: &Self) -> Self {
        Self {
            drift: splice_tensor(mask_2d, &reset.drift, self.drift),
            step: self.step,
        }
    }

    #[must_use]
    pub fn merge_subset(self, sub: &Self, gather_idx: &Tensor<1, Int>) -> Self {
        Self {
            drift: merge_subset_2d(self.drift, &sub.drift, gather_idx),
            step: self.step,
        }
    }
}

#[derive(Clone)]
pub struct RayCasterCameraData {
    pub pos_w: Tensor<2>,
    pub quat_w: Tensor<2>,
    pub distance_to_image_plane: Option<Tensor<3>>,
    pub distance_to_camera: Option<Tensor<3>>,
    pub normals: Option<Tensor<4>>,
    pub ray_hits_w: Tensor<3>,
}

impl RayCasterCameraData {
    #[must_use]
    pub fn detached(&self) -> Self {
        Self {
            pos_w: detach_keep_device(&self.pos_w),
            quat_w: detach_keep_device(&self.quat_w),
            distance_to_image_plane: self
                .distance_to_image_plane
                .as_ref()
                .map(detach_keep_device),
            distance_to_camera: self.distance_to_camera.as_ref().map(detach_keep_device),
            normals: self.normals.as_ref().map(detach_keep_device),
            ray_hits_w: detach_keep_device(&self.ray_hits_w),
        }
    }

    #[must_use]
    pub fn splice(&self, mask: &Tensor<1, Bool>, reset: &Self) -> Self {
        let m2 = mask.clone().unsqueeze_dim::<2>(1);
        let m3 = m2.clone().unsqueeze_dim::<3>(2);
        let m4 = m3.clone().unsqueeze_dim::<4>(3);
        Self {
            pos_w: splice_mask_tensor(&m2, &reset.pos_w, &self.pos_w),
            quat_w: splice_mask_tensor(&m2, &reset.quat_w, &self.quat_w),
            distance_to_image_plane: match (
                &self.distance_to_image_plane,
                &reset.distance_to_image_plane,
            ) {
                (Some(cur), Some(res)) => Some(splice_mask_tensor(&m3, res, cur)),
                (cur, _) => cur.clone(),
            },
            distance_to_camera: match (&self.distance_to_camera, &reset.distance_to_camera) {
                (Some(cur), Some(res)) => Some(splice_mask_tensor(&m3, res, cur)),
                (cur, _) => cur.clone(),
            },
            normals: match (&self.normals, &reset.normals) {
                (Some(cur), Some(res)) => Some(splice_mask_tensor(&m4, res, cur)),
                (cur, _) => cur.clone(),
            },
            ray_hits_w: splice_mask_tensor(&m3, &reset.ray_hits_w, &self.ray_hits_w),
        }
    }

    #[must_use]
    pub fn merge_subset(&self, sub: &Self, gather_idx: &Tensor<1, Int>) -> Self {
        Self {
            pos_w: merge_subset_tensor(&self.pos_w, &sub.pos_w, gather_idx),
            quat_w: merge_subset_tensor(&self.quat_w, &sub.quat_w, gather_idx),
            distance_to_image_plane: match (
                &self.distance_to_image_plane,
                &sub.distance_to_image_plane,
            ) {
                (Some(cur), Some(res)) => Some(merge_subset_tensor(cur, res, gather_idx)),
                (cur, _) => cur.clone(),
            },
            distance_to_camera: match (&self.distance_to_camera, &sub.distance_to_camera) {
                (Some(cur), Some(res)) => Some(merge_subset_tensor(cur, res, gather_idx)),
                (cur, _) => cur.clone(),
            },
            normals: match (&self.normals, &sub.normals) {
                (Some(cur), Some(res)) => Some(merge_subset_tensor(cur, res, gather_idx)),
                (cur, _) => cur.clone(),
            },
            ray_hits_w: merge_subset_tensor(&self.ray_hits_w, &sub.ray_hits_w, gather_idx),
        }
    }

    #[must_use]
    pub fn depth(&self) -> Option<&Tensor<3>> {
        self.distance_to_image_plane
            .as_ref()
            .or(self.distance_to_camera.as_ref())
    }
}

/// Per-world stateful buffers owned by a [`crate::sensors::ray_caster::RayCasterCamera`].
#[derive(Clone)]
pub struct RayCasterCameraState {
    pub drift: Tensor<2>,
    pub rot_offset: Tensor<2>,
    pub(crate) delay_queue: DelayQueue<RayCasterCameraData>,
    pub step: u64,
}

impl RayCasterCameraState {
    #[must_use]
    pub fn detached(&self) -> Self {
        Self {
            drift: detach_keep_device(&self.drift),
            rot_offset: detach_keep_device(&self.rot_offset),
            delay_queue: self.delay_queue.map(RayCasterCameraData::detached),
            step: self.step,
        }
    }

    #[must_use]
    pub fn splice(self, mask: &Tensor<1, Bool>, mask_2d: &Tensor<2, Bool>, reset: &Self) -> Self {
        Self {
            drift: splice_tensor(mask_2d, &reset.drift, self.drift),
            rot_offset: splice_tensor(mask_2d, &reset.rot_offset, self.rot_offset),
            delay_queue: self
                .delay_queue
                .zip_with(&reset.delay_queue, |c, r| c.splice(mask, r)),
            step: self.step,
        }
    }

    #[must_use]
    pub fn merge_subset(self, sub: &Self, gather_idx: &Tensor<1, Int>) -> Self {
        Self {
            drift: merge_subset_2d(self.drift, &sub.drift, gather_idx),
            rot_offset: merge_subset_2d(self.rot_offset, &sub.rot_offset, gather_idx),
            delay_queue: self
                .delay_queue
                .zip_with(&sub.delay_queue, |c, r| c.merge_subset(r, gather_idx)),
            step: self.step,
        }
    }
}
