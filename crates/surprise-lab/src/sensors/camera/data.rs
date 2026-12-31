//! Data and state containers for [`crate::sensors::camera::TiledCamera`].

use crate::sensors::common::{merge_subset_2d, merge_subset_tensor, splice_tensor};
use crate::utils::geometry::detach_keep_device;
use burn::tensor::{Bool, Int, Tensor};

fn splice_4d_float(mask: &Tensor<1, Bool>, reset: &Tensor<4>, next: Tensor<4>) -> Tensor<4> {
    let dims = next.dims();
    let m = mask
        .clone()
        .unsqueeze_dim::<2>(1)
        .unsqueeze_dim::<3>(2)
        .unsqueeze_dim::<4>(3)
        .expand(dims);
    next.mask_where(m, reset.clone())
}

fn splice_4d_int(
    mask: &Tensor<1, Bool>,
    reset: &Tensor<4, Int>,
    next: Tensor<4, Int>,
) -> Tensor<4, Int> {
    let dims = next.dims();
    let m = mask
        .clone()
        .unsqueeze_dim::<2>(1)
        .unsqueeze_dim::<3>(2)
        .unsqueeze_dim::<4>(3)
        .expand(dims);
    next.mask_where(m, reset.clone())
}

fn merge_subset_4d_int(
    cur: &Tensor<4, Int>,
    sub: &Tensor<4, Int>,
    gather_idx: &Tensor<1, Int>,
) -> Tensor<4, Int> {
    Tensor::cat(vec![cur.clone(), sub.clone()], 0).select(0, gather_idx.clone())
}

/// Batched multi-modal camera outputs produced by [`crate::sensors::camera::TiledCamera`].
///
/// Every image buffer follows Isaac Lab's `[N, H, W, C]` channel-last layout.
#[derive(Clone)]
pub struct TiledCameraData {
    /// Camera origin world position `[N, 3]`.
    pub pos_w: Tensor<2>,
    /// Camera world orientation `[N, 4]` (`wxyz`, OpenGL optical convention).
    pub quat_w: Tensor<2>,
    /// Image dimensions `[height, width]`.
    pub image_shape: [usize; 2],
    /// Shaded RGB color image `[N, H, W, 3]` in `[0, 1]`.
    pub rgb: Option<Tensor<4>>,
    /// Planar depth `[N, H, W, 1]` (m).
    pub distance_to_image_plane: Option<Tensor<4>>,
    /// Euclidean ray distance `[N, H, W, 1]` (m).
    pub distance_to_camera: Option<Tensor<4>>,
    /// World-space surface normals `[N, H, W, 3]`.
    pub normals_w: Option<Tensor<4>>,
    /// Semantic class IDs `[N, H, W, 1]` (`Int`).
    pub semantic_segmentation: Option<Tensor<4, Int>>,
    /// Per-instance IDs `[N, H, W, 1]` (`Int`).
    pub instance_segmentation: Option<Tensor<4, Int>>,
}

impl TiledCameraData {
    #[must_use]
    pub fn depth(&self) -> Option<&Tensor<4>> {
        self.distance_to_image_plane
            .as_ref()
            .or(self.distance_to_camera.as_ref())
    }

    #[must_use]
    pub fn detached(&self) -> Self {
        Self {
            pos_w: detach_keep_device(&self.pos_w),
            quat_w: detach_keep_device(&self.quat_w),
            image_shape: self.image_shape,
            rgb: self.rgb.as_ref().map(detach_keep_device),
            distance_to_image_plane: self
                .distance_to_image_plane
                .as_ref()
                .map(detach_keep_device),
            distance_to_camera: self.distance_to_camera.as_ref().map(detach_keep_device),
            normals_w: self.normals_w.as_ref().map(detach_keep_device),
            semantic_segmentation: self.semantic_segmentation.clone(),
            instance_segmentation: self.instance_segmentation.clone(),
        }
    }

    #[must_use]
    pub fn splice(self, mask: &Tensor<1, Bool>, mask_2d: &Tensor<2, Bool>, reset: &Self) -> Self {
        Self {
            pos_w: splice_tensor(mask_2d, &reset.pos_w, self.pos_w),
            quat_w: splice_tensor(mask_2d, &reset.quat_w, self.quat_w),
            image_shape: self.image_shape,
            rgb: self
                .rgb
                .zip(reset.rgb.as_ref())
                .map(|(c, r)| splice_4d_float(mask, r, c)),
            distance_to_image_plane: self
                .distance_to_image_plane
                .zip(reset.distance_to_image_plane.as_ref())
                .map(|(c, r)| splice_4d_float(mask, r, c)),
            distance_to_camera: self
                .distance_to_camera
                .zip(reset.distance_to_camera.as_ref())
                .map(|(c, r)| splice_4d_float(mask, r, c)),
            normals_w: self
                .normals_w
                .zip(reset.normals_w.as_ref())
                .map(|(c, r)| splice_4d_float(mask, r, c)),
            semantic_segmentation: self
                .semantic_segmentation
                .zip(reset.semantic_segmentation.as_ref())
                .map(|(c, r)| splice_4d_int(mask, r, c)),
            instance_segmentation: self
                .instance_segmentation
                .zip(reset.instance_segmentation.as_ref())
                .map(|(c, r)| splice_4d_int(mask, r, c)),
        }
    }

    #[must_use]
    pub fn merge_subset(self, sub: &Self, gather_idx: &Tensor<1, Int>) -> Self {
        Self {
            pos_w: merge_subset_2d(self.pos_w, &sub.pos_w, gather_idx),
            quat_w: merge_subset_2d(self.quat_w, &sub.quat_w, gather_idx),
            image_shape: self.image_shape,
            rgb: self
                .rgb
                .zip(sub.rgb.as_ref())
                .map(|(c, s)| merge_subset_tensor(&c, s, gather_idx)),
            distance_to_image_plane: self
                .distance_to_image_plane
                .zip(sub.distance_to_image_plane.as_ref())
                .map(|(c, s)| merge_subset_tensor(&c, s, gather_idx)),
            distance_to_camera: self
                .distance_to_camera
                .zip(sub.distance_to_camera.as_ref())
                .map(|(c, s)| merge_subset_tensor(&c, s, gather_idx)),
            normals_w: self
                .normals_w
                .zip(sub.normals_w.as_ref())
                .map(|(c, s)| merge_subset_tensor(&c, s, gather_idx)),
            semantic_segmentation: self
                .semantic_segmentation
                .zip(sub.semantic_segmentation.as_ref())
                .map(|(c, s)| merge_subset_4d_int(&c, s, gather_idx)),
            instance_segmentation: self
                .instance_segmentation
                .zip(sub.instance_segmentation.as_ref())
                .map(|(c, s)| merge_subset_4d_int(&c, s, gather_idx)),
        }
    }

    /// Packs a batched `[N, H, W, C]` image tensor into a single tiled mosaic `[rows * H, cols * W, C]`
    /// on-device (padding trailing unused tiles with zeros when `N` is not divisible by `cols`).
    #[must_use]
    pub fn tile_mosaic(images: &Tensor<4>, cols: usize) -> Tensor<3> {
        let [n, h, w, c] = images.dims();
        let cols = cols.max(1).min(n.max(1));
        let rows = n.div_ceil(cols);
        let padded = if rows * cols > n {
            let pad = Tensor::zeros([rows * cols - n, h, w, c], &images.device());
            Tensor::cat(vec![images.clone(), pad], 0)
        } else {
            images.clone()
        };
        // [rows, cols, H, W, C] -> [rows, H, cols, W, C] -> [rows*H, cols*W, C]
        padded
            .reshape([rows, cols, h, w, c])
            .swap_dims(1, 2)
            .reshape([rows * h, cols * w, c])
    }
}

/// Per-step cadence state for [`crate::sensors::camera::TiledCamera`].
#[derive(Clone, Copy, Debug)]
pub struct TiledCameraState {
    pub step: u64,
}
