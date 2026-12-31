//! Data container for [`crate::sensors::frame_transformer::FrameTransformer`].

use crate::sensors::common::{merge_subset_2d, merge_subset_tensor, splice_tensor};
use crate::utils::geometry::detach_keep_device;
use burn::tensor::{Bool, Int, Tensor};

fn splice_3d(mask: &Tensor<1, Bool>, reset: &Tensor<3>, next: Tensor<3>) -> Tensor<3> {
    let dims = next.dims();
    let m = mask
        .clone()
        .unsqueeze_dim::<2>(1)
        .unsqueeze_dim::<3>(2)
        .expand(dims);
    next.mask_where(m, reset.clone())
}

/// Per-step SE(3) frame-transform readings (`[N, M, 3]` / `[N, M, 4]` for `M` target frames).
///
/// Field names match Isaac Lab's `BaseFrameTransformerData`.
#[derive(Clone)]
pub struct FrameTransformerData {
    /// Target frame names matching axis 1 ordering.
    pub target_frame_names: Vec<String>,
    /// Source frame position in world frame `[N, 3]`.
    pub source_pos_w: Tensor<2>,
    /// Source frame orientation in world frame `[N, 4]` (`wxyz`).
    pub source_quat_w: Tensor<2>,
    /// Target frame positions in world frame `[N, M, 3]`.
    pub target_pos_w: Tensor<3>,
    /// Target frame orientations in world frame `[N, M, 4]` (`wxyz`).
    pub target_quat_w: Tensor<3>,
    /// Target frame positions expressed in the source frame `[N, M, 3]`.
    pub target_pos_source: Tensor<3>,
    /// Target frame orientations expressed in the source frame `[N, M, 4]` (`wxyz`).
    pub target_quat_source: Tensor<3>,
}

impl FrameTransformerData {
    #[must_use]
    pub fn detached(&self) -> Self {
        Self {
            target_frame_names: self.target_frame_names.clone(),
            source_pos_w: detach_keep_device(&self.source_pos_w),
            source_quat_w: detach_keep_device(&self.source_quat_w),
            target_pos_w: detach_keep_device(&self.target_pos_w),
            target_quat_w: detach_keep_device(&self.target_quat_w),
            target_pos_source: detach_keep_device(&self.target_pos_source),
            target_quat_source: detach_keep_device(&self.target_quat_source),
        }
    }

    #[must_use]
    pub fn splice(self, mask: &Tensor<1, Bool>, mask_2d: &Tensor<2, Bool>, reset: &Self) -> Self {
        Self {
            target_frame_names: self.target_frame_names,
            source_pos_w: splice_tensor(mask_2d, &reset.source_pos_w, self.source_pos_w),
            source_quat_w: splice_tensor(mask_2d, &reset.source_quat_w, self.source_quat_w),
            target_pos_w: splice_3d(mask, &reset.target_pos_w, self.target_pos_w),
            target_quat_w: splice_3d(mask, &reset.target_quat_w, self.target_quat_w),
            target_pos_source: splice_3d(mask, &reset.target_pos_source, self.target_pos_source),
            target_quat_source: splice_3d(mask, &reset.target_quat_source, self.target_quat_source),
        }
    }

    #[must_use]
    pub fn merge_subset(self, sub: &Self, gather_idx: &Tensor<1, Int>) -> Self {
        Self {
            target_frame_names: self.target_frame_names,
            source_pos_w: merge_subset_2d(self.source_pos_w, &sub.source_pos_w, gather_idx),
            source_quat_w: merge_subset_2d(self.source_quat_w, &sub.source_quat_w, gather_idx),
            target_pos_w: merge_subset_tensor(&self.target_pos_w, &sub.target_pos_w, gather_idx),
            target_quat_w: merge_subset_tensor(&self.target_quat_w, &sub.target_quat_w, gather_idx),
            target_pos_source: merge_subset_tensor(
                &self.target_pos_source,
                &sub.target_pos_source,
                gather_idx,
            ),
            target_quat_source: merge_subset_tensor(
                &self.target_quat_source,
                &sub.target_quat_source,
                gather_idx,
            ),
        }
    }
}
