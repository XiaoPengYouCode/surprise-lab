//! Configuration types for [`crate::sensors::frame_transformer::FrameTransformer`].

use crate::sensors::common::OffsetCfg;
use crate::{Error, Result};
use serde::{Deserialize, Serialize};

/// Target coordinate frame specification inside [`FrameTransformerCfg`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameCfg {
    /// Body name (robot link name or scene rigid object name; `None` = robot root link).
    #[serde(default)]
    pub body_name: Option<String>,
    /// Optional user-defined name for this frame (defaults to `body_name` or `"root"`).
    #[serde(default)]
    pub name: Option<String>,
    /// Pose offset `(pos, rot)` relative to the parent body frame.
    #[serde(default)]
    pub offset: OffsetCfg,
}

impl FrameCfg {
    /// Convenience constructor for a named body frame with identity offset.
    #[must_use]
    pub fn body(body_name: impl Into<String>) -> Self {
        Self {
            body_name: Some(body_name.into()),
            name: None,
            offset: OffsetCfg::default(),
        }
    }

    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    #[must_use]
    pub fn with_offset(mut self, offset: OffsetCfg) -> Self {
        self.offset = offset;
        self
    }

    pub fn validate(&self) -> Result<()> {
        if let Some(b) = &self.body_name
            && b.trim().is_empty()
        {
            return Err(Error::InvalidConfig {
                field: "sensors.frame_transformer.target_frames.body_name",
                reason: "body_name must be non-empty when specified".into(),
            });
        }
        if let Some(n) = &self.name
            && n.trim().is_empty()
        {
            return Err(Error::InvalidConfig {
                field: "sensors.frame_transformer.target_frames.name",
                reason: "frame name must be non-empty when specified".into(),
            });
        }
        self.offset
            .validate("sensors.frame_transformer.target_frames.offset")
    }
}

/// Configuration for [`crate::sensors::frame_transformer::FrameTransformer`].
///
/// Mirrors Isaac Lab's `FrameTransformerCfg`: tracks one or more target frames (on robot links
/// or scene rigid objects) expressed both in world coordinates and relative to a source frame.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameTransformerCfg {
    /// Source body name (robot link name or scene rigid object name; `None` = robot root link).
    #[serde(default)]
    pub source_body: Option<String>,
    /// Pose offset of the source frame relative to `source_body`.
    #[serde(default)]
    pub source_frame_offset: OffsetCfg,
    /// Ordered list of target frames tracked relative to the source frame.
    pub target_frames: Vec<FrameCfg>,
}

impl FrameTransformerCfg {
    pub fn validate(&self) -> Result<()> {
        if let Some(b) = &self.source_body
            && b.trim().is_empty()
        {
            return Err(Error::InvalidConfig {
                field: "sensors.frame_transformer.source_body",
                reason: "source_body must be non-empty when specified".into(),
            });
        }
        self.source_frame_offset
            .validate("sensors.frame_transformer.source_frame_offset")?;
        if self.target_frames.is_empty() {
            return Err(Error::InvalidConfig {
                field: "sensors.frame_transformer.target_frames",
                reason: "frame_transformer requires at least one target frame".into(),
            });
        }
        for frame in &self.target_frames {
            frame.validate()?;
        }
        Ok(())
    }
}
