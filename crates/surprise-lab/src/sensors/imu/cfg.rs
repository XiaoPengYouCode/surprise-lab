//! Configuration for [`crate::sensors::imu::Imu`].

use crate::sensors::common::OffsetCfg;
use crate::{Error, Result};
use serde::{Deserialize, Serialize};

/// Configuration for a virtual [`crate::sensors::imu::Imu`] mounted on `body_name`
/// (`None` = root / torso).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ImuCfg {
    pub body_name: Option<String>,
    /// Fixed sensor pose offset `(pos, rot)` relative to the parent link frame.
    #[serde(default)]
    pub offset: OffsetCfg,
    /// Linear acceleration noise amplitude (m/s²).
    pub lin_acc_noise: f32,
    /// Angular velocity noise amplitude (rad/s).
    pub ang_vel_noise: f32,
    /// Constant per-episode linear acceleration bias range (m/s²).
    pub lin_acc_bias: f32,
    /// Constant per-episode angular velocity bias range (rad/s).
    pub ang_vel_bias: f32,
    /// Sensor readout delay in control steps (`0..=4`).
    pub delay_steps: u32,
}

impl ImuCfg {
    pub fn validate(&self) -> Result<()> {
        self.offset.validate("sensors.imu.offset")?;
        for (field, val) in [
            ("sensors.imu.lin_acc_noise", self.lin_acc_noise),
            ("sensors.imu.ang_vel_noise", self.ang_vel_noise),
            ("sensors.imu.lin_acc_bias", self.lin_acc_bias),
            ("sensors.imu.ang_vel_bias", self.ang_vel_bias),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(Error::InvalidConfig {
                    field,
                    reason: format!("expected finite value >= 0, got {val}"),
                });
            }
        }
        if self.delay_steps > 4 {
            return Err(Error::InvalidConfig {
                field: "sensors.imu.delay_steps",
                reason: format!("delay_steps ({}) exceeds max 4", self.delay_steps),
            });
        }
        Ok(())
    }
}
