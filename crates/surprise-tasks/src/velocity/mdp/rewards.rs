//! Locomotion / stairs / jump differentiable reward terms (`"velocity::*"`) registered into
//! [`surprise_lab::managers::TermRegistry`].
//!
//! Framework-general regularization and tracking rewards (`action_*`, `joint_*`, `torque_l2`,
//! `flat_orientation_l2`, `lin_vel_z_l2`, `ang_vel_xy_l2`, `torso_*`, `alive_bonus`,
//! `base_height_target`, `feet_air_time`, `undesired_contacts`, `track_lin_vel_xy`,
//! `track_ang_vel_z`) remain in `surprise_lab::envs::mdp::rewards`.

use crate::velocity::mdp::commands::GaitPhaseCommand;
use burn::tensor::{
    Device, Int, Tensor, TensorData,
    activation::{relu, sigmoid},
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use surprise_lab::assets::Model;
use surprise_lab::envs::mdp::commands::{JumpCommand, UniformVelocityCommand};
use surprise_lab::envs::mdp::{relative_root_z, resolve_contact_reading, validate_opt_sensor_name};
use surprise_lab::envs::{EnvView, RewardTermCfg};
use surprise_lab::managers::{
    CommandTerm, CompileContext, RewardFactory, parse_params, register_reward_term,
};
use surprise_lab::terrains::TerrainSampler;
use surprise_lab::utils::geometry::{
    ChainStep, Kinematics, conjugate, cross, gravity, part, rotate, unit_root, yaw,
};
use surprise_lab::{Error as LabError, Result as LabResult};

/// Registry function ID for integrated world-frame heading alignment penalty (`1 - <f_hat, h_ref>`).
pub const FUNC_TRACK_HEADING: &str = "velocity::track_heading";
/// Registry function ID for forward-clamped world-frame virtual carrot progress & lateral drift penalty.
pub const FUNC_TRACK_CARROT: &str = "velocity::track_carrot";
/// Registry function ID for support-foot-referenced exponential base height reward.
pub const FUNC_BASE_HEIGHT_ABOVE_SUPPORT: &str = "velocity::base_height_above_support";
/// Registry function ID for smooth differentiable anti-idle / anti-freeze penalty.
pub const FUNC_IDLE_PENALTY: &str = "velocity::idle_penalty";
/// Registry function ID for time-localized zero-TO jump apex height reward.
pub const FUNC_JUMP_APEX_HEIGHT: &str = "velocity::jump_apex_height";
/// Registry function ID for grounded foot sliding penalty.
pub const FUNC_FEET_SLIDE: &str = "velocity::feet_slide";
/// Registry function ID for SHADOW planar foothold cut-off + STE gradient penalty.
pub const FUNC_FOOT_UNSAFE_EDGE: &str = "velocity::foot_unsafe_edge";
/// Registry function ID for gait-phase-modulated foot swing clearance penalty.
pub const FUNC_GAIT_PHASE_CLEARANCE: &str = "velocity::gait_phase_clearance";
/// Registry function ID for gait-phase-modulated stance/swing contact matching reward.
pub const FUNC_GAIT_PHASE_CONTACT: &str = "velocity::gait_phase_contact";
/// Registry function ID for gait-phase touchdown step-over advancement penalty.
pub const FUNC_GAIT_STEP_OVER: &str = "velocity::gait_step_over";
/// Registry function ID for near-ground downward foot impact velocity penalty.
pub const FUNC_FOOT_IMPACT_VEL: &str = "velocity::foot_impact_vel";
/// Registry function ID for minimum inter-foot lateral separation penalty.
pub const FUNC_FEET_TOO_NEAR: &str = "velocity::feet_too_near";
/// Registry function ID for flat foot orientation (projected gravity XY squared) penalty.
pub const FUNC_FEET_ORIENTATION_L2: &str = "velocity::feet_orientation_l2";
/// Registry function ID for zero-command standing stillness penalty.
pub const FUNC_STAND_STILL: &str = "velocity::stand_still";
/// Registry function ID for contralateral anti-phase hip-to-shoulder arm swing coupling penalty.
pub const FUNC_ARM_SWING_COUPLING: &str = "velocity::arm_swing_coupling";
/// Registry function ID for differentiable LAFAN1-fitted phase-conditioned human walking prior.
pub const FUNC_HUMAN_GAIT_REF: &str = "velocity::human_gait_ref";

fn default_edge_step_threshold() -> f64 {
    0.03
}

fn default_edge_kappa_max() -> f64 {
    0.4
}

fn default_edge_descent_clearance() -> f64 {
    0.04
}

fn default_gait_flat_height() -> f64 {
    0.08
}

fn default_gait_stair_height() -> f64 {
    0.18
}

fn default_gait_terrain_probe_radius() -> f64 {
    0.24
}

fn default_gait_lower_margin() -> f64 {
    0.01
}

fn default_gait_upper_margin() -> f64 {
    0.03
}

fn default_gait_stance_weight() -> f64 {
    2.0
}

fn default_gait_upper_weight() -> f64 {
    0.5
}

fn default_gait_contact_height() -> f64 {
    0.025
}

fn default_gait_contact_temp() -> f64 {
    0.01
}

fn default_feet_min_dist() -> f64 {
    0.16
}

fn default_support_height_std() -> f64 {
    0.12
}

fn default_idle_cmd_threshold() -> f64 {
    0.20
}

fn default_idle_min_vel_ratio() -> f64 {
    0.50
}

fn default_carrot_fwd_weight() -> f64 {
    0.5
}

fn default_carrot_lat_weight() -> f64 {
    1.5
}

fn default_carrot_fwd_deadzone() -> f64 {
    0.15
}

fn default_step_over_min_cmd_speed() -> f64 {
    0.25
}

fn default_step_over_fraction() -> f64 {
    0.80
}

fn default_step_over_min_dist() -> f64 {
    0.18
}

fn default_step_over_max_dist() -> f64 {
    0.28
}

fn default_step_over_pre_span() -> f64 {
    0.15
}

fn default_step_over_post_span() -> f64 {
    0.08
}

fn default_step_over_edge_step_threshold() -> Option<f64> {
    Some(0.03)
}

fn default_impact_height_threshold() -> f64 {
    0.06
}

fn default_impact_height_temp() -> f64 {
    0.015
}

fn default_impact_vel_threshold() -> f64 {
    0.45
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct EmptyParams {}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct TrackHeadingParams {
    #[serde(default)]
    command_name: Option<String>,
}

/// Parameters for `"velocity::track_carrot"`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackCarrotParams {
    /// Weight on forward lag behind the integrated world-frame carrot (`relu(d_fwd - deadzone)^2`).
    #[serde(default = "default_carrot_fwd_weight")]
    pub fwd_weight: f64,
    /// Weight on lateral deviation perpendicular to the integrated reference heading (`d_lat^2`).
    #[serde(default = "default_carrot_lat_weight")]
    pub lat_weight: f64,
    /// Grace zone (meters) before forward lag starts incurring penalty.
    #[serde(default = "default_carrot_fwd_deadzone")]
    pub fwd_deadzone: f64,
    #[serde(default)]
    pub command_name: Option<String>,
}

impl Default for TrackCarrotParams {
    fn default() -> Self {
        Self {
            fwd_weight: default_carrot_fwd_weight(),
            lat_weight: default_carrot_lat_weight(),
            fwd_deadzone: default_carrot_fwd_deadzone(),
            command_name: None,
        }
    }
}

/// Parameters for `"velocity::base_height_above_support"`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BaseHeightAboveSupportParams {
    #[serde(default)]
    pub target_z: f64,
    #[serde(default = "default_support_height_std")]
    pub std: f64,
    #[serde(default = "default_gait_contact_height")]
    pub contact_height: f64,
    #[serde(default = "default_gait_contact_temp")]
    pub contact_temp: f64,
}

impl Default for BaseHeightAboveSupportParams {
    fn default() -> Self {
        Self {
            target_z: 0.0,
            std: default_support_height_std(),
            contact_height: default_gait_contact_height(),
            contact_temp: default_gait_contact_temp(),
        }
    }
}

/// Parameters for `"velocity::idle_penalty"`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IdlePenaltyParams {
    #[serde(default = "default_idle_cmd_threshold")]
    pub cmd_threshold: f64,
    #[serde(default = "default_idle_min_vel_ratio")]
    pub min_vel_ratio: f64,
    #[serde(default)]
    pub command_name: Option<String>,
}

impl Default for IdlePenaltyParams {
    fn default() -> Self {
        Self {
            cmd_threshold: default_idle_cmd_threshold(),
            min_vel_ratio: default_idle_min_vel_ratio(),
            command_name: None,
        }
    }
}

fn default_jump_broad_std() -> f64 {
    0.28
}

fn default_jump_sharp_std() -> f64 {
    0.09
}

/// Parameters for `"velocity::jump_apex_height"`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JumpApexHeightParams {
    #[serde(default = "default_jump_broad_std")]
    pub broad_std: f64,
    #[serde(default = "default_jump_sharp_std")]
    pub sharp_std: f64,
    #[serde(default)]
    pub command_name: Option<String>,
}

impl Default for JumpApexHeightParams {
    fn default() -> Self {
        Self {
            broad_std: default_jump_broad_std(),
            sharp_std: default_jump_sharp_std(),
            command_name: None,
        }
    }
}

impl JumpApexHeightParams {
    fn validate(&self) -> LabResult<()> {
        if !self.broad_std.is_finite() || self.broad_std <= 0.0 {
            return Err(LabError::InvalidConfig {
                field: "rewards.jump_apex_height.broad_std",
                reason: format!("broad_std must be finite and > 0, got {}", self.broad_std),
            });
        }
        if !self.sharp_std.is_finite() || self.sharp_std <= 0.0 {
            return Err(LabError::InvalidConfig {
                field: "rewards.jump_apex_height.sharp_std",
                reason: format!("sharp_std must be finite and > 0, got {}", self.sharp_std),
            });
        }
        if let Some(name) = &self.command_name
            && name.trim().is_empty()
        {
            return Err(LabError::InvalidConfig {
                field: "rewards.jump_apex_height.command_name",
                reason: "command_name must be non-empty when specified".into(),
            });
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct FeetSlideParams {
    #[serde(default)]
    sensor: Option<String>,
}

/// Parameters for `"velocity::foot_unsafe_edge"` (SHADOW planar foothold cut-off + STE gradient).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FootUnsafeEdgeParams {
    /// Height step threshold (m) between neighboring `5 x 3` sole grid samples that splits a line.
    #[serde(default = "default_edge_step_threshold")]
    pub step_threshold: f64,
    /// Cut-off saturation fraction (`kappa_max` in `min(kappa_tilde / kappa_max, 1)`).
    #[serde(default = "default_edge_kappa_max")]
    pub kappa_max: f64,
    /// Descending sole clearance threshold (m) activating the pre-touchdown gate (`eta_f`).
    #[serde(default = "default_edge_descent_clearance")]
    pub descent_clearance: f64,
    /// Optional contact sensor name for load-bearing gate `lambda_f` (defaults to `"contact_feet"`).
    #[serde(default)]
    pub sensor: Option<String>,
}

impl Default for FootUnsafeEdgeParams {
    fn default() -> Self {
        Self {
            step_threshold: default_edge_step_threshold(),
            kappa_max: default_edge_kappa_max(),
            descent_clearance: default_edge_descent_clearance(),
            sensor: None,
        }
    }
}

/// Parameters for `"velocity::gait_phase_clearance"`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GaitPhaseClearanceParams {
    #[serde(default = "default_gait_flat_height")]
    pub flat_height: f64,
    #[serde(default = "default_gait_stair_height")]
    pub stair_height: f64,
    #[serde(default = "default_gait_terrain_probe_radius")]
    pub terrain_probe_radius: f64,
    #[serde(default = "default_gait_lower_margin")]
    pub lower_margin: f64,
    #[serde(default = "default_gait_upper_margin")]
    pub upper_margin: f64,
    #[serde(default = "default_gait_stance_weight")]
    pub stance_weight: f64,
    #[serde(default = "default_gait_upper_weight")]
    pub upper_weight: f64,
    #[serde(default)]
    pub command_name: Option<String>,
    #[serde(default)]
    pub velocity_command_name: Option<String>,
}

impl Default for GaitPhaseClearanceParams {
    fn default() -> Self {
        Self {
            flat_height: default_gait_flat_height(),
            stair_height: default_gait_stair_height(),
            terrain_probe_radius: default_gait_terrain_probe_radius(),
            lower_margin: default_gait_lower_margin(),
            upper_margin: default_gait_upper_margin(),
            stance_weight: default_gait_stance_weight(),
            upper_weight: default_gait_upper_weight(),
            command_name: None,
            velocity_command_name: None,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct StandStillParams {
    #[serde(default)]
    command_name: Option<String>,
}

fn default_arm_swing_gain() -> f64 {
    0.65
}

fn default_arm_swing_max() -> f64 {
    0.45
}

/// Parameters for `"velocity::arm_swing_coupling"`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArmSwingCouplingParams {
    /// Target shoulder-pitch swing ratio relative to contralateral hip-pitch deviation.
    #[serde(default = "default_arm_swing_gain")]
    pub gain: f64,
    /// Clamp bound (rad) on the target shoulder-pitch swing around default pose.
    #[serde(default = "default_arm_swing_max")]
    pub max_swing: f64,
}

impl Default for ArmSwingCouplingParams {
    fn default() -> Self {
        Self {
            gain: default_arm_swing_gain(),
            max_swing: default_arm_swing_max(),
        }
    }
}

impl ArmSwingCouplingParams {
    fn validate(&self) -> LabResult<()> {
        if !self.gain.is_finite() || self.gain < 0.0 {
            return Err(LabError::InvalidConfig {
                field: "rewards.arm_swing_coupling.gain",
                reason: format!("gain must be finite and >= 0, got {}", self.gain),
            });
        }
        if !self.max_swing.is_finite() || self.max_swing <= 0.0 {
            return Err(LabError::InvalidConfig {
                field: "rewards.arm_swing_coupling.max_swing",
                reason: format!("max_swing must be finite and > 0, got {}", self.max_swing),
            });
        }
        Ok(())
    }
}

fn default_human_ref_vel() -> f64 {
    0.80
}
fn default_human_phase_shift() -> f64 {
    0.10
}
fn default_human_hip_weight() -> f64 {
    1.0
}
fn default_human_knee_weight() -> f64 {
    1.2
}
fn default_human_ankle_weight() -> f64 {
    0.35
}
fn default_human_arm_weight() -> f64 {
    1.4
}
fn default_human_arm_scale() -> f64 {
    1.4
}

/// Parameters for `"velocity::human_gait_ref"` (differentiable symmetric 2-harmonic LAFAN1
/// phase-conditioned human walking kinematic prior).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HumanGaitRefParams {
    /// Reference forward speed (m/s) where harmonic amplitude equals `1.0`.
    #[serde(default = "default_human_ref_vel")]
    pub ref_vel: f64,
    /// Phase shift aligning LAFAN1 heel-strike with `GaitPhaseCommand` `phi = 0`.
    #[serde(default = "default_human_phase_shift")]
    pub phase_shift: f64,
    #[serde(default = "default_human_hip_weight")]
    pub hip_weight: f64,
    #[serde(default = "default_human_knee_weight")]
    pub knee_weight: f64,
    #[serde(default = "default_human_ankle_weight")]
    pub ankle_weight: f64,
    #[serde(default = "default_human_arm_weight")]
    pub arm_weight: f64,
    /// Multiplier on human shoulder-pitch swing amplitude (`1.4` yields ~±15–20° fluid swing).
    #[serde(default = "default_human_arm_scale")]
    pub arm_swing_scale: f64,
    #[serde(default)]
    pub command_name: Option<String>,
    #[serde(default)]
    pub velocity_command_name: Option<String>,
}

impl Default for HumanGaitRefParams {
    fn default() -> Self {
        Self {
            ref_vel: default_human_ref_vel(),
            phase_shift: default_human_phase_shift(),
            hip_weight: default_human_hip_weight(),
            knee_weight: default_human_knee_weight(),
            ankle_weight: default_human_ankle_weight(),
            arm_weight: default_human_arm_weight(),
            arm_swing_scale: default_human_arm_scale(),
            command_name: None,
            velocity_command_name: None,
        }
    }
}

impl HumanGaitRefParams {
    fn validate(&self) -> LabResult<()> {
        if !self.ref_vel.is_finite() || self.ref_vel <= 0.05 {
            return Err(LabError::InvalidConfig {
                field: "rewards.human_gait_ref.ref_vel",
                reason: format!("ref_vel must be finite and > 0.05, got {}", self.ref_vel),
            });
        }
        for (field, val) in [
            ("rewards.human_gait_ref.hip_weight", self.hip_weight),
            ("rewards.human_gait_ref.knee_weight", self.knee_weight),
            ("rewards.human_gait_ref.ankle_weight", self.ankle_weight),
            ("rewards.human_gait_ref.arm_weight", self.arm_weight),
            (
                "rewards.human_gait_ref.arm_swing_scale",
                self.arm_swing_scale,
            ),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(LabError::InvalidConfig {
                    field,
                    reason: format!("must be finite and >= 0, got {val}"),
                });
            }
        }
        validate_opt_cmd_name(
            "rewards.human_gait_ref.command_name",
            self.command_name.as_deref(),
        )?;
        validate_opt_cmd_name(
            "rewards.human_gait_ref.velocity_command_name",
            self.velocity_command_name.as_deref(),
        )
    }
}

/// Parameters for `"velocity::gait_phase_contact"`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GaitPhaseContactParams {
    #[serde(default = "default_gait_contact_height")]
    pub contact_height: f64,
    #[serde(default = "default_gait_contact_temp")]
    pub contact_temp: f64,
    #[serde(default)]
    pub command_name: Option<String>,
    #[serde(default)]
    pub velocity_command_name: Option<String>,
}

impl Default for GaitPhaseContactParams {
    fn default() -> Self {
        Self {
            contact_height: default_gait_contact_height(),
            contact_temp: default_gait_contact_temp(),
            command_name: None,
            velocity_command_name: None,
        }
    }
}

/// Parameters for `"velocity::gait_step_over"`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GaitStepOverParams {
    #[serde(default = "default_step_over_min_cmd_speed")]
    pub min_cmd_speed: f64,
    #[serde(default = "default_step_over_fraction")]
    pub step_fraction: f64,
    #[serde(default = "default_step_over_min_dist")]
    pub min_step_over: f64,
    #[serde(default = "default_step_over_max_dist")]
    pub max_step_over: f64,
    #[serde(default = "default_step_over_pre_span")]
    pub pre_touchdown_span: f64,
    #[serde(default = "default_step_over_post_span")]
    pub post_touchdown_span: f64,
    /// Optional terrain step height threshold (m) used to yield `gait_step_over` whenever
    /// advancing the landing foot along `heading_xy` would hit a stair edge/riser.
    #[serde(default = "default_step_over_edge_step_threshold")]
    pub edge_step_threshold: Option<f64>,
    /// Cut-off scale (`kappa_max`) for the safe-advance gate `(1 - k_c / edge_kappa_max)`.
    #[serde(default = "default_edge_kappa_max")]
    pub edge_kappa_max: f64,
    #[serde(default)]
    pub command_name: Option<String>,
    #[serde(default)]
    pub velocity_command_name: Option<String>,
}

impl Default for GaitStepOverParams {
    fn default() -> Self {
        Self {
            min_cmd_speed: default_step_over_min_cmd_speed(),
            step_fraction: default_step_over_fraction(),
            min_step_over: default_step_over_min_dist(),
            max_step_over: default_step_over_max_dist(),
            pre_touchdown_span: default_step_over_pre_span(),
            post_touchdown_span: default_step_over_post_span(),
            edge_step_threshold: default_step_over_edge_step_threshold(),
            edge_kappa_max: default_edge_kappa_max(),
            command_name: None,
            velocity_command_name: None,
        }
    }
}

/// Parameters for `"velocity::foot_impact_vel"`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FootImpactVelParams {
    #[serde(default = "default_impact_height_threshold")]
    pub height_threshold: f64,
    #[serde(default = "default_impact_height_temp")]
    pub height_temp: f64,
    #[serde(default = "default_impact_vel_threshold")]
    pub vel_threshold: f64,
}

impl Default for FootImpactVelParams {
    fn default() -> Self {
        Self {
            height_threshold: default_impact_height_threshold(),
            height_temp: default_impact_height_temp(),
            vel_threshold: default_impact_vel_threshold(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct FeetTooNearParams {
    #[serde(default = "default_feet_min_dist")]
    min_dist: f64,
}

// ---------------------------------------------------------------------------
// Internal compiled helpers
// ---------------------------------------------------------------------------

struct FootBodySpec {
    chain: Vec<ChainStep>,
    sole_center: Tensor<2>,
    toe_offset: Tensor<2>,
    capsule_indices: Vec<usize>,
    endpoint_range: std::ops::Range<usize>,
    endpoints: Vec<(Tensor<2>, f64)>,
}

struct FootBodies {
    feet: Vec<FootBodySpec>,
    body_ids: Tensor<1, Int>,
    sole_centers: Tensor<3>,
    /// Per-foot `(dx, dy)` spacing of the `5 x 3` sole grid (`[1, F, 2]`, non-autodiff).
    sole_grid_step_raw: Tensor<3>,
    /// Precomputed `7 x 5` sole-grid offsets on the non-autodiff device for `SoleEdgeCache`.
    sole_grid_rx_raw: Tensor<4>,
    sole_grid_cy_raw: Tensor<4>,
    /// Most-forward toe capsule center in foot local frame (`[1, F, 3]`).
    toe_offsets: Tensor<3>,
    endpoint_foot_ids: Tensor<1, Int>,
    endpoint_offsets: Tensor<3>,
    endpoint_radii: Tensor<2>,
    num_capsules: usize,
}

#[derive(Clone)]
struct FootTerrainZCache {
    z_terrain_raw: Tensor<2>,
}

#[derive(Clone)]
struct GaitClearancePeakCache {
    flat_height: f64,
    stair_height: f64,
    probe_r: f64,
    h_peak_raw: Tensor<2>,
    /// SHADOW Appendix A near-term lookahead ground height:
    /// `max(z_terrain(sole_xy), z_terrain(toe_xy), z_terrain(sole_xy + 0.08*v_xy), z_terrain(sole_xy + 0.16*v_xy))`.
    z_lookahead_raw: Tensor<2>,
}

#[derive(Clone)]
struct SoleEdgeCache {
    step_threshold: f64,
    k_c: Tensor<2>,
    k_px: Tensor<2>,
    k_mx: Tensor<2>,
    k_py: Tensor<2>,
    k_my: Tensor<2>,
    fwd_x: Tensor<3>,
    fwd_y: Tensor<3>,
    lat_x: Tensor<3>,
    lat_y: Tensor<3>,
}

fn match_device_f<const D: usize>(t: Tensor<D>, target: &Device) -> Tensor<D> {
    if t.device() == *target {
        t
    } else if t.device() == target.clone().without_autodiff() {
        t.autodiff()
    } else if t.device().without_autodiff() == *target {
        t.without_autodiff()
    } else {
        t.to_device(target)
    }
}

#[derive(Clone)]
struct FootKinematicsCache {
    sole_xy: Tensor<3>,
    sole_v_xy: Tensor<3>,
    sole_v_z: Tensor<2>,
    toe_xyz: Tensor<3>,
    foot_quats: Tensor<3>,
    z_min: Tensor<2>,
    z_terrain: Tensor<2>,
    clearance: Tensor<2>,
}

fn compile_foot_bodies(model: &Model, device: &Device) -> Option<FootBodies> {
    const MIN_SOLE_GRID_STEP: f64 = 0.02;
    let raw_feet = model.feet();
    if raw_feet.is_empty() {
        return None;
    }
    let mut grouped: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (idx, cap) in raw_feet.iter().enumerate() {
        grouped.entry(cap.body).or_default().push(idx);
    }
    let mut feet = Vec::with_capacity(grouped.len());
    let mut body_ids_data = Vec::with_capacity(grouped.len());
    let mut sole_centers_data = Vec::with_capacity(grouped.len() * 3);
    let mut sole_grid_step_data = Vec::with_capacity(grouped.len() * 2);
    let mut toe_offsets_data = Vec::with_capacity(grouped.len() * 3);
    let mut ep_foot_ids_data = Vec::new();
    let mut ep_offsets_data = Vec::new();
    let mut ep_radii_data = Vec::new();

    for (foot_idx, (body, cap_indices)) in grouped.into_iter().enumerate() {
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        let mut z_bot = f64::INFINITY;
        let mut best_toe_reach = f64::NEG_INFINITY;
        let mut best_toe = [0.0_f32; 3];
        let ep_start = ep_foot_ids_data.len();
        let mut endpoints = Vec::new();
        for &ci in &cap_indices {
            let cap = &raw_feet[ci];
            for pt in cap.points {
                x_min = x_min.min(pt[0] - cap.radius);
                x_max = x_max.max(pt[0] + cap.radius);
                y_min = y_min.min(pt[1] - cap.radius);
                y_max = y_max.max(pt[1] + cap.radius);
                z_bot = z_bot.min(pt[2] - cap.radius);
                if pt[0] + cap.radius > best_toe_reach {
                    best_toe_reach = pt[0] + cap.radius;
                    best_toe = [pt[0] as f32, pt[1] as f32, pt[2] as f32];
                }
            }
            let p0 = [
                cap.points[0][0] as f32,
                cap.points[0][1] as f32,
                cap.points[0][2] as f32,
            ];
            let p1 = [
                cap.points[1][0] as f32,
                cap.points[1][1] as f32,
                cap.points[1][2] as f32,
            ];
            let r = cap.radius as f32;
            let foot_idx_i64 = i64::try_from(foot_idx).ok()?;
            ep_foot_ids_data.push(foot_idx_i64);
            ep_offsets_data.extend_from_slice(&p0);
            ep_radii_data.push(r);
            endpoints.push((
                Tensor::from_data(TensorData::new(p0.to_vec(), [1, 3]), device),
                cap.radius,
            ));
            if (p0[0] - p1[0]).abs() + (p0[1] - p1[1]).abs() + (p0[2] - p1[2]).abs() > 1e-6 {
                ep_foot_ids_data.push(foot_idx_i64);
                ep_offsets_data.extend_from_slice(&p1);
                ep_radii_data.push(r);
                endpoints.push((
                    Tensor::from_data(TensorData::new(p1.to_vec(), [1, 3]), device),
                    cap.radius,
                ));
            }
        }
        let ep_end = ep_foot_ids_data.len();
        let sole = [
            (0.5 * (x_min + x_max)) as f32,
            (0.5 * (y_min + y_max)) as f32,
            z_bot as f32,
        ];
        let step_x = ((x_max - x_min) / 4.0).max(MIN_SOLE_GRID_STEP) as f32;
        let step_y = ((y_max - y_min) / 2.0).max(MIN_SOLE_GRID_STEP) as f32;
        body_ids_data.push(i64::try_from(body + 1).ok()?);
        sole_centers_data.extend_from_slice(&sole);
        sole_grid_step_data.extend_from_slice(&[step_x, step_y]);
        toe_offsets_data.extend_from_slice(&best_toe);
        feet.push(FootBodySpec {
            chain: Kinematics::chain(model, body, device),
            sole_center: Tensor::from_data(TensorData::new(sole.to_vec(), [1, 3]), device),
            toe_offset: Tensor::from_data(TensorData::new(best_toe.to_vec(), [1, 3]), device),
            capsule_indices: cap_indices,
            endpoint_range: ep_start..ep_end,
            endpoints,
        });
    }

    let f_count = feet.len();
    let p_count = ep_foot_ids_data.len();
    let raw_dev = device.clone().without_autodiff();
    Some(FootBodies {
        feet,
        body_ids: Tensor::from_data(TensorData::new(body_ids_data, [f_count]), device),
        sole_centers: Tensor::from_data(
            TensorData::new(sole_centers_data, [1, f_count, 3]),
            device,
        ),
        sole_grid_step_raw: Tensor::from_data(
            TensorData::new(sole_grid_step_data, [1, f_count, 2]),
            &raw_dev,
        ),
        sole_grid_rx_raw: Tensor::<4>::from_data(
            TensorData::new(vec![-3.0_f32, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], [1, 1, 7, 1]),
            &raw_dev,
        ),
        sole_grid_cy_raw: Tensor::<4>::from_data(
            TensorData::new(vec![-2.0_f32, -1.0, 0.0, 1.0, 2.0], [1, 1, 1, 5]),
            &raw_dev,
        ),
        toe_offsets: Tensor::from_data(TensorData::new(toe_offsets_data, [1, f_count, 3]), device),
        endpoint_foot_ids: Tensor::from_data(TensorData::new(ep_foot_ids_data, [p_count]), device),
        endpoint_offsets: Tensor::from_data(
            TensorData::new(ep_offsets_data, [1, p_count, 3]),
            device,
        ),
        endpoint_radii: Tensor::from_data(TensorData::new(ep_radii_data, [1, p_count]), device),
        num_capsules: raw_feet.len(),
    })
}

fn eval_foot_kinematics(view: &EnvView<'_>, spec: &FootBodies) -> LabResult<FootKinematicsCache> {
    view.get_or_try_cache::<FootKinematicsCache, _>(|| {
        let f_count = spec.feet.len();
        let (sole_xy, sole_v_xy, sole_v_z, toe_xyz, foot_quats, z_min) =
            if let Some(fk) = view.kinematics_leaves()? {
                let root_com = fk.subtree_com.clone().slice_dim(1, 1..2);
                let pos = fk.xpos.clone().select(1, spec.body_ids.clone());
                let q = fk.xquat.clone().select(1, spec.body_ids.clone());
                let cvel = fk.cvel.clone().select(1, spec.body_ids.clone());
                let w = part(&cvel, 0, 3);
                let v_com = part(&cvel, 3, 3);
                let world_sole = pos.clone() + rotate(&q, &spec.sole_centers);
                let world_toe = pos.clone() + rotate(&q, &spec.toe_offsets);
                let v_sole = v_com - cross(&(world_sole.clone() - root_com), &w);
                let ep_pos = pos.select(1, spec.endpoint_foot_ids.clone());
                let ep_q = q.clone().select(1, spec.endpoint_foot_ids.clone());
                let ep_world = ep_pos + rotate(&ep_q, &spec.endpoint_offsets);
                let ep_z = part(&ep_world, 2, 1).squeeze_dim::<2>(2) - spec.endpoint_radii.clone();
                let mut per_foot_z = Vec::with_capacity(f_count);
                for foot in &spec.feet {
                    let mut cur = ep_z
                        .clone()
                        .slice_dim(1, foot.endpoint_range.start..foot.endpoint_range.start + 1);
                    for k in (foot.endpoint_range.start + 1)..foot.endpoint_range.end {
                        cur = cur.min_pair(ep_z.clone().slice_dim(1, k..k + 1));
                    }
                    per_foot_z.push(cur);
                }
                (
                    part(&world_sole, 0, 2),
                    part(&v_sole, 0, 2),
                    part(&v_sole, 2, 1).squeeze_dim::<2>(2),
                    world_toe,
                    q,
                    Tensor::cat(per_foot_z, 1),
                )
            } else {
                let mut xy_list = Vec::with_capacity(f_count);
                let mut v_xy_list = Vec::with_capacity(f_count);
                let mut v_z_list = Vec::with_capacity(f_count);
                let mut toe_list = Vec::with_capacity(f_count);
                let mut q_list = Vec::with_capacity(f_count);
                let mut z_list = Vec::with_capacity(f_count);
                for foot in &spec.feet {
                    let (pos_next, q_next) = Kinematics::eval_chain(&view.next.qpos, &foot.chain);
                    let (pos_prev, q_prev) = Kinematics::eval_chain(&view.prev.qpos, &foot.chain);
                    let world_next = pos_next.clone() + rotate(&q_next, &foot.sole_center);
                    let world_toe = pos_next.clone() + rotate(&q_next, &foot.toe_offset);
                    let world_prev = pos_prev + rotate(&q_prev, &foot.sole_center);
                    let v_xy = (part(&world_next, 0, 2) - part(&world_prev, 0, 2)) / view.dt;
                    let v_z = (part(&world_next, 2, 1) - part(&world_prev, 2, 1)) / view.dt;
                    let mut min_z: Option<Tensor<2>> = None;
                    for (offset, radius) in &foot.endpoints {
                        let pt_world = pos_next.clone() + rotate(&q_next, offset);
                        let pz = part(&pt_world, 2, 1) - *radius;
                        min_z = Some(match min_z {
                            Some(prev) => prev.min_pair(pz),
                            None => pz,
                        });
                    }
                    xy_list.push(part(&world_next, 0, 2).unsqueeze_dim::<3>(1));
                    v_xy_list.push(v_xy.unsqueeze_dim::<3>(1));
                    v_z_list.push(v_z);
                    toe_list.push(world_toe.unsqueeze_dim::<3>(1));
                    q_list.push(q_next.unsqueeze_dim::<3>(1));
                    z_list.push(min_z.unwrap_or_else(|| part(&world_next, 2, 1)));
                }
                (
                    Tensor::cat(xy_list, 1),
                    Tensor::cat(v_xy_list, 1),
                    Tensor::cat(v_z_list, 1),
                    Tensor::cat(toe_list, 1),
                    Tensor::cat(q_list, 1),
                    Tensor::cat(z_list, 1),
                )
            };
        let dev = z_min.device();
        let z_terrain = match view.terrain {
            Some(t) => {
                let cached = view.get_or_try_detached_cache::<FootTerrainZCache, _>(|| {
                    let sx = part(&sole_xy, 0, 1).squeeze_dim::<2>(2).without_autodiff();
                    let sy = part(&sole_xy, 1, 1).squeeze_dim::<2>(2).without_autodiff();
                    Ok(FootTerrainZCache {
                        z_terrain_raw: t.sample_xy_raw(sx, sy),
                    })
                })?;
                match_device_f(cached.z_terrain_raw, &dev)
            }
            None => z_min.zeros_like(),
        };
        let clearance = z_min.clone() - z_terrain.clone().detach();
        Ok(FootKinematicsCache {
            sole_xy,
            sole_v_xy,
            sole_v_z,
            toe_xyz,
            foot_quats,
            z_min,
            z_terrain,
            clearance,
        })
    })
}

/// Evaluates and caches the non-differentiable `7 x 5` sole-edge cut-off grid (`k_c, k_px, k_mx,
/// k_py, k_my`, and foot-aligned XY axes) strictly outside Burn's autodiff backend
/// so `foot_unsafe_edge` and `gait_step_over` share one terrain lookup per control step.
fn eval_sole_edge_cache(
    view: &EnvView<'_>,
    spec: &FootBodies,
    cache: &FootKinematicsCache,
    terrain: &TerrainSampler,
    step_threshold: f64,
) -> LabResult<SoleEdgeCache> {
    let compute = || -> SoleEdgeCache {
        let n = view.num_envs();
        let f_count = spec.feet.len();
        let nf = n * f_count;
        let q_raw = cache.foot_quats.clone().without_autodiff();
        let (fwd_x, fwd_y, lat_x, lat_y) = foot_xy_axes(&q_raw);
        let sole_xy_raw = cache.sole_xy.clone().without_autodiff();
        let dx = part(&spec.sole_grid_step_raw, 0, 1);
        let dy = part(&spec.sole_grid_step_raw, 1, 1);
        let sx = part(&sole_xy_raw, 0, 1).unsqueeze_dim::<4>(3);
        let sy = part(&sole_xy_raw, 1, 1).unsqueeze_dim::<4>(3);
        let step_fx = (dx.clone() * fwd_x.clone()).unsqueeze_dim::<4>(3);
        let step_fy = (dx * fwd_y.clone()).unsqueeze_dim::<4>(3);
        let step_lx = (dy.clone() * lat_x.clone()).unsqueeze_dim::<4>(3);
        let step_ly = (dy * lat_y.clone()).unsqueeze_dim::<4>(3);
        let px = (sx
            + step_fx * spec.sole_grid_rx_raw.clone()
            + step_lx * spec.sole_grid_cy_raw.clone())
        .reshape([n, f_count * 35]);
        let py = (sy
            + step_fy * spec.sole_grid_rx_raw.clone()
            + step_ly * spec.sole_grid_cy_raw.clone())
        .reshape([n, f_count * 35]);
        // Cap terrain heights strictly above the physical sole (`z_min + 0.65 * step_threshold`):
        // a step rising ABOVE the foot is an upcoming stair riser ahead, NOT an unsupported drop
        // underneath the sole. This eliminates spurious backward push-back when approaching an
        // upward stair/curb while preserving 100% of SHADOW drop-overhang detection (both heel
        // overhang on ascent and toe overhang on descent).
        let z_cap = (cache.z_min.clone().without_autodiff() + (step_threshold * 0.65))
            .unsqueeze_dim::<3>(2)
            .unsqueeze_dim::<4>(3)
            .expand([n, f_count, 7, 5]);
        let z_7x5 = terrain
            .sample_xy_nearest_raw(px, py)
            .reshape([n, f_count, 7, 5])
            .min_pair(z_cap);

        let z_c = z_7x5
            .clone()
            .slice_dim(2, 1..6)
            .slice_dim(3, 1..4)
            .reshape([nf, 5, 3]);
        let z_px = z_7x5
            .clone()
            .slice_dim(2, 2..7)
            .slice_dim(3, 1..4)
            .reshape([nf, 5, 3]);
        let z_mx = z_7x5
            .clone()
            .slice_dim(2, 0..5)
            .slice_dim(3, 1..4)
            .reshape([nf, 5, 3]);
        let z_py = z_7x5
            .clone()
            .slice_dim(2, 1..6)
            .slice_dim(3, 2..5)
            .reshape([nf, 5, 3]);
        let z_my = z_7x5
            .slice_dim(2, 1..6)
            .slice_dim(3, 0..3)
            .reshape([nf, 5, 3]);

        let z_5 = Tensor::cat(vec![z_c, z_px, z_mx, z_py, z_my], 0);
        let kappa_5 = sole_grid_cutoff(z_5, step_threshold).reshape([5, n, f_count]);

        SoleEdgeCache {
            step_threshold,
            k_c: kappa_5.clone().slice_dim(0, 0..1).squeeze_dim::<2>(0),
            k_px: kappa_5.clone().slice_dim(0, 1..2).squeeze_dim::<2>(0),
            k_mx: kappa_5.clone().slice_dim(0, 2..3).squeeze_dim::<2>(0),
            k_py: kappa_5.clone().slice_dim(0, 3..4).squeeze_dim::<2>(0),
            k_my: kappa_5.slice_dim(0, 4..5).squeeze_dim::<2>(0),
            fwd_x,
            fwd_y,
            lat_x,
            lat_y,
        }
    };
    let cached = view.get_or_try_detached_cache::<SoleEdgeCache, _>(|| Ok(compute()))?;
    if (cached.step_threshold - step_threshold).abs() < 1e-12 {
        Ok(cached)
    } else {
        Ok(compute())
    }
}

/// Computes detached orthonormal foot-heading XY axes `(fwd_x, fwd_y, lat_x, lat_y)`, each of
/// shape `[N, F, 1]`, from world-frame foot quaternions `[N, F, 4]`.
fn foot_xy_axes(foot_quats: &Tensor<3>) -> (Tensor<3>, Tensor<3>, Tensor<3>, Tensor<3>) {
    let q_det = foot_quats.clone().detach();
    let qw = part(&q_det, 0, 1);
    let qx = part(&q_det, 1, 1);
    let qy = part(&q_det, 2, 1);
    let qz = part(&q_det, 3, 1);
    let raw_fx = (qy.clone().square() + qz.clone().square())
        .mul_scalar(-2.0)
        .add_scalar(1.0);
    let raw_fy = (qx * qy + qw * qz).mul_scalar(2.0);
    let f_norm_sq = raw_fx.clone().square() + raw_fy.clone().square();
    let degenerate = f_norm_sq.lower_elem(1e-6);
    let safe_fx = raw_fx.mask_fill(degenerate.clone(), 1.0);
    let safe_fy = raw_fy.mask_fill(degenerate, 0.0);
    let f_norm = (safe_fx.clone().square() + safe_fy.clone().square()).sqrt();
    let fwd_x = safe_fx / f_norm.clone();
    let fwd_y = safe_fy / f_norm;
    let lat_x = fwd_y.clone().neg();
    let lat_y = fwd_x.clone();
    (fwd_x, fwd_y, lat_x, lat_y)
}

/// Computes the cut-off fraction `kappa` in `[0, 1]` for a batch of `5 x 3` sole height grids
/// (`[B, 5, 3]`) following SHADOW (Appendix A): any adjacent height jump exceeding `step_threshold`
/// splits a grid line, and samples outside the longest contiguous segment count toward cut-off.
fn sole_grid_cutoff(z_grid: Tensor<3>, step_threshold: f64) -> Tensor<1> {
    // Longitudinal lines: 3 lines of length 5 (dim 1).
    let dz_long = (z_grid.clone().slice_dim(1, 1..5) - z_grid.clone().slice_dim(1, 0..4)).abs();
    let e_long = dz_long.lower_equal_elem(step_threshold).float();
    let e0 = e_long.clone().slice_dim(1, 0..1).squeeze_dim::<2>(1);
    let e1 = e_long.clone().slice_dim(1, 1..2).squeeze_dim::<2>(1);
    let e2 = e_long.clone().slice_dim(1, 2..3).squeeze_dim::<2>(1);
    let e3 = e_long.slice_dim(1, 3..4).squeeze_dim::<2>(1);
    let r1 = e0.add_scalar(1.0);
    let r2 = (e1 * r1.clone()).add_scalar(1.0);
    let r3 = (e2 * r2.clone()).add_scalar(1.0);
    let r4 = (e3 * r3.clone()).add_scalar(1.0);
    let max_long = r1.max_pair(r2).max_pair(r3).max_pair(r4);
    let kappa_long = (max_long.neg().add_scalar(5.0) / 5.0)
        .mean_dim(1)
        .squeeze_dim::<1>(1);

    // Lateral lines: 5 lines of length 3 (dim 2).
    let dz_lat = (z_grid.clone().slice_dim(2, 1..3) - z_grid.slice_dim(2, 0..2)).abs();
    let e_lat = dz_lat.lower_equal_elem(step_threshold).float();
    let f0 = e_lat.clone().slice_dim(2, 0..1).squeeze_dim::<2>(2);
    let f1 = e_lat.slice_dim(2, 1..2).squeeze_dim::<2>(2);
    let c1 = f0.add_scalar(1.0);
    let c2 = (f1 * c1.clone()).add_scalar(1.0);
    let max_lat = c1.max_pair(c2);
    let kappa_lat = (max_lat.neg().add_scalar(3.0) / 3.0)
        .mean_dim(1)
        .squeeze_dim::<1>(1);

    let safe_long = kappa_long.neg().add_scalar(1.0);
    let safe_lat = kappa_lat.neg().add_scalar(1.0);
    (safe_long * safe_lat).neg().add_scalar(1.0)
}

fn velocity_moving_mask(
    view: &EnvView<'_>,
    command_name: Option<&str>,
) -> LabResult<Option<Tensor<1>>> {
    let vel_cmd = match command_name {
        Some(name) => Some(view.command::<UniformVelocityCommand>(name)?),
        None => view.first_command::<UniformVelocityCommand>(),
    };
    Ok(vel_cmd.map(|c| {
        let cmd = c.commands();
        let lin_sq = part(cmd, 0, 2).square().sum_dim(1).squeeze_dim::<1>(1);
        let ang_sq = part(cmd, 2, 1).square().squeeze_dim::<1>(1);
        (lin_sq + ang_sq * 0.25).greater_elem(0.01).float()
    }))
}

struct FootTarget {
    chain: Vec<ChainStep>,
    mid: Tensor<2>,
    radius: f64,
}

fn compile_foot_targets(model: &Model, device: &Device) -> Vec<FootTarget> {
    model
        .feet()
        .iter()
        .map(|foot| {
            let mid = [
                (0.5 * (foot.points[0][0] + foot.points[1][0])) as f32,
                (0.5 * (foot.points[0][1] + foot.points[1][1])) as f32,
                (0.5 * (foot.points[0][2] + foot.points[1][2])) as f32,
            ];
            FootTarget {
                chain: Kinematics::chain(model, foot.body, device),
                mid: Tensor::from_data(TensorData::new(mid.to_vec(), [1, 3]), device),
                radius: foot.radius,
            }
        })
        .collect()
}

fn min_foot_clearance(view: &EnvView<'_>, foot_targets: &[FootTarget]) -> Option<Tensor<1>> {
    if foot_targets.is_empty() {
        return None;
    }
    let ground_z = view
        .terrain
        .map(|t| t.root_ground_z(&view.next.qpos).squeeze_dim::<1>(1));
    let mut min_z: Option<Tensor<1>> = None;
    for foot in foot_targets {
        let (pos, q) = Kinematics::eval_chain(&view.next.qpos, &foot.chain);
        let world_pt = pos + rotate(&q, &foot.mid);
        let mut clear = part(&world_pt, 2, 1).squeeze_dim::<1>(1) - foot.radius;
        if let Some(gz) = &ground_z {
            clear = clear - gz.clone();
        }
        min_z = Some(match min_z {
            Some(prev) => prev.min_pair(clear),
            None => clear,
        });
    }
    min_z
}

fn param_row(xs: &[f64], device: &Device) -> Tensor<2> {
    Tensor::from_data(
        TensorData::new(xs.iter().map(|&x| x as f32).collect(), [1, xs.len()]),
        device,
    )
}

/// Mask that suppresses standing/locomotion posture penalties during active jump flight
/// (`phase < 0.80`), matching the zero-TO jump behavior.
fn jump_loco_mask(view: &EnvView<'_>) -> Option<Tensor<1>> {
    let jump = view.first_command::<JumpCommand>()?;
    let state = jump.jump_state();
    let active = part(state, 0, 1).squeeze_dim::<1>(1);
    let phase = part(state, 2, 1).squeeze_dim::<1>(1);
    let in_jump_flight = active.greater_elem(0.5).bool_and(phase.lower_elem(0.80));
    Some(in_jump_flight.bool_not().float())
}

fn resolve_vel_cmd<'a>(
    view: &'a EnvView<'_>,
    command_name: Option<&str>,
) -> LabResult<&'a UniformVelocityCommand> {
    match command_name {
        Some(name) => view.command::<UniformVelocityCommand>(name),
        None => view
            .first_command::<UniformVelocityCommand>()
            .ok_or_else(|| LabError::InvalidConfig {
                field: "commands",
                reason: "velocity tracking reward requires a UniformVelocityCommand term".into(),
            }),
    }
}

fn resolve_jump_cmd<'a>(
    view: &'a EnvView<'_>,
    command_name: Option<&str>,
) -> LabResult<&'a JumpCommand> {
    match command_name {
        Some(name) => view.command::<JumpCommand>(name),
        None => view
            .first_command::<JumpCommand>()
            .ok_or_else(|| LabError::InvalidConfig {
                field: "commands",
                reason: "jump apex reward requires a JumpCommand term".into(),
            }),
    }
}

fn validate_opt_cmd_name(field: &'static str, name: Option<&str>) -> LabResult<()> {
    if let Some(name) = name
        && name.trim().is_empty()
    {
        return Err(LabError::InvalidConfig {
            field,
            reason: "command name must be non-empty when specified".into(),
        });
    }
    Ok(())
}

fn require_cmd<T: CommandTerm + 'static>(
    ctx: &CompileContext<'_>,
    field: &'static str,
    func: &'static str,
    command_name: Option<&str>,
    type_label: &'static str,
) -> LabResult<()> {
    match command_name {
        Some(name) => {
            let _ = ctx.commands.get::<T>(name)?;
            Ok(())
        }
        None if ctx.commands.first_of_type::<T>().is_some() => Ok(()),
        None => Err(LabError::InvalidConfig {
            field,
            reason: format!("reward `{func}` requires a {type_label} term"),
        }),
    }
}

fn resolve_gait_cmd<'a>(
    view: &'a EnvView<'_>,
    command_name: Option<&str>,
) -> LabResult<&'a GaitPhaseCommand> {
    match command_name {
        Some(name) => view.command::<GaitPhaseCommand>(name),
        None => view
            .first_command::<GaitPhaseCommand>()
            .ok_or_else(|| LabError::InvalidConfig {
                field: "commands",
                reason: "gait reward requires a GaitPhaseCommand term".into(),
            }),
    }
}

fn build_reward_term<T: Serialize>(
    name: impl Into<String>,
    weight: f64,
    func: &'static str,
    params: T,
) -> RewardTermCfg {
    crate::velocity::mdp::register_terms();
    RewardTermCfg::new(
        name,
        weight,
        func,
        serde_json::to_value(params).unwrap_or_else(|_| serde_json::json!({})),
    )
}

// ---------------------------------------------------------------------------
// Declarative config builders
// ---------------------------------------------------------------------------

/// Builds a [`RewardTermCfg`] for `"velocity::track_heading"`.
#[must_use]
pub fn track_heading(
    name: impl Into<String>,
    weight: f64,
    command_name: Option<String>,
) -> RewardTermCfg {
    build_reward_term(
        name,
        weight,
        FUNC_TRACK_HEADING,
        TrackHeadingParams { command_name },
    )
}

/// Builds a [`RewardTermCfg`] for `"velocity::track_carrot"`.
#[must_use]
pub fn track_carrot(
    name: impl Into<String>,
    weight: f64,
    params: TrackCarrotParams,
) -> RewardTermCfg {
    build_reward_term(name, weight, FUNC_TRACK_CARROT, params)
}

/// Builds a [`RewardTermCfg`] for `"velocity::base_height_above_support"`.
#[must_use]
pub fn base_height_above_support(
    name: impl Into<String>,
    weight: f64,
    params: BaseHeightAboveSupportParams,
) -> RewardTermCfg {
    build_reward_term(name, weight, FUNC_BASE_HEIGHT_ABOVE_SUPPORT, params)
}

/// Builds a [`RewardTermCfg`] for `"velocity::idle_penalty"`.
#[must_use]
pub fn idle_penalty(
    name: impl Into<String>,
    weight: f64,
    params: IdlePenaltyParams,
) -> RewardTermCfg {
    build_reward_term(name, weight, FUNC_IDLE_PENALTY, params)
}

/// Builds a [`RewardTermCfg`] for `"velocity::jump_apex_height"`.
#[must_use]
pub fn jump_apex_height(
    name: impl Into<String>,
    weight: f64,
    params: JumpApexHeightParams,
) -> RewardTermCfg {
    build_reward_term(name, weight, FUNC_JUMP_APEX_HEIGHT, params)
}

/// Builds a [`RewardTermCfg`] for `"velocity::feet_slide"`.
#[must_use]
pub fn feet_slide(name: impl Into<String>, weight: f64, sensor: Option<String>) -> RewardTermCfg {
    build_reward_term(name, weight, FUNC_FEET_SLIDE, FeetSlideParams { sensor })
}

/// Builds a [`RewardTermCfg`] for `"velocity::foot_unsafe_edge"`.
#[must_use]
pub fn foot_unsafe_edge(
    name: impl Into<String>,
    weight: f64,
    params: FootUnsafeEdgeParams,
) -> RewardTermCfg {
    build_reward_term(name, weight, FUNC_FOOT_UNSAFE_EDGE, params)
}

/// Builds a [`RewardTermCfg`] for `"velocity::gait_phase_clearance"`.
#[must_use]
pub fn gait_phase_clearance(
    name: impl Into<String>,
    weight: f64,
    params: GaitPhaseClearanceParams,
) -> RewardTermCfg {
    build_reward_term(name, weight, FUNC_GAIT_PHASE_CLEARANCE, params)
}

/// Builds a [`RewardTermCfg`] for `"velocity::stand_still"`.
#[must_use]
pub fn stand_still(
    name: impl Into<String>,
    weight: f64,
    command_name: Option<String>,
) -> RewardTermCfg {
    build_reward_term(
        name,
        weight,
        FUNC_STAND_STILL,
        StandStillParams { command_name },
    )
}

/// Builds a [`RewardTermCfg`] for `"velocity::gait_phase_contact"`.
#[must_use]
pub fn gait_phase_contact(
    name: impl Into<String>,
    weight: f64,
    params: GaitPhaseContactParams,
) -> RewardTermCfg {
    build_reward_term(name, weight, FUNC_GAIT_PHASE_CONTACT, params)
}

/// Builds a [`RewardTermCfg`] for `"velocity::gait_step_over"`.
#[must_use]
pub fn gait_step_over(
    name: impl Into<String>,
    weight: f64,
    params: GaitStepOverParams,
) -> RewardTermCfg {
    build_reward_term(name, weight, FUNC_GAIT_STEP_OVER, params)
}

/// Builds a [`RewardTermCfg`] for `"velocity::foot_impact_vel"`.
#[must_use]
pub fn foot_impact_vel(
    name: impl Into<String>,
    weight: f64,
    params: FootImpactVelParams,
) -> RewardTermCfg {
    build_reward_term(name, weight, FUNC_FOOT_IMPACT_VEL, params)
}

/// Builds a [`RewardTermCfg`] for `"velocity::feet_too_near"`.
#[must_use]
pub fn feet_too_near(name: impl Into<String>, weight: f64, min_dist: f64) -> RewardTermCfg {
    build_reward_term(
        name,
        weight,
        FUNC_FEET_TOO_NEAR,
        FeetTooNearParams { min_dist },
    )
}

/// Builds a [`RewardTermCfg`] for `"velocity::feet_orientation_l2"`.
#[must_use]
pub fn feet_orientation_l2(name: impl Into<String>, weight: f64) -> RewardTermCfg {
    build_reward_term(
        name,
        weight,
        FUNC_FEET_ORIENTATION_L2,
        serde_json::json!({}),
    )
}

/// Builds a [`RewardTermCfg`] for `"velocity::arm_swing_coupling"`.
#[must_use]
pub fn arm_swing_coupling(
    name: impl Into<String>,
    weight: f64,
    params: ArmSwingCouplingParams,
) -> RewardTermCfg {
    build_reward_term(name, weight, FUNC_ARM_SWING_COUPLING, params)
}

/// Builds a [`RewardTermCfg`] for `"velocity::human_gait_ref"`.
#[must_use]
pub fn human_gait_ref(
    name: impl Into<String>,
    weight: f64,
    params: HumanGaitRefParams,
) -> RewardTermCfg {
    build_reward_term(name, weight, FUNC_HUMAN_GAIT_REF, params)
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

pub(crate) fn register_terms() {
    register_reward_term(
        FUNC_TRACK_HEADING,
        RewardFactory {
            validate: |raw| {
                let p: TrackHeadingParams = parse_params(FUNC_TRACK_HEADING, raw)?;
                validate_opt_cmd_name(
                    "rewards.track_heading.command_name",
                    p.command_name.as_deref(),
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: TrackHeadingParams = parse_params(FUNC_TRACK_HEADING, raw)?;
                require_cmd::<UniformVelocityCommand>(
                    ctx,
                    "rewards.track_heading",
                    FUNC_TRACK_HEADING,
                    p.command_name.as_deref(),
                    "UniformVelocityCommand",
                )?;
                let cmd_name = p.command_name;
                Ok((
                    Arc::new(move |view| {
                        let vel_cmd = resolve_vel_cmd(view, cmd_name.as_deref())?;
                        let wz_dt = part(vel_cmd.commands(), 2, 1).detach() * view.dt;
                        let ref_h = vel_cmd.ref_heading().clone().detach();
                        let hx = part(&ref_h, 0, 1);
                        let hy = part(&ref_h, 1, 1);
                        let c = wz_dt.clone().cos();
                        let s = wz_dt.sin();
                        let thx = hx.clone() * c.clone() - hy.clone() * s.clone();
                        let thy = hx * s + hy * c;
                        let th_norm = (thx.clone().square() + thy.clone().square() + 1e-12).sqrt();
                        let thx = thx / th_norm.clone();
                        let thy = thy / th_norm;

                        // Differentiable world-frame robot forward XY unit vector from root quat.
                        let q = unit_root(&view.next.qpos);
                        let qw = part(&q, 0, 1);
                        let qx = part(&q, 1, 1);
                        let qy = part(&q, 2, 1);
                        let qz = part(&q, 3, 1);
                        let fx = (qy.clone().square() + qz.clone().square())
                            .mul_scalar(-2.0)
                            .add_scalar(1.0);
                        let fy = (qw * qz + qx * qy).mul_scalar(2.0);
                        let f_norm = (fx.clone().square() + fy.clone().square() + 1e-8).sqrt();
                        let dot =
                            ((fx / f_norm.clone()) * thx + (fy / f_norm) * thy).squeeze_dim::<1>(1);
                        let err = dot.neg().add_scalar(1.0);
                        Ok(match jump_loco_mask(view) {
                            Some(mask) => err * mask,
                            None => err,
                        })
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_TRACK_CARROT,
        RewardFactory {
            validate: |raw| {
                let p: TrackCarrotParams = parse_params(FUNC_TRACK_CARROT, raw)?;
                if !p.fwd_weight.is_finite() || p.fwd_weight < 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.track_carrot.fwd_weight",
                        reason: format!("fwd_weight must be finite and >= 0, got {}", p.fwd_weight),
                    });
                }
                if !p.lat_weight.is_finite() || p.lat_weight < 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.track_carrot.lat_weight",
                        reason: format!("lat_weight must be finite and >= 0, got {}", p.lat_weight),
                    });
                }
                if !p.fwd_deadzone.is_finite() || p.fwd_deadzone < 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.track_carrot.fwd_deadzone",
                        reason: format!(
                            "fwd_deadzone must be finite and >= 0, got {}",
                            p.fwd_deadzone
                        ),
                    });
                }
                validate_opt_cmd_name(
                    "rewards.track_carrot.command_name",
                    p.command_name.as_deref(),
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: TrackCarrotParams = parse_params(FUNC_TRACK_CARROT, raw)?;
                require_cmd::<UniformVelocityCommand>(
                    ctx,
                    "rewards.track_carrot",
                    FUNC_TRACK_CARROT,
                    p.command_name.as_deref(),
                    "UniformVelocityCommand",
                )?;
                let fwd_w = p.fwd_weight;
                let lat_w = p.lat_weight;
                let deadzone = p.fwd_deadzone;
                let cmd_name = p.command_name;
                Ok((
                    Arc::new(move |view| {
                        let vel_cmd = resolve_vel_cmd(view, cmd_name.as_deref())?;
                        let cmds = vel_cmd.commands().clone().detach();
                        let vx_cmd = part(&cmds, 0, 1);
                        let vy_cmd = part(&cmds, 1, 1);
                        let wz_dt = part(&cmds, 2, 1) * view.dt;
                        let ref_h = vel_cmd.ref_heading().clone().detach();
                        let hx = part(&ref_h, 0, 1);
                        let hy = part(&ref_h, 1, 1);
                        let vx_w = hx.clone() * vx_cmd.clone() - hy.clone() * vy_cmd.clone();
                        let vy_w = hy.clone() * vx_cmd + hx.clone() * vy_cmd;
                        let p_tgt = vel_cmd.ref_xy().clone().detach()
                            + Tensor::cat(vec![vx_w, vy_w], 1) * view.dt;

                        let c = wz_dt.clone().cos();
                        let s = wz_dt.sin();
                        let thx = hx.clone() * c.clone() - hy.clone() * s.clone();
                        let thy = hx * s + hy * c;
                        let th_norm = (thx.clone().square() + thy.clone().square() + 1e-12).sqrt();
                        let thx = thx / th_norm.clone();
                        let thy = thy / th_norm;

                        // Differentiable world-frame robot root XY position from `view.next.qpos`.
                        let delta = p_tgt - part(&view.next.qpos, 0, 2);
                        let dx = part(&delta, 0, 1);
                        let dy = part(&delta, 1, 1);
                        let d_fwd = (dx.clone() * thx.clone() + dy.clone() * thy.clone())
                            .squeeze_dim::<1>(1);
                        let d_lat = (dy * thx - dx * thy).squeeze_dim::<1>(1);
                        let fwd_err = relu(d_fwd.sub_scalar(deadzone)).square() * fwd_w;
                        let lat_err = d_lat.square() * lat_w;
                        let cost = fwd_err + lat_err;
                        Ok(match jump_loco_mask(view) {
                            Some(mask) => cost * mask,
                            None => cost,
                        })
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_BASE_HEIGHT_ABOVE_SUPPORT,
        RewardFactory {
            validate: |raw| {
                let p: BaseHeightAboveSupportParams =
                    parse_params(FUNC_BASE_HEIGHT_ABOVE_SUPPORT, raw)?;
                if !p.target_z.is_finite() {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.base_height_above_support.target_z",
                        reason: format!("target_z must be finite, got {}", p.target_z),
                    });
                }
                if !p.std.is_finite() || p.std <= 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.base_height_above_support.std",
                        reason: format!("std must be finite and > 0, got {}", p.std),
                    });
                }
                if !p.contact_height.is_finite() || p.contact_height <= 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.base_height_above_support.contact_height",
                        reason: format!(
                            "contact_height must be finite and > 0, got {}",
                            p.contact_height
                        ),
                    });
                }
                if !p.contact_temp.is_finite() || p.contact_temp <= 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.base_height_above_support.contact_temp",
                        reason: format!(
                            "contact_temp must be finite and > 0, got {}",
                            p.contact_temp
                        ),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: BaseHeightAboveSupportParams =
                    parse_params(FUNC_BASE_HEIGHT_ABOVE_SUPPORT, raw)?;
                let target_z = if p.target_z > 0.0 {
                    p.target_z
                } else {
                    ctx.model.nominal_standing_z()
                };
                let inv_std_sq = 1.0 / (p.std * p.std);
                let contact_height = p.contact_height;
                let inv_temp = 1.0 / p.contact_temp;
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                Ok((
                    Arc::new(move |view| {
                        let z_root = part(&view.next.qpos, 2, 1).squeeze_dim::<1>(1);
                        let h_rel = if let (Some(spec), Some(_)) =
                            (foot_bodies.as_ref(), view.terrain)
                        {
                            let cache = eval_foot_kinematics(view, spec)?;
                            let p_contact = sigmoid(
                                (cache.clearance.mul_scalar(-1.0).add_scalar(contact_height))
                                    * inv_temp,
                            );
                            let eps = 1e-4;
                            let z_max = cache.z_terrain.clone().max_dim(1).squeeze_dim::<1>(1);
                            let p_sum = p_contact.clone().sum_dim(1).squeeze_dim::<1>(1);
                            let z_weighted =
                                (p_contact * cache.z_terrain).sum_dim(1).squeeze_dim::<1>(1);
                            let z_support = ((z_weighted + z_max * eps) / (p_sum + eps)).detach();
                            z_root - z_support
                        } else {
                            z_root
                        };
                        let err_sq = (h_rel - target_z).square();
                        let raw = (err_sq * (-inv_std_sq)).exp();
                        Ok(match jump_loco_mask(view) {
                            Some(mask) => raw * mask,
                            None => raw,
                        })
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_IDLE_PENALTY,
        RewardFactory {
            validate: |raw| {
                let p: IdlePenaltyParams = parse_params(FUNC_IDLE_PENALTY, raw)?;
                if !p.cmd_threshold.is_finite() || p.cmd_threshold <= 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.idle_penalty.cmd_threshold",
                        reason: format!(
                            "cmd_threshold must be finite and > 0, got {}",
                            p.cmd_threshold
                        ),
                    });
                }
                if !p.min_vel_ratio.is_finite() || p.min_vel_ratio <= 0.0 || p.min_vel_ratio > 1.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.idle_penalty.min_vel_ratio",
                        reason: format!("min_vel_ratio must be in (0, 1], got {}", p.min_vel_ratio),
                    });
                }
                validate_opt_cmd_name(
                    "rewards.idle_penalty.command_name",
                    p.command_name.as_deref(),
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: IdlePenaltyParams = parse_params(FUNC_IDLE_PENALTY, raw)?;
                require_cmd::<UniformVelocityCommand>(
                    ctx,
                    "rewards.idle_penalty",
                    FUNC_IDLE_PENALTY,
                    p.command_name.as_deref(),
                    "UniformVelocityCommand",
                )?;
                let cmd_threshold = p.cmd_threshold;
                let min_vel_ratio = p.min_vel_ratio;
                let cmd_name = p.command_name;
                Ok((
                    Arc::new(move |view| {
                        let cmd = resolve_vel_cmd(view, cmd_name.as_deref())?;
                        let cmd_xy = part(cmd.commands(), 0, 2);
                        let cmd_speed =
                            (cmd_xy.clone().square().sum_dim(1).squeeze_dim::<1>(1) + 1e-8).sqrt();
                        let active = cmd_speed.clone().greater_elem(cmd_threshold).float();
                        let cmd_dir =
                            cmd_xy / cmd_speed.clone().clamp_min(1e-4).unsqueeze_dim::<2>(1);
                        let q_root = unit_root(&view.next.qpos);
                        let v_body =
                            rotate(&conjugate(&yaw(&q_root)), &part(&view.next.qvel, 0, 3));
                        let v_along = (part(&v_body, 0, 2) * cmd_dir)
                            .sum_dim(1)
                            .squeeze_dim::<1>(1);
                        let shortfall = relu(cmd_speed.clone() * min_vel_ratio - v_along)
                            / cmd_speed.clamp_min(cmd_threshold);
                        Ok(shortfall.square() * active)
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_JUMP_APEX_HEIGHT,
        RewardFactory {
            validate: |raw| {
                let p: JumpApexHeightParams = parse_params(FUNC_JUMP_APEX_HEIGHT, raw)?;
                p.validate()
            },
            compile: Arc::new(|ctx, raw| {
                let p: JumpApexHeightParams = parse_params(FUNC_JUMP_APEX_HEIGHT, raw)?;
                p.validate()?;
                require_cmd::<JumpCommand>(
                    ctx,
                    "rewards.jump_apex_height",
                    FUNC_JUMP_APEX_HEIGHT,
                    p.command_name.as_deref(),
                    "JumpCommand",
                )?;
                let inv_broad_sq = 1.0 / (p.broad_std * p.broad_std);
                let inv_sharp_sq = 1.0 / (p.sharp_std * p.sharp_std);
                let nominal_z = ctx.model.nominal_standing_z();
                let foot_targets = compile_foot_targets(ctx.model, ctx.device);
                let cmd_name = p.command_name;
                Ok((
                    Arc::new(move |view| {
                        let jump = resolve_jump_cmd(view, cmd_name.as_deref())?;
                        let spec = jump.cfg();
                        let apex_phase = f64::from(spec.apex_phase);
                        let apex_phase_std = f64::from(spec.apex_phase_std);
                        let jstate = jump.jump_state();
                        let active = part(jstate, 0, 1).squeeze_dim::<1>(1);
                        let target_h = part(jstate, 1, 1).squeeze_dim::<1>(1);
                        let phase = part(jstate, 2, 1).squeeze_dim::<1>(1);

                        let w_apex = ((phase.clone() - apex_phase) / apex_phase_std)
                            .square()
                            .neg()
                            .exp();
                        let z_goal = target_h.clone() + nominal_z;
                        let err_sq = (relative_root_z(view) - z_goal).square();
                        let apex_score = (err_sq.clone() * (-inv_broad_sq)).exp() * 0.5
                            + (err_sq * (-inv_sharp_sq)).exp() * 0.5;
                        let clear_score =
                            if let Some(clear) = min_foot_clearance(view, &foot_targets) {
                                let target_clear = relu(target_h.clone() - 0.16) + 0.06;
                                let ratio = relu(clear) / target_clear;
                                (ratio * (-2.5)).exp().neg() + 1.0
                            } else {
                                Tensor::zeros([view.num_envs()], &view.next.qpos.device())
                            };
                        let launch_phase = (apex_phase - 0.18).max(0.20);
                        let w_launch = ((phase - launch_phase) / 0.08).square().neg().exp();
                        let vz = part(&view.next.qvel, 2, 1).squeeze_dim::<1>(1);
                        let v_goal = (relu(target_h - 0.12) * (2.0 * 9.81) + 0.5).sqrt();
                        let raw_launch = ((vz - v_goal.clone()) / 1.1).square().neg().exp();
                        let base_launch = (v_goal / 1.1).square().neg().exp();
                        let launch_score = relu(raw_launch - base_launch);
                        Ok(active
                            * (w_apex * (apex_score * 0.40 + clear_score * 0.35)
                                + w_launch * launch_score * 0.35))
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_FEET_SLIDE,
        RewardFactory {
            validate: |raw| {
                let p: FeetSlideParams = parse_params(FUNC_FEET_SLIDE, raw)?;
                validate_opt_sensor_name(
                    "rewards.feet_slide.sensor",
                    p.sensor.as_deref(),
                    FUNC_FEET_SLIDE,
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: FeetSlideParams = parse_params(FUNC_FEET_SLIDE, raw)?;
                let (sensor, _) = ctx.require_contact(p.sensor.as_deref(), None)?;
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let dev = &view.next.qpos.device();
                        let Some(spec) = foot_bodies.as_ref() else {
                            return Ok(Tensor::zeros([n], dev));
                        };
                        let cache = eval_foot_kinematics(view, spec)?;
                        let v_xy_sq = cache.sole_v_xy.square().sum_dim(2).squeeze_dim::<2>(2);
                        let contact_in = resolve_contact_reading(view.scene, Some(&sensor), None)
                            .filter(|c| c.in_contact.dims() == [n, spec.num_capsules]);
                        let in_contact = match contact_in {
                            Some(c) => {
                                let mut cols = Vec::with_capacity(spec.feet.len());
                                for foot in &spec.feet {
                                    let mut cur = part(&c.in_contact, foot.capsule_indices[0], 1);
                                    for &ci in &foot.capsule_indices[1..] {
                                        cur = cur.max_pair(part(&c.in_contact, ci, 1));
                                    }
                                    cols.push(cur);
                                }
                                Tensor::cat(cols, 1)
                            }
                            None => relu(cache.clearance.mul_scalar(-1.0).add_scalar(0.02) / 0.02),
                        }
                        .detach();
                        Ok((v_xy_sq * in_contact).mean_dim(1).squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_FOOT_UNSAFE_EDGE,
        RewardFactory {
            validate: |raw| {
                let p: FootUnsafeEdgeParams = parse_params(FUNC_FOOT_UNSAFE_EDGE, raw)?;
                if !p.step_threshold.is_finite() || p.step_threshold <= 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.foot_unsafe_edge.step_threshold",
                        reason: format!(
                            "step_threshold must be finite and > 0, got {}",
                            p.step_threshold
                        ),
                    });
                }
                if !p.kappa_max.is_finite() || p.kappa_max <= 0.0 || p.kappa_max > 1.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.foot_unsafe_edge.kappa_max",
                        reason: format!("kappa_max must be finite in (0, 1], got {}", p.kappa_max),
                    });
                }
                if !p.descent_clearance.is_finite() || p.descent_clearance <= 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.foot_unsafe_edge.descent_clearance",
                        reason: format!(
                            "descent_clearance must be finite and > 0, got {}",
                            p.descent_clearance
                        ),
                    });
                }
                validate_opt_sensor_name(
                    "rewards.foot_unsafe_edge.sensor",
                    p.sensor.as_deref(),
                    FUNC_FOOT_UNSAFE_EDGE,
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: FootUnsafeEdgeParams = parse_params(FUNC_FOOT_UNSAFE_EDGE, raw)?;
                let sensor = match p.sensor.as_deref() {
                    Some(name) => Some(ctx.require_contact(Some(name), None)?.0),
                    None => ctx.use_contact_if_present(None, None).map(|(name, _)| name),
                };
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                let step_threshold = p.step_threshold;
                let kappa_max = p.kappa_max;
                let descent_clearance = p.descent_clearance;
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let dev = &view.next.qpos.device();
                        let (Some(spec), Some(terrain)) = (foot_bodies.as_ref(), view.terrain)
                        else {
                            return Ok(Tensor::zeros([n], dev));
                        };
                        let cache = eval_foot_kinematics(view, spec)?;
                        let f_count = spec.feet.len();
                        let edge =
                            eval_sole_edge_cache(view, spec, &cache, terrain, step_threshold)?;

                        // SHADOW Eq. (6): central-difference planar surrogate gradient + STE
                        // (computed strictly on non-autodiff tensors, then attached to sole_xy).
                        let dx_2d = part(&spec.sole_grid_step_raw, 0, 1).squeeze_dim::<2>(2);
                        let dy_2d = part(&spec.sole_grid_step_raw, 1, 1).squeeze_dim::<2>(2);
                        let g_along = (edge.k_px - edge.k_mx) / (dx_2d * 2.0);
                        let g_across = (edge.k_py - edge.k_my) / (dy_2d * 2.0);
                        let gx = g_along.clone() * edge.fwd_x.squeeze_dim::<2>(2)
                            + g_across.clone() * edge.lat_x.squeeze_dim::<2>(2);
                        let gy = g_along * edge.fwd_y.squeeze_dim::<2>(2)
                            + g_across * edge.lat_y.squeeze_dim::<2>(2);
                        let grad_xy = match_device_f(
                            Tensor::cat(
                                vec![gx.unsqueeze_dim::<3>(2), gy.unsqueeze_dim::<3>(2)],
                                2,
                            ),
                            dev,
                        );
                        let sole_xy_det = cache.sole_xy.clone().detach();
                        let dx_ste = cache.sole_xy.clone() - sole_xy_det;
                        let ste_dot = (grad_xy * dx_ste).sum_dim(2).squeeze_dim::<2>(2);
                        // SHADOW Eq. (4) & Sec. III-C: saturate `min(kappa_tilde / kappa_max, 1)`
                        // so heavy overhangs (`k_c >= kappa_max`, e.g. straddling a stair riser)
                        // zero out the STE pull-back instead of fighting step-over ascent.
                        let kappa_tilde = match_device_f(edge.k_c, dev) + ste_dot;
                        let penalty = (kappa_tilde / kappa_max).clamp_max(1.0);

                        // SHADOW Eq. (4) & Appendix A: stop-gradient gate `sg[max(lambda_f, eta_f)]`.
                        // Measure `sole_clearance` above the sole-center terrain height (not
                        // `z_sole_max`) and require strict downward velocity (`sole_v_z < -0.02`)
                        // so lifting a foot up toward a higher stair tread never falsely fires
                        // `eta_f` and pulls the swing leg backward.
                        let sole_clearance = cache.z_min.clone().without_autodiff()
                            - cache.z_terrain.clone().without_autodiff();
                        let contact_in =
                            resolve_contact_reading(view.scene, sensor.as_deref(), None)
                                .filter(|c| c.in_contact.dims() == [n, spec.num_capsules]);
                        let lambda_f = match contact_in {
                            Some(c) => {
                                let mut cols = Vec::with_capacity(f_count);
                                for foot in &spec.feet {
                                    let mut cur = part(&c.in_contact, foot.capsule_indices[0], 1)
                                        .without_autodiff();
                                    for &ci in &foot.capsule_indices[1..] {
                                        cur = cur.max_pair(
                                            part(&c.in_contact, ci, 1).without_autodiff(),
                                        );
                                    }
                                    cols.push(cur);
                                }
                                Tensor::cat(cols, 1)
                            }
                            None => sole_clearance.clone().lower_equal_elem(0.015).float(),
                        };
                        let near_ground =
                            sole_clearance.lower_equal_elem(descent_clearance).float();
                        let descending = cache
                            .sole_v_z
                            .clone()
                            .without_autodiff()
                            .lower_elem(-0.02)
                            .float();
                        let eta_f = near_ground * descending;
                        let gate = match_device_f(lambda_f.max_pair(eta_f), dev);

                        Ok((gate * penalty).sum_dim(1).squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_GAIT_PHASE_CLEARANCE,
        RewardFactory {
            validate: |raw| {
                let p: GaitPhaseClearanceParams = parse_params(FUNC_GAIT_PHASE_CLEARANCE, raw)?;
                if !p.flat_height.is_finite() || p.flat_height <= 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.gait_phase_clearance.flat_height",
                        reason: format!(
                            "flat_height must be finite and > 0, got {}",
                            p.flat_height
                        ),
                    });
                }
                if !p.stair_height.is_finite() || p.stair_height < p.flat_height {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.gait_phase_clearance.stair_height",
                        reason: format!(
                            "stair_height must be finite and >= flat_height, got {}",
                            p.stair_height
                        ),
                    });
                }
                if !p.terrain_probe_radius.is_finite() || p.terrain_probe_radius <= 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.gait_phase_clearance.terrain_probe_radius",
                        reason: format!(
                            "terrain_probe_radius must be finite and > 0, got {}",
                            p.terrain_probe_radius
                        ),
                    });
                }
                if !p.lower_margin.is_finite()
                    || p.lower_margin < 0.0
                    || !p.upper_margin.is_finite()
                    || p.upper_margin < 0.0
                {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.gait_phase_clearance.margins",
                        reason: "lower_margin and upper_margin must be finite and >= 0".into(),
                    });
                }
                if !p.stance_weight.is_finite()
                    || p.stance_weight < 0.0
                    || !p.upper_weight.is_finite()
                    || p.upper_weight < 0.0
                {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.gait_phase_clearance.weights",
                        reason: "stance_weight and upper_weight must be finite and >= 0".into(),
                    });
                }
                validate_opt_cmd_name(
                    "rewards.gait_phase_clearance.command_name",
                    p.command_name.as_deref(),
                )?;
                validate_opt_cmd_name(
                    "rewards.gait_phase_clearance.velocity_command_name",
                    p.velocity_command_name.as_deref(),
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: GaitPhaseClearanceParams = parse_params(FUNC_GAIT_PHASE_CLEARANCE, raw)?;
                require_cmd::<GaitPhaseCommand>(
                    ctx,
                    "rewards.gait_phase_clearance",
                    FUNC_GAIT_PHASE_CLEARANCE,
                    p.command_name.as_deref(),
                    "GaitPhaseCommand",
                )?;
                if let Some(name) = &p.velocity_command_name {
                    let _ = ctx.commands.get::<UniformVelocityCommand>(name)?;
                }
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                let flat_height = p.flat_height;
                let stair_height = p.stair_height;
                let probe_r = p.terrain_probe_radius;
                let lower_margin = p.lower_margin;
                let upper_margin = p.upper_margin;
                let stance_weight = p.stance_weight;
                let upper_weight = p.upper_weight;
                let cmd_name = p.command_name;
                let vel_cmd_name = p.velocity_command_name;
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let dev = &view.next.qpos.device();
                        let Some(spec) = foot_bodies.as_ref() else {
                            return Ok(Tensor::zeros([n], dev));
                        };
                        let gait_cmd = resolve_gait_cmd(view, cmd_name.as_deref())?;
                        let cache = eval_foot_kinematics(view, spec)?;
                        let f_count = spec.feet.len();
                        let gait_params = gait_cmd.params();
                        let stance_ratio = gait_params.stance_ratio;
                        let swing_span = 1.0 - stance_ratio;
                        let phase_offset = gait_params.phase_offset;
                        let phi = gait_cmd.phase();
                        let moving = match velocity_moving_mask(view, vel_cmd_name.as_deref())? {
                            Some(m) => m,
                            None => Tensor::ones([n], dev),
                        };

                        let mut swing_cols = Vec::with_capacity(f_count);
                        let mut arc_cols = Vec::with_capacity(f_count);
                        let mut lift_ramp_cols = Vec::with_capacity(f_count);
                        for f in 0..f_count {
                            let raw_f = phi.clone() + (f as f64) * phase_offset;
                            let phi_f = raw_f.clone() - raw_f.int().float();
                            let in_swing_f = phi_f.clone().greater_equal_elem(stance_ratio).float()
                                * moving.clone();
                            let u_f = ((phi_f - stance_ratio) / swing_span).clamp(0.0, 1.0);
                            let arc_f = (u_f.clone() * std::f64::consts::PI).sin();
                            // Ramp lookahead in during early lift (`u: 0 -> 0.20`) and fade it
                            // completely out during late descent (`u: 0.70 -> 0.90`) so fast
                            // `a1b2a3b4` two-riser swings get full ~80 ms advance lift while
                            // landing onto narrow (`0.26 m`) step `k+1` is never pulled up by `k+2`.
                            let rise_f = (u_f.clone() / 0.20).clamp(0.0, 1.0);
                            let fade_f = ((u_f.neg().add_scalar(0.90)) / 0.20).clamp(0.0, 1.0);
                            swing_cols.push(in_swing_f.unsqueeze_dim::<2>(1));
                            arc_cols.push(arc_f.unsqueeze_dim::<2>(1));
                            lift_ramp_cols.push((rise_f * fade_f).unsqueeze_dim::<2>(1));
                        }
                        let in_swing = Tensor::cat(swing_cols, 1);
                        let in_stance = in_swing.clone().neg().add_scalar(1.0);
                        let arc = Tensor::cat(arc_cols, 1);
                        let lookahead_gate = Tensor::cat(lift_ramp_cols, 1);

                        let (h_peak, z_lookahead) = if let Some(terrain) = view.terrain
                            && stair_height > flat_height
                        {
                            let compute_peak = || -> GaitClearancePeakCache {
                                let sx = part(&cache.sole_xy, 0, 1)
                                    .squeeze_dim::<2>(2)
                                    .without_autodiff();
                                let sy = part(&cache.sole_xy, 1, 1)
                                    .squeeze_dim::<2>(2)
                                    .without_autodiff();
                                let vx = part(&cache.sole_v_xy, 0, 1)
                                    .squeeze_dim::<2>(2)
                                    .without_autodiff();
                                let vy = part(&cache.sole_v_xy, 1, 1)
                                    .squeeze_dim::<2>(2)
                                    .without_autodiff();
                                let tx = part(&cache.toe_xyz, 0, 1)
                                    .squeeze_dim::<2>(2)
                                    .without_autodiff();
                                let ty = part(&cache.toe_xyz, 1, 1)
                                    .squeeze_dim::<2>(2)
                                    .without_autodiff();
                                // SHADOW Appendix A velocity-proportional lookahead (`0.08 s` /
                                // `0.16 s`, capped at `0.24 m` from sole center ≈ `13 cm` ahead of
                                // toe tip) + toe tip: adapts naturally to slow 1-step and fast
                                // `a1b2a3b4` 2-riser swings, paired with `fade(0.70 -> 0.90)`.
                                let dx08 = (vx.clone() * 0.08).clamp(-0.18, 0.18);
                                let dy08 = (vy.clone() * 0.08).clamp(-0.18, 0.18);
                                let dx16 = (vx * 0.16).clamp(-0.24, 0.24);
                                let dy16 = (vy * 0.16).clamp(-0.24, 0.24);
                                let xs = Tensor::cat(
                                    vec![
                                        sx.clone().add_scalar(probe_r),
                                        sx.clone().sub_scalar(probe_r),
                                        sx.clone(),
                                        sx.clone(),
                                        tx,
                                        sx.clone() + dx08,
                                        sx + dx16,
                                    ],
                                    1,
                                );
                                let ys = Tensor::cat(
                                    vec![
                                        sy.clone(),
                                        sy.clone(),
                                        sy.clone().add_scalar(probe_r),
                                        sy.clone().sub_scalar(probe_r),
                                        ty,
                                        sy.clone() + dy08,
                                        sy + dy16,
                                    ],
                                    1,
                                );
                                let z_all = terrain
                                    .sample_xy_nearest_raw(xs, ys)
                                    .reshape([n, 7, f_count]);
                                let z_nb = z_all.clone().slice_dim(1, 0..4);
                                let z_ahead =
                                    z_all.slice_dim(1, 4..7).max_dim(1).squeeze_dim::<2>(1);
                                let z_c_2d = cache.z_terrain.clone().without_autodiff();
                                let z_c = z_c_2d.clone().unsqueeze_dim::<3>(1);
                                let span = (z_nb - z_c).abs().max_dim(1).squeeze_dim::<2>(1);
                                // Cap lookahead rise to at most one step (`+0.20 m`) above `z_c`.
                                let z_lookahead_raw =
                                    z_c_2d.clone() + (z_ahead - z_c_2d).clamp(0.0, 0.20);
                                GaitClearancePeakCache {
                                    flat_height,
                                    stair_height,
                                    probe_r,
                                    h_peak_raw: (span * 0.7 + flat_height)
                                        .clamp(flat_height, stair_height),
                                    z_lookahead_raw,
                                }
                            };
                            let cached = view
                                .get_or_try_detached_cache::<GaitClearancePeakCache, _>(|| {
                                    Ok(compute_peak())
                                })?;
                            let peak = if (cached.flat_height - flat_height).abs() < 1e-12
                                && (cached.stair_height - stair_height).abs() < 1e-12
                                && (cached.probe_r - probe_r).abs() < 1e-12
                            {
                                cached
                            } else {
                                compute_peak()
                            };
                            (
                                match_device_f(peak.h_peak_raw, dev),
                                Some(match_device_f(peak.z_lookahead_raw, dev)),
                            )
                        } else {
                            (Tensor::full([n, f_count], flat_height, dev), None)
                        };

                        let h_des = h_peak * arc * in_swing.clone();
                        let stance_clearance = cache.clearance;
                        let swing_clearance = match z_lookahead {
                            Some(z_ahead) => {
                                let z_c = cache.z_terrain.detach();
                                let z_eff = z_c.clone() + lookahead_gate * (z_ahead - z_c);
                                cache.z_min - z_eff
                            }
                            None => stance_clearance.clone(),
                        };
                        let stance_cost =
                            relu(stance_clearance).square() * in_stance * stance_weight;
                        let low_err =
                            relu(h_des.clone().sub_scalar(lower_margin) - swing_clearance.clone());
                        let high_err = relu(swing_clearance - h_des.add_scalar(upper_margin));
                        let swing_cost =
                            (low_err.square() + high_err.square() * upper_weight) * in_swing;
                        Ok((stance_cost + swing_cost).sum_dim(1).squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_STAND_STILL,
        RewardFactory {
            validate: |raw| {
                let p: StandStillParams = parse_params(FUNC_STAND_STILL, raw)?;
                validate_opt_cmd_name(
                    "rewards.stand_still.command_name",
                    p.command_name.as_deref(),
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: StandStillParams = parse_params(FUNC_STAND_STILL, raw)?;
                if let Some(name) = &p.command_name {
                    let _ = ctx.commands.get::<UniformVelocityCommand>(name)?;
                }
                let nj = ctx.model.joints();
                let offset = param_row(&ctx.model.offset, ctx.device);
                let cmd_name = p.command_name;
                Ok((
                    Arc::new(move |view| {
                        let Some(moving) = velocity_moving_mask(view, cmd_name.as_deref())? else {
                            return Ok(Tensor::zeros([view.num_envs()], &view.next.qpos.device()));
                        };
                        let standing = moving.neg().add_scalar(1.0);
                        let qvel_sq = part(&view.next.qvel, 6, nj)
                            .square()
                            .mean_dim(1)
                            .squeeze_dim::<1>(1);
                        let qpos_sq = (part(&view.next.qpos, 7, nj) - offset.clone())
                            .square()
                            .mean_dim(1)
                            .squeeze_dim::<1>(1);
                        let root_v_xy_sq = part(&view.next.qvel, 0, 2)
                            .square()
                            .sum_dim(1)
                            .squeeze_dim::<1>(1);
                        Ok((qvel_sq + qpos_sq * 2.0 + root_v_xy_sq * 2.0) * standing)
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_GAIT_PHASE_CONTACT,
        RewardFactory {
            validate: |raw| {
                let p: GaitPhaseContactParams = parse_params(FUNC_GAIT_PHASE_CONTACT, raw)?;
                if !p.contact_height.is_finite() || p.contact_height <= 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.gait_phase_contact.contact_height",
                        reason: format!(
                            "contact_height must be finite and > 0, got {}",
                            p.contact_height
                        ),
                    });
                }
                if !p.contact_temp.is_finite() || p.contact_temp <= 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.gait_phase_contact.contact_temp",
                        reason: format!(
                            "contact_temp must be finite and > 0, got {}",
                            p.contact_temp
                        ),
                    });
                }
                validate_opt_cmd_name(
                    "rewards.gait_phase_contact.command_name",
                    p.command_name.as_deref(),
                )?;
                validate_opt_cmd_name(
                    "rewards.gait_phase_contact.velocity_command_name",
                    p.velocity_command_name.as_deref(),
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: GaitPhaseContactParams = parse_params(FUNC_GAIT_PHASE_CONTACT, raw)?;
                require_cmd::<GaitPhaseCommand>(
                    ctx,
                    "rewards.gait_phase_contact",
                    FUNC_GAIT_PHASE_CONTACT,
                    p.command_name.as_deref(),
                    "GaitPhaseCommand",
                )?;
                if let Some(name) = &p.velocity_command_name {
                    let _ = ctx.commands.get::<UniformVelocityCommand>(name)?;
                }
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                let contact_height = p.contact_height;
                let inv_temp = 1.0 / p.contact_temp;
                let cmd_name = p.command_name;
                let vel_cmd_name = p.velocity_command_name;
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let dev = &view.next.qpos.device();
                        let Some(spec) = foot_bodies.as_ref() else {
                            return Ok(Tensor::zeros([n], dev));
                        };
                        let gait_cmd = resolve_gait_cmd(view, cmd_name.as_deref())?;
                        let cache = eval_foot_kinematics(view, spec)?;
                        let f_count = spec.feet.len();
                        let gait_params = gait_cmd.params();
                        let stance_ratio = gait_params.stance_ratio;
                        let phase_offset = gait_params.phase_offset;
                        let phi = gait_cmd.phase();
                        let moving = match velocity_moving_mask(view, vel_cmd_name.as_deref())? {
                            Some(m) => m,
                            None => Tensor::ones([n], dev),
                        };

                        let mut swing_cols = Vec::with_capacity(f_count);
                        for f in 0..f_count {
                            let raw_f = phi.clone() + (f as f64) * phase_offset;
                            let phi_f = raw_f.clone() - raw_f.int().float();
                            let in_swing_f =
                                phi_f.greater_equal_elem(stance_ratio).float() * moving.clone();
                            swing_cols.push(in_swing_f.unsqueeze_dim::<2>(1));
                        }
                        let in_swing = Tensor::cat(swing_cols, 1);
                        let in_stance = in_swing.clone().neg().add_scalar(1.0);
                        let p_contact = sigmoid(
                            (cache.clearance.mul_scalar(-1.0).add_scalar(contact_height))
                                * inv_temp,
                        );
                        let match_score = in_stance * p_contact.clone()
                            + in_swing * p_contact.neg().add_scalar(1.0);
                        Ok(match_score.mean_dim(1).squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_GAIT_STEP_OVER,
        RewardFactory {
            validate: |raw| {
                let p: GaitStepOverParams = parse_params(FUNC_GAIT_STEP_OVER, raw)?;
                if !p.min_cmd_speed.is_finite() || p.min_cmd_speed < 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.gait_step_over.min_cmd_speed",
                        reason: format!(
                            "min_cmd_speed must be finite and >= 0, got {}",
                            p.min_cmd_speed
                        ),
                    });
                }
                if !p.step_fraction.is_finite() || p.step_fraction <= 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.gait_step_over.step_fraction",
                        reason: format!(
                            "step_fraction must be finite and > 0, got {}",
                            p.step_fraction
                        ),
                    });
                }
                if !p.min_step_over.is_finite() || p.min_step_over < 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.gait_step_over.min_step_over",
                        reason: format!(
                            "min_step_over must be finite and >= 0, got {}",
                            p.min_step_over
                        ),
                    });
                }
                if !p.max_step_over.is_finite() || p.max_step_over < p.min_step_over {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.gait_step_over.max_step_over",
                        reason: format!(
                            "max_step_over ({}) must be finite and >= min_step_over ({})",
                            p.max_step_over, p.min_step_over
                        ),
                    });
                }
                if !p.pre_touchdown_span.is_finite()
                    || p.pre_touchdown_span <= 0.0
                    || !p.post_touchdown_span.is_finite()
                    || p.post_touchdown_span <= 0.0
                    || p.pre_touchdown_span + p.post_touchdown_span >= 1.0
                {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.gait_step_over.touchdown_span",
                        reason: format!(
                            "pre_touchdown_span ({}) and post_touchdown_span ({}) must be > 0 with sum < 1",
                            p.pre_touchdown_span, p.post_touchdown_span
                        ),
                    });
                }
                if let Some(thresh) = p.edge_step_threshold
                    && (!thresh.is_finite() || thresh <= 0.0)
                {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.gait_step_over.edge_step_threshold",
                        reason: format!("edge_step_threshold must be finite and > 0, got {thresh}"),
                    });
                }
                if !p.edge_kappa_max.is_finite()
                    || p.edge_kappa_max <= 0.0
                    || p.edge_kappa_max > 1.0
                {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.gait_step_over.edge_kappa_max",
                        reason: format!(
                            "edge_kappa_max must be finite in (0, 1], got {}",
                            p.edge_kappa_max
                        ),
                    });
                }
                validate_opt_cmd_name(
                    "rewards.gait_step_over.command_name",
                    p.command_name.as_deref(),
                )?;
                validate_opt_cmd_name(
                    "rewards.gait_step_over.velocity_command_name",
                    p.velocity_command_name.as_deref(),
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: GaitStepOverParams = parse_params(FUNC_GAIT_STEP_OVER, raw)?;
                require_cmd::<GaitPhaseCommand>(
                    ctx,
                    "rewards.gait_step_over",
                    FUNC_GAIT_STEP_OVER,
                    p.command_name.as_deref(),
                    "GaitPhaseCommand",
                )?;
                require_cmd::<UniformVelocityCommand>(
                    ctx,
                    "rewards.gait_step_over",
                    FUNC_GAIT_STEP_OVER,
                    p.velocity_command_name.as_deref(),
                    "UniformVelocityCommand",
                )?;
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                let min_cmd_speed = p.min_cmd_speed;
                let step_fraction = p.step_fraction;
                let min_step_over = p.min_step_over;
                let max_step_over = p.max_step_over;
                let pre_span = p.pre_touchdown_span;
                let post_span = p.post_touchdown_span;
                let edge_step_threshold = p.edge_step_threshold;
                let edge_kappa_max = p.edge_kappa_max;
                let cmd_name = p.command_name;
                let vel_cmd_name = p.velocity_command_name;
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let dev = &view.next.qpos.device();
                        let Some(spec) = foot_bodies.as_ref().filter(|s| s.feet.len() >= 2) else {
                            return Ok(Tensor::zeros([n], dev));
                        };
                        let gait_cmd = resolve_gait_cmd(view, cmd_name.as_deref())?;
                        let vel_cmd = resolve_vel_cmd(view, vel_cmd_name.as_deref())?;
                        let vel = vel_cmd.commands();
                        let v_xy = part(vel, 0, 2);
                        let v_lin = (v_xy.clone().square().sum_dim(1) + 1e-8)
                            .sqrt()
                            .squeeze_dim::<1>(1);
                        let gate_lo = (min_cmd_speed - 0.05).max(0.0);
                        let cmd_gate = ((v_lin.clone() - gate_lo) / 0.10).clamp(0.0, 1.0);

                        let inv_v = v_lin.clone().unsqueeze_dim::<2>(1).recip();
                        let u_body = Tensor::cat(vec![v_xy * inv_v, Tensor::zeros([n, 1], dev)], 1);
                        let root_q = part(&view.next.qpos, 3, 4).detach();
                        let u_world_xy = part(&rotate(&root_q, &u_body), 0, 2);
                        let u_w_norm = (u_world_xy.clone().square().sum_dim(1) + 1e-8).sqrt();
                        let heading_xy = u_world_xy / u_w_norm;

                        let freq = gait_cmd.effective_frequency(vel);
                        let d_min = ((v_lin / (freq * 2.0)) * step_fraction)
                            .clamp(min_step_over, max_step_over);

                        let cache = eval_foot_kinematics(view, spec)?;
                        let safe_advance_gate = if let (Some(terrain), Some(step_thresh)) =
                            (view.terrain, edge_step_threshold)
                        {
                            let edge =
                                eval_sole_edge_cache(view, spec, &cache, terrain, step_thresh)?;
                            Some(match_device_f(
                                (edge.k_c / edge_kappa_max)
                                    .neg()
                                    .add_scalar(1.0)
                                    .clamp(0.0, 1.0),
                                dev,
                            ))
                        } else {
                            None
                        };

                        let p0 = cache.sole_xy.clone().slice_dim(1, 0..1).squeeze_dim::<2>(1);
                        let p1 = cache.sole_xy.slice_dim(1, 1..2).squeeze_dim::<2>(1);

                        let phase_offset = gait_cmd.params().phase_offset;
                        let phi = gait_cmd.phase();
                        let mut total = Tensor::zeros([n], dev);
                        for (f, (p_swing, p_stance)) in [(0usize, (&p0, &p1)), (1usize, (&p1, &p0))]
                        {
                            let raw_f = phi.clone() + (f as f64) * phase_offset;
                            let phi_f = raw_f.clone() - raw_f.int().float();
                            let pre =
                                ((phi_f.clone() - (1.0 - pre_span)) / pre_span).clamp(0.0, 1.0);
                            let post = if post_span > 0.0 {
                                (phi_f.neg() / post_span + 1.0).clamp(0.0, 1.0)
                            } else {
                                Tensor::zeros([n], dev)
                            };
                            let w_td = pre + post;

                            let adv = ((p_swing.clone() - p_stance.clone().detach())
                                * heading_xy.clone())
                            .sum_dim(1)
                            .squeeze_dim::<1>(1);
                            let deficit = relu(d_min.clone() - adv);
                            let step_cost = deficit.square() * w_td;
                            let step_cost = match &safe_advance_gate {
                                Some(g) => {
                                    step_cost * g.clone().slice_dim(1, f..f + 1).squeeze_dim::<1>(1)
                                }
                                None => step_cost,
                            };
                            total = total + step_cost;
                        }
                        Ok(total * cmd_gate)
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_FOOT_IMPACT_VEL,
        RewardFactory {
            validate: |raw| {
                let p: FootImpactVelParams = parse_params(FUNC_FOOT_IMPACT_VEL, raw)?;
                if !p.height_threshold.is_finite() || p.height_threshold <= 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.foot_impact_vel.height_threshold",
                        reason: format!(
                            "height_threshold must be finite and > 0, got {}",
                            p.height_threshold
                        ),
                    });
                }
                if !p.height_temp.is_finite() || p.height_temp <= 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.foot_impact_vel.height_temp",
                        reason: format!(
                            "height_temp must be finite and > 0, got {}",
                            p.height_temp
                        ),
                    });
                }
                if !p.vel_threshold.is_finite() || p.vel_threshold < 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.foot_impact_vel.vel_threshold",
                        reason: format!(
                            "vel_threshold must be finite and >= 0, got {}",
                            p.vel_threshold
                        ),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: FootImpactVelParams = parse_params(FUNC_FOOT_IMPACT_VEL, raw)?;
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                let h_thresh = p.height_threshold;
                let inv_temp = 1.0 / p.height_temp;
                let v_thresh = p.vel_threshold;
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let dev = &view.next.qpos.device();
                        let Some(spec) = foot_bodies.as_ref() else {
                            return Ok(Tensor::zeros([n], dev));
                        };
                        let cache = eval_foot_kinematics(view, spec)?;
                        let near_ground = sigmoid(
                            (cache.clearance.clone().neg().add_scalar(h_thresh)) * inv_temp,
                        )
                        .detach();
                        let excess = relu(cache.sole_v_z.neg().sub_scalar(v_thresh));
                        Ok((near_ground * excess.square())
                            .sum_dim(1)
                            .squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_FEET_TOO_NEAR,
        RewardFactory {
            validate: |raw| {
                let p: FeetTooNearParams = parse_params(FUNC_FEET_TOO_NEAR, raw)?;
                if !p.min_dist.is_finite() || p.min_dist <= 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.feet_too_near.min_dist",
                        reason: format!("min_dist must be finite and > 0, got {}", p.min_dist),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: FeetTooNearParams = parse_params(FUNC_FEET_TOO_NEAR, raw)?;
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                let min_dist = p.min_dist;
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let dev = &view.next.qpos.device();
                        let Some(spec) = foot_bodies.as_ref().filter(|s| s.feet.len() >= 2) else {
                            return Ok(Tensor::zeros([n], dev));
                        };
                        let cache = eval_foot_kinematics(view, spec)?;
                        let p0 = cache.sole_xy.clone().slice_dim(1, 0..1).squeeze_dim::<2>(1);
                        let p1 = cache.sole_xy.slice_dim(1, 1..2).squeeze_dim::<2>(1);
                        let dist = ((p0 - p1).square().sum_dim(1) + 1e-6)
                            .sqrt()
                            .squeeze_dim::<1>(1);
                        Ok(relu(dist.neg().add_scalar(min_dist)))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_FEET_ORIENTATION_L2,
        RewardFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_FEET_ORIENTATION_L2, raw)?;
                Ok(())
            },
            compile: Arc::new(|ctx, _raw| {
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let dev = &view.next.qpos.device();
                        let Some(spec) = foot_bodies.as_ref() else {
                            return Ok(Tensor::zeros([n], dev));
                        };
                        let cache = eval_foot_kinematics(view, spec)?;
                        let g = gravity(&cache.foot_quats);
                        Ok(part(&g, 0, 2)
                            .square()
                            .sum_dim(2)
                            .squeeze_dim::<2>(2)
                            .sum_dim(1)
                            .squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_ARM_SWING_COUPLING,
        RewardFactory {
            validate: |raw| {
                let p: ArmSwingCouplingParams = parse_params(FUNC_ARM_SWING_COUPLING, raw)?;
                p.validate()
            },
            compile: Arc::new(|ctx, raw| {
                let p: ArmSwingCouplingParams = parse_params(FUNC_ARM_SWING_COUPLING, raw)?;
                p.validate()?;
                let nj = ctx.model.joints();
                let find_pitch = |needle: &str| -> Option<(usize, f64, f64)> {
                    let j = (0..nj).find(|&idx| ctx.model.joint_name(idx) == needle)?;
                    let axis_y = ctx.model.links.get(1 + j).map_or(1.0, |l| l.axis[1]);
                    let sign = if axis_y < 0.0 { -1.0 } else { 1.0 };
                    let off = ctx.model.offset.get(j).copied().unwrap_or(0.0);
                    Some((j, off, sign))
                };
                let joints = (
                    find_pitch("left_hip_pitch_joint"),
                    find_pitch("right_hip_pitch_joint"),
                    find_pitch("left_shoulder_pitch_joint"),
                    find_pitch("right_shoulder_pitch_joint"),
                );
                let gain = p.gain;
                let max_swing = p.max_swing;
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let dev = &view.next.qpos.device();
                        let (
                            Some((l_hp, l_hp_off, l_hp_s)),
                            Some((r_hp, r_hp_off, r_hp_s)),
                            Some((l_sp, l_sp_off, l_sp_s)),
                            Some((r_sp, r_sp_off, r_sp_s)),
                        ) = joints
                        else {
                            return Ok(Tensor::zeros([n], dev));
                        };
                        let signed_dev = |j: usize, off: f64, s: f64| -> Tensor<1> {
                            part(&view.next.qpos, 7 + j, 1)
                                .squeeze_dim::<1>(1)
                                .sub_scalar(off)
                                .mul_scalar(s)
                        };
                        // Detach hip targets so gradients drive natural contralateral arm swing
                        // without perturbing leg balance or gait optimization.
                        let l_hip = signed_dev(l_hp, l_hp_off, l_hp_s).detach();
                        let r_hip = signed_dev(r_hp, r_hp_off, r_hp_s).detach();
                        let l_sh = signed_dev(l_sp, l_sp_off, l_sp_s);
                        let r_sh = signed_dev(r_sp, r_sp_off, r_sp_s);
                        let l_target = (r_hip * gain).clamp(-max_swing, max_swing);
                        let r_target = (l_hip * gain).clamp(-max_swing, max_swing);
                        Ok((l_sh - l_target).square() + (r_sh - r_target).square())
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_HUMAN_GAIT_REF,
        RewardFactory {
            validate: |raw| {
                let p: HumanGaitRefParams = parse_params(FUNC_HUMAN_GAIT_REF, raw)?;
                p.validate()
            },
            compile: Arc::new(|ctx, raw| {
                let p: HumanGaitRefParams = parse_params(FUNC_HUMAN_GAIT_REF, raw)?;
                p.validate()?;
                require_cmd::<GaitPhaseCommand>(
                    ctx,
                    "rewards.human_gait_ref",
                    FUNC_HUMAN_GAIT_REF,
                    p.command_name.as_deref(),
                    "GaitPhaseCommand",
                )?;
                if let Some(name) = &p.velocity_command_name {
                    let _ = ctx.commands.get::<UniformVelocityCommand>(name)?;
                }
                let nj = ctx.model.joints();
                // Resolve each joint's (index, default_offset, y-axis sign) so the same LAFAN1
                // symmetric harmonic targets work identically across opposing-axis (RP1) and
                // same-axis (G1) humanoids.
                let find_j = |needle: &str| -> Option<(usize, f64, f64)> {
                    let j = (0..nj).find(|&idx| ctx.model.joint_name(idx) == needle)?;
                    let axis_y = ctx.model.links.get(1 + j).map_or(1.0, |l| l.axis[1]);
                    let sign = if axis_y < 0.0 { -1.0 } else { 1.0 };
                    let off = ctx.model.offset.get(j).copied().unwrap_or(0.0);
                    Some((j, off, sign))
                };
                // Left canonical convention (+Y axis, matching RP1 left leg/arm):
                // hip_pitch/ankle_pitch/shoulder_pitch have +Y = flexion/extension; knee has -Y
                // on RP1 (where negative = bend). We express canonical targets in +Y pitch sign
                // for hip/ankle/shoulder and in canonical knee-bend sign (negative = bent, matching
                // RP1 left_knee axis = -Y, so `sign_knee = -sign(axis_y)`).
                let l_hp = find_j("left_hip_pitch_joint");
                let r_hp = find_j("right_hip_pitch_joint");
                let l_kn = find_j("left_knee_joint").map(|(j, o, s)| (j, o, -s));
                let r_kn = find_j("right_knee_joint").map(|(j, o, s)| (j, o, -s));
                let l_ap = find_j("left_ankle_pitch_joint");
                let r_ap = find_j("right_ankle_pitch_joint");
                let l_sp = find_j("left_shoulder_pitch_joint");
                let r_sp = find_j("right_shoulder_pitch_joint");

                let ref_vel = p.ref_vel;
                let phase_shift = p.phase_shift;
                let w_hip = p.hip_weight;
                let w_knee = p.knee_weight;
                let w_ankle = p.ankle_weight;
                let w_arm = p.arm_weight;
                let arm_scale = p.arm_swing_scale;
                let cmd_name = p.command_name;
                let vel_cmd_name = p.velocity_command_name;

                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let dev = &view.next.qpos.device();
                        let gait_cmd = resolve_gait_cmd(view, cmd_name.as_deref())?;
                        let vel_cmd = match vel_cmd_name.as_deref() {
                            Some(name) => Some(view.command::<UniformVelocityCommand>(name)?),
                            None => view.first_command::<UniformVelocityCommand>(),
                        };
                        let Some(vc) = vel_cmd else {
                            return Ok(Tensor::zeros([n], dev));
                        };
                        let cmd = vc.commands();
                        let vx = part(cmd, 0, 1).squeeze_dim::<1>(1);
                        let vy_abs = part(cmd, 1, 1).squeeze_dim::<1>(1).abs();
                        // Activate smoothly for forward walking (`vx > 0.10`), tapering off if
                        // lateral strafing dominates so pure strafe/backward/turn stay natural.
                        let fwd_gate = ((vx.clone().sub_scalar(0.08)) / 0.30).clamp(0.0, 1.0);
                        let strafe_fade = (vy_abs.neg().add_scalar(0.35) / 0.25).clamp(0.25, 1.0);
                        let gate = fwd_gate * strafe_fade;
                        let amp = (vx / ref_vel).clamp(0.35, 1.25);

                        let phi_l = gait_cmd.phase().clone().add_scalar(phase_shift);
                        let phi_r = phi_l.clone().add_scalar(0.5);

                        let eval_side = |phi: Tensor<1>,
                                         hp: Option<(usize, f64, f64)>,
                                         kn: Option<(usize, f64, f64)>,
                                         ap: Option<(usize, f64, f64)>,
                                         sp: Option<(usize, f64, f64)>|
                         -> Tensor<1> {
                            let t1 = phi.clone().mul_scalar(std::f64::consts::TAU);
                            let t2 = phi.mul_scalar(2.0 * std::f64::consts::TAU);
                            let c1 = t1.clone().cos();
                            let s1 = t1.sin();
                            let c2 = t2.clone().cos();
                            let s2 = t2.sin();

                            let mut side_cost = Tensor::zeros([n], dev);
                            if let Some((j, off, sgn)) = hp
                                && w_hip > 0.0
                            {
                                // LAFAN1 hip_pitch deviation around default pose (-0.18):
                                let delta_ref = (c1.clone().mul_scalar(-0.29)
                                    + s1.clone().mul_scalar(-0.13)
                                    + c2.clone().mul_scalar(-0.05)
                                    + s2.clone().mul_scalar(0.02)
                                    - 0.06)
                                    * amp.clone();
                                let q_dev = part(&view.next.qpos, 7 + j, 1)
                                    .squeeze_dim::<1>(1)
                                    .sub_scalar(off)
                                    .mul_scalar(sgn);
                                side_cost =
                                    side_cost + (q_dev - delta_ref).square().mul_scalar(w_hip);
                            }
                            if let Some((j, off, sgn)) = kn
                                && w_knee > 0.0
                            {
                                // LAFAN1 knee deviation around default pose (-0.50):
                                // bends cleanly to ~-1.05 rad during swing, extends to ~-0.24 in stance.
                                let delta_ref = (c1.clone().mul_scalar(-0.24)
                                    + s1.clone().mul_scalar(0.35)
                                    + c2.clone().mul_scalar(0.01)
                                    + s2.clone().mul_scalar(0.15)
                                    - 0.04)
                                    * amp.clone();
                                let q_dev = part(&view.next.qpos, 7 + j, 1)
                                    .squeeze_dim::<1>(1)
                                    .sub_scalar(off)
                                    .mul_scalar(sgn);
                                side_cost =
                                    side_cost + (q_dev - delta_ref).square().mul_scalar(w_knee);
                            }
                            if let Some((j, off, sgn)) = ap
                                && w_ankle > 0.0
                            {
                                // LAFAN1 ankle_pitch heel-strike & toe-off modulation:
                                let delta_ref = (c1.clone().mul_scalar(0.13)
                                    + s1.clone().mul_scalar(0.01)
                                    + c2.clone().mul_scalar(-0.03)
                                    + s2.clone().mul_scalar(-0.01)
                                    + 0.12)
                                    * amp.clone();
                                let q_dev = part(&view.next.qpos, 7 + j, 1)
                                    .squeeze_dim::<1>(1)
                                    .sub_scalar(off)
                                    .mul_scalar(sgn);
                                side_cost =
                                    side_cost + (q_dev - delta_ref).square().mul_scalar(w_ankle);
                            }
                            if let Some((j, off, sgn)) = sp
                                && w_arm > 0.0
                            {
                                // LAFAN1 anti-phase human shoulder-pitch swing (~±15–20°):
                                let delta_ref = (c1.mul_scalar(0.12)
                                    + s1.mul_scalar(0.055)
                                    + c2.mul_scalar(-0.02)
                                    + s2.mul_scalar(-0.01))
                                    * amp.clone().mul_scalar(arm_scale);
                                let q_dev = part(&view.next.qpos, 7 + j, 1)
                                    .squeeze_dim::<1>(1)
                                    .sub_scalar(off)
                                    .mul_scalar(sgn);
                                side_cost =
                                    side_cost + (q_dev - delta_ref).square().mul_scalar(w_arm);
                            }
                            side_cost
                        };

                        let cost_l = eval_side(phi_l, l_hp, l_kn, l_ap, l_sp);
                        let cost_r = eval_side(phi_r, r_hp, r_kn, r_ap, r_sp);
                        Ok((cost_l + cost_r) * gate)
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::velocity::mdp::commands::{GaitPhaseCommand, GaitPhaseCommandParams};
    use burn::tensor::{Bool, Tensor, TensorData};
    use std::collections::BTreeMap;
    use surprise_kernel::random::Key;
    use surprise_lab::assets::Model;
    use surprise_lab::envs::mdp::commands::{UniformVelocityCommand, VelocityCommandParams};
    use surprise_lab::envs::{EnvState, EnvView, Mode};
    use surprise_lab::managers::action_cfg::ActionManagerCfg;
    use surprise_lab::managers::command_manager::{CommandSnapshot, CommandTerm};
    use surprise_lab::managers::reward_manager::{CompiledRewardTerm, RewardManager};
    use surprise_lab::managers::term_registry::{CompileContext, compile_reward_term};
    use surprise_lab::managers::{ActionManager, CommandManager};
    use surprise_lab::scene::{InteractiveScene, InteractiveSceneCfg, SceneData};
    use surprise_lab::sensors::{ContactSensorData, SensorData};
    use surprise_lab::terrains::TerrainSampler;
    use surprise_lab::terrains::{GeneratedTerrain, TerrainBox, TerrainGeometry};
    use surprise_lab::utils::geometry::Kinematics;

    #[test]
    fn gait_step_over_and_foot_impact_vel_forward_and_bptt_gradients() -> LabResult<()> {
        crate::velocity::mdp::register_terms();
        let d = Device::flex();
        let model = Model::new()?;
        let dt = 0.02_f64;
        let nj = model.joints();
        let nq = model.qpos();
        let nv = model.qvel();
        let l_hip_idx = (0..nj)
            .find(|&j| model.joint_name(j) == "left_hip_pitch_joint")
            .ok_or_else(|| LabError::Invalid("missing left_hip_pitch_joint".into()))?;
        let r_hip_idx = (0..nj)
            .find(|&j| model.joint_name(j) == "right_hip_pitch_joint")
            .ok_or_else(|| LabError::Invalid("missing right_hip_pitch_joint".into()))?;

        let mut commands = CommandManager::new();
        commands.insert(
            "base_velocity",
            Box::new(UniformVelocityCommand::new(
                VelocityCommandParams {
                    lin_vel_x: [-0.3, 1.0],
                    lin_vel_y: [-0.3, 0.3],
                    ang_vel_z: [-0.8, 0.8],
                    resample_prob: 0.0,
                    standing_prob: 0.0,
                },
                &d,
            )?),
        );
        commands.insert(
            "gait_phase",
            Box::new(GaitPhaseCommand::new(
                GaitPhaseCommandParams {
                    frequency: 0.85,
                    stance_ratio: 0.55,
                    phase_offset: 0.5,
                    adaptive_step_length: Some(0.33),
                    min_frequency: 0.65,
                    max_frequency: 1.15,
                },
                dt,
                &d,
            )?),
        );
        commands.reset_all(4, &model, Mode::Eval, 1.0, Key::seed(1), &d)?;
        let v_data: Vec<f32> = vec![
            0.0, 0.0, 0.0, // w0
            0.0, 0.0, 0.6, // w1
            0.55, 0.0, 0.0, // w2
            0.55, 0.0, 0.0, // w3
        ];
        commands
            .get_mut::<UniformVelocityCommand>("base_velocity")?
            .set_commands(Tensor::from_data(TensorData::new(v_data, [4, 3]), &d))?;

        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let scene =
            InteractiveScene::compile(&InteractiveSceneCfg::default(), &model, None, None, dt, &d)?;
        let extras = BTreeMap::new();
        let ctx = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            scene: &scene,
            terrain: None,
            commands: &commands,
            dt,
            extras: &extras,
            sensor_usage: None,
        };
        let (so_fn, so_dt, _) = compile_reward_term(
            &ctx,
            FUNC_GAIT_STEP_OVER,
            &serde_json::to_value(GaitStepOverParams::default()).unwrap(),
        )?;
        let (imp_fn, imp_dt, _) = compile_reward_term(
            &ctx,
            FUNC_FOOT_IMPACT_VEL,
            &serde_json::to_value(FootImpactVelParams::default()).unwrap(),
        )?;
        let rewards = RewardManager::new(vec![
            CompiledRewardTerm {
                name: "step_over".into(),
                weight: 1.0,
                scale_by_dt: so_dt,
                func: so_fn,
            },
            CompiledRewardTerm {
                name: "impact".into(),
                weight: 1.0,
                scale_by_dt: imp_dt,
                func: imp_fn,
            },
        ])?;

        let kin = Kinematics::new(&model, &d)?;
        let root_z = model.init_root_z.unwrap_or(0.755) as f32;
        let mut q_next_vec = Vec::with_capacity(4 * nq);
        for w in 0..4 {
            let mut row = vec![0.0_f32; nq];
            row[2] = root_z;
            row[3] = 1.0; // identity quat wxyz
            for (j, &off) in model.offset.iter().enumerate() {
                row[7 + j] = off as f32;
            }
            if w == 3 {
                row[7 + l_hip_idx] = -1.05;
                row[7 + r_hip_idx] = 0.25;
            }
            q_next_vec.extend_from_slice(&row);
        }
        let mut q_prev_vec = q_next_vec.clone();
        q_prev_vec[2 * nq + 2] += (0.20 * dt) as f32;
        q_prev_vec[3 * nq + 2] += (1.60 * dt) as f32;

        let q_prev = Tensor::from_data(TensorData::new(q_prev_vec.clone(), [4, nq]), &d);
        let q_next_base = Tensor::from_data(TensorData::new(q_next_vec.clone(), [4, nq]), &d);
        let v_zero = Tensor::zeros([4, nv], &d);
        let act_zero = Tensor::zeros([4, actions.action_dim()], &d);
        let ctrl_zero = Tensor::zeros([4, actions.num_actuators()], &d);
        let empty_readings = SceneData::default();

        let make_state = |qpos: Tensor<2>| EnvState {
            qpos,
            qvel: v_zero.clone(),
            warm: v_zero.clone(),
            previous: act_zero.clone(),
            prev_previous: act_zero.clone(),
            friction: Tensor::ones([4], &d),
            com: Tensor::zeros([4, 3], &d),
            bias: Tensor::zeros([4, nj], &d),
            terrain_tiles: vec![0; 4],
            steps: Tensor::zeros([4], &d),
        };

        let eval_terms = |q_next: Tensor<2>,
                          scales: Option<&BTreeMap<String, f64>>|
         -> LabResult<(Tensor<1>, Vec<Tensor<1>>)> {
            let prev_state = make_state(q_prev.clone());
            let next_state = make_state(q_next);
            let view = EnvView::new(
                &model,
                &d,
                Mode::Eval,
                dt,
                100,
                &prev_state,
                &next_state,
                &act_zero,
                &ctrl_zero,
                &actions,
                &commands,
                Some(&empty_readings),
                None,
                Key::seed(2),
                &[],
                None,
                None,
                &kin,
            );
            let out = rewards.compute(&view, scales, true)?;
            Ok((
                out.total,
                vec![out.breakdown[0].1.clone(), out.breakdown[1].1.clone()],
            ))
        };

        let (_, terms) = eval_terms(q_next_base.clone(), None)?;
        let step_over_vals = terms[0].clone().try_into_data()?.try_into_vec_as::<f32>()?;
        let impact_vals = terms[1].clone().try_into_data()?.try_into_vec_as::<f32>()?;

        assert!(step_over_vals[0].abs() < 1e-7, "standing must be 0");
        assert!(step_over_vals[1].abs() < 1e-7, "pure yaw turn must be 0");
        assert!(
            step_over_vals[2] > 1e-4,
            "side-by-side at touchdown must be penalized, got {}",
            step_over_vals[2]
        );
        assert!(
            step_over_vals[3].abs() < 1e-7,
            "step-over-step (>d_min) must have 0 penalty, got {}",
            step_over_vals[3]
        );

        assert!(impact_vals[0].abs() < 1e-7, "still foot must have 0 impact");
        assert!(
            impact_vals[2].abs() < 1e-7,
            "gentle -0.2 m/s descent below 0.45 m/s deadzone must have 0 impact, got {}",
            impact_vals[2]
        );
        assert!(
            impact_vals[3] > 1e-3,
            "hard -1.6 m/s impact near ground must be penalized, got {}",
            impact_vals[3]
        );

        let mut only_step_over = BTreeMap::new();
        only_step_over.insert("step_over".into(), 1.0);
        only_step_over.insert("impact".into(), 0.0);
        let q_leaf = q_next_base.clone().inner().autodiff().require_grad();
        let (so_total, _) = eval_terms(q_leaf.clone(), Some(&only_step_over))?;
        let grads = so_total.sum().backward();
        let g_q = q_leaf
            .grad(&grads)
            .ok_or_else(|| LabError::Invalid("missing step_over grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let ad_l_hip = g_q[2 * nq + 7 + l_hip_idx];
        let ad_r_hip = g_q[2 * nq + 7 + r_hip_idx];

        assert!(
            ad_r_hip.abs() < 1e-7,
            "detached stance leg must have 0 gradient, got {ad_r_hip}"
        );
        assert!(
            ad_l_hip > 1e-4,
            "left_hip_pitch grad should be > 0 so -grad swings left foot forward, got {ad_l_hip}"
        );

        let eps = 1e-3_f32;
        let mut qp = q_next_vec.clone();
        qp[2 * nq + 7 + l_hip_idx] += eps;
        let mut qm = q_next_vec.clone();
        qm[2 * nq + 7 + l_hip_idx] -= eps;
        let fp = eval_terms(
            Tensor::from_data(TensorData::new(qp, [4, nq]), &d),
            Some(&only_step_over),
        )?
        .0
        .try_into_data()?
        .try_into_vec_as::<f32>()?[2];
        let fm = eval_terms(
            Tensor::from_data(TensorData::new(qm, [4, nq]), &d),
            Some(&only_step_over),
        )?
        .0
        .try_into_data()?
        .try_into_vec_as::<f32>()?[2];
        let fd_l_hip = (fp - fm) / (2.0 * eps);
        assert!(
            (ad_l_hip - fd_l_hip).abs() < 2e-4,
            "step_over autodiff ({ad_l_hip}) != FD ({fd_l_hip})"
        );

        let mut only_impact = BTreeMap::new();
        only_impact.insert("step_over".into(), 0.0);
        only_impact.insert("impact".into(), 1.0);
        let q_leaf2 = q_next_base.clone().inner().autodiff().require_grad();
        let (impact_t, _) = eval_terms(q_leaf2.clone(), Some(&only_impact))?;
        let g_imp = q_leaf2
            .grad(&impact_t.sum().backward())
            .ok_or_else(|| LabError::Invalid("missing impact grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let ad_z = g_imp[3 * nq + 2];
        let eval_impact_with_prev = |q_prev_alt: Vec<f32>| -> LabResult<f32> {
            let prev_state =
                make_state(Tensor::from_data(TensorData::new(q_prev_alt, [4, nq]), &d));
            let next_state = make_state(q_next_base.clone());
            let view = EnvView::new(
                &model,
                &d,
                Mode::Eval,
                dt,
                100,
                &prev_state,
                &next_state,
                &act_zero,
                &ctrl_zero,
                &actions,
                &commands,
                Some(&empty_readings),
                None,
                Key::seed(2),
                &[],
                None,
                None,
                &kin,
            );
            Ok(rewards
                .compute(&view, Some(&only_impact), false)?
                .total
                .try_into_data()?
                .try_into_vec_as::<f32>()?[3])
        };
        let mut qprev_p = q_prev_vec.clone();
        qprev_p[3 * nq + 2] += eps;
        let mut qprev_m = q_prev_vec;
        qprev_m[3 * nq + 2] -= eps;
        let fd_prev_z =
            (eval_impact_with_prev(qprev_p)? - eval_impact_with_prev(qprev_m)?) / (2.0 * eps);
        let expected_pure_vel_z = -fd_prev_z;
        assert!(
            ad_z < -1e-2 && (ad_z - expected_pure_vel_z).abs() < 2e-3,
            "foot_impact_vel ad_z ({ad_z}) must match pure velocity grad ({expected_pure_vel_z}) without clearance cheat"
        );
        Ok(())
    }

    #[test]
    fn feet_slide_soft_gate_brakes_pre_touchdown_without_lift_cheat() -> LabResult<()> {
        crate::velocity::mdp::register_terms();
        let d = Device::flex();
        let model = Model::new()?;
        let dt = 0.02_f64;
        let nj = model.joints();
        let nq = model.qpos();
        let nv = model.qvel();

        let commands = CommandManager::new();
        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let scene = InteractiveScene::compile(
            &InteractiveSceneCfg::standard_locomotion(),
            &model,
            None,
            None,
            dt,
            &d,
        )?;
        let extras = BTreeMap::new();
        let ctx = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            scene: &scene,
            terrain: None,
            commands: &commands,
            dt,
            extras: &extras,
            sensor_usage: None,
        };
        let (slide_fn, slide_dt, _) = compile_reward_term(
            &ctx,
            FUNC_FEET_SLIDE,
            &serde_json::to_value(FeetSlideParams { sensor: None }).unwrap(),
        )?;
        let rewards = RewardManager::new(vec![CompiledRewardTerm {
            name: "feet_slide".into(),
            weight: 1.0,
            scale_by_dt: slide_dt,
            func: slide_fn,
        }])?;

        let spec = compile_foot_bodies(&model, &d)
            .ok_or_else(|| LabError::Invalid("expected foot bodies".into()))?;
        let kin = Kinematics::new(&model, &d)?;
        let root_z_nominal = model.init_root_z.unwrap_or(0.755) as f32;
        let make_row = |root_x: f32, root_z: f32| -> Vec<f32> {
            let mut row = vec![0.0_f32; nq];
            row[0] = root_x;
            row[2] = root_z;
            row[3] = 1.0;
            for (j, &off) in model.offset.iter().enumerate() {
                row[7 + j] = off as f32;
            }
            row
        };
        let probe_q =
            Tensor::from_data(TensorData::new(make_row(0.0, root_z_nominal), [1, nq]), &d);
        let (p0, q0) = Kinematics::eval_chain(&probe_q, &spec.feet[0].chain);
        let mut foot_z_min = f32::INFINITY;
        for (offset, radius) in &spec.feet[0].endpoints {
            let pz = part(&(p0.clone() + rotate(&q0, offset)), 2, 1)
                .try_into_data()?
                .try_into_vec_as::<f32>()?[0]
                - *radius as f32;
            foot_z_min = foot_z_min.min(pz);
        }
        let z_ground = root_z_nominal - foot_z_min;

        let vx = 0.80_f32;
        let mut q_next_vec = Vec::with_capacity(3 * nq);
        q_next_vec.extend(make_row(vx * dt as f32, z_ground));
        q_next_vec.extend(make_row(vx * dt as f32, z_ground + 0.005));
        q_next_vec.extend(make_row(vx * dt as f32, z_ground + 0.005));

        let mut q_prev_vec = Vec::with_capacity(3 * nq);
        q_prev_vec.extend(make_row(0.0, z_ground));
        q_prev_vec.extend(make_row(0.0, z_ground + 0.005));
        q_prev_vec.extend(make_row(0.0, z_ground + 0.005 - 0.5 * dt as f32));

        let mut contact_vec = vec![0.0_f32; 3 * spec.num_capsules];
        for c in &mut contact_vec[0..spec.num_capsules] {
            *c = 1.0;
        }
        let in_contact =
            Tensor::from_data(TensorData::new(contact_vec, [3, spec.num_capsules]), &d);
        let mut readings = SceneData::default();
        readings.sensors.insert(
            "contact_feet".into(),
            SensorData::contact(ContactSensorData {
                forces: in_contact.clone() * 50.0,
                in_contact,
                current_air_time: Tensor::zeros([3, spec.num_capsules], &d),
                last_air_time: Tensor::zeros([3, spec.num_capsules], &d),
                current_contact_time: Tensor::zeros([3, spec.num_capsules], &d),
                last_contact_time: Tensor::zeros([3, spec.num_capsules], &d),
            }),
        );

        let q_prev = Tensor::from_data(TensorData::new(q_prev_vec, [3, nq]), &d);
        let q_leaf = Tensor::from_data(TensorData::new(q_next_vec, [3, nq]), &d)
            .inner()
            .autodiff()
            .require_grad();
        let v_zero = Tensor::zeros([3, nv], &d);
        let act_zero = Tensor::zeros([3, actions.action_dim()], &d);
        let ctrl_zero = Tensor::zeros([3, actions.num_actuators()], &d);
        let make_state = |qpos: Tensor<2>| EnvState {
            qpos,
            qvel: v_zero.clone(),
            warm: v_zero.clone(),
            previous: act_zero.clone(),
            prev_previous: act_zero.clone(),
            friction: Tensor::ones([3], &d),
            com: Tensor::zeros([3, 3], &d),
            bias: Tensor::zeros([3, nj], &d),
            terrain_tiles: vec![0; 3],
            steps: Tensor::zeros([3], &d),
        };
        let prev_state = make_state(q_prev);
        let next_state = make_state(q_leaf.clone());
        let view = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            dt,
            100,
            &prev_state,
            &next_state,
            &act_zero,
            &ctrl_zero,
            &actions,
            &commands,
            Some(&readings),
            None,
            Key::seed(11),
            &[],
            None,
            None,
            &kin,
        );
        let out = rewards.compute(&view, None, false)?;
        let vals = out
            .total
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let g_q = q_leaf
            .grad(&out.total.sum().backward())
            .ok_or_else(|| LabError::Invalid("missing feet_slide grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        let exp_w0 = (f64::from(vx) * f64::from(vx) * dt) as f32;
        assert!(
            (vals[0] - exp_w0).abs() < 1e-4,
            "w0 contact slide expected {exp_w0}, got {}",
            vals[0]
        );
        assert!(
            vals[1] < 1e-6 && vals[2] < 1e-6,
            "non-contact feet must not incur feet_slide penalty, got w1={}, w2={}",
            vals[1],
            vals[2]
        );

        let exp_gx_w0 = (2.0 * f64::from(vx)) as f32;
        assert!(
            (g_q[0] - exp_gx_w0).abs() < 1e-3,
            "w0 horizontal braking grad expected {exp_gx_w0}, got {}",
            g_q[0]
        );
        assert!(
            g_q[nq].abs() < 1e-6 && g_q[2 * nq].abs() < 1e-6,
            "non-contact feet must have 0 horizontal braking grad, got w1={}, w2={}",
            g_q[nq],
            g_q[2 * nq]
        );
        assert!(
            g_q[2].abs() < 1e-6 && g_q[nq + 2].abs() < 1e-6,
            "feet_slide gate must be detached (0 z-grad), got w0={}, w1={}",
            g_q[2],
            g_q[nq + 2]
        );
        Ok(())
    }

    #[test]
    fn sole_grid_cutoff_matches_shadow_line_splitting() -> LabResult<()> {
        let d = Device::flex();
        let make_grid = |f: &dyn Fn(usize, usize) -> f32| -> Vec<f32> {
            let mut v = Vec::with_capacity(15);
            for r in 0..5 {
                for c in 0..3 {
                    v.push(f(r, c));
                }
            }
            v
        };
        let mut data = Vec::with_capacity(6 * 15);
        data.extend(make_grid(&|_, _| 0.16));
        data.extend(make_grid(&|r, _| 0.02 * r as f32));
        data.extend(make_grid(&|r, _| if r == 4 { 0.0 } else { 0.16 }));
        data.extend(make_grid(&|r, _| if r >= 3 { 0.0 } else { 0.16 }));
        data.extend(make_grid(&|_, c| if c == 2 { 0.0 } else { 0.16 }));
        data.extend(make_grid(&|r, c| if r == 4 || c == 2 { 0.0 } else { 0.16 }));

        let z_grid = Tensor::<3>::from_data(TensorData::new(data, [6, 5, 3]), &d);
        let kappa = sole_grid_cutoff(z_grid, 0.03)
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let expected = [0.0_f32, 0.0, 0.2, 0.4, 1.0 / 3.0, 82.0 / 225.0];
        for (i, (&got, &exp)) in kappa.iter().zip(&expected).enumerate() {
            assert!(
                (got - exp).abs() < 1e-5,
                "case {i}: expected kappa {exp}, got {got}"
            );
        }
        Ok(())
    }

    #[test]
    fn foot_unsafe_edge_planar_foothold_ste_and_gate() -> LabResult<()> {
        crate::velocity::mdp::register_terms();
        let d = Device::flex();
        let model = Model::new()?;
        let dt = 0.02_f64;
        let nj = model.joints();
        let nq = model.qpos();
        let nv = model.qvel();
        let l_hip_idx = (0..nj)
            .find(|&j| model.joint_name(j) == "left_hip_pitch_joint")
            .ok_or_else(|| LabError::Invalid("missing left_hip_pitch_joint".into()))?;

        let terrain = TerrainSampler::from_generated(
            &GeneratedTerrain {
                geometry: TerrainGeometry::Boxes {
                    boxes: vec![TerrainBox {
                        pos: [-1.0, 0.0, 0.08],
                        half_extents: [1.0, 2.0, 0.08],
                    }],
                    half_extents_xy: [2.0, 2.0],
                    min_z: 0.0,
                    max_z: 0.16,
                    sampler_resolution: 0.02,
                },
                spawns: vec![[-1.0, 0.0, 0.16]],
            },
            &d,
        )?;

        let commands = CommandManager::new();
        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let scene =
            InteractiveScene::compile(&InteractiveSceneCfg::default(), &model, None, None, dt, &d)?;
        let extras = BTreeMap::new();
        let ctx = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            scene: &scene,
            terrain: Some(&terrain),
            commands: &commands,
            dt,
            extras: &extras,
            sensor_usage: None,
        };
        let params = FootUnsafeEdgeParams::default();
        let (edge_fn, edge_dt, _) = compile_reward_term(
            &ctx,
            FUNC_FOOT_UNSAFE_EDGE,
            &serde_json::to_value(&params).unwrap(),
        )?;
        let rewards = RewardManager::new(vec![CompiledRewardTerm {
            name: "foot_unsafe_edge".into(),
            weight: 1.0,
            scale_by_dt: edge_dt,
            func: edge_fn,
        }])?;

        let spec = compile_foot_bodies(&model, &d)
            .ok_or_else(|| LabError::Invalid("expected foot bodies".into()))?;
        let grid_steps = spec
            .sole_grid_step_raw
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let step_x = f64::from(grid_steps[0]);
        let kin = Kinematics::new(&model, &d)?;

        let make_row = |root_x: f32, root_z: f32| -> Vec<f32> {
            let mut row = vec![0.0_f32; nq];
            row[0] = root_x;
            row[2] = root_z;
            row[3] = 1.0;
            for (j, &off) in model.offset.iter().enumerate() {
                row[7 + j] = off as f32;
            }
            row
        };
        let root_z_nominal = model.init_root_z.unwrap_or(0.755) as f32;
        let probe_q =
            Tensor::from_data(TensorData::new(make_row(0.0, root_z_nominal), [1, nq]), &d);
        let (p_foot0, q_foot0) = Kinematics::eval_chain(&probe_q, &spec.feet[0].chain);
        let sole0 = (p_foot0 + rotate(&q_foot0, &spec.feet[0].sole_center))
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let sole_x_offset = f64::from(sole0[0]);
        let root_z_on_tread = root_z_nominal + 0.16;

        let x_w0 = (-0.60 - sole_x_offset) as f32;
        let x_w1 = (-2.5 * step_x - sole_x_offset) as f32;
        let x_w2 = (-1.5 * step_x - sole_x_offset) as f32;

        let mut q_next_vec = Vec::with_capacity(5 * nq);
        q_next_vec.extend(make_row(x_w0, root_z_on_tread));
        q_next_vec.extend(make_row(x_w1, root_z_on_tread));
        q_next_vec.extend(make_row(x_w2, root_z_on_tread));
        q_next_vec.extend(make_row(x_w2, root_z_on_tread + 0.15));
        q_next_vec.extend(make_row(x_w2, root_z_on_tread + 0.025));

        let mut q_prev_vec = q_next_vec.clone();
        q_prev_vec[4 * nq + 2] -= (0.50 * dt) as f32;

        let q_prev = Tensor::from_data(TensorData::new(q_prev_vec, [5, nq]), &d);
        let q_next_base = Tensor::from_data(TensorData::new(q_next_vec, [5, nq]), &d);
        let v_zero = Tensor::zeros([5, nv], &d);
        let act_zero = Tensor::zeros([5, actions.action_dim()], &d);
        let ctrl_zero = Tensor::zeros([5, actions.num_actuators()], &d);
        let empty_readings = SceneData::default();

        let make_state = |qpos: Tensor<2>| EnvState {
            qpos,
            qvel: v_zero.clone(),
            warm: v_zero.clone(),
            previous: act_zero.clone(),
            prev_previous: act_zero.clone(),
            friction: Tensor::ones([5], &d),
            com: Tensor::zeros([5, 3], &d),
            bias: Tensor::zeros([5, nj], &d),
            terrain_tiles: vec![0; 5],
            steps: Tensor::zeros([5], &d),
        };

        let q_leaf = q_next_base.inner().autodiff().require_grad();
        let prev_state = make_state(q_prev);
        let next_state = make_state(q_leaf.clone());
        let view = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            dt,
            100,
            &prev_state,
            &next_state,
            &act_zero,
            &ctrl_zero,
            &actions,
            &commands,
            Some(&empty_readings),
            Some(&terrain),
            Key::seed(7),
            &[],
            None,
            None,
            &kin,
        );
        let out = rewards.compute(&view, None, false)?;
        let vals = out
            .total
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let g_q = q_leaf
            .grad(&out.total.sum().backward())
            .ok_or_else(|| LabError::Invalid("missing foot_unsafe_edge grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        let exp_w2 = (2.0 * (0.2 / params.kappa_max) * dt) as f32;
        assert!(
            vals[0].abs() < 1e-6,
            "w0 safe tread must be 0, got {}",
            vals[0]
        );
        assert!(
            vals[1].abs() < 1e-6,
            "w1 pre-edge zero-cutoff must have 0 forward cost, got {}",
            vals[1]
        );
        assert!(
            (vals[2] - exp_w2).abs() < 1e-5,
            "w2 1-row overhang expected {exp_w2}, got {}",
            vals[2]
        );
        assert!(
            vals[3].abs() < 1e-6,
            "w3 high swing must be gated off, got {}",
            vals[3]
        );
        assert!(
            vals[4].abs() < 1e-6,
            "w4 rising liftoff must be gated off, got {}",
            vals[4]
        );

        let exp_gx_w1 = (2.0 * (0.2 / (2.0 * step_x)) / params.kappa_max * dt) as f32;
        let exp_gx_w2 = (2.0 * (0.4 / (2.0 * step_x)) / params.kappa_max * dt) as f32;
        assert!(
            g_q[0].abs() < 1e-6,
            "w0 safe tread must have 0 x-grad, got {}",
            g_q[0]
        );
        assert!(
            (g_q[nq] - exp_gx_w1).abs() < 1e-4,
            "w1 pre-edge STE x-grad expected {exp_gx_w1}, got {}",
            g_q[nq]
        );
        assert!(
            (g_q[2 * nq] - exp_gx_w2).abs() < 1e-4,
            "w2 overhang STE x-grad expected {exp_gx_w2}, got {}",
            g_q[2 * nq]
        );
        assert!(
            g_q[3 * nq].abs() < 1e-6,
            "w3 gated-off must have 0 x-grad, got {}",
            g_q[3 * nq]
        );
        assert!(
            g_q[4 * nq].abs() < 1e-6,
            "w4 liftoff must have 0 x-grad, got {}",
            g_q[4 * nq]
        );

        assert!(
            g_q[nq + 2].abs() < 1e-6 && g_q[2 * nq + 2].abs() < 1e-6,
            "sg[gate] must give exact 0 z-grad, got w1={}, w2={}",
            g_q[nq + 2],
            g_q[2 * nq + 2]
        );
        let g_l_hip_w2 = g_q[2 * nq + 7 + l_hip_idx];
        assert!(
            g_l_hip_w2 < -1e-4,
            "FK link grad to left_hip_pitch must be < 0 so -grad pulls foot back, got {g_l_hip_w2}"
        );

        for bad in [
            serde_json::json!({"step_threshold": 0.0}),
            serde_json::json!({"kappa_max": 1.5}),
            serde_json::json!({"descent_clearance": -0.01}),
            serde_json::json!({"sensor": "   "}),
        ] {
            assert!(
                compile_reward_term(&ctx, FUNC_FOOT_UNSAFE_EDGE, &bad).is_err(),
                "expected invalid params {bad} to fail validation"
            );
        }
        Ok(())
    }

    #[test]
    fn foot_unsafe_edge_saturated_overhang_preserves_ste_gradient() -> LabResult<()> {
        crate::velocity::mdp::register_terms();
        let d = Device::flex();
        let model = Model::new()?;
        let dt = 0.02_f64;
        let nj = model.joints();
        let nq = model.qpos();
        let nv = model.qvel();

        let terrain = TerrainSampler::from_generated(
            &GeneratedTerrain {
                geometry: TerrainGeometry::Boxes {
                    boxes: vec![TerrainBox {
                        pos: [-1.0, -1.0, 0.08],
                        half_extents: [1.0, 1.0, 0.08],
                    }],
                    half_extents_xy: [2.0, 2.0],
                    min_z: 0.0,
                    max_z: 0.16,
                    sampler_resolution: 0.02,
                },
                spawns: vec![[-1.0, -1.0, 0.16]],
            },
            &d,
        )?;

        let commands = CommandManager::new();
        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let scene =
            InteractiveScene::compile(&InteractiveSceneCfg::default(), &model, None, None, dt, &d)?;
        let extras = BTreeMap::new();
        let ctx = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            scene: &scene,
            terrain: Some(&terrain),
            commands: &commands,
            dt,
            extras: &extras,
            sensor_usage: None,
        };
        let params = FootUnsafeEdgeParams::default();
        let (edge_fn, edge_dt, _) = compile_reward_term(
            &ctx,
            FUNC_FOOT_UNSAFE_EDGE,
            &serde_json::to_value(&params).unwrap(),
        )?;
        let rewards = RewardManager::new(vec![CompiledRewardTerm {
            name: "foot_unsafe_edge".into(),
            weight: 1.0,
            scale_by_dt: edge_dt,
            func: edge_fn,
        }])?;

        let spec = compile_foot_bodies(&model, &d)
            .ok_or_else(|| LabError::Invalid("expected foot bodies".into()))?;
        let grid_steps = spec
            .sole_grid_step_raw
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let step_x = f64::from(grid_steps[0]);
        let step_y = f64::from(grid_steps[1]);
        let kin = Kinematics::new(&model, &d)?;

        let root_z_nominal = model.init_root_z.unwrap_or(0.755) as f32;
        let mut probe_row = vec![0.0_f32; nq];
        probe_row[2] = root_z_nominal;
        probe_row[3] = 1.0;
        for (j, &off) in model.offset.iter().enumerate() {
            probe_row[7 + j] = off as f32;
        }
        let probe_q = Tensor::from_data(TensorData::new(probe_row.clone(), [1, nq]), &d);
        let (p0, q0) = Kinematics::eval_chain(&probe_q, &spec.feet[0].chain);
        let sole0 = (p0 + rotate(&q0, &spec.feet[0].sole_center))
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        probe_row[0] = (-0.5 * step_x - f64::from(sole0[0])) as f32;
        probe_row[1] = (-0.5 * step_y - f64::from(sole0[1])) as f32;
        probe_row[2] = root_z_nominal + 0.16;

        let q_base = Tensor::from_data(TensorData::new(probe_row, [1, nq]), &d);
        let q_leaf = q_base.clone().inner().autodiff().require_grad();
        let v_zero = Tensor::zeros([1, nv], &d);
        let act_zero = Tensor::zeros([1, actions.action_dim()], &d);
        let ctrl_zero = Tensor::zeros([1, actions.num_actuators()], &d);
        let empty_readings = SceneData::default();
        let make_state = |qpos: Tensor<2>| EnvState {
            qpos,
            qvel: v_zero.clone(),
            warm: v_zero.clone(),
            previous: act_zero.clone(),
            prev_previous: act_zero.clone(),
            friction: Tensor::ones([1], &d),
            com: Tensor::zeros([1, 3], &d),
            bias: Tensor::zeros([1, nj], &d),
            terrain_tiles: vec![0],
            steps: Tensor::zeros([1], &d),
        };
        let prev_state = make_state(q_base.clone());
        let next_state = make_state(q_leaf.clone());
        let view = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            dt,
            100,
            &prev_state,
            &next_state,
            &act_zero,
            &ctrl_zero,
            &actions,
            &commands,
            Some(&empty_readings),
            Some(&terrain),
            Key::seed(9),
            &[],
            None,
            None,
            &kin,
        );
        let out = rewards.compute(&view, None, false)?;
        let val = out
            .total
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?[0];
        let g_q = q_leaf
            .grad(&out.total.sum().backward())
            .ok_or_else(|| LabError::Invalid("missing saturated foothold grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        let exp_val = (2.0 * dt) as f32;
        assert!(
            (val - exp_val).abs() < 1e-5,
            "saturated forward penalty must stay capped at {exp_val}, got {val}"
        );
        assert!(
            g_q[1].abs() < 1e-6,
            "saturated corner overhang (k_c=0.4133 > 0.4) must zero STE y-grad per SHADOW Eq. (4), got {}",
            g_q[1]
        );
        let tight_params = FootUnsafeEdgeParams {
            kappa_max: 0.3,
            ..FootUnsafeEdgeParams::default()
        };
        let (tight_fn, tight_dt, _) = compile_reward_term(
            &ctx,
            FUNC_FOOT_UNSAFE_EDGE,
            &serde_json::to_value(&tight_params).unwrap(),
        )?;
        let tight_rewards = RewardManager::new(vec![CompiledRewardTerm {
            name: "foot_unsafe_edge".into(),
            weight: 1.0,
            scale_by_dt: tight_dt,
            func: tight_fn,
        }])?;
        let q_leaf2 = q_base.clone().inner().autodiff().require_grad();
        let prev_state2 = make_state(q_base);
        let next_state2 = make_state(q_leaf2.clone());
        let view2 = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            dt,
            100,
            &prev_state2,
            &next_state2,
            &act_zero,
            &ctrl_zero,
            &actions,
            &commands,
            Some(&empty_readings),
            Some(&terrain),
            Key::seed(10),
            &[],
            None,
            None,
            &kin,
        );
        let out2 = tight_rewards.compute(&view2, None, false)?;
        let g_q2 = q_leaf2
            .grad(&out2.total.sum().backward())
            .ok_or_else(|| LabError::Invalid("missing tight saturated foothold grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        assert!(
            g_q2[0].abs() < 1e-6 && g_q2[1].abs() < 1e-6,
            "saturated overhang (k_c=0.4 > kappa_max=0.3) must zero STE grads per SHADOW Eq. (4), got gx={}, gy={}",
            g_q2[0],
            g_q2[1]
        );
        Ok(())
    }

    #[test]
    fn gait_step_over_yields_ahead_of_stair_edge() -> LabResult<()> {
        crate::velocity::mdp::register_terms();
        let d = Device::flex();
        let model = Model::new()?;
        let dt = 0.02_f64;
        let nj = model.joints();
        let nq = model.qpos();
        let nv = model.qvel();
        let l_hip_idx = (0..nj)
            .find(|&j| model.joint_name(j) == "left_hip_pitch_joint")
            .ok_or_else(|| LabError::Invalid("missing left_hip_pitch_joint".into()))?;

        let terrain = TerrainSampler::from_generated(
            &GeneratedTerrain {
                geometry: TerrainGeometry::Boxes {
                    boxes: vec![TerrainBox {
                        pos: [-1.0, 0.0, 0.08],
                        half_extents: [1.0, 2.0, 0.08],
                    }],
                    half_extents_xy: [2.0, 2.0],
                    min_z: 0.0,
                    max_z: 0.16,
                    sampler_resolution: 0.02,
                },
                spawns: vec![[-1.0, 0.0, 0.16]],
            },
            &d,
        )?;

        let mut commands = CommandManager::new();
        commands.insert(
            "base_velocity",
            Box::new(UniformVelocityCommand::new(
                VelocityCommandParams {
                    lin_vel_x: [0.0, 1.0],
                    lin_vel_y: [0.0, 0.0],
                    ang_vel_z: [0.0, 0.0],
                    resample_prob: 0.0,
                    standing_prob: 0.0,
                },
                &d,
            )?),
        );
        commands.insert(
            "gait_phase",
            Box::new(GaitPhaseCommand::new(
                GaitPhaseCommandParams {
                    frequency: 0.85,
                    stance_ratio: 0.55,
                    phase_offset: 0.5,
                    adaptive_step_length: Some(0.33),
                    min_frequency: 0.65,
                    max_frequency: 1.15,
                },
                dt,
                &d,
            )?),
        );
        commands.reset_all(3, &model, Mode::Eval, 1.0, Key::seed(3), &d)?;
        let vel_data = vec![0.55_f32, 0.0, 0.0, 0.55, 0.0, 0.0, 0.55, 0.0, 0.0];
        commands
            .get_mut::<UniformVelocityCommand>("base_velocity")?
            .set_commands(Tensor::from_data(TensorData::new(vel_data, [3, 3]), &d))?;

        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let scene =
            InteractiveScene::compile(&InteractiveSceneCfg::default(), &model, None, None, dt, &d)?;
        let extras = BTreeMap::new();
        let ctx = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            scene: &scene,
            terrain: Some(&terrain),
            commands: &commands,
            dt,
            extras: &extras,
            sensor_usage: None,
        };
        let (so_fn, so_dt, _) = compile_reward_term(
            &ctx,
            FUNC_GAIT_STEP_OVER,
            &serde_json::to_value(GaitStepOverParams::default()).unwrap(),
        )?;
        let rewards = RewardManager::new(vec![CompiledRewardTerm {
            name: "gait_step_over".into(),
            weight: 1.0,
            scale_by_dt: so_dt,
            func: so_fn,
        }])?;

        let spec = compile_foot_bodies(&model, &d)
            .ok_or_else(|| LabError::Invalid("expected foot bodies".into()))?;
        let step_x = f64::from(
            spec.sole_grid_step_raw
                .clone()
                .try_into_data()?
                .try_into_vec_as::<f32>()?[0],
        );
        let kin = Kinematics::new(&model, &d)?;
        let root_z_nominal = model.init_root_z.unwrap_or(0.755) as f32;
        let make_row = |root_x: f32, root_z: f32| -> Vec<f32> {
            let mut row = vec![0.0_f32; nq];
            row[0] = root_x;
            row[2] = root_z;
            row[3] = 1.0;
            for (j, &off) in model.offset.iter().enumerate() {
                row[7 + j] = off as f32;
            }
            row
        };
        let probe_q =
            Tensor::from_data(TensorData::new(make_row(0.0, root_z_nominal), [1, nq]), &d);
        let (p0, q0) = Kinematics::eval_chain(&probe_q, &spec.feet[0].chain);
        let sole_x_off = f64::from(
            (p0 + rotate(&q0, &spec.feet[0].sole_center))
                .try_into_data()?
                .try_into_vec_as::<f32>()?[0],
        );

        let mut q_vec = Vec::with_capacity(3 * nq);
        q_vec.extend(make_row((-0.60 - sole_x_off) as f32, root_z_nominal + 0.16));
        q_vec.extend(make_row(
            (-1.5 * step_x - sole_x_off) as f32,
            root_z_nominal + 0.16,
        ));
        q_vec.extend(make_row(
            (-0.5 * step_x - sole_x_off) as f32,
            root_z_nominal + 0.16,
        ));

        let q_base = Tensor::from_data(TensorData::new(q_vec, [3, nq]), &d);
        let q_leaf = q_base.clone().inner().autodiff().require_grad();
        let v_zero = Tensor::zeros([3, nv], &d);
        let act_zero = Tensor::zeros([3, actions.action_dim()], &d);
        let ctrl_zero = Tensor::zeros([3, actions.num_actuators()], &d);
        let empty_readings = SceneData::default();
        let make_state = |qpos: Tensor<2>| EnvState {
            qpos,
            qvel: v_zero.clone(),
            warm: v_zero.clone(),
            previous: act_zero.clone(),
            prev_previous: act_zero.clone(),
            friction: Tensor::ones([3], &d),
            com: Tensor::zeros([3, 3], &d),
            bias: Tensor::zeros([3, nj], &d),
            terrain_tiles: vec![0; 3],
            steps: Tensor::zeros([3], &d),
        };
        let prev_state = make_state(q_base);
        let next_state = make_state(q_leaf.clone());
        let view = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            dt,
            100,
            &prev_state,
            &next_state,
            &act_zero,
            &ctrl_zero,
            &actions,
            &commands,
            Some(&empty_readings),
            Some(&terrain),
            Key::seed(4),
            &[],
            None,
            None,
            &kin,
        );
        let out = rewards.compute(&view, None, false)?;
        let vals = out
            .total
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let g_q = q_leaf
            .grad(&out.total.sum().backward())
            .ok_or_else(|| LabError::Invalid("missing gated gait_step_over grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        assert!(
            vals[0] > 1e-4,
            "w0 open tread must stay penalized, got {}",
            vals[0]
        );
        assert!(
            (vals[1] - 0.5 * vals[0]).abs() < 1e-5,
            "w1 pre-edge (k_fwd=0.2) must scale to 0.5x of w0 ({}), got {}",
            0.5 * vals[0],
            vals[1]
        );
        assert!(
            vals[2].abs() < 1e-6,
            "w2 overhanging edge (k_fwd=0.4) must yield completely (0.0), got {}",
            vals[2]
        );
        let g_w0 = g_q[7 + l_hip_idx];
        let g_w1 = g_q[nq + 7 + l_hip_idx];
        let g_w2 = g_q[2 * nq + 7 + l_hip_idx];
        assert!(g_w0 > 1e-4, "w0 l_hip grad should be > 0, got {g_w0}");
        assert!(
            (g_w1 - 0.5 * g_w0).abs() < 1e-4,
            "w1 l_hip grad expected {} (0.5x w0), got {g_w1}",
            0.5 * g_w0
        );
        assert!(
            g_w2.abs() < 1e-6,
            "w2 overhanging edge must have 0 l_hip grad so it never fights foot_unsafe_edge, got {g_w2}"
        );
        Ok(())
    }

    #[test]
    fn track_heading_and_carrot_integration_clamping_and_bptt_gradients() -> LabResult<()> {
        crate::velocity::mdp::register_terms();
        let d = Device::flex();
        let model = Model::new()?;
        let dt = 0.02_f64;
        let nj = model.joints();
        let nq = model.qpos();
        let nv = model.qvel();

        let mut vel_cmd = UniformVelocityCommand::new(
            VelocityCommandParams {
                lin_vel_x: [0.0, 1.0],
                lin_vel_y: [-0.3, 0.3],
                ang_vel_z: [-1.0, 1.0],
                resample_prob: 0.0,
                standing_prob: 0.0,
            },
            &d,
        )?;
        vel_cmd.set_commands(Tensor::from_data(
            TensorData::new(
                vec![
                    0.6_f32, 0.0, 0.0, // w0
                    0.6, 0.0, 0.0, // w1
                    0.8, 0.0, 0.0, // w2
                    0.0, 0.0, 0.5, // w3
                ],
                [4, 3],
            ),
            &d,
        ))?;

        let make_pose = |x: f32, y: f32, yaw_rad: f32| -> Vec<f32> {
            let mut row = vec![0.0_f32; nq];
            row[0] = x;
            row[1] = y;
            row[2] = 0.75;
            row[3] = (0.5 * yaw_rad).cos();
            row[6] = (0.5 * yaw_rad).sin();
            row
        };
        let mut q_init = Vec::with_capacity(4 * nq);
        for _ in 0..4 {
            q_init.extend(make_pose(0.0, 0.0, 0.0));
        }
        let q_init_t = Tensor::from_data(TensorData::new(q_init, [4, nq]), &d);
        vel_cmd.sync_reference(&q_init_t, None)?;

        let done_none: Tensor<1, Bool> =
            Tensor::from_data(TensorData::new(vec![false; 4], [4]), &d);
        let empty_peers = BTreeMap::new();
        for step in 1..=100 {
            let t = (step as f32) * (dt as f32);
            let mut q_step = Vec::with_capacity(4 * nq);
            q_step.extend(make_pose(0.6 * t, 0.0, 0.0));
            q_step.extend(make_pose(0.0, 0.6 * t, std::f32::consts::FRAC_PI_2));
            q_step.extend(make_pose(0.0, 0.0, 0.0));
            q_step.extend(make_pose(0.0, 0.0, 0.5 * t));
            let q_step_t = Tensor::from_data(TensorData::new(q_step, [4, nq]), &d);
            vel_cmd.step_with_state(
                &done_none,
                Mode::Train,
                1.0,
                Key::seed(step as u64),
                &d,
                &empty_peers,
                &q_step_t,
                dt,
            )?;
        }

        let ref_xy = vel_cmd
            .ref_xy()
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        assert!(
            (ref_xy[0] - 1.2).abs() < 1e-3 && ref_xy[1].abs() < 1e-4,
            "w0 carrot should track (1.2, 0.0), got ({}, {})",
            ref_xy[0],
            ref_xy[1]
        );
        assert!(
            (ref_xy[2] - 0.80).abs() < 1e-3 && ref_xy[3].abs() < 1e-4,
            "w1 sideways escape carrot must clamp x to +0.80 and keep y=0.0 (not follow robot to y=1.2!), got ({}, {})",
            ref_xy[2],
            ref_xy[3]
        );
        assert!(
            (ref_xy[4] - 0.80).abs() < 1e-3 && ref_xy[5].abs() < 1e-4,
            "w2 stalled carrot must clamp forward lead to +0.80 m (not 1.60 m), got ({}, {})",
            ref_xy[4],
            ref_xy[5]
        );

        let mut commands = CommandManager::new();
        commands.insert("base_velocity", Box::new(vel_cmd));
        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let scene =
            InteractiveScene::compile(&InteractiveSceneCfg::default(), &model, None, None, dt, &d)?;
        let extras = BTreeMap::new();
        let ctx = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            scene: &scene,
            terrain: None,
            commands: &commands,
            dt,
            extras: &extras,
            sensor_usage: None,
        };
        let (hdg_fn, hdg_dt, _) =
            compile_reward_term(&ctx, FUNC_TRACK_HEADING, &serde_json::json!({}))?;
        let (crt_fn, crt_dt, _) = compile_reward_term(
            &ctx,
            FUNC_TRACK_CARROT,
            &serde_json::to_value(TrackCarrotParams::default()).unwrap(),
        )?;
        let rewards = RewardManager::new(vec![
            CompiledRewardTerm {
                name: "track_heading".into(),
                weight: -1.5,
                scale_by_dt: hdg_dt,
                func: hdg_fn,
            },
            CompiledRewardTerm {
                name: "track_carrot".into(),
                weight: -1.5,
                scale_by_dt: crt_dt,
                func: crt_fn,
            },
        ])?;

        let t101 = 101.0 * (dt as f32);
        let mut q_next = Vec::with_capacity(4 * nq);
        q_next.extend(make_pose(0.6 * t101, 0.0, 0.0));
        q_next.extend(make_pose(0.0, 1.2, std::f32::consts::FRAC_PI_2));
        q_next.extend(make_pose(0.0, 0.0, 0.0));
        q_next.extend(make_pose(0.0, 0.0, 0.5 * t101));
        let q_base = Tensor::from_data(TensorData::new(q_next.clone(), [4, nq]), &d);
        let q_leaf = q_base.clone().inner().autodiff().require_grad();
        let v_zero = Tensor::zeros([4, nv], &d);
        let act_zero = Tensor::zeros([4, actions.action_dim()], &d);
        let ctrl_zero = Tensor::zeros([4, actions.num_actuators()], &d);
        let kin = Kinematics::new(&model, &d)?;
        let make_state = |qpos: Tensor<2>| EnvState {
            qpos,
            qvel: v_zero.clone(),
            warm: v_zero.clone(),
            previous: act_zero.clone(),
            prev_previous: act_zero.clone(),
            friction: Tensor::ones([4], &d),
            com: Tensor::zeros([4, 3], &d),
            bias: Tensor::zeros([4, nj], &d),
            terrain_tiles: vec![0; 4],
            steps: Tensor::zeros([4], &d),
        };
        let prev_state = make_state(q_base.clone());
        let next_state = make_state(q_leaf.clone());
        let view = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            dt,
            101,
            &prev_state,
            &next_state,
            &act_zero,
            &ctrl_zero,
            &actions,
            &commands,
            None,
            None,
            Key::seed(21),
            &[],
            None,
            None,
            &kin,
        );
        let out = rewards.compute(&view, None, false)?;
        let vals = out
            .total
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let g_q = q_leaf
            .grad(&out.total.sum().backward())
            .ok_or_else(|| LabError::Invalid("missing heading/carrot grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        assert!(
            vals[0].abs() < 1e-5,
            "w0 aligned must be ~0, got {}",
            vals[0]
        );
        assert!(
            vals[3].abs() < 1e-5,
            "w3 matched turn must be ~0, got {}",
            vals[3]
        );
        assert!(
            vals[1] < -0.09,
            "w1 90-deg sideways escape must incur strong penalty, got {}",
            vals[1]
        );
        assert!(
            g_q[nq] > 1e-3 && g_q[nq + 1] < -1e-2 && g_q[nq + 6] < -1e-3,
            "w1 grad must push +x ({}), -y ({}), -qz ({})",
            g_q[nq],
            g_q[nq + 1],
            g_q[nq + 6]
        );
        let eps = 1e-3_f32;
        for &coord in &[0usize, 1, 6] {
            let mut qp = q_next.clone();
            let mut qm = q_next.clone();
            qp[nq + coord] += eps;
            qm[nq + coord] -= eps;
            let eval_at = |qv: Vec<f32>| -> LabResult<f32> {
                let st = make_state(Tensor::from_data(TensorData::new(qv, [4, nq]), &d));
                let vw = EnvView::new(
                    &model,
                    &d,
                    Mode::Eval,
                    dt,
                    101,
                    &prev_state,
                    &st,
                    &act_zero,
                    &ctrl_zero,
                    &actions,
                    &commands,
                    None,
                    None,
                    Key::seed(21),
                    &[],
                    None,
                    None,
                    &kin,
                );
                Ok(rewards
                    .compute(&vw, None, false)?
                    .total
                    .try_into_data()?
                    .try_into_vec_as::<f32>()?[1])
            };
            let fd = (eval_at(qp)? - eval_at(qm)?) / (2.0 * eps);
            let ad = g_q[nq + coord];
            assert!(
                (ad - fd).abs() < 5e-4,
                "w1 coord {coord} autodiff {ad} != FD {fd}"
            );
        }
        Ok(())
    }

    #[test]
    fn gait_phase_clearance_lookahead_lifts_early_and_fades_before_landing() -> LabResult<()> {
        crate::velocity::mdp::register_terms();
        let d = Device::flex();
        let model = Model::new()?;
        let dt = 0.02_f64;
        let nj = model.joints();
        let nq = model.qpos();
        let nv = model.qvel();

        let terrain = TerrainSampler::from_generated(
            &GeneratedTerrain {
                geometry: TerrainGeometry::Boxes {
                    boxes: vec![
                        TerrainBox {
                            pos: [-1.0, 0.0, -0.10],
                            half_extents: [1.0, 1.5, 0.10],
                        },
                        TerrainBox {
                            pos: [0.13, 0.0, 0.09],
                            half_extents: [0.13, 1.5, 0.09],
                        },
                        TerrainBox {
                            pos: [0.39, 0.0, 0.18],
                            half_extents: [0.13, 1.5, 0.18],
                        },
                        TerrainBox {
                            pos: [1.26, 0.0, 0.27],
                            half_extents: [0.74, 1.5, 0.27],
                        },
                    ],
                    half_extents_xy: [2.0, 1.5],
                    min_z: 0.0,
                    max_z: 0.54,
                    sampler_resolution: 0.02,
                },
                spawns: vec![[-0.5, 0.0, 0.0]],
            },
            &d,
        )?;

        let mut vel_cmd = UniformVelocityCommand::new(
            VelocityCommandParams {
                lin_vel_x: [0.0, 1.0],
                lin_vel_y: [0.0, 0.0],
                ang_vel_z: [0.0, 0.0],
                resample_prob: 0.0,
                standing_prob: 0.0,
            },
            &d,
        )?;
        vel_cmd.set_commands(Tensor::from_data(
            TensorData::new(vec![0.65_f32, 0.0, 0.0, 0.65, 0.0, 0.0], [2, 3]),
            &d,
        ))?;

        let gait_base = GaitPhaseCommand::new(
            GaitPhaseCommandParams {
                frequency: 0.95,
                stance_ratio: 0.55,
                phase_offset: 0.5,
                adaptive_step_length: None,
                min_frequency: 0.65,
                max_frequency: 1.15,
            },
            dt,
            &d,
        )?;
        let phase_snap: CommandSnapshot = Box::new(
            Tensor::<1>::from_data(TensorData::new(vec![0.7525_f32, 0.9640], [2]), &d).inner(),
        );
        let gait_cmd = gait_base.clone_with_snapshot(&phase_snap)?;

        let mut commands = CommandManager::new();
        commands.insert("base_velocity", Box::new(vel_cmd));
        commands.insert("gait_phase", gait_cmd);
        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let scene =
            InteractiveScene::compile(&InteractiveSceneCfg::default(), &model, None, None, dt, &d)?;
        let extras = BTreeMap::new();
        let ctx = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            scene: &scene,
            terrain: Some(&terrain),
            commands: &commands,
            dt,
            extras: &extras,
            sensor_usage: None,
        };
        let (clr_fn, clr_dt, _) = compile_reward_term(
            &ctx,
            FUNC_GAIT_PHASE_CLEARANCE,
            &serde_json::to_value(GaitPhaseClearanceParams {
                flat_height: 0.06,
                stair_height: 0.11,
                terrain_probe_radius: 0.24,
                lower_margin: 0.01,
                upper_margin: 0.03,
                stance_weight: 0.0,
                upper_weight: 0.5,
                command_name: None,
                velocity_command_name: None,
            })
            .unwrap(),
        )?;
        let rewards = RewardManager::new(vec![CompiledRewardTerm {
            name: "gait_phase_clearance".into(),
            weight: -40.0,
            scale_by_dt: clr_dt,
            func: clr_fn,
        }])?;

        let spec = compile_foot_bodies(&model, &d)
            .ok_or_else(|| LabError::Invalid("expected foot bodies".into()))?;
        let root_z_nom = model.init_root_z.unwrap_or(0.755) as f32;
        let make_row = |rx: f32, rz: f32| -> Vec<f32> {
            let mut row = vec![0.0_f32; nq];
            row[0] = rx;
            row[2] = rz;
            row[3] = 1.0;
            for (j, &off) in model.offset.iter().enumerate() {
                row[7 + j] = off as f32;
            }
            row
        };
        let probe_q = Tensor::from_data(TensorData::new(make_row(0.0, root_z_nom), [1, nq]), &d);
        let (p0, q0) = Kinematics::eval_chain(&probe_q, &spec.feet[0].chain);
        let sole0 = (p0 + rotate(&q0, &spec.feet[0].sole_center))
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let sx_off = sole0[0];

        let mut q_next = Vec::with_capacity(2 * nq);
        q_next.extend(make_row(0.10 - sx_off, root_z_nom + 0.28));
        q_next.extend(make_row(0.42 - sx_off, root_z_nom + 0.387));
        let mut q_prev = q_next.clone();
        q_prev[0] -= (1.50 * dt) as f32;
        q_prev[nq] -= (1.00 * dt) as f32;

        let q_prev_t = Tensor::from_data(TensorData::new(q_prev, [2, nq]), &d);
        let q_leaf = Tensor::from_data(TensorData::new(q_next, [2, nq]), &d)
            .inner()
            .autodiff()
            .require_grad();
        let v_zero = Tensor::zeros([2, nv], &d);
        let act_zero = Tensor::zeros([2, actions.action_dim()], &d);
        let ctrl_zero = Tensor::zeros([2, actions.num_actuators()], &d);
        let kin = Kinematics::new(&model, &d)?;
        let make_state = |qpos: Tensor<2>| EnvState {
            qpos,
            qvel: v_zero.clone(),
            warm: v_zero.clone(),
            previous: act_zero.clone(),
            prev_previous: act_zero.clone(),
            friction: Tensor::ones([2], &d),
            com: Tensor::zeros([2, 3], &d),
            bias: Tensor::zeros([2, nj], &d),
            terrain_tiles: vec![0; 2],
            steps: Tensor::zeros([2], &d),
        };
        let prev_state = make_state(q_prev_t);
        let next_state = make_state(q_leaf.clone());
        let view = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            dt,
            100,
            &prev_state,
            &next_state,
            &act_zero,
            &ctrl_zero,
            &actions,
            &commands,
            None,
            Some(&terrain),
            Key::seed(22),
            &[],
            None,
            None,
            &kin,
        );
        let out = rewards.compute(&view, None, false)?;
        let vals = out
            .total
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let g_q = q_leaf
            .grad(&out.total.sum().backward())
            .ok_or_else(|| LabError::Invalid("missing clearance lookahead grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        assert!(
            vals[0] < -1e-2 && g_q[2] > 0.1 && g_q[0].abs() < 1e-6,
            "w0 mid-swing before Step 2 must lift +Z with zero -X push: val={}, gx={}, gz={}",
            vals[0],
            g_q[0],
            g_q[2]
        );
        assert!(
            vals[1].abs() < 1e-5 && g_q[nq + 2].abs() < 1e-5,
            "w1 late landing on Step 2 must ignore Step 3 (fade=0): val={}, gz={}",
            vals[1],
            g_q[nq + 2]
        );
        Ok(())
    }
}
