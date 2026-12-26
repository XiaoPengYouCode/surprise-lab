//! Shared strongly-typed locomotion environment configuration schema
//! ([`LocomotionVelocityEnvCfg`]).

use serde::{Deserialize, Serialize};
use surprise_lab::envs::manager_based_rl_env_cfg::{
    CommandManagerCfg, CommandTermCfg, EventManagerCfg, JointMask, ManagerBasedRlEnvCfg,
    ObservationManagerCfg, RewardManagerCfg, RewardTermCfg, SimCfg, TerminationManagerCfg,
    TerminationTermCfg, WeightedTerm,
};
use surprise_lab::envs::mdp;
use surprise_lab::envs::mdp::commands::{
    GaitPhaseCommandParams, JumpCommandParams, VelocityCommandParams,
};
use surprise_lab::envs::mdp::rewards::{
    BaseHeightTargetParams, FeetAirTimeParams, JumpApexHeightParams, TorsoClearanceParams,
    TrackVelParams, UndesiredContactsParams,
};
use surprise_lab::envs::mdp::terminations::IllegalContactParams;
use surprise_lab::managers::action_cfg::ActionManagerCfg;
use surprise_lab::managers::curriculum_cfg::CurriculumManagerCfg;
use surprise_lab::managers::metrics_cfg::MetricsManagerCfg;
use surprise_lab::scene::InteractiveSceneCfg;
use surprise_lab::sensors::SensorManagerCfg;
use surprise_lab::terrains::TerrainCfg;

/// Strongly-typed command manager configuration for locomotion tasks.
///
/// Converts into [`CommandManagerCfg`], emitting [`mdp::commands::null`] (`"null"`) when all
/// command slots and `extra` are empty.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LocomotionCommandsCfg {
    pub base_velocity: Option<VelocityCommandParams>,
    pub jump: Option<JumpCommandParams>,
    #[serde(default)]
    pub gait_phase: Option<GaitPhaseCommandParams>,
    #[serde(default)]
    pub extra: Vec<CommandTermCfg>,
}

impl LocomotionCommandsCfg {
    /// Converts typed locomotion command fields into a [`CommandManagerCfg`].
    #[must_use]
    pub fn into_command_manager_cfg(self) -> CommandManagerCfg {
        let mut terms = Vec::new();
        if let Some(params) = self.base_velocity {
            terms.push(mdp::commands::velocity_2d("base_velocity", params));
        }
        if let Some(params) = self.jump {
            terms.push(mdp::commands::jump("jump", params));
        }
        if let Some(params) = self.gait_phase {
            terms.push(mdp::commands::gait_phase("gait_phase", params));
        }
        terms.extend(self.extra);
        if terms.is_empty() {
            terms.push(mdp::commands::null("null"));
        }
        CommandManagerCfg { terms }
    }
}

impl From<LocomotionCommandsCfg> for CommandManagerCfg {
    fn from(cfg: LocomotionCommandsCfg) -> Self {
        cfg.into_command_manager_cfg()
    }
}

/// Strongly-typed reward manager configuration for locomotion tasks.
///
/// Setting any `Option<...>` field to `None` disables that reward term. Additional custom or
/// plugin reward terms can be appended via [`Self::extra`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LocomotionRewardsCfg {
    pub track_lin_vel_xy: Option<WeightedTerm<TrackVelParams>>,
    pub track_ang_vel_z: Option<WeightedTerm<TrackVelParams>>,
    pub base_height: Option<WeightedTerm<BaseHeightTargetParams>>,
    pub flat_orientation: Option<f64>,
    pub lin_vel_z: Option<f64>,
    pub ang_vel_xy: Option<f64>,
    pub joint_posture: Option<WeightedTerm<JointMask>>,
    pub action_smoothness: Option<f64>,
    pub action_l2: Option<f64>,
    pub torque_l2: Option<f64>,
    pub joint_acc_l2: Option<f64>,
    pub joint_limit: Option<f64>,
    pub alive: Option<f64>,
    pub torso_clearance: Option<WeightedTerm<TorsoClearanceParams>>,
    pub jump_apex_height: Option<WeightedTerm<JumpApexHeightParams>>,
    pub feet_air_time: Option<WeightedTerm<FeetAirTimeParams>>,
    pub undesired_contacts: Option<WeightedTerm<UndesiredContactsParams>>,
    #[serde(default)]
    pub extra: Vec<RewardTermCfg>,
}

impl LocomotionRewardsCfg {
    /// Converts typed locomotion reward fields into a deterministic [`RewardManagerCfg`].
    #[must_use]
    pub fn into_reward_manager_cfg(self) -> RewardManagerCfg {
        let mut terms = Vec::new();
        if let Some(term) = self.track_lin_vel_xy {
            terms.push(mdp::rewards::track_lin_vel_xy(
                "track_lin_vel_xy",
                term.weight,
                term.params.std,
                term.params.command_name,
            ));
        }
        if let Some(term) = self.track_ang_vel_z {
            terms.push(mdp::rewards::track_ang_vel_z(
                "track_ang_vel_z",
                term.weight,
                term.params.std,
                term.params.command_name,
            ));
        }
        if let Some(term) = self.base_height {
            terms.push(mdp::rewards::base_height_target(
                "base_height",
                term.weight,
                term.params.target_z,
                term.params.std,
            ));
        }
        if let Some(weight) = self.flat_orientation {
            terms.push(mdp::rewards::flat_orientation_l2(
                "flat_orientation",
                weight,
            ));
        }
        if let Some(weight) = self.lin_vel_z {
            terms.push(mdp::rewards::lin_vel_z_l2("lin_vel_z", weight));
        }
        if let Some(weight) = self.ang_vel_xy {
            terms.push(mdp::rewards::ang_vel_xy_l2("ang_vel_xy", weight));
        }
        if let Some(term) = self.joint_posture {
            terms.push(mdp::rewards::joint_pos_default_l2(
                "joint_posture",
                term.weight,
                term.params,
            ));
        }
        if let Some(weight) = self.action_smoothness {
            terms.push(mdp::rewards::action_smoothness_l2(
                "action_smoothness",
                weight,
            ));
        }
        if let Some(weight) = self.action_l2 {
            terms.push(mdp::rewards::action_l2("action_l2", weight));
        }
        if let Some(weight) = self.torque_l2 {
            terms.push(mdp::rewards::torque_l2("torque_l2", weight));
        }
        if let Some(weight) = self.joint_acc_l2 {
            terms.push(mdp::rewards::joint_acc_l2("joint_acc_l2", weight));
        }
        if let Some(weight) = self.joint_limit {
            terms.push(mdp::rewards::joint_pos_limits("joint_limit", weight));
        }
        if let Some(weight) = self.alive {
            terms.push(mdp::rewards::alive_bonus("alive", weight));
        }
        if let Some(term) = self.torso_clearance {
            terms.push(mdp::rewards::torso_clearance_penalty(
                "torso_clearance",
                term.weight,
                term.params.margin,
                term.params.linear,
                term.params.quadratic,
            ));
        }
        if let Some(term) = self.jump_apex_height {
            if term.params.std.is_some() {
                terms.push(RewardTermCfg::new(
                    "jump_apex_height",
                    term.weight,
                    mdp::rewards::FUNC_JUMP_APEX_HEIGHT,
                    serde_json::json!({
                        "broad_std": term.params.broad_std,
                        "sharp_std": term.params.sharp_std,
                        "std": term.params.std,
                        "command_name": term.params.command_name,
                    }),
                ));
            } else {
                terms.push(mdp::rewards::jump_apex_height(
                    "jump_apex_height",
                    term.weight,
                    term.params.broad_std.unwrap_or(0.28),
                    term.params.sharp_std.unwrap_or(0.09),
                    term.params.command_name,
                ));
            }
        }
        if let Some(term) = self.feet_air_time {
            terms.push(mdp::rewards::feet_air_time(
                "feet_air_time",
                term.weight,
                term.params.threshold,
                term.params.sensor,
            ));
        }
        if let Some(term) = self.undesired_contacts {
            terms.push(mdp::rewards::undesired_contacts(
                "undesired_contacts",
                term.weight,
                term.params.force_threshold,
                term.params.sensor,
            ));
        }
        terms.extend(self.extra);
        RewardManagerCfg { terms }
    }
}

impl From<LocomotionRewardsCfg> for RewardManagerCfg {
    fn from(cfg: LocomotionRewardsCfg) -> Self {
        cfg.into_reward_manager_cfg()
    }
}

/// Strongly-typed termination manager configuration for locomotion tasks.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LocomotionTerminationsCfg {
    pub base_height_below_ratio: Option<f64>,
    pub base_tilt: Option<f64>,
    #[serde(default)]
    pub torso_tilt: Option<f64>,
    pub non_finite: bool,
    pub time_out: Option<u32>,
    pub torso_clearance: Option<f64>,
    pub illegal_contact: Option<IllegalContactParams>,
    #[serde(default)]
    pub extra: Vec<TerminationTermCfg>,
}

impl LocomotionTerminationsCfg {
    /// Converts typed locomotion termination fields into a [`TerminationManagerCfg`].
    #[must_use]
    pub fn into_termination_manager_cfg(self) -> TerminationManagerCfg {
        let mut terms = Vec::new();
        if let Some(ratio) = self.base_height_below_ratio {
            terms.push(mdp::terminations::base_height_below_ratio(
                "base_height_below",
                ratio,
            ));
        }
        if let Some(max_cos_drop) = self.base_tilt {
            terms.push(mdp::terminations::base_tilt_exceeds(
                "base_tilt",
                max_cos_drop,
            ));
        }
        if let Some(max_cos_drop) = self.torso_tilt {
            terms.push(mdp::terminations::torso_tilt_exceeds(
                "torso_tilt",
                max_cos_drop,
            ));
        }
        if self.non_finite {
            terms.push(mdp::terminations::non_finite_state("non_finite"));
        }
        if let Some(steps) = self.time_out {
            terms.push(mdp::terminations::time_out("time_out", Some(steps)));
        }
        if let Some(min_clearance) = self.torso_clearance {
            terms.push(mdp::terminations::torso_clearance(
                "torso_clearance",
                min_clearance,
            ));
        }
        if let Some(params) = self.illegal_contact {
            terms.push(mdp::terminations::illegal_contact(
                "illegal_contact",
                params.force_threshold,
                params.sensor,
            ));
        }
        terms.extend(self.extra);
        TerminationManagerCfg { terms }
    }
}

impl From<LocomotionTerminationsCfg> for TerminationManagerCfg {
    fn from(cfg: LocomotionTerminationsCfg) -> Self {
        cfg.into_termination_manager_cfg()
    }
}

/// Strongly-typed Isaac Lab-aligned locomotion environment configuration.
///
/// Mirrors upstream `LocomotionVelocityRoughEnvCfg` / `velocity_env_cfg.py` so every built-in
/// locomotion preset and downstream task override can mutate typed command, reward, and
/// termination fields directly before lowering to [`ManagerBasedRlEnvCfg`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LocomotionVelocityEnvCfg {
    pub task_id: String,
    pub sim: SimCfg,
    #[serde(default)]
    pub scene: InteractiveSceneCfg,
    pub terrain: TerrainCfg,
    pub actions: ActionManagerCfg,
    pub sensors: SensorManagerCfg,
    pub commands: LocomotionCommandsCfg,
    pub observations: ObservationManagerCfg,
    pub events: EventManagerCfg,
    pub rewards: LocomotionRewardsCfg,
    pub terminations: LocomotionTerminationsCfg,
    pub curriculum: CurriculumManagerCfg,
    pub metrics: MetricsManagerCfg,
}

impl LocomotionVelocityEnvCfg {
    /// Lowers this strongly-typed locomotion config into a declarative [`ManagerBasedRlEnvCfg`].
    #[must_use]
    pub fn into_env_cfg(self) -> ManagerBasedRlEnvCfg {
        ManagerBasedRlEnvCfg {
            task_id: self.task_id,
            sim: self.sim,
            scene: self.scene,
            terrain: self.terrain,
            actions: self.actions,
            sensors: self.sensors,
            observations: self.observations,
            commands: self.commands.into_command_manager_cfg(),
            events: self.events,
            rewards: self.rewards.into_reward_manager_cfg(),
            terminations: self.terminations.into_termination_manager_cfg(),
            curriculum: self.curriculum,
            metrics: self.metrics,
        }
    }

    /// Lowers into a clean evaluation / playback [`ManagerBasedRlEnvCfg`] (`play = true`),
    /// stripping interval push events and observation noise.
    #[must_use]
    pub fn into_play(self) -> ManagerBasedRlEnvCfg {
        self.into_env_cfg().into_play()
    }
}

impl From<LocomotionVelocityEnvCfg> for ManagerBasedRlEnvCfg {
    fn from(cfg: LocomotionVelocityEnvCfg) -> Self {
        cfg.into_env_cfg()
    }
}
