//! `Surprise-Velocity-RP1-Rough-v0`: zero-mocap rough-terrain 2D velocity locomotion for
//! RoboParty RP1 with LAFAN1-fitted differentiable human gait prior, alternating 2-foot phase
//! contact/clearance, anti-phase arm swing, pelvis/torso stabilization, and 5-frame history.

use crate::registry;
use crate::velocity::cfg::{
    LocomotionCommandsCfg, LocomotionRewardsCfg, LocomotionTerminationsCfg,
    LocomotionVelocityEnvCfg, humanoid_critic_terms, humanoid_policy_terms, humanoid_push_events,
    locomotion_runner_cfg, policy_critic_obs,
};
use crate::velocity::driver::VelocityDriver;
use crate::velocity::mdp as vel_mdp;
use crate::velocity::mdp::commands::GaitPhaseCommandParams;
use crate::velocity::mdp::rewards::{
    ArmSwingCouplingParams, BaseHeightAboveSupportParams, FootImpactVelParams,
    GaitPhaseClearanceParams, GaitPhaseContactParams, HumanGaitRefParams, IdlePenaltyParams,
};
use std::sync::Arc;
use surprise_lab::envs::manager_based_rl_env_cfg::{JointMask, SimCfg, WeightedTerm};
use surprise_lab::envs::mdp;
use surprise_lab::envs::mdp::commands::VelocityCommandParams;
use surprise_lab::envs::mdp::rewards::{TrackVelParams, UndesiredContactsParams};
use surprise_lab::managers::action_cfg::ActionManagerCfg;
use surprise_lab::managers::curriculum_cfg::CurriculumManagerCfg;
use surprise_lab::managers::metrics_cfg::MetricsManagerCfg;
use surprise_lab::scene::{InteractiveSceneCfg, SceneEntityCfg};
use surprise_lab::sensors::RayCasterCfg;
use surprise_lab::terrains::TerrainCfg;
use surprise_rl::config::{ArchCfg, CriticCfg, RunnerCfg};
use surprise_rl::{LeafOptim, LrScheduleCfg};

pub const TASK_ID: &str = "Surprise-Velocity-RP1-Rough-v0";

#[must_use]
pub fn env_cfg() -> LocomotionVelocityEnvCfg {
    let sim = SimCfg::default();
    let mut policy_terms = humanoid_policy_terms();
    policy_terms.push(vel_mdp::observations::gait_phase("gait_phase", None, None));

    let mut critic_terms = humanoid_critic_terms();
    critic_terms.extend([
        vel_mdp::observations::gait_phase("gait_phase", None, None),
        mdp::observations::height_scan("height_scan", 0.77, Some("height_scan".into())),
    ]);

    LocomotionVelocityEnvCfg {
        task_id: TASK_ID.into(),
        sim,
        scene: InteractiveSceneCfg::standard_locomotion()
            .with_terrain(TerrainCfg::rough_locomotion())
            .with_illegal_contact(1.0)
            .with_ray_caster(
                "height_scan",
                RayCasterCfg::height_scan_grid([1.2, 0.8], 0.2),
            ),
        actions: ActionManagerCfg::model_default(),
        commands: LocomotionCommandsCfg {
            base_velocity: Some(VelocityCommandParams {
                lin_vel_x: [-0.6, 1.2],
                lin_vel_y: [-0.4, 0.4],
                ang_vel_z: [-1.0, 1.0],
                resample_prob: 0.004,
                standing_prob: 0.18,
            }),
            gait_phase: Some(GaitPhaseCommandParams {
                frequency: 0.85,
                stance_ratio: 0.56,
                phase_offset: 0.5,
                adaptive_step_length: Some(0.38),
                min_frequency: 0.72,
                max_frequency: 1.25,
            }),
            ..Default::default()
        },
        observations: policy_critic_obs(policy_terms, 5, critic_terms),
        events: humanoid_push_events(),
        rewards: LocomotionRewardsCfg {
            track_lin_vel_xy: Some(WeightedTerm::new(
                4.5,
                TrackVelParams {
                    std: 0.28,
                    command_name: None,
                },
            )),
            track_ang_vel_z: Some(WeightedTerm::new(
                3.2,
                TrackVelParams {
                    std: 0.30,
                    command_name: None,
                },
            )),
            flat_orientation: Some(-10.0),
            lin_vel_z: Some(-1.4),
            ang_vel_xy: Some(-0.30),
            action_smoothness: Some(-0.50),
            torque_l2: Some(-1.2e-4),
            joint_acc_l2: Some(-4.0e-6),
            joint_limit: Some(-4.0),
            alive: Some(0.4),
            undesired_contacts: Some(WeightedTerm::new(
                -1.5,
                UndesiredContactsParams {
                    force_threshold: 1.0,
                    sensor: Some("contact_illegal".into()),
                },
            )),
            extra: vec![
                vel_mdp::rewards::base_height_above_support(
                    "base_height",
                    2.2,
                    BaseHeightAboveSupportParams {
                        target_z: 0.765,
                        std: 0.09,
                        contact_height: 0.025,
                        contact_temp: 0.01,
                    },
                ),
                vel_mdp::rewards::idle_penalty(
                    "idle_penalty",
                    -3.5,
                    IdlePenaltyParams {
                        cmd_threshold: 0.20,
                        min_vel_ratio: 0.65,
                        command_name: None,
                    },
                ),
                mdp::rewards::torso_orientation_l2("torso_orientation", -10.0),
                mdp::rewards::torso_ang_vel_xy_l2("torso_ang_vel_xy", -0.30),
                mdp::rewards::action_acc_l2("action_acc", -0.18),
                mdp::rewards::joint_vel_l2("joint_vel", -0.006, JointMask::All),
                vel_mdp::rewards::feet_slide("feet_slide", -0.8, None),
                vel_mdp::rewards::gait_phase_contact(
                    "gait_phase_contact",
                    3.0,
                    GaitPhaseContactParams {
                        contact_height: 0.025,
                        contact_temp: 0.01,
                        command_name: None,
                        velocity_command_name: None,
                    },
                ),
                vel_mdp::rewards::gait_phase_clearance(
                    "gait_phase_clearance",
                    -52.0,
                    GaitPhaseClearanceParams {
                        flat_height: 0.088,
                        stair_height: 0.120,
                        terrain_probe_radius: 0.24,
                        lower_margin: 0.01,
                        upper_margin: 0.03,
                        stance_weight: 2.2,
                        upper_weight: 0.5,
                        command_name: None,
                        velocity_command_name: None,
                    },
                ),
                vel_mdp::rewards::human_gait_ref(
                    "human_gait_ref",
                    -2.8,
                    HumanGaitRefParams {
                        hip_weight: 1.2,
                        knee_weight: 1.2,
                        ankle_weight: 0.30,
                        arm_weight: 0.90,
                        arm_swing_scale: 1.35,
                        ..HumanGaitRefParams::default()
                    },
                ),
                vel_mdp::rewards::foot_impact_vel(
                    "foot_impact_vel",
                    -0.45,
                    FootImpactVelParams::default(),
                ),
                vel_mdp::rewards::feet_too_near("feet_too_near", -2.5, 0.15),
                vel_mdp::rewards::feet_orientation_l2("feet_orientation", -0.8),
                vel_mdp::rewards::stand_still("stand_still", -7.0, None),
                vel_mdp::rewards::arm_swing_coupling(
                    "arm_swing_coupling",
                    -3.2,
                    ArmSwingCouplingParams {
                        gain: 0.70,
                        max_swing: 0.42,
                    },
                ),
                mdp::rewards::joint_pos_default_l2(
                    "joint_posture_hip_roll_yaw",
                    -16.0,
                    JointMask::Entity(
                        SceneEntityCfg::robot()
                            .with_joint_names([".*_hip_roll_joint", ".*_hip_yaw_joint"]),
                    ),
                ),
                mdp::rewards::joint_pos_default_l2(
                    "joint_posture_waist",
                    -12.0,
                    JointMask::Entity(SceneEntityCfg::robot().with_joint_names(["waist_.*"])),
                ),
                mdp::rewards::joint_pos_default_l2(
                    "joint_posture_shoulder_roll_yaw",
                    -16.0,
                    JointMask::Entity(
                        SceneEntityCfg::robot()
                            .with_joint_names([".*_shoulder_roll_joint", ".*_shoulder_yaw_joint"]),
                    ),
                ),
                mdp::rewards::joint_pos_default_l2(
                    "joint_posture_elbows_wrists",
                    -6.0,
                    JointMask::Entity(
                        SceneEntityCfg::robot().with_joint_names([".*_elbow_joint", ".*_wrist_.*"]),
                    ),
                ),
                mdp::rewards::joint_vel_l2(
                    "joint_vel_arms",
                    -0.06,
                    JointMask::Entity(SceneEntityCfg::robot().with_joint_names([
                        ".*_shoulder_roll_joint",
                        ".*_shoulder_yaw_joint",
                        ".*_elbow_joint",
                        ".*_wrist_.*",
                    ])),
                ),
                mdp::rewards::joint_vel_l2(
                    "joint_vel_shoulder_pitch",
                    -0.01,
                    JointMask::Entity(
                        SceneEntityCfg::robot().with_joint_names([".*_shoulder_pitch_joint"]),
                    ),
                ),
            ],
            ..Default::default()
        },
        terminations: LocomotionTerminationsCfg {
            base_height_below_ratio: Some(0.55),
            base_tilt: Some(0.45),
            torso_tilt: Some(0.35),
            non_finite: true,
            time_out: Some(sim.episode_max_steps),
            ..Default::default()
        },
        curriculum: CurriculumManagerCfg::rough_locomotion(),
        metrics: MetricsManagerCfg::standard_locomotion(),
    }
}

#[must_use]
pub fn runner_cfg() -> RunnerCfg {
    RunnerCfg {
        lr_schedule: LrScheduleCfg::from_scratch_for(3000)
            .with_leaf_optim(LeafOptim::AdamW { weight_decay: 1e-3 }),
        arch: ArchCfg::feed_forward()
            .with_hidden([512, 256, 128])
            .with_obs_norm(true),
        critic: CriticCfg::default().with_hidden([512, 256, 128]),
        ..locomotion_runner_cfg(512, 32, 3000, "rp1_velocity_rough")
    }
}

pub fn register() {
    let _ = registry::register(
        TASK_ID,
        "Zero-mocap rough-terrain 2D velocity locomotion for RoboParty RP1 (LAFAN1 human gait prior + 2-foot phase gait + arm swing + 5-frame history)",
        "rp1",
        runner_cfg(),
        Arc::new(VelocityDriver),
        || Ok(env_cfg().into_env_cfg()),
    );
}
