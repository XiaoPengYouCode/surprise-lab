//! `Surprise-Velocity-SerialLeg-v0`: zero-mocap closed-chain SE3 SerialLeg velocity locomotion.

use crate::registry;
use crate::velocity::cfg::{
    LocomotionCommandsCfg, LocomotionRewardsCfg, LocomotionTerminationsCfg,
    LocomotionVelocityEnvCfg, locomotion_runner_cfg, policy_critic_obs, serialleg_critic_terms,
    serialleg_policy_terms, serialleg_push_events,
};
use crate::velocity::driver::VelocityDriver;
use std::sync::Arc;
use surprise_lab::envs::manager_based_rl_env_cfg::{JointMask, SimCfg, WeightedTerm};
use surprise_lab::envs::mdp::commands::VelocityCommandParams;
use surprise_lab::envs::mdp::rewards::{BaseHeightTargetParams, TrackVelParams};
use surprise_lab::managers::action_cfg::ActionManagerCfg;
use surprise_lab::managers::curriculum_cfg::CurriculumManagerCfg;
use surprise_lab::managers::metrics_cfg::MetricsManagerCfg;
use surprise_lab::scene::InteractiveSceneCfg;
use surprise_lab::sensors::SensorManagerCfg;
use surprise_lab::terrains::TerrainCfg;
use surprise_rl::config::RunnerCfg;

pub const TASK_ID: &str = "Surprise-Velocity-SerialLeg-v0";

#[must_use]
pub fn env_cfg() -> LocomotionVelocityEnvCfg {
    let sim = SimCfg::default();
    LocomotionVelocityEnvCfg {
        task_id: TASK_ID.into(),
        sim,
        scene: InteractiveSceneCfg::default(),
        terrain: TerrainCfg::Plane,
        actions: ActionManagerCfg::model_default(),
        sensors: SensorManagerCfg::standard_locomotion(),
        commands: LocomotionCommandsCfg {
            base_velocity: Some(VelocityCommandParams {
                lin_vel_x: [-1.5, 1.5],
                lin_vel_y: [0.0, 0.0],
                ang_vel_z: [-2.0, 2.0],
                resample_prob: 0.005,
                standing_prob: 0.15,
            }),
            ..Default::default()
        },
        observations: policy_critic_obs(
            serialleg_policy_terms(true),
            1,
            serialleg_critic_terms(true),
        ),
        events: serialleg_push_events(),
        rewards: LocomotionRewardsCfg {
            track_lin_vel_xy: Some(WeightedTerm::new(
                2.5,
                TrackVelParams {
                    std: 0.5,
                    command_name: None,
                },
            )),
            track_ang_vel_z: Some(WeightedTerm::new(
                1.2,
                TrackVelParams {
                    std: 0.5,
                    command_name: None,
                },
            )),
            base_height: Some(WeightedTerm::new(
                1.5,
                BaseHeightTargetParams {
                    target_z: 0.0,
                    std: 0.08,
                },
            )),
            flat_orientation: Some(-3.0),
            lin_vel_z: Some(-0.5),
            ang_vel_xy: Some(-0.08),
            joint_posture: Some(WeightedTerm::new(-0.30, JointMask::ActuatedPositionOnly)),
            action_smoothness: Some(-0.05),
            joint_limit: Some(-2.0),
            alive: Some(0.5),
            ..Default::default()
        },
        terminations: LocomotionTerminationsCfg {
            base_height_below_ratio: Some(0.55),
            base_tilt: Some(0.80),
            non_finite: true,
            time_out: Some(sim.episode_max_steps),
            ..Default::default()
        },
        curriculum: CurriculumManagerCfg::default(),
        metrics: MetricsManagerCfg::standard_locomotion(),
    }
}

#[must_use]
pub fn runner_cfg() -> RunnerCfg {
    locomotion_runner_cfg(256, 32, 2000, "serialleg_velocity_flat")
}

pub fn register() {
    let _ = registry::register(
        TASK_ID,
        "Zero-mocap closed-chain SE3 SerialLeg velocity locomotion (6 motors + 2 gas springs, actuated encoder policy)",
        "serialleg",
        runner_cfg(),
        Arc::new(VelocityDriver),
        || Ok(env_cfg().into_env_cfg()),
    );
}
