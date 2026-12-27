//! `Surprise-Velocity-Rough-v0`: zero-mocap rough-terrain 2D velocity locomotion for humanoids.

use crate::registry;
use crate::velocity::cfg::{
    LocomotionCommandsCfg, LocomotionRewardsCfg, LocomotionTerminationsCfg,
    LocomotionVelocityEnvCfg, humanoid_critic_terms, humanoid_policy_terms, humanoid_push_events,
    locomotion_runner_cfg, policy_critic_obs,
};
use crate::velocity::driver::VelocityDriver;
use std::sync::Arc;
use surprise_lab::envs::manager_based_rl_env_cfg::{JointMask, SimCfg, WeightedTerm};
use surprise_lab::envs::mdp;
use surprise_lab::envs::mdp::commands::VelocityCommandParams;
use surprise_lab::envs::mdp::rewards::{BaseHeightTargetParams, TrackVelParams};
use surprise_lab::managers::action_cfg::ActionManagerCfg;
use surprise_lab::managers::curriculum_cfg::CurriculumManagerCfg;
use surprise_lab::managers::metrics_cfg::MetricsManagerCfg;
use surprise_lab::scene::InteractiveSceneCfg;
use surprise_lab::sensors::SensorManagerCfg;
use surprise_lab::terrains::TerrainCfg;
use surprise_rl::config::RunnerCfg;

pub const TASK_ID: &str = "Surprise-Velocity-Rough-v0";

#[must_use]
pub fn env_cfg() -> LocomotionVelocityEnvCfg {
    let sim = SimCfg::default();
    let mut critic_terms = humanoid_critic_terms();
    critic_terms.push(mdp::observations::height_scan(
        "height_scan",
        [1.2, 0.8],
        0.2,
        0.75,
        true,
    ));
    LocomotionVelocityEnvCfg {
        task_id: TASK_ID.into(),
        sim,
        scene: InteractiveSceneCfg::default(),
        terrain: TerrainCfg::rough_locomotion(),
        actions: ActionManagerCfg::model_default(),
        sensors: SensorManagerCfg::standard_locomotion(),
        commands: LocomotionCommandsCfg {
            base_velocity: Some(VelocityCommandParams {
                lin_vel_x: [-0.8, 1.2],
                lin_vel_y: [-0.4, 0.4],
                ang_vel_z: [-1.0, 1.0],
                resample_prob: 0.005,
                standing_prob: 0.15,
            }),
            ..Default::default()
        },
        observations: policy_critic_obs(humanoid_policy_terms(), 1, critic_terms),
        events: humanoid_push_events(),
        rewards: LocomotionRewardsCfg {
            track_lin_vel_xy: Some(WeightedTerm::new(
                2.0,
                TrackVelParams {
                    std: 0.5,
                    command_name: None,
                },
            )),
            track_ang_vel_z: Some(WeightedTerm::new(
                1.0,
                TrackVelParams {
                    std: 0.5,
                    command_name: None,
                },
            )),
            base_height: Some(WeightedTerm::new(
                1.0,
                BaseHeightTargetParams {
                    target_z: 0.0,
                    std: 0.15,
                },
            )),
            flat_orientation: Some(-2.0),
            lin_vel_z: Some(-0.5),
            ang_vel_xy: Some(-0.05),
            joint_posture: Some(WeightedTerm::new(-0.25, JointMask::PositionOnly)),
            action_smoothness: Some(-0.05),
            joint_limit: Some(-2.0),
            alive: Some(0.5),
            ..Default::default()
        },
        terminations: LocomotionTerminationsCfg {
            base_height_below_ratio: Some(0.55),
            base_tilt: Some(0.6),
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
    locomotion_runner_cfg(512, 32, 2000, "g1_velocity_rough")
}

pub fn register() {
    let _ = registry::register(
        TASK_ID,
        "Zero-mocap rough-terrain 2D velocity locomotion (curriculum heightfield + HeightScan critic)",
        "g1",
        runner_cfg(),
        Arc::new(VelocityDriver),
        || Ok(env_cfg().into_env_cfg()),
    );
}
