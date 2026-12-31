//! `Surprise-Jump-SerialLeg-Rough-v0`: zero-TO rough-terrain running & jumping for closed-chain
//! SE3 SerialLeg (blind actor + HeightScan critic).

use crate::registry;
use crate::velocity::cfg::{
    LocomotionCommandsCfg, LocomotionRewardsCfg, LocomotionTerminationsCfg,
    LocomotionVelocityEnvCfg, locomotion_runner_cfg, policy_critic_obs, serialleg_critic_terms,
    serialleg_policy_terms, serialleg_push_events,
};
use crate::velocity::jump_driver::JumpDriver;
use crate::velocity::mdp::rewards::JumpApexHeightParams;
use std::sync::Arc;
use surprise_lab::envs::manager_based_rl_env_cfg::{JointMask, SimCfg, WeightedTerm};
use surprise_lab::envs::mdp;
use surprise_lab::envs::mdp::commands::{JumpCommandParams, VelocityCommandParams};
use surprise_lab::envs::mdp::rewards::{BaseHeightTargetParams, TrackVelParams};
use surprise_lab::managers::action_cfg::ActionManagerCfg;
use surprise_lab::managers::curriculum_cfg::CurriculumManagerCfg;
use surprise_lab::managers::metrics_cfg::{MetricKind, MetricTermCfg, MetricsManagerCfg};
use surprise_lab::scene::InteractiveSceneCfg;
use surprise_lab::sensors::RayCasterCfg;
use surprise_lab::terrains::TerrainCfg;
use surprise_rl::config::RunnerCfg;

pub const TASK_ID: &str = "Surprise-Jump-SerialLeg-Rough-v0";

#[must_use]
pub fn env_cfg() -> LocomotionVelocityEnvCfg {
    let sim = SimCfg::default();
    let mut policy_terms = serialleg_policy_terms(true);
    policy_terms.push(mdp::observations::jump_command("jump_command", None));
    let mut critic_terms = serialleg_critic_terms(true);
    critic_terms.extend([
        mdp::observations::jump_command("jump_command", None),
        mdp::observations::height_scan("height_scan", 0.22, Some("height_scan".into())),
    ]);
    let mut metrics = MetricsManagerCfg::standard_locomotion();
    metrics.upsert(MetricTermCfg {
        name: "jump".into(),
        kind: MetricKind::JumpStats,
    });
    LocomotionVelocityEnvCfg {
        task_id: TASK_ID.into(),
        sim,
        scene: InteractiveSceneCfg::standard_locomotion()
            .with_terrain(TerrainCfg::serialleg_rough())
            .with_ray_caster(
                "height_scan",
                RayCasterCfg::height_scan_grid([1.0, 0.6], 0.2),
            ),
        actions: ActionManagerCfg::model_default(),
        commands: LocomotionCommandsCfg {
            base_velocity: Some(VelocityCommandParams {
                lin_vel_x: [-0.9, 1.0],
                lin_vel_y: [0.0, 0.0],
                ang_vel_z: [-1.5, 1.5],
                resample_prob: 0.005,
                standing_prob: 0.35,
            }),
            jump: Some(JumpCommandParams {
                target_apex_height: [0.22, 0.42],
                active_steps: 50,
                trigger_prob: 0.03,
                min_cooldown_steps: 0,
                apex_phase: 0.56,
                apex_phase_std: 0.09,
            }),
            ..Default::default()
        },
        observations: policy_critic_obs(policy_terms, 1, critic_terms),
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
            jump_apex_height: Some(WeightedTerm::new(
                35.0,
                JumpApexHeightParams {
                    broad_std: 0.28,
                    sharp_std: 0.09,
                    command_name: None,
                },
            )),
            flat_orientation: Some(-3.0),
            lin_vel_z: Some(-0.5),
            ang_vel_xy: Some(-0.08),
            joint_posture: Some(WeightedTerm::new(-0.30, JointMask::ActuatedPositionOnly)),
            action_smoothness: Some(-0.12),
            joint_limit: Some(-2.0),
            alive: Some(0.5),
            ..Default::default()
        },
        terminations: LocomotionTerminationsCfg {
            base_height_below_ratio: Some(0.42),
            base_tilt: Some(0.80),
            non_finite: true,
            time_out: Some(sim.episode_max_steps),
            ..Default::default()
        },
        curriculum: CurriculumManagerCfg::rough_locomotion(),
        metrics,
    }
}

#[must_use]
pub fn runner_cfg() -> RunnerCfg {
    locomotion_runner_cfg(256, 56, 2000, "serialleg_jump_rough")
}

pub fn register() {
    let _ = registry::register(
        TASK_ID,
        "Zero-TO rough-terrain running & jumping for closed-chain SE3 SerialLeg (blind actor + HeightScan critic)",
        "serialleg",
        runner_cfg(),
        Arc::new(JumpDriver::serialleg_default()),
        || Ok(env_cfg().into_env_cfg()),
    );
}
