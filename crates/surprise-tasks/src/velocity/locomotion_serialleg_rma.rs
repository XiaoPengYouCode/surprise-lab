//! `Surprise-Locomotion-SerialLeg-Rma-v0`: sim-to-real RMA rough locomotion for SE3 SerialLeg.

use crate::registry;
use crate::velocity::cfg::{
    LocomotionCommandsCfg, LocomotionRewardsCfg, LocomotionTerminationsCfg,
    LocomotionVelocityEnvCfg, locomotion_runner_cfg, policy_critic_obs, serialleg_critic_terms,
    serialleg_policy_terms, serialleg_push_events,
};
use crate::velocity::driver::VelocityDriver;
use std::sync::Arc;
use surprise_lab::envs::manager_based_rl_env_cfg::{
    EventMode, EventTerm, EventTermCfg, JointMask, SimCfg, WeightedTerm,
};
use surprise_lab::envs::mdp;
use surprise_lab::envs::mdp::commands::VelocityCommandParams;
use surprise_lab::envs::mdp::rewards::{BaseHeightTargetParams, FeetAirTimeParams, TrackVelParams};
use surprise_lab::envs::mdp::terminations::IllegalContactParams;
use surprise_lab::managers::action_cfg::{ActionDelayCfg, ActionManagerCfg};
use surprise_lab::managers::curriculum_cfg::CurriculumManagerCfg;
use surprise_lab::managers::metrics_cfg::MetricsManagerCfg;
use surprise_lab::scene::InteractiveSceneCfg;
use surprise_lab::sensors::RayCasterCfg;
use surprise_lab::terrains::TerrainCfg;
use surprise_rl::config::{ArchCfg, CriticCfg, RunnerCfg};

pub const TASK_ID: &str = "Surprise-Locomotion-SerialLeg-Rma-v0";

#[must_use]
pub fn env_cfg() -> LocomotionVelocityEnvCfg {
    let sim = SimCfg::default();
    let mut critic_terms = serialleg_critic_terms(true);
    critic_terms.push(mdp::observations::height_scan(
        "height_scan",
        0.22,
        Some("height_scan".into()),
    ));
    let mut actions = ActionManagerCfg::model_default();
    actions.delay = ActionDelayCfg::fixed(1);
    let mut events = serialleg_push_events();
    events.upsert(EventTermCfg::new(
        "randomize_physics",
        EventMode::Reset,
        EventTerm::RandomizePhysics {
            mass_scale: [0.85, 1.15],
            kp_scale: [0.85, 1.15],
            kv_scale: [0.85, 1.15],
            motor_strength_scale: [0.85, 1.15],
            joint_friction_scale: [0.5, 1.5],
            restitution_range: [0.0, 0.05],
        },
    ));
    LocomotionVelocityEnvCfg {
        task_id: TASK_ID.into(),
        sim,
        scene: InteractiveSceneCfg::standard_locomotion()
            .with_terrain(TerrainCfg::serialleg_rough())
            .with_illegal_contact(1.0)
            .with_ray_caster(
                "height_scan",
                RayCasterCfg::height_scan_grid([1.0, 0.6], 0.2),
            ),
        actions,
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
        observations: policy_critic_obs(serialleg_policy_terms(true), 5, critic_terms),
        events,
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
            feet_air_time: Some(WeightedTerm::new(
                0.25,
                FeetAirTimeParams {
                    threshold: 0.15,
                    sensor: None,
                },
            )),
            flat_orientation: Some(-3.0),
            lin_vel_z: Some(-0.5),
            ang_vel_xy: Some(-0.08),
            joint_posture: Some(WeightedTerm::new(-0.30, JointMask::ActuatedPositionOnly)),
            action_smoothness: Some(-0.15),
            action_l2: Some(-0.01),
            torque_l2: Some(-1e-4),
            joint_acc_l2: Some(-1e-4),
            joint_limit: Some(-2.0),
            alive: Some(0.5),
            ..Default::default()
        },
        terminations: LocomotionTerminationsCfg {
            base_height_below_ratio: Some(0.55),
            base_tilt: Some(0.80),
            illegal_contact: Some(IllegalContactParams {
                force_threshold: 2500.0,
                sensor: Some("contact_illegal".into()),
            }),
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
        arch: ArchCfg::feed_forward()
            .with_hidden([512, 256, 128])
            .with_obs_norm(true),
        critic: CriticCfg::default().with_hidden([512, 256, 128]),
        ..locomotion_runner_cfg(256, 32, 2000, "serialleg_rma")
    }
}

pub fn register() {
    let _ = registry::register(
        TASK_ID,
        "Sim-to-real RMA rough locomotion for SE3 SerialLeg (history=5, 6-dim DR, action delay, illegal_contact)",
        "serialleg",
        runner_cfg(),
        Arc::new(VelocityDriver),
        || Ok(env_cfg().into_env_cfg()),
    );
}
