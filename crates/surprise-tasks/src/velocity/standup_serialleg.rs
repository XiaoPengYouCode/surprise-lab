//! `Surprise-StandUp-SerialLeg-v0`: command-free upright stand-up & balance recovery for SE3
//! SerialLeg.

use crate::registry;
use crate::velocity::cfg::{
    LocomotionCommandsCfg, LocomotionRewardsCfg, LocomotionTerminationsCfg,
    LocomotionVelocityEnvCfg, locomotion_runner_cfg, policy_critic_obs, serialleg_critic_terms,
    serialleg_policy_terms,
};
use crate::velocity::standup_driver::StandUpDriver;
use std::sync::Arc;
use surprise_lab::envs::manager_based_rl_env_cfg::{
    EventManagerCfg, EventMode, EventTerm, EventTermCfg, JointMask, PushGate, SimCfg, WeightedTerm,
};
use surprise_lab::envs::mdp::rewards::BaseHeightTargetParams;
use surprise_lab::managers::action_cfg::ActionManagerCfg;
use surprise_lab::managers::curriculum_cfg::CurriculumManagerCfg;
use surprise_lab::managers::metrics_cfg::MetricsManagerCfg;
use surprise_lab::scene::InteractiveSceneCfg;
use surprise_lab::sensors::SensorManagerCfg;
use surprise_lab::terrains::TerrainCfg;
use surprise_rl::config::{ArchCfg, CriticCfg, RunnerCfg};

pub const TASK_ID: &str = "Surprise-StandUp-SerialLeg-v0";

#[must_use]
pub fn env_cfg() -> LocomotionVelocityEnvCfg {
    let sim = SimCfg {
        control_dt: 0.02,
        episode_max_steps: 250,
        eval_horizon: None,
    };
    let mut events = EventManagerCfg::standard_reset_dr();
    events.upsert(
        EventTermCfg::new(
            "reset_pose",
            EventMode::Reset,
            EventTerm::ResetPoseNoise {
                pos: [0.05, 0.05, 0.02],
                rot_axis: [0.45, 0.45, 0.40],
                joints: 0.0,
            },
        )
        .with_preserve_on_play(true),
    );
    events.upsert(EventTermCfg::new(
        "push_robot",
        EventMode::Interval {
            prob_per_step: 0.01,
        },
        EventTerm::PushRobot {
            lin_vel: [0.35, 0.35, 0.05],
            ang_vel: [0.35, 0.35, 0.35],
            gate: PushGate::Always,
        },
    ));
    LocomotionVelocityEnvCfg {
        task_id: TASK_ID.into(),
        sim,
        scene: InteractiveSceneCfg::default(),
        terrain: TerrainCfg::Plane,
        actions: ActionManagerCfg::model_default(),
        sensors: SensorManagerCfg::standard_locomotion(),
        commands: LocomotionCommandsCfg::default(),
        observations: policy_critic_obs(
            serialleg_policy_terms(false),
            1,
            serialleg_critic_terms(false),
        ),
        events,
        rewards: LocomotionRewardsCfg {
            base_height: Some(WeightedTerm::new(
                2.5,
                BaseHeightTargetParams {
                    target_z: 0.0,
                    std: 0.08,
                },
            )),
            flat_orientation: Some(-4.0),
            lin_vel_z: Some(-0.5),
            ang_vel_xy: Some(-0.1),
            joint_posture: Some(WeightedTerm::new(-0.4, JointMask::ActuatedPositionOnly)),
            action_smoothness: Some(-0.08),
            action_l2: Some(-0.02),
            torque_l2: Some(-1e-4),
            joint_acc_l2: Some(-2e-4),
            joint_limit: Some(-2.0),
            alive: Some(1.0),
            ..Default::default()
        },
        terminations: LocomotionTerminationsCfg {
            base_height_below_ratio: Some(0.30),
            base_tilt: Some(0.92),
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
    RunnerCfg {
        arch: ArchCfg::feed_forward()
            .with_hidden([256, 128, 64])
            .with_obs_norm(true),
        critic: CriticCfg::default().with_hidden([256, 128, 0]),
        ..locomotion_runner_cfg(256, 32, 1500, "serialleg_standup")
    }
}

pub fn register() {
    let _ = registry::register(
        TASK_ID,
        "Command-free upright stand-up & balance recovery for closed-chain SE3 SerialLeg (EmpiricalNormalization)",
        "serialleg",
        runner_cfg(),
        Arc::new(StandUpDriver::default()),
        || Ok(env_cfg().into_env_cfg()),
    );
}
