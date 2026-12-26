//! `Surprise-Velocity-WheelLegged-v0`: zero-mocap wheel-legged velocity locomotion with
//! 360-degree `sin/cos` wheel encoding and upper-body floor clearance guard.

use crate::registry;
use crate::velocity::cfg::{
    LocomotionCommandsCfg, LocomotionRewardsCfg, LocomotionTerminationsCfg,
    LocomotionVelocityEnvCfg,
};
use surprise_lab::envs::manager_based_rl_env_cfg::{
    EventManagerCfg, EventMode, EventTerm, EventTermCfg, JointMask, ObsGroupCfg,
    ObservationManagerCfg, PushGate, SimCfg, WeightedTerm,
};
use surprise_lab::envs::mdp;
use surprise_lab::envs::mdp::commands::VelocityCommandParams;
use surprise_lab::envs::mdp::rewards::{
    BaseHeightTargetParams, TorsoClearanceParams, TrackVelParams,
};
use surprise_lab::managers::action_cfg::ActionManagerCfg;
use surprise_lab::managers::curriculum_cfg::CurriculumManagerCfg;
use surprise_lab::managers::metrics_cfg::MetricsManagerCfg;
use surprise_lab::scene::InteractiveSceneCfg;
use surprise_lab::sensors::SensorManagerCfg;
use surprise_lab::terrains::TerrainCfg;
use surprise_rl::LrScheduleCfg;
use surprise_rl::config::RunnerCfg;

pub const TASK_ID: &str = "Surprise-Velocity-WheelLegged-v0";

#[must_use]
pub fn env_cfg() -> LocomotionVelocityEnvCfg {
    let sim = SimCfg::default();
    let policy_terms = vec![
        mdp::observations::projected_gravity("projected_gravity").with_noise(0.05),
        mdp::observations::base_ang_vel("base_ang_vel", 0.5).with_noise(0.10),
        mdp::observations::joint_pos_rel("joint_pos", JointMask::PositionOnly).with_noise(0.01),
        mdp::observations::joint_pos_sin_cos("wheel_pos_sincos", JointMask::VelocityOnly),
        mdp::observations::joint_vel("joint_vel", 0.2, JointMask::All).with_noise(0.10),
        mdp::observations::last_action("last_action"),
        mdp::observations::velocity_command("velocity_command", None),
    ];
    let mut critic_terms = policy_terms.clone();
    for term in &mut critic_terms {
        term.noise = 0.0;
    }
    critic_terms.extend([
        mdp::observations::base_lin_vel("base_lin_vel", 1.0),
        mdp::observations::root_height("root_height"),
        mdp::observations::domain_context("domain_context"),
    ]);
    let mut events = EventManagerCfg::standard_reset_dr();
    events.upsert(EventTermCfg::new(
        "push_robot",
        EventMode::Interval {
            prob_per_step: 0.008,
        },
        EventTerm::PushRobot {
            lin_vel: [0.40, 0.40, 0.08],
            ang_vel: [0.35, 0.35, 0.40],
            gate: PushGate::UprightGrounded {
                min_up_z: 0.80,
                min_z: 0.10,
                max_z: 1.50,
            },
        },
    ));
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
        observations: ObservationManagerCfg {
            enable_corruption: true,
            groups: vec![
                ObsGroupCfg {
                    name: "policy".into(),
                    history_len: 1,
                    enable_corruption: true,
                    terms: policy_terms,
                },
                ObsGroupCfg {
                    name: "critic".into(),
                    history_len: 1,
                    enable_corruption: false,
                    terms: critic_terms,
                },
            ],
        },
        events,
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
            torso_clearance: Some(WeightedTerm::new(
                -1.0,
                TorsoClearanceParams {
                    margin: 0.014,
                    linear: 0.08,
                    quadratic: 0.16,
                },
            )),
            ..Default::default()
        },
        terminations: LocomotionTerminationsCfg {
            base_height_below_ratio: Some(0.55),
            base_tilt: Some(0.6),
            torso_clearance: Some(0.002),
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
        worlds: 256,
        horizon: 32,
        regression_rows: 2048,
        chunk_rows: 16384,
        updates: 2000,
        lr_schedule: LrScheduleCfg::from_scratch(),
        obs_normalization: false,
        actor_hidden: None,
        critic_hidden: None,
        recurrent_hidden: None,
        depth_latent_dim: None,
        experiment_name: Some("beni_velocity".into()),
        default_data: None,
    }
}

pub fn register() {
    let _ = registry::register(
        TASK_ID,
        "Zero-mocap wheel-legged velocity locomotion (360-deg wheel sin/cos obs + grouped Position/Velocity actions)",
        "beni",
        runner_cfg(),
        |play| {
            let cfg = env_cfg().into_env_cfg();
            Ok(if play { cfg.into_play() } else { cfg })
        },
    );
}
