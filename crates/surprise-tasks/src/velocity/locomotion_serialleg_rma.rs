//! `Surprise-Locomotion-SerialLeg-Rma-v0`: sim-to-real RMA rough locomotion for SE3 SerialLeg.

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
use surprise_lab::envs::mdp::rewards::{BaseHeightTargetParams, FeetAirTimeParams, TrackVelParams};
use surprise_lab::envs::mdp::terminations::IllegalContactParams;
use surprise_lab::managers::action_cfg::{ActionDelayCfg, ActionManagerCfg};
use surprise_lab::managers::curriculum_cfg::CurriculumManagerCfg;
use surprise_lab::managers::metrics_cfg::MetricsManagerCfg;
use surprise_lab::scene::InteractiveSceneCfg;
use surprise_lab::sensors::SensorManagerCfg;
use surprise_lab::terrains::TerrainCfg;
use surprise_rl::LrScheduleCfg;
use surprise_rl::config::RunnerCfg;

pub const TASK_ID: &str = "Surprise-Locomotion-SerialLeg-Rma-v0";

#[must_use]
pub fn env_cfg() -> LocomotionVelocityEnvCfg {
    let sim = SimCfg::default();
    let policy_terms = vec![
        mdp::observations::projected_gravity("projected_gravity").with_noise(0.05),
        mdp::observations::base_ang_vel("base_ang_vel", 0.5).with_noise(0.10),
        mdp::observations::joint_pos_rel("actuated_leg_pos", JointMask::ActuatedPositionOnly)
            .with_noise(0.01),
        mdp::observations::joint_pos_sin_cos("wheel_pos_sincos", JointMask::VelocityOnly),
        mdp::observations::joint_vel("actuated_joint_vel", 0.2, JointMask::ActuatedAll)
            .with_noise(0.10),
        mdp::observations::last_action("last_action"),
        mdp::observations::velocity_command("velocity_command", None),
    ];
    let critic_terms = vec![
        mdp::observations::projected_gravity("projected_gravity"),
        mdp::observations::base_ang_vel("base_ang_vel", 0.5),
        mdp::observations::joint_pos_rel("all_joint_pos", JointMask::All),
        mdp::observations::joint_pos_sin_cos("wheel_pos_sincos", JointMask::VelocityOnly),
        mdp::observations::joint_vel("all_joint_vel", 0.2, JointMask::All),
        mdp::observations::last_action("last_action"),
        mdp::observations::velocity_command("velocity_command", None),
        mdp::observations::base_lin_vel("base_lin_vel", 1.0),
        mdp::observations::root_height("root_height"),
        mdp::observations::domain_context("domain_context"),
        mdp::observations::height_scan("height_scan", [1.0, 0.6], 0.2, 0.22, true),
    ];
    let mut actions = ActionManagerCfg::model_default();
    actions.delay = ActionDelayCfg::fixed(1);
    let mut events = EventManagerCfg::standard_reset_dr();
    events.upsert(EventTermCfg::new(
        "push_robot",
        EventMode::Interval {
            prob_per_step: 0.008,
        },
        EventTerm::PushRobot {
            lin_vel: [0.35, 0.35, 0.05],
            ang_vel: [0.30, 0.30, 0.35],
            gate: PushGate::UprightGrounded {
                min_up_z: 0.80,
                min_z: 0.14,
                max_z: 0.40,
            },
        },
    ));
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
        scene: InteractiveSceneCfg::default(),
        terrain: TerrainCfg::serialleg_rough(),
        actions,
        sensors: SensorManagerCfg::standard_locomotion().with_illegal_contact(1.0),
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
                    history_len: 5,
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
        worlds: 256,
        horizon: 32,
        regression_rows: 2048,
        chunk_rows: 16384,
        updates: 2000,
        lr_schedule: LrScheduleCfg::from_scratch(),
        obs_normalization: true,
        actor_hidden: Some([512, 256, 128]),
        critic_hidden: Some([512, 256, 128]),
        recurrent_hidden: None,
        depth_latent_dim: None,
        experiment_name: Some("serialleg_rma".into()),
        default_data: None,
    }
}

pub fn register() {
    let _ = registry::register(
        TASK_ID,
        "Sim-to-real RMA rough locomotion for SE3 SerialLeg (history=5, 6-dim DR, action delay, illegal_contact)",
        "serialleg",
        runner_cfg(),
        |play| {
            let cfg = env_cfg().into_env_cfg();
            Ok(if play { cfg.into_play() } else { cfg })
        },
    );
}
