//! `Surprise-StandUp-SerialLeg-v0`: command-free upright stand-up & balance recovery for SE3
//! SerialLeg.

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
use surprise_lab::envs::mdp::rewards::BaseHeightTargetParams;
use surprise_lab::managers::action_cfg::ActionManagerCfg;
use surprise_lab::managers::curriculum_cfg::CurriculumManagerCfg;
use surprise_lab::managers::metrics_cfg::MetricsManagerCfg;
use surprise_lab::scene::InteractiveSceneCfg;
use surprise_lab::sensors::SensorManagerCfg;
use surprise_lab::terrains::TerrainCfg;
use surprise_rl::LrScheduleCfg;
use surprise_rl::config::RunnerCfg;

pub const TASK_ID: &str = "Surprise-StandUp-SerialLeg-v0";

#[must_use]
pub fn env_cfg() -> LocomotionVelocityEnvCfg {
    let sim = SimCfg {
        control_dt: 0.02,
        episode_max_steps: 250,
        eval_horizon: None,
    };
    let policy_terms = vec![
        mdp::observations::projected_gravity("projected_gravity").with_noise(0.05),
        mdp::observations::base_ang_vel("base_ang_vel", 0.5).with_noise(0.10),
        mdp::observations::joint_pos_rel("actuated_leg_pos", JointMask::ActuatedPositionOnly)
            .with_noise(0.01),
        mdp::observations::joint_pos_sin_cos("wheel_pos_sincos", JointMask::VelocityOnly),
        mdp::observations::joint_vel("actuated_joint_vel", 0.2, JointMask::ActuatedAll)
            .with_noise(0.10),
        mdp::observations::last_action("last_action"),
    ];
    let critic_terms = vec![
        mdp::observations::projected_gravity("projected_gravity"),
        mdp::observations::base_ang_vel("base_ang_vel", 0.5),
        mdp::observations::joint_pos_rel("all_joint_pos", JointMask::All),
        mdp::observations::joint_pos_sin_cos("wheel_pos_sincos", JointMask::VelocityOnly),
        mdp::observations::joint_vel("all_joint_vel", 0.2, JointMask::All),
        mdp::observations::last_action("last_action"),
        mdp::observations::base_lin_vel("base_lin_vel", 1.0),
        mdp::observations::root_height("root_height"),
        mdp::observations::domain_context("domain_context"),
    ];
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
        worlds: 256,
        horizon: 32,
        regression_rows: 2048,
        chunk_rows: 16384,
        updates: 1500,
        lr_schedule: LrScheduleCfg::from_scratch(),
        obs_normalization: true,
        actor_hidden: Some([256, 128, 64]),
        critic_hidden: Some([256, 128, 0]),
        recurrent_hidden: None,
        depth_latent_dim: None,
        experiment_name: Some("serialleg_standup".into()),
        default_data: None,
    }
}

pub fn register() {
    let _ = registry::register(
        TASK_ID,
        "Command-free upright stand-up & balance recovery for closed-chain SE3 SerialLeg (EmpiricalNormalization)",
        "serialleg",
        runner_cfg(),
        |play| {
            let cfg = env_cfg().into_env_cfg();
            Ok(if play { cfg.into_play() } else { cfg })
        },
    );
}
