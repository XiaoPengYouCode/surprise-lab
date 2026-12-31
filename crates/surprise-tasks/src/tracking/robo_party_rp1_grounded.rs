//! `Surprise-Mimic-Robo-Party-RP1-Grounded-v0`: RoboParty RP1 whole-body motion tracking with
//! pelvis and foot orientation shaping (50% mirroring, 70:30 LAFAN1:OmniXtreme).

use crate::registry;
use crate::tracking::driver::TrackingDriver;
use crate::tracking::mdp::commands::{
    IntraGroupBalance, MotionCommandParams, MotionSamplingCfg, MotionSamplingGroup,
};
use crate::tracking::mdp::rewards::{StdParams, TermBarrierParams};
use crate::tracking::tracking_env_cfg::{
    TrackingEnvCfg, TrackingRewardsCfg, TrackingTerminationsCfg,
};
use std::sync::Arc;
use surprise_lab::envs::{EventManagerCfg, SimCfg, WeightedTerm};
use surprise_lab::managers::{
    ActionManagerCfg, BucketSamplerCfg, CurriculumManagerCfg, MetricsManagerCfg,
};
use surprise_lab::scene::InteractiveSceneCfg;
use surprise_lab::sensors::SensorManagerCfg;
use surprise_lab::terrains::TerrainCfg;
use surprise_rl::config::RunnerCfg;
use surprise_rl::{LeafOptim, LrScheduleCfg};

pub const TASK_ID: &str = "Surprise-Mimic-Robo-Party-RP1-Grounded-v0";

#[must_use]
pub fn env_cfg() -> TrackingEnvCfg {
    let sim = SimCfg::default();
    TrackingEnvCfg {
        task_id: TASK_ID.into(),
        sim,
        scene: InteractiveSceneCfg::default(),
        terrain: TerrainCfg::Plane,
        actions: ActionManagerCfg::model_default(),
        sensors: SensorManagerCfg::default(),
        motion: MotionCommandParams {
            mirror_prob: 0.5,
            sampling: MotionSamplingCfg::weighted_groups([
                MotionSamplingGroup::new("lafan1", ["lafan1/*"], 0.70),
                MotionSamplingGroup::new("omnixtreme", ["omnixtreme/*"], 0.30)
                    .with_intra_group(IntraGroupBalance::UniformClips),
            ])
            .with_unmatched_weight(1.0)
            .with_adaptive(BucketSamplerCfg::discounted_thompson(0.995, 0.05, 1.0, 1.0)),
            ..MotionCommandParams::default()
        },
        history_len: 10,
        enable_corruption: true,
        events: EventManagerCfg::standard_reset_dr(),
        rewards: TrackingRewardsCfg {
            body_pos: Some(WeightedTerm::new(1.0, StdParams { std: 0.3 })),
            body_ori: Some(WeightedTerm::new(1.0, StdParams { std: 0.4 })),
            body_lin_vel: Some(WeightedTerm::new(1.0, StdParams { std: 1.0 })),
            body_ang_vel: Some(WeightedTerm::new(1.0, StdParams { std: 314.0 / 100.0 })),
            root_pos: Some(WeightedTerm::new(0.5, StdParams { std: 0.3 })),
            root_ori: Some(WeightedTerm::new(0.5, StdParams { std: 0.4 })),
            action_rate: Some(-0.1),
            joint_limit: Some(-2.0),
            term_barrier: Some(WeightedTerm::new(-2.0, TermBarrierParams::default())),
            pelvis_ori: Some(WeightedTerm::new(0.5, StdParams { std: 0.25 })),
            foot_pos: Some(WeightedTerm::new(0.5, StdParams { std: 0.15 })),
            foot_ori: Some(WeightedTerm::new(0.4, StdParams { std: 0.25 })),
            foot_landing_impact: None,
            torso_clearance: None,
            soft_landing: None,
            extra: Vec::new(),
        },
        terminations: TrackingTerminationsCfg {
            height_error: Some(0.25),
            tilt_error: Some(0.8),
            non_finite: true,
            clip_end: true,
            time_out: Some(sim.episode_max_steps),
            torso_clearance: None,
            extra: Vec::new(),
        },
        curriculum: CurriculumManagerCfg::default(),
        metrics: MetricsManagerCfg::standard_motion_tracking(),
    }
}

#[must_use]
pub fn runner_cfg() -> RunnerCfg {
    RunnerCfg {
        experiment_name: Some("robo_party_rp1_mimic_grounded".into()),
        default_data: Some("datasets/retargeted/roboparty_rp1".into()),
        lr_schedule: LrScheduleCfg::from_scratch()
            .with_leaf_optim(LeafOptim::AdamW { weight_decay: 1e-3 }),
        ..RunnerCfg::humanoid_default()
    }
}

pub fn register() {
    let _ = registry::register(
        TASK_ID,
        "RoboParty RP1 whole-body motion tracking with pelvis/foot orientation shaping (50% mirroring, 70:30 LAFAN1:OmniXtreme)",
        "rp1",
        runner_cfg(),
        Arc::new(TrackingDriver),
        || Ok(env_cfg().into_env_cfg()),
    );
}
