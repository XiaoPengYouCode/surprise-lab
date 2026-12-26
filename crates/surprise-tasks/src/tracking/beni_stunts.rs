//! `Surprise-Mimic-Beni-Stunts-v0`: wheeled-legged Beni stunt tracking with upper-body floor
//! clearance guard and soft-landing absorption.

use crate::registry;
use crate::tracking::mdp::commands::{MotionCommandParams, MotionSamplingCfg};
use crate::tracking::mdp::rewards::{SoftLandingAbsorptionParams, StdParams, TermBarrierParams};
use crate::tracking::tracking_env_cfg::{
    TrackingEnvCfg, TrackingRewardsCfg, TrackingTerminationsCfg,
};
use surprise_lab::envs::mdp::rewards::TorsoClearanceParams;
use surprise_lab::envs::{EventManagerCfg, SimCfg, WeightedTerm};
use surprise_lab::managers::{ActionManagerCfg, CurriculumManagerCfg, MetricsManagerCfg};
use surprise_lab::scene::InteractiveSceneCfg;
use surprise_lab::sensors::SensorManagerCfg;
use surprise_lab::terrains::TerrainCfg;
use surprise_rl::LrScheduleCfg;
use surprise_rl::config::RunnerCfg;

pub const TASK_ID: &str = "Surprise-Mimic-Beni-Stunts-v0";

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
            mirror_prob: 0.0,
            sampling: MotionSamplingCfg::default(),
            compute_settle_mask: true,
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
            joint_limit: Some(-3.0),
            term_barrier: Some(WeightedTerm::new(-2.0, TermBarrierParams::default())),
            pelvis_ori: None,
            foot_pos: None,
            foot_ori: None,
            foot_landing_impact: None,
            torso_clearance: Some(WeightedTerm::new(
                -1.0,
                TorsoClearanceParams {
                    margin: 0.014,
                    linear: 0.08,
                    quadratic: 0.16,
                },
            )),
            soft_landing: Some(WeightedTerm::new(
                1.0,
                SoftLandingAbsorptionParams::default(),
            )),
            extra: Vec::new(),
        },
        terminations: TrackingTerminationsCfg {
            height_error: Some(0.25),
            tilt_error: Some(0.8),
            non_finite: true,
            clip_end: true,
            time_out: Some(sim.episode_max_steps),
            torso_clearance: Some(0.002),
            extra: Vec::new(),
        },
        curriculum: CurriculumManagerCfg::default(),
        metrics: MetricsManagerCfg::standard_motion_tracking(),
    }
}

#[must_use]
pub fn runner_cfg() -> RunnerCfg {
    RunnerCfg {
        worlds: 256,
        horizon: 32,
        regression_rows: 2048,
        chunk_rows: 16384,
        updates: 3000,
        lr_schedule: LrScheduleCfg::from_scratch(),
        obs_normalization: false,
        actor_hidden: None,
        critic_hidden: None,
        recurrent_hidden: None,
        depth_latent_dim: None,
        experiment_name: Some("beni_stunts".into()),
        default_data: None,
    }
}

pub fn register() {
    let _ = registry::register(
        TASK_ID,
        "Wheeled-legged Beni stunt tracking with upper-body floor clearance guard and soft-landing absorption",
        "beni",
        runner_cfg(),
        |play| {
            let cfg = env_cfg();
            Ok(if play {
                cfg.into_play()
            } else {
                cfg.into_env_cfg()
            })
        },
    );
}
