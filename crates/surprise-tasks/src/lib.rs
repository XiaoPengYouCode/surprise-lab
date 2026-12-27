//! Surprise Tasks: all concrete RL task definitions (locomotion, stairs, jump, stand-up, RMA,
//! and whole-body motion tracking), the unified task registrar, and task workflows.

pub mod driver;
pub mod error;
pub mod registry;
pub mod tracking;
pub mod velocity;
pub mod workflow;

pub use error::{Error, Result};

/// Mounts all bundled task families (`velocity` and `tracking`) into [`registry`].
/// Idempotent and thread-safe.
pub fn register_all_tasks() {
    velocity::register_tasks();
    tracking::register_tasks();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tracking::mdp::commands::FUNC_MOTION;
    use crate::workflow::RobotConfig;
    use std::collections::BTreeMap;
    use std::path::Path;
    use surprise_lab::envs::Mode;
    use surprise_lab::envs::mdp::terminations::FUNC_TIME_OUT;
    use surprise_rl::config::RunnerOverrides;

    #[test]
    fn all_bundled_tasks_register_validate_and_clean_play_config() {
        register_all_tasks();
        let tasks = registry::list();
        assert_eq!(tasks.len(), 13);
        let unique_ids: std::collections::BTreeSet<&str> =
            tasks.iter().map(|t| t.id.as_str()).collect();
        assert_eq!(unique_ids.len(), tasks.len(), "duplicate task ids");
        for entry in tasks {
            let train_cfg = entry.build().expect("train cfg valid");
            let play_cfg = train_cfg.clone().into_play();
            assert!(
                train_cfg.validate().is_ok(),
                "train cfg invalid: {}",
                entry.id
            );
            assert!(
                play_cfg.validate().is_ok(),
                "play cfg invalid: {}",
                entry.id
            );
            assert!(!play_cfg.observations.enable_corruption);
            assert!(play_cfg.events.interval_pushes().is_empty());
        }
    }

    #[test]
    fn every_registered_task_binds_expected_driver() {
        register_all_tasks();
        let expected: BTreeMap<&str, &str> = BTreeMap::from([
            ("Surprise-Mimic-Unitree-G1-Grounded-v0", "tracking"),
            ("Surprise-Mimic-Robo-Party-RP1-Grounded-v0", "tracking"),
            ("Surprise-Mimic-Beni-Stunts-v0", "tracking"),
            ("Surprise-Velocity-Flat-v0", "velocity"),
            ("Surprise-Velocity-Rough-v0", "velocity"),
            ("Surprise-Stairs-Perceptive-v0", "velocity"),
            ("Surprise-Velocity-WheelLegged-v0", "velocity"),
            ("Surprise-Velocity-SerialLeg-v0", "velocity"),
            ("Surprise-Velocity-SerialLeg-Rough-v0", "velocity"),
            ("Surprise-Locomotion-SerialLeg-Rma-v0", "velocity"),
            ("Surprise-Jump-SerialLeg-v0", "jump"),
            ("Surprise-Jump-SerialLeg-Rough-v0", "jump"),
            ("Surprise-StandUp-SerialLeg-v0", "standup"),
        ]);
        let tasks = registry::list();
        assert_eq!(tasks.len(), expected.len());
        for entry in tasks {
            let want = expected
                .get(entry.id.as_str())
                .unwrap_or_else(|| panic!("unexpected task `{}`", entry.id));
            assert_eq!(
                entry.driver().name(),
                *want,
                "driver mismatch for `{}`",
                entry.id
            );
        }
    }

    #[test]
    fn tracking_driver_prepare_configs_enforces_overrides_mirror_and_eval_timeout() {
        register_all_tasks();
        let entry = registry::get("Surprise-Mimic-Unitree-G1-Grounded-v0").expect("g1 task");

        for overrides in [
            RunnerOverrides {
                obs_normalization: Some(true),
                ..RunnerOverrides::default()
            },
            RunnerOverrides {
                actor_hidden: Some([256, 128, 0]),
                ..RunnerOverrides::default()
            },
            RunnerOverrides {
                critic_hidden: Some([256, 128, 0]),
                ..RunnerOverrides::default()
            },
        ] {
            let mut env_cfg = entry.build().expect("env cfg");
            let mut runner_cfg = entry.runner_cfg();
            let robot = RobotConfig {
                runner_overrides: overrides,
                ..RobotConfig::default()
            };
            let err = entry
                .driver()
                .prepare_configs(Mode::Train, &robot, &mut env_cfg, &mut runner_cfg)
                .expect_err("tracking driver must reject runner overrides");
            assert!(
                matches!(err, Error::UnsupportedOverride { .. }),
                "expected UnsupportedOverride, got {err:?}"
            );
        }

        let mut train_cfg = entry.build().expect("env cfg");
        let mut train_runner_cfg = entry.runner_cfg();
        entry
            .driver()
            .prepare_configs(
                Mode::Train,
                &RobotConfig {
                    mirror_prob: Some(0.5),
                    ..RobotConfig::default()
                },
                &mut train_cfg,
                &mut train_runner_cfg,
            )
            .expect("tracking driver accepts mirror in Train");
        let train_motion = train_cfg
            .commands
            .terms
            .iter()
            .find(|c| c.func == FUNC_MOTION)
            .expect("mimic::motion term");
        assert_eq!(train_motion.params["mirror_prob"].as_f64(), Some(0.5));
        assert!(train_cfg.sim.episode_max_steps < u32::MAX);

        let mut env_cfg = entry.build().expect("env cfg").into_play();
        let mut runner_cfg = entry.runner_cfg();
        let robot = RobotConfig {
            mirror_prob: Some(1.0),
            ..RobotConfig::default()
        };
        entry
            .driver()
            .prepare_configs(Mode::Eval, &robot, &mut env_cfg, &mut runner_cfg)
            .expect("tracking driver accepts mirror in Eval");

        let motion_term = env_cfg
            .commands
            .terms
            .iter()
            .find(|c| c.func == FUNC_MOTION)
            .expect("mimic::motion term");
        assert_eq!(motion_term.params["mirror_prob"].as_f64(), Some(1.0));
        assert_eq!(env_cfg.sim.episode_max_steps, u32::MAX);
        let timeout_term = env_cfg
            .terminations
            .terms
            .iter()
            .find(|t| t.func == FUNC_TIME_OUT)
            .expect("time_out term");
        assert_eq!(
            timeout_term.params["max_steps"].as_u64(),
            Some(u64::from(u32::MAX))
        );
    }

    #[test]
    fn locomotion_drivers_reject_tracking_flags_and_apply_runner_overrides() {
        register_all_tasks();
        for task_id in [
            "Surprise-Velocity-Flat-v0",
            "Surprise-Jump-SerialLeg-v0",
            "Surprise-StandUp-SerialLeg-v0",
        ] {
            let entry = registry::get(task_id).expect("registered task");

            let mut env_cfg = entry.build().expect("env cfg");
            let mut runner_cfg = entry.runner_cfg();
            let err = entry
                .driver()
                .prepare_configs(
                    Mode::Train,
                    &RobotConfig {
                        mirror_prob: Some(0.5),
                        ..RobotConfig::default()
                    },
                    &mut env_cfg,
                    &mut runner_cfg,
                )
                .expect_err("non-tracking driver must reject --mirror");
            assert!(
                matches!(err, Error::UnsupportedOverride { .. }),
                "expected UnsupportedOverride for {task_id}, got {err:?}"
            );

            let mut env_cfg = entry.build().expect("env cfg");
            let mut runner_cfg = entry.runner_cfg();
            let err = entry
                .driver()
                .prepare_configs(
                    Mode::Train,
                    &RobotConfig {
                        base_policy: Some(Path::new("base.onnx")),
                        ..RobotConfig::default()
                    },
                    &mut env_cfg,
                    &mut runner_cfg,
                )
                .expect_err("non-tracking driver must reject --base-policy");
            assert!(
                matches!(err, Error::UnsupportedOverride { .. }),
                "expected UnsupportedOverride for {task_id}, got {err:?}"
            );

            let mut env_cfg = entry.build().expect("env cfg");
            let mut runner_cfg = entry.runner_cfg();
            entry
                .driver()
                .prepare_configs(
                    Mode::Train,
                    &RobotConfig {
                        runner_overrides: RunnerOverrides {
                            obs_normalization: Some(true),
                            actor_hidden: Some([128, 64, 0]),
                            critic_hidden: Some([256, 128, 0]),
                        },
                        ..RobotConfig::default()
                    },
                    &mut env_cfg,
                    &mut runner_cfg,
                )
                .expect("locomotion driver applies runner overrides");
            assert!(runner_cfg.arch.obs_norm());
            assert_eq!(runner_cfg.critic.hidden, [256, 128, 0]);
        }
    }

    #[test]
    fn workflow_module_has_zero_task_family_imports() {
        let workflow_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/workflow");
        let entries = std::fs::read_dir(&workflow_dir).expect("src/workflow exists");
        let mut checked = 0usize;
        for entry in entries {
            let path = entry.expect("dir entry").path();
            if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            let src = std::fs::read_to_string(&path).expect("read workflow source");
            for (line_idx, line) in src.lines().enumerate() {
                let code = line.trim();
                if code.starts_with("//") {
                    continue;
                }
                for forbidden in [
                    "crate::tracking",
                    "crate::velocity",
                    "super::tracking",
                    "super::velocity",
                ] {
                    assert!(
                        !code.contains(forbidden),
                        "{}:{} must not reference `{forbidden}`",
                        path.display(),
                        line_idx + 1,
                    );
                }
            }
            checked += 1;
        }
        assert!(checked > 0, "expected workflow/*.rs modules");
    }
}
