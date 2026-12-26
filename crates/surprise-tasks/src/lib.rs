//! Surprise Tasks: all concrete RL task definitions (locomotion, stairs, jump, stand-up, RMA,
//! and whole-body motion tracking), the unified task registrar, and task workflows.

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

    #[test]
    fn all_bundled_tasks_register_validate_and_clean_play_config() {
        register_all_tasks();
        let tasks = registry::list();
        assert_eq!(tasks.len(), 13);
        let unique_ids: std::collections::BTreeSet<&str> =
            tasks.iter().map(|t| t.id.as_str()).collect();
        assert_eq!(unique_ids.len(), tasks.len(), "duplicate task ids");
        for entry in tasks {
            let train_cfg = entry.build(false).expect("train cfg valid");
            let play_cfg = entry.build(true).expect("play cfg valid");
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
}
