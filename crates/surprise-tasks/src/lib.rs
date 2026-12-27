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
