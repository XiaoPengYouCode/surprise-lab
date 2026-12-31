//! Interactive scene configuration, runtime [`InteractiveScene`], entity resolution, and
//! scene-level raycast [`RenderContext`] construction.

pub mod interactive_scene;
pub mod interactive_scene_cfg;
pub mod render_context;

pub use interactive_scene::{InteractiveScene, SceneData, SceneState};
pub use interactive_scene_cfg::{
    ArticulationCfg, InteractiveSceneCfg, ResolvedSceneEntity, RigidObjectCfg, RigidObjectShape,
    SceneEntityCfg, matches_name_pattern,
};
pub use render_context::build_scene_render_context;
