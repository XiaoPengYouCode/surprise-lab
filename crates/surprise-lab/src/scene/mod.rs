//! Interactive scene configuration, multi-entity [`compiler`], runtime [`InteractiveScene`] +
//! entity views, entity resolution, and scene-level raycast [`RenderContext`] construction.

pub mod compiler;
pub mod entities;
pub mod interactive_scene;
pub mod interactive_scene_cfg;
pub mod render_context;

pub use compiler::inject_scene_entities;
pub use entities::{
    ArticulationState, ArticulationView, EntitySlice, RigidObjectState, RigidObjectView,
    SceneEntitiesState,
};
pub use interactive_scene::{InteractiveScene, SceneData, SceneState};
pub use interactive_scene_cfg::{
    ArticulationCfg, InteractiveSceneCfg, ResolvedSceneEntity, RigidObjectCfg, RigidObjectShape,
    SceneEntityCfg, matches_name_pattern,
};
pub use render_context::{
    SCENE_GROUP_ROBOT, SCENE_GROUP_STATIC, SCENE_GROUP_TERRAIN, build_scene_render_context,
    build_scene_render_context_with_robot,
};
