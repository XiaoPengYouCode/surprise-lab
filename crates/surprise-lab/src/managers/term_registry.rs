//! Open, thread-safe plugin registry for `func + params` MDP term configs.
//!
//! Mirrors Isaac Lab's open callable term pattern: built-in MDP terms register via
//! `crate::envs::mdp::register_builtin_terms()` on first lookup, and downstream task plugins
//! can register custom observation, reward, termination, and command factories at runtime
//! without `surprise-lab` knowing their types.

use crate::assets::model::Model;
use crate::envs::env_view::EnvView;
use crate::envs::manager_based_rl_env_cfg::{ObservationManagerCfg, RewardTermCfg};
use crate::envs::vec_env::ObsModality;
use crate::error::{Error, Result};
use crate::managers::action_manager::ActionManager;
use crate::managers::command_manager::{CommandManager, CommandTerm};
use crate::managers::observation_manager::FusedObsEvaluator;
use crate::managers::reward_manager::{FusedRewardEvaluator, RewardFn};
use crate::managers::termination_manager::TerminationFn;
use crate::scene::InteractiveScene;
use crate::sensors::{ContactSensorMeta, ImuSensorMeta, RayCasterCameraMeta, TiledCameraMeta};
use crate::terrains::TerrainSampler;
use burn::tensor::{Device, Tensor};
use serde::de::DeserializeOwned;
use std::any::Any;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex, Once, OnceLock, PoisonError, RwLock};

/// Compiled differentiable observation term closure returning `[N, dim]`.
pub type ObsFn = Arc<dyn Fn(&EnvView<'_>) -> Result<Tensor<2>> + Send + Sync>;

/// Compiled observation VJP-dot closure returning `<obs(view), d_term>` (`[1]` scalar)
/// directly without materializing detached/constant feature blocks.
pub type ObsVjpDotFn = Arc<dyn Fn(&EnvView<'_>, Tensor<2>) -> Result<Tensor<1>> + Send + Sync>;

/// Factory closure compiling an optional [`ObsVjpDotFn`] for an observation term.
pub type ObsVjpDotCompileFn =
    Arc<dyn Fn(&CompileContext<'_>, &serde_json::Value) -> Result<ObsVjpDotFn> + Send + Sync>;

/// Factory closure compiling a reward term from JSON parameters.
///
/// Returns `(func, scale_by_dt)`.
pub type RewardCompileFn =
    Arc<dyn Fn(&CompileContext<'_>, &serde_json::Value) -> Result<(RewardFn, bool)> + Send + Sync>;

/// Factory closure attempting to compile an entire reward term list into a single fused evaluator.
pub type FusedRewardCompileFn = Arc<
    dyn Fn(&CompileContext<'_>, &[RewardTermCfg]) -> Result<Option<Arc<dyn FusedRewardEvaluator>>>
        + Send
        + Sync,
>;

/// Factory closure attempting to compile an entire observation configuration into a single fused
/// evaluator and analytical VJP backend.
pub type FusedObsCompileFn = Arc<
    dyn Fn(
            &CompileContext<'_>,
            &ObservationManagerCfg,
        ) -> Result<Option<Arc<dyn FusedObsEvaluator>>>
        + Send
        + Sync,
>;

/// Factory closure compiling a termination term from JSON parameters.
pub type TerminationCompileFn =
    Arc<dyn Fn(&CompileContext<'_>, &serde_json::Value) -> Result<TerminationFn> + Send + Sync>;

/// Factory closure compiling an observation term from JSON parameters.
///
/// Returns `(func, feature_dim)`.
pub type ObsCompileFn =
    Arc<dyn Fn(&CompileContext<'_>, &serde_json::Value) -> Result<(ObsFn, usize)> + Send + Sync>;

/// Optional factory closure computing a structured `(shape, modality)` for an observation term.
pub type ObsShapeFn = Arc<
    dyn Fn(&CompileContext<'_>, &serde_json::Value) -> Result<(Vec<usize>, ObsModality)>
        + Send
        + Sync,
>;

/// Compiled observation term bundle returned by [`compile_obs_term_full`].
pub struct CompiledObsTermMeta {
    pub func: ObsFn,
    pub vjp_dot: Option<ObsVjpDotFn>,
    pub dim: usize,
    pub shape: Vec<usize>,
    pub modality: ObsModality,
    pub needs_kinematics: bool,
}

/// Factory closure compiling a command term from JSON parameters.
pub type CommandCompileFn = Arc<
    dyn Fn(&CompileContext<'_>, &serde_json::Value) -> Result<Box<dyn CommandTerm>> + Send + Sync,
>;

/// Compile-time collector tracking canonical names of sensors referenced by active MDP terms.
///
/// Used during [`crate::envs::ManagerBasedRlEnv`] assembly to prune unreferenced sensors before
/// simulation starts with zero runtime overhead.
#[derive(Debug, Default)]
pub struct SensorUsage(Mutex<BTreeSet<String>>);

impl SensorUsage {
    #[must_use]
    pub fn new() -> Self {
        Self(Mutex::new(BTreeSet::new()))
    }

    pub fn record(&self, name: &str) {
        let mut guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        guard.insert(name.to_owned());
    }

    #[must_use]
    pub fn into_inner(self) -> BTreeSet<String> {
        self.0.into_inner().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Compile-time context passed to registered MDP term factories.
pub struct CompileContext<'a> {
    pub model: &'a Model,
    pub device: &'a Device,
    pub active_entity_name: &'a str,
    pub actions: &'a ActionManager,
    pub scene: &'a InteractiveScene,
    pub terrain: Option<&'a TerrainSampler>,
    pub commands: &'a CommandManager,
    pub dt: f64,
    /// Open extension bag allowing downstream task plugins to inject
    /// domain-specific runtime resources without coupling `surprise-lab`.
    pub extras: &'a BTreeMap<String, Arc<dyn Any + Send + Sync>>,
    /// Optional compile-time sensor usage collector (`None` for skipped groups/rewards or tests).
    pub sensor_usage: Option<&'a SensorUsage>,
}

impl<'a> CompileContext<'a> {
    /// Returns a shallow copy with [`Self::sensor_usage`] disabled (used when compiling skipped
    /// observation groups or disabled rewards so they still validate without keeping dead sensors).
    #[must_use]
    pub fn without_sensor_tracking(&self) -> Self {
        Self {
            model: self.model,
            device: self.device,
            active_entity_name: self.active_entity_name,
            actions: self.actions,
            scene: self.scene,
            terrain: self.terrain,
            commands: self.commands,
            dt: self.dt,
            extras: self.extras,
            sensor_usage: None,
        }
    }

    /// Marks `sensor_name` as actively consumed when tracking is enabled.
    pub fn record_sensor(&self, sensor_name: &str) {
        if let Some(usage) = self.sensor_usage {
            usage.record(sensor_name);
        }
    }

    /// Resolves and records an optional contact sensor (checking `default_fallback`, then default
    /// `"contact_feet"` when `sensor` is `None`).
    #[must_use]
    pub fn use_contact_if_present(
        &self,
        sensor: Option<&str>,
        default_fallback: Option<&str>,
    ) -> Option<(String, ContactSensorMeta)> {
        let resolved = match sensor {
            Some(name) => self.scene.resolve_contact(Some(name)),
            None => match default_fallback {
                Some(fb) => self
                    .scene
                    .resolve_contact(Some(fb))
                    .or_else(|| self.scene.resolve_contact(None)),
                None => self.scene.resolve_contact(None),
            },
        }?;
        self.record_sensor(resolved.0);
        Some((resolved.0.to_owned(), resolved.1))
    }

    /// Resolves and records a required contact sensor, returning [`Error::UnknownSensor`] if absent.
    pub fn require_contact(
        &self,
        sensor: Option<&str>,
        default_fallback: Option<&str>,
    ) -> Result<(String, ContactSensorMeta)> {
        self.use_contact_if_present(sensor, default_fallback)
            .ok_or_else(|| Error::UnknownSensor {
                kind: "contact sensor",
                name: sensor
                    .or(default_fallback)
                    .unwrap_or("contact_feet")
                    .to_owned(),
            })
    }

    /// Resolves and records a required frame-transformer sensor, returning `(canonical_name, num_targets)`.
    pub fn require_frame_transformer(&self, sensor: Option<&str>) -> Result<(String, usize)> {
        let (name, num_targets) =
            self.scene
                .resolve_frame_transformer(sensor)
                .ok_or_else(|| Error::UnknownSensor {
                    kind: "frame_transformer sensor",
                    name: sensor.unwrap_or("frame_transformer").to_owned(),
                })?;
        self.record_sensor(name);
        Ok((name.to_owned(), num_targets))
    }

    /// Resolves and records a required IMU sensor, returning [`Error::UnknownSensor`] if absent.
    pub fn require_imu(&self, sensor: Option<&str>) -> Result<(String, ImuSensorMeta)> {
        let (name, meta) = self
            .scene
            .resolve_imu(sensor)
            .ok_or_else(|| Error::UnknownSensor {
                kind: "imu sensor",
                name: sensor.unwrap_or("imu").to_owned(),
            })?;
        self.record_sensor(name);
        Ok((name.to_owned(), meta))
    }

    /// Resolves and records a required ray-caster sensor, returning `(canonical_name, dim)`.
    pub fn require_ray_caster(&self, sensor: Option<&str>) -> Result<(String, usize)> {
        let (name, dim) =
            self.scene
                .resolve_ray_caster(sensor)
                .ok_or_else(|| Error::UnknownSensor {
                    kind: "ray_caster sensor",
                    name: sensor.unwrap_or("ray_caster").to_owned(),
                })?;
        self.record_sensor(name);
        Ok((name.to_owned(), dim))
    }

    /// Resolves and records a required ray-caster camera sensor.
    pub fn require_ray_caster_camera(
        &self,
        sensor: Option<&str>,
    ) -> Result<(String, RayCasterCameraMeta)> {
        let (name, meta) = self
            .scene
            .resolve_ray_caster_camera(sensor)
            .ok_or_else(|| Error::UnknownSensor {
                kind: "ray_caster_camera sensor",
                name: sensor.unwrap_or("ray_caster_camera").to_owned(),
            })?;
        self.record_sensor(name);
        Ok((name.to_owned(), meta))
    }

    /// Resolves and records a required tiled camera sensor.
    pub fn require_tiled_camera(&self, sensor: Option<&str>) -> Result<(String, TiledCameraMeta)> {
        let (name, meta) =
            self.scene
                .resolve_tiled_camera(sensor)
                .ok_or_else(|| Error::UnknownSensor {
                    kind: "tiled_camera sensor",
                    name: sensor.unwrap_or("tiled_camera").to_owned(),
                })?;
        self.record_sensor(name);
        Ok((name.to_owned(), meta))
    }

    /// Retrieves a borrowed reference to a typed plugin resource stored in [`Self::extras`].
    pub fn extra_ref<T: Any + Send + Sync + 'static>(&self, key: &str) -> Result<&T> {
        let entry = self.extras.get(key).ok_or_else(|| Error::InvalidConfig {
            field: "extras",
            reason: format!("missing compile context resource `{key}`"),
        })?;
        (**entry)
            .downcast_ref::<T>()
            .ok_or_else(|| Error::InvalidConfig {
                field: "extras",
                reason: format!(
                    "compile context resource `{key}` does not match expected type `{}`",
                    std::any::type_name::<T>()
                ),
            })
    }

    /// Retrieves a cloned `Arc<T>` handle to a typed plugin resource stored in [`Self::extras`].
    pub fn extra_arc<T: Any + Send + Sync + 'static>(&self, key: &str) -> Result<Arc<T>> {
        let entry = self.extras.get(key).ok_or_else(|| Error::InvalidConfig {
            field: "extras",
            reason: format!("missing compile context resource `{key}`"),
        })?;
        Arc::downcast::<T>(Arc::clone(entry)).map_err(|_| Error::InvalidConfig {
            field: "extras",
            reason: format!(
                "compile context resource `{key}` does not match expected type `{}`",
                std::any::type_name::<T>()
            ),
        })
    }
}

/// Deserializes typed parameters for registered term `func` from a JSON value.
///
/// Treats `serde_json::Value::Null` as an empty JSON object `{}` so parameterless
/// or all-defaulted parameter structs work effortlessly.
pub fn parse_params<T: DeserializeOwned>(func: &str, params: &serde_json::Value) -> Result<T> {
    let normalized = if params.is_null() {
        serde_json::Value::Object(serde_json::Map::new())
    } else {
        params.clone()
    };
    serde_json::from_value(normalized).map_err(|err| Error::InvalidConfig {
        field: "params",
        reason: format!("invalid params for term `{func}`: {err}"),
    })
}

/// Registration entry for a reward term factory.
#[derive(Clone)]
pub struct RewardFactory {
    pub validate: fn(&serde_json::Value) -> Result<()>,
    pub compile: RewardCompileFn,
    pub needs_kinematics: bool,
}

/// Registration entry for a termination term factory.
#[derive(Clone)]
pub struct TerminationFactory {
    pub validate: fn(&serde_json::Value) -> Result<()>,
    pub compile: TerminationCompileFn,
    pub needs_kinematics: bool,
}

/// Registration entry for an observation term factory.
#[derive(Clone)]
pub struct ObsFactory {
    pub validate: fn(&serde_json::Value) -> Result<()>,
    pub compile: ObsCompileFn,
    pub needs_kinematics: bool,
}

/// Registration entry for a command term factory.
#[derive(Clone)]
pub struct CommandFactory {
    pub validate: fn(&serde_json::Value) -> Result<()>,
    pub compile: CommandCompileFn,
}

#[derive(Clone)]
struct RegisteredObsFactory {
    factory: ObsFactory,
    compile_vjp_dot: Option<ObsVjpDotCompileFn>,
    compile_shape: Option<ObsShapeFn>,
}

#[derive(Default)]
struct RegistryInner {
    rewards: HashMap<String, RewardFactory>,
    fused_rewards: Vec<FusedRewardCompileFn>,
    terminations: HashMap<String, TerminationFactory>,
    observations: HashMap<String, RegisteredObsFactory>,
    fused_observations: Vec<FusedObsCompileFn>,
    commands: HashMap<String, CommandFactory>,
}

static REGISTRY: OnceLock<RwLock<RegistryInner>> = OnceLock::new();
static BUILTIN_INIT: Once = Once::new();

fn registry() -> &'static RwLock<RegistryInner> {
    REGISTRY.get_or_init(|| RwLock::new(RegistryInner::default()))
}

fn ensure_builtins() {
    BUILTIN_INIT.call_once(|| {
        crate::envs::mdp::register_builtin_terms();
    });
}

/// Registers a reward term factory under `id`.
pub fn register_reward_term(id: &'static str, factory: RewardFactory) {
    let mut guard = registry().write().unwrap_or_else(PoisonError::into_inner);
    guard.rewards.insert(id.to_owned(), factory);
}

/// Registers an optional plugin fused-reward compiler tried across all configured reward terms.
pub fn register_fused_reward_compiler(compiler: FusedRewardCompileFn) {
    let mut guard = registry().write().unwrap_or_else(PoisonError::into_inner);
    guard.fused_rewards.push(compiler);
}

/// Registers an optional plugin fused-observation compiler tried across the configured groups.
pub fn register_fused_obs_compiler(compiler: FusedObsCompileFn) {
    let mut guard = registry().write().unwrap_or_else(PoisonError::into_inner);
    guard.fused_observations.push(compiler);
}

/// Registers a termination term factory under `id`.
pub fn register_termination_term(id: &'static str, factory: TerminationFactory) {
    let mut guard = registry().write().unwrap_or_else(PoisonError::into_inner);
    guard.terminations.insert(id.to_owned(), factory);
}

/// Registers an observation term factory under `id`.
pub fn register_obs_term(id: &'static str, factory: ObsFactory) {
    let mut guard = registry().write().unwrap_or_else(PoisonError::into_inner);
    guard.observations.insert(
        id.to_owned(),
        RegisteredObsFactory {
            factory,
            compile_vjp_dot: None,
            compile_shape: None,
        },
    );
}

/// Registers an observation term factory under `id` together with an optional [`ObsVjpDotCompileFn`]
/// fast path used during `obs_vjp` / `step_vjp` when the term has no non-linear post-clipping.
pub fn register_obs_term_with_vjp_dot(
    id: &'static str,
    factory: ObsFactory,
    compile_vjp_dot: ObsVjpDotCompileFn,
) {
    let mut guard = registry().write().unwrap_or_else(PoisonError::into_inner);
    guard.observations.insert(
        id.to_owned(),
        RegisteredObsFactory {
            factory,
            compile_vjp_dot: Some(compile_vjp_dot),
            compile_shape: None,
        },
    );
}

/// Registers an observation term factory under `id` together with a structured [`ObsShapeFn`]
/// reporting non-flat logical shapes (e.g., `[height, width]` depth images) and [`ObsModality`].
pub fn register_obs_term_with_shape(
    id: &'static str,
    factory: ObsFactory,
    compile_shape: ObsShapeFn,
) {
    let mut guard = registry().write().unwrap_or_else(PoisonError::into_inner);
    guard.observations.insert(
        id.to_owned(),
        RegisteredObsFactory {
            factory,
            compile_vjp_dot: None,
            compile_shape: Some(compile_shape),
        },
    );
}

/// Registers a command term factory under `id`.
pub fn register_command_term(id: &'static str, factory: CommandFactory) {
    let mut guard = registry().write().unwrap_or_else(PoisonError::into_inner);
    guard.commands.insert(id.to_owned(), factory);
}

/// Validates JSON parameters for a registered reward term `func`.
pub fn validate_reward_term(func: &str, params: &serde_json::Value) -> Result<()> {
    ensure_builtins();
    let validate =
        {
            let guard = registry().read().unwrap_or_else(PoisonError::into_inner);
            guard.rewards.get(func).map(|f| f.validate).ok_or_else(|| {
                Error::UnsupportedTaskTerm {
                    term: func.to_owned(),
                    family: "reward",
                }
            })?
        };
    validate(params)
}

/// Validates JSON parameters for a registered termination term `func`.
pub fn validate_termination_term(func: &str, params: &serde_json::Value) -> Result<()> {
    ensure_builtins();
    let validate = {
        let guard = registry().read().unwrap_or_else(PoisonError::into_inner);
        guard
            .terminations
            .get(func)
            .map(|f| f.validate)
            .ok_or_else(|| Error::UnsupportedTaskTerm {
                term: func.to_owned(),
                family: "termination",
            })?
    };
    validate(params)
}

/// Validates JSON parameters for a registered observation term `func`.
pub fn validate_obs_term(func: &str, params: &serde_json::Value) -> Result<()> {
    ensure_builtins();
    let validate = {
        let guard = registry().read().unwrap_or_else(PoisonError::into_inner);
        guard
            .observations
            .get(func)
            .map(|f| f.factory.validate)
            .ok_or_else(|| Error::UnsupportedTaskTerm {
                term: func.to_owned(),
                family: "observation",
            })?
    };
    validate(params)
}

/// Validates JSON parameters for a registered command term `func`.
pub fn validate_command_term(func: &str, params: &serde_json::Value) -> Result<()> {
    ensure_builtins();
    let validate = {
        let guard = registry().read().unwrap_or_else(PoisonError::into_inner);
        guard
            .commands
            .get(func)
            .map(|f| f.validate)
            .ok_or_else(|| Error::UnsupportedTaskTerm {
                term: func.to_owned(),
                family: "command",
            })?
    };
    validate(params)
}

/// Compiles a registered reward term `func`, returning `(func, scale_by_dt, needs_kinematics)`.
pub fn compile_reward_term(
    ctx: &CompileContext<'_>,
    func: &str,
    params: &serde_json::Value,
) -> Result<(RewardFn, bool, bool)> {
    ensure_builtins();
    let factory = {
        let guard = registry().read().unwrap_or_else(PoisonError::into_inner);
        guard
            .rewards
            .get(func)
            .cloned()
            .ok_or_else(|| Error::UnsupportedTaskTerm {
                term: func.to_owned(),
                family: "reward",
            })?
    };
    (factory.validate)(params)?;
    let (reward_fn, scale_by_dt) = (factory.compile)(ctx, params)?;
    Ok((reward_fn, scale_by_dt, factory.needs_kinematics))
}

/// Attempts to compile `terms` into a single fused reward evaluator / analytical VJP backend.
pub fn compile_fused_reward(
    ctx: &CompileContext<'_>,
    terms: &[RewardTermCfg],
) -> Result<Option<Arc<dyn FusedRewardEvaluator>>> {
    ensure_builtins();
    let compilers: Vec<FusedRewardCompileFn> = {
        let guard = registry().read().unwrap_or_else(PoisonError::into_inner);
        guard.fused_rewards.clone()
    };
    for compiler in compilers {
        if let Some(evaluator) = compiler(ctx, terms)? {
            return Ok(Some(evaluator));
        }
    }
    Ok(None)
}

/// Attempts to compile `cfg` into a single fused observation evaluator / analytical VJP backend.
pub fn compile_fused_obs(
    ctx: &CompileContext<'_>,
    cfg: &ObservationManagerCfg,
) -> Result<Option<Arc<dyn FusedObsEvaluator>>> {
    ensure_builtins();
    let compilers: Vec<FusedObsCompileFn> = {
        let guard = registry().read().unwrap_or_else(PoisonError::into_inner);
        guard.fused_observations.clone()
    };
    for compiler in compilers {
        if let Some(evaluator) = compiler(ctx, cfg)? {
            return Ok(Some(evaluator));
        }
    }
    Ok(None)
}

/// Compiles a registered termination term `func`, returning `(func, needs_kinematics)`.
pub fn compile_termination_term(
    ctx: &CompileContext<'_>,
    func: &str,
    params: &serde_json::Value,
) -> Result<(TerminationFn, bool)> {
    ensure_builtins();
    let factory = {
        let guard = registry().read().unwrap_or_else(PoisonError::into_inner);
        guard
            .terminations
            .get(func)
            .cloned()
            .ok_or_else(|| Error::UnsupportedTaskTerm {
                term: func.to_owned(),
                family: "termination",
            })?
    };
    (factory.validate)(params)?;
    let term_fn = (factory.compile)(ctx, params)?;
    Ok((term_fn, factory.needs_kinematics))
}

/// Compiles a registered observation term `func`, returning `(func, dim, needs_kinematics)`.
pub fn compile_obs_term(
    ctx: &CompileContext<'_>,
    func: &str,
    params: &serde_json::Value,
) -> Result<(ObsFn, usize, bool)> {
    let meta = compile_obs_term_full(ctx, func, params)?;
    Ok((meta.func, meta.dim, meta.needs_kinematics))
}

/// Compiles a registered observation term `func`, returning structured [`CompiledObsTermMeta`].
pub fn compile_obs_term_full(
    ctx: &CompileContext<'_>,
    func: &str,
    params: &serde_json::Value,
) -> Result<CompiledObsTermMeta> {
    ensure_builtins();
    let registered = {
        let guard = registry().read().unwrap_or_else(PoisonError::into_inner);
        guard
            .observations
            .get(func)
            .cloned()
            .ok_or_else(|| Error::UnsupportedTaskTerm {
                term: func.to_owned(),
                family: "observation",
            })?
    };
    (registered.factory.validate)(params)?;
    let (obs_fn, dim) = (registered.factory.compile)(ctx, params)?;
    let vjp_dot = registered
        .compile_vjp_dot
        .map(|compile_fn| compile_fn(ctx, params))
        .transpose()?;
    let (shape, modality) = match registered.compile_shape {
        Some(shape_fn) => {
            let (shape, modality) = shape_fn(ctx, params)?;
            let prod = if shape.is_empty() {
                0
            } else {
                shape.iter().copied().fold(1usize, usize::saturating_mul)
            };
            if prod != dim {
                return Err(Error::ShapeMismatch {
                    context: "observation term shape",
                    expected: format!("product == {dim}"),
                    actual: format!("{shape:?} (product {prod})"),
                });
            }
            (shape, modality)
        }
        None => (vec![dim], ObsModality::Vector),
    };
    Ok(CompiledObsTermMeta {
        func: obs_fn,
        vjp_dot,
        dim,
        shape,
        modality,
        needs_kinematics: registered.factory.needs_kinematics,
    })
}

/// Compiles a registered command term `func`.
pub fn compile_command_term(
    ctx: &CompileContext<'_>,
    func: &str,
    params: &serde_json::Value,
) -> Result<Box<dyn CommandTerm>> {
    ensure_builtins();
    let factory = {
        let guard = registry().read().unwrap_or_else(PoisonError::into_inner);
        guard
            .commands
            .get(func)
            .cloned()
            .ok_or_else(|| Error::UnsupportedTaskTerm {
                term: func.to_owned(),
                family: "command",
            })?
    };
    (factory.validate)(params)?;
    (factory.compile)(ctx, params)
}

/// Namespace facade exposing the global term registry functions as associated methods.
pub struct TermRegistry;

impl TermRegistry {
    pub fn register_reward_term(id: &'static str, factory: RewardFactory) {
        register_reward_term(id, factory);
    }

    pub fn register_termination_term(id: &'static str, factory: TerminationFactory) {
        register_termination_term(id, factory);
    }

    pub fn register_obs_term(id: &'static str, factory: ObsFactory) {
        register_obs_term(id, factory);
    }

    pub fn register_obs_term_with_vjp_dot(
        id: &'static str,
        factory: ObsFactory,
        compile_vjp_dot: ObsVjpDotCompileFn,
    ) {
        register_obs_term_with_vjp_dot(id, factory, compile_vjp_dot);
    }

    pub fn register_obs_term_with_shape(
        id: &'static str,
        factory: ObsFactory,
        compile_shape: ObsShapeFn,
    ) {
        register_obs_term_with_shape(id, factory, compile_shape);
    }

    pub fn register_command_term(id: &'static str, factory: CommandFactory) {
        register_command_term(id, factory);
    }

    pub fn validate_reward_term(func: &str, params: &serde_json::Value) -> Result<()> {
        validate_reward_term(func, params)
    }

    pub fn validate_termination_term(func: &str, params: &serde_json::Value) -> Result<()> {
        validate_termination_term(func, params)
    }

    pub fn validate_obs_term(func: &str, params: &serde_json::Value) -> Result<()> {
        validate_obs_term(func, params)
    }

    pub fn validate_command_term(func: &str, params: &serde_json::Value) -> Result<()> {
        validate_command_term(func, params)
    }

    pub fn compile_reward_term(
        ctx: &CompileContext<'_>,
        func: &str,
        params: &serde_json::Value,
    ) -> Result<(RewardFn, bool, bool)> {
        compile_reward_term(ctx, func, params)
    }

    pub fn compile_termination_term(
        ctx: &CompileContext<'_>,
        func: &str,
        params: &serde_json::Value,
    ) -> Result<(TerminationFn, bool)> {
        compile_termination_term(ctx, func, params)
    }

    pub fn compile_obs_term(
        ctx: &CompileContext<'_>,
        func: &str,
        params: &serde_json::Value,
    ) -> Result<(ObsFn, usize, bool)> {
        compile_obs_term(ctx, func, params)
    }

    pub fn compile_obs_term_full(
        ctx: &CompileContext<'_>,
        func: &str,
        params: &serde_json::Value,
    ) -> Result<CompiledObsTermMeta> {
        compile_obs_term_full(ctx, func, params)
    }

    pub fn compile_command_term(
        ctx: &CompileContext<'_>,
        func: &str,
        params: &serde_json::Value,
    ) -> Result<Box<dyn CommandTerm>> {
        compile_command_term(ctx, func, params)
    }
}
