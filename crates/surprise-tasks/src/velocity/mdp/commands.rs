//! Locomotion / stairs command generators (`GaitPhaseCommand`) registered into
//! [`surprise_lab::managers::TermRegistry`].

use burn::tensor::{Bool, Device, Tensor};
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::sync::Arc;
use surprise_kernel::random::{Key, Keys};
use surprise_lab::assets::Model;
use surprise_lab::envs::{CommandTermCfg, Mode};
use surprise_lab::managers::{
    CommandFactory, CommandResetPose, CommandSnapshot, CommandTerm, parse_params,
    register_command_term,
};
use surprise_lab::utils::geometry::part;
use surprise_lab::{Error as LabError, Result as LabResult};

/// Registry function ID for [`GaitPhaseCommand`].
pub const FUNC_GAIT_PHASE: &str = "velocity::gait_phase";

fn default_gait_frequency() -> f64 {
    1.25
}

fn default_gait_stance_ratio() -> f64 {
    0.55
}

fn default_gait_phase_offset() -> f64 {
    0.5
}

fn default_gait_min_frequency() -> f64 {
    0.65
}

fn default_gait_max_frequency() -> f64 {
    1.15
}

/// Typed parameters for [`GaitPhaseCommand`] (`"velocity::gait_phase"`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GaitPhaseCommandParams {
    #[serde(default = "default_gait_frequency")]
    pub frequency: f64,
    #[serde(default = "default_gait_stance_ratio")]
    pub stance_ratio: f64,
    #[serde(default = "default_gait_phase_offset")]
    pub phase_offset: f64,
    /// Optional nominal half-cycle step length (m) for velocity-adaptive gait frequency:
    /// `f = clamp(v_eff / (2 * step_length), min_frequency, max_frequency)`.
    /// When `None`, uses fixed `frequency`.
    #[serde(default)]
    pub adaptive_step_length: Option<f64>,
    #[serde(default = "default_gait_min_frequency")]
    pub min_frequency: f64,
    #[serde(default = "default_gait_max_frequency")]
    pub max_frequency: f64,
}

impl Default for GaitPhaseCommandParams {
    fn default() -> Self {
        Self {
            frequency: default_gait_frequency(),
            stance_ratio: default_gait_stance_ratio(),
            phase_offset: default_gait_phase_offset(),
            adaptive_step_length: None,
            min_frequency: default_gait_min_frequency(),
            max_frequency: default_gait_max_frequency(),
        }
    }
}

impl GaitPhaseCommandParams {
    pub fn validate(&self) -> LabResult<()> {
        if !self.frequency.is_finite() || self.frequency <= 0.0 {
            return Err(LabError::InvalidConfig {
                field: "commands.gait_phase.frequency",
                reason: format!("frequency must be finite and > 0, got {}", self.frequency),
            });
        }
        if !self.stance_ratio.is_finite() || self.stance_ratio <= 0.0 || self.stance_ratio >= 1.0 {
            return Err(LabError::InvalidConfig {
                field: "commands.gait_phase.stance_ratio",
                reason: format!("stance_ratio must be in (0, 1), got {}", self.stance_ratio),
            });
        }
        if !self.phase_offset.is_finite() || self.phase_offset < 0.0 || self.phase_offset >= 1.0 {
            return Err(LabError::InvalidConfig {
                field: "commands.gait_phase.phase_offset",
                reason: format!("phase_offset must be in [0, 1), got {}", self.phase_offset),
            });
        }
        if let Some(step_len) = self.adaptive_step_length {
            if !step_len.is_finite() || step_len <= 0.0 {
                return Err(LabError::InvalidConfig {
                    field: "commands.gait_phase.adaptive_step_length",
                    reason: format!("adaptive_step_length must be finite and > 0, got {step_len}"),
                });
            }
            if !self.min_frequency.is_finite() || self.min_frequency <= 0.0 {
                return Err(LabError::InvalidConfig {
                    field: "commands.gait_phase.min_frequency",
                    reason: format!(
                        "min_frequency must be finite and > 0, got {}",
                        self.min_frequency
                    ),
                });
            }
            if !self.max_frequency.is_finite() || self.max_frequency < self.min_frequency {
                return Err(LabError::InvalidConfig {
                    field: "commands.gait_phase.max_frequency",
                    reason: format!(
                        "max_frequency ({}) must be finite and >= min_frequency ({})",
                        self.max_frequency, self.min_frequency
                    ),
                });
            }
        }
        Ok(())
    }
}

/// Periodic / velocity-adaptive gait phase clock generator (`"velocity::gait_phase"`).
#[derive(Clone)]
pub struct GaitPhaseCommand {
    cfg: GaitPhaseCommandParams,
    dt: f64,
    phase: Tensor<1>,
}

impl GaitPhaseCommand {
    pub fn new(cfg: GaitPhaseCommandParams, dt: f64, device: &Device) -> LabResult<Self> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            dt,
            phase: Tensor::zeros([1], device),
        })
    }

    #[must_use]
    pub fn phase(&self) -> &Tensor<1> {
        &self.phase
    }

    #[must_use]
    pub fn params(&self) -> GaitPhaseCommandParams {
        self.cfg
    }

    /// Computes per-world effective gait frequency `[N]` (Hz) for a 3-col velocity command
    /// `[vx, vy, wz]`. Falls back to constant `self.cfg.frequency` when `adaptive_step_length`
    /// is `None`.
    #[must_use]
    pub fn effective_frequency(&self, vel: &Tensor<2>) -> Tensor<1> {
        let [n, _] = vel.dims();
        let dev = vel.device();
        let Some(step_len) = self.cfg.adaptive_step_length else {
            return Tensor::full([n], self.cfg.frequency, &dev);
        };
        let lin_sq = part(vel, 0, 2).square().sum_dim(1).squeeze_dim::<1>(1);
        let ang_sq = part(vel, 2, 1).square().squeeze_dim::<1>(1);
        let v_eff = (lin_sq + ang_sq * 0.25 + 1e-8).sqrt();
        (v_eff / (2.0 * step_len)).clamp(self.cfg.min_frequency, self.cfg.max_frequency)
    }
}

impl CommandTerm for GaitPhaseCommand {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn reset_all(
        &mut self,
        num_envs: usize,
        _model: &Model,
        mode: Mode,
        _scale: f32,
        key: Key,
        device: &Device,
    ) -> LabResult<Option<CommandResetPose>> {
        self.phase = match mode {
            Mode::Train => {
                let keys = Keys::root(key, device).split(num_envs)?;
                keys.child(0)?.uniform(1)?.squeeze_dim::<1>(1)
            }
            Mode::Eval => Tensor::zeros([num_envs], device),
        };
        Ok(None)
    }

    fn reset_masked(
        &mut self,
        mask: &Tensor<1, Bool>,
        _done_vec: &[bool],
        _model: &Model,
        mode: Mode,
        _scale: f32,
        key: Key,
        device: &Device,
    ) -> LabResult<Option<CommandResetPose>> {
        let [n] = mask.dims();
        let fresh = match mode {
            Mode::Train => {
                let keys = Keys::root(key, device).split(n)?;
                keys.child(0)?.uniform(1)?.squeeze_dim::<1>(1)
            }
            Mode::Eval => Tensor::zeros([n], device),
        };
        self.phase = self.phase.clone().mask_where(mask.clone(), fresh);
        Ok(None)
    }

    fn step(
        &mut self,
        done: &Tensor<1, Bool>,
        _mode: Mode,
        _scale: f32,
        _key: Key,
        _device: &Device,
    ) -> LabResult<()> {
        let dphi = self.cfg.frequency * self.dt;
        let next = self.phase.clone() + dphi;
        let wrapped = next.clone() - next.int().float();
        self.phase = wrapped.mask_where(done.clone(), self.phase.clone());
        Ok(())
    }

    fn step_with_commands(
        &mut self,
        done: &Tensor<1, Bool>,
        mode: Mode,
        scale: f32,
        key: Key,
        device: &Device,
        peer_commands: &std::collections::BTreeMap<String, Tensor<2>>,
    ) -> LabResult<()> {
        if self.cfg.adaptive_step_length.is_none() {
            return self.step(done, mode, scale, key, device);
        }
        let vel = peer_commands
            .get("base_velocity")
            .filter(|t| t.dims()[1] >= 3)
            .or_else(|| peer_commands.values().find(|t| t.dims()[1] == 3));
        let Some(vel) = vel else {
            return self.step(done, mode, scale, key, device);
        };
        let dphi = self.effective_frequency(vel) * self.dt;
        let next = self.phase.clone() + dphi;
        let wrapped = next.clone() - next.int().float();
        self.phase = wrapped.mask_where(done.clone(), self.phase.clone());
        Ok(())
    }

    fn snapshot(&self) -> CommandSnapshot {
        Box::new(self.phase.clone().inner())
    }

    fn clone_with_snapshot(&self, snapshot: &CommandSnapshot) -> LabResult<Box<dyn CommandTerm>> {
        let saved = snapshot
            .downcast_ref::<Tensor<1>>()
            .ok_or_else(|| LabError::Invalid("invalid GaitPhaseCommand snapshot type".into()))?;
        Ok(Box::new(Self {
            cfg: self.cfg,
            dt: self.dt,
            phase: saved.clone(),
        }))
    }

    fn supports_gpu_splice(&self) -> bool {
        true
    }

    fn splice_from_snapshot(
        &mut self,
        mask: &Tensor<1, Bool>,
        snapshot: &CommandSnapshot,
        _device: &Device,
    ) -> LabResult<bool> {
        let saved = snapshot
            .downcast_ref::<Tensor<1>>()
            .ok_or_else(|| LabError::Invalid("invalid GaitPhaseCommand snapshot type".into()))?;
        self.phase = self.phase.clone().mask_where(mask.clone(), saved.clone());
        Ok(true)
    }
}

/// Builds a [`CommandTermCfg`] for [`GaitPhaseCommand`] (`"velocity::gait_phase"`).
#[must_use]
pub fn gait_phase(name: impl Into<String>, params: GaitPhaseCommandParams) -> CommandTermCfg {
    crate::velocity::mdp::register_terms();
    CommandTermCfg::new(
        name,
        FUNC_GAIT_PHASE,
        serde_json::to_value(params).unwrap_or_else(|_| serde_json::json!({})),
    )
}

pub(crate) fn register_terms() {
    register_command_term(
        FUNC_GAIT_PHASE,
        CommandFactory {
            validate: |raw| {
                let p: GaitPhaseCommandParams = parse_params(FUNC_GAIT_PHASE, raw)?;
                p.validate()
            },
            compile: Arc::new(|ctx, raw| {
                let p: GaitPhaseCommandParams = parse_params(FUNC_GAIT_PHASE, raw)?;
                Ok(Box::new(GaitPhaseCommand::new(p, ctx.dt, ctx.device)?))
            }),
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;
    use surprise_lab::envs::mdp::commands::{UniformVelocityCommand, VelocityCommandParams};
    use surprise_lab::managers::CommandManager;
    use surprise_lab::managers::term_registry::validate_command_term;

    #[test]
    fn adaptive_gait_phase_scales_frequency_with_velocity() -> LabResult<()> {
        let d = Device::flex();
        let model = Model::new()?;
        let dt = 0.02_f64;
        let mut mgr = CommandManager::new();
        mgr.insert(
            "base_velocity",
            Box::new(UniformVelocityCommand::new(
                VelocityCommandParams {
                    lin_vel_x: [-0.3, 1.0],
                    lin_vel_y: [-0.3, 0.3],
                    ang_vel_z: [-0.8, 0.8],
                    resample_prob: 0.0,
                    standing_prob: 0.0,
                },
                &d,
            )?),
        );
        mgr.insert(
            "gait_phase",
            Box::new(GaitPhaseCommand::new(
                GaitPhaseCommandParams {
                    frequency: 0.85,
                    stance_ratio: 0.55,
                    phase_offset: 0.5,
                    adaptive_step_length: Some(0.33),
                    min_frequency: 0.65,
                    max_frequency: 1.15,
                },
                dt,
                &d,
            )?),
        );
        mgr.reset_all(5, &model, Mode::Eval, 1.0, Key::seed(7), &d)?;
        let v_data: Vec<f32> = vec![
            0.0, 0.0, 0.0, // clamped to min 0.65 Hz
            0.40, 0.0, 0.0, // 0.40 / 0.66 = 0.606 -> clamped to 0.65 Hz
            0.55, 0.0, 0.0, // 0.55 / 0.66 = 0.8333 Hz
            0.75, 0.0, 0.0, // 0.75 / 0.66 = 1.1364 Hz
            1.20, 0.0, 0.0, // clamped to max 1.15 Hz
        ];
        mgr.get_mut::<UniformVelocityCommand>("base_velocity")?
            .set_commands(Tensor::from_data(TensorData::new(v_data, [5, 3]), &d))?;
        let done = Tensor::<1, Bool>::from_data(TensorData::new(vec![false; 5], [5]), &d);
        mgr.step(&done, Mode::Eval, 1.0, Key::seed(9), &d)?;

        let phases = mgr
            .get::<GaitPhaseCommand>("gait_phase")?
            .phase()
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let expected_freqs = [0.65_f64, 0.65, 0.55 / 0.66, 0.75 / 0.66, 1.15];
        for (i, &ef) in expected_freqs.iter().enumerate() {
            let expected_phi = (ef * dt) as f32;
            assert!(
                (phases[i] - expected_phi).abs() < 1e-5,
                "world {i}: expected phase {expected_phi}, got {}",
                phases[i]
            );
        }
        Ok(())
    }

    #[test]
    fn gait_phase_registers_under_velocity_namespace() -> LabResult<()> {
        use std::collections::BTreeMap;
        use surprise_lab::managers::ActionManager;
        use surprise_lab::managers::action_cfg::ActionManagerCfg;
        use surprise_lab::managers::term_registry::{CompileContext, compile_command_term};
        use surprise_lab::sensors::{SensorManager, SensorManagerCfg};

        crate::velocity::mdp::register_terms();
        let d = Device::flex();
        let model = Model::new()?;
        let dt = 0.02_f64;
        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let sensors = SensorManager::compile(&SensorManagerCfg::default(), &model, None, dt, &d)?;
        let commands = CommandManager::new();
        let extras = BTreeMap::new();
        let ctx = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            sensors: &sensors,
            terrain: None,
            commands: &commands,
            dt,
            extras: &extras,
        };
        let params = serde_json::to_value(GaitPhaseCommandParams::default()).unwrap();
        validate_command_term(FUNC_GAIT_PHASE, &params)?;
        let compiled = compile_command_term(&ctx, FUNC_GAIT_PHASE, &params)?;
        assert!(compiled.as_any().is::<GaitPhaseCommand>());
        assert!(matches!(
            validate_command_term("lab::gait_phase", &params),
            Err(LabError::UnsupportedTaskTerm { .. })
        ));
        Ok(())
    }
}
