//! Locomotion / stairs observation terms (`"velocity::gait_phase"`) registered into
//! [`surprise_lab::managers::TermRegistry`].

use crate::velocity::mdp::commands::GaitPhaseCommand;
use burn::tensor::Tensor;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use surprise_lab::envs::ObsTermCfg;
use surprise_lab::envs::mdp::commands::UniformVelocityCommand;
use surprise_lab::managers::{ObsFactory, parse_params, register_obs_term};
use surprise_lab::utils::geometry::{cat, part};
use surprise_lab::{Error as LabError, Result as LabResult};

/// Registry function ID for 2-dim gait clock `[sin(2*pi*phi)*m, cos(2*pi*phi)*m]` observation.
pub const FUNC_GAIT_PHASE: &str = "velocity::gait_phase";

/// Parameters for `"velocity::gait_phase"` observation.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GaitPhaseObsParams {
    #[serde(default)]
    pub command_name: Option<String>,
    #[serde(default)]
    pub velocity_command_name: Option<String>,
}

/// Builds an [`ObsTermCfg`] for `"velocity::gait_phase"`.
#[must_use]
pub fn gait_phase(
    name: impl Into<String>,
    command_name: Option<String>,
    velocity_command_name: Option<String>,
) -> ObsTermCfg {
    crate::velocity::mdp::register_terms();
    ObsTermCfg::new(
        name,
        FUNC_GAIT_PHASE,
        serde_json::json!({
            "command_name": command_name,
            "velocity_command_name": velocity_command_name,
        }),
    )
}

pub(crate) fn register_terms() {
    register_obs_term(
        FUNC_GAIT_PHASE,
        ObsFactory {
            validate: |raw| -> LabResult<()> {
                let p: GaitPhaseObsParams = parse_params(FUNC_GAIT_PHASE, raw)?;
                if let Some(name) = &p.command_name
                    && name.trim().is_empty()
                {
                    return Err(LabError::InvalidConfig {
                        field: "observations.gait_phase.command_name",
                        reason: "command_name must be non-empty when specified".into(),
                    });
                }
                if let Some(name) = &p.velocity_command_name
                    && name.trim().is_empty()
                {
                    return Err(LabError::InvalidConfig {
                        field: "observations.gait_phase.velocity_command_name",
                        reason: "velocity_command_name must be non-empty when specified".into(),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: GaitPhaseObsParams = parse_params(FUNC_GAIT_PHASE, raw)?;
                if let Some(name) = &p.command_name {
                    let _ = ctx.commands.get::<GaitPhaseCommand>(name)?;
                }
                if let Some(name) = &p.velocity_command_name {
                    let _ = ctx.commands.get::<UniformVelocityCommand>(name)?;
                }
                let cmd_name = p.command_name;
                let vel_name = p.velocity_command_name;
                Ok((
                    Arc::new(move |view| {
                        let gait = match cmd_name.as_deref() {
                            Some(name) => Some(view.command::<GaitPhaseCommand>(name)?),
                            None => view.first_command::<GaitPhaseCommand>(),
                        };
                        let Some(gait) = gait else {
                            return Ok(Tensor::zeros([view.num_envs(), 2], view.device));
                        };
                        let vel_cmd = match vel_name.as_deref() {
                            Some(name) => Some(view.command::<UniformVelocityCommand>(name)?),
                            None => view.first_command::<UniformVelocityCommand>(),
                        };
                        let moving = match vel_cmd {
                            Some(vc) => {
                                let cmd = vc.commands();
                                let lin_sq = part(cmd, 0, 2).square().sum_dim(1);
                                let ang_sq = part(cmd, 2, 1).square();
                                (lin_sq + ang_sq * 0.25).greater_elem(0.01).float()
                            }
                            None => Tensor::ones([view.num_envs(), 1], view.device),
                        };
                        let angle = gait
                            .phase()
                            .clone()
                            .unsqueeze_dim::<2>(1)
                            .mul_scalar(std::f64::consts::TAU);
                        let s = angle.clone().sin() * moving.clone();
                        let c = angle.cos() * moving;
                        Ok(cat(vec![s, c]))
                    }),
                    2,
                ))
            }),
            needs_kinematics: false,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::velocity::mdp::commands::GaitPhaseCommandParams;
    use burn::tensor::{Device, TensorData};
    use std::collections::BTreeMap;
    use surprise_kernel::random::Key;
    use surprise_lab::assets::Model;
    use surprise_lab::envs::mdp::commands::VelocityCommandParams;
    use surprise_lab::envs::{EnvState, EnvView, Mode};
    use surprise_lab::managers::action_cfg::ActionManagerCfg;
    use surprise_lab::managers::command_manager::{CommandSnapshot, CommandTerm};
    use surprise_lab::managers::term_registry::{
        CompileContext, compile_obs_term, validate_obs_term,
    };
    use surprise_lab::managers::{ActionManager, CommandManager};
    use surprise_lab::scene::{InteractiveScene, InteractiveSceneCfg};
    use surprise_lab::utils::geometry::Kinematics;

    #[test]
    fn gait_phase_obs_compiles_evaluates_and_validates() -> LabResult<()> {
        crate::velocity::mdp::register_terms();
        let d = Device::flex();
        let model = Model::new()?;
        let dt = 0.02_f64;
        let nj = model.joints();
        let nq = model.qpos();
        let nv = model.qvel();

        let mut vel_cmd = UniformVelocityCommand::new(
            VelocityCommandParams {
                lin_vel_x: [0.0, 1.0],
                lin_vel_y: [0.0, 0.0],
                ang_vel_z: [0.0, 0.0],
                resample_prob: 0.0,
                standing_prob: 0.0,
            },
            &d,
        )?;
        // w0: moving forward (+0.5 m/s), w1: standing (0.0 m/s -> gated to [0, 0])
        vel_cmd.set_commands(Tensor::from_data(
            TensorData::new(vec![0.5_f32, 0.0, 0.0, 0.0, 0.0, 0.0], [2, 3]),
            &d,
        ))?;
        let gait_base = GaitPhaseCommand::new(GaitPhaseCommandParams::default(), dt, &d)?;
        let phase_snap: CommandSnapshot = Box::new(
            Tensor::<1>::from_data(TensorData::new(vec![0.25_f32, 0.25], [2]), &d).inner(),
        );
        let gait_cmd = gait_base.clone_with_snapshot(&phase_snap)?;

        let mut commands = CommandManager::new();
        commands.insert("base_velocity", Box::new(vel_cmd));
        commands.insert("gait_phase", gait_cmd);
        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let scene =
            InteractiveScene::compile(&InteractiveSceneCfg::default(), &model, None, None, dt, &d)?;
        let extras = BTreeMap::new();
        let ctx = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            scene: &scene,
            terrain: None,
            commands: &commands,
            dt,
            extras: &extras,
            sensor_usage: None,
        };

        let q = Tensor::zeros([2, nq], &d);
        let v = Tensor::zeros([2, nv], &d);
        let act = Tensor::zeros([2, actions.action_dim()], &d);
        let ctrl = Tensor::zeros([2, actions.num_actuators()], &d);
        let state = EnvState {
            qpos: q,
            qvel: v.clone(),
            warm: v,
            previous: act.clone(),
            prev_previous: act.clone(),
            friction: Tensor::ones([2], &d),
            com: Tensor::zeros([2, 3], &d),
            bias: Tensor::zeros([2, nj], &d),
            terrain_tiles: vec![0; 2],
            steps: Tensor::zeros([2], &d),
        };
        let kin = Kinematics::new(&model, &d)?;
        let view = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            dt,
            1,
            &state,
            &state,
            &act,
            &ctrl,
            &actions,
            &commands,
            None,
            None,
            Key::seed(1),
            &[],
            None,
            None,
            &kin,
        );

        let params = serde_json::json!({});
        validate_obs_term(FUNC_GAIT_PHASE, &params)?;
        assert!(
            validate_obs_term(FUNC_GAIT_PHASE, &serde_json::json!({"command_name": "  "})).is_err(),
            "blank command_name must fail"
        );
        assert!(
            validate_obs_term(
                FUNC_GAIT_PHASE,
                &serde_json::json!({"velocity_command_name": ""})
            )
            .is_err(),
            "empty velocity_command_name must fail"
        );
        let (obs_fn, dim, needs_kin) = compile_obs_term(&ctx, FUNC_GAIT_PHASE, &params)?;
        assert_eq!(dim, 2);
        assert!(!needs_kin);
        let out = obs_fn(&view)?.try_into_data()?.try_into_vec_as::<f32>()?;
        // phi = 0.25 -> sin(pi/2) = 1, cos(pi/2) = 0 for moving w0; [0, 0] for standing w1.
        assert!((out[0] - 1.0).abs() < 1e-5 && out[1].abs() < 1e-5);
        assert!(out[2].abs() < 1e-5 && out[3].abs() < 1e-5);
        assert!(matches!(
            validate_obs_term("lab::gait_phase", &params),
            Err(LabError::UnsupportedTaskTerm { .. })
        ));
        Ok(())
    }
}
