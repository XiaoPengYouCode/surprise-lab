//! `Surprise-Stairs-Perceptive-v0`: zero-mocap perceptive stairs locomotion with depth camera CNN
//! + GRU actor and BoxTerrain stairs.

use crate::registry;
use crate::velocity::cfg::{
    LocomotionCommandsCfg, LocomotionRewardsCfg, LocomotionTerminationsCfg,
    LocomotionVelocityEnvCfg,
};
use surprise_lab::envs::manager_based_rl_env_cfg::{
    EventManagerCfg, EventMode, EventTerm, EventTermCfg, JointMask, ObsGroupCfg,
    ObservationManagerCfg, PushGate, SimCfg, WeightedTerm,
};
use surprise_lab::envs::mdp;
use surprise_lab::envs::mdp::commands::{GaitPhaseCommandParams, VelocityCommandParams};
use surprise_lab::envs::mdp::rewards::{
    BaseHeightAboveSupportParams, FootImpactVelParams, FootUnsafeEdgeParams,
    GaitPhaseClearanceParams, GaitPhaseContactParams, GaitStepOverParams, IdlePenaltyParams,
    TrackCarrotParams, TrackVelParams, UndesiredContactsParams,
};
use surprise_lab::managers::action_cfg::ActionManagerCfg;
use surprise_lab::managers::curriculum_cfg::CurriculumManagerCfg;
use surprise_lab::managers::metrics_cfg::MetricsManagerCfg;
use surprise_lab::scene::{InteractiveSceneCfg, SceneEntityCfg};
use surprise_lab::sensors::{
    CameraDataType, CameraOffsetCfg, DepthClippingBehavior, GridOrdering, GridPatternCfg,
    OffsetCfg, PinholeCameraPatternCfg, RayAlignment, RayCasterCameraCfg, RayCasterCfg,
    RayCasterTarget, RayPatternCfg, SensorManagerCfg,
};
use surprise_lab::terrains::TerrainCfg;
use surprise_rl::config::{ArchCfg, CriticCfg, RunnerCfg};
use surprise_rl::{LrScheduleCfg, OBS_CRITIC, OBS_DEPTH, OBS_POLICY};

pub const TASK_ID: &str = "Surprise-Stairs-Perceptive-v0";

#[must_use]
pub fn env_cfg() -> LocomotionVelocityEnvCfg {
    let sim = SimCfg::default();
    let policy_terms = vec![
        mdp::observations::projected_gravity("projected_gravity").with_noise(0.05),
        mdp::observations::base_ang_vel("base_ang_vel", 0.5).with_noise(0.10),
        mdp::observations::joint_pos_rel("joint_pos", JointMask::PositionOnly).with_noise(0.01),
        mdp::observations::joint_vel("joint_vel", 0.2, JointMask::All).with_noise(0.10),
        mdp::observations::last_action("last_action"),
        mdp::observations::velocity_command("velocity_command", None),
        mdp::observations::gait_phase("gait_phase", None, None),
    ];
    let depth_terms = vec![
        mdp::observations::ray_caster_camera_depth(
            "depth_front",
            false,
            Some("depth_front".into()),
        )
        .with_scale(0.25)
        .with_clip(0.0, 1.0),
    ];
    let critic_terms = vec![
        mdp::observations::projected_gravity("projected_gravity"),
        mdp::observations::base_ang_vel("base_ang_vel", 0.5),
        mdp::observations::joint_pos_rel("joint_pos", JointMask::PositionOnly),
        mdp::observations::joint_vel("joint_vel", 0.2, JointMask::All),
        mdp::observations::last_action("last_action"),
        mdp::observations::velocity_command("velocity_command", None),
        mdp::observations::base_lin_vel("base_lin_vel", 1.0),
        mdp::observations::root_height("root_height"),
        mdp::observations::domain_context("domain_context"),
        mdp::observations::gait_phase("gait_phase", None, None),
        mdp::observations::ray_caster_height_scan(
            "terrain_scan",
            0.75,
            Some("terrain_scan".into()),
        )
        .with_clip(-1.5, 1.5),
    ];
    let mut events = EventManagerCfg::standard_reset_dr();
    events.upsert(EventTermCfg::new(
        "push_robot",
        EventMode::Interval {
            prob_per_step: 0.008,
        },
        EventTerm::PushRobot {
            lin_vel: [0.40, 0.40, 0.08],
            ang_vel: [0.35, 0.35, 0.40],
            gate: PushGate::UprightGrounded {
                min_up_z: 0.80,
                min_z: 0.10,
                max_z: 1.50,
            },
        },
    ));
    LocomotionVelocityEnvCfg {
        task_id: TASK_ID.into(),
        sim,
        scene: InteractiveSceneCfg::default(),
        terrain: TerrainCfg::stairs_locomotion(),
        actions: ActionManagerCfg::model_default(),
        sensors: SensorManagerCfg::standard_locomotion()
            .with_illegal_contact(1.0)
            .ray_caster_camera(
                "depth_front",
                RayCasterCameraCfg {
                    body_name: None,
                    camera_name: Some("d435_depth".into()),
                    offset: CameraOffsetCfg::default(),
                    pattern: PinholeCameraPatternCfg {
                        focal_length: 1.0,
                        horizontal_aperture: 1.865_03,
                        vertical_aperture: Some(1.085_911),
                        horizontal_aperture_offset: 0.0,
                        vertical_aperture_offset: 0.0,
                        height: 48,
                        width: 64,
                    },
                    data_types: vec![CameraDataType::DistanceToImagePlane],
                    min_distance: 0.30,
                    max_distance: 4.0,
                    depth_clipping_behavior: DepthClippingBehavior::Max,
                    drift_range: [-0.02, 0.02],
                    rot_noise_deg: [1.5, 2.0, 1.5],
                    depth_noise: 0.015,
                    dropout_prob: 0.03,
                    delay_steps: 1,
                    update_period: 0.04,
                    exclude_self_body: true,
                    target: RayCasterTarget::TerrainAndStatic,
                },
            )
            .ray_caster(
                "terrain_scan",
                RayCasterCfg {
                    body_name: None,
                    camera_name: None,
                    offset: OffsetCfg {
                        pos: [0.25, 0.0, 0.0],
                        rot: [1.0, 0.0, 0.0, 0.0],
                    },
                    ray_alignment: RayAlignment::Yaw,
                    pattern: RayPatternCfg::Grid(GridPatternCfg {
                        resolution: 0.16,
                        size: [1.6, 0.96],
                        direction: [0.0, 0.0, -1.0],
                        ordering: GridOrdering::Xy,
                    }),
                    max_distance: 5.0,
                    drift_range: [0.0, 0.0],
                    update_period: 0.0,
                    exclude_self_body: true,
                    compute_normals: false,
                    target: RayCasterTarget::TerrainAndStatic,
                },
            ),
        commands: LocomotionCommandsCfg {
            base_velocity: Some(VelocityCommandParams {
                lin_vel_x: [-0.3, 1.0],
                lin_vel_y: [-0.3, 0.3],
                ang_vel_z: [-0.8, 0.8],
                resample_prob: 0.003,
                standing_prob: 0.15,
            }),
            gait_phase: Some(GaitPhaseCommandParams {
                frequency: 0.85,
                stance_ratio: 0.55,
                phase_offset: 0.5,
                adaptive_step_length: Some(0.33),
                min_frequency: 0.65,
                max_frequency: 1.15,
            }),
            ..Default::default()
        },
        observations: ObservationManagerCfg {
            enable_corruption: true,
            groups: vec![
                ObsGroupCfg {
                    name: OBS_POLICY.into(),
                    history_len: 1,
                    enable_corruption: true,
                    terms: policy_terms,
                },
                ObsGroupCfg {
                    name: OBS_DEPTH.into(),
                    history_len: 1,
                    enable_corruption: true,
                    terms: depth_terms,
                },
                ObsGroupCfg {
                    name: OBS_CRITIC.into(),
                    history_len: 1,
                    enable_corruption: false,
                    terms: critic_terms,
                },
            ],
        },
        events,
        rewards: LocomotionRewardsCfg {
            track_lin_vel_xy: Some(WeightedTerm::new(
                2.5,
                TrackVelParams {
                    std: 0.35,
                    command_name: None,
                },
            )),
            track_ang_vel_z: Some(WeightedTerm::new(
                2.0,
                TrackVelParams {
                    std: 0.45,
                    command_name: None,
                },
            )),
            alive: Some(0.3),
            flat_orientation: Some(-1.0),
            lin_vel_z: Some(-0.5),
            ang_vel_xy: Some(-0.05),
            action_smoothness: Some(-1.5),
            torque_l2: Some(-2.0e-4),
            joint_acc_l2: Some(-7.0e-6),
            joint_limit: Some(-5.0),
            undesired_contacts: Some(WeightedTerm::new(
                -1.0,
                UndesiredContactsParams {
                    force_threshold: 1.0,
                    sensor: Some("contact_illegal".into()),
                },
            )),
            extra: vec![
                mdp::rewards::base_height_above_support(
                    "base_height",
                    1.5,
                    BaseHeightAboveSupportParams {
                        target_z: 0.0,
                        std: 0.12,
                        contact_height: 0.025,
                        contact_temp: 0.01,
                    },
                ),
                mdp::rewards::idle_penalty(
                    "idle_penalty",
                    -3.0,
                    IdlePenaltyParams {
                        cmd_threshold: 0.20,
                        min_vel_ratio: 0.50,
                        command_name: None,
                    },
                ),
                mdp::rewards::torso_orientation_l2("torso_orientation", -4.0),
                mdp::rewards::torso_ang_vel_xy_l2("torso_ang_vel_xy", -0.12),
                mdp::rewards::action_acc_l2("action_acc", -0.5),
                mdp::rewards::joint_vel_l2("joint_vel", -0.02, JointMask::All),
                mdp::rewards::feet_slide("feet_slide", -0.4, None),
                mdp::rewards::gait_phase_contact(
                    "gait_phase_contact",
                    1.2,
                    GaitPhaseContactParams {
                        contact_height: 0.025,
                        contact_temp: 0.01,
                        command_name: None,
                        velocity_command_name: None,
                    },
                ),
                mdp::rewards::gait_phase_clearance(
                    "gait_phase_clearance",
                    -40.0,
                    GaitPhaseClearanceParams {
                        flat_height: 0.06,
                        stair_height: 0.11,
                        terrain_probe_radius: 0.24,
                        lower_margin: 0.01,
                        upper_margin: 0.03,
                        stance_weight: 2.0,
                        upper_weight: 0.5,
                        command_name: None,
                        velocity_command_name: None,
                    },
                ),
                mdp::rewards::gait_step_over(
                    "gait_step_over",
                    -15.0,
                    GaitStepOverParams {
                        edge_step_threshold: None,
                        ..GaitStepOverParams::default()
                    },
                ),
                mdp::rewards::foot_impact_vel(
                    "foot_impact_vel",
                    -0.5,
                    FootImpactVelParams::default(),
                ),
                mdp::rewards::feet_too_near("feet_too_near", -2.0, 0.18),
                mdp::rewards::feet_orientation_l2("feet_orientation", -0.3),
                mdp::rewards::stand_still("stand_still", -1.5, None),
                mdp::rewards::foot_unsafe_edge(
                    "foot_unsafe_edge",
                    -0.35,
                    FootUnsafeEdgeParams::default(),
                ),
                mdp::rewards::track_heading("track_heading", -1.5, None),
                mdp::rewards::track_carrot("track_carrot", -1.5, TrackCarrotParams::default()),
                mdp::rewards::joint_deviation_l1(
                    "joint_deviation_hip",
                    -1.0,
                    JointMask::Entity(
                        SceneEntityCfg::robot()
                            .with_joint_names([".*_hip_yaw_joint", ".*_hip_roll_joint"]),
                    ),
                ),
                mdp::rewards::joint_deviation_l1(
                    "joint_deviation_torso",
                    -1.2,
                    JointMask::Entity(SceneEntityCfg::robot().with_joint_names(["waist_.*"])),
                ),
                mdp::rewards::joint_deviation_l1(
                    "joint_deviation_arms",
                    -0.20,
                    JointMask::Entity(SceneEntityCfg::robot().with_joint_names([
                        ".*_shoulder_.*",
                        ".*_elbow_.*",
                        ".*_wrist_.*",
                    ])),
                ),
            ],
            ..Default::default()
        },
        terminations: LocomotionTerminationsCfg {
            base_height_below_ratio: Some(0.55),
            base_tilt: Some(0.45),
            torso_tilt: Some(0.30),
            non_finite: true,
            time_out: Some(sim.episode_max_steps),
            ..Default::default()
        },
        curriculum: CurriculumManagerCfg::stairs_locomotion(),
        metrics: MetricsManagerCfg::standard_locomotion(),
    }
}

#[must_use]
pub fn runner_cfg() -> RunnerCfg {
    RunnerCfg {
        worlds: 512,
        horizon: 32,
        regression_rows: 4096,
        chunk_rows: 16384,
        updates: 5000,
        eval_interval: Some(500),
        lr_schedule: LrScheduleCfg::from_scratch_for(5000),
        arch: ArchCfg::recurrent(256)
            .with_obs_norm(true)
            .with_visual(OBS_DEPTH, 64),
        critic: CriticCfg::default(),
        experiment_name: Some("g1_stairs_perceptive".into()),
        default_data: None,
    }
}

pub fn register() {
    let _ = registry::register(
        TASK_ID,
        "Zero-mocap perceptive stairs locomotion (48x64 depth CNN + GRU actor, BoxTerrain stairs)",
        "g1",
        runner_cfg(),
        || Ok(env_cfg().into_env_cfg()),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Bool, Device, Tensor, TensorData};
    use std::collections::BTreeMap;
    use surprise_kernel::random::Key;
    use surprise_lab::assets::model::Model;
    use surprise_lab::envs::mdp::commands::{GaitPhaseCommand, UniformVelocityCommand};
    use surprise_lab::envs::{EnvState, EnvView, Mode};
    use surprise_lab::managers::command_manager::{CommandSnapshot, CommandTerm};
    use surprise_lab::managers::observation_manager::TerrainSampler;
    use surprise_lab::managers::reward_manager::{CompiledRewardTerm, RewardManager};
    use surprise_lab::managers::term_registry::{
        CompileContext, compile_command_term, compile_reward_term,
    };
    use surprise_lab::managers::{ActionManager, CommandManager};
    use surprise_lab::sensors::SensorManager;
    use surprise_lab::terrains::{GeneratedTerrain, TerrainBox, TerrainGeometry};
    use surprise_lab::utils::geometry::Kinematics;
    use surprise_lab::{Error, Result};

    #[test]
    fn stairs_perceptive_full_reward_audit_and_bptt_proof() -> Result<()> {
        let d = Device::flex();
        let env_cfg = env_cfg().into_env_cfg();
        env_cfg.validate()?;
        let model = Model::new()?;
        let dt = env_cfg.sim.control_dt;
        let nj = model.joints();
        let nq = model.qpos();
        let nv = model.qvel();

        let terrain = TerrainSampler::from_generated(
            &GeneratedTerrain {
                geometry: TerrainGeometry::Boxes {
                    boxes: vec![
                        TerrainBox {
                            pos: [-1.0, 0.0, -0.10],
                            half_extents: [1.0, 2.0, 0.10],
                        },
                        TerrainBox {
                            pos: [0.13, 0.0, 0.09],
                            half_extents: [0.13, 2.0, 0.09],
                        },
                        TerrainBox {
                            pos: [0.39, 0.0, 0.18],
                            half_extents: [0.13, 2.0, 0.18],
                        },
                        TerrainBox {
                            pos: [1.26, 0.0, 0.27],
                            half_extents: [0.74, 2.0, 0.27],
                        },
                    ],
                    half_extents_xy: [2.0, 2.0],
                    min_z: 0.0,
                    max_z: 0.54,
                    sampler_resolution: 0.02,
                },
                spawns: vec![[-0.5, 0.0, 0.0]],
            },
            &d,
        )?;

        let actions = ActionManager::compile(&env_cfg.actions, &model, &d)?;
        let sensors =
            SensorManager::compile(&env_cfg.sensors, &model, Some(terrain.clone()), dt, &d)?;
        let extras = BTreeMap::new();
        let mut commands = CommandManager::new();
        for entry in &env_cfg.commands.terms {
            let cmd_ctx = CompileContext {
                model: &model,
                device: &d,
                active_entity_name: "robot",
                actions: &actions,
                sensors: &sensors,
                terrain: Some(&terrain),
                commands: &commands,
                dt,
                extras: &extras,
            };
            let compiled = compile_command_term(&cmd_ctx, &entry.func, &entry.params)?;
            commands.insert(entry.name.clone(), compiled);
        }
        let ctx = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            sensors: &sensors,
            terrain: Some(&terrain),
            commands: &commands,
            dt,
            extras: &extras,
        };
        let mut compiled_rewards = Vec::with_capacity(env_cfg.rewards.terms.len());
        for entry in &env_cfg.rewards.terms {
            let (func, scale_by_dt, _) = compile_reward_term(&ctx, &entry.func, &entry.params)?;
            compiled_rewards.push(CompiledRewardTerm {
                name: entry.name.clone(),
                weight: entry.weight,
                scale_by_dt,
                func,
            });
        }
        let rewards = RewardManager::new(compiled_rewards)?;

        let make_pose = |x: f32, y: f32, z: f32, yaw_rad: f32| -> Vec<f32> {
            let mut row = vec![0.0_f32; nq];
            row[0] = x;
            row[1] = y;
            row[2] = z;
            row[3] = (0.5 * yaw_rad).cos();
            row[6] = (0.5 * yaw_rad).sin();
            for (j, &off) in model.offset.iter().enumerate() {
                row[7 + j] = off as f32;
            }
            row
        };
        let make_vel = |vx: f32, vy: f32, vz: f32| -> Vec<f32> {
            let mut row = vec![0.0_f32; nv];
            row[0] = vx;
            row[1] = vy;
            row[2] = vz;
            row
        };
        let root_z_nom = model.init_root_z.unwrap_or(0.755) as f32;

        {
            let (_, vel_cmd) = commands
                .first_of_type_mut::<UniformVelocityCommand>()
                .ok_or_else(|| Error::Invalid("missing vel cmd".into()))?;
            vel_cmd.set_commands(Tensor::from_data(
                TensorData::new(
                    vec![0.65_f32, 0.0, 0.0, 0.65, 0.0, 0.0, 0.65, 0.0, 0.0],
                    [3, 3],
                ),
                &d,
            ))?;
            let mut q0 = Vec::with_capacity(3 * nq);
            q0.extend(make_pose(-0.5, 0.0, root_z_nom, 0.0));
            q0.extend(make_pose(-0.5, 0.0, root_z_nom, 0.0));
            q0.extend(make_pose(-0.5, 0.0, root_z_nom, 0.0));
            vel_cmd.sync_reference(&Tensor::from_data(TensorData::new(q0, [3, nq]), &d), None)?;
            let done_none: Tensor<1, Bool> =
                Tensor::from_data(TensorData::new(vec![false; 3], [3]), &d);
            let empty_peers = BTreeMap::new();
            for step in 1..=100 {
                let t = (step as f32) * (dt as f32);
                let mut qs = Vec::with_capacity(3 * nq);
                qs.extend(make_pose(-0.5 + 0.65 * t, 0.0, root_z_nom + 0.54, 0.0));
                qs.extend(make_pose(
                    -0.5,
                    0.65 * t,
                    root_z_nom,
                    std::f32::consts::FRAC_PI_2,
                ));
                qs.extend(make_pose(-0.10, 0.0, root_z_nom, 0.0));
                vel_cmd.step_with_state(
                    &done_none,
                    Mode::Eval,
                    1.0,
                    Key::seed(step as u64),
                    &d,
                    &empty_peers,
                    &Tensor::from_data(TensorData::new(qs, [3, nq]), &d),
                    dt,
                )?;
            }
        }
        {
            let (_, gait) = commands
                .first_of_type_mut::<GaitPhaseCommand>()
                .ok_or_else(|| Error::Invalid("missing gait cmd".into()))?;
            let snap: CommandSnapshot = Box::new(
                Tensor::<1>::from_data(TensorData::new(vec![0.775_f32; 3], [3]), &d).inner(),
            );
            let new_gait = gait.clone_with_snapshot(&snap)?;
            commands.insert("gait_phase", new_gait);
        }

        let t101 = 101.0 * (dt as f32);
        let mut q_next = Vec::with_capacity(3 * nq);
        q_next.extend(make_pose(-0.5 + 0.65 * t101, 0.0, root_z_nom + 0.54, 0.0));
        q_next.extend(make_pose(
            -0.5,
            0.65 * t101,
            root_z_nom,
            std::f32::consts::FRAC_PI_2,
        ));
        q_next.extend(make_pose(-0.10, 0.0, root_z_nom, 0.0));

        let mut q_prev = q_next.clone();
        q_prev[0] -= (0.65 * dt) as f32;
        q_prev[nq + 1] -= (0.65 * dt) as f32;

        let mut v_next = Vec::with_capacity(3 * nv);
        v_next.extend(make_vel(0.65, 0.0, 0.40));
        v_next.extend(make_vel(0.0, 0.65, 0.0));
        v_next.extend(make_vel(0.0, 0.0, 0.0));

        let q_prev_t = Tensor::from_data(TensorData::new(q_prev, [3, nq]), &d);
        let q_leaf = Tensor::from_data(TensorData::new(q_next, [3, nq]), &d)
            .inner()
            .autodiff()
            .require_grad();
        let v_leaf = Tensor::from_data(TensorData::new(v_next, [3, nv]), &d)
            .inner()
            .autodiff()
            .require_grad();
        let act_zero = Tensor::zeros([3, actions.action_dim()], &d);
        let ctrl_zero = Tensor::zeros([3, actions.num_actuators()], &d);
        let kin = Kinematics::new(&model, &d)?;
        let make_state = |qpos: Tensor<2>, qvel: Tensor<2>| EnvState {
            qpos,
            qvel: qvel.clone(),
            warm: qvel,
            previous: act_zero.clone(),
            prev_previous: act_zero.clone(),
            friction: Tensor::ones([3], &d),
            com: Tensor::zeros([3, 3], &d),
            bias: Tensor::zeros([3, nj], &d),
            terrain_tiles: vec![0; 3],
            steps: Tensor::zeros([3], &d),
        };
        let prev_state = make_state(q_prev_t, Tensor::zeros([3, nv], &d));
        let next_state = make_state(q_leaf.clone(), v_leaf.clone());
        let view = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            dt,
            101,
            &prev_state,
            &next_state,
            &act_zero,
            &ctrl_zero,
            &actions,
            &commands,
            None,
            Some(&terrain),
            Key::seed(31),
            &[],
            None,
            None,
            &kin,
        );
        let out = rewards.compute(&view, None, true)?;
        let totals = out
            .total
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let grads = out.total.sum().backward();
        let g_q = q_leaf
            .grad(&grads)
            .ok_or_else(|| Error::Invalid("missing full audit q grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let g_v = v_leaf
            .grad(&grads)
            .ok_or_else(|| Error::Invalid("missing full audit v grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        assert!(
            totals.iter().all(|v| v.is_finite())
                && g_q.iter().all(|v| v.is_finite())
                && g_v.iter().all(|v| v.is_finite()),
            "all reward terms and gradients must be finite"
        );
        for (name, t) in &out.breakdown {
            let v = t.clone().try_into_data()?.try_into_vec_as::<f32>()?;
            assert!(
                v.iter().all(|x| x.is_finite()),
                "non-finite term `{name}`: {v:?}"
            );
        }
        assert!(
            totals[0] > totals[1] + 0.05,
            "clean climbing ({}) must strongly beat 90-deg sideways escape ({})",
            totals[0],
            totals[1]
        );
        assert!(
            totals[0] > totals[2] + 0.05,
            "clean climbing ({}) must strongly beat stalling ({})",
            totals[0],
            totals[2]
        );
        assert!(
            g_q[nq] > 1e-3 && g_q[nq + 1] < -1e-2 && g_q[nq + 6] < -1e-3,
            "sideways escape BPTT gradients must steer +x, -y, -qz"
        );
        assert!(
            g_q[2 * nq] > 1e-3 && g_v[2 * nv] > 1e-3,
            "stalled robot at riser must be pushed forward (+x={}, +vx={}), never repelled backward!",
            g_q[2 * nq],
            g_v[2 * nv]
        );
        Ok(())
    }
}
