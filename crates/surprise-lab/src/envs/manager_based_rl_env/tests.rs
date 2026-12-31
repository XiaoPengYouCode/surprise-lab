use super::diff::fold_history_grad;
use super::*;
use crate::assets::{FootCapsule, Link, RobotSpec};
use crate::envs::vec_env::{DiffVecEnv, StepGrads};
use crate::envs::{EventTerm, EventTermCfg, mdp};
use crate::managers::command_manager::{CommandResetPose, CommandSnapshot};
use crate::managers::curriculum_manager::EpisodeTerrainStats;
use crate::managers::{ActionDelayCfg, ActionFilterCfg, MetricKind, MetricTermCfg};
use crate::scene::InteractiveSceneCfg;
use crate::sensors::{ImuCfg, RayCasterCfg, SensorCfg};
use crate::utils::geometry::part;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone)]
struct MockLinearTape {
    w_ctrl: Tensor<2>,
    a_qv: Tensor<2>,
    motor_scale: Option<Tensor<2>>,
}

#[derive(Clone, Copy)]
struct MockPhysicsBackend {
    dt: f32,
    vel_decay: f32,
}

impl MockPhysicsBackend {
    fn build_mats(
        nq: usize,
        nv: usize,
        nu: usize,
        dt: f32,
        device: &Device,
    ) -> (Tensor<2>, Tensor<2>) {
        let mut w = vec![0.0f32; nu * nv];
        for u in 0..nu {
            let j = u % (nv - 6).max(1);
            w[u * nv + 6 + j] = 0.25;
            w[u * nv] = 0.015 * if u % 2 == 0 { 1.0 } else { -0.5 };
            w[u * nv + 1] = 0.01 * if u % 3 == 0 { 1.0 } else { -0.4 };
            w[u * nv + 5] = 0.02 * if u % 2 == 0 { 1.0 } else { -1.0 };
        }
        let mut a = vec![0.0f32; nv * nq];
        for c in 0..3.min(nv).min(nq) {
            a[c * nq + c] = dt;
        }
        let nj = (nv.saturating_sub(6)).min(nq.saturating_sub(7));
        for j in 0..nj {
            a[(6 + j) * nq + 7 + j] = dt;
        }
        (
            Tensor::from_data(TensorData::new(w, [nu, nv]), device),
            Tensor::from_data(TensorData::new(a, [nv, nq]), device),
        )
    }
}

impl PhysicsBackend for MockPhysicsBackend {
    type Tape = MockLinearTape;

    fn forward_with_dr(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> Result<StepResult> {
        let (res, _) = self.step_with_dr(state, ctrl, domain, dr)?;
        Ok(res)
    }

    fn step_with_dr(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        _domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> Result<(StepResult, Self::Tape)> {
        let [n, nq] = state.qpos.dims();
        let [_, nv] = state.qvel.dims();
        let [_, nu] = ctrl.dims();
        let device = ctrl.device();
        let (w_ctrl, a_qv) = Self::build_mats(nq, nv, nu, self.dt, &device);
        let motor_scale = dr.map(|d| part(&d.params, 3, 1));
        let eff_ctrl = match &motor_scale {
            Some(s) => ctrl.clone() * s.clone(),
            None => ctrl.clone(),
        };
        let qvel_next =
            state.qvel.clone() * f64::from(self.vel_decay) + eff_ctrl.matmul(w_ctrl.clone());
        let qpos_next = state.qpos.clone() + qvel_next.clone().matmul(a_qv.clone());
        Ok((
            StepResult {
                state: Physics {
                    qpos: qpos_next,
                    qvel: qvel_next,
                    warm: state.warm.clone(),
                },
                contact_forces: Tensor::ones([n, 2], &device),
            },
            MockLinearTape {
                w_ctrl,
                a_qv,
                motor_scale,
            },
        ))
    }

    fn vjp_with_dr(
        &self,
        tape: &Self::Tape,
        _domain: &Domain,
        _dr: Option<&PhysicsDr>,
        dq_out: &Tensor<2>,
        dv_out: &Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
        let dv_total = dv_out.clone() + dq_out.clone().matmul(tape.a_qv.clone().transpose());
        let dq_in = dq_out.clone();
        let dv_in = dv_total.clone() * f64::from(self.vel_decay);
        let mut d_ctrl = dv_total.matmul(tape.w_ctrl.clone().transpose());
        if let Some(s) = &tape.motor_scale {
            d_ctrl = d_ctrl * s.clone();
        }
        Ok((dq_in, dv_in, d_ctrl))
    }
}

fn floats<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>> {
    Ok(t.try_into_data()?.try_into_vec_as::<f32>()?)
}

fn deterministic_weights(shape: [usize; 2], scale: f32, device: &Device) -> Tensor<2> {
    let count = shape[0] * shape[1];
    let vals: Vec<f32> = (0..count)
        .map(|i| (((i * 17 + 5) % 19) as f32 - 9.0) * 0.1 * scale)
        .collect();
    Tensor::from_data(TensorData::new(vals, shape), device)
}

fn with_history_lens(mut cfg: ManagerBasedRlEnvCfg, history_len: usize) -> ManagerBasedRlEnvCfg {
    for group in &mut cfg.observations.groups {
        if group.name == "policy" || group.name == "critic" {
            group.history_len = history_len;
        }
    }
    cfg
}

fn synthetic_serialleg_spec(with_feet: bool) -> RobotSpec {
    let mut links = Vec::with_capacity(11);
    links.push(Link {
        name: "base_link".into(),
        parent: 0,
        offset: [0.0; 3],
        rotation: [1.0, 0.0, 0.0, 0.0],
        axis: [0.0, 0.0, 1.0],
        joint: "root".into(),
        limit: [-1.0, 1.0],
        stiffness: 0.0,
        damping: 0.0,
        effort: 0.0,
        armature: 0.01,
    });
    for i in 1..=10 {
        links.push(Link {
            name: format!("link_{i}"),
            parent: 0,
            offset: [0.0, if i <= 5 { 0.12 } else { -0.12 }, -0.1],
            rotation: [1.0, 0.0, 0.0, 0.0],
            axis: [0.0, 1.0, 0.0],
            joint: format!("j_{i}"),
            limit: [-2.0, 2.0],
            stiffness: 60.0,
            damping: 3.0,
            effort: 20.0,
            armature: 0.01,
        });
    }
    let default_pose = vec![-0.17, -1.23, 0.0, -1.47, 1.38, 0.17, 1.23, 0.0, 1.47, -1.38];
    let mut vel = vec![false; 10];
    vel[2] = true;
    vel[7] = true;
    let feet = if with_feet {
        vec![
            FootCapsule {
                body: 3,
                points: [[0.0, 0.0, 0.0], [0.0, 0.0, -0.02]],
                radius: 0.04,
            },
            FootCapsule {
                body: 8,
                points: [[0.0, 0.0, 0.0], [0.0, 0.0, -0.02]],
                radius: 0.04,
            },
        ]
    } else {
        Vec::new()
    };
    RobotSpec {
        id: "test_serialleg".into(),
        name: "Test SerialLeg".into(),
        joints: 10,
        qpos: 17,
        qvel: 16,
        links,
        feet,
        tracked: vec![0],
        tracked_bodies: vec!["base_link".into()],
        joint_names: (1..=10).map(|i| format!("j_{i}")).collect(),
        joint_limits: vec![[-2.0, 2.0]; 10],
        torso: 0,
        default_pose,
        velocity_joints: vel,
        action_scales: Some(vec![
            0.25, 0.25, 15.0, 0.25, 0.25, 0.25, 0.25, 15.0, 0.25, 0.25,
        ]),
        position_step_delta: None,
        velocity_step_delta: None,
        ctrl_limit_scale_margin: None,
        clearance_boxes: Vec::new(),
        actuated_joint_indices: vec![0, 2, 3, 5, 7, 8],
        actuator_slots: vec![0, 1, 2, 3, 4, 5],
        num_actuators: 8,
        init_root_z: Some(0.22),
        has_closed_chain: true,
        cameras: Vec::new(),
        render_geoms: Vec::new(),
        render_meshes: Vec::new(),
    }
}

fn test_velocity_flat_cfg() -> ManagerBasedRlEnvCfg {
    use crate::envs::manager_based_rl_env_cfg::{
        CommandManagerCfg, EventManagerCfg, JointMask, ObsGroupCfg, ObservationManagerCfg,
        RewardManagerCfg, SimCfg, TerminationManagerCfg,
    };
    use crate::envs::mdp;
    use crate::envs::mdp::commands::VelocityCommandParams;
    use crate::managers::action_cfg::ActionManagerCfg;
    use crate::managers::curriculum_cfg::CurriculumManagerCfg;
    use crate::managers::metrics_cfg::MetricsManagerCfg;
    use crate::scene::InteractiveSceneCfg;

    let sim = SimCfg::default();
    let policy_terms = vec![
        mdp::observations::projected_gravity("projected_gravity").with_noise(0.05),
        mdp::observations::base_ang_vel("base_ang_vel", 0.5).with_noise(0.10),
        mdp::observations::joint_pos_rel("joint_pos", JointMask::PositionOnly).with_noise(0.01),
        mdp::observations::joint_vel("joint_vel", 0.2, JointMask::All).with_noise(0.10),
        mdp::observations::last_action("last_action"),
        mdp::observations::velocity_command("velocity_command", None),
    ];
    let mut critic_terms = policy_terms.clone();
    for term in &mut critic_terms {
        term.noise = 0.0;
    }
    critic_terms.extend([
        mdp::observations::base_lin_vel("base_lin_vel", 1.0),
        mdp::observations::root_height("root_height"),
        mdp::observations::domain_context("domain_context"),
    ]);
    ManagerBasedRlEnvCfg {
        task_id: "test_velocity_flat".into(),
        sim,
        scene: InteractiveSceneCfg::standard_locomotion(),
        actions: ActionManagerCfg::model_default(),
        commands: CommandManagerCfg {
            terms: vec![mdp::commands::velocity_2d(
                "base_velocity",
                VelocityCommandParams {
                    lin_vel_x: [-0.8, 1.2],
                    lin_vel_y: [-0.4, 0.4],
                    ang_vel_z: [-1.0, 1.0],
                    resample_prob: 0.005,
                    standing_prob: 0.15,
                },
            )],
        },
        observations: ObservationManagerCfg {
            enable_corruption: true,
            groups: vec![
                ObsGroupCfg {
                    name: "policy".into(),
                    history_len: 1,
                    enable_corruption: true,
                    terms: policy_terms,
                },
                ObsGroupCfg {
                    name: "critic".into(),
                    history_len: 1,
                    enable_corruption: false,
                    terms: critic_terms,
                },
            ],
        },
        events: EventManagerCfg::standard_reset_dr(),
        rewards: RewardManagerCfg {
            terms: vec![
                mdp::rewards::track_lin_vel_xy("track_lin_vel_xy", 2.0, 0.5, None),
                mdp::rewards::track_ang_vel_z("track_ang_vel_z", 1.0, 0.5, None),
                mdp::rewards::base_height_target("base_height", 1.0, 0.0, 0.15),
                mdp::rewards::action_rate_l2("action_rate", -0.05),
                mdp::rewards::joint_pos_limits("joint_limit", -2.0),
            ],
        },
        terminations: TerminationManagerCfg {
            terms: vec![
                mdp::terminations::time_out("time_out", Some(sim.episode_max_steps)),
                mdp::terminations::non_finite_state("non_finite"),
                mdp::terminations::base_height_below_ratio("low_root", 0.55),
                mdp::terminations::base_tilt_exceeds("bad_ori", 0.6),
            ],
        },
        curriculum: CurriculumManagerCfg::default(),
        metrics: MetricsManagerCfg::standard_locomotion(),
    }
}

fn test_velocity_rough_cfg() -> ManagerBasedRlEnvCfg {
    use crate::managers::curriculum_cfg::CurriculumManagerCfg;
    use crate::terrains::TerrainCfg;

    let mut cfg = test_velocity_flat_cfg();
    cfg.task_id = "test_velocity_rough".into();
    cfg.scene.terrain = TerrainCfg::rough_locomotion();
    cfg.curriculum = CurriculumManagerCfg::rough_locomotion();
    cfg.scene = cfg.scene.with_ray_caster(
        "height_scan",
        RayCasterCfg::height_scan_grid([1.2, 0.8], 0.2),
    );
    if let Some(critic) = cfg.observations.group_mut("critic") {
        critic.terms.push(mdp::observations::height_scan(
            "height_scan",
            0.75,
            Some("height_scan".into()),
        ));
    }
    cfg
}

fn test_standup_cfg() -> ManagerBasedRlEnvCfg {
    use crate::envs::manager_based_rl_env_cfg::{EventMode, EventTerm, EventTermCfg};

    let mut cfg = test_velocity_flat_cfg();
    cfg.task_id = "test_standup".into();
    cfg.events.upsert(
        EventTermCfg::new(
            "reset_pose",
            EventMode::Reset,
            EventTerm::ResetPoseNoise {
                pos: [0.05, 0.05, 0.02],
                rot_axis: [0.45, 0.45, 0.40],
                joints: 0.0,
            },
        )
        .with_preserve_on_play(true),
    );
    cfg
}

#[test]
fn manager_env_reset_step_and_vjp_match_finite_differences() -> Result<()> {
    let d = Device::flex();
    let cfg = test_velocity_flat_cfg().into_play();
    let backend = MockPhysicsBackend {
        dt: 0.02,
        vel_decay: 0.95,
    };
    let mut env = ManagerBasedRlEnv::new(backend, Model::new()?, cfg, 2, Mode::Eval, 7, &d)?;
    let init_obs = env.reset(None)?;
    let pol_dim = env.obs().group("policy").unwrap().total_dim;
    let crit_dim = env.obs().group("critic").unwrap().total_dim;
    let act_dim = env.action_spec().dim;
    assert_eq!(init_obs["policy"].dims(), [2, pol_dim]);
    assert_eq!(init_obs["critic"].dims(), [2, crit_dim]);

    // Verify partial reset via mask and step() advance.
    let zero_act = Tensor::zeros([2, act_dim], &d);
    let step_out = env.step(&zero_act)?;
    assert_eq!(step_out.reward.dims(), [2]);
    assert_eq!(step_out.pre_reset_obs["critic"].dims(), [2, crit_dim]);
    assert_eq!(env.state().steps_vec()?, vec![1, 1]);
    let mask = Tensor::from_data(TensorData::new(vec![true, false], [2]), &d);
    let masked_obs = env.reset(Some(&mask))?;
    assert_eq!(masked_obs["policy"].dims(), [2, pol_dim]);
    assert_eq!(env.state().steps_vec()?, vec![0, 1]);
    let _ = env.update_curriculum(1, &BTreeMap::from([("vel/lin_err".into(), 0.25)]));
    let _ = env.drain_metrics();

    let _ = env.reset(None)?;
    let saved_state = env.state.clone();
    let saved_action_state = env.action_state.clone();
    let saved_sensor_state = env.scene_state.clone();
    let saved_step_count = env.step_count;

    let actions_vec: Vec<f32> = (0..2 * act_dim)
        .map(|i| ((i as f32) * 0.37).sin() * 0.15)
        .collect();
    let actions = Tensor::from_data(TensorData::new(actions_vec.clone(), [2, act_dim]), &d);

    let w_pol = deterministic_weights([2, pol_dim], 0.25, &d);
    let w_crit = deterministic_weights([2, crit_dim], 0.15, &d);
    let w_rew = Tensor::from_data(TensorData::new(vec![1.2f32, -0.7], [2]), &d);

    let (diff_out, tape) = env.step_diff(&actions)?;
    assert_eq!(floats(diff_out.terminated.clone().float())?, vec![0.0, 0.0]);
    assert_eq!(floats(diff_out.truncated.clone().float())?, vec![0.0, 0.0]);

    let mut d_obs = BTreeMap::new();
    d_obs.insert("policy".into(), w_pol.clone());
    d_obs.insert("critic".into(), w_crit.clone());
    let grads = StepGrads {
        d_obs,
        d_reward: w_rew.clone(),
    };
    let (da, _state_grad) = env.step_vjp(&tape, &grads, None)?;
    let analytic = floats(da)?;
    assert!(analytic.iter().all(|v| v.is_finite()));

    let eval_obj = |a_vec: Vec<f32>| -> Result<f32> {
        let mut probe = ManagerBasedRlEnv::new(
            backend,
            Model::new()?,
            test_velocity_flat_cfg().into_play(),
            2,
            Mode::Eval,
            7,
            &d,
        )?;
        probe.state = saved_state.clone();
        probe.action_state = saved_action_state.clone();
        probe.scene_state = saved_sensor_state.clone();
        probe.step_count = saved_step_count;
        let a_t = Tensor::from_data(TensorData::new(a_vec, [2, act_dim]), &d);
        let out = probe.step(&a_t)?;
        let scalar = (out.obs["policy"].clone() * w_pol.clone()).sum()
            + (out.obs["critic"].clone() * w_crit.clone()).sum()
            + (out.reward * w_rew.clone()).sum();
        Ok(scalar.into_scalar::<f32>())
    };

    let eps = 1e-3f32;
    for idx in [0usize, 3, 12, act_dim + 2, act_dim + 15] {
        let mut ap = actions_vec.clone();
        let mut am = actions_vec.clone();
        ap[idx] += eps;
        am[idx] -= eps;
        let fd = (eval_obj(ap)? - eval_obj(am)?) / (2.0 * eps);
        assert!(
            (analytic[idx] - fd).abs() < 5e-3,
            "ManagerBasedRlEnv step_vjp[{idx}] analytic={} fd={fd}",
            analytic[idx]
        );
    }
    Ok(())
}

#[test]
fn manager_env_multistep_bptt_with_delay_filter_and_history_matches_fd() -> Result<()> {
    let d = Device::flex();
    let make_cfg = || {
        let mut cfg = with_history_lens(test_velocity_flat_cfg().into_play(), 3);
        cfg.actions.delay = ActionDelayCfg::fixed(1);
        cfg.actions.filter = ActionFilterCfg { alpha: 0.6 };
        cfg
    };
    let backend = MockPhysicsBackend {
        dt: 0.02,
        vel_decay: 0.92,
    };
    let mut env =
        ManagerBasedRlEnv::new(backend, Model::new()?, make_cfg(), 2, Mode::Eval, 31, &d)?;
    let pol_dim = env.obs().group("policy").unwrap().total_dim;
    let crit_dim = env.obs().group("critic").unwrap().total_dim;
    let act_dim = env.action_spec().dim;

    // Warm up 1 step so initial history and delay buffer are non-trivial.
    let _ = env.reset(None)?;
    let warm_a = deterministic_weights([2, act_dim], 0.1, &d);
    let init_obs = env.step(&warm_a)?.obs;

    let saved_state = env.state.clone();
    let saved_action_state = env.action_state.clone();
    let saved_sensor_state = env.scene_state.clone();
    let saved_histories = env.histories.clone();
    let saved_step_count = env.step_count;
    let saved_provenance = env.provenance.clone();

    let w_pi = deterministic_weights([pol_dim, act_dim], 0.08, &d);
    let u0_vec: Vec<f32> = (0..2 * act_dim)
        .map(|i| ((i as f32) * 0.27).sin() * 0.12)
        .collect();
    let u1_vec: Vec<f32> = (0..2 * act_dim)
        .map(|i| ((i as f32) * 0.43).cos() * 0.10)
        .collect();
    let u2_vec: Vec<f32> = (0..2 * act_dim)
        .map(|i| ((i as f32) * 0.61).sin() * 0.08)
        .collect();

    let w_rew = [
        Tensor::from_data(TensorData::new(vec![0.7f32, -0.5], [2]), &d),
        Tensor::from_data(TensorData::new(vec![-0.4f32, 0.9], [2]), &d),
        Tensor::from_data(TensorData::new(vec![1.1f32, 0.6], [2]), &d),
    ];
    let w_final_crit = deterministic_weights([2, crit_dim], 0.12, &d);

    let u_seq = [
        Tensor::from_data(TensorData::new(u0_vec.clone(), [2, act_dim]), &d),
        Tensor::from_data(TensorData::new(u1_vec.clone(), [2, act_dim]), &d),
        Tensor::from_data(TensorData::new(u2_vec.clone(), [2, act_dim]), &d),
    ];
    let mut obs = init_obs;
    let mut tapes = Vec::with_capacity(3);
    for u_t in &u_seq {
        let a_t = obs["policy"].clone().matmul(w_pi.clone()) + u_t.clone();
        let (out, tape) = env.step_diff(&a_t)?;
        tapes.push(tape);
        obs = out.obs;
    }

    let mut carry: Option<ManagerBasedCotangent> = None;
    let mut d_u = Vec::with_capacity(3);
    for t in (0..3).rev() {
        let mut d_obs = BTreeMap::new();
        if t == 2 {
            d_obs.insert("critic".into(), w_final_crit.clone());
        }
        let grads = StepGrads {
            d_obs,
            d_reward: w_rew[t].clone(),
        };
        let (ga, state_grad) = env.step_vjp(&tapes[t], &grads, carry.as_ref())?;
        d_u.push(ga.clone());
        if t > 0 {
            let d_pol_obs = ga.matmul(w_pi.clone().transpose());
            let feedback = BTreeMap::from([("policy".into(), d_pol_obs)]);
            carry = Some(env.obs_vjp(&tapes[t], &feedback, state_grad)?);
        }
    }
    d_u.reverse();
    let analytic_du0 = floats(d_u[0].clone())?;
    assert!(analytic_du0.iter().all(|v| v.is_finite()));

    let eval_window = |u0_cand: Vec<f32>| -> Result<f32> {
        let mut probe =
            ManagerBasedRlEnv::new(backend, Model::new()?, make_cfg(), 2, Mode::Eval, 31, &d)?;
        probe.state = saved_state.clone();
        probe.action_state = saved_action_state.clone();
        probe.scene_state = saved_sensor_state.clone();
        probe.histories = saved_histories.clone();
        probe.step_count = saved_step_count;
        probe.provenance = saved_provenance.clone();

        let u_cand = [
            Tensor::from_data(TensorData::new(u0_cand, [2, act_dim]), &d),
            Tensor::from_data(TensorData::new(u1_vec.clone(), [2, act_dim]), &d),
            Tensor::from_data(TensorData::new(u2_vec.clone(), [2, act_dim]), &d),
        ];
        let mut cur_obs = probe.current_obs()?;
        let mut total = Tensor::zeros([1], &d);
        for t in 0..3 {
            let a_t = cur_obs["policy"].clone().matmul(w_pi.clone()) + u_cand[t].clone();
            let out = probe.step(&a_t)?;
            total = total + (out.reward * w_rew[t].clone()).sum();
            if t == 2 {
                total = total + (out.pre_reset_obs["critic"].clone() * w_final_crit.clone()).sum();
            }
            cur_obs = out.obs;
        }
        Ok(total.into_scalar::<f32>())
    };

    let eps = 1e-3f32;
    for idx in [0usize, 5, 11, act_dim + 2, act_dim + 13] {
        let mut up = u0_vec.clone();
        let mut um = u0_vec.clone();
        up[idx] += eps;
        um[idx] -= eps;
        let fd = (eval_window(up)? - eval_window(um)?) / (2.0 * eps);
        assert!(
            (analytic_du0[idx] - fd).abs() < 5e-3,
            "3-step BPTT dL/du0[{idx}] analytic={} fd={fd}",
            analytic_du0[idx]
        );
    }
    Ok(())
}

#[test]
fn manager_env_bptt_masks_gradients_across_episode_reset() -> Result<()> {
    let d = Device::flex();
    let backend = MockPhysicsBackend {
        dt: 0.02,
        vel_decay: 0.95,
    };
    let mut env = ManagerBasedRlEnv::new(
        backend,
        Model::new()?,
        test_velocity_flat_cfg().into_play(),
        2,
        Mode::Eval,
        53,
        &d,
    )?;
    let _ = env.reset(None)?;
    let act_dim = env.action_spec().dim;
    let nq = env.model().qpos();

    let mut q = floats(env.state.qpos.clone())?;
    q[2] = 0.05;
    env.state.qpos = Tensor::from_data(TensorData::new(q, [2, nq]), &d);

    let a0 = deterministic_weights([2, act_dim], 0.15, &d);
    let a1 = deterministic_weights([2, act_dim], 0.12, &d);
    let (out0, tape0) = env.step_diff(&a0)?;
    assert_eq!(floats(out0.terminated.float())?, vec![1.0, 0.0]);
    let (_out1, tape1) = env.step_diff(&a1)?;

    let grads1 = StepGrads {
        d_obs: BTreeMap::new(),
        d_reward: Tensor::ones([2], &d),
    };
    let (_da1, carry1) = env.step_vjp(&tape1, &grads1, None)?;

    let grads0 = StepGrads {
        d_obs: BTreeMap::new(),
        d_reward: Tensor::zeros([2], &d),
    };
    let (da0, _) = env.step_vjp(&tape0, &grads0, Some(&carry1))?;
    let da0_vals = floats(da0)?;
    let w0_norm: f32 = da0_vals[..act_dim].iter().map(|v| v.abs()).sum();
    let w1_norm: f32 = da0_vals[act_dim..].iter().map(|v| v.abs()).sum();
    assert!(
        w0_norm < 1e-6,
        "world 0 leaked gradient across episode reset: norm={w0_norm}"
    );
    assert!(
        w1_norm > 1e-4,
        "world 1 failed to carry multi-step gradient into step 0: norm={w1_norm}"
    );
    Ok(())
}

#[test]
fn fold_history_grad_accumulates_all_pending_slots_on_reset() -> Result<()> {
    let d = Device::flex();
    let stacked = Tensor::from_data(
        TensorData::new(
            vec![
                1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0,
            ],
            [2, 6],
        ),
        &d,
    );
    let pending = Tensor::from_data(
        TensorData::new(
            vec![7.0f32, 8.0, 9.0, 10.0, 70.0, 80.0, 90.0, 100.0],
            [2, 4],
        ),
        &d,
    );
    let reset_mask = Tensor::from_data(TensorData::new(vec![true, false], [2]), &d);

    let (d_cur, next_pending) = fold_history_grad(
        Some(&stacked),
        Some(pending),
        3,
        2,
        Some(&reset_mask),
        2,
        &d,
    );
    let cur = floats(d_cur.ok_or_else(|| Error::Invalid("missing d_cur".into()))?)?;
    assert_eq!(cur, vec![25.0, 30.0, 140.0, 160.0]);
    let np = next_pending.ok_or_else(|| Error::Invalid("missing next_pending".into()))?;
    assert_eq!(np.dims(), [2, 4]);
    assert_eq!(
        floats(np.clone().slice_dim(1, 0..2))?,
        vec![0.0, 0.0, 10.0, 20.0]
    );
    assert_eq!(floats(np.slice_dim(1, 2..4))?, vec![0.0, 0.0, 100.0, 120.0]);
    Ok(())
}

#[test]
fn torque_l2_with_delay_filter_step_vjp_matches_finite_differences() -> Result<()> {
    let d = Device::flex();
    let make_cfg = || {
        let mut cfg = test_velocity_flat_cfg().into_play();
        cfg.actions.delay = ActionDelayCfg::fixed(1);
        cfg.actions.filter = ActionFilterCfg { alpha: 0.5 };
        cfg.rewards.terms = vec![
            mdp::rewards::torque_l2("torque_l2", -1e-2),
            mdp::rewards::action_l2("action_l2", -0.1),
        ];
        cfg
    };
    let backend = MockPhysicsBackend {
        dt: 0.02,
        vel_decay: 0.95,
    };
    let mut env =
        ManagerBasedRlEnv::new(backend, Model::new()?, make_cfg(), 2, Mode::Eval, 61, &d)?;
    let act_dim = env.action_spec().dim;
    let _ = env.reset(None)?;

    let saved_state = env.state.clone();
    let saved_action_state = env.action_state.clone();
    let saved_sensor_state = env.scene_state.clone();
    let saved_step_count = env.step_count;

    let a0_vec: Vec<f32> = (0..2 * act_dim)
        .map(|i| ((i as f32) * 0.31).sin() * 0.25)
        .collect();
    let a1_vec: Vec<f32> = (0..2 * act_dim)
        .map(|i| ((i as f32) * 0.47).cos() * 0.20)
        .collect();
    let a0 = Tensor::from_data(TensorData::new(a0_vec.clone(), [2, act_dim]), &d);
    let a1 = Tensor::from_data(TensorData::new(a1_vec.clone(), [2, act_dim]), &d);
    let w_rew = Tensor::from_data(TensorData::new(vec![1.0f32, -0.6], [2]), &d);

    let (_, tape0) = env.step_diff(&a0)?;
    let (_, tape1) = env.step_diff(&a1)?;

    let grads1 = StepGrads {
        d_obs: BTreeMap::new(),
        d_reward: w_rew.clone(),
    };
    let (_, carry1) = env.step_vjp(&tape1, &grads1, None)?;
    let grads0 = StepGrads {
        d_obs: BTreeMap::new(),
        d_reward: w_rew.clone(),
    };
    let (da0, _) = env.step_vjp(&tape0, &grads0, Some(&carry1))?;
    let analytic = floats(da0)?;

    let eval_two_steps = |a0_cand: Vec<f32>| -> Result<f32> {
        let mut probe =
            ManagerBasedRlEnv::new(backend, Model::new()?, make_cfg(), 2, Mode::Eval, 61, &d)?;
        probe.state = saved_state.clone();
        probe.action_state = saved_action_state.clone();
        probe.scene_state = saved_sensor_state.clone();
        probe.step_count = saved_step_count;
        let t0 = Tensor::from_data(TensorData::new(a0_cand, [2, act_dim]), &d);
        let t1 = Tensor::from_data(TensorData::new(a1_vec.clone(), [2, act_dim]), &d);
        let o0 = probe.step(&t0)?;
        let o1 = probe.step(&t1)?;
        Ok(((o0.reward + o1.reward) * w_rew.clone())
            .sum()
            .into_scalar::<f32>())
    };

    let eps = 1e-3f32;
    for idx in [0usize, 3, 10, act_dim + 1, act_dim + 8] {
        let mut ap = a0_vec.clone();
        let mut am = a0_vec.clone();
        ap[idx] += eps;
        am[idx] -= eps;
        let fd = (eval_two_steps(ap)? - eval_two_steps(am)?) / (2.0 * eps);
        assert!(
            (analytic[idx] - fd).abs() < 5e-3,
            "TorqueL2+delay+filter step_vjp[{idx}] analytic={} fd={fd}",
            analytic[idx]
        );
    }
    Ok(())
}

#[test]
fn manager_env_imu_and_sensor_height_scan_bptt_matches_fd() -> Result<()> {
    let d = Device::flex();
    let make_cfg = || {
        let mut cfg = test_velocity_rough_cfg().into_play();
        cfg.scene = InteractiveSceneCfg::single_robot()
            .with_sensor(
                "torso_imu",
                SensorCfg::Imu(ImuCfg {
                    body_name: Some("torso_link".into()),
                    ..ImuCfg::default()
                }),
            )
            .with_ray_caster(
                "height_scan",
                RayCasterCfg::height_scan_grid([1.0, 0.8], 0.25),
            );
        let sensor_terms = vec![
            mdp::observations::imu_lin_acc("imu_lin_acc", 0.1, Some("torso_imu".into())),
            mdp::observations::imu_ang_vel("imu_ang_vel", 0.5, Some("torso_imu".into())),
            mdp::observations::imu_projected_gravity("imu_proj_grav", Some("torso_imu".into())),
            mdp::observations::height_scan("sensor_scan", 0.75, Some("height_scan".into())),
        ];
        for group in &mut cfg.observations.groups {
            group.history_len = 1;
            group.enable_corruption = false;
            group.terms = sensor_terms.clone();
        }
        cfg
    };

    let backend = MockPhysicsBackend {
        dt: 0.02,
        vel_decay: 0.94,
    };
    let mut env =
        ManagerBasedRlEnv::new(backend, Model::new()?, make_cfg(), 2, Mode::Eval, 73, &d)?;
    let pol_dim = env.obs().group("policy").unwrap().total_dim;
    let crit_dim = env.obs().group("critic").unwrap().total_dim;
    let act_dim = env.action_spec().dim;
    assert_eq!(pol_dim, 29);
    assert_eq!(crit_dim, 29);

    let _ = env.reset(None)?;
    let warm_a = deterministic_weights([2, act_dim], 0.15, &d);
    let init_obs = env.step(&warm_a)?.obs;

    let saved_state = env.state.clone();
    let saved_action_state = env.action_state.clone();
    let saved_sensor_state = env.scene_state.clone();
    let saved_histories = env.histories.clone();
    let saved_step_count = env.step_count;
    let saved_provenance = env.provenance.clone();

    let w_pi = deterministic_weights([pol_dim, act_dim], 0.08, &d);
    let u0_vec: Vec<f32> = (0..2 * act_dim)
        .map(|i| ((i as f32) * 0.33).sin() * 0.14)
        .collect();
    let u1_vec: Vec<f32> = (0..2 * act_dim)
        .map(|i| ((i as f32) * 0.51).cos() * 0.11)
        .collect();
    let u2_vec: Vec<f32> = (0..2 * act_dim)
        .map(|i| ((i as f32) * 0.29).sin() * 0.09)
        .collect();
    let w_rew = [
        Tensor::from_data(TensorData::new(vec![0.8f32, -0.6], [2]), &d),
        Tensor::from_data(TensorData::new(vec![-0.5f32, 1.0], [2]), &d),
        Tensor::from_data(TensorData::new(vec![0.7f32, 0.4], [2]), &d),
    ];
    let w_final_crit = deterministic_weights([2, crit_dim], 0.25, &d);

    let u_seq = [
        Tensor::from_data(TensorData::new(u0_vec.clone(), [2, act_dim]), &d),
        Tensor::from_data(TensorData::new(u1_vec.clone(), [2, act_dim]), &d),
        Tensor::from_data(TensorData::new(u2_vec.clone(), [2, act_dim]), &d),
    ];
    let mut obs = init_obs;
    let mut tapes = Vec::with_capacity(3);
    for u_t in &u_seq {
        let a_t = obs["policy"].clone().matmul(w_pi.clone()) + u_t.clone();
        let (out, tape) = env.step_diff(&a_t)?;
        tapes.push(tape);
        obs = out.obs;
    }

    let mut carry: Option<ManagerBasedCotangent> = None;
    let mut d_u = Vec::with_capacity(3);
    for t in (0..3).rev() {
        let mut d_obs = BTreeMap::new();
        if t == 2 {
            d_obs.insert("critic".into(), w_final_crit.clone());
        }
        let grads = StepGrads {
            d_obs,
            d_reward: w_rew[t].clone(),
        };
        let (ga, state_grad) = env.step_vjp(&tapes[t], &grads, carry.as_ref())?;
        d_u.push(ga.clone());
        if t > 0 {
            let d_pol_obs = ga.matmul(w_pi.clone().transpose());
            let feedback = BTreeMap::from([("policy".into(), d_pol_obs)]);
            carry = Some(env.obs_vjp(&tapes[t], &feedback, state_grad)?);
        }
    }
    d_u.reverse();
    let analytic_du0 = floats(d_u[0].clone())?;
    assert!(analytic_du0.iter().all(|v| v.is_finite()));
    let grad_norm: f32 = analytic_du0.iter().map(|v| v.abs()).sum();
    assert!(
        grad_norm > 1e-3,
        "expected non-zero kinematic sensor BPTT gradient, got norm={grad_norm}"
    );

    let eval_three_steps = |u0_cand: Vec<f32>| -> Result<f32> {
        let mut probe =
            ManagerBasedRlEnv::new(backend, Model::new()?, make_cfg(), 2, Mode::Eval, 73, &d)?;
        probe.state = saved_state.clone();
        probe.action_state = saved_action_state.clone();
        probe.scene_state = saved_sensor_state.clone();
        probe.histories = saved_histories.clone();
        probe.step_count = saved_step_count;
        probe.provenance = saved_provenance.clone();

        let u_cand = [
            Tensor::from_data(TensorData::new(u0_cand, [2, act_dim]), &d),
            Tensor::from_data(TensorData::new(u1_vec.clone(), [2, act_dim]), &d),
            Tensor::from_data(TensorData::new(u2_vec.clone(), [2, act_dim]), &d),
        ];
        let mut cur_obs = probe.current_obs()?;
        let mut total = Tensor::zeros([1], &d);
        for t in 0..3 {
            let a_t = cur_obs["policy"].clone().matmul(w_pi.clone()) + u_cand[t].clone();
            let out = probe.step(&a_t)?;
            total = total + (out.reward * w_rew[t].clone()).sum();
            if t == 2 {
                total = total + (out.pre_reset_obs["critic"].clone() * w_final_crit.clone()).sum();
            }
            cur_obs = out.obs;
        }
        Ok(total.into_scalar::<f32>())
    };

    let eps = 1e-3f32;
    for idx in [0usize, 12, 13, 14, act_dim + 1, act_dim + 13] {
        let mut up = u0_vec.clone();
        let mut um = u0_vec.clone();
        up[idx] += eps;
        um[idx] -= eps;
        let fd = (eval_three_steps(up)? - eval_three_steps(um)?) / (2.0 * eps);
        assert!(
            (analytic_du0[idx] - fd).abs() < 1e-2,
            "kinematic sensor BPTT dL/du0[{idx}] analytic={} fd={fd}",
            analytic_du0[idx]
        );
    }
    Ok(())
}

#[test]
fn step_diff_rejects_delayed_imu_instead_of_silently_detaching() -> Result<()> {
    let d = Device::flex();
    let mut cfg = test_velocity_flat_cfg().into_play();
    cfg.scene = InteractiveSceneCfg::single_robot().with_sensor(
        "delayed_imu",
        SensorCfg::Imu(ImuCfg {
            delay_steps: 2,
            ..ImuCfg::default()
        }),
    );
    for group in &mut cfg.observations.groups {
        group.terms.push(mdp::observations::imu_ang_vel(
            "delayed_imu_ang_vel",
            1.0,
            Some("delayed_imu".into()),
        ));
    }
    let backend = MockPhysicsBackend {
        dt: 0.02,
        vel_decay: 0.95,
    };
    let mut env = ManagerBasedRlEnv::new(backend, Model::new()?, cfg, 2, Mode::Eval, 17, &d)?;
    let zero_act = Tensor::zeros([2, env.action_spec().dim], &d);

    let _ = env.step(&zero_act)?;
    assert_eq!(env.step_count(), 1);

    let err = env
        .step_diff(&zero_act)
        .err()
        .ok_or_else(|| Error::Invalid("expected UnsupportedDiffFeature error".into()))?;
    assert!(matches!(
        err,
        Error::UnsupportedDiffFeature {
            feature: "Imu(delay_steps > 0)",
            ..
        }
    ));
    assert_eq!(env.step_count(), 1);
    Ok(())
}

#[test]
fn dead_sensor_pruning_drops_unused_and_skipped_group_sensors() -> Result<()> {
    use crate::envs::ObsGroupCfg;
    use crate::managers::CustomObsEntry;
    use crate::sensors::{ContactBodyFilter, ContactSensorCfg};

    let d = Device::flex();
    let make_cfg = || {
        let mut cfg = test_velocity_flat_cfg().into_play();
        cfg.metrics.terms.clear();
        cfg.rewards.terms.clear();
        cfg.terminations.terms.clear();
        cfg.scene = InteractiveSceneCfg::single_robot()
            .with_sensor("actor_imu", SensorCfg::Imu(ImuCfg::default()))
            .with_sensor(
                "unused_imu",
                SensorCfg::Imu(ImuCfg {
                    delay_steps: 2,
                    ..ImuCfg::default()
                }),
            )
            .with_ray_caster(
                "critic_scan",
                RayCasterCfg::height_scan_grid([1.0, 1.0], 0.5),
            )
            .with_sensor(
                "reward_contact",
                SensorCfg::Contact(ContactSensorCfg {
                    bodies: ContactBodyFilter::Feet,
                    force_threshold: 1.0,
                    track_air_time: true,
                }),
            );
        cfg.observations.groups = vec![
            ObsGroupCfg {
                name: "actor".into(),
                terms: vec![mdp::observations::imu_ang_vel(
                    "imu_w",
                    1.0,
                    Some("actor_imu".into()),
                )],
                history_len: 1,
                enable_corruption: false,
            },
            ObsGroupCfg {
                name: "critic".into(),
                terms: vec![mdp::observations::height_scan(
                    "scan",
                    0.5,
                    Some("critic_scan".into()),
                )],
                history_len: 1,
                enable_corruption: false,
            },
        ];
        cfg.rewards.terms.push(mdp::rewards::feet_air_time(
            "air_time",
            1.0,
            0.1,
            Some("reward_contact".into()),
        ));
        cfg
    };

    let backend = || MockPhysicsBackend {
        dt: 0.02,
        vel_decay: 0.95,
    };

    // 1. Default train options: actor_imu, critic_scan, reward_contact kept; unused_imu pruned!
    let mut full_env =
        ManagerBasedRlEnv::new(backend(), Model::new()?, make_cfg(), 2, Mode::Train, 7, &d)?;
    let full_sensors: Vec<&str> = full_env.scene().sensor_names().collect();
    assert_eq!(
        full_sensors,
        vec!["actor_imu", "critic_scan", "reward_contact"]
    );
    // Because unused_imu (delay_steps=2) was pruned, step_diff succeeds!
    assert!(!full_env.scene().has_delayed_imu());
    let zero_act = Tensor::zeros([2, full_env.action_spec().dim], &d);
    let _ = full_env.step_diff(&zero_act)?;

    // 2. Eval options skipping "critic" + RewardEval::Skipped: only actor_imu survives!
    let eval_opts = EnvBuildOptions::default()
        .for_eval()
        .with_reward_eval(RewardEval::Skipped);
    let mut eval_env = ManagerBasedRlEnv::with_options(
        backend(),
        Model::new()?,
        make_cfg(),
        2,
        Mode::Eval,
        7,
        &d,
        eval_opts,
    )?;
    let eval_sensors: Vec<&str> = eval_env.scene().sensor_names().collect();
    assert_eq!(eval_sensors, vec!["actor_imu"]);
    // Critic group spec is still intact for inspection, and stepping actor-only works cleanly.
    assert!(
        eval_env
            .obs_spec()
            .groups
            .iter()
            .any(|g| g.name == "critic")
    );
    let out = eval_env.step(&zero_act)?;
    assert!(out.obs.contains_key("actor"));
    assert!(!out.obs.contains_key("critic"));
    // step_diff rejects RewardEval::Skipped (and skip_obs_group) to keep pruning sound.
    assert!(matches!(
        eval_env.step_diff(&zero_act).err(),
        Some(Error::UnsupportedDiffFeature {
            feature: "RewardEval::Skipped",
            ..
        })
    ));

    // 2b. Eval options skipping only "critic" (rewards enabled): actor_imu + reward_contact kept,
    // critic_scan pruned, and step_diff rejects skip_obs_group.
    let mut skip_critic_env = ManagerBasedRlEnv::with_options(
        backend(),
        Model::new()?,
        make_cfg(),
        2,
        Mode::Eval,
        7,
        &d,
        EnvBuildOptions::default().for_eval(),
    )?;
    let skip_critic_sensors: Vec<&str> = skip_critic_env.scene().sensor_names().collect();
    assert_eq!(skip_critic_sensors, vec!["actor_imu", "reward_contact"]);
    assert!(matches!(
        skip_critic_env.step_diff(&zero_act).err(),
        Some(Error::UnsupportedDiffFeature {
            feature: "skip_obs_group",
            ..
        })
    ));

    // 3. Opaque custom obs closure disables pruning so custom code can read any configured sensor.
    let mut custom_opts = EnvBuildOptions::default();
    custom_opts.custom.obs.push(CustomObsEntry {
        group: "actor".into(),
        name: "custom_probe".into(),
        dim: 1,
        func: Arc::new(|view| Ok(Tensor::zeros([view.num_envs(), 1], view.device))),
    });
    let custom_env = ManagerBasedRlEnv::with_options(
        backend(),
        Model::new()?,
        make_cfg(),
        2,
        Mode::Eval,
        7,
        &d,
        custom_opts,
    )?;
    let custom_sensors: Vec<&str> = custom_env.scene().sensor_names().collect();
    assert_eq!(
        custom_sensors,
        vec!["actor_imu", "critic_scan", "reward_contact", "unused_imu"]
    );
    Ok(())
}

#[test]
fn standup_preserve_on_play_perturbs_eval_reset_while_velocity_flat_stays_nominal() -> Result<()> {
    let d = Device::flex();
    let backend = MockPhysicsBackend {
        dt: 0.02,
        vel_decay: 0.95,
    };

    let standup = ManagerBasedRlEnv::new(
        backend,
        Model::from_spec(&synthetic_serialleg_spec(true))?,
        test_standup_cfg().into_play(),
        8,
        Mode::Eval,
        707,
        &d,
    )?;
    assert!(standup.events().eval_reset_params().is_some());
    let nq_st = standup.model().qpos();
    let q_st = floats(standup.current_qpos().clone())?;
    let mut max_pos_dev = 0.0_f32;
    let mut max_ori_dev = 0.0_f32;
    for w in 0..8 {
        let base = w * nq_st;
        max_pos_dev = max_pos_dev
            .max(q_st[base].abs())
            .max(q_st[base + 1].abs())
            .max((q_st[base + 2] - standup.nominal_z() as f32).abs());
        max_ori_dev = max_ori_dev.max((1.0 - q_st[base + 3].abs()).abs());
    }
    assert!(
        max_pos_dev > 1e-3,
        "expected StandUp Mode::Eval to perturb root position, max_pos_dev={max_pos_dev}"
    );
    assert!(
        max_ori_dev > 1e-3,
        "expected StandUp Mode::Eval to perturb root orientation, max_ori_dev={max_ori_dev}"
    );

    let vel = ManagerBasedRlEnv::new(
        backend,
        Model::new()?,
        test_velocity_flat_cfg().into_play(),
        4,
        Mode::Eval,
        707,
        &d,
    )?;
    assert!(vel.events().eval_reset_params().is_none());
    let nq_vel = vel.model().qpos();
    let q_vel = floats(vel.current_qpos().clone())?;
    for w in 0..4 {
        let base = w * nq_vel;
        assert!(q_vel[base].abs() < 1e-6);
        assert!(q_vel[base + 1].abs() < 1e-6);
        assert!((q_vel[base + 2] - vel.nominal_z() as f32).abs() < 1e-5);
        assert!((q_vel[base + 3] - 1.0).abs() < 1e-6);
        assert!(q_vel[base + 4].abs() < 1e-6);
        assert!(q_vel[base + 5].abs() < 1e-6);
        assert!(q_vel[base + 6].abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn startup_events_preserve_friction_com_bias_and_physics_dr_across_masked_resets() -> Result<()> {
    let d = Device::flex();
    let mut cfg = test_velocity_flat_cfg();
    cfg.events.upsert(EventTermCfg {
        name: "foot_friction".into(),
        mode: EventMode::Startup,
        term: EventTerm::RandomizeFriction { min: 0.3, max: 1.3 },
        preserve_on_play: false,
    });
    cfg.events.upsert(EventTermCfg {
        name: "base_com".into(),
        mode: EventMode::Startup,
        term: EventTerm::RandomizeComOffset {
            range: [0.05, 0.05, 0.05],
        },
        preserve_on_play: false,
    });
    cfg.events.upsert(EventTermCfg {
        name: "encoder_bias".into(),
        mode: EventMode::Startup,
        term: EventTerm::RandomizeEncoderBias { range: 0.02 },
        preserve_on_play: false,
    });
    cfg.events.upsert(EventTermCfg {
        name: "phys_dr".into(),
        mode: EventMode::Startup,
        term: EventTerm::RandomizePhysics {
            mass_scale: [0.8, 1.2],
            kp_scale: [0.85, 1.15],
            kv_scale: [0.85, 1.15],
            motor_strength_scale: [0.85, 1.15],
            joint_friction_scale: [0.5, 1.5],
            restitution_range: [0.0, 0.1],
        },
        preserve_on_play: false,
    });

    let backend = MockPhysicsBackend {
        dt: 0.02,
        vel_decay: 0.95,
    };
    let mut env = ManagerBasedRlEnv::new(backend, Model::new()?, cfg, 2, Mode::Train, 123, &d)?;
    let init_friction = floats(env.state.friction.clone())?;
    let init_com = floats(env.state.com.clone())?;
    let init_bias = floats(env.state.bias.clone())?;
    let init_dr = floats(
        env.dr
            .as_ref()
            .ok_or_else(|| Error::Invalid("missing startup PhysicsDr".into()))?
            .params
            .clone(),
    )?;

    let act_dim = env.action_spec().dim;
    let _ = env.step(&Tensor::zeros([2, act_dim], &d))?;
    assert_eq!(env.state.steps_vec()?, vec![1, 1]);
    let mask = Tensor::from_data(TensorData::new(vec![true, false], [2]), &d);
    let _ = env.reset(Some(&mask))?;
    assert_eq!(env.state.steps_vec()?, vec![0, 1]);

    assert_eq!(floats(env.state.friction.clone())?, init_friction);
    assert_eq!(floats(env.state.com.clone())?, init_com);
    assert_eq!(floats(env.state.bias.clone())?, init_bias);
    assert_eq!(
        floats(
            env.dr
                .as_ref()
                .ok_or_else(|| Error::Invalid("missing startup PhysicsDr".into()))?
                .params
                .clone()
        )?,
        init_dr
    );

    // Pool-backed masked reset also preserves Startup DR fields.
    env.prepare_rollout(Key::seed(777))?;
    let _ = env.reset(Some(&mask))?;
    assert_eq!(floats(env.state.friction.clone())?, init_friction);
    assert_eq!(floats(env.state.com.clone())?, init_com);
    assert_eq!(floats(env.state.bias.clone())?, init_bias);
    assert_eq!(
        floats(
            env.dr
                .as_ref()
                .ok_or_else(|| Error::Invalid("missing startup PhysicsDr".into()))?
                .params
                .clone()
        )?,
        init_dr
    );

    // Full reset preserves Startup DR fields.
    let _ = env.reset(None)?;
    assert_eq!(floats(env.state.friction.clone())?, init_friction);
    assert_eq!(floats(env.state.com.clone())?, init_com);
    assert_eq!(floats(env.state.bias.clone())?, init_bias);
    assert_eq!(
        floats(
            env.dr
                .as_ref()
                .ok_or_else(|| Error::Invalid("missing startup PhysicsDr".into()))?
                .params
                .clone()
        )?,
        init_dr
    );

    // Restoring curriculum state invalidates cached reset_pool and re-runs startup initialization.
    env.prepare_rollout(Key::seed(404))?;
    assert!(env.reset_pool.is_some());
    let saved_curr = env
        .curriculum_state()
        .ok_or_else(|| Error::Invalid("missing curriculum_state".into()))?;
    env.load_curriculum_state(&saved_curr)?;
    assert!(env.reset_pool.is_none());
    assert_ne!(floats(env.state.friction.clone())?, init_friction);
    assert_ne!(
        floats(
            env.dr
                .as_ref()
                .ok_or_else(|| Error::Invalid("missing resampled PhysicsDr".into()))?
                .params
                .clone()
        )?,
        init_dr
    );
    Ok(())
}

#[test]
fn custom_events_respect_mode_eval_and_preserve_startup_state_across_masked_reset() -> Result<()> {
    let d = Device::flex();
    let train_only_calls = Arc::new(AtomicUsize::new(0));
    let preserved_startup_calls = Arc::new(AtomicUsize::new(0));
    let preserved_reset_calls = Arc::new(AtomicUsize::new(0));
    let preserved_interval_calls = Arc::new(AtomicUsize::new(0));

    let t1 = Arc::clone(&train_only_calls);
    let t2 = Arc::clone(&train_only_calls);
    let t3 = Arc::clone(&train_only_calls);
    let ps = Arc::clone(&preserved_startup_calls);
    let pr = Arc::clone(&preserved_reset_calls);
    let pi = Arc::clone(&preserved_interval_calls);

    let options = EnvBuildOptions {
        custom: CustomTerms {
            events: vec![
                CustomEventEntry {
                    name: "train_startup".into(),
                    mode: EventMode::Startup,
                    preserve_on_play: false,
                    func: Arc::new(move |_state, _mask, _| {
                        t1.fetch_add(1, Ordering::SeqCst);
                        Ok(())
                    }),
                },
                CustomEventEntry {
                    name: "train_reset".into(),
                    mode: EventMode::Reset,
                    preserve_on_play: false,
                    func: Arc::new(move |_state, _mask, _| {
                        t2.fetch_add(1, Ordering::SeqCst);
                        Ok(())
                    }),
                },
                CustomEventEntry {
                    name: "train_interval".into(),
                    mode: EventMode::Interval { prob_per_step: 1.0 },
                    preserve_on_play: false,
                    func: Arc::new(move |_state, _mask, _| {
                        t3.fetch_add(1, Ordering::SeqCst);
                        Ok(())
                    }),
                },
                CustomEventEntry {
                    name: "eval_startup".into(),
                    mode: EventMode::Startup,
                    preserve_on_play: true,
                    func: Arc::new(move |state, _mask, _| {
                        ps.fetch_add(1, Ordering::SeqCst);
                        state.friction =
                            Tensor::ones([state.num_envs()], &state.friction.device()) * 1.15;
                        Ok(())
                    }),
                },
                CustomEventEntry {
                    name: "eval_reset".into(),
                    mode: EventMode::Reset,
                    preserve_on_play: true,
                    func: Arc::new(move |_state, _mask, _| {
                        pr.fetch_add(1, Ordering::SeqCst);
                        Ok(())
                    }),
                },
                CustomEventEntry {
                    name: "eval_interval".into(),
                    mode: EventMode::Interval { prob_per_step: 1.0 },
                    preserve_on_play: true,
                    func: Arc::new(move |_state, _mask, _| {
                        pi.fetch_add(1, Ordering::SeqCst);
                        Ok(())
                    }),
                },
            ],
            ..CustomTerms::default()
        },
        ..EnvBuildOptions::default()
    };

    let backend = MockPhysicsBackend {
        dt: 0.02,
        vel_decay: 0.95,
    };
    let mut env = ManagerBasedRlEnv::with_options(
        backend,
        Model::new()?,
        test_velocity_flat_cfg().into_play(),
        2,
        Mode::Eval,
        101,
        &d,
        options,
    )?;
    assert_eq!(train_only_calls.load(Ordering::SeqCst), 0);
    assert_eq!(preserved_startup_calls.load(Ordering::SeqCst), 1);
    assert_eq!(preserved_reset_calls.load(Ordering::SeqCst), 1);
    assert_eq!(preserved_interval_calls.load(Ordering::SeqCst), 0);
    assert!((floats(env.state.friction.clone())?[0] - 1.15).abs() < 1e-6);

    let act_dim = env.action_spec().dim;
    let _ = env.step(&Tensor::zeros([2, act_dim], &d))?;
    assert_eq!(train_only_calls.load(Ordering::SeqCst), 0);
    assert_eq!(preserved_interval_calls.load(Ordering::SeqCst), 1);

    let mask = Tensor::from_data(TensorData::new(vec![true, false], [2]), &d);
    let _ = env.reset(Some(&mask))?;
    assert_eq!(train_only_calls.load(Ordering::SeqCst), 0);
    assert_eq!(preserved_startup_calls.load(Ordering::SeqCst), 1);
    assert_eq!(preserved_reset_calls.load(Ordering::SeqCst), 2);
    assert!((floats(env.state.friction.clone())?[0] - 1.15).abs() < 1e-6);

    let _ = env.reset(None)?;
    assert_eq!(train_only_calls.load(Ordering::SeqCst), 0);
    assert_eq!(preserved_startup_calls.load(Ordering::SeqCst), 1);
    assert_eq!(preserved_reset_calls.load(Ordering::SeqCst), 3);
    assert!((floats(env.state.friction.clone())?[0] - 1.15).abs() < 1e-6);
    Ok(())
}

#[test]
fn eval_mode_masks_dead_and_nan_worlds_from_drain_metrics() -> Result<()> {
    let d = Device::flex();
    let mut cfg = test_velocity_flat_cfg().into_play();
    cfg.metrics.upsert(MetricTermCfg {
        name: "jump".into(),
        kind: MetricKind::JumpStats,
    });
    let backend = MockPhysicsBackend {
        dt: 0.02,
        vel_decay: 0.95,
    };
    let mut env = ManagerBasedRlEnv::with_options(
        backend,
        Model::new()?,
        cfg,
        2,
        Mode::Eval,
        505,
        &d,
        EnvBuildOptions::default().with_reset_policy(ResetPolicy::Manual),
    )?;
    let _ = env.reset(None)?;

    let act_dim = env.action_spec().dim;
    let nq = env.model().qpos();
    let nv = env.model().qvel();
    let zero_act = Tensor::zeros([2, act_dim], &d);

    // Step 0: world 0 falls below height threshold while world 1 remains upright.
    let mut q = floats(env.state.qpos.clone())?;
    q[2] = 0.05;
    env.state.qpos = Tensor::from_data(TensorData::new(q, [2, nq]), &d);

    let out0 = env.step(&zero_act)?;
    assert!(out0.metrics.is_empty());
    assert_eq!(floats(out0.terminated.float())?, vec![1.0, 0.0]);
    let step0_metrics = env.drain_metrics();
    assert!(step0_metrics.contains_key("jump/root_height_mean"));
    assert!(step0_metrics["jump/root_height_mean"] < 0.6);

    // Step 1: dead world 0 gets extreme finite height & velocity; must be masked out.
    let mut q1 = floats(env.state.qpos.clone())?;
    q1[2] = 10_000.0;
    env.state.qpos = Tensor::from_data(TensorData::new(q1, [2, nq]), &d);
    let mut v1 = floats(env.state.qvel.clone())?;
    v1[0] = 500.0;
    v1[2] = 0.0;
    env.state.qvel = Tensor::from_data(TensorData::new(v1, [2, nv]), &d);

    let out1 = env.step(&zero_act)?;
    assert!(out1.metrics.is_empty());

    let drained_huge = env.drain_metrics();
    assert!(
        drained_huge.values().all(|v| v.is_finite()),
        "non-finite drained metrics: {drained_huge:?}"
    );
    let nominal_z = env.nominal_z();
    assert!(
        (drained_huge["jump/root_height_mean"] - nominal_z).abs() < 0.05,
        "dead world corrupted jump/root_height_mean: got {}, expected ~{nominal_z}",
        drained_huge["jump/root_height_mean"]
    );
    assert!(
        (drained_huge["jump/root_height_max"] - nominal_z).abs() < 0.05,
        "dead world corrupted jump/root_height_max: got {}, expected ~{nominal_z}",
        drained_huge["jump/root_height_max"]
    );
    assert!(
        drained_huge["vel/lin_err"] < 1.0,
        "dead world corrupted vel/lin_err: {}",
        drained_huge["vel/lin_err"]
    );

    // Step 2: corrupt dead world 0 with NaN state/velocities; world 1 stays healthy.
    let mut v_nan = floats(env.state.qvel.clone())?;
    for slot in &mut v_nan[..nv] {
        *slot = f32::NAN;
    }
    env.state.qvel = Tensor::from_data(TensorData::new(v_nan, [2, nv]), &d);

    let out2 = env.step(&zero_act)?;
    assert!(out2.metrics.is_empty());

    let drained_nan = env.drain_metrics();
    assert!(!drained_nan.is_empty());
    assert!(
        drained_nan.values().all(|v| v.is_finite()),
        "non-finite drained metrics after NaN dead world: {drained_nan:?}"
    );
    let first_reward = format!("reward/{}", env.env_cfg().rewards.terms[0].name);
    assert!(drained_nan.contains_key(&first_reward));
    assert!(drained_nan.contains_key("vel/lin_err"));
    assert!(drained_nan.contains_key("vel/ang_err"));
    assert!(drained_nan.contains_key("energy/action_rate_sq"));
    assert!(drained_nan.contains_key("jump/root_height_mean"));
    assert!(drained_nan.contains_key("jump/root_height_max"));
    assert!(
        (drained_nan["jump/root_height_max"] - nominal_z).abs() < 0.05,
        "NaN dead world corrupted jump/root_height_max: got {}, expected ~{nominal_z}",
        drained_nan["jump/root_height_max"]
    );

    // Step 3: terminate world 1 as well, then drain.
    let mut q3 = floats(env.state.qpos.clone())?;
    q3[nq + 2] = 0.05;
    env.state.qpos = Tensor::from_data(TensorData::new(q3, [2, nq]), &d);
    let _ = env.step(&zero_act)?;
    let _ = env.drain_metrics();

    // Step 4: both worlds inactive; GPU-derived metrics must be skipped cleanly.
    let _ = env.step(&zero_act)?;
    let all_dead = env.drain_metrics();
    assert!(!all_dead.contains_key(&first_reward));
    assert!(!all_dead.contains_key("vel/lin_err"));
    assert!(!all_dead.contains_key("jump/root_height_mean"));
    assert!(!all_dead.contains_key("jump/root_height_max"));
    assert!(!all_dead.contains_key("energy/action_rate_sq"));

    // Full reset clears queued deferred metrics and restores active_mask.
    let _ = env.reset(None)?;
    assert!(env.drain_metrics().is_empty());
    let _ = env.step(&zero_act)?;
    let post_reset = env.drain_metrics();
    assert!(post_reset.contains_key("vel/lin_err"));
    assert!(post_reset.values().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn prepare_reset_pool_aligns_obs_with_curriculum_tiles() -> Result<()> {
    let d = Device::flex();
    let cfg = test_velocity_rough_cfg().into_play();
    let backend = MockPhysicsBackend {
        dt: 0.02,
        vel_decay: 0.95,
    };
    let mut env = ManagerBasedRlEnv::new(backend, Model::new()?, cfg, 2, Mode::Eval, 77, &d)?;
    let act_dim = env.action_spec().dim;
    let nq = env.model().qpos();

    env.curriculum.on_episode_end(&[(
        0,
        EpisodeTerrainStats {
            distance_traveled: 10.0,
            commanded_distance: 10.0,
            fell: false,
        },
    )]);
    env.prepare_rollout(Key::seed(88))?;

    let mut q = floats(env.state.qpos.clone())?;
    q[2] = -5.0;
    env.state.qpos = Tensor::from_data(TensorData::new(q, [2, nq]), &d);

    let out = env.step(&Tensor::zeros([2, act_dim], &d))?;
    assert_eq!(floats(out.terminated.float())?, vec![1.0, 0.0]);

    let recomputed_sensors =
        env.scene
            .reset(&env.state.qpos, &env.state.qvel, false, Key::seed(1))?;
    let zero_act = Tensor::zeros([2, act_dim], &d);
    let zero_ctrl = Tensor::zeros([2, env.actions.num_actuators()], &d);
    let view = env.make_view(
        &env.state,
        &env.state,
        &zero_act,
        &zero_ctrl,
        &env.commands,
        Some(&recomputed_sensors.data),
        Key::seed(1),
        None,
        false,
    );
    let recomputed_critic = env.obs.compute_group("critic", &view, Key::seed(1))?;
    let crit_dim = env.obs.group("critic").unwrap().step_dim;
    let got = floats(out.obs["critic"].clone())?;
    let expected = floats(recomputed_critic)?;
    for j in 0..crit_dim {
        assert!(
            (got[j] - expected[j]).abs() < 1e-4,
            "world 0 reset-pool critic[{j}] mismatch after curriculum spawn: got={} expected={}",
            got[j],
            expected[j]
        );
    }
    Ok(())
}

#[test]
fn gpu_reset_pool_fk_cache_and_is_post_step_work_end_to_end() -> Result<()> {
    use crate::managers::command_manager::CommandTerm;
    use crate::managers::term_registry::{
        CommandFactory, ObsFactory, RewardFactory, register_command_term, register_obs_term,
        register_reward_term,
    };

    #[derive(Clone)]
    struct PoseOverrideSpliceCmd {
        tag: Tensor<2>,
        reset_val: f32,
    }

    impl CommandTerm for PoseOverrideSpliceCmd {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }

        fn reset_all(
            &mut self,
            num_envs: usize,
            model: &Model,
            _mode: Mode,
            _scale: f32,
            _key: Key,
            device: &Device,
        ) -> Result<Option<CommandResetPose>> {
            self.reset_val += 1.0;
            self.tag = Tensor::ones([num_envs, 1], device) * f64::from(self.reset_val);
            let mut qpos = vec![0.0f32; num_envs * model.qpos()];
            for w in 0..num_envs {
                qpos[w * model.qpos() + 2] = 0.78;
                qpos[w * model.qpos() + 3] = 1.0;
            }
            Ok(Some(CommandResetPose {
                qpos: Tensor::from_data(TensorData::new(qpos, [num_envs, model.qpos()]), device),
                qvel: Tensor::zeros([num_envs, model.qvel()], device),
            }))
        }

        fn reset_masked(
            &mut self,
            _mask: &Tensor<1, Bool>,
            _done_vec: &[bool],
            _model: &Model,
            _mode: Mode,
            _scale: f32,
            _key: Key,
            _device: &Device,
        ) -> Result<Option<CommandResetPose>> {
            Err(Error::Invalid(
                "GPU reset pool fast path must not fall back to reset_masked".into(),
            ))
        }

        fn step(
            &mut self,
            _done: &Tensor<1, Bool>,
            _mode: Mode,
            _scale: f32,
            _key: Key,
            _device: &Device,
        ) -> Result<()> {
            self.tag = self.tag.clone() + 10.0;
            Ok(())
        }

        fn snapshot(&self) -> CommandSnapshot {
            Box::new((self.tag.clone().inner(), self.reset_val))
        }

        fn clone_with_snapshot(&self, snapshot: &CommandSnapshot) -> Result<Box<dyn CommandTerm>> {
            let (tag, reset_val) = snapshot
                .downcast_ref::<(Tensor<2>, f32)>()
                .ok_or_else(|| Error::Invalid("bad PoseOverrideSpliceCmd snapshot".into()))?;
            Ok(Box::new(Self {
                tag: tag.clone(),
                reset_val: *reset_val,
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
        ) -> Result<bool> {
            let (snap_tag, _) = snapshot
                .downcast_ref::<(Tensor<2>, f32)>()
                .ok_or_else(|| Error::Invalid("bad PoseOverrideSpliceCmd snapshot".into()))?;
            self.tag = splice_tensor_2(mask, snap_tag, self.tag.clone());
            Ok(true)
        }

        fn command_tensor(&self) -> Option<Tensor<2>> {
            Some(self.tag.clone())
        }
    }

    struct CountingFkBackend {
        inner: MockPhysicsBackend,
        nb: usize,
        fk_calls: Arc<AtomicUsize>,
        fk_vjp_calls: Arc<AtomicUsize>,
    }

    impl PhysicsBackend for CountingFkBackend {
        type Tape = MockLinearTape;

        fn forward_with_dr(
            &self,
            state: &Physics,
            ctrl: &Tensor<2>,
            domain: &Domain,
            dr: Option<&PhysicsDr>,
        ) -> Result<StepResult> {
            self.inner.forward_with_dr(state, ctrl, domain, dr)
        }

        fn step_with_dr(
            &self,
            state: &Physics,
            ctrl: &Tensor<2>,
            domain: &Domain,
            dr: Option<&PhysicsDr>,
        ) -> Result<(StepResult, Self::Tape)> {
            self.inner.step_with_dr(state, ctrl, domain, dr)
        }

        fn vjp_with_dr(
            &self,
            tape: &Self::Tape,
            domain: &Domain,
            dr: Option<&PhysicsDr>,
            dq_out: &Tensor<2>,
            dv_out: &Tensor<2>,
        ) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
            self.inner.vjp_with_dr(tape, domain, dr, dq_out, dv_out)
        }

        fn kinematics(
            &self,
            state: &Physics,
            _domain: &Domain,
        ) -> Result<Option<surprise_engine::Kinematics>> {
            self.fk_calls.fetch_add(1, Ordering::SeqCst);
            let [n, _] = state.qpos.dims();
            let d = state.qpos.device();
            let root_xyz = part(&state.qpos, 0, 3)
                .unsqueeze_dim::<3>(1)
                .repeat_dim(1, self.nb);
            let root_q = part(&state.qpos, 3, 4)
                .unsqueeze_dim::<3>(1)
                .repeat_dim(1, self.nb);
            Ok(Some(surprise_engine::Kinematics {
                qpos: state.qpos.clone().inner(),
                xpos: root_xyz.inner(),
                xquat: root_q.inner(),
                cvel: Tensor::zeros([n, self.nb, 6], &d),
                subtree_com: Tensor::zeros([n, self.nb, 3], &d),
            }))
        }

        fn kinematics_vjp(
            &self,
            state: &Physics,
            _domain: &Domain,
            grad: &surprise_engine::Kinematics,
        ) -> Result<Option<(Tensor<2>, Tensor<2>)>> {
            self.fk_vjp_calls.fetch_add(1, Ordering::SeqCst);
            let [n, nq] = state.qpos.dims();
            let [_, nv] = state.qvel.dims();
            let d = state.qpos.device();
            // Simple linear propagation of xpos[:, 0, 0..3] into qpos[:, 0..3].
            let d_root = grad.xpos.clone().sum_dim(1).squeeze_dim::<2>(1);
            let pad = Tensor::zeros([n, nq - 3], &d);
            Ok(Some((
                crate::utils::geometry::cat(vec![d_root, pad]),
                Tensor::zeros([n, nv], &d),
            )))
        }
    }

    let obs_post_step_seen = Arc::new(AtomicUsize::new(0));
    let rew_post_step_seen = Arc::new(AtomicUsize::new(0));
    let obs_flag = Arc::clone(&obs_post_step_seen);
    let rew_flag = Arc::clone(&rew_post_step_seen);

    register_command_term(
        "test::pose_override_splice",
        CommandFactory {
            validate: |_| Ok(()),
            compile: Arc::new(|ctx, _| {
                Ok(Box::new(PoseOverrideSpliceCmd {
                    tag: Tensor::zeros([1, 1], ctx.device),
                    reset_val: 0.0,
                }))
            }),
        },
    );
    register_obs_term(
        "test::fk_root_z_obs",
        ObsFactory {
            validate: |_| Ok(()),
            compile: Arc::new(move |_ctx, _| {
                let flag = Arc::clone(&obs_flag);
                Ok((
                    Arc::new(move |view| {
                        if view.is_post_step {
                            flag.fetch_add(1, Ordering::SeqCst);
                        }
                        let (pos, _) = view.torso_pose()?;
                        Ok(part(&pos, 2, 1))
                    }),
                    1,
                ))
            }),
            needs_kinematics: true,
        },
    );
    register_reward_term(
        "test::fk_post_step_rew",
        RewardFactory {
            validate: |_| Ok(()),
            compile: Arc::new(move |_ctx, _| {
                let flag = Arc::clone(&rew_flag);
                Ok((
                    Arc::new(move |view| {
                        if view.is_post_step {
                            flag.fetch_add(1, Ordering::SeqCst);
                        }
                        let (pos, _) = view.torso_pose()?;
                        Ok(part(&pos, 2, 1).squeeze_dim::<1>(1))
                    }),
                    false,
                ))
            }),
            needs_kinematics: true,
        },
    );

    let d = Device::flex();
    let model = Model::new()?;
    let nb = model.links.len() + 1;
    let fk_calls = Arc::new(AtomicUsize::new(0));
    let fk_vjp_calls = Arc::new(AtomicUsize::new(0));
    let backend = CountingFkBackend {
        inner: MockPhysicsBackend {
            dt: 0.02,
            vel_decay: 0.95,
        },
        nb,
        fk_calls: Arc::clone(&fk_calls),
        fk_vjp_calls: Arc::clone(&fk_vjp_calls),
    };

    let mut cfg = test_velocity_flat_cfg().into_play();
    cfg.commands.terms = vec![crate::envs::CommandTermCfg::new(
        "pose_cmd",
        "test::pose_override_splice",
        serde_json::json!({}),
    )];
    for grp in &mut cfg.observations.groups {
        grp.history_len = 1;
        grp.terms = vec![crate::envs::ObsTermCfg {
            name: "fk_z".into(),
            func: "test::fk_root_z_obs".into(),
            params: serde_json::json!({}),
            noise: 0.0,
            scale: 1.0,
            clip: None,
        }];
    }
    cfg.rewards.terms = vec![crate::envs::RewardTermCfg::new(
        "fk_rew",
        1.0,
        "test::fk_post_step_rew",
        serde_json::json!({}),
    )];

    let mut env = ManagerBasedRlEnv::new(backend, model, cfg, 2, Mode::Eval, 19, &d)?;
    assert_eq!(fk_calls.load(Ordering::SeqCst), 1); // initial reset FK

    // Prepare reset pool: 1 FK for pool state.
    env.prepare_rollout(Key::seed(20))?;
    assert!(env.can_use_gpu_reset_pool());
    assert_eq!(fk_calls.load(Ordering::SeqCst), 2);

    // Force world 0 to fall so it auto-resets via the pure-GPU pool splice.
    let nq = env.model().qpos();
    let mut q = floats(env.state.qpos.clone())?;
    q[2] = 0.05;
    env.state.qpos = Tensor::from_data(TensorData::new(q, [2, nq]), &d);

    let act = Tensor::zeros([2, env.action_spec().dim], &d);
    let (out, tape) = env.step_diff(&act)?;
    // Exactly 1 FK in finish_step (shared by pre_view, obs_view, cached in tape.reached_fk & last_fk);
    // 0 extra FKs for GPU reset pool splice!
    assert_eq!(fk_calls.load(Ordering::SeqCst), 3);
    assert_eq!(floats(out.terminated.float())?, vec![1.0, 0.0]);
    assert_eq!(env.state().steps_vec()?, vec![0, 1]);
    // World 0 command tag spliced from pool (2.0), world 1 stepped (1.0 + 10.0 = 11.0).
    let tag_vals = floats(
        env.commands()
            .command_tensor("pose_cmd")
            .ok_or_else(|| Error::Invalid("missing pose_cmd tensor".into()))?,
    )?;
    assert_eq!(tag_vals, vec![2.0, 11.0]);
    assert!(tape.prev_provenance.last_fk.is_some());
    assert!(tape.reached_fk.is_some());

    // Verify is_post_step: true in reward (step_diff + step_vjp), never true in obs.
    assert_eq!(obs_post_step_seen.load(Ordering::SeqCst), 0);
    assert_eq!(rew_post_step_seen.load(Ordering::SeqCst), 1);

    // Backward step_vjp + obs_vjp must perform ZERO additional forward kinematics() calls!
    let grads = StepGrads {
        d_obs: BTreeMap::from([("policy".into(), Tensor::ones([2, 1], &d))]),
        d_reward: Tensor::ones([2], &d),
    };
    let (_da, state_grad) = env.step_vjp(&tape, &grads, None)?;
    let _carried = env.obs_vjp(
        &tape,
        &BTreeMap::from([("policy".into(), Tensor::ones([2, 1], &d))]),
        state_grad,
    )?;
    assert_eq!(
        fk_calls.load(Ordering::SeqCst),
        3,
        "step_vjp and obs_vjp must reuse cached tape FK without calling backend.kinematics"
    );
    assert_eq!(fk_vjp_calls.load(Ordering::SeqCst), 2);
    assert_eq!(obs_post_step_seen.load(Ordering::SeqCst), 0);
    assert_eq!(rew_post_step_seen.load(Ordering::SeqCst), 2);
    Ok(())
}

#[test]
fn skip_rewards_returns_zero_rewards_with_identical_terminations() -> Result<()> {
    let d = Device::flex();
    let cfg = test_velocity_flat_cfg().into_play();
    let mut full_env = ManagerBasedRlEnv::with_options(
        MockPhysicsBackend {
            dt: 0.02,
            vel_decay: 0.95,
        },
        Model::new()?,
        cfg.clone(),
        2,
        Mode::Eval,
        7,
        &d,
        EnvBuildOptions::default().with_reset_policy(ResetPolicy::Manual),
    )?;
    let mut lean_env = ManagerBasedRlEnv::with_options(
        MockPhysicsBackend {
            dt: 0.02,
            vel_decay: 0.95,
        },
        Model::new()?,
        cfg,
        2,
        Mode::Eval,
        7,
        &d,
        EnvBuildOptions::default()
            .for_eval()
            .with_reward_eval(RewardEval::Skipped),
    )?;

    let _ = full_env.reset(None)?;
    let lean_obs0 = lean_env.reset(None)?;
    assert!(!lean_obs0.contains_key("critic"));

    let act = Tensor::zeros([2, full_env.action_spec().dim], &d);
    assert!(matches!(
        lean_env.step_diff(&act),
        Err(Error::UnsupportedDiffFeature {
            feature: "RewardEval::Skipped",
            ..
        })
    ));
    let full_out = full_env.step(&act)?;
    let lean_out = lean_env.step(&act)?;

    assert_eq!(floats(lean_out.reward)?, vec![0.0, 0.0]);
    assert!(floats(full_out.reward)?.iter().any(|&v| v.abs() > 1e-6));
    assert_eq!(
        floats(full_out.terminated.float())?,
        floats(lean_out.terminated.float())?
    );
    assert_eq!(
        floats(full_out.truncated.float())?,
        floats(lean_out.truncated.float())?
    );
    assert!(!lean_out.obs.contains_key("critic"));
    Ok(())
}

#[test]
fn gpu_terrain_progress_keeps_reset_pool_active_and_promotes_on_flush() -> Result<()> {
    let d = Device::flex();
    let mut cfg = test_velocity_rough_cfg();
    cfg.curriculum = crate::managers::curriculum_cfg::CurriculumManagerCfg::rough_locomotion();
    let backend = MockPhysicsBackend {
        dt: 0.02,
        vel_decay: 0.95,
    };
    let mut env = ManagerBasedRlEnv::new(backend, Model::new()?, cfg, 2, Mode::Train, 42, &d)?;
    env.prepare_rollout(Key::seed(43))?;
    assert!(
        env.can_use_gpu_reset_pool(),
        "GPU reset pool must remain enabled when terrain curriculum is active"
    );

    // Command forward velocity and simulate world 0 travelling far, world 1 falling.
    env.set_velocity_commands(Tensor::from_data(
        TensorData::new(vec![1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0], [2, 3]),
        &d,
    ))?;
    let act = Tensor::zeros([2, env.action_spec().dim], &d);
    for _ in 0..20 {
        let _ = env.step(&act)?;
    }

    // Move world 0 +1.0 m horizontally so ratio > promote_frac, and force timeout on world 0 + fall on world 1.
    let nq = env.model().qpos();
    let mut q = floats(env.state.qpos.clone())?;
    q[0] += 1.0;
    q[nq + 2] = -5.0; // world 1 falls
    env.state.qpos = Tensor::from_data(TensorData::new(q, [2, nq]), &d);
    env.state.steps = Tensor::from_data(
        TensorData::new(vec![env.max_episode_steps() as i32, 0], [2]),
        &d,
    );
    let out = env.step(&act)?;
    assert_eq!(floats(out.truncated.float())?[0], 1.0);
    assert_eq!(floats(out.terminated.float())?[1], 1.0);

    // Flush via update_curriculum -> world 0 promotes from 0 to 1, world 1 stays clamped at 0.
    let snap = env.update_curriculum(1, &BTreeMap::new());
    assert_eq!(env.curriculum().terrain_levels(), &[1, 0]);
    assert!((snap.mean_terrain_level - 0.5).abs() < 1e-9);
    Ok(())
}

#[test]
fn spawn_xy_jitter_adjusts_root_z_for_terrain_height() -> Result<()> {
    use crate::terrains::{
        MeshBoxTerrainCfg, SubTerrainCfg, SubTerrainEntry, TerrainCfg, TerrainGeneratorCfg,
    };

    let d = Device::flex();
    let mut cfg = test_velocity_flat_cfg();
    // Single box tile with a narrow elevated center box (platform_width = 0.4, height = 0.50).
    // Large XY jitter moves spawn off the central box onto the z = 0 floor, so root Z must drop
    // by ~0.50 m (never stay floating or conversely clip when moving onto a higher surface).
    cfg.scene.terrain = TerrainCfg::Generator(TerrainGeneratorCfg {
        seed: 7,
        num_rows: 1,
        num_cols: 1,
        tile_size: [6.0, 6.0],
        horizontal_scale: 0.05,
        border_width: 0.5,
        curriculum: false,
        difficulty_range: [0.0, 1.0],
        difficulty_jitter: false,
        sampler_resolution: Some(0.05),
        sub_terrains: vec![SubTerrainEntry {
            name: "step_box".into(),
            proportion: 1.0,
            cfg: SubTerrainCfg::MeshBox(MeshBoxTerrainCfg {
                box_height_range: [0.50, 0.50],
                platform_width: 0.6,
                double_box: false,
            }),
        }],
    });
    cfg.events = crate::envs::EventManagerCfg {
        terms: vec![crate::envs::EventTermCfg {
            name: "xy_jitter".into(),
            mode: crate::envs::EventMode::Reset,
            term: crate::envs::EventTerm::ResetPoseNoise {
                pos: [1.5, 1.5, 0.0],
                rot_axis: [0.0; 3],
                joints: 0.0,
            },
            preserve_on_play: false,
        }],
    };
    let backend = MockPhysicsBackend {
        dt: 0.02,
        vel_decay: 0.95,
    };
    let env = ManagerBasedRlEnv::new(backend, Model::new()?, cfg, 32, Mode::Train, 99, &d)?;
    let nq = env.model().qpos();
    let q = floats(env.state.qpos.clone())?;
    let terrain = env.scene.terrain().expect("terrain sampler");
    let xs: Vec<f32> = (0..32).map(|i| q[i * nq]).collect();
    let ys: Vec<f32> = (0..32).map(|i| q[i * nq + 1]).collect();
    let hs = floats(
        terrain
            .sample_xy_raw(
                Tensor::from_data(TensorData::new(xs, [32, 1]), &d),
                Tensor::from_data(TensorData::new(ys, [32, 1]), &d),
            )
            .squeeze_dim::<1>(1),
    )?;
    let nominal = env.nominal_z() as f32;
    let mut saw_low = false;
    for i in 0..32 {
        let z = q[i * nq + 2];
        let expected_z = hs[i] + nominal;
        assert!(
            (z - expected_z).abs() < 1e-3,
            "world {i}: root z={z} != terrain_h ({}) + nominal ({nominal}) = {expected_z}",
            hs[i]
        );
        if hs[i] < 0.1 {
            saw_low = true;
        }
    }
    assert!(
        saw_low,
        "expected at least one world jittered off the central box"
    );
    Ok(())
}
