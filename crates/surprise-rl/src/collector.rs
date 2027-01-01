//! Differentiable BPTT rollout collection and deterministic evaluation helpers over any
//! [`VecEnv`] / [`DiffVecEnv`] and [`ActorPolicy`].

use crate::policy::ActorPolicy;
use crate::random::{Key, Keys};
use crate::{Error, Learner, Result, RolloutWindow, clip_cotangents_grouped};
use burn::tensor::{Bool, Device, FloatDType, Tensor, TensorData};
use std::collections::BTreeMap;
use std::time::Instant;
use surprise_lab::envs::{DiffVecEnv, ObsBatch, StepGrads, VecEnv};

const GAMMA: f64 = 0.99;
const NOISE: f64 = 0.25;

fn noise(shape: [usize; 2], device: &Device, key: Key) -> Result<Tensor<2>> {
    let [n, m] = shape;
    Ok(Keys::root(key, device)
        .normal(n * m)
        .map_err(|source| Error::Initialization {
            input: n,
            output: m,
            source,
        })?
        .reshape(shape)
        * NOISE)
}

/// Evaluates one deterministic EMA policy action step for any [`ActorPolicy`], updating `hidden`
/// in place.
pub fn eval_act_step<P: ActorPolicy>(
    learner: &Learner<P>,
    obs: &ObsBatch,
    hidden: &mut P::Hidden,
) -> Result<Tensor<2>> {
    let (action, next_h) = learner.eval_act(obs, hidden)?;
    *hidden = next_h;
    Ok(action)
}

/// Fetches a required observation group tensor from an [`ObsBatch`], returning a descriptive error
/// when absent.
pub fn required_obs<'a>(obs: &'a ObsBatch, group: &str) -> Result<&'a Tensor<2>> {
    obs.get(group)
        .ok_or_else(|| Error::Invalid(format!("missing observation group `{group}`")))
}

/// Summary returned by [`BpttRolloutCollector::eval_episode`] for any [`VecEnv`].
#[derive(Clone, Debug, PartialEq)]
pub struct VecEvalSummary {
    pub num_envs: usize,
    pub steps_executed: usize,
    pub mean_episode_return: f64,
    pub mean_step_reward: f64,
    pub survival_rate: f64,
    pub terminated_count: usize,
    pub truncated_count: usize,
    pub world_steps: Vec<u32>,
    pub world_terminated: Vec<bool>,
    pub world_returns: Vec<f64>,
    pub metrics: BTreeMap<String, f64>,
}

/// Output of one differentiable BPTT rollout window from [`BpttRolloutCollector::collect_bptt`].
pub struct BpttRollout<W> {
    pub loss: f32,
    pub forward_s: f64,
    pub backward_s: f64,
    pub batch: RolloutWindow<W>,
    pub done_frac: f32,
    pub metrics: BTreeMap<String, f64>,
}

struct BpttStep<E: DiffVecEnv, P: ActorPolicy> {
    cache: P::StepCache,
    critic_post: Tensor<2>,
    hidden_prev: P::Hidden,
    discount: Tensor<1>,
    terminated: Tensor<1, Bool>,
    truncated: Tensor<1, Bool>,
    done: Tensor<1, Bool>,
    tape: E::Tape,
}

fn sanitize<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    let bad = x.clone().is_finite().bool_not();
    x.mask_fill(bad, 0.0)
}

/// Generic rollout collector operating over any [`VecEnv`] / [`DiffVecEnv`] and [`ActorPolicy`].
#[derive(Clone, Copy, Debug)]
pub struct BpttRolloutCollector {
    horizon: usize,
}

impl BpttRolloutCollector {
    pub fn new(horizon: usize) -> Result<Self> {
        if horizon == 0 {
            return Err(Error::Invalid("rollout horizon must be positive".into()));
        }
        Ok(Self { horizon })
    }

    #[must_use]
    pub const fn horizon(&self) -> usize {
        self.horizon
    }

    /// Resets `env` and evaluates a policy closure for up to `self.horizon` steps.
    pub fn eval_episode<E, F>(&self, env: &mut E, policy: F) -> Result<VecEvalSummary>
    where
        E: VecEnv,
        F: FnMut(&ObsBatch) -> Result<Tensor<2>>,
    {
        let obs = env.reset(None)?;
        self.eval_from_obs(env, obs, policy)
    }

    /// Evaluates a policy closure starting from an already-reset `initial_obs` for up to
    /// `self.horizon` steps, keeping all episode accumulators on-device until the final readback.
    pub fn eval_from_obs<E, F>(
        &self,
        env: &mut E,
        mut obs: ObsBatch,
        mut policy: F,
    ) -> Result<VecEvalSummary>
    where
        E: VecEnv,
        F: FnMut(&ObsBatch) -> Result<Tensor<2>>,
    {
        let n = env.num_envs();
        if n == 0 {
            return Err(Error::Invalid(
                "VecEnv must have at least 1 environment".into(),
            ));
        }
        let _ = u32::try_from(self.horizon)?;
        let _ = env.drain_metrics();

        struct GpuEvalState {
            live: Tensor<1, Bool>,
            steps: Tensor<1>,
            returns: Tensor<1>,
            terminated: Tensor<1, Bool>,
            truncated: Tensor<1, Bool>,
        }

        let mut state: Option<GpuEvalState> = None;
        let mut steps_executed = 0usize;

        for step in 0..self.horizon {
            crate::signal::check_interrupted()?;
            let actions = policy(&obs)?;
            let out = env.step(&actions)?;
            steps_executed += 1;
            if out.reward.dims() != [n]
                || out.terminated.dims() != [n]
                || out.truncated.dims() != [n]
            {
                return Err(Error::Invalid(format!(
                    "VecEnv step output length mismatch for {n} envs"
                )));
            }

            let cur = state.unwrap_or_else(|| {
                let device = out.reward.device();
                GpuEvalState {
                    live: Tensor::<1, Bool>::from_data(
                        TensorData::new(vec![true; n], [n]),
                        &device,
                    ),
                    steps: Tensor::<1>::zeros([n], &device),
                    returns: Tensor::<1>::zeros([n], &device),
                    terminated: Tensor::<1, Bool>::from_data(
                        TensorData::new(vec![false; n], [n]),
                        &device,
                    ),
                    truncated: Tensor::<1, Bool>::from_data(
                        TensorData::new(vec![false; n], [n]),
                        &device,
                    ),
                }
            });

            let not_live = cur.live.clone().bool_not();
            let steps = cur.steps + cur.live.clone().float();
            let returns = cur.returns + out.reward.mask_fill(not_live, 0.0);
            let newly_term = cur.live.clone().bool_and(out.terminated.clone());
            let newly_trunc = cur
                .live
                .clone()
                .bool_and(out.terminated.clone().bool_not())
                .bool_and(out.truncated.clone());
            let terminated = cur.terminated.bool_or(newly_term);
            let truncated = cur.truncated.bool_or(newly_trunc);
            let done_step = out.terminated.bool_or(out.truncated);
            let live = cur.live.bool_and(done_step.bool_not());

            let should_break = (step + 1).is_multiple_of(64)
                && step + 1 < self.horizon
                && !live.clone().any().into_scalar::<bool>();

            state = Some(GpuEvalState {
                live,
                steps,
                returns,
                terminated,
                truncated,
            });
            obs = out.obs;

            if should_break {
                break;
            }
        }

        let final_state = state
            .ok_or_else(|| Error::Invalid("eval horizon must execute at least one step".into()))?;
        let packed = Tensor::cat(
            vec![
                final_state.steps.unsqueeze_dim::<2>(1),
                final_state.returns.unsqueeze_dim::<2>(1),
                final_state.terminated.float().unsqueeze_dim::<2>(1),
                final_state.truncated.float().unsqueeze_dim::<2>(1),
            ],
            1,
        )
        .try_into_data()?
        .try_into_vec::<f32>()?;
        if packed.len() != n * 4 {
            return Err(Error::Invalid(format!(
                "VecEnv step output length mismatch for {n} envs"
            )));
        }

        let mut world_steps = Vec::with_capacity(n);
        let mut world_returns = Vec::with_capacity(n);
        let mut terminated_flags = Vec::with_capacity(n);
        let mut truncated_flags = Vec::with_capacity(n);
        for i in 0..n {
            world_steps.push(packed[4 * i].round() as u32);
            world_returns.push(f64::from(packed[4 * i + 1]));
            terminated_flags.push(packed[4 * i + 2] > 0.5);
            truncated_flags.push(packed[4 * i + 3] > 0.5);
        }

        let terminated_count = terminated_flags.iter().filter(|&&f| f).count();
        let truncated_count = truncated_flags.iter().filter(|&&f| f).count();
        let survived = n.saturating_sub(terminated_count);
        let total_return: f64 = world_returns.iter().sum();
        let total_steps: u64 = world_steps.iter().map(|&s| u64::from(s)).sum();

        Ok(VecEvalSummary {
            num_envs: n,
            steps_executed,
            mean_episode_return: total_return / n as f64,
            mean_step_reward: total_return / total_steps.max(1) as f64,
            survival_rate: survived as f64 / n as f64,
            terminated_count,
            truncated_count,
            world_steps,
            world_terminated: terminated_flags,
            world_returns,
            metrics: env.drain_metrics(),
        })
    }

    /// Evaluates a policy closure starting from `initial_obs`, invoking `on_step` after every
    /// environment step with the per-world `live` mask.
    pub fn eval_from_obs_with_hook<E, F, H>(
        &self,
        env: &mut E,
        mut obs: ObsBatch,
        mut policy: F,
        mut on_step: H,
    ) -> Result<VecEvalSummary>
    where
        E: VecEnv,
        F: FnMut(&ObsBatch) -> Result<Tensor<2>>,
        H: FnMut(&E, &[bool]) -> Result<()>,
    {
        let n = env.num_envs();
        if n == 0 {
            return Err(Error::Invalid(
                "VecEnv must have at least 1 environment".into(),
            ));
        }
        let _ = u32::try_from(self.horizon)?;
        let _ = env.drain_metrics();
        let mut live = vec![true; n];
        let mut terminated_flags = vec![false; n];
        let mut truncated_flags = vec![false; n];
        let mut world_returns = vec![0.0f64; n];
        let mut world_steps = vec![0u32; n];
        let mut steps_executed = 0usize;

        for _ in 0..self.horizon {
            crate::signal::check_interrupted()?;
            let actions = policy(&obs)?;
            let out = env.step(&actions)?;
            steps_executed += 1;
            on_step(env, &live)?;
            if out.reward.dims() != [n]
                || out.terminated.dims() != [n]
                || out.truncated.dims() != [n]
            {
                return Err(Error::Invalid(format!(
                    "VecEnv step output length mismatch for {n} envs"
                )));
            }
            let packed = Tensor::cat(
                vec![
                    out.reward.unsqueeze_dim::<2>(1),
                    out.terminated.float().unsqueeze_dim::<2>(1),
                    out.truncated.float().unsqueeze_dim::<2>(1),
                ],
                1,
            )
            .try_into_data()?
            .try_into_vec::<f32>()?;
            if packed.len() != n * 3 {
                return Err(Error::Invalid(format!(
                    "VecEnv step output length mismatch for {n} envs"
                )));
            }
            for i in 0..n {
                if !live[i] {
                    continue;
                }
                let rew_i = packed[3 * i];
                let term_i = packed[3 * i + 1] > 0.5;
                let trunc_i = packed[3 * i + 2] > 0.5;
                world_steps[i] += 1;
                world_returns[i] += f64::from(rew_i);
                if term_i {
                    terminated_flags[i] = true;
                    live[i] = false;
                } else if trunc_i {
                    truncated_flags[i] = true;
                    live[i] = false;
                }
            }
            obs = out.obs;
            if !live.iter().any(|&v| v) {
                break;
            }
        }

        let terminated_count = terminated_flags.iter().filter(|&&f| f).count();
        let truncated_count = truncated_flags.iter().filter(|&&f| f).count();
        let survived = n.saturating_sub(terminated_count);
        let total_return: f64 = world_returns.iter().sum();
        let total_steps: u64 = world_steps.iter().map(|&s| u64::from(s)).sum();

        Ok(VecEvalSummary {
            num_envs: n,
            steps_executed,
            mean_episode_return: total_return / n as f64,
            mean_step_reward: total_return / total_steps.max(1) as f64,
            survival_rate: survived as f64 / n as f64,
            terminated_count,
            truncated_count,
            world_steps,
            world_terminated: terminated_flags,
            world_returns,
            metrics: env.drain_metrics(),
        })
    }

    /// Runs one differentiable NablaPO rollout window over any [`DiffVecEnv`] and [`ActorPolicy`],
    /// updating `obs` and `hidden` in place for the next window and returning exact multi-step BPTT
    /// action gradients packaged into a [`RolloutWindow<P::WindowObs>`].
    pub fn collect_bptt<E: DiffVecEnv, P: ActorPolicy>(
        &self,
        env: &mut E,
        obs: &mut ObsBatch,
        learner: &Learner<P>,
        hidden: &mut P::Hidden,
        window_key: Key,
    ) -> Result<BpttRollout<P::WindowObs>> {
        let horizon = self.horizon;
        let n = env.num_envs();
        if n == 0 {
            return Err(Error::Invalid(
                "DiffVecEnv must have at least 1 environment".into(),
            ));
        }
        let spec = learner.spec();
        let critic_group = spec.critic.obs_group.as_str();
        let d = required_obs(obs, P::primary_obs_group(&spec.actor))?.device();
        let storage = if d.supports_dtype(FloatDType::BF16) {
            FloatDType::BF16
        } else {
            FloatDType::F32
        };
        let initial_hidden = hidden.clone();

        let mut discount = Tensor::ones([n], &d);
        let mut returns = discount.zeros_like();
        let mut steps = Vec::with_capacity(horizon);
        let mut actions = Vec::with_capacity(horizon);
        let mut critic_pre = Vec::with_capacity(horizon);
        let mut critic_post_seq = Vec::with_capacity(horizon);
        let mut rewards = Vec::with_capacity(horizon);
        let mut terminals = Vec::with_capacity(horizon);
        let mut dones = Vec::with_capacity(horizon);
        let mut next_values = Vec::with_capacity(horizon);
        let mut last_tail: Option<(Tensor<1>, Tensor<1, Bool>)> = None;

        let timer = Instant::now();
        for t in 0..horizon {
            crate::signal::check_interrupted()?;
            let key = window_key.child(u32::try_from(t)?);
            let critic_obs = required_obs(obs, critic_group)?.clone();
            let hidden_prev = hidden.clone();

            let step_out = learner.act_bptt_step(obs, hidden, t > 0)?;
            let action = step_out.action;
            let actual = action.clone() + noise(action.dims(), &d, key)?;

            let (out, tape) = env.step_diff(&actual)?;
            let reward = sanitize(out.reward);
            let terminated = out.terminated;
            let truncated = out.truncated;
            let done = terminated.clone().bool_or(truncated.clone());

            let post_critic = out
                .pre_reset_obs
                .get(critic_group)
                .or_else(|| out.obs.get(critic_group))
                .ok_or_else(|| Error::Invalid("missing post-step critic observation".into()))?
                .clone();
            let value = sanitize(learner.value(&post_critic)?.inner());
            let bootstrap = done.clone().bool_and(terminated.clone().bool_not());
            let boot = (value.clone() * GAMMA).mask_fill(bootstrap.bool_not(), 0.0);
            returns = returns + discount.clone() * (reward.clone() + boot);

            if t + 1 == horizon {
                last_tail = Some((value.clone(), done.clone()));
            }

            actions.push(action);
            critic_pre.push(critic_obs.cast(storage));
            critic_post_seq.push(post_critic.clone().cast(storage));
            rewards.push(reward);
            terminals.push(terminated.clone());
            dones.push(done.clone());
            next_values.push(value);

            let new_discount = (discount.clone() * GAMMA).mask_fill(done.clone(), 1.0);
            *hidden = learner.mask_done_hidden(step_out.next_hidden, &done);
            *obs = out.obs;

            steps.push(BpttStep::<E, P> {
                cache: step_out.cache,
                critic_post: post_critic,
                hidden_prev,
                discount,
                terminated,
                truncated,
                done,
                tape,
            });
            discount = new_discount;
        }

        let (last_value, last_done) = last_tail.ok_or_else(|| {
            Error::Invalid("BPTT rollout horizon must execute at least one step".into())
        })?;
        let tail_term = (discount * last_value).mask_fill(last_done, 0.0);
        let loss_t = (returns + tail_term).mean().neg();
        let trunc_t: Tensor<2, Bool> =
            Tensor::stack(steps.iter().map(|s| s.truncated.clone()).collect(), 0);
        let any_trunc_f32: Tensor<1> = trunc_t.any_dim(1).squeeze_dim::<1>(1).float();
        let fwd_summary = Tensor::cat(vec![loss_t, any_trunc_f32], 0)
            .try_into_data()?
            .try_into_vec::<f32>()?;
        if fwd_summary.len() != horizon + 1 {
            return Err(Error::Invalid(format!(
                "forward summary readback length mismatch: expected {}, got {}",
                horizon + 1,
                fwd_summary.len()
            )));
        }
        let loss = fwd_summary[0];
        let any_trunc_per_step: Vec<bool> = fwd_summary[1..].iter().map(|&v| v > 0.5).collect();
        let forward_s = timer.elapsed().as_secs_f64();

        // Exact reverse-mode multi-step BPTT through `DiffVecEnv`.
        let timer = Instant::now();
        let inv_n = -1.0 / (n as f64);
        let mut raw = Vec::with_capacity(horizon);
        let mut carry: Option<E::StateCotangent> = None;
        let mut d_hidden: Option<P::Hidden> = None;

        for (t, step) in steps.iter().enumerate().rev() {
            crate::signal::check_interrupted()?;
            let last = carry.is_none();
            let mut d_obs = BTreeMap::new();
            if last || any_trunc_per_step[t] {
                let skip = if last {
                    step.terminated.clone()
                } else {
                    step.terminated
                        .clone()
                        .bool_or(step.truncated.clone().bool_not())
                };
                let w_val = (step.discount.clone() * (inv_n * GAMMA)).mask_fill(skip, 0.0);
                let d_critic = learner.value_vjp(&step.critic_post, &w_val)?;
                d_obs.insert(critic_group.to_owned(), d_critic);
            }
            let d_reward = step.discount.clone() * inv_n;
            let (ga, state_grad) =
                env.step_vjp(&step.tape, &StepGrads { d_obs, d_reward }, carry.as_ref())?;
            raw.push(ga.clone());

            if t > 0 {
                let clipped_ga = clip_cotangents_grouped(&ga, learner.action_layout())?;
                let vjp = learner.actor_bptt_vjp(
                    &step.cache,
                    &step.hidden_prev,
                    &clipped_ga,
                    d_hidden.as_ref(),
                    &step.done,
                )?;
                d_hidden = vjp.d_hidden_prev;
                carry = Some(env.obs_vjp(&step.tape, &vjp.d_obs, state_grad)?);
            }
        }
        raw.reverse();

        let caches: Vec<P::StepCache> = steps.into_iter().map(|s| s.cache).collect();
        let actor_obs = learner
            .policy()
            .pack_window(&caches, initial_hidden, storage)?;

        let done_t: Tensor<2, Bool> = Tensor::stack(dones, 0);
        let done_frac = done_t.clone().float().mean().into_scalar::<f32>();
        let batch = RolloutWindow {
            actor_obs,
            action: Tensor::stack(actions, 0),
            raw_loss_action_grad: Tensor::stack(raw, 0),
            critic_pre: Tensor::stack(critic_pre, 0),
            critic_post: Tensor::stack(critic_post_seq, 0),
            reward: Tensor::stack(rewards, 0),
            terminal: Tensor::stack(terminals, 0),
            done: done_t,
            next_value: Tensor::stack(next_values, 0),
        };
        let metrics = env.drain_metrics();
        Ok(BpttRollout {
            loss,
            forward_s,
            backward_s: timer.elapsed().as_secs_f64(),
            batch,
            done_frac,
            metrics,
        })
    }
}
