//! Physics engine backend trait and [`surprise_engine::ForestEngine`] adapter.

use crate::envs::env_view::KinematicsQuery;
use crate::error::Result;
use burn::tensor::Tensor;
use std::sync::Arc;

pub use surprise_engine::{Domain, PhysicsDr, State as Physics, StepResult};

/// Minimal physics engine abstraction allowing [`super::ManagerBasedRlEnv`] to run identically
/// against Metal [`surprise_engine::ForestEngine`] or CPU test doubles.
pub trait PhysicsBackend {
    type Tape;

    fn forward_with_dr(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> Result<StepResult>;

    fn step_with_dr(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> Result<(StepResult, Self::Tape)>;

    fn vjp_with_dr(
        &self,
        tape: &Self::Tape,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
        dq_out: &Tensor<2>,
        dv_out: &Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>)>;

    /// Compute forward rigid-body kinematics when supported by the backend (default `Ok(None)`).
    fn kinematics(
        &self,
        _state: &Physics,
        _domain: &Domain,
    ) -> Result<Option<surprise_engine::Kinematics>> {
        Ok(None)
    }

    /// Backpropagate kinematics sensitivities into `(dq, dv)` when supported (default `Ok(None)`).
    fn kinematics_vjp(
        &self,
        _state: &Physics,
        _domain: &Domain,
        _grad: &surprise_engine::Kinematics,
    ) -> Result<Option<(Tensor<2>, Tensor<2>)>> {
        Ok(None)
    }

    /// Drops transient solver scratchpad buffers back to the device memory pool (default no-op).
    fn drop_work_scratch(&self) {}

    /// Releases cached scratchpad buffers and asks the device pool to reclaim empty pages (default no-op).
    fn release_scratch(&self) {}
}

impl PhysicsBackend for Arc<surprise_engine::ForestEngine> {
    type Tape = surprise_engine::ForestTape;

    fn forward_with_dr(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> Result<StepResult> {
        Ok(self.as_ref().forward_with_dr(state, ctrl, domain, dr)?)
    }

    fn step_with_dr(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> Result<(StepResult, Self::Tape)> {
        Ok(self.as_ref().step_with_dr(state, ctrl, domain, dr)?)
    }

    fn vjp_with_dr(
        &self,
        tape: &Self::Tape,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
        dq_out: &Tensor<2>,
        dv_out: &Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
        Ok(self
            .as_ref()
            .vjp_with_dr(tape, domain, dr, dq_out, dv_out)?)
    }

    fn kinematics(
        &self,
        state: &Physics,
        domain: &Domain,
    ) -> Result<Option<surprise_engine::Kinematics>> {
        Ok(Some(self.as_ref().kinematics(state, domain)?))
    }

    fn kinematics_vjp(
        &self,
        state: &Physics,
        domain: &Domain,
        grad: &surprise_engine::Kinematics,
    ) -> Result<Option<(Tensor<2>, Tensor<2>)>> {
        Ok(Some(self.as_ref().kinematics_vjp(state, domain, grad)?))
    }

    fn drop_work_scratch(&self) {
        self.as_ref().drop_work_scratch();
    }

    fn release_scratch(&self) {
        self.as_ref().release_scratch();
    }
}

impl<B: PhysicsBackend> KinematicsQuery for B {
    fn query_kinematics(
        &self,
        state: &Physics,
        domain: &Domain,
    ) -> Result<Option<surprise_engine::Kinematics>> {
        self.kinematics(state, domain)
    }
}
