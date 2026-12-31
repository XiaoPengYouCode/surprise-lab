//! Generic `#[comptime]`-specialized CubeCL Metal physics forward & analytical
//! reverse-mode adjoint kernels for arbitrary [`EngineModel`] / [`Layout`] robots.
//!
//! Launches 1 32-lane cooperative threadgroup per world (`CubeDim::new_1d(32)`),
//! holding the tree-sparse mass matrix `M(q)` / Cholesky factor `L` (from
//! `crate::layout::SparsePattern`), Newton Hessian `H`, and DOF vectors in on-chip
//! `Shared<[f32]>` memory (for `nv <= 48`, with seamless device fallback for 64+
//! DOF forests). Supports single-tree and multi-tree forests with free, hinge,
//! and slide joints, Plane/Sphere/Capsule/Box/Cylinder explicit pairs, pyramidal
//! friction, joint limits, primal Newton + line search, `implicitfast`, tape
//! recording, and analytical IFT reverse-mode VJPs.
// CubeCL requires initializing mutable locals with literals before conditional or
// parameter-derived reassignment (to emit `cube.ptr` instead of `cube.index`), and
// explicit `a[i] = a[i] + x` writes instead of compound assignment on slices.
#![allow(
    unused_assignments,
    clippy::assign_op_pattern,
    clippy::manual_swap,
    clippy::too_many_arguments,
    clippy::needless_range_loop
)]

mod collision;
mod constraints;
mod dims;
mod forward;
mod kernels;
mod kinematics;
mod linalg;
mod pack;
mod physics_eval;
mod vjp;
mod vjp_rnea;

pub(crate) use kernels::{launch_step, launch_vjp};
pub(crate) use pack::PackedForestModel;
