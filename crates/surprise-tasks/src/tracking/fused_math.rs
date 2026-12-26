//! CubeCL `Vec3` / `Quat` math helpers used by `tracking::fused_reward`.

use cubecl::prelude::*;

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub(crate) struct Vec3 {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) z: f32,
}

impl Assign for Vec3Expand {
    fn __expand_assign_method(&mut self, scope: &Scope, value: Self) {
        self.x.__expand_assign_method(scope, value.x);
        self.y.__expand_assign_method(scope, value.y);
        self.z.__expand_assign_method(scope, value.z);
    }
}

#[cube]
impl Vec3 {
    pub(crate) fn new(x: f32, y: f32, z: f32) -> Self {
        Vec3 { x, y, z }
    }

    pub(crate) fn load(data: &[f32], at: usize) -> Self {
        Self::new(data[at], data[at + 1], data[at + 2])
    }

    pub(crate) fn add_to(self, data: &mut [f32], at: usize) {
        data[at] += self.x;
        data[at + 1] += self.y;
        data[at + 2] += self.z;
    }

    pub(crate) fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }

    pub(crate) fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }

    pub(crate) fn scale(self, factor: f32) -> Self {
        Self::new(self.x * factor, self.y * factor, self.z * factor)
    }

    pub(crate) fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    pub(crate) fn norm_sq(self) -> f32 {
        self.dot(self)
    }

    pub(crate) fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub(crate) struct Quat {
    pub(crate) w: f32,
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) z: f32,
}

impl Assign for QuatExpand {
    fn __expand_assign_method(&mut self, scope: &Scope, value: Self) {
        self.w.__expand_assign_method(scope, value.w);
        self.x.__expand_assign_method(scope, value.x);
        self.y.__expand_assign_method(scope, value.y);
        self.z.__expand_assign_method(scope, value.z);
    }
}

#[cube]
impl Quat {
    pub(crate) fn new(w: f32, x: f32, y: f32, z: f32) -> Self {
        Quat { w, x, y, z }
    }

    pub(crate) fn from_vector(w: f32, vector: Vec3) -> Self {
        Self::new(w, vector.x, vector.y, vector.z)
    }

    pub(crate) fn vector(self) -> Vec3 {
        Vec3::new(self.x, self.y, self.z)
    }

    pub(crate) fn load(data: &[f32], at: usize) -> Self {
        Self::new(data[at], data[at + 1], data[at + 2], data[at + 3])
    }

    pub(crate) fn add_to(self, data: &mut [f32], at: usize) {
        data[at] += self.w;
        data[at + 1] += self.x;
        data[at + 2] += self.y;
        data[at + 3] += self.z;
    }

    pub(crate) fn conjugate(self) -> Self {
        Self::new(self.w, -self.x, -self.y, -self.z)
    }

    pub(crate) fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
            self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
        )
    }

    pub(crate) fn mul_conj(self, r: Self) -> Self {
        self.mul(r.conjugate())
    }

    pub(crate) fn mul_conj_vjp_q(g_e: Self, r: Self) -> Self {
        let gv = g_e.vector();
        let rv = r.vector();
        Self::from_vector(
            g_e.w * r.w - gv.dot(rv),
            rv.scale(g_e.w).add(gv.scale(r.w)).sub(rv.cross(gv)),
        )
    }

    pub(crate) fn geodesic_angle_sq(self, r: Self) -> f32 {
        let e = self.mul_conj(r);
        let ev = e.vector();
        let b = f32::sqrt(ev.dot(ev) + 1e-12);
        let theta = 2.0 * f32::atan2(b, f32::abs(e.w));
        theta * theta
    }

    pub(crate) fn geodesic_angle_sq_bwd(self, r: Self, grad: f32) -> AngleGradPair {
        let e = self.mul_conj(r);
        let ev = e.vector();
        let b = f32::sqrt(ev.dot(ev) + 1e-12);
        let a = f32::abs(e.w);
        let scale = grad * 8.0 * f32::atan2(b, a) / (a * a + b * b);
        let w = scale * (-b) * select(e.w >= 0.0, 1.0, -1.0);
        let v = ev.scale(scale * a / b);
        let rv = r.vector();
        let qv = self.vector();
        let dq = Self::from_vector(
            w * r.w - v.dot(rv),
            rv.scale(w).add(v.scale(r.w)).sub(rv.cross(v)),
        );
        let dr = Self::from_vector(
            w * self.w + v.dot(qv),
            qv.scale(w).sub(v.scale(self.w)).sub(v.cross(qv)),
        );
        AngleGradPair { dq, dr }
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub(crate) struct AngleGradPair {
    pub(crate) dq: Quat,
    pub(crate) dr: Quat,
}
