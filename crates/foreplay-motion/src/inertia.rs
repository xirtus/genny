// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Inertialization: when playback jumps to another frame, the difference
//! between the old and new pose (and their velocities) becomes an offset
//! that decays to zero on a critically damped curve. Only the new motion is
//! evaluated; nothing pops and nothing is averaged into mush.

use bevy_math::{Quat, Vec3};

fn decay(x: Vec3, v: Vec3, halflife: f32, dt: f32) -> (Vec3, Vec3) {
    let y = crate::control::halflife_to_damping(halflife) / 2.0;
    let j1 = v + x * y;
    let e = (-y * dt).exp();
    (e * (x + j1 * dt), e * (v - j1 * y * dt))
}

fn log_q(q: Quat) -> Vec3 {
    let q = if q.w < 0.0 { -q } else { q };
    let (axis, angle) = q.to_axis_angle();
    if angle.abs() < 1e-6 { Vec3::ZERO } else { axis * angle }
}

fn exp_v(v: Vec3) -> Quat {
    let a = v.length();
    if a < 1e-6 { Quat::IDENTITY } else { Quat::from_axis_angle(v / a, a) }
}

#[derive(Clone, Debug)]
pub struct Inertializer {
    pub halflife: f32,
    rot_off: Vec<Vec3>,
    rot_vel: Vec<Vec3>,
    hips_off: Vec3,
    hips_vel: Vec3,
}

/// Pose in the character frame plus its velocities.
#[derive(Clone, Debug)]
pub struct PoseVel {
    pub rot: Vec<Quat>,
    pub hips: Vec3,
    /// Angular velocity per joint (local, rad/s as rotation vector).
    pub ang: Vec<Vec3>,
    pub hips_vel: Vec3,
}

impl Inertializer {
    pub fn new(joints: usize, halflife: f32) -> Self {
        Self { halflife, rot_off: vec![Vec3::ZERO; joints], rot_vel: vec![Vec3::ZERO; joints], hips_off: Vec3::ZERO, hips_vel: Vec3::ZERO }
    }

    /// Record a jump from `src` (what was on screen) to `dst` (new frame).
    pub fn transition(&mut self, src: &PoseVel, dst: &PoseVel) {
        for j in 0..self.rot_off.len() {
            self.rot_off[j] = log_q(src.rot[j] * dst.rot[j].inverse());
            self.rot_vel[j] = src.ang[j] - dst.ang[j];
        }
        self.hips_off = src.hips - dst.hips;
        self.hips_vel = src.hips_vel - dst.hips_vel;
    }

    /// Decay one step and apply the offsets to `pose` (in place).
    pub fn apply(&mut self, pose: &mut PoseVel, dt: f32) {
        for j in 0..self.rot_off.len() {
            (self.rot_off[j], self.rot_vel[j]) = decay(self.rot_off[j], self.rot_vel[j], self.halflife, dt);
            pose.rot[j] = (exp_v(self.rot_off[j]) * pose.rot[j]).normalize();
            pose.ang[j] += self.rot_vel[j];
        }
        (self.hips_off, self.hips_vel) = decay(self.hips_off, self.hips_vel, self.halflife, dt);
        pose.hips += self.hips_off;
        pose.hips_vel += self.hips_vel;
    }
}

/// Angular velocity taking `a` to `b` in `dt`, expressed like the offsets.
pub fn ang_vel(a: Quat, b: Quat, dt: f32) -> Vec3 {
    log_q(b * a.inverse()) / dt
}
