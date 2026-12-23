// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The game's wish as a predicted path: position and heading follow the
//! desired velocity / heading through critically damped springs (exact
//! closed form, so prediction at any horizon is one evaluation).

use crate::database::FUTURE_S;
use crate::skeleton::wrap_pi;
use bevy_math::Vec3;

const LN2: f32 = std::f32::consts::LN_2;

pub fn halflife_to_damping(h: f32) -> f32 {
    4.0 * LN2 / (h + 1e-5)
}

/// Critically damped spring of x towards `goal` (exact step).
pub fn spring_exact(x: &mut f32, v: &mut f32, goal: f32, halflife: f32, dt: f32) {
    let y = halflife_to_damping(halflife) / 2.0;
    let j0 = *x - goal;
    let j1 = *v + j0 * y;
    let e = (-y * dt).exp();
    *x = e * (j0 + j1 * dt) + goal;
    *v = e * (*v - j1 * y * dt);
}

/// Velocity spring: position integrates a velocity that springs to `want`.
fn pos_step(x: Vec3, v: Vec3, a: Vec3, want: Vec3, halflife: f32, dt: f32) -> (Vec3, Vec3, Vec3) {
    let y = halflife_to_damping(halflife) / 2.0;
    let j0 = v - want;
    let j1 = a + j0 * y;
    let e = (-y * dt).exp();
    let nx = e * (((-j1) / (y * y)) + ((-j0 - j1 * dt) / y)) + (j1 / (y * y)) + j0 / y + want * dt + x;
    let nv = e * (j0 + j1 * dt) + want;
    let na = e * (a - j1 * y * dt);
    (nx, nv, na)
}

/// What the player / AI asks for this frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct Wish {
    /// Desired ground velocity, world space (y ignored).
    pub velocity: Vec3,
    /// Desired heading; `None` = face where you go (or keep facing when still).
    pub facing: Option<f32>,
}

/// Simulated character: where the game wants the body to be.
#[derive(Clone, Copy, Debug)]
pub struct Simulation {
    pub pos: Vec3,
    pub vel: Vec3,
    pub acc: Vec3,
    pub yaw: f32,
    pub yaw_vel: f32,
    pub pos_halflife: f32,
    pub yaw_halflife: f32,
}

impl Simulation {
    pub fn new(pos: Vec3, yaw: f32) -> Self {
        Self { pos, vel: Vec3::ZERO, acc: Vec3::ZERO, yaw, yaw_vel: 0.0, pos_halflife: 0.27, yaw_halflife: 0.27 }
    }

    fn goal_yaw(&self, w: &Wish) -> f32 {
        match w.facing {
            Some(y) => y,
            None if w.velocity.length() > 0.2 => w.velocity.x.atan2(w.velocity.z),
            None => self.yaw,
        }
    }

    /// Advance by `dt`.
    pub fn step(&mut self, w: &Wish, dt: f32) {
        let want = Vec3::new(w.velocity.x, 0.0, w.velocity.z);
        (self.pos, self.vel, self.acc) = pos_step(self.pos, self.vel, self.acc, want, self.pos_halflife, dt);
        let goal = self.yaw + wrap_pi(self.goal_yaw(w) - self.yaw);
        spring_exact(&mut self.yaw, &mut self.yaw_vel, goal, self.yaw_halflife, dt);
        self.yaw = wrap_pi(self.yaw);
    }

    /// Predicted (position, heading) at [`FUTURE_S`].
    pub fn predict(&self, w: &Wish) -> [(Vec3, f32); 3] {
        let want = Vec3::new(w.velocity.x, 0.0, w.velocity.z);
        let goal = self.yaw + wrap_pi(self.goal_yaw(w) - self.yaw);
        FUTURE_S.map(|t| {
            let (p, _, _) = pos_step(self.pos, self.vel, self.acc, want, self.pos_halflife, t);
            let (mut y, mut yv) = (self.yaw, self.yaw_vel);
            spring_exact(&mut y, &mut yv, goal, self.yaw_halflife, t);
            (p, y)
        })
    }
}
