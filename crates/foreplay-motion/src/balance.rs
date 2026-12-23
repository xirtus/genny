// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A rider's body as a weight of its own on a moving bike.
//!
//! [`crate::riding`] knows where a body goes on a bike that stands still.
//! Here the hips, the chest and the head hang on springs from there: legs,
//! back and neck. What the bike does under them pushes them about, they catch
//! up late and a little too far, and the rider answers: braced against the
//! brakes after the first surge, weight on the pedal that goes down with the
//! bike rocking the other way, shoulders into a bend before the bike is in
//! it, small corrections when nearly standing still.
//!
//! Nothing is random, so the same ride gives the same movement.

use crate::joints::soft_limit;
use bevy_math::{Quat, Vec3};
use std::f32::consts::TAU;

const G: f32 = 9.81;
/// Longest step the springs take at once (s).
const STEP: f32 = 1.0 / 120.0;

/// How far the body is from its place at rest, in the bike's frame: +Z ahead,
/// +Y up, +X left. Turns are (forwards, to the left, top to the right) about
/// +X, +Y and +Z (rad).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sway {
    /// Of the hips (m).
    pub hips: Vec3,
    pub pelvis: Vec3,
    pub chest: Vec3,
    pub head: Vec3,
    /// How far each knee opens outwards, left, right (0..1).
    pub knees: [f32; 2],
}

impl Sway {
    /// The turn meant by three of these angles.
    #[must_use]
    pub fn turn(v: Vec3) -> Quat {
        Quat::from_rotation_z(v.z) * Quat::from_rotation_y(v.y) * Quat::from_rotation_x(v.x)
    }
}

/// What the bike and the rider's legs do now.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ridden {
    /// Of the bike in the world (m/s), and how it stands there.
    pub velocity: Vec3,
    pub turn: Quat,
    /// Lean of the bike and the one the rider wants, right positive (rad).
    pub lean: f32,
    pub wanted: f32,
    /// Turn of the cranks from the left foot in front, and how hard the legs
    /// push (0..1). No effort on pegs.
    pub crank: f32,
    pub effort: f32,
    /// 0 sitting to 1 standing.
    pub standing: f32,
    /// How much the bike is thrown about under the body: 1 for a BMX or a
    /// dirt bike, 0 for a heavy one that is leant with.
    pub loose: f32,
    pub flying: bool,
    /// A foot is on the ground (0..1).
    pub held: f32,
}

impl Default for Ridden {
    fn default() -> Self {
        Self { velocity: Vec3::ZERO, turn: Quat::IDENTITY, lean: 0.0, wanted: 0.0, crank: 0.0, effort: 0.0, standing: 0.0, loose: 1.0, flying: false, held: 0.0 }
    }
}

/// Something on a spring.
#[derive(Clone, Copy, Debug, Default)]
struct Hung {
    at: Vec3,
    rate: Vec3,
}

impl Hung {
    /// `quick`: natural frequency (rad/s) and `calm`: share of critical
    /// damping, per axis.
    fn step(&mut self, goal: Vec3, push: Vec3, quick: Vec3, calm: f32, dt: f32) {
        self.rate += (push + quick * quick * (goal - self.at) - self.rate * quick * (2.0 * calm)) * dt;
        self.at += self.rate * dt;
    }
}

/// The moving part of one rider.
#[derive(Clone, Debug, Default)]
pub struct Balance {
    hips: Hung,
    chest: Hung,
    head: Hung,
    /// Velocity of the last step; none before the first.
    was: Option<Vec3>,
    /// The push felt now and the one the body is used to.
    felt: Vec3,
    used: Vec3,
    /// Pedalling as the body does it, without steps.
    effort: f32,
    air: f32,
    slope: f32,
    lean: f32,
    time: f32,
    out: Sway,
    rock: f32,
}

fn smooth(from: f32, to: f32, x: f32) -> f32 {
    let t = ((x - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Softly between -1 and 1 and never the same twice in a ride.
fn wander(t: f32, k: f32) -> f32 {
    0.5 * (t * 1.13 + k).sin() + 0.3 * (t * 2.17 + 2.3 * k).sin() + 0.2 * (t * 3.71 + 4.1 * k).sin()
}

impl Balance {
    /// Where the body is now.
    #[must_use]
    pub fn sway(&self) -> Sway {
        self.out
    }

    /// How far the bike itself is tipped by the arms, right positive (rad):
    /// to be added to its lean.
    #[must_use]
    pub fn rock(&self) -> f32 {
        self.rock
    }

    pub fn step(&mut self, r: &Ridden, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        let was = self.was.replace(r.velocity).unwrap_or(r.velocity);
        let pull = (r.velocity - was) / dt;
        let n = (dt / STEP).ceil().clamp(1.0, 30.0);
        for _ in 0..n as usize {
            self.tick(r, pull, dt / n);
        }
    }

    fn tick(&mut self, r: &Ridden, pull: Vec3, dt: f32) {
        self.time += dt;
        let ease = |rate: f32| 1.0 - (-rate * dt).exp();
        // ---- what pushes the body about, as felt on the bike
        let weight = r.turn.inverse() * -(pull + Vec3::Y * G) + Vec3::Y * G;
        // a knock lasts one step only, and is felt all the same
        self.felt = (self.felt + (weight - self.felt) * ease(28.0)).clamp_length_max(26.0);
        self.used += (self.felt - self.used) * ease(2.2);
        let push = self.felt - 0.75 * self.used;

        let stand = r.standing.clamp(0.0, 1.0);
        let free = (1.0 - r.held).clamp(0.0, 1.0);
        self.effort += (r.effort.clamp(0.0, 1.0) - self.effort) * ease(5.0);
        self.air += (f32::from(u8::from(r.flying)) - self.air) * ease(if r.flying { 5.0 } else { 12.0 });
        let speed = r.velocity.length();
        let nose = (r.turn * Vec3::Z).y.clamp(-1.0, 1.0);
        self.slope += (nose - self.slope) * ease(4.0);
        // into the bend before the bike is
        let lead = soft_limit(r.wanted - r.lean, 0.25, 0.20);
        self.lean += (r.lean - self.lean) * ease(9.0);
        let lean = soft_limit(self.lean, 0.5, 0.3);

        // ---- pedalling: +1 when all the weight is on the left foot
        let (down, ahead) = r.crank.sin_cos();
        let work = self.effort * free * (1.0 - self.air);
        let hard = work * (0.18 + 0.82 * stand);
        self.rock = hard * (0.35 + 0.65 * r.loose) * 0.115 * (r.crank + 0.25).sin();

        // ---- hardly moving: a balancing act
        let wobble = (1.0 - smooth(1.2, 5.0, speed)) * free * (0.35 + 0.65 * stand);
        let t = self.time;
        // and nobody ever sits like a stone
        let alive = 0.25 + 0.75 * wobble;

        let down_hill = (-self.slope).max(0.0);
        let up_hill = self.slope.max(0.0);
        let mut hips = Vec3::new(
            // over the pedal, against the rocking bike
            hard * 0.080 * down
                // the bike goes down into a bend further than the body does
                + stand * r.loose * 0.18 * lean
                - 0.05 * lead
                + 0.016 * alive * wander(t * 1.7, 0.4),
            // up and down twice in a turn of the cranks
            hard * 0.022 * (2.0 * r.crank).cos() - 0.05 * stand * lean.abs() - 0.09 * self.air * stand + 0.004 * wander(t * 1.3, 2.0),
            stand * (-0.24 * down_hill + 0.16 * up_hill - 0.05 * self.air) + hard * 0.035 * up_hill + 0.010 * alive * wander(t * 1.1, 5.0),
        );
        // the saddle holds whoever sits on it
        hips *= Vec3::new(0.35 + 0.65 * stand, 0.25 + 0.75 * stand, 0.15 + 0.85 * stand);
        let give = Vec3::new(0.30 + 0.70 * stand, 0.12 + 0.88 * stand, 0.12 + 0.88 * stand);
        let quick = Vec3::new(12.5 - 4.5 * stand, 24.0 - 11.5 * stand, 16.0 - 7.0 * stand);
        self.hips.step(hips, push * give, quick, 0.42, dt);

        // ---- the back: tips over the hips, and turns into the bend
        let tips = Vec3::new(1.5 * push.z - 1.1 * push.y, 0.0, -1.5 * push.x);
        let chest = Vec3::new(
            0.10 * work * (1.0 - stand) - 0.10 * down_hill * stand + 0.16 * up_hill + 0.018 * (t * TAU * 0.27).sin(),
            -0.30 * lean - 0.45 * lead + hard * 0.09 * ahead,
            // the bike goes over in a bend, the chest stays more upright
            0.30 * lead - 0.38 * stand * r.loose * lean + hard * 0.07 * down + 0.6 * self.hips.at.x + 0.035 * alive * wander(t * 1.5, 1.1),
        );
        self.chest.step(chest, tips, Vec3::new(9.5, 7.5, 8.5), 0.40, dt);

        // ---- the head: eyes first into the bend, and a neck that gives
        let nod = Vec3::new(0.9 * push.z - 0.9 * push.y, 0.0, -1.1 * push.x);
        // eyes along the way, not on the ground under a bike that points down it
        let head = Vec3::new(0.75 * self.slope.asin(), -0.65 * lead - 0.10 * lean + 0.05 * wander(t * 0.6, 3.0), 0.02 * wander(t * 0.9, 6.0));
        self.head.step(head, nod, Vec3::splat(13.0), 0.45, dt);

        // ---- the hips roll with the legs
        let pelvis = Vec3::new(0.0, -hard * 0.10 * ahead - 0.18 * lean * stand, -hard * 0.10 * down);
        let open = |side: f32| (0.9 * side * -lean * r.loose).max(0.0) + 0.25 * wobble * (0.5 + 0.5 * wander(t * 1.4, 2.0 * side)) + 0.25 * self.air;
        self.out = Sway {
            hips: Vec3::new(
                soft_limit(self.hips.at.x, 0.09, 0.05),
                soft_limit(self.hips.at.y + 0.06, 0.08, 0.09) - 0.06,
                soft_limit(self.hips.at.z, 0.12, 0.08),
            ),
            pelvis,
            chest: Vec3::new(soft_limit(self.chest.at.x, 0.16, 0.14), soft_limit(self.chest.at.y, 0.25, 0.15), soft_limit(self.chest.at.z, 0.18, 0.12)),
            head: Vec3::new(soft_limit(self.head.at.x, 0.35, 0.15), soft_limit(self.head.at.y, 0.35, 0.2), soft_limit(self.head.at.z, 0.10, 0.08)),
            knees: [open(1.0).min(1.0), open(-1.0).min(1.0)],
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ride as a function of time, felt at the game's rate.
    fn ride(seconds: f32, f: impl Fn(f32) -> Ridden) -> Vec<(Sway, f32)> {
        let mut b = Balance::default();
        (0..(seconds * 120.0) as usize)
            .map(|k| {
                b.step(&f(k as f32 / 120.0), 1.0 / 120.0);
                (b.sway(), b.rock())
            })
            .collect()
    }

    /// Rolling along, the body is alive but quiet.
    #[test]
    fn quiet_when_nothing_happens() {
        for (s, rock) in ride(20.0, |_| Ridden { velocity: Vec3::Z * 7.0, standing: 1.0, ..Ridden::default() }) {
            assert!(s.hips.length() < 0.02 && s.chest.length() < 0.06, "{s:?}");
            assert!(rock.abs() < 1e-6);
        }
    }

    /// Hard on the brakes the body surges ahead, then braces and comes back.
    #[test]
    fn brakes_throw_it_ahead_and_it_recovers() {
        let all = ride(3.0, |t| Ridden { velocity: Vec3::Z * (16.0 - 5.0 * (t - 1.0).max(0.0)), standing: 1.0, ..Ridden::default() });
        let most = all[120..].iter().map(|s| s.0.hips.z).fold(0.0, f32::max);
        assert!((0.03..0.2).contains(&most), "surges {most} m");
        assert!(all.last().unwrap().0.hips.z < 0.6 * most, "still hangs over the bars");
    }

    /// Out of the saddle the bike goes one way and the hips the other.
    #[test]
    fn pedalling_rocks_the_bike_under_the_body() {
        let all = ride(8.0, |t| Ridden { velocity: Vec3::Z * 6.0, standing: 1.0, effort: 1.0, crank: t * 7.0, ..Ridden::default() });
        let late = &all[360..];
        let most = late.iter().map(|s| s.1).fold(0.0, f32::max);
        assert!((0.08..0.16).contains(&most), "rocks {most} rad");
        // the top goes right with a positive rock, and hips to the left are positive
        let with: f32 = late.iter().map(|(s, r)| s.hips.x * r).sum();
        assert!(with > 0.0);
        let seated = ride(8.0, |t| Ridden { velocity: Vec3::Z * 6.0, effort: 1.0, crank: t * 7.0, ..Ridden::default() });
        let least = seated[360..].iter().map(|s| s.1).fold(0.0, f32::max);
        assert!(least < 0.3 * most, "a seated rider hardly rocks: {least}");
    }

    /// The shoulders and eyes go into a right-hand bend before the bike.
    #[test]
    fn looks_and_turns_in_first() {
        let all = ride(2.0, |t| {
            let lean = 0.5 * smooth(1.2, 1.8, t);
            Ridden { velocity: Vec3::Z * 7.0, turn: Quat::from_rotation_z(lean), lean, wanted: if t > 1.0 { 0.5 } else { 0.0 }, standing: 1.0, ..Ridden::default() }
        });
        let s = all[(1.2 * 120.0) as usize].0;
        assert!(s.head.y < -0.05 && s.chest.y < -0.05, "{s:?}");
    }

    /// Whatever is thrown at it, no limit is passed and nothing blows up,
    /// also at a slow frame rate.
    #[test]
    fn survives_anything() {
        for dt in [1.0 / 240.0, 1.0 / 60.0, 1.0 / 12.0] {
            let mut b = Balance::default();
            for k in 0..2000 {
                let t = k as f32 * dt;
                let kick = if k % 37 == 0 { 9.0 } else { -4.0 };
                b.step(&Ridden { velocity: Vec3::new(kick, -kick, 3.0 * kick), turn: Quat::from_rotation_z((t * 5.0).sin()), lean: (t * 5.0).sin(), wanted: 1.0, standing: (t.sin() * 3.0).clamp(0.0, 1.0), effort: 1.0, crank: t * 9.0, flying: k % 90 < 40, ..Ridden::default() }, dt);
                let s = b.sway();
                assert!(s.hips.is_finite() && s.hips.x.abs() <= 0.141 && s.hips.z.abs() <= 0.201 && s.chest.length() < 0.7, "{s:?}");
            }
        }
    }
}
