// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Our own motion: a stand, a walk and a run written as footsteps, so games
//! move people without any motion files.
//!
//! The feet come first (heel strike, flat, roll over the ball, swing), the
//! hips ride over them, legs are solved between the two, and spine, arms and
//! head answer the hips. [`Style`] changes the character of it. The numbers
//! are hand-set from textbook gait descriptions, not fitted to anyone's
//! clips. [`crate::grow`] then makes the starts, turns and stops.

use crate::database::{Database, Weights};
use crate::grow::Gait;
use crate::ik::two_bone;
use crate::skeleton::{Clip, Globals, Rig, Skeleton, mirror_clip};
use bevy_math::{Quat, Vec3};
use std::f32::consts::{PI, TAU};

const FPS: f32 = 30.0;
/// Ankle joint above the floor when the foot is flat.
const ANKLE: f32 = 0.08;
/// Ankle to the ball of the foot, and back to the heel, on the floor.
const BALL: f32 = 0.13;
const HEEL: f32 = 0.055;
/// How much wider the feet stand than they walk.
const STAND_OUT: f32 = 0.035;

/// How somebody moves.
#[derive(Clone, Copy, Debug)]
pub struct Style {
    /// Walking speed, m/s, for a 1.75 m body.
    pub walk_speed: f32,
    /// Seconds per walking stride (two steps).
    pub stride_s: f32,
    /// Hips up and down, metres each way.
    pub bounce: f32,
    /// Hips side to side, metres each way.
    pub sway: f32,
    /// Hips dropping towards the swinging leg and turning with it, degrees.
    pub hip_drop: f32,
    pub hip_turn: f32,
    /// Arms forward and back, degrees each way; elbow bend, degrees.
    pub arm_swing: f32,
    pub elbow: f32,
    /// Trunk lean forward and head down, degrees.
    pub lean: f32,
    pub head_down: f32,
    /// Ankles this far from the middle, metres.
    pub foot_out: f32,
}

impl Default for Style {
    fn default() -> Self {
        Self {
            walk_speed: 1.35,
            stride_s: 1.06,
            bounce: 0.023,
            sway: 0.022,
            hip_drop: 4.0,
            hip_turn: 5.0,
            arm_swing: 19.0,
            elbow: 20.0,
            lean: 3.0,
            head_down: 2.0,
            foot_out: 0.065,
        }
    }
}

impl Style {
    pub fn relaxed() -> Self {
        Self {
            walk_speed: 1.15,
            stride_s: 1.18,
            sway: 0.028,
            arm_swing: 14.0,
            elbow: 14.0,
            lean: 1.0,
            ..Self::default()
        }
    }

    pub fn confident() -> Self {
        Self {
            walk_speed: 1.45,
            stride_s: 1.04,
            bounce: 0.025,
            sway: 0.030,
            hip_drop: 6.0,
            hip_turn: 7.0,
            arm_swing: 25.0,
            lean: 2.0,
            head_down: -1.0,
            foot_out: 0.045,
            ..Self::default()
        }
    }

    pub fn tired() -> Self {
        Self {
            walk_speed: 0.95,
            stride_s: 1.25,
            bounce: 0.015,
            sway: 0.030,
            hip_drop: 3.0,
            hip_turn: 3.0,
            arm_swing: 9.0,
            elbow: 10.0,
            lean: 8.0,
            head_down: 14.0,
            foot_out: 0.085,
        }
    }
}

impl Style {
    /// The same person walking `k` times as fast: longer and quicker steps.
    fn paced(self, k: f32) -> Self {
        Self {
            walk_speed: self.walk_speed * k,
            stride_s: self.stride_s / k.sqrt(),
            arm_swing: self.arm_swing * k,
            lean: self.lean + 3.0 * (k - 1.0),
            ..self
        }
    }
}

/// The 1.75 m skeleton these motions are written on (T-pose, facing +Z).
pub fn skeleton() -> Skeleton {
    let mut s = Skeleton {
        names: vec![],
        parents: vec![],
        offsets: vec![],
    };
    let mut add = |name: &str, parent: Option<usize>, x: f32, y: f32, z: f32| {
        s.names.push(name.into());
        s.parents.push(parent);
        s.offsets.push(Vec3::new(x, y, z));
        s.names.len() - 1
    };
    let hips = add("Hips", None, 0.0, 0.0, 0.0);
    let s1 = add("Spine1", Some(hips), 0.0, 0.08, -0.01);
    let s2 = add("Spine2", Some(s1), 0.0, 0.10, 0.0);
    let chest = add("Chest", Some(s2), 0.0, 0.12, -0.01);
    let n1 = add("Neck1", Some(chest), 0.0, 0.24, -0.01);
    let n2 = add("Neck2", Some(n1), 0.0, 0.06, 0.01);
    let head = add("Head", Some(n2), 0.0, 0.06, 0.01);
    add("HeadEnd", Some(head), 0.0, 0.17, 0.0);
    for (side, x) in [("Left", 1.0), ("Right", -1.0)] {
        let n = |j: &str| format!("{side}{j}");
        let shoulder = add(&n("Shoulder"), Some(chest), 0.02 * x, 0.20, 0.03);
        let arm = add(&n("Arm"), Some(shoulder), 0.155 * x, -0.01, -0.04);
        let fore = add(&n("ForeArm"), Some(arm), 0.28 * x, 0.0, 0.0);
        let hand = add(&n("Hand"), Some(fore), 0.26 * x, 0.0, 0.0);
        add(&n("HandEnd"), Some(hand), 0.17 * x, 0.0, 0.0);
        let leg = add(&n("Leg"), Some(hips), 0.085 * x, -0.05, 0.0);
        let shin = add(&n("Shin"), Some(leg), 0.0, -0.43, 0.0);
        let foot = add(&n("Foot"), Some(shin), 0.0, -0.41, 0.0);
        let toe = add(&n("ToeBase"), Some(foot), 0.0, 0.025 - ANKLE, BALL);
        add(&n("ToeEnd"), Some(toe), 0.0, -0.025, 0.06);
    }
    s
}

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// One gait as footsteps.
struct Steps {
    speed: f32,
    stride_s: f32,
    /// Share of the stride each foot stands.
    duty: f32,
    /// Toes up at heel strike, heel up at push-off, degrees.
    strike: f32,
    push: f32,
    /// Extra ankle lift in the swing, metres, and how early it peaks.
    lift: f32,
    lift_early: f32,
    /// How far behind mid-stance the print lies under the hips, metres.
    trail: f32,
    /// Turning on the way, rad/s to the left.
    spin: f32,
}

impl Steps {
    /// Ankle (z from the print, height) and foot pitch while standing.
    fn stance(&self, s: f32) -> (f32, f32, f32) {
        let pitch = if s < 0.16 {
            -self.strike * (1.0 - smooth(s / 0.16))
        } else {
            self.push * ((s - 0.5) / 0.5).max(0.0).powf(1.7)
        };
        // Rolls over the heel first, over the ball at the end.
        let pivot = if pitch < 0.0 { -HEEL } else { BALL };
        let r = Quat::from_rotation_x(pitch.to_radians()) * Vec3::new(0.0, ANKLE, -pivot);
        (pivot + r.z, r.y, pitch)
    }

    /// The same feet at share `a` of the gait (0 = flat on the ground).
    fn eased(&self, a: f32) -> Self {
        Self {
            strike: self.strike * a,
            push: self.push * a,
            trail: self.trail * a,
            ..*self
        }
    }

}

trait Lerp {
    fn lerp(self, to: f32, t: f32) -> f32;
}
impl Lerp for f32 {
    fn lerp(self, to: f32, t: f32) -> f32 {
        self + (to - self) * t
    }
}

struct Upper {
    lean: f32,
    head_down: f32,
    arm_swing: f32,
    /// Resting place of the swing, degrees back.
    arm_back: f32,
    elbow: f32,
    elbow_swing: f32,
    hip_turn: f32,
    hip_drop: f32,
    /// Upper arm away from the T-pose, degrees.
    arm_down: f32,
    /// Hips turned away from the chest's heading (moving sideways), degrees.
    twist: f32,
}

/// Spine, arms and head for stride phase `w` (0 = left heel strike).
fn upper(sk: &Skeleton, rot: &mut [Quat], w: f32, u: &Upper) {
    let deg = |x: f32| x.to_radians();
    let (rx, ry, rz) = (
        |a: f32| Quat::from_rotation_x(deg(a)),
        |a: f32| Quat::from_rotation_y(deg(a)),
        |a: f32| Quat::from_rotation_z(deg(a)),
    );
    let mut set = |name: &str, q: Quat| {
        if let Some(j) = sk.find(&[name]) {
            rot[j] = q;
        }
    };
    // Left foot in front at 0: the hips turn right (-Y), the chest left.
    let turn = -u.hip_turn * w.cos();
    // The hip over the swinging leg drops.
    let drop = u.hip_drop * (w - 0.5).sin();
    let untwist = -u.twist / 3.0;
    set("Hips", ry(u.twist + turn) * rz(drop) * rx(u.lean * 0.4));
    set(
        "Spine1",
        ry(untwist - turn * 0.6) * rz(-drop * 0.5) * rx(u.lean * 0.2),
    );
    set(
        "Spine2",
        ry(untwist - turn * 0.6) * rz(-drop * 0.4) * rx(u.lean * 0.2),
    );
    set(
        "Chest",
        ry(untwist - turn * 0.6) * rz(-drop * 0.3) * rx(u.lean * 0.2),
    );
    // The neck gives back most of it, so the eyes stay level.
    set(
        "Neck1",
        ry(turn * 0.4) * rx(u.head_down * 0.4 - u.lean * 0.3),
    );
    set(
        "Neck2",
        ry(turn * 0.2) * rx(u.head_down * 0.2 - u.lean * 0.2),
    );
    set(
        "Head",
        ry(turn * 0.2) * rz(drop * 0.2) * rx(u.head_down * 0.4 - u.lean * 0.3),
    );
    for (side, m) in [("Left", 1.0f32), ("Right", -1.0)] {
        // Each arm goes back as its own leg goes forward, a touch late.
        let s = (w - 0.15).cos() * m;
        let swing = u.arm_back + u.arm_swing * s;
        let bend = u.elbow - u.elbow_swing * s;
        set(
            &format!("{side}Shoulder"),
            ry(-0.12 * u.arm_swing * s.abs() * m * s.signum()),
        );
        set(&format!("{side}Arm"), rx(swing) * rz(-u.arm_down * m));
        set(&format!("{side}ForeArm"), ry(-bend * m));
        set(&format!("{side}Hand"), rz(-6.0 * m));
    }
}

impl Upper {
    /// Standing at ease.
    fn standing(style: &Style, breath: f32) -> Self {
        Self {
            lean: style.lean * 0.4 - 0.6 * breath,
            head_down: style.head_down,
            arm_swing: 0.0,
            arm_back: -2.0 + 0.8 * breath,
            elbow: style.elbow * 0.7,
            elbow_swing: 0.0,
            hip_turn: 0.0,
            hip_drop: 0.0,
            arm_down: 81.0 - 0.6 * breath,
            twist: 0.0,
        }
    }

    fn lerp(&self, to: &Self, a: f32) -> Self {
        Self {
            lean: self.lean.lerp(to.lean, a),
            head_down: self.head_down.lerp(to.head_down, a),
            arm_swing: self.arm_swing.lerp(to.arm_swing, a),
            arm_back: self.arm_back.lerp(to.arm_back, a),
            elbow: self.elbow.lerp(to.elbow, a),
            elbow_swing: self.elbow_swing.lerp(to.elbow_swing, a),
            hip_turn: self.hip_turn.lerp(to.hip_turn, a),
            hip_drop: self.hip_drop.lerp(to.hip_drop, a),
            arm_down: self.arm_down.lerp(to.arm_down, a),
            twist: self.twist.lerp(to.twist, a),
        }
    }
}

/// When a gait is under way: always, or from a stand and back to one.
#[derive(Clone, Copy)]
enum When {
    Always,
    Burst {
        /// Standing first, then easing in, going, easing out, seconds.
        wait: f32,
        ease: f32,
        going: f32,
        /// Where in the stride it starts, 0..1.
        phase: f32,
    },
}

impl When {
    /// Share of full speed at `t`, and the seconds of full speed that would
    /// have gone as far.
    fn at(self, t: f32) -> (f32, f32) {
        let Self::Burst { wait, ease, going, .. } = self else {
            return (1.0, t);
        };
        // The way gone over an eased ramp, for x in 0..1.
        let ramp = |x: f32| x * x * x - 0.5 * x * x * x * x;
        let up = ((t - wait) / ease).clamp(0.0, 1.0);
        let down = ((t - wait - ease - going) / ease).clamp(0.0, 1.0);
        let full = (t - wait - ease).clamp(0.0, going);
        (smooth(up) - smooth(down), ease * ramp(up) + full + ease * (down - ramp(down)))
    }

    fn phase(self) -> f32 {
        match self {
            Self::Always => 0.0,
            Self::Burst { phase, .. } => phase,
        }
    }
}


/// `way` is the direction of travel from the chest's heading, degrees to the
/// left; feet point where the hips do.
fn gait(
    steps: &Steps,
    style: &Style,
    way: f32,
    when: When,
    seconds: f32,
    foot_out: f32,
    hips: impl Fn(f32) -> Vec3,
    up: &Upper,
) -> Clip {
    let sk = skeleton();
    let rig = Rig::detect(&sk).expect("our own skeleton has legs");
    let mut clip = Clip {
        fps: FPS,
        root: vec![],
        rot: vec![],
    };
    let mut g = Globals::default();
    let travel = Quat::from_rotation_y(way.to_radians()) * Vec3::Z;
    let along = |a: f32| Quat::from_rotation_y((up.twist * a).to_radians());
    let rest = Upper::standing(style, 0.0);
    // Footprint `n` of a leg: how much under way it is, and where it is.
    let print = |n: f32, half: f32, side: f32| {
        let (a, gone) = when.at((n - half + steps.duty * 0.5 - when.phase()) * steps.stride_s);
        let out = (style.foot_out + STAND_OUT).lerp(foot_out, a);
        let turn = along(a) * Quat::from_rotation_y(gone * steps.spin);
        let place = travel * (gone * steps.speed) + turn * Vec3::new(out * side, 0.0, -steps.trail * a - 0.01 * (1.0 - a));
        (steps.eased(a), a, gone, place)
    };
    for i in 0..(seconds * FPS) as usize {
        let t = i as f32 / FPS;
        let (a, gone) = when.at(t);
        let ph = t / steps.stride_s + when.phase();
        let w = TAU * ph;
        let heading = Quat::from_rotation_y(gone * steps.spin);
        let root = heading * Vec3::new(0.0, 0.960, 0.0).lerp(along(1.0) * hips(w), a) + travel * steps.speed * gone;
        let mut rot = vec![Quat::IDENTITY; sk.len()];
        upper(&sk, &mut rot, w, &rest.lerp(up, a));
        rot[0] = heading * rot[0];
        for (k, leg) in rig.legs.iter().enumerate() {
            let side = if k == 0 { 1.0 } else { -1.0 };
            let half = 0.5 * k as f32;
            let (n, x) = ((ph + half).floor(), (ph + half).fract());
            let (from, a0, g0, p0) = print(n, half, side);
            let (place, a, gone, z, y, pitch, toe);
            if x < steps.duty {
                (z, y, pitch) = from.stance(x / steps.duty);
                (place, a, gone, toe) = (p0, a0, g0, pitch.max(0.0));
            } else {
                let u = (x - steps.duty) / (1.0 - steps.duty);
                let (to, a1, g1, p1) = print(n + 1.0, half, side);
                let ((z0, y0, r0), (z1, y1, r1)) = (from.stance(1.0), to.stance(0.0));
                let e = smooth(u);
                // A foot that has nowhere to go stays down.
                let turned = ((g1 - g0) * steps.spin).abs();
                let lift = steps.lift * (p0.distance(p1) / 0.25 + turned / 0.5).min(1.0);
                place = p0.lerp(p1, e);
                a = a0.lerp(a1, e);
                gone = g0.lerp(g1, e);
                z = z0.lerp(z1, e);
                y = y0.lerp(y1, e) + lift * (PI * u.powf(steps.lift_early)).sin();
                pitch = r0.lerp(r1, smooth(u * 1.15));
                toe = from.push.max(0.0) * (1.0 - smooth(u * 3.0));
            }
            let to_foot = along(a) * Quat::from_rotation_y(gone * steps.spin);
            // A bent knee to start from, so it always bends forward.
            rot[leg.hip] = Quat::from_rotation_x(-0.4);
            rot[leg.knee] = Quat::from_rotation_x(0.8);
            sk.fk(root, &rot, &mut g);
            two_bone(&sk, &mut rot, &mut g, root, *leg, place + to_foot * Vec3::new(0.0, y, z));
            // Toes a little out.
            let foot = to_foot * Quat::from_rotation_y(0.14f32.lerp(0.10, a) * side) * Quat::from_rotation_x(pitch.to_radians());
            rot[leg.ankle] = (g.rot[leg.knee].inverse() * foot).normalize();
            rot[leg.toe] = Quat::from_rotation_x(-toe.to_radians());
        }
        clip.root.push(root);
        clip.rot.push(rot);
    }
    clip
}

/// A steady walk.
pub fn walk(style: &Style) -> Clip {
    let steps = Steps {
        speed: style.walk_speed,
        stride_s: style.stride_s,
        duty: 0.62,
        strike: 18.0,
        push: 46.0,
        lift: 0.035,
        lift_early: 0.8,
        trail: 0.07,
        spin: 0.0,
    };
    // The hips are lowest at heel strike, as high as the front leg reaches;
    // longer steps mean lower hips.
    let (z, y, _) = steps.stance(0.0);
    let ahead = steps.speed * steps.stride_s * steps.duty * 0.5 - steps.trail + z;
    let low = (0.838f32.powi(2) - ahead * ahead).max(0.3).sqrt() + y + 0.05;
    let hips = |w: f32| {
        Vec3::new(
            style.sway * (w - 0.5).sin(),
            low + style.bounce * (1.0 - (2.0 * w - 0.5).cos()),
            0.0,
        )
    };
    let up = Upper {
        lean: style.lean,
        head_down: style.head_down,
        arm_swing: style.arm_swing,
        arm_back: 1.0,
        elbow: style.elbow,
        elbow_swing: style.arm_swing * 0.45,
        hip_turn: style.hip_turn,
        hip_drop: style.hip_drop,
        arm_down: 80.0,
        twist: 0.0,
    };
    gait(&steps, style, 0.0, When::Always, 9.0, style.foot_out, hips, &up)
}

/// A steady run: 3.7 m/s is a jog, 7.4 a sprint.
pub fn run(style: &Style, speed: f32) -> Clip {
    // 0 = jog, 1 = sprint.
    let f = ((speed - 3.7) / 3.7).clamp(-0.3, 1.1);
    let mix = |jog: f32, sprint: f32| jog.lerp(sprint, f);
    let steps = Steps {
        speed,
        stride_s: mix(0.70, 0.588),
        duty: mix(0.27, 0.19),
        strike: mix(4.0, 0.0),
        push: 50.0,
        lift: mix(0.20, 0.36),
        lift_early: 0.75,
        trail: 0.05,
        spin: 0.0,
    };
    // Lowest in mid-stance, highest between steps.
    let mid = TAU * steps.duty;
    let hips = move |w: f32| {
        Vec3::new(
            0.012 * (w - 0.5).sin(),
            mix(0.90, 0.885) - mix(0.032, 0.026) * (2.0 * w - mid).cos(),
            0.0,
        )
    };
    let up = Upper {
        lean: mix(9.0, 14.0) + style.lean,
        head_down: style.head_down,
        arm_swing: mix(26.0, 42.0) + style.arm_swing * 0.4,
        arm_back: mix(14.0, 8.0),
        elbow: 88.0,
        elbow_swing: mix(12.0, 18.0),
        hip_turn: style.hip_turn + mix(3.0, 6.0),
        hip_drop: style.hip_drop * 0.8,
        arm_down: 74.0,
        twist: 0.0,
    };
    gait(&steps, style, 0.0, When::Always, 9.0, 0.035, hips, &up)
}

/// Moving `way` degrees to the left of where the chest faces (90 = side
/// steps, 180 = backing up). The hips turn half way along, so the feet never
/// cross.
pub fn strafe(style: &Style, way: f32, speed: f32) -> Clip {
    strafe_when(style, way, speed, When::Always, 6.0)
}

/// The same from a stand and back to one, starting at `phase` (0..1) of the
/// stride.
pub fn strafe_burst(style: &Style, way: f32, speed: f32, phase: f32) -> Clip {
    let when = When::Burst { wait: 0.7, ease: 0.35, going: 1.2, phase };
    strafe_when(style, way, speed, when, 4.0)
}

fn strafe_when(style: &Style, way: f32, speed: f32, when: When, seconds: f32) -> Clip {
    // 0 = walk, 1 = run.
    let f = ((speed - 1.6) / 1.6).clamp(0.0, 1.0);
    let mix = |walk: f32, run: f32| walk.lerp(run, f);
    let back = way.abs() > 100.0;
    let twist = if back { (way - 180.0 * way.signum()) * 0.5 } else { way * 0.5 };
    // How much the feet roll heel to toe (1), or toe to heel (-1).
    let roll = (way - twist).to_radians().cos();
    let steps = Steps {
        speed,
        stride_s: mix(0.92, 0.62) - 0.012 * speed,
        duty: mix(0.60, 0.30),
        strike: mix(14.0, 6.0) * roll,
        push: if roll < 0.0 { 16.0 * roll } else { 40.0 * roll },
        lift: mix(0.05, 0.13),
        lift_early: 0.85,
        trail: mix(0.03, 0.02),
        spin: 0.0,
    };
    let ahead = (steps.speed * steps.stride_s * steps.duty * 0.5 + 0.06).min(0.5);
    let low = ((0.835f32.powi(2) - ahead * ahead).sqrt() + ANKLE + 0.045).min(mix(0.93, 0.87));
    let mid = TAU * steps.duty;
    let hips = move |w: f32| {
        let walk = 1.0 - (2.0 * w - 0.5).cos();
        Vec3::new(0.012 * (w - 0.5).sin(), low + mix(0.012 * walk, -0.024 * (2.0 * w - mid).cos()), 0.0)
    };
    let up = Upper {
        lean: mix(1.0, 5.0) * if back { -0.3 } else { 1.0 } + style.lean * 0.5,
        head_down: style.head_down,
        arm_swing: mix(style.arm_swing * 0.4, 16.0),
        arm_back: mix(0.0, 8.0),
        elbow: mix(style.elbow + 8.0, 78.0),
        elbow_swing: mix(3.0, 8.0),
        hip_turn: 3.0 * roll,
        hip_drop: style.hip_drop * 0.6,
        arm_down: mix(78.0, 72.0),
        twist,
    };
    gait(&steps, style, way, when, seconds, style.foot_out + mix(0.02, 0.0), hips, &up)
}

/// Stepping round on the spot at `rate` rad/s to the left, from a stand and
/// back to one, `going` seconds long at full rate. `phase` 0.35..0.6 lets the
/// inside foot open the turn; the other way round the toes would cross.
pub fn turn(style: &Style, rate: f32, going: f32, phase: f32) -> Clip {
    // Quicker turns take quicker steps, never more than about 70 degrees each.
    let stride_s = (1.05 - 0.09 * rate).max(0.62);
    let steps = Steps {
        speed: 0.0,
        stride_s,
        duty: 0.62,
        strike: 0.0,
        push: 16.0,
        lift: 0.05,
        lift_early: 0.85,
        trail: 0.0,
        spin: rate,
    };
    let hips = move |w: f32| Vec3::new(0.022 * (w - 0.5).sin(), 0.945 - 0.006 * (2.0 * w - 0.5).cos(), 0.0);
    let up = Upper {
        arm_swing: 4.0,
        arm_back: 0.0,
        elbow: style.elbow,
        arm_down: 78.0,
        hip_drop: style.hip_drop * 0.4,
        // The chest goes ahead of the hips.
        twist: -2.5 * rate,
        ..Upper::standing(style, 0.0)
    };
    let (ease, wait) = (0.25, 0.7);
    // `phase` is where the stride is when the turn begins.
    let when = When::Burst { wait, ease, going, phase: phase - wait / stride_s };
    // Feet a little wider than in a stand, so the toes clear each other.
    gait(&steps, style, 0.0, when, 1.9 + going + 2.0 * ease, style.foot_out + STAND_OUT + 0.015, hips, &up)
}

/// Standing and breathing.
pub fn stand(style: &Style) -> Clip {
    let sk = skeleton();
    let rig = Rig::detect(&sk).expect("our own skeleton has legs");
    let mut clip = Clip {
        fps: FPS,
        root: vec![],
        rot: vec![],
    };
    let mut g = Globals::default();
    let seconds = 8.0;
    for i in 0..(seconds * FPS) as usize {
        let t = i as f32 / FPS;
        let breath = (TAU * t / 4.0).sin();
        // Weight wanders from foot to foot.
        let shift = (TAU * t / seconds).sin();
        let root = Vec3::new(
            0.018 * shift,
            0.967 + 0.002 * breath - 0.004 * shift * shift,
            0.0,
        );
        let mut rot = vec![Quat::IDENTITY; sk.len()];
        let up = Upper::standing(style, breath);
        upper(&sk, &mut rot, 0.0, &up);
        rot[0] = Quat::from_rotation_z(0.02 * shift) * rot[0];
        for (k, leg) in rig.legs.iter().enumerate() {
            let side = if k == 0 { 1.0 } else { -1.0 };
            rot[leg.hip] = Quat::from_rotation_x(-0.2);
            rot[leg.knee] = Quat::from_rotation_x(0.4);
            sk.fk(root, &rot, &mut g);
            two_bone(
                &sk,
                &mut rot,
                &mut g,
                root,
                *leg,
                Vec3::new((style.foot_out + STAND_OUT) * side, ANKLE, -0.01),
            );
            rot[leg.ankle] =
                (g.rot[leg.knee].inverse() * Quat::from_rotation_y(0.14 * side)).normalize();
        }
        clip.root.push(root);
        clip.rot.push(rot);
    }
    clip
}

/// Everything a character needs to get about, from our own motion alone.
/// Running clips are named `run*`.
pub fn database(style: &Style) -> Database {
    let sk = skeleton();
    let (stand, walk) = (stand(style), walk(style));
    let (jog, sprint) = (run(style, 3.7), run(style, 7.0));
    let mut clips = vec![
        ("stand".to_string(), stand.clone()),
        ("walk".into(), walk.clone()),
        ("run".into(), jog.clone()),
        ("run_sprint".into(), sprint.clone()),
    ];
    // Every pace in between, so nobody at an odd speed borrows a clip that
    // is about to brake.
    for speed in [2.5f32, 3.1, 4.4, 5.2, 6.1, 7.8] {
        clips.push((format!("run_{speed}"), run(style, speed)));
    }
    for k in [0.75f32, 1.2, 1.45] {
        clips.push((format!("walk_{k}"), self::walk(&style.paced(k))));
    }
    // Every way but ahead; mirrored below for the other side.
    for way in [45.0f32, 90.0, 135.0, 180.0] {
        for (gait, speed) in [("walk", 1.0f32), ("walk", 1.5), ("walk", 1.9), ("run", 2.6), ("run", 3.4), ("run", 4.3)] {
            clips.push((format!("{gait}_strafe_{way}_{speed}"), strafe(style, way, speed)));
        }
        for (speed, phase) in [(1.0f32, 0.1f32), (1.0, 0.35), (1.6, 0.1), (1.6, 0.35)] {
            clips.push((
                format!("walk_strafe_{way}_{speed}_start_stop_{phase}"),
                strafe_burst(style, way, speed, phase),
            ));
        }
    }
    // Round on the spot; mirrored below for the other way.
    for rate in [1.2f32, 2.4, 4.0, 5.5] {
        for (going, phase) in [(0.1f32, 0.55f32), (0.1, 0.4), (1.8, 0.55), (1.8, 0.4)] {
            clips.push((format!("spin_{rate}_{going}_{phase}"), turn(style, rate, going, phase)));
        }
    }
    for (name, c) in [("walk", &walk), ("run", &jog), ("run_sprint", &sprint)] {
        if let Some(g) = Gait::new(&sk, c, &stand) {
            clips.extend(g.grow_set(name));
        }
    }
    let mirrored: Vec<_> = clips
        .iter()
        .map(|(n, c)| (format!("{n}_mirror"), mirror_clip(&sk, c)))
        .collect();
    clips.extend(mirrored);
    let mut db = Database::build(sk, &clips, Weights::default());
    db.prefer_steady(is_special);
    db
}

/// Clips from [`Gait::grow_set`] that do something other than keep going.
pub fn is_special(name: &str) -> bool {
    ["_start", "_stop", "_turn", "_bend"]
        .iter()
        .any(|w| name.contains(w))
}
