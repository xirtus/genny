// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Our own fighting: punches, kicks, knees, sword cuts and thrusts, blocks,
//! dodges and being hit, made on the spot instead of picked from clips.
//!
//! A [`Blow`] says what to do and a [`Target`] where it should land. [`Move`]
//! writes that as a score: the feet step or turn on their balls, the hips go
//! first, the chest follows, then shoulder, elbow and hand (or knee and foot,
//! or blade), and everything comes back to the guard. Because the target is a
//! number, the same blow fits a tall enemy, a crouching one or one a step too
//! far away, so there is no list of clips to run out of.
//!
//! Written for the skeleton of [`crate::own`] (1.75 m, +Z ahead, +X left).
//! The timings are hand-set, informed by measuring how long wind-ups take and
//! how fast hands, feet and hips go in good fighting animation; no clip is
//! copied or fitted.

use crate::joints::{limit, soft_limit, Joint};
use crate::own;
use crate::skeleton::{Globals, Rig, Skeleton};
use bevy_math::{Mat3, Quat, Vec3};

mod limbs;
use limbs::{Ask, Hold, LegAsk, Trunk};

/// Ankle joint over the floor, and the ball joint seen from it (foot flat).
const ANKLE: f32 = 0.08;
const BALL: Vec3 = Vec3::new(0.0, 0.025 - ANKLE, 0.13);
/// Wrist to the knuckles.
const FIST: f32 = 0.085;
/// Straight arm, shoulder to wrist, and straight leg, hip to ankle.
const ARM_JOINTS: [&str; 4] = ["Shoulder", "Arm", "ForeArm", "Hand"];
const BALL_UP: f32 = 0.025;
const ARM: f32 = 0.54;
const LEG: f32 = 0.84;
/// Hips over the floor in the guard.
const HIPS: f32 = 0.915;

const L: usize = 0;
const R: usize = 1;

/// What is in the hands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arms {
    Fists,
    /// One-handed blade in the right hand.
    Blade,
    /// Both hands on one long grip.
    Great,
    /// Two blades, one in each hand (0.75 m each).
    Dual,
    /// Quarterstaff with spaced two-hand grip along the shaft (0.80 m front reach).
    Staff,
    /// Spear or halberd with wide two-hand grip along the shaft (1.00 m tip reach).
    Spear,
    /// Short close-quarters blade in the right hand (0.30 m).
    Dagger,
    /// Head-heavy one-handed axe, hatchet, or hammer (0.50 m).
    Hatchet,
}

impl Arms {
    /// All supported weapon styles.
    pub const ALL: [Arms; 8] = [
        Arms::Fists,
        Arms::Blade,
        Arms::Great,
        Arms::Dual,
        Arms::Staff,
        Arms::Spear,
        Arms::Dagger,
        Arms::Hatchet,
    ];

    /// Whether both hands grip one shared hilt or shaft.
    pub const fn is_two_handed(self) -> bool {
        matches!(self, Arms::Great | Arms::Staff | Arms::Spear)
    }

    /// Distance (metres) from the right hand back along the shaft to the left hand.
    pub const fn grip_spacing(self) -> f32 {
        match self {
            Arms::Great => 0.15,
            Arms::Staff => 0.22,
            Arms::Spear => 0.22,
            _ => 0.0,
        }
    }

    /// Typical strike point offset from the right hand grip along +Z (metres).
    pub const fn tip_reach(self) -> f32 {
        match self {
            Arms::Fists => 0.0,
            Arms::Blade => 0.58,
            Arms::Great => 0.84,
            Arms::Dual => 0.55,
            Arms::Staff => 0.62,
            Arms::Spear => 0.78,
            Arms::Dagger => 0.24,
            Arms::Hatchet => 0.40,
        }
    }

    /// Total front blade/shaft length from the grip along +Z (metres).
    pub const fn blade_length(self) -> f32 {
        match self {
            Arms::Fists => 0.0,
            Arms::Blade => 0.85,
            Arms::Great => 1.15,
            Arms::Dual => 0.75,
            Arms::Staff => 0.80,
            Arms::Spear => 1.00,
            Arms::Dagger => 0.30,
            Arms::Hatchet => 0.50,
        }
    }
}

/// Something to do in a fight. `lead` is the hand or leg on the side of the
/// front foot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Blow {
    /// Jab (lead) or cross.
    Straight { lead: bool },
    Hook { lead: bool },
    Uppercut { lead: bool },
    /// Over the top with the rear hand.
    Overhand,
    Knee,
    FrontKick,
    /// Round kick with the rear leg; the target's height makes it a leg kick,
    /// a body kick or a head kick.
    RoundKick,
    /// With the front leg, side on.
    SideKick,
    /// A cut whose tip travels at `angle` degrees as the fighter sees it:
    /// 0 to their left, 90 up, 180 to their right, -90 straight down.
    Cut { angle: f32 },
    Thrust,
    /// Blades: once round on the front foot, the blade level behind the body,
    /// and through the target.
    Spin { left: bool },
    /// Blades: up off both feet and down on the target with the cut.
    Leap,
    /// Fists: forearms up. Blades: the blade across at the target's height.
    Block,
    /// Head off the line, to the left or right.
    Slip { left: bool },
    Duck,
    /// Step out of reach: metres to the left and ahead.
    Dodge { left: f32, ahead: f32 },
    /// Hit by something travelling `left` / `ahead` (a unit direction), 0..1
    /// strong; the target's height says where.
    Hurt { left: f32, ahead: f32, power: f32 },
}

/// Where a blow lands, for a 1.75 m body: metres ahead of the fighter, to
/// their left, and over the floor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Target {
    pub ahead: f32,
    pub left: f32,
    pub height: f32,
}

impl Target {
    pub fn at(ahead: f32, height: f32) -> Self {
        Self { ahead, left: 0.0, height }
    }
}

/// `N` numbers over time through keys, smooth and never past a key.
#[derive(Clone, Debug, Default)]
struct Track<const N: usize>(Vec<(f32, [f32; N])>);

impl<const N: usize> Track<N> {
    fn new(keys: &[(f32, [f32; N])]) -> Self {
        debug_assert!(keys.windows(2).all(|w| w[1].0 > w[0].0), "{keys:?}");
        Self(keys.to_vec())
    }

    fn at(&self, t: f32) -> [f32; N] {
        let k = &self.0;
        let Some(last) = k.last() else { return [0.0; N] };
        if t >= last.0 {
            return last.1;
        }
        let i = k.partition_point(|p| p.0 <= t);
        if i == 0 {
            return k[0].1;
        }
        let ((t0, a), (t1, b)) = (k[i - 1], k[i]);
        let h = t1 - t0;
        let u = (t - t0) / h;
        std::array::from_fn(|c| {
            // Slope at a key: none where the value turns round or rests, else
            // the harmonic mean of both sides.
            let slope = |j: usize| -> f32 {
                if j == 0 || j + 1 >= k.len() {
                    return 0.0;
                }
                let (h0, h1) = (k[j].0 - k[j - 1].0, k[j + 1].0 - k[j].0);
                let (d0, d1) = ((k[j].1[c] - k[j - 1].1[c]) / h0, (k[j + 1].1[c] - k[j].1[c]) / h1);
                if d0 * d1 <= 0.0 {
                    return 0.0;
                }
                let (w0, w1) = (2.0 * h1 + h0, h1 + 2.0 * h0);
                (w0 + w1) / (w0 / d0 + w1 / d1)
            };
            let (m0, m1) = (slope(i - 1) * h, slope(i) * h);
            let (u2, u3) = (u * u, u * u * u);
            (2.0 * u3 - 3.0 * u2 + 1.0) * a[c] + (u3 - 2.0 * u2 + u) * m0 + (3.0 * u2 - 2.0 * u3) * b[c] + (u3 - u2) * m1
        })
    }

    fn vec(&self, t: f32) -> Vec3
    where
        [f32; N]: Into<[f32; N]>,
    {
        let v = self.at(t);
        Vec3::new(v[0], v[1], v[2])
    }
}

fn track1(keys: &[(f32, f32)]) -> Track<1> {
    Track(keys.iter().map(|(t, v)| (*t, [*v])).collect())
}

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Starts slow, is fastest late, and still arrives without a jolt.
fn whip(x: f32) -> f32 {
    smooth(x.clamp(0.0, 1.0).powf(1.7))
}

fn short_way(q: Quat) -> Quat {
    if q.w < 0.0 { -q } else { q }
}

fn yaw(deg: f32) -> Quat {
    Quat::from_rotation_y(deg.to_radians())
}

/// Turned, leaning ahead and to the left, degrees.
fn posture(turn: f32, ahead: f32, left: f32) -> Quat {
    Quat::from_rotation_z(-left.to_radians()) * Quat::from_rotation_x(ahead.to_radians()) * yaw(turn)
}

/// A standing foot: where its ball is and how it is turned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stand {
    pub ball: Vec3,
    /// Degrees to the left of the fighter's heading.
    pub yaw: f32,
}

#[derive(Clone, Copy, Debug)]
struct Step {
    up: f32,
    down: f32,
    to: Stand,
    lift: f32,
    /// Round this point, so many degrees to the left, instead of straight.
    round: Option<(Vec3, f32)>,
}

/// How a move finds the body when it does not start from the guard.
#[derive(Clone, Copy, Debug)]
struct Begin {
    hips: [f32; 3],
    chest: [f32; 3],
    weight: f32,
    crouch: f32,
    /// Where the hips are off their place between the feet.
    off: Vec3,
    /// The right hand, the blade and its back, in the chest's own axes.
    blade: Option<(Vec3, Vec3, Vec3)>,
    /// The left hand, off-hand blade and its back (dual blades), in chest axes.
    off_blade: Option<(Vec3, Vec3, Vec3)>,
}

/// How the move before left the body: what the hips still have of it, the
/// arms' own joints and the blade in the hand.
#[derive(Clone, Copy, Debug)]
struct Carry {
    root: Vec3,
    hips: Quat,
    /// Collarbone, upper arm, forearm and hand, per side.
    arms: [[Quat; 4]; 2],
    blade: Quat,
    off_blade: Option<Quat>,
}

/// Being on a path: leaves at `from`, is there from `on` to `hold`, back at
/// `off`.
#[derive(Clone, Copy, Debug, Default)]
struct Window {
    from: f32,
    on: f32,
    hold: f32,
    off: f32,
}

impl Window {
    fn new(from: f32, on: f32, hold: f32, off: f32) -> Self {
        debug_assert!(from < on && on <= hold && hold < off, "{from} {on} {hold} {off}");
        Self { from, on, hold, off }
    }

    /// Out with `out`, back slow-fast-slow.
    fn at(&self, t: f32, out: fn(f32) -> f32) -> f32 {
        if t <= self.from || t >= self.off {
            0.0
        } else if t < self.hold {
            out((t - self.from) / (self.on - self.from))
        } else {
            1.0 - smooth((t - self.hold) / (self.off - self.hold))
        }
    }
}

/// Something that leaves the guard for a path in the fighter's space.
#[derive(Clone, Debug, Default)]
struct Reach {
    path: Track<3>,
    on: Window,
    /// Where the elbow (or knee) points on the path.
    bend: Vec3,
    /// Palm of the hand on the path.
    palm: Vec3,
}

/// The blade swung about the chest.
#[derive(Clone, Debug)]
struct Swing {
    /// The direction the tip travels at the target.
    across: Vec3,
    /// Where the edge looks there; a wrist cannot turn it up, so rising cuts
    /// lead with the flat or the back edge.
    edge: Vec3,
    /// Angle of the hands and of the blade from straight at the target.
    hands: Track<1>,
    blade: Track<1>,
    /// Hands from the shoulder line, metres.
    radius: Track<1>,
    on: Window,
    /// Straight at this point instead (thrusts, blocks).
    line: Option<Track<3>>,
    /// Where the point of the blade looks with `line`.
    point: Vec3,
}

/// One blow, written out. Everything is a function of time, so it can be
/// played at any frame rate, slowed, or stopped when it lands.
#[derive(Clone, Debug)]
pub struct Move {
    pub blow: Blow,
    pub arms: Arms,
    /// Left foot in front at the start / at the end.
    pub left_leads: bool,
    pub ends_left: bool,
    /// Seconds: when it lands, when the follow-through is done, when the
    /// guard is back.
    pub hit: f32,
    pub through: f32,
    pub end: f32,
    /// Fists and feet are written with the left foot in front and mirrored.
    mirror: bool,
    travel: Track<3>,
    stands: [Stand; 2],
    steps: [Vec<Step>; 2],
    /// Turn (degrees) and raised heel (degrees) over the ball while standing.
    pivot: [Track<2>; 2],
    /// Share of the weight on the left foot.
    weight: Track<1>,
    /// Hips down, metres.
    crouch: Track<1>,
    /// Turn, lean ahead, lean left, degrees.
    hips: Track<3>,
    chest: Track<3>,
    hands: [Reach; 2],
    /// Extra offset of the guard hands, chest space.
    cover: [Track<3>; 2],
    kick: Option<(usize, Reach, Track<1>)>,
    swing: Option<Swing>,
    /// Off-hand blade swing for [`Arms::Dual`].
    off_swing: Option<Swing>,
    begin: Option<Begin>,
    /// What the arms and the blade in the hand still have from the move
    /// before this one; it dies away with the wind-up.
    carry: Option<Carry>,
    /// Head turn away from the target (ahead, left), degrees.
    head: Track<3>,
    /// Where the elbow of each arm on a grip goes and how the hand lies on it,
    /// planned over the whole move ([`limbs::plan`]).
    ways: [Option<Track<2>>; 2],
    /// The same for the knee of a kicking leg.
    knee_way: Option<Track<2>>,
    /// How the rest of the body goes along where a joint alone would be bent
    /// past its end ([`Move::yield_`]).
    give: Track<GIVES>,
    /// Found by trying: what the limb and the hips add to land on the point.
    aim: Vec3,
    lunge: Vec3,
}

/// One moment of a [`Move`].
#[derive(Clone, Debug, Default)]
pub struct Frame {
    /// Hips position and local turns for [`own::skeleton`], relative to the
    /// place and heading where the move began.
    pub root: Vec3,
    pub rot: Vec<Quat>,
    pub globals: Globals,
    /// Feet standing.
    pub contact: [bool; 2],
    /// Where the fighter stands now (the game's position), same space.
    pub place: Vec3,
    /// Grip and direction (+Z along the blade, +Y its back) of a blade.
    pub blade: Option<(Vec3, Quat)>,
    /// Grip and direction of the left-hand blade when wielding [`Arms::Dual`].
    pub off_blade: Option<(Vec3, Quat)>,
    /// The point that hits: knuckles, foot, knee or blade.
    pub striker: Vec3,
    /// What the limbs were asked for.
    asks: [Option<Ask>; 2],
    leg_ask: Option<LegAsk>,
    /// What the strained joints push the body to do, as in [`Move::give`].
    push: [f32; GIVES],
}

/// Three vectors: turn of the hips, their shift, shift of the kicking foot.
const GIVES: usize = 9;
/// Furthest each of them goes, radians and metres.
const GIVE_MOST: [f32; 3] = [0.55, 0.22, 0.35];
const G_HIPS: usize = 0;
const G_ROOT: usize = 1;
const G_FOOT: usize = 2;

fn third(v: &[f32; GIVES], k: usize) -> Vec3 {
    Vec3::new(v[3 * k], v[3 * k + 1], v[3 * k + 2])
}

fn add_third(v: &mut [f32; GIVES], k: usize, by: Vec3) {
    let by = by.clamp_length_max(1.0);
    for (c, b) in by.to_array().into_iter().enumerate() {
        v[3 * k + c] += b;
    }
}

/// The guard's feet, `left_leads` in front.
pub fn stance(arms: Arms, left_leads: bool) -> [Stand; 2] {
    let (ahead, back, wide) = match arms {
        Arms::Fists => (0.27, -0.25, 0.12),
        Arms::Blade => (0.26, -0.25, 0.10),
        Arms::Great => (0.27, -0.27, 0.13),
        Arms::Dual => (0.26, -0.25, 0.12),
        Arms::Staff => (0.28, -0.28, 0.14),
        Arms::Spear => (0.30, -0.30, 0.14),
        Arms::Dagger => (0.24, -0.22, 0.11),
        Arms::Hatchet => (0.26, -0.24, 0.12),
    };
    let front = |s: f32| Stand { ball: Vec3::new(wide * s, 0.025, ahead + 0.05), yaw: -8.0 * s };
    let rear = |s: f32| Stand { ball: Vec3::new((wide + 0.02) * s, 0.025, back + 0.05), yaw: 42.0 * s };
    if left_leads { [front(1.0), rear(-1.0)] } else { [rear(1.0), front(-1.0)] }
}

fn moved(s: Stand, by: Vec3) -> Stand {
    Stand { ball: s.ball + by, ..s }
}

/// Turn of hips and chest in the guard, degrees, for the left foot leading.
fn guard_turn(arms: Arms) -> (f32, f32) {
    match arms {
        Arms::Fists => (-38.0, -28.0),
        Arms::Blade => (-20.0, -10.0),
        Arms::Great => (-26.0, -14.0),
        Arms::Dual => (-22.0, -12.0),
        Arms::Staff => (-32.0, -18.0),
        Arms::Spear => (-36.0, -22.0),
        Arms::Dagger => (-30.0, -20.0),
        Arms::Hatchet => (-24.0, -14.0),
    }
}

/// Resting hands, from the chest joint in the chest's own axes; left, right.
fn guard_hands(arms: Arms) -> [Vec3; 2] {
    match arms {
        Arms::Fists => [Vec3::new(0.10, 0.25, 0.36), Vec3::new(-0.10, 0.22, 0.24)],
        Arms::Blade => [Vec3::new(0.21, -0.02, 0.20), Vec3::new(-0.19, -0.03, 0.35)],
        Arms::Great => [Vec3::new(0.00, -0.14, 0.27), Vec3::new(-0.03, -0.06, 0.34)],
        Arms::Dual => [Vec3::new(0.22, 0.00, 0.30), Vec3::new(-0.20, -0.02, 0.34)],
        Arms::Staff => [Vec3::new(-0.02, -0.14, 0.23), Vec3::new(-0.11, -0.02, 0.44)],
        Arms::Spear => [Vec3::new(0.00, -0.14, 0.21), Vec3::new(-0.11, -0.04, 0.45)],
        Arms::Dagger => [Vec3::new(0.18, 0.06, 0.26), Vec3::new(-0.16, 0.02, 0.34)],
        Arms::Hatchet => [Vec3::new(0.21, 0.02, 0.22), Vec3::new(-0.19, 0.00, 0.33)],
    }
}

/// How far ahead of the feet's middle a blow lands without a step.
pub fn reach(blow: Blow, arms: Arms) -> f32 {
    match (blow, arms) {
        (Blow::Straight { lead: true }, _) => 0.84,
        (Blow::Straight { lead: false }, _) => 0.86,
        (Blow::Hook { .. }, _) => 0.58,
        (Blow::Uppercut { .. }, _) => 0.52,
        (Blow::Overhand, _) => 0.74,
        (Blow::Knee, _) => 0.55,
        (Blow::FrontKick, _) => 1.05,
        (Blow::RoundKick, _) => 0.98,
        (Blow::SideKick, _) => 1.02,
        (Blow::Cut { .. }, Arms::Great) => 1.55,
        (Blow::Cut { .. }, Arms::Dual) => 1.22,
        (Blow::Cut { .. }, Arms::Staff) => 1.40,
        (Blow::Cut { .. }, Arms::Spear) => 1.52,
        (Blow::Cut { .. }, Arms::Dagger) => 0.92,
        (Blow::Cut { .. }, Arms::Hatchet) => 1.08,
        (Blow::Cut { .. }, _) => 1.30,
        (Blow::Thrust, Arms::Great) => 1.45,
        (Blow::Thrust, Arms::Dual) => 1.22,
        (Blow::Thrust, Arms::Staff) => 1.42,
        (Blow::Thrust, Arms::Spear) => 1.65,
        (Blow::Thrust, Arms::Dagger) => 0.96,
        (Blow::Thrust, Arms::Hatchet) => 1.04,
        (Blow::Thrust, _) => 1.30,
        (Blow::Spin { .. }, Arms::Great) => 1.50,
        (Blow::Spin { .. }, Arms::Dual) => 1.20,
        (Blow::Spin { .. }, Arms::Staff) => 1.40,
        (Blow::Spin { .. }, Arms::Spear) => 1.48,
        (Blow::Spin { .. }, Arms::Dagger) => 0.92,
        (Blow::Spin { .. }, Arms::Hatchet) => 1.08,
        (Blow::Spin { .. }, _) => 1.25,
        (Blow::Leap, Arms::Great) => 1.95,
        (Blow::Leap, Arms::Dual) => 1.62,
        (Blow::Leap, Arms::Staff) => 1.80,
        (Blow::Leap, Arms::Spear) => 1.90,
        (Blow::Leap, Arms::Dagger) => 1.32,
        (Blow::Leap, Arms::Hatchet) => 1.48,
        (Blow::Leap, _) => 1.70,
        _ => 0.0,
    }
}

impl Move {
    /// Write `blow` at `target`, starting with the left or the right foot in
    /// front. `feet` are the feet as they stand now (fighter's space, 1.75 m
    /// body); feet that are not in the guard step into it first.
    pub fn new(blow: Blow, arms: Arms, target: Target, left_leads: bool, feet: Option<[Stand; 2]>) -> Self {
        Self::written(blow, arms, target, left_leads, feet, None)
    }

    /// Write `blow` so that it flows out of `was`, `t` seconds into it: the
    /// wind-up starts where that one's body and blade are, not in the guard.
    /// The new move's space is the place of the fighter then, `turn` degrees to
    /// the left of the old heading; `feet` as for [`Move::new`].
    /// Blades only; fists start from the guard, as they are back in no time.
    pub fn after(was: &Move, t: f32, blow: Blow, target: Target, turn: f32, feet: Option<[Stand; 2]>) -> Self {
        let t = t.clamp(0.0, was.end);
        let place = was.travel.vec(t);
        let face = yaw(-turn);
        let stands = |k: usize| {
            let (ball, y, _, _) = was.foot(k, t);
            Stand { ball: face * (ball - place).with_y(BALL_UP), yaw: (y - turn + 180.0).rem_euclid(360.0) - 180.0 }
        };
        if was.arms == Arms::Fists || was.mirror || t >= was.end {
            let there = if was.mirror { [flip_stand(stands(R)), flip_stand(stands(L))] } else { [stands(L), stands(R)] };
            return Self::new(blow, was.arms, target, was.ends_left, feet.or(Some(there)));
        }
        let feet = feet.unwrap_or([stands(L), stands(R)]);
        let (sk, rig) = body();
        let mut f = Frame::default();
        was.at(t, 0.0, &sk, &rig, &mut f);
        let j = |n: &str| sk.find(&[n]).expect("own skeleton");
        let (cp, cq) = (f.globals.pos[j("Chest")], f.globals.rot[j("Chest")]);
        let round = |v: [f32; 3]| [(v[0] - turn + 180.0).rem_euclid(360.0) - 180.0, v[1], v[2]];
        let begin = Begin {
            hips: round(was.hips.at(t)),
            chest: round(was.chest.at(t)),
            weight: was.weight.at(t)[0],
            crouch: was.crouch.at(t)[0],
            off: face * (was.lunge * was.aiming(t) + third(&was.give.at(t), G_ROOT)),
            blade: f.blade.map(|(_, q)| (cq.inverse() * (f.globals.pos[j("RightHand")] - cp), cq.inverse() * q * Vec3::Z, cq.inverse() * q * Vec3::Y)),
            off_blade: f.off_blade.map(|(_, q)| (cq.inverse() * (f.globals.pos[j("LeftHand")] - cp), cq.inverse() * q * Vec3::Z, cq.inverse() * q * Vec3::Y)),
        };
        let mut m = Self::written(blow, was.arms, target, was.ends_left, Some(feet), Some(begin));
        let mut g = Frame::default();
        m.at(0.0, 0.0, &sk, &rig, &mut g);
        let arms = ["Left", "Right"].map(|side| ARM_JOINTS.map(|n| f.rot[j(&format!("{side}{n}"))]));
        let blade = f.globals.rot[j("RightHand")].inverse() * f.blade.map_or(Quat::IDENTITY, |b| b.1);
        let off_blade = f.off_blade.map(|b| f.globals.rot[j("LeftHand")].inverse() * b.1);
        m.carry = Some(Carry { root: face * (f.root - place) - g.root, hips: short_way(face * f.rot[0] * g.rot[0].inverse()), arms, blade, off_blade });
        m
    }

    fn written(blow: Blow, arms: Arms, target: Target, left_leads: bool, feet: Option<[Stand; 2]>, begin: Option<Begin>) -> Self {
        // Without a blade the whole body mirrors; a blade stays in its hand.
        let mirror = arms == Arms::Fists && !left_leads;
        let (blow, target, feet) = if mirror {
            let feet = feet.map(|[l, r]| [flip_stand(r), flip_stand(l)]);
            (flip_blow(blow), Target { left: -target.left, ..target }, feet)
        } else {
            (blow, target, feet)
        };
        let lead = left_leads || mirror;
        let mut m = Self::guard(arms, lead);
        m.blow = blow;
        m.write(blow, target);
        if let Some(b) = begin {
            (m.hips.0[0].1, m.chest.0[0].1) = (b.hips, b.chest);
            (m.weight.0[0].1, m.crouch.0[0].1) = ([b.weight], [b.crouch]);
            m.begin = begin;
        }
        m.settle_into(feet);
        m.settle_on(Vec3::new(target.left, target.height, target.ahead));
        m.mirror = mirror;
        if mirror {
            m.left_leads = false;
            m.ends_left = !m.ends_left;
            m.blow = flip_blow(blow);
        }
        m
    }

    /// Standing ready.
    pub fn guard(arms: Arms, left_leads: bool) -> Self {
        if arms == Arms::Fists && !left_leads {
            return Self { mirror: true, left_leads, ends_left: left_leads, ..Self::guard(arms, true) };
        }
        let s = if left_leads { 1.0 } else { -1.0 };
        let (h, c) = guard_turn(arms);
        let lean = if arms == Arms::Fists { 7.0 } else { 4.0 };
        let mut m = Self {
            blow: Blow::Block,
            arms,
            left_leads,
            ends_left: left_leads,
            hit: 0.0,
            through: 0.0,
            end: 0.0,
            mirror: false,
            travel: Track::new(&[(0.0, [0.0; 3])]),
            stands: stance(arms, left_leads),
            steps: Default::default(),
            pivot: Default::default(),
            weight: track1(&[(0.0, 0.5)]),
            crouch: track1(&[(0.0, 0.0)]),
            hips: Track::new(&[(0.0, [h * s, 2.0, 0.0])]),
            chest: Track::new(&[(0.0, [c * s, lean, 0.0])]),
            hands: Default::default(),
            cover: Default::default(),
            kick: None,
            swing: None,
            off_swing: None,
            begin: None,
            carry: None,
            head: Track::new(&[(0.0, [0.0; 3])]),
            ways: [None, None],
            give: Track::default(),
            knee_way: None,
            aim: Vec3::ZERO,
            lunge: Vec3::ZERO,
        };
        let (sk, rig) = body();
        m.plan(&sk, &rig, &mut Frame::default(), true);
        m
    }

    /// Back into the guard from feet that stand anywhere else.
    pub fn ready(arms: Arms, left_leads: bool, feet: [Stand; 2]) -> Self {
        let mirror = arms == Arms::Fists && !left_leads;
        let mut m = Self::guard(arms, left_leads || mirror);
        (m.hit, m.through, m.end) = (0.24, 0.30, 0.42);
        m.settle_into(Some(if mirror { [flip_stand(feet[1]), flip_stand(feet[0])] } else { feet }));
        let (sk, rig) = body();
        m.plan(&sk, &rig, &mut Frame::default(), true);
        (m.mirror, m.left_leads, m.ends_left) = (mirror, left_leads, left_leads);
        m
    }

    /// Try the blow and correct it until it lands on `p`: the limb takes what
    /// it can, the hips give the rest.
    fn settle_on(&mut self, p: Vec3) {
        if !matches!(self.blow, Blow::Straight { .. } | Blow::Hook { .. } | Blow::Uppercut { .. } | Blow::Overhand | Blow::Knee | Blow::FrontKick | Blow::RoundKick | Blow::SideKick | Blow::Cut { .. } | Blow::Thrust | Blow::Spin { .. } | Blow::Leap) {
            let (sk, rig) = body();
            let mut f = Frame::default();
            self.plan(&sk, &rig, &mut f, true);
            self.yield_(&sk, &rig, &mut f, 4);
            self.plan(&sk, &rig, &mut f, false);
            return;
        }
        let (sk, rig) = body();
        let mut f = Frame::default();
        // A knee is not where the ankle is: moving that far only folds the leg.
        let most = if self.blow == Blow::Knee { 0.10 } else { 0.45 };
        let mut best = (f32::INFINITY, Vec3::ZERO, Vec3::ZERO);
        self.plan(&sk, &rig, &mut f, true);
        for i in 0..14 {
            if i == 6 {
                best.0 = f32::INFINITY;
            }
            // The corrections move the target of the limbs: once they are nearly
            // in, plan again.
            if i == 3 || i == 6 {
                self.yield_(&sk, &rig, &mut f, 6);
                self.plan(&sk, &rig, &mut f, i == 6);
            }
            if i == 9 {
                self.plan(&sk, &rig, &mut f, false);
                best.0 = f32::INFINITY;
            }
            self.at(self.hit, 0.0, &sk, &rig, &mut f);
            let off = p - f.striker;
            // A straight punch lands with a long arm: too near, the hips give way.
            let short = if let Blow::Straight { lead } = self.blow {
                let k = if lead { ["LeftArm", "LeftHand"] } else { ["RightArm", "RightHand"] }.map(|n| f.globals.pos[sk.find(&[n]).expect("own skeleton")]);
                let arm = k[1] - k[0];
                arm.with_y(0.0).normalize_or_zero() * (0.95 * ARM - arm.length()).max(0.0)
            } else {
                Vec3::ZERO
            };
            let miss = off.length() + 0.25 * short.length();
            if miss < best.0 {
                best = (miss, self.aim, self.lunge);
            }
            if miss < 0.004 && i > 9 {
                break;
            }
            // Gentler once the first corrections are in.
            let gain = if i < 3 { 1.0 } else { 0.5 };
            self.aim = (self.aim + off * gain).clamp_length_max(most);
            if i > 0 {
                let flat = Vec3::new(off.x * 0.5, off.y.min(0.0) * 0.4, off.z);
                self.lunge = (self.lunge + (flat * 0.8 - short) * gain).clamp_length_max(0.26);
            }
        }
        (self.aim, self.lunge) = (best.1, best.2);
    }

    /// Plan elbows, hands on the grip and the knee of a kick for the whole
    /// move.
    fn plan(&mut self, sk: &Skeleton, rig: &Rig, f: &mut Frame, fresh: bool) {
        // The moment of landing is one of them.
        let mut times: Vec<f32> = vec![];
        for (a, b) in [(0.0, self.hit), (self.hit, self.through), (self.through, self.end)] {
            let n = ((b - a) / 0.030).ceil().max(1.0);
            times.extend((0..n as usize).map(|i| a + (b - a) * i as f32 / n));
        }
        times.push(self.end);
        times.dedup_by(|b, a| *b - *a < 1e-4);
        {
            if fresh {
                self.ways = [None, None];
            }
            let n = |s: &str| sk.offsets[sk.find(&[s]).expect("own skeleton")].length();
            let lengths = (n("RightForeArm"), n("RightHand"));
            const DEG: f32 = std::f32::consts::PI / 180.0;
            for k in [R, L] {
                let asks: Vec<_> = times.iter().map(|t| {
                    self.at(*t, 0.0, sk, rig, f);
                    (*t, f.asks[k].expect("both arms"))
                }).collect();
                let rolls: Vec<f32> = (-3..=3).map(|i| i as f32 * 80.0 / 3.0 * DEG).collect();
                let s = if k == L { 1.0 } else { -1.0 };
                self.ways[k] = Some(match self.ways[k].take() {
                    Some(way) if way.0.len() == asks.len() => limbs::ease(&asks, lengths, s, &rolls, way),
                    _ => limbs::plan(&asks, lengths, s, &rolls),
                });
            }
        }
        if let Some((k, ..)) = &self.kick {
            let k = *k;
            self.knee_way = None;
            let asks: Vec<_> = times.iter().filter_map(|t| {
                self.at(*t, 0.0, sk, rig, f);
                Some((*t, f.leg_ask?))
            }).collect();
            let leg = &rig.legs[k];
            self.knee_way = Some(limbs::plan_leg(&asks, (sk.offsets[leg.knee].length(), sk.offsets[leg.ankle].length()), k == L));
        }
    }

    /// The body follows its strained joints like something held by springs:
    /// the hips turn and shift, a kicking foot takes another way.
    fn yield_(&mut self, sk: &Skeleton, rig: &Rig, f: &mut Frame, rounds: usize) {
        let n = (self.end / 0.045).ceil().max(2.0) as usize;
        if self.give.0.len() != n + 1 {
            self.give = Track((0..=n).map(|i| (self.end * i as f32 / n as f32, [0.0; GIVES])).collect());
        }
        for _ in 0..rounds {
            let mut push: Vec<[f32; GIVES]> = self.give.0.iter().map(|(t, _)| {
                self.at(*t, 0.0, sk, rig, f);
                f.push
            }).collect();
            if push.iter().flatten().all(|v| v.abs() < 1e-3) {
                break;
            }
            // It starts early and dies away late, and both ends are the guard.
            for _ in 0..2 {
                let was = push.clone();
                for i in 1..n {
                    push[i] = std::array::from_fn(|c| 0.25 * was[i - 1][c] + 0.5 * was[i][c] + 0.25 * was[i + 1][c]);
                }
            }
            for i in 1..n {
                let mut now = self.give.0[i].1;
                for (k, most) in GIVE_MOST.into_iter().enumerate() {
                    let v = (third(&now, k) + third(&push[i], k)).clamp_length_max(most);
                    now[3 * k..3 * k + 3].copy_from_slice(&v.to_array());
                }
                self.give.0[i].1 = now;
            }
        }
    }

    /// How much of [`Self::settle_on`]'s correction applies at `t`.
    fn aiming(&self, t: f32) -> f32 {
        smooth(t / (0.85 * self.hit).max(0.01)) * (1.0 - smooth((t - self.through) / (self.end - self.through - 0.02).max(0.01)))
    }

    fn write(&mut self, blow: Blow, to: Target) {
        // Beats: wind-up, landing, follow-through, back in the guard.
        let (hit, through, end) = match (blow, self.arms) {
            (Blow::Straight { lead: true }, _) => (0.17, 0.20, 0.42),
            (Blow::Straight { .. }, _) => (0.23, 0.27, 0.56),
            (Blow::Hook { .. }, _) => (0.27, 0.34, 0.64),
            (Blow::Uppercut { .. }, _) => (0.29, 0.35, 0.66),
            (Blow::Overhand, _) => (0.31, 0.38, 0.70),
            (Blow::Knee, _) => (0.32, 0.38, 0.74),
            (Blow::FrontKick, _) => (0.38, 0.42, 0.88),
            (Blow::RoundKick, _) => (0.42, 0.50, 1.02),
            (Blow::SideKick, _) => (0.42, 0.47, 0.98),
            (Blow::Cut { .. }, Arms::Great) => (0.46, 0.62, 1.12),
            (Blow::Cut { .. }, Arms::Dual) => (0.27, 0.38, 0.70),
            (Blow::Cut { .. }, Arms::Staff) => (0.35, 0.48, 0.88),
            (Blow::Cut { .. }, Arms::Spear) => (0.38, 0.52, 0.94),
            (Blow::Cut { .. }, Arms::Dagger) => (0.20, 0.28, 0.54),
            (Blow::Cut { .. }, Arms::Hatchet) => (0.33, 0.45, 0.82),
            (Blow::Cut { .. }, _) => (0.31, 0.43, 0.80),
            (Blow::Thrust, Arms::Great) => (0.40, 0.46, 0.92),
            (Blow::Thrust, Arms::Dual) => (0.24, 0.29, 0.60),
            (Blow::Thrust, Arms::Staff) => (0.30, 0.36, 0.74),
            (Blow::Thrust, Arms::Spear) => (0.30, 0.37, 0.78),
            (Blow::Thrust, Arms::Dagger) => (0.18, 0.23, 0.48),
            (Blow::Thrust, Arms::Hatchet) => (0.26, 0.32, 0.66),
            (Blow::Thrust, _) => (0.28, 0.33, 0.70),
            (Blow::Spin { .. }, Arms::Great) => (0.78, 0.94, 1.46),
            (Blow::Spin { .. }, Arms::Dual) => (0.56, 0.68, 1.04),
            (Blow::Spin { .. }, Arms::Staff) => (0.64, 0.78, 1.20),
            (Blow::Spin { .. }, Arms::Spear) => (0.68, 0.82, 1.28),
            (Blow::Spin { .. }, Arms::Dagger) => (0.46, 0.56, 0.88),
            (Blow::Spin { .. }, Arms::Hatchet) => (0.60, 0.73, 1.12),
            (Blow::Spin { .. }, _) => (0.62, 0.75, 1.16),
            (Blow::Leap, Arms::Great) => (0.80, 0.94, 1.56),
            (Blow::Leap, Arms::Dual) => (0.64, 0.76, 1.24),
            (Blow::Leap, Arms::Staff) => (0.72, 0.85, 1.38),
            (Blow::Leap, Arms::Spear) => (0.76, 0.89, 1.46),
            (Blow::Leap, Arms::Dagger) => (0.52, 0.62, 1.02),
            (Blow::Leap, Arms::Hatchet) => (0.66, 0.78, 1.28),
            (Blow::Leap, _) => (0.72, 0.84, 1.38),
            (Blow::Block, _) => (0.10, 0.30, 0.52),
            (Blow::Slip { .. }, _) => (0.15, 0.25, 0.50),
            (Blow::Duck, _) => (0.18, 0.32, 0.62),
            (Blow::Dodge { left, ahead }, _) => {
                let far = (left.hypot(ahead) - 0.8).max(0.0);
                (0.18 + 0.07 * far, 0.26 + 0.10 * far, 0.46 + 0.14 * far)
            }
            (Blow::Hurt { power, .. }, _) => {
                let p = power.clamp(0.0, 1.0);
                (0.065, 0.14, 0.44 + 0.50 * p)
            }
        };
        (self.hit, self.through, self.end) = (hit, through, end);
        let step = (to.ahead - reach(blow, self.arms)).clamp(-0.25, if blow == Blow::Leap { 1.2 } else { 0.75 });
        let point = Vec3::new(to.left, to.height, to.ahead);
        match blow {
            Blow::Straight { lead } => self.straight(lead, point, step),
            Blow::Hook { lead } => self.hook(lead, point, step),
            Blow::Uppercut { lead } => self.uppercut(lead, point, step),
            Blow::Overhand => self.overhand(point, step),
            Blow::Knee => self.knee(point, step),
            Blow::FrontKick => self.front_kick(point, step),
            Blow::RoundKick => self.round_kick(point, step),
            Blow::SideKick => self.side_kick(point, step),
            Blow::Cut { angle } => self.cut(angle, point, step),
            Blow::Thrust => self.thrust(point, step),
            Blow::Spin { left } => self.spin(if left { 1.0 } else { -1.0 }, point, step),
            Blow::Leap => self.leap(point, step),
            Blow::Block => self.block(point),
            Blow::Slip { left } => self.slip(if left { 1.0 } else { -1.0 }),
            Blow::Duck => self.duck(),
            Blow::Dodge { left, ahead } => self.dodge(Vec3::new(left, 0.0, ahead)),
            Blow::Hurt { left, ahead, power } => self.hurt(Vec3::new(left, 0.0, ahead), to.height, power),
        }
    }

    // ------------------------------------------------------------ helpers

    fn lead(&self) -> usize {
        if self.left_leads { L } else { R }
    }

    /// The guard's posture at the start and at the end (stance may change).
    fn base(&self) -> ([f32; 3], [f32; 3]) {
        (self.hips.0[0].1, self.chest.0[0].1)
    }

    /// Hips and chest through `(time, turn, ahead, left)` keys, from the guard
    /// and back to it. The chest runs a little behind the hips.
    fn body(&mut self, hips: &[(f32, [f32; 3])], chest: &[(f32, [f32; 3])]) {
        let (h, c) = self.base();
        let s = if self.left_leads == self.ends_left { 1.0 } else { -1.0 };
        let back = |k: [f32; 3]| [k[0] * s, k[1], k[2]];
        let run = |first: [f32; 3], keys: &[(f32, [f32; 3])]| {
            let mut v = vec![(0.0, first)];
            v.extend_from_slice(keys);
            v.push((self.end, back(first)));
            Track::new(&v)
        };
        (self.hips, self.chest) = (run(h, hips), run(c, chest));
    }

    /// Both feet go `by` along: the front foot first for going ahead, the
    /// rear one closes up after the blow.
    fn shuffle(&mut self, by: Vec3) {
        if by.length() < 0.02 {
            return;
        }
        let ahead = by.z >= 0.0;
        let first = if ahead { self.lead() } else { 1 - self.lead() };
        let size = 0.02 + 0.06 * by.length();
        let to = [0, 1].map(|k| moved(self.stands[k], by));
        self.steps[first].push(Step { up: 0.15 * self.hit, down: (self.hit - 0.015).max(0.5 * self.hit), to: to[first], lift: size, round: None });
        let up = self.through + 0.02;
        self.steps[1 - first].push(Step { up, down: up + 0.5 * (self.end - up) + 0.05, to: to[1 - first], lift: size, round: None });
        self.go(by);
    }

    /// The fighter's place moves `by`.
    fn go(&mut self, by: Vec3) {
        let share = |k: f32| (by * k).to_array();
        self.travel = Track::new(&[(0.0, [0.0; 3]), (0.12 * self.hit, [0.0; 3]), (self.hit, share(0.72)), (self.end, share(1.0))]);
    }

    /// The rear foot passes the front one and lands `down`; the stance flips.
    fn pass(&mut self, by: Vec3, up: f32, down: f32, lift: f32) {
        let rear = 1 - self.lead();
        self.ends_left = !self.left_leads;
        let to = stance(self.arms, self.ends_left);
        self.steps[rear].push(Step { up, down, to: moved(to[rear], by), lift, round: None });
        // The other one is left behind, turned out: it follows on its ball.
        let other = 1 - rear;
        let up = self.through + 0.04;
        self.steps[other].push(Step { up, down: (up + 0.22).min(self.end - 0.02), to: moved(to[other], by), lift: 0.03, round: None });
        self.go(by);
    }

    fn turn_foot(&mut self, k: usize, from: f32, turn: f32, heel: f32) {
        let (hit, back) = (self.hit, self.through + 0.05);
        self.pivot[k] = Track::new(&[(from, [0.0; 2]), (hit, [turn, heel]), (back, [turn, heel * 0.8]), (self.end - 0.04, [0.0; 2])]);
    }

    /// The hand's path: `(time, point)`; on it from `from`, off it by `off`.
    fn throw(&mut self, k: usize, keys: &[(f32, Vec3)], from: f32, on: f32, off: f32, bend: Vec3, palm: Vec3) {
        self.hands[k] = Reach {
            path: Track::new(&keys.iter().map(|(t, p)| (*t, p.to_array())).collect::<Vec<_>>()),
            on: Window::new(from, on, self.through.max(on), off),
            bend,
            palm,
        };
    }

    // ------------------------------------------------------------ hands

    fn straight(&mut self, lead: bool, p: Vec3, step: f32) {
        let (t, th) = (self.hit, self.through);
        self.shuffle(Vec3::Z * step);
        // A little through the target, so it lands with speed left.
        let fist = p + Vec3::Z * (0.05 - FIST);
        let low = ((1.45 - p.y) / 0.45).clamp(0.0, 1.0);
        if lead {
            self.weight = track1(&[(0.0, 0.5), (0.3 * t, 0.42), (t, 0.68), (th, 0.68), (self.end, 0.5)]);
            self.body(&[(0.35 * t, [-36.0, 2.0, 0.0]), (0.92 * t, [-44.0, 4.0, 0.0]), (th, [-44.0, 4.0, 0.0])],
                &[(0.4 * t, [-22.0, 7.0, 0.0]), (t, [-52.0, 10.0 + 14.0 * low, 3.0]), (th, [-52.0, 10.0 + 14.0 * low, 3.0])]);
            self.throw(L, &[(0.0, fist)], 0.50 * t, t + 0.025, self.end - 0.02, Vec3::new(0.35, -1.0, 0.0), Vec3::NEG_Y);
        } else {
            self.weight = track1(&[(0.0, 0.5), (0.35 * t, 0.40), (t, 0.76), (th, 0.76), (self.end, 0.5)]);
            self.body(&[(0.35 * t, [-46.0, 3.0, 0.0]), (0.88 * t, [24.0, 6.0, 0.0]), (th, [28.0, 6.0, 0.0])],
                &[(0.45 * t, [-38.0, 7.0, 0.0]), (t, [42.0, 12.0 + 14.0 * low, -4.0]), (th, [46.0, 12.0 + 14.0 * low, -4.0])]);
            self.turn_foot(R, 0.3 * t, 46.0, 34.0);
            self.throw(R, &[(0.0, fist)], 0.56 * t, t + 0.03, self.end - 0.04, Vec3::new(-0.35, -1.0, 0.0), Vec3::NEG_Y);
        }
        self.crouch = track1(&[(0.0, 0.0), (0.4 * t, 0.02), (t, 0.02 + 0.13 * low), (th, 0.02 + 0.13 * low), (self.end, 0.0)]);
    }

    fn hook(&mut self, lead: bool, p: Vec3, step: f32) {
        let (t, th) = (self.hit, self.through);
        self.shuffle(Vec3::Z * step);
        let low = ((1.45 - p.y) / 0.45).clamp(0.0, 1.0);
        let s = if lead { 1.0 } else { -1.0 };
        let k = if lead { L } else { R };
        // Round from the side, through the target, short on the far side.
        let mid = step * 0.6;
        let wide = Vec3::new(0.47 * s, p.y - 0.06, mid + 0.24);
        let path = [(0.45 * t, wide), (0.78 * t, Vec3::new(0.34 * s + p.x, p.y, p.z - 0.17)), (t, p + Vec3::new(0.05 * s, 0.0, -0.03)), (th, p + Vec3::new(-0.16 * s, 0.0, -0.08))];
        let sit = 0.03 + 0.15 * low;
        if lead {
            self.weight = track1(&[(0.0, 0.5), (0.45 * t, 0.68), (t, 0.42), (th, 0.40), (self.end, 0.5)]);
            self.body(&[(0.45 * t, [-18.0, 4.0, 3.0]), (0.9 * t, [-72.0, 3.0, 0.0]), (th, [-80.0, 3.0, 0.0])],
                &[(0.5 * t, [4.0, 9.0, 7.0]), (t, [-68.0, 7.0 + 8.0 * low, 0.0]), (th, [-84.0, 7.0 + 8.0 * low, -2.0])]);
            self.turn_foot(L, 0.4 * t, -52.0, 30.0);
        } else {
            self.weight = track1(&[(0.0, 0.5), (0.4 * t, 0.34), (t, 0.70), (th, 0.72), (self.end, 0.5)]);
            self.body(&[(0.4 * t, [-50.0, 4.0, -2.0]), (0.9 * t, [34.0, 4.0, 0.0]), (th, [44.0, 4.0, 0.0])],
                &[(0.48 * t, [-48.0, 9.0, -6.0]), (t, [44.0, 9.0 + 8.0 * low, 0.0]), (th, [62.0, 9.0 + 8.0 * low, 3.0])]);
            self.turn_foot(R, 0.35 * t, 56.0, 38.0);
        }
        self.crouch = track1(&[(0.0, 0.0), (0.45 * t, sit + 0.02), (t, sit), (th, sit), (self.end, 0.0)]);
        // Elbow up behind the fist, palm down.
        self.throw(k, &path, 0.08 * t, 0.62 * t, self.end - 0.10, Vec3::new(1.0 * s, 0.30 - 0.5 * low, -0.4), Vec3::new(-0.35 * s, -1.0, 0.0));
    }

    fn uppercut(&mut self, lead: bool, p: Vec3, step: f32) {
        let (t, th) = (self.hit, self.through);
        self.shuffle(Vec3::Z * step);
        let s = if lead { 1.0 } else { -1.0 };
        let k = if lead { L } else { R };
        let z = step * 0.6;
        let path = [(0.48 * t, Vec3::new(0.23 * s, 1.00, z + 0.16)), (0.76 * t, Vec3::new(0.14 * s, 1.08, z + 0.33)), (t, p - Vec3::Y * FIST), (th, p + Vec3::new(-0.02 * s, 0.07, -0.08))];
        if lead {
            self.weight = track1(&[(0.0, 0.5), (0.45 * t, 0.68), (t, 0.55), (self.end, 0.5)]);
            self.body(&[(0.45 * t, [-14.0, 6.0, 4.0]), (0.9 * t, [-46.0, -2.0, 0.0]), (th, [-52.0, -3.0, 0.0])],
                &[(0.5 * t, [4.0, 18.0, 9.0]), (t, [-50.0, 1.0, 0.0]), (th, [-60.0, -3.0, 0.0])]);
            self.turn_foot(L, 0.45 * t, -30.0, 22.0);
        } else {
            self.weight = track1(&[(0.0, 0.5), (0.45 * t, 0.36), (t, 0.70), (self.end, 0.5)]);
            self.body(&[(0.45 * t, [-46.0, 6.0, -3.0]), (0.9 * t, [18.0, -2.0, 0.0]), (th, [26.0, -3.0, 0.0])],
                &[(0.5 * t, [-46.0, 18.0, -9.0]), (t, [30.0, 1.0, 0.0]), (th, [42.0, -3.0, 0.0])]);
            self.turn_foot(R, 0.35 * t, 48.0, 36.0);
        }
        self.crouch = track1(&[(0.0, 0.0), (0.5 * t, 0.11), (t, 0.0), (th, -0.01), (self.end, 0.0)]);
        self.throw(k, &path, 0.06 * t, 0.46 * t, self.end - 0.10, Vec3::new(0.25 * s, -1.0, -0.6), Vec3::new(0.0, 0.1, -1.0));
    }

    fn overhand(&mut self, p: Vec3, step: f32) {
        let (t, th) = (self.hit, self.through);
        self.shuffle(Vec3::new(0.04, 0.0, step));
        let z = step * 0.6;
        let path = [(0.46 * t, Vec3::new(-0.36, 1.50, z + 0.02)), (0.76 * t, Vec3::new(-0.26, p.y + 0.20, z + 0.36)), (t, p + Vec3::new(-0.02, 0.03, -0.05)), (th, p + Vec3::new(0.12, -0.22, -0.12))];
        self.weight = track1(&[(0.0, 0.5), (0.4 * t, 0.36), (t, 0.80), (th, 0.82), (self.end, 0.5)]);
        self.body(&[(0.4 * t, [-54.0, 0.0, 0.0]), (0.9 * t, [30.0, 9.0, 4.0]), (th, [38.0, 11.0, 5.0])],
            &[(0.48 * t, [-52.0, 3.0, -4.0]), (t, [46.0, 20.0, 10.0]), (th, [62.0, 26.0, 12.0])]);
        self.turn_foot(R, 0.35 * t, 54.0, 44.0);
        self.crouch = track1(&[(0.0, 0.0), (0.45 * t, 0.02), (t, 0.07), (th, 0.09), (self.end, 0.0)]);
        self.throw(R, &path, 0.05 * t, 0.46 * t, self.end - 0.12, Vec3::new(-1.0, 0.5, -0.3), Vec3::new(0.2, -1.0, 0.2));
    }

    // ------------------------------------------------------------ legs

    /// Weight on the other leg, hands kept up, kicking foot along `keys`
    /// (ankle), landing back in the guard `by` along.
    fn kick_with(&mut self, k: usize, keys: &[(f32, Vec3)], bend: Vec3, point: &[(f32, f32)], by: Vec3) {
        let (t, th, end) = (self.hit, self.through, self.end);
        let s = if k == L { 1.0 } else { -1.0 };
        let _ = s;
        let support = if k == L { 0.03 } else { 0.97 };
        self.weight = track1(&[(0.0, 0.5), (0.42 * t, support), (th + 0.14, support), (end - 0.05, 0.5)]);
        if by.length() > 0.02 {
            // The standing foot opens with a short step.
            let other = 1 - k;
            self.steps[other].push(Step { up: 0.02, down: 0.36 * t, to: moved(self.stands[other], by), lift: 0.03, round: None });
        }
        self.steps[k].push(Step { up: 0.30 * t, down: end - 0.10, to: moved(self.stands[k], by), lift: 0.0, round: None });
        self.go(by);
        self.travel = Track::new(&[(0.0, [0.0; 3]), (0.7 * t, by.to_array()), (end, by.to_array())]);
        self.kick = Some((
            k,
            Reach {
                path: Track::new(&keys.iter().map(|(t, p)| (*t, (*p + if *t < 0.45 * self.hit { by * 0.8 } else { by * 0.0 }).to_array())).collect::<Vec<_>>()),
                on: Window::new(0.30 * t, 0.62 * t, th + 0.12, end - 0.11),
                bend,
                palm: Vec3::ZERO,
            },
            track1(point),
        ));
    }

    fn front_kick(&mut self, p: Vec3, step: f32) {
        let (t, th) = (self.hit, self.through);
        let by = Vec3::Z * step.max(-0.1);
        let z = by.z;
        let keys = [
            (0.62 * t, Vec3::new(-0.10, 0.52, z + 0.14)),
            (t, p + Vec3::new(-0.02, -0.03, -0.09)),
            (th, p + Vec3::new(-0.02, -0.03, -0.09)),
            (th + 0.14, Vec3::new(-0.10, 0.50, z + 0.16)),
        ];
        self.kick_with(R, &keys, Vec3::new(-0.1, 0.45, 1.0), &[(0.3 * t, 10.0), (0.6 * t, 5.0), (t, -8.0), (th + 0.15, 12.0), (self.end - 0.1, 0.0)], by);
        self.body(&[(0.5 * t, [-14.0, -4.0, 2.0]), (t, [20.0, -16.0, 4.0]), (th, [20.0, -16.0, 4.0]), (th + 0.16, [-8.0, -4.0, 2.0])],
            &[(0.5 * t, [-20.0, 6.0, 0.0]), (t, [4.0, -12.0, 2.0]), (th, [4.0, -12.0, 2.0]), (th + 0.18, [-14.0, 6.0, 0.0])]);
        self.turn_foot(L, 0.45 * t, 18.0, 0.0);
        self.crouch = track1(&[(0.0, 0.0), (0.4 * t, 0.03), (t, -0.01), (th, -0.01), (self.end, 0.0)]);
    }

    fn round_kick(&mut self, p: Vec3, step: f32) {
        let (t, th) = (self.hit, self.through);
        let by = Vec3::new(0.05, 0.0, step.max(-0.1));
        let z = by.z;
        // How high: 0 a leg kick, 1 a head kick.
        let high = ((p.y - 0.4) / 1.1).clamp(0.0, 1.0);
        let keys = [
            (0.62 * t, Vec3::new(-0.42, 0.45 + 0.35 * high, z + 0.02)),
            (0.84 * t, Vec3::new(-0.42, p.y * 0.9 + 0.05, z + 0.52)),
            (t, p + Vec3::new(-0.05, 0.0, -0.12)),
            (th, p + Vec3::new(0.32, -0.05, -0.24)),
            (th + 0.18, Vec3::new(-0.27, 0.45, z + 0.30)),
        ];
        self.kick_with(R, &keys, Vec3::new(-0.75, 0.35 + 0.4 * high, 0.9), &[(0.3 * t, 15.0), (0.7 * t, 38.0), (th, 42.0), (th + 0.2, 15.0), (self.end - 0.1, 0.0)], by);
        let lean = 9.0 + 42.0 * high;
        self.body(&[(0.45 * t, [-34.0, 0.0, 4.0]), (0.86 * t, [28.0, -6.0, lean * 0.9]), (t, [26.0, -25.0, lean * 1.1]), (th, [46.0, -25.0, lean * 1.1]), (th + 0.2, [9.0, 0.0, 14.0])],
            &[(0.5 * t, [-36.0, 5.0, 4.0]), (0.9 * t, [26.0, -4.0, lean]), (t, [42.0, -6.0, lean]), (th, [56.0, -6.0, lean]), (th + 0.22, [6.0, 5.0, 4.0])]);
        // The standing foot turns out on its ball.
        self.turn_foot(L, 0.38 * t, 78.0, 16.0);
        self.crouch = track1(&[(0.0, 0.0), (0.45 * t, 0.03), (t, -0.01), (th, 0.0), (self.end, 0.0)]);
        // The arm on that side swings back for balance.
        self.cover[R] = Track::new(&[(0.45 * t, [0.0; 3]), (t, [-0.16, -0.30, -0.22]), (th, [-0.16, -0.32, -0.24]), (self.end - 0.1, [0.0; 3])]);
    }

    fn side_kick(&mut self, p: Vec3, step: f32) {
        let (t, th) = (self.hit, self.through);
        // The rear foot skips up under the body.
        let by = Vec3::Z * (step.max(-0.1) + 0.30);
        let z = by.z;
        let high = ((p.y - 0.4) / 1.1).clamp(0.0, 1.0);
        let keys = [
            (0.62 * t, Vec3::new(-0.15, 0.62 + 0.15 * high, z + 0.39)),
            (t, p + Vec3::new(0.0, 0.0, -0.08)),
            (th, p + Vec3::new(0.0, 0.0, -0.08)),
            (th + 0.16, Vec3::new(-0.15, 0.58, z + 0.39)),
        ];
        self.kick_with(L, &keys, Vec3::new(-1.0, 0.35, 0.35), &[(0.3 * t, 5.0), (0.6 * t, -12.0), (th, -12.0), (self.end - 0.1, 0.0)], by);
        let lean = 15.0 + 30.0 * high;
        self.body(&[(0.55 * t, [-40.0, -10.0, 0.0]), (t, [-50.0, -lean, -4.0]), (th, [-50.0, -lean, -4.0]), (th + 0.2, [-55.0, -10.0, 0.0])],
            &[(0.55 * t, [-60.0, 0.0, 0.0]), (t, [-72.0, -lean * 1.2, 0.0]), (th, [-72.0, -lean * 1.2, 0.0]), (th + 0.2, [-50.0, 3.0, 0.0])]);
        self.turn_foot(R, 0.30 * t, -62.0, 8.0);
        self.crouch = track1(&[(0.0, 0.0), (0.5 * t, 0.04), (t, 0.0), (th, 0.0), (self.end, 0.0)]);
    }

    fn knee(&mut self, p: Vec3, step: f32) {
        let (t, th) = (self.hit, self.through);
        let by = Vec3::Z * step.max(-0.1);
        let z = by.z;
        // Thigh from the hip towards the point, shin folded under it.
        let hip = Vec3::new(-0.05, 0.93, z + 0.24);
        let thigh = (p - hip).normalize_or(Vec3::Z);
        let ankle = hip + thigh * 0.43 + (Vec3::NEG_Y * 0.9 - thigh * 0.45).normalize() * 0.41;
        let keys = [(0.55 * t, Vec3::new(-0.11, 0.36, z - 0.22)), (t, ankle), (th, ankle), (th + 0.16, Vec3::new(-0.10, 0.36, z + 0.02))];
        self.kick_with(R, &keys, Vec3::new(-0.05, 0.6, 1.0), &[(0.3 * t, 15.0), (t, 40.0), (th, 40.0), (self.end - 0.1, 0.0)], by);
        self.body(&[(0.5 * t, [-20.0, 2.0, 0.0]), (t, [18.0, -20.0, 3.0]), (th, [18.0, -20.0, 3.0]), (th + 0.18, [-10.0, 0.0, 0.0])],
            &[(0.5 * t, [-22.0, 10.0, 0.0]), (t, [6.0, -8.0, 0.0]), (th, [6.0, -8.0, 0.0]), (th + 0.2, [-14.0, 8.0, 0.0])]);
        // Both hands pull the head down onto it.
        for (k, s) in [(L, 1.0), (R, -1.0)] {
            self.cover[k] = Track::new(&[(0.25 * t, [0.0; 3]), (0.6 * t, [-0.02 * s, 0.10, 0.10]), (t, [0.05 * s, -0.22, 0.02]), (th, [0.05 * s, -0.22, 0.02]), (self.end - 0.1, [0.0; 3])]);
        }
        self.turn_foot(L, 0.45 * t, 14.0, 22.0);
        self.crouch = track1(&[(0.0, 0.0), (0.45 * t, 0.04), (t, -0.02), (th, -0.02), (self.end, 0.0)]);
    }

    // ------------------------------------------------------------ blades

    fn cut(&mut self, angle: f32, p: Vec3, step: f32) {
        let (t, th) = (self.hit, self.through);
        let (up, left) = angle.to_radians().sin_cos();
        let great = self.arms == Arms::Great;
        let two_hand = self.arms.is_two_handed();
        let edge = if up > 0.8 {
            -Vec3::new(left, up, 0.0)
        } else {
            Vec3::new(left, up.min(0.1), 0.0).normalize()
        };
        // The leg on the side the blade comes from steps through.
        let from_right = left > -0.35;
        let wants_left = if two_hand || !from_right { !from_right && two_hand } else { false };
        let by = Vec3::Z * step.max(-0.05);
        let flips = if two_hand { self.left_leads == from_right } else { from_right && self.left_leads != wants_left };
        if flips {
            self.pass(by, 0.30 * t, t - 0.01, 0.06);
        } else {
            self.shuffle(by);
        }
        let ends = if self.ends_left { 1.0 } else { 0.0 };
        let on = |k: f32| 0.5 + (ends - 0.5) * k;
        let starts = if self.left_leads { 1.0 } else { 0.0 };
        // Load the back leg, or stand on the front one while the rear passes.
        let first = if flips { 0.5 + (starts - 0.5) * 0.92 } else { 0.5 - (starts - 0.5) * 0.5 };
        self.weight = track1(&[(0.0, 0.5), (0.38 * t, first), (t, on(0.55)), (th, on(0.62)), (self.end, 0.5)]);
        // Sideways part turns the body, the downward part bends it.
        let big = match self.arms {
            Arms::Great => 1.15,
            Arms::Staff => 1.12,
            Arms::Spear => 1.10,
            Arms::Hatchet => 1.22,
            Arms::Dagger => 0.88,
            Arms::Dual => 1.02,
            _ => 1.0,
        };
        // One hand reaches further round than two on a grip.
        let (h, c) = (left * big, left * if two_hand { big } else { 1.30 * big });
        let down = -up;
        let chop_extra = if self.arms == Arms::Hatchet { 6.0 * down.max(0.0) } else { 0.0 };
        self.body(
            &[(0.45 * t, [-42.0 * h, -3.0 * down, 0.0]), (0.92 * t, [8.0 * h, 6.0 * down.max(0.0), 0.0]), (th, [30.0 * h, 9.0 * down.max(0.0), 0.0])],
            &[(0.52 * t, [-62.0 * c, -9.0 * down + 2.0 - chop_extra * 0.6, -5.0 * left]), (t, [14.0 * c, 13.0 * down.max(0.0) + 6.0 + chop_extra, 2.0 * left]), (th, [50.0 * c, 24.0 * down.max(0.0) + 6.0 + chop_extra, 5.0 * left])],
        );
        self.crouch = track1(&[(0.0, 0.0), (0.45 * t, 0.02 + 0.06 * up.max(0.0)), (t, 0.04 + 0.05 * down.max(0.0)), (th, 0.05 + 0.08 * down.max(0.0)), (self.end, 0.0)]);
        // The hands lead, the blade lags and overtakes them after the target.
        let (load, wind, near, late, on_by, past, far) = match self.arms {
            Arms::Great => (-96.0, -142.0, -44.0, -78.0, 50.0, 92.0, 0.47),
            Arms::Staff => (-88.0, -118.0 + 18.0 * up.abs(), -40.0, -68.0, 48.0, 84.0, 0.54),
            Arms::Spear => (-88.0, -118.0 + 18.0 * up.abs(), -40.0, -68.0, 48.0, 84.0, 0.54),
            Arms::Dagger => (-76.0, -118.0 + 12.0 * up.max(0.0), -36.0, -68.0, 46.0 - 10.0 * up.max(0.0), 86.0, 0.44 - 0.03 * up.max(0.0)),
            Arms::Hatchet => (-94.0 + 14.0 * up.max(0.0), -136.0 + 18.0 * up.max(0.0), -46.0, -90.0, 58.0 - 12.0 * up.max(0.0), 104.0, 0.61 - 0.03 * up.max(0.0)),
            Arms::Dual => (-92.0, -140.0 + 14.0 * up.max(0.0), -42.0, -84.0, 56.0 - 12.0 * up.max(0.0), 102.0, 0.56 - 0.04 * up.max(0.0)),
            _ => (-96.0, -148.0 + 16.0 * up.max(0.0), -45.0, -92.0, 60.0 - 14.0 * up.max(0.0), 112.0, 0.56 - 0.04 * up.max(0.0)),
        };
        let _ = great;
        let r0 = match self.arms {
            Arms::Staff | Arms::Spear => 0.43,
            Arms::Hatchet => 0.42,
            Arms::Dual => 0.35,
            _ => 0.30,
        };
        self.swing = Some(Swing {
            across: Vec3::new(left, up, 0.0),
            edge,
            hands: track1(&[(0.52 * t, load), (0.80 * t, near), (t, 2.0), (th, on_by)]),
            blade: track1(&[(0.52 * t, wind), (0.80 * t, late), (t, 0.0), (th, past)]),
            radius: track1(&[(0.52 * t, r0), (0.80 * t, far * 0.92), (t, far), (th, 0.40)]),
            on: Window::new(0.0, 0.52 * t, th, self.end - 0.04),
            line: None,
            point: Vec3::ZERO,
        });
        if self.arms == Arms::Dual {
            // Twin cross-slash: the off-hand blade mirrors or trails tightly
            // inside the opposite quadrant so both blades work in rhythm.
            let off_across = Vec3::new(-left * 0.40, up * 0.60 - 0.14 * (1.0 - up.abs()), 0.0).normalize_or(Vec3::NEG_X);
            let off_edge = if off_across.y > 0.8 { -off_across } else { Vec3::new(off_across.x, off_across.y.min(0.1), 0.0).normalize() };
            self.off_swing = Some(Swing {
                across: off_across,
                edge: off_edge,
                hands: track1(&[(0.48 * t, -38.0), (0.78 * t, -16.0), (t, 10.0), (th, 36.0)]),
                blade: track1(&[(0.48 * t, -68.0), (0.78 * t, -40.0), (t, 14.0), (th, 58.0)]),
                radius: track1(&[(0.48 * t, 0.42), (0.78 * t, 0.46), (t, 0.48), (th, 0.42)]),
                on: Window::new(0.0, 0.48 * t, th, self.end - 0.04),
                line: None,
                point: Vec3::ZERO,
            });
        }
        // Aim the height of the pivot at the target.
        let dy = match self.arms {
            Arms::Staff | Arms::Spear => (p.y - 1.25).clamp(-0.14, 0.14),
            Arms::Dual | Arms::Hatchet => (p.y - 1.25).max(-0.14),
            _ => p.y - 1.25,
        };
        self.head = Track::new(&[(0.0, [0.0, dy, p.x])]);
        if !two_hand && self.arms != Arms::Dual {
            // The free hand counterbalances.
            self.cover[L] = Track::new(&[(0.1 * t, [0.0; 3]), (0.5 * t, [-0.06, 0.06, 0.10]), (th, [0.14, -0.02, -0.14]), (self.end - 0.05, [0.0; 3])]);
        }
    }

    /// Once round to the left (`s` 1) or right on the front foot; the rear one
    /// goes round it in the air.
    fn spin(&mut self, s: f32, p: Vec3, step: f32) {
        let (t, th, end) = (self.hit, self.through, self.end);
        let two_hand = self.arms.is_two_handed();
        let (front, rear) = (self.lead(), 1 - self.lead());
        // A step ahead to turn on, then round.
        let by = Vec3::Z * (step + 0.10).max(0.0);
        let to = [0, 1].map(|k| moved(self.stands[k], by));
        self.steps[front].push(Step { up: 0.02, down: 0.24 * t, to: to[front], lift: 0.05, round: None });
        self.steps[rear].push(Step { up: 0.22 * t, down: t - 0.03, to: to[rear], lift: 0.09, round: Some((to[front].ball, 360.0 * s)) });
        self.travel = Track::new(&[(0.0, [0.0; 3]), (0.10 * t, [0.0; 3]), (0.30 * t, (by * 0.6).to_array()), (t, by.to_array())]);
        let on = |k: f32| 0.5 + if front == L { k } else { -k };
        self.weight = track1(&[(0.0, 0.5), (0.22 * t, on(0.30)), (0.40 * t, on(0.42)), (0.85 * t, on(0.40)), (th, on(0.10)), (end, 0.5)]);
        self.pivot[front] = Track::new(&[(0.24 * t, [0.0, 0.0]), (0.45 * t, [110.0 * s, 16.0]), (0.70 * t, [265.0 * s, 16.0]), (0.95 * t, [360.0 * s, 0.0])]);
        self.body(
            &[(0.18 * t, [-34.0 * s, 2.0, 0.0]), (0.45 * t, [110.0 * s, 4.0, 0.0]), (0.70 * t, [265.0 * s, 4.0, 0.0]), (0.95 * t, [368.0 * s, 4.0, 0.0]), (th, [370.0 * s, 5.0, 0.0])],
            &[(0.20 * t, [-58.0 * s, 4.0, 0.0]), (0.45 * t, [88.0 * s, 9.0, 0.0]), (0.70 * t, [240.0 * s, 9.0, 0.0]), (t, [374.0 * s, 8.0, 0.0]), (th, [398.0 * s, 8.0, 0.0])],
        );
        for track in [&mut self.hips, &mut self.chest] {
            if let Some(last) = track.0.last_mut() {
                last.1[0] += 360.0 * s;
            }
        }
        self.crouch = track1(&[(0.0, 0.0), (0.22 * t, 0.07), (0.6 * t, 0.05), (t, 0.09), (th, 0.10), (end, 0.0)]);
        // The blade stays behind the turning body and catches up at the end.
        let far = match self.arms {
            Arms::Great => 0.46,
            Arms::Staff | Arms::Spear => 0.49,
            Arms::Dagger => 0.42,
            _ if two_hand => 0.47,
            _ => 0.52,
        };
        let (r0, r1, h0) = match self.arms {
            Arms::Staff | Arms::Spear => (0.41, 0.43, -82.0),
            Arms::Hatchet => (0.40, 0.42, -78.0),
            _ => (0.36, 0.40, -88.0),
        };
        self.swing = Some(Swing {
            across: Vec3::X * s,
            edge: Vec3::X * s,
            hands: track1(&[(0.22 * t, h0), (0.45 * t, 48.0), (0.70 * t, 200.0), (0.88 * t, 312.0), (t, 362.0), (th, 408.0)]),
            blade: track1(&[(0.22 * t, -135.0), (0.45 * t, 0.0), (0.70 * t, 155.0), (0.88 * t, 280.0), (t, 360.0), (th, 442.0)]),
            radius: track1(&[(0.22 * t, r0), (0.45 * t, r1), (0.88 * t, far * 0.92), (t, far), (th, 0.40)]),
            on: Window::new(0.0, 0.22 * t, th, end - 0.04),
            line: None,
            point: Vec3::ZERO,
        });
        if self.arms == Arms::Dual {
            // Dual whirlwind: off-hand blade whips smoothly on the opposite beat.
            self.off_swing = Some(Swing {
                across: Vec3::X * s,
                edge: Vec3::X * s,
                hands: track1(&[(0.22 * t, -70.0), (0.45 * t, 68.0), (0.70 * t, 218.0), (0.88 * t, 330.0), (t, 378.0), (th, 420.0)]),
                blade: track1(&[(0.22 * t, -110.0), (0.45 * t, 25.0), (0.70 * t, 178.0), (0.88 * t, 300.0), (t, 382.0), (th, 456.0)]),
                radius: track1(&[(0.22 * t, 0.30), (0.45 * t, 0.36), (0.88 * t, 0.44), (t, 0.46), (th, 0.36)]),
                on: Window::new(0.0, 0.22 * t, th, end - 0.04),
                line: None,
                point: Vec3::ZERO,
            });
        }
        self.head = Track::new(&[(0.0, [0.0, p.y - 1.25, p.x])]);
    }

    /// Off both feet, the blade behind the head, and down with the landing.
    fn leap(&mut self, p: Vec3, step: f32) {
        let (t, th, end) = (self.hit, self.through, self.end);
        let two_hand = self.arms.is_two_handed();
        // `reach` counts 0.40 m of the jump.
        let by = Vec3::Z * (step + 0.40);
        let (front, rear) = (self.lead(), 1 - self.lead());
        let to = [0, 1].map(|k| moved(self.stands[k], by));
        self.steps[rear].push(Step { up: 0.40 * t, down: t + 0.03, to: to[rear], lift: 0.42, round: None });
        self.steps[front].push(Step { up: 0.46 * t, down: t - 0.05, to: to[front], lift: 0.36, round: None });
        self.travel = Track::new(&[(0.0, [0.0; 3]), (0.28 * t, [0.0; 3]), (0.46 * t, (by * 0.16).to_array()), (t - 0.05, by.to_array())]);
        let on = |k: f32| 0.5 + if front == L { k } else { -k };
        self.weight = track1(&[(0.0, 0.5), (0.30 * t, 0.5), (t, on(0.12)), (th, on(0.18)), (end, 0.5)]);
        self.body(
            &[(0.32 * t, [-14.0, 16.0, 0.0]), (0.70 * t, [-10.0, -10.0, 0.0]), (t, [4.0, 14.0, 0.0]), (th, [6.0, 20.0, 0.0])],
            &[(0.32 * t, [-20.0, 26.0, 0.0]), (0.72 * t, [-16.0, -14.0, 0.0]), (t, [8.0, 26.0, 0.0]), (th, [10.0, 40.0, 0.0])],
        );
        self.crouch = track1(&[(0.0, 0.0), (0.30 * t, 0.17), (0.46 * t, -0.03), (0.70 * t, -0.36), (t - 0.05, 0.0), (th, 0.17), (th + 0.12, 0.17), (end, 0.0)]);
        let far = match self.arms {
            Arms::Great => 0.47,
            Arms::Staff | Arms::Spear => 0.45,
            Arms::Dagger => 0.44,
            _ if two_hand => 0.47,
            _ => 0.54,
        };
        let (h_wind, b_wind, r_wind) = if matches!(self.arms, Arms::Hatchet | Arms::Dual) { (-76.0, -106.0, 0.37) } else { (-84.0, -120.0, 0.32) };
        let swing_leap = Swing {
            across: Vec3::NEG_Y,
            edge: Vec3::Y,
            hands: track1(&[(0.62 * t, h_wind), (0.85 * t, -50.0), (t, 2.0), (th, 44.0)]),
            blade: track1(&[(0.62 * t, b_wind), (0.85 * t, -86.0), (t, 0.0), (th, 62.0)]),
            radius: track1(&[(0.62 * t, r_wind), (0.85 * t, far * 0.92), (t, far), (th, 0.42)]),
            on: Window::new(0.08 * t, 0.60 * t, th + 0.08, end - 0.04),
            line: None,
            point: Vec3::ZERO,
        };
        if self.arms == Arms::Dual {
            // Double downward X-slash: both blades come down together from overhead.
            let off_leap = Swing {
                across: Vec3::new(-0.32, -0.947, 0.0).normalize(),
                edge: Vec3::new(0.32, 0.947, 0.0).normalize(),
                hands: track1(&[(0.62 * t, -66.0), (0.85 * t, -42.0), (t, 2.0), (th, 42.0)]),
                blade: track1(&[(0.62 * t, -94.0), (0.85 * t, -76.0), (t, 0.0), (th, 58.0)]),
                radius: track1(&[(0.62 * t, 0.42), (0.85 * t, far * 0.92), (t, far), (th, 0.42)]),
                on: swing_leap.on,
                line: None,
                point: Vec3::ZERO,
            };
            self.off_swing = Some(off_leap);
        }
        self.swing = Some(swing_leap);
        self.head = Track::new(&[(0.0, [0.0, p.y - 1.25, p.x])]);
    }

    fn thrust(&mut self, p: Vec3, step: f32) {
        let (t, th) = (self.hit, self.through);
        self.shuffle(Vec3::Z * step);
        let two_hand = self.arms.is_two_handed();
        let spear = self.arms == Arms::Spear;
        // With both hands on the grip the chest stays nearly square; a spear drives deeper.
        let c = if spear { [-22.0, 12.0, 14.0] } else if two_hand { [-16.0, 2.0, 2.0] } else if self.arms == Arms::Dual { [-28.0, 10.0, 12.0] } else { [-44.0, 34.0, 36.0] };
        let ends = if self.ends_left { 1.0 } else { 0.0 };
        let drive = if spear { 0.92 } else { 0.8 };
        self.weight = track1(&[(0.0, 0.5), (0.4 * t, 0.5 - (ends - 0.5) * 0.4), (t, 0.5 + (ends - 0.5) * drive), (th, 0.5 + (ends - 0.5) * drive), (self.end, 0.5)]);
        let lean = if spear { 18.0 } else { 14.0 };
        self.body(&[(0.42 * t, [-34.0, 2.0, 0.0]), (0.9 * t, [22.0, 6.0 + if spear { 2.0 } else { 0.0 }, 0.0]), (th, [24.0, 6.0 + if spear { 2.0 } else { 0.0 }, 0.0])],
            &[(0.48 * t, [c[0], 3.0, 0.0]), (t, [c[1], lean, 0.0]), (th, [c[2], lean, 0.0])]);
        self.crouch = track1(&[(0.0, 0.0), (0.45 * t, 0.03), (t, if spear { 0.12 } else { 0.09 }), (th, if spear { 0.12 } else { 0.09 }), (self.end, 0.0)]);
        let blade = self.arms.tip_reach();
        let z = step * 0.5;
        let start = if matches!(self.arms, Arms::Staff | Arms::Spear) {
            [-0.08, 1.12, z + 0.30]
        } else if two_hand {
            [-0.10, 1.12, z + 0.20]
        } else if self.arms == Arms::Dagger {
            [-0.18, 1.16, z + 0.12]
        } else {
            [-0.20, 1.12, z + 0.02]
        };
        let line = Track::new(&[
            (0.48 * t, start),
            (t, (p - Vec3::Z * (blade - 0.08)).to_array()),
            (th, (p - Vec3::Z * (blade - 0.08)).to_array()),
        ]);
        self.swing = Some(Swing {
            across: Vec3::X,
            edge: Vec3::NEG_Y,
            hands: Track::default(),
            blade: Track::default(),
            radius: Track::default(),
            on: Window::new(0.0, 0.48 * t, th, self.end - 0.04),
            line: Some(line),
            point: Vec3::Z,
        });
        if self.arms == Arms::Dual {
            // Twin forward stab: off-hand blade drives alongside the right blade.
            let off_line = Track::new(&[
                (0.46 * t, [0.20, 1.12, z + 0.08]),
                (t, (p + Vec3::new(0.11, -0.02, -(blade - 0.08))).to_array()),
                (th, (p + Vec3::new(0.11, -0.02, -(blade - 0.08))).to_array()),
            ]);
            self.off_swing = Some(Swing {
                across: Vec3::NEG_X,
                edge: Vec3::NEG_Y,
                hands: Track::default(),
                blade: Track::default(),
                radius: Track::default(),
                on: Window::new(0.0, 0.46 * t, th, self.end - 0.04),
                line: Some(off_line),
                point: Vec3::new(-0.08, 0.0, 1.0),
            });
        }
    }

    fn block(&mut self, p: Vec3) {
        let (t, th) = (self.hit, self.through);
        let (h, c) = self.base();
        self.body(&[(t, [h[0], -2.0, 0.0]), (th, [h[0], -3.0, 0.0])], &[(t, [c[0] * 0.6, 6.0, 0.0]), (th, [c[0] * 0.6, 2.0, 0.0])]);
        let back = if self.left_leads { 0.38 } else { 0.62 };
        self.weight = track1(&[(0.0, 0.5), (t, back), (th, back), (self.end, 0.5)]);
        self.crouch = track1(&[(0.0, 0.0), (t, 0.05), (th, 0.06), (self.end, 0.0)]);
        if self.arms == Arms::Fists {
            let up = (p.y - 1.42).clamp(-0.35, 0.12);
            for (k, s) in [(L, 1.0), (R, -1.0)] {
                let ahead = if k == L { -0.10 } else { 0.02 };
                self.cover[k] = Track::new(&[(0.0, [0.0; 3]), (t, [-0.02 * s, 0.05 + up, ahead]), (th, [-0.02 * s, 0.03 + up, ahead - 0.03]), (self.end, [0.0; 3])]);
            }
            return;
        }
        // The weapon across; dual blades cross in an X, staff braces horizontally,
        // spear angles its shaft, dagger takes a tight parry, hatchet lifts its haft.
        let (hold, point) = match self.arms {
            Arms::Dual => (Vec3::new(-0.18, p.y - 0.06, 0.40), Vec3::new(0.72, 0.65, 0.24)),
            Arms::Staff => (Vec3::new(-0.16, p.y - 0.04, 0.40), Vec3::new(0.96, 0.14, 0.22)),
            Arms::Spear => (Vec3::new(-0.18, p.y - 0.04, 0.40), Vec3::new(0.86, 0.44, 0.26)),
            Arms::Dagger => (Vec3::new(-0.16, p.y - 0.02, 0.36), Vec3::new(0.68, 0.70, 0.22)),
            Arms::Hatchet => (Vec3::new(-0.20, p.y - 0.04, 0.38), Vec3::new(0.64, 0.74, 0.20)),
            _ => (Vec3::new(-0.24, p.y - 0.03, 0.42), Vec3::new(0.90, 0.40, 0.16)),
        };
        self.swing = Some(Swing {
            across: Vec3::X,
            edge: Vec3::NEG_Y,
            hands: Track::default(),
            blade: Track::default(),
            radius: Track::default(),
            on: Window::new(0.0, t, th, self.end - 0.02),
            line: Some(Track::new(&[(t, hold.to_array()), (0.5 * (t + th), (hold - Vec3::Z * 0.05).to_array()), (th, hold.to_array())])),
            point,
        });
        if self.arms == Arms::Dual {
            let off_hold = Vec3::new(0.18, p.y - 0.06, 0.44);
            self.off_swing = Some(Swing {
                across: Vec3::NEG_X,
                edge: Vec3::NEG_Y,
                hands: Track::default(),
                blade: Track::default(),
                radius: Track::default(),
                on: Window::new(0.0, t, th, self.end - 0.02),
                line: Some(Track::new(&[(t, off_hold.to_array()), (0.5 * (t + th), (off_hold - Vec3::Z * 0.05).to_array()), (th, off_hold.to_array())])),
                point: Vec3::new(-0.72, 0.65, 0.24),
            });
        }
    }

    // ------------------------------------------------------------ getting away

    fn slip(&mut self, s: f32) {
        let (t, th) = (self.hit, self.through);
        let (h, c) = self.base();
        self.weight = track1(&[(0.0, 0.5), (t, 0.5 + 0.26 * s), (th, 0.5 + 0.26 * s), (self.end, 0.5)]);
        self.body(&[(t, [h[0] - 14.0 * s, 6.0, 5.0 * s]), (th, [h[0] - 14.0 * s, 6.0, 5.0 * s])],
            &[(t, [c[0] - 26.0 * s, 17.0, 21.0 * s]), (th, [c[0] - 28.0 * s, 17.0, 21.0 * s])]);
        self.crouch = track1(&[(0.0, 0.0), (t, 0.08), (th, 0.08), (self.end, 0.0)]);
    }

    fn duck(&mut self) {
        let (t, th) = (self.hit, self.through);
        let (h, c) = self.base();
        self.body(&[(t, [h[0], 14.0, 0.0]), (th, [h[0], 14.0, 0.0])], &[(t, [c[0], 38.0, 0.0]), (th, [c[0], 36.0, 0.0])]);
        self.crouch = track1(&[(0.0, 0.0), (t, 0.30), (th, 0.31), (self.end, 0.0)]);
    }

    fn dodge(&mut self, by: Vec3) {
        let (t, th, end) = (self.hit, self.through, self.end);
        // The foot on the side it goes to leaves first.
        let first = (0..2).max_by(|a, b| self.stands[*a].ball.dot(by).total_cmp(&self.stands[*b].ball.dot(by))).unwrap_or(L);
        let lift = 0.03 + 0.05 * by.length();
        self.steps[first].push(Step { up: 0.02, down: t + 0.02, to: moved(self.stands[first], by), lift, round: None });
        self.steps[1 - first].push(Step { up: 0.55 * t, down: 0.5 * (th + end), to: moved(self.stands[1 - first], by), lift, round: None });
        self.travel = Track::new(&[(0.0, [0.0; 3]), (0.5 * (th + end), by.to_array())]);
        let to = if first == L { 0.80 } else { 0.20 };
        self.weight = track1(&[(0.0, 0.5), (0.4 * t, 1.0 - to), (th, to), (end, 0.5)]);
        let (h, c) = self.base();
        let d = by.normalize_or_zero();
        self.body(&[(t, [h[0], 6.0 + 4.0 * d.z, 3.0 * d.x]), (th, [h[0], 5.0, -2.0 * d.x])],
            &[(t, [c[0], 14.0 - 6.0 * d.z, 9.0 * d.x]), (th, [c[0], 11.0, -4.0 * d.x])]);
        self.crouch = track1(&[(0.0, 0.0), (0.4 * t, 0.07), (t, 0.05), (th, 0.08), (end, 0.0)]);
    }

    fn hurt(&mut self, way: Vec3, height: f32, power: f32) {
        let (t, th, end) = (self.hit, self.through, self.end);
        let way = way.normalize_or(Vec3::NEG_Z);
        let p = power.clamp(0.0, 1.0);
        let (h, c) = self.base();
        // Continuous height bands:
        //   high -> head/jaw snapback & wide guard break
        //   mid  -> gut/ribs jackknife fold & inward arm clutch
        //   low  -> leg/knee buckle with deep hip drop & defensive hunch
        let high = ((height - 1.20) / 0.38).clamp(0.0, 1.0);
        let low = ((1.10 - height) / 0.45).clamp(0.0, 1.0);
        let mid = (1.0 - high - low).max(0.0);
        let a = 14.0 + 36.0 * p;
        // High blows whip the chest back along `way.z`; gut and low blows fold
        // the torso forward regardless of side.
        let fold = way.z * a * (1.08 * high) + a * (0.95 * mid + 0.58 * low) * way.z.abs().max(0.35);
        let twist = way.x * a * (0.95 - 0.25 * low);
        let side_lean = way.x * a * (0.90 * high + 0.65 * mid + 0.45 * low);
        // Stronger hip recoil, drop and twist (especially on low/heavy hits).
        let hip_twist = twist * (0.45 + 0.20 * low);
        let hip_pitch = fold * 0.32 + 8.0 * p * low;
        let hip_side = way.x * a * (0.28 + 0.15 * low);
        let rebound_t = th + 0.42 * (end - th);
        self.body(
            &[
                (t * 1.35, [h[0] + hip_twist, hip_pitch, hip_side]),
                (th * 1.30, [h[0] + hip_twist * 0.80, hip_pitch * 0.85, hip_side * 0.78]),
                (rebound_t, [h[0] + hip_twist * 0.15, hip_pitch.abs() * 0.18, 0.0]),
            ],
            &[
                (t, [c[0] + twist, fold, side_lean]),
                (th, [c[0] + twist * 0.92, fold * 0.96, side_lean * 0.92]),
                (rebound_t, [c[0] + twist * 0.12, fold.abs() * 0.28 + 4.0 * p, 0.0]),
            ],
        );
        // Head whips sharply ahead of the chest on high hits and snaps with
        // impact direction on body hits too.
        let head_amp = 0.45 + 1.15 * high;
        self.head = Track::new(&[
            (0.0, [0.0; 3]),
            (t * 0.74, [way.x * a * 1.05 * head_amp, way.z * a * 1.45 * head_amp, 1.0]),
            (th * 1.05, [way.x * a * 0.62 * head_amp, way.z * a * 0.52 * head_amp, 1.0]),
            (rebound_t, [way.x * a * 0.12, way.z * a * -0.10, 0.5]),
            (end - 0.05, [0.0; 3]),
        ]);
        // Deep hip drop on heavy blows and low leg hits.
        let drop_peak = 0.03 + 0.07 * p + 0.06 * p * low;
        let drop_hold = 0.06 + 0.11 * p + 0.09 * p * low;
        self.crouch = track1(&[(0.0, 0.0), (t, drop_peak), (th + 0.05, drop_hold), (rebound_t, drop_hold * 0.42), (end, 0.0)]);
        // Guard break / arm flail: high hits blow the hands wide and back,
        // gut/low hits draw them down & inward while keeping weapons clear of
        // the body.
        let armed = self.arms != Arms::Fists;
        let two_hand = self.arms.is_two_handed();
        let flail = if two_hand { 0.72 } else if armed { 0.85 } else { 1.15 };
        for (k, s) in [(L, 1.0), (R, -1.0)] {
            let spread = (0.14 * high + 0.09 * low - 0.04 * mid) * s * p * flail;
            let vert = (0.09 * high - 0.14 * mid - 0.16 * low) * p * flail;
            let depth = if two_hand {
                (0.10 * high + 0.02 * (mid + low)) * p * flail
            } else {
                (0.11 * high - 0.12 * mid - 0.06 * low) * p * flail
            };
            let out = [spread, vert, depth];
            self.cover[k] = Track::new(&[
                (0.0, [0.0; 3]),
                (t + 0.025, out),
                (th + 0.06, [out[0] * 1.32, out[1] * 1.45, out[2] * 1.15]),
                (rebound_t, [out[0] * 0.35, out[1] * 0.40, out[2] * 0.25]),
                (end - 0.04, [0.0; 3]),
            ]);
        }
        // Hard blows cost substantial ground: feet catch the staggered body.
        let by = way * (0.68 * ((p - 0.15) / 0.85).max(0.0));
        if by.length() > 0.05 {
            let first = (0..2).max_by(|a, b| self.stands[*a].ball.dot(by).total_cmp(&self.stands[*b].ball.dot(by))).unwrap_or(L);
            let mid_t = 0.055 + 0.5 * (end - 0.055) * 0.60;
            let lift = 0.04 + 0.04 * p;
            self.steps[first].push(Step { up: 0.045, down: mid_t, to: moved(self.stands[first], by), lift, round: None });
            self.steps[1 - first].push(Step { up: mid_t - 0.01, down: end - 0.05, to: moved(self.stands[1 - first], by), lift, round: None });
            self.travel = Track::new(&[(0.0, [0.0; 3]), (mid_t, (by * 0.72).to_array()), (end, by.to_array())]);
            let to = if first == L { 0.74 } else { 0.26 };
            self.weight = track1(&[(0.0, 0.5), (0.045, 0.5), (0.095, 1.0 - to), (mid_t, to), (end, 0.5)]);
        }
    }

    /// Start with the feet where they are.
    fn settle_into(&mut self, feet: Option<[Stand; 2]>) {
        let Some(feet) = feet else { return };
        for k in 0..2 {
            let plan = self.stands[k];
            let off = (feet[k].ball - plan.ball).length();
            if off < 0.03 && (feet[k].yaw - plan.yaw).abs() < 12.0 {
                continue;
            }
            self.stands[k] = feet[k];
            let lift = 0.015 + 0.10 * off.min(0.5);
            let first = self.steps[k].first().map_or(self.end, |s| s.up);
            // The blow's own step can carry it, else a quick one before it.
            let up = if k == self.lead() { 0.01 } else { 0.06 };
            let need = 0.09 + 0.20 * off.min(0.5);
            if first - 0.005 >= up + need {
                let down = (0.55 * self.hit + up).max(up + need).min(first - 0.005);
                self.steps[k].insert(0, Step { up, down, to: plan, lift, round: None });
            }
        }
    }

    // ------------------------------------------------------------ playing

    /// Foot `k` on the floor at `t`: ball, turn, raised heel, and is it down.
    fn foot(&self, k: usize, t: f32) -> (Vec3, f32, f32, bool) {
        let mut at = self.stands[k];
        // The turn on the ball belongs to the blow; a later step ends it.
        let mut turning = 1.0;
        let pivot = |t: f32| self.pivot[k].at(t);
        for s in &self.steps[k] {
            let after = if s.down <= self.hit { turning } else { 0.0 };
            if t >= s.down {
                (at, turning) = (s.to, after);
            } else if t > s.up {
                let e = smooth((t - s.up) / (s.down - s.up));
                let ([y0, h0], [y1, h1]) = (pivot(s.up), pivot(s.down));
                let arc = (std::f32::consts::PI * e).sin();
                let mut ball = at.ball.lerp(s.to.ball, e) + Vec3::Y * (s.lift * arc);
                let mut round = 0.0;
                if let Some((about, turn)) = s.round {
                    round = turn * e;
                    // Drawn in on the way round, like a skater's.
                    let ground = at.ball.lerp(s.to.ball, smooth(2.0 * e)).with_y(ball.y) - about;
                    ball = about + yaw(round) * (ground.with_y(0.0) * (1.0 - 0.45 * arc)).with_y(ground.y);
                }
                let (y0, y1) = (at.yaw + y0 * turning, s.to.yaw + y1 * after);
                let heel = h0 * turning * (1.0 - e) + h1 * after * e + 22.0 * arc * (1.0 - 0.6 * e) * (s.lift / 0.06).min(1.0)
                    // High in the air the toes hang.
                    + 26.0 * arc * smooth((s.lift - 0.15) / 0.15);
                return (ball, y0 + (y1 - y0) * e + round, heel, false);
            }
        }
        let [turn, heel] = pivot(t);
        (at.ball, at.yaw + turn * turning, heel * turning, true)
    }

    /// The pose `t` seconds in; `alive` seconds of standing add breathing.
    pub fn at(&self, t: f32, alive: f32, sk: &Skeleton, rig: &Rig, out: &mut Frame) {
        let n = |name: &str| sk.find(&[name]).expect("own skeleton");
        out.rot.clear();
        out.rot.resize(sk.len(), Quat::IDENTITY);
        out.place = self.travel.vec(t);
        let mut feet = [self.foot(L, t), self.foot(R, t)];
        let give = self.give.at(t);
        let mut push = [0.0; GIVES];
        // ---- hips between the feet
        let still = 1.0 - smooth((self.end - t).abs().min(t) / 0.15).min(if self.end > 0.0 { 1.0 } else { 0.0 });
        let bob = (alive * std::f32::consts::TAU * 1.15).sin() * still;
        let w = self.weight.at(t)[0] + 0.03 * (alive * 3.1).sin() * still;
        let mid = feet[R].0.lerp(feet[L].0, w);
        let [turn, ahead, left] = self.hips.at(t);
        let mut root = Vec3::new(mid.x, HIPS - self.crouch.at(t)[0] - 0.006 * (1.0 + bob), mid.z - 0.055);
        let aiming = if self.end > 0.0 { self.aiming(t) } else { 0.0 };
        let aim = self.aim * aiming;
        root += self.lunge * aiming + third(&give, G_ROOT);
        if let Some(b) = &self.begin {
            root += b.off * (1.0 - smooth(t / (0.5 * self.hit)));
        }
        let mut hips = Quat::from_scaled_axis(third(&give, G_HIPS)) * posture(turn, ahead, left);
        let left_over = self.carry.as_ref().map(|c| (c, 1.0 - smooth(t / (0.52 * self.hit)))).filter(|c| c.1 > 0.0);
        if let Some((c, share)) = left_over {
            root += c.root * share;
            hips = Quat::IDENTITY.slerp(c.hips, share) * hips;
        }
        // A foot turns on its ball before the hip would be wrung.
        for foot in &mut feet {
            let off = (foot.1 - turn + 180.0).rem_euclid(360.0) - 180.0;
            foot.1 = turn + soft_limit(off.to_radians(), 0.60, 0.25).to_degrees();
        }
        // ---- feet: the ball stays, ankle and heel turn over it
        let kick_on = self.kick.as_ref().map_or(0.0, |(_, r, _)| r.on.at(t, smooth));
        let mut ankles = [Vec3::ZERO; 2];
        let mut turns = [Quat::IDENTITY; 2];
        for k in 0..2 {
            let (ball, yaw_, heel, _) = feet[k];
            turns[k] = yaw(yaw_) * Quat::from_rotation_x(heel.to_radians());
            ankles[k] = ball - turns[k] * BALL;
        }
        let leg_off = |k: usize| sk.offsets[rig.legs[k].hip];
        // A standing leg never stretches: first its heel comes up, then the
        // hips come down to it.
        let mut drop: f32 = 0.0;
        for k in 0..2 {
            let held = 1.0 - self.kick.as_ref().map_or(0.0, |(kk, ..)| if *kk == k { kick_on } else { 0.0 });
            if held <= 0.0 {
                continue;
            }
            let hip = root + hips * leg_off(k);
            let reach = 0.985 * LEG;
            let (ball, yaw_, heel, _) = feet[k];
            let foot = |up: f32| {
                let q = yaw(yaw_) * Quat::from_rotation_x((heel + up).to_radians());
                (ball - q * BALL, q)
            };
            let most = (58.0 - heel).max(0.0);
            if (foot(0.0).0 - hip).length() > reach {
                let (mut a, mut b) = (0.0, most);
                for _ in 0..14 {
                    let m = 0.5 * (a + b);
                    if (foot(m).0 - hip).length() > reach { a = m } else { b = m }
                }
                (ankles[k], turns[k]) = foot(b);
                feet[k].2 = heel + b;
            }
            let d = ankles[k] - hip;
            let flat = (d.x * d.x + d.z * d.z).min(reach * reach - 0.04);
            drop = drop.max(held * (-(reach * reach - flat).sqrt() - d.y));
        }
        root.y -= drop.min(0.30);
        // And should that not be enough, they go to the foot.
        for _ in 0..3 {
            for k in 0..2 {
                if self.kick.as_ref().is_some_and(|(kk, ..)| *kk == k) && kick_on > 0.0 {
                    continue;
                }
                let d = ankles[k] - (root + hips * leg_off(k));
                root += d.normalize_or_zero() * (d.length() - 0.99 * LEG).max(0.0);
            }
        }
        // ---- spine from hips to chest, head on the target
        let [turn, ahead, left] = self.chest.at(t);
        let chest = posture(turn, ahead - 1.0 * bob, left);
        out.rot[0] = hips;
        let mut was = hips;
        for (name, k) in [("Spine1", 0.33), ("Spine2", 0.67), ("Chest", 1.0)] {
            let now = hips.slerp(chest, k);
            out.rot[n(name)] = was.inverse() * now;
            was = now;
        }
        let nod = if matches!(self.blow, Blow::Hurt { .. }) { self.head.at(t) } else { [0.0; 3] };
        // The eyes stay on it, as far as the neck goes.
        let look = {
            let want = posture(0.0 + nod[0], 4.0 - nod[1] * -1.0, nod[0] * 0.6);
            let local = chest.inverse() * want;
            let (axis, angle) = (if local.w < 0.0 { -local } else { local }).to_axis_angle();
            // Nobody looks behind them: the head lets go and finds it again.
            Quat::from_axis_angle(axis, soft(angle, 1.15) * smooth((std::f32::consts::PI - angle) / 1.1))
        };
        for (name, k) in [("Neck1", 0.3), ("Neck2", 0.3), ("Head", 0.4)] {
            out.rot[n(name)] = Quat::IDENTITY.slerp(look, k);
        }
        out.root = root;
        // ---- hands
        let mut g = std::mem::take(&mut out.globals);
        sk.fk(root, &out.rot, &mut g);
        let ci = n("Chest");
        let (cp, cq) = (g.pos[ci], g.rot[ci]);
        let trunk = Trunk::of(sk, rig, &g);
        let rest = guard_hands(self.arms);
        let mut hand = [0, 1].map(|k| cp + cq * (rest[k] + self.cover[k].vec(t) + Vec3::Y * 0.004 * bob));
        let mut bend = [0, 1].map(|k| {
            let s = if k == L { 1.0 } else { -1.0 };
            cq * if self.arms == Arms::Fists { Vec3::new(0.25 * s, -1.0, -0.25) } else { Vec3::new(0.6 * s, -1.0, -0.35) }
        });
        let mut palm = [cq * Vec3::new(-1.0, 0.1, -0.35), cq * Vec3::new(1.0, 0.1, -0.35)];
        if matches!(self.arms, Arms::Blade | Arms::Dagger | Arms::Hatchet) {
            // The free hand hangs easy, palm in and down.
            palm[L] = cq * Vec3::new(-0.7, -0.7, -0.1);
        }
        for k in 0..2 {
            let r = &self.hands[k];
            let on = r.on.at(t, if r.path.0.len() > 1 { smooth } else { whip });
            if on > 0.0 {
                hand[k] = hand[k].lerp(r.path.vec(t) + aim, on);
                bend[k] = bend[k].normalize().lerp(r.bend.normalize(), on);
                palm[k] = palm[k].normalize().lerp(r.palm.normalize(), on);
            }
        }
        // ---- blade(s)
        let eval_swing = |s: &Swing, h: &mut Vec3, dir: &mut Vec3, back: &mut Vec3, side: f32| {
            let on = s.on.at(t, smooth);
            if on <= 0.0 {
                return;
            }
            let (to, d, b) = if let Some(line) = &s.line {
                (line.vec(t), s.point.normalize(), Vec3::Y)
            } else {
                let [_, dy, dx] = self.head.at(t);
                let dy = if side > 0.0 { dy.max(-0.08) } else { dy };
                let around = |deg: f32| {
                    let (s_, c_) = deg.to_radians().sin_cos();
                    Vec3::Z * c_ + s.across * s_
                };
                let pivot = cp + Vec3::new(side + dx * 0.5, 0.13 + dy * 0.6, 0.02);
                let a = s.blade.at(t)[0];
                let turn = Quat::from_axis_angle(Vec3::Z.cross(s.across).normalize(), a.to_radians());
                (pivot + around(s.hands.at(t)[0]) * s.radius.at(t)[0], around(a), turn * -s.edge)
            };
            *h = h.lerp(to + aim, on);
            // The whole blade turns the short way, judged from the
            // guard, so that it never changes its mind half way.
            let turn = |d: Vec3, b: Vec3| basis(b.cross(d).normalize_or(d.any_orthonormal_vector()), d);
            let near = |q: Quat, r: Quat| if q.dot(r) < 0.0 { -q } else { q };
            let (from, to) = (turn(*dir, *back), turn(d, b));
            let key = if t < s.on.on { 0 } else { self.chest.0.len() - 1 };
            let [ty, ta, tl] = self.chest.0[key].1;
            let guard = posture(ty, ta, tl) * cq.inverse() * from;
            let from = near(from, guard);
            let (a, b) = (from, near(to, guard));
            // `slerp` itself would take the other way round.
            let q = if a.dot(b) >= 0.0 { a.slerp(b, on) } else { a.slerp((a + b).normalize(), (2.0 * on).min(1.0)).slerp(b, (2.0 * on - 1.0).max(0.0)) };
            (*dir, *back) = (q * Vec3::Z, q * Vec3::Y);
        };
        let mut blade = None;
        let mut off_blade = None;
        let two_hand = self.arms.is_two_handed();
        // Out of another move the blade comes from where that one left it.
        let begun = self.begin.and_then(|b| b.blade).filter(|_| self.swing.as_ref().is_some_and(|s| t < s.on.on));
        if let Some((h, ..)) = begun {
            hand[R] = cp + cq * h;
        }
        let begun_off = self.begin.and_then(|b| b.off_blade).filter(|_| self.off_swing.as_ref().is_some_and(|s| t < s.on.on));
        if let Some((h, ..)) = begun_off {
            hand[L] = cp + cq * h;
        }
        if self.arms != Arms::Fists {
            let ready = cq * match self.arms {
                Arms::Great => Vec3::new(0.10, 0.62, 0.78),
                Arms::Staff => Vec3::new(-0.36, 0.48, 0.80),
                Arms::Spear => Vec3::new(-0.38, 0.34, 0.86),
                Arms::Dual => Vec3::new(0.22, 0.64, 0.74),
                Arms::Dagger => Vec3::new(0.16, 0.50, 0.85),
                Arms::Hatchet => Vec3::new(0.18, 0.76, 0.62),
                _ => Vec3::new(0.22, 0.66, 0.72),
            }.normalize();
            let mut dir = ready;
            // The back of the blade: away from where it goes.
            let mut back = cq * Vec3::new(0.0, 0.75, -0.66);
            if let Some((_, d, b)) = begun {
                (dir, back) = (cq * d, cq * b);
            }
            if let Some(s) = &self.swing {
                let side = if two_hand { -0.02 } else { -0.10 };
                eval_swing(s, &mut hand[R], &mut dir, &mut back, side);
            }
            let back = (back - dir * back.dot(dir)).normalize_or(dir.any_orthonormal_vector());
            blade = Some((dir, back));
            if self.arms == Arms::Dual {
                let mut odir = cq * Vec3::new(-0.22, 0.60, 0.77).normalize();
                let mut oback = cq * Vec3::new(0.0, 0.75, -0.66);
                if let Some((_, d, b)) = begun_off {
                    (odir, oback) = (cq * d, cq * b);
                }
                if let Some(s) = &self.off_swing {
                    eval_swing(s, &mut hand[L], &mut odir, &mut oback, 0.10);
                }
                let oback = (oback - odir * oback.dot(odir)).normalize_or(odir.any_orthonormal_vector());
                off_blade = Some((odir, oback));
            }
        }
        // ---- arms
        let spacing = self.arms.grip_spacing();
        for k in [R, L] {
            let s = if k == L { 1.0 } else { -1.0 };
            let side = if k == L { "Left" } else { "Right" };
            let [sh, ar, fo, ha, _] = ["Shoulder", "Arm", "ForeArm", "Hand", "HandEnd"].map(|j| n(&format!("{side}{j}")));
            if k == L && two_hand {
                if let Some((dir, _)) = blade {
                    hand[L] = g.pos[n("RightHand")] - dir * spacing;
                }
            }
            let own_blade = if k == R { blade } else if self.arms == Arms::Dual { off_blade } else { None };
            let grips = if k == L && two_hand { blade } else { own_blade };
            let second = k == L && two_hand;
            if grips.is_some() && !second {
                // Hands stay in front of the shoulders, over the head too, and
                // two hands not far to either side.
                let (at, turn) = (g.pos[ar], cq.inverse());
                let mut to = turn * (hand[k] - at);
                let over = smooth((to.y - 0.12) / 0.2);
                let low = match self.arms {
                    Arms::Staff | Arms::Spear => 0.34,
                    Arms::Great => 0.28,
                    _ => 0.20,
                };
                let least = low * (1.0 - over) + 0.12 * over;
                // Eased, so that the path has no corner in it.
                let e = 0.08;
                to.z = least + e * (((to.z - least) / e).exp() + 1.0).ln();
                hand[k] = at + cq * to;
            }
            // Not into the fighter's own body.
            hand[k] = trunk.clear(hand[k], if second { 0.05 } else if grips.is_some() { 0.10 } else { 0.07 });
            // The shoulder blade goes along with a long reach.
            let from = g.pos[ar];
            let to = hand[k] - from;
            let long = smooth((to.length() / ARM - 0.75) / 0.3);
            let along = cq.inverse() * to.normalize_or(Vec3::Z);
            let reach = Quat::from_axis_angle(Vec3::Y, -s * (0.32 * along.z.max(-0.4) - 0.12 * (along.x * s)) * long)
                * Quat::from_axis_angle(Vec3::Z, s * 0.30 * along.y.max(0.0) * (0.3 + 0.7 * long));
            out.rot[sh] = reach;
            sk.fk(root, &out.rot, &mut g);
            let (upper, fore) = (sk.offsets[fo].length(), sk.offsets[ha].length());
            let lands = smooth((t - 0.70 * self.hit) / (0.2 * self.hit).max(0.01)) * (1.0 - smooth((t - self.through) / 0.10));
            let strikes = if grips.is_some() {
                if k == L && self.arms == Arms::Dual { self.off_swing.is_some() } else { self.swing.is_some() }
            } else {
                self.hands[k].path.0.len() > 0
            };
            let ask = Ask {
                from: g.pos[ar],
                base: g.rot[sh],
                hand: hand[k],
                hold: grips.map_or(Hold::Palm(palm[k]), |(dir, back)| Hold::Grip { dir, back }),
                ease: bend[k].normalize(),
                trunk,
                true_: if strikes { lands } else { 0.15 },
                other: (k == R && two_hand).then(|| (g.pos[n("LeftArm")], spacing)),
                check_blade: grips.is_some() && !second,
            };
            out.asks[k] = Some(ask);
            let [way, roll] = self.ways[k].as_ref().map_or([0.0; 2], |w| w.at(t));
            let arm = limbs::arm(&ask, (upper, fore), s, way, roll);
            for (j, q) in [ar, fo, ha].into_iter().zip(arm.turns) {
                out.rot[j] = q;
            }
            if let Some((c, share)) = left_over {
                for (j, q) in [sh, ar, fo, ha].into_iter().zip(c.arms[k]) {
                    out.rot[j] = out.rot[j].slerp(q, share);
                }
            }
            sk.fk(root, &out.rot, &mut g);
            if k == R && blade.is_some() {
                blade = Some((arm.dir, arm.back));
                if let Some((c, share)) = left_over {
                    // It sits in the hand as it lies there now.
                    let q = basis(arm.back.cross(arm.dir), arm.dir);
                    let hand = ask.base * arm.turns.into_iter().fold(Quat::IDENTITY, |a, b| a * b);
                    let q = g.rot[ha] * (hand.inverse() * q).slerp(c.blade, share);
                    blade = Some((q * Vec3::Z, q * Vec3::Y));
                }
            } else if k == L && off_blade.is_some() {
                off_blade = Some((arm.dir, arm.back));
                if let Some((c, share)) = left_over
                    && let Some(ob) = c.off_blade
                {
                    let q = basis(arm.back.cross(arm.dir), arm.dir);
                    let hand = ask.base * arm.turns.into_iter().fold(Quat::IDENTITY, |a, b| a * b);
                    let q = g.rot[ha] * (hand.inverse() * q).slerp(ob, share);
                    off_blade = Some((q * Vec3::Z, q * Vec3::Y));
                }
            }
        }
        out.blade = blade.map(|(dir, back)| {
            let q = Quat::from_mat3(&Mat3::from_cols(back.cross(dir), back, dir));
            (g.pos[n("RightHand")] + g.rot[n("RightHand")] * GRIP, q)
        });
        out.off_blade = off_blade.map(|(dir, back)| {
            let q = Quat::from_mat3(&Mat3::from_cols(back.cross(dir), back, dir));
            (g.pos[n("LeftHand")] + g.rot[n("LeftHand")] * LEFT_GRIP, q)
        });
        // ---- legs
        out.leg_ask = None;
        for (k, leg) in rig.legs.iter().enumerate() {
            let s = if k == L { 1.0 } else { -1.0 };
            let (mut ankle, mut foot) = (ankles[k], turns[k]);
            // Knees over the toes, a little out.
            let toes = foot * Vec3::Z;
            let ahead = hips * Vec3::Z;
            let mut pole = Vec3::new(toes.x, 0.0, toes.z).normalize_or(Vec3::Z) * 0.7 + Vec3::new(ahead.x, 0.0, ahead.z) * 0.5 + hips * Vec3::X * 0.10 * s;
            let mut free = None;
            if let Some((kk, r, point)) = &self.kick
                && *kk == k
                && kick_on > 0.0
            {
                let e = kick_on;
                ankle = ankle.lerp(r.path.vec(t) + aim, e) + third(&give, G_FOOT) * smooth(e * 2.0);
                let ask = LegAsk { hip: g.pos[leg.hip], base: hips, ankle, ease: pole.normalize().lerp(r.bend.normalize(), e) };
                out.leg_ask = Some(ask);
                if let Some(way) = &self.knee_way {
                    pole = pole.normalize().lerp(limbs::knee_way(&ask, way.at(t)[0]), smooth(e * 4.0));
                }
                free = Some((e, point.at(t)[0]));
            }
            let (u, f) = two_bones(ankle - g.pos[leg.hip], pole, sk.offsets[leg.knee].length(), sk.offsets[leg.ankle].length(), 0.995);
            let knee = (u - f).normalize_or(pole.normalize_or(Vec3::Z));
            let front = |along: Vec3| {
                let p = if (u - f).length() > 0.05 { knee } else { pole };
                (p - along * p.dot(along)).normalize_or(Vec3::Z)
            };
            let up = |along: Vec3| {
                let (y, z) = (-along, front(along));
                Quat::from_mat3(&Mat3::from_cols(y.cross(z), y, z))
            };
            let (qt, qs) = (up(u), up(f));
            if let Some((e, point)) = free {
                foot = foot.slerp(qs * Quat::from_rotation_x(point.to_radians()), e);
            }
            let turn = short_way((hips.inverse() * qt).normalize());
            let held = limit(Joint::Hip, k == L, turn);
            let shift = (hips * held * Vec3::NEG_Y - u) * LEG;
            if free.is_some() {
                add_third(&mut push, G_FOOT, 0.35 * shift);
            } else {
                // The foot stands, so the hips turn and go the other way.
                add_third(&mut push, G_HIPS, short_way(qt * held.inverse() * hips.inverse()).to_scaled_axis() * 0.35);
                add_third(&mut push, G_ROOT, -0.25 * shift.with_y(0.0));
            }
            out.rot[leg.hip] = turn;
            out.rot[leg.knee] = (qt.inverse() * qs).normalize();
            out.rot[leg.ankle] = (qs.inverse() * foot).normalize();
            // Toes stay flat under a raised heel.
            let heel = feet[k].2.max(0.0) * (1.0 - free.map_or(0.0, |f| f.0));
            out.rot[leg.toe] = Quat::from_rotation_x(-heel.to_radians());
            out.contact[k] = feet[k].3;
        }
        sk.fk(root, &out.rot, &mut g);
        out.push = push;
        out.striker = self.striker(sk, rig, &g, out.blade);
        out.globals = g;
        if self.mirror {
            flip_frame(sk, out);
        }
    }

    fn striker(&self, sk: &Skeleton, rig: &Rig, g: &Globals, blade: Option<(Vec3, Quat)>) -> Vec3 {
        let hand = |k: usize| {
            let j = sk.find(&[if k == L { "LeftHand" } else { "RightHand" }]).unwrap_or(0);
            g.pos[j] + g.rot[j] * Vec3::X * (if k == L { FIST } else { -FIST })
        };
        match self.blow {
            Blow::Straight { lead } | Blow::Hook { lead } | Blow::Uppercut { lead } => hand(if lead { L } else { R }),
            Blow::Overhand => hand(R),
            Blow::Knee => g.pos[rig.legs[R].knee],
            Blow::FrontKick | Blow::RoundKick => g.pos[rig.legs[R].toe],
            Blow::SideKick => g.pos[rig.legs[L].ankle],
            _ => blade.map_or(g.pos[0], |(p, q)| p + q * Vec3::Z * self.arms.tip_reach()),
        }
    }

    /// The fighter's place `t` seconds in, from where the move began.
    pub fn place(&self, t: f32) -> Vec3 {
        let p = self.travel.vec(t);
        if self.mirror { Vec3::new(-p.x, p.y, p.z) } else { p }
    }

    /// Which way a swung blade goes at the target; `None` for straight up,
    /// straight down and everything that is not a cut.
    pub fn goes_left(&self) -> Option<bool> {
        self.swing.as_ref().filter(|s| s.line.is_none() && s.across.x.abs() > 0.2).map(|s| s.across.x > 0.0)
    }

    /// Game time to move time: the game's own wind-up, hit window and
    /// recovery (each 0..1) stretched onto this move's beats.
    pub fn beat(&self, windup: f32, window: f32, recovery: f32) -> f32 {
        self.hit * windup.clamp(0.0, 1.0) + (self.through - self.hit) * window.clamp(0.0, 1.0) + (self.end - self.through) * recovery.clamp(0.0, 1.0)
    }
}

/// `x`, eased so that it never passes `most`.
fn soft(x: f32, most: f32) -> f32 {
    let free = most * 0.6;
    if x <= free { x } else { free + (most - free) * (1.0 - (-(x - free) / (most - free)).exp()) }
}

/// Directions of two bones from their root to `to`, the joint between them
/// towards `bend`; `most` is the share of the length they may reach.
fn two_bones(to: Vec3, bend: Vec3, a: f32, b: f32, most: f32) -> (Vec3, Vec3) {
    let dir = to.normalize_or(Vec3::NEG_Y);
    let len = to.length().clamp((a - b).abs() + 0.02, (a + b) * most);
    let side = (bend - dir * bend.dot(dir)).normalize_or(dir.any_orthonormal_vector());
    let cos = ((a * a + len * len - b * b) / (2.0 * a * len)).clamp(-1.0, 1.0);
    let u = (dir * cos + side * (1.0 - cos * cos).sqrt()).normalize();
    (u, (dir * len - u * a).normalize_or(dir))
}

/// Local X along `x`, local Z towards `z` (unit, square to it).
fn basis(x: Vec3, z: Vec3) -> Quat {
    Quat::from_mat3(&Mat3::from_cols(x, z.cross(x), z))
}

/// How far the blade is tipped along the palm: the more, the more it lines up
/// with the forearm.
fn grip_tilt(dir: Vec3, fore: Vec3) -> f32 {
    (18.0 + 32.0 * smooth(0.5 + 0.7 * dir.dot(fore))).to_radians()
}

/// In the hand's own axes: where the blade points (out by the thumb) and where
/// its edge looks (with the knuckles).
fn grip_axes(tilt: f32, s: f32) -> (Vec3, Vec3) {
    (Vec3::new(tilt.sin() * s, 0.0, tilt.cos()), Vec3::new(tilt.cos() * s, 0.0, -tilt.sin()))
}

/// Direction and back of the blade in a hand.
fn held(hand: Quat, tilt: f32, s: f32) -> (Vec3, Vec3) {
    let (dir, edge) = grip_axes(tilt, s);
    (hand * dir, -(hand * edge))
}

fn flip_stand(s: Stand) -> Stand {
    Stand { ball: Vec3::new(-s.ball.x, s.ball.y, s.ball.z), yaw: -s.yaw }
}

fn flip_blow(b: Blow) -> Blow {
    match b {
        Blow::Slip { left } => Blow::Slip { left: !left },
        Blow::Dodge { left, ahead } => Blow::Dodge { left: -left, ahead },
        Blow::Hurt { left, ahead, power } => Blow::Hurt { left: -left, ahead, power },
        b => b,
    }
}

fn flip_frame(sk: &Skeleton, f: &mut Frame) {
    let x = |p: Vec3| Vec3::new(-p.x, p.y, p.z);
    let mq = |q: Quat| Quat::from_xyzw(q.x, -q.y, -q.z, q.w);
    for j in 0..sk.len() {
        f.rot[j] = mq(f.rot[j]);
    }
    for j in 0..sk.len() {
        if let Some(r) = sk.names[j].strip_prefix("Left")
            && let Some(o) = sk.find(&[&format!("Right{r}")])
        {
            f.rot.swap(j, o);
        }
    }
    (f.root, f.place, f.striker) = (x(f.root), x(f.place), x(f.striker));
    f.contact.swap(0, 1);
    sk.fk(f.root, &f.rot, &mut f.globals);
}

/// The blows a fighter chooses from, with the heights that make sense.
pub fn repertoire(arms: Arms) -> Vec<(Blow, [f32; 2])> {
    let head = [1.42, 1.62];
    let body = [1.02, 1.62];
    if arms != Arms::Fists {
        let mut v: Vec<(Blow, [f32; 2])> = (0..24).map(|k| (Blow::Cut { angle: -180.0 + 15.0 * k as f32 }, [0.75, 1.5])).collect();
        v.push((Blow::Thrust, [0.95, 1.45]));
        v.extend([(Blow::Spin { left: true }, [0.95, 1.40]), (Blow::Spin { left: false }, [0.95, 1.40]), (Blow::Leap, [0.75, 1.45])]);
        return v;
    }
    let mut v = vec![(Blow::Overhand, head), (Blow::Knee, [0.85, 1.10]), (Blow::FrontKick, [0.80, 1.25]), (Blow::RoundKick, [0.35, 1.50]), (Blow::SideKick, [0.45, 1.25])];
    for lead in [true, false] {
        v.extend([(Blow::Straight { lead }, body), (Blow::Hook { lead }, body), (Blow::Uppercut { lead }, [1.10, 1.50])]);
    }
    v
}

/// Our own skeleton with its legs found, for [`Move::at`].
pub fn body() -> (Skeleton, Rig) {
    let sk = own::skeleton();
    let rig = Rig::detect(&sk).expect("our own skeleton has legs");
    (sk, rig)
}

/// Blade in the right hand's own axes (+Z along it, +Y its back) when it is
/// just carried.
pub fn carried() -> Quat {
    let (dir, back) = held(Quat::IDENTITY, 0.6, -1.0);
    Quat::from_mat3(&Mat3::from_cols(back.cross(dir), back, dir))
}

/// Blade in the left hand's own axes (+Z along it, +Y its back) when it is
/// just carried (for [`Arms::Dual`]).
pub fn carried_left() -> Quat {
    let (dir, back) = held(Quat::IDENTITY, 0.6, 1.0);
    Quat::from_mat3(&Mat3::from_cols(back.cross(dir), back, dir))
}

/// Where the ball of a foot is whose ankle is at `ankle`, turned `turn` from
/// standing straight ahead, on a body `scale` times this one.
pub fn ball_of(ankle: Vec3, turn: Quat, scale: f32) -> Vec3 {
    ankle + turn * BALL * scale
}

/// The grip from the wrist, in the right hand's own axes.
pub const GRIP: Vec3 = Vec3::new(-0.075, -0.025, 0.0);
/// The grip from the wrist, in the left hand's own axes.
pub const LEFT_GRIP: Vec3 = Vec3::new(0.075, -0.025, 0.0);

#[cfg(test)]
mod tests;
