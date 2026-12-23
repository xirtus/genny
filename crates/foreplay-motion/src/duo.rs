// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Moves for two people: waving, shaking hands, hugging, holding hands,
//! talking and arguing. No clips.
//!
//! Each person comes with a [`Build`]: their skeleton, the [`Shape`] of their
//! trunk and head, and where their palms are. A hand on somebody's back is
//! told as a place on that person's skin, not as a joint angle, so it lands
//! there whatever the two are built like, and it comes round the body at a
//! distance that shrinks to nothing: it can touch, but not pass through.
//!
//! ```
//! use foreplay_motion::duo::{Build, Duo, Kind, Together};
//! let mut hug = Duo::new(Kind::Hug, [Build::plain(1.80), Build::plain(1.66)], 7);
//! // Where the two stand and which way they face when it starts, about the
//! // middle between them.
//! let [a, b] = hug.places();
//! assert!(a.at.distance(b.at) > 0.5);
//! let mut now = Together::default();
//! hug.at(1.5, &mut now); // seconds since the start
//! hug.leave(2.0); // one of them has had enough
//! assert!(hug.seconds() < 4.0);
//! ```
//!
//! Units: metres, seconds, radians. The middle between the two is the
//! origin; the floor is y = 0.

use crate::comfort::Body;
use crate::own;
use crate::skeleton::{Globals, Skeleton, wrap_pi};
use bevy_math::{Mat3, Quat, Vec3};
use std::f32::consts::{PI, TAU};

const ANKLE: f32 = 0.08;
/// How far skin gives where two bodies press on each other.
const PRESS: f32 = 0.004;
const SPOKES: usize = 24;
/// How far trunks and arms sink into each other in a hug.
const SOFT: f32 = 0.014;
/// Between two rings of a [`Shape`], as a share of the height.
const RING: f32 = 0.02;

/// What two people do together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// From a few steps away.
    Wave,
    Handshake,
    Hug,
    /// Side by side; see also [`join_hands`] for people who walk.
    HoldHands,
    Talk,
    Argue,
}

impl Kind {
    pub const ALL: [Self; 6] = [Self::Wave, Self::Handshake, Self::Hug, Self::HoldHands, Self::Talk, Self::Argue];

    /// The two touch each other.
    #[must_use]
    pub fn touches(self) -> bool {
        matches!(self, Self::Handshake | Self::Hug | Self::HoldHands)
    }
}

/// The skin of trunk, neck and head as rings round the spine, each carried by
/// a joint.
#[derive(Clone, Debug, Default)]
pub struct Shape {
    rings: Vec<Ring>,
}

#[derive(Clone, Debug)]
struct Ring {
    joint: usize,
    /// The middle, in the joint's frame.
    at: Vec3,
    /// Out to the skin; spoke 0 points ahead, then to the left.
    r: [f32; SPOKES],
}

impl Shape {
    /// From skin points of trunk, neck and head of a person who stands
    /// upright at the origin in the pose `g`, facing +Z. The points should
    /// lie no more than a centimetre apart.
    #[must_use]
    pub fn measure(sk: &Skeleton, g: &Globals, skin: &[Vec3], height: f32) -> Self {
        let joints: Vec<usize> = ["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head"].iter().filter_map(|n| sk.find(&[n])).collect();
        let Some(&hips) = joints.first() else { return Self::default() };
        let from = g.pos[hips].y - 0.05 * height;
        let mut rings: Vec<Ring> = vec![];
        for k in 0.. {
            let y = from + k as f32 * RING * height;
            let near = |p: &&Vec3| (p.y - y).abs() < 0.3 * RING * height;
            let (mut back, mut front) = (f32::INFINITY, f32::NEG_INFINITY);
            for p in skin.iter().filter(near).filter(|p| p.x.abs() < 0.05) {
                (back, front) = (back.min(p.z), front.max(p.z));
            }
            if back >= front {
                break;
            }
            let c = Vec3::new(0.0, y, 0.5 * (back + front));
            let mut r = [0.0f32; SPOKES];
            for p in skin.iter().filter(near) {
                let d = *p - c;
                let s = d.x.atan2(d.z).rem_euclid(TAU) / TAU * SPOKES as f32;
                if (s - s.round()).abs() > 0.3 {
                    continue;
                }
                let s = s.round() as usize % SPOKES;
                r[s] = r[s].max(d.x.hypot(d.z));
            }
            // Spokes that met no point take the ones beside them.
            for s in 0..SPOKES {
                if r[s] == 0.0 {
                    let look = |way: usize| (1..SPOKES).map(|i| r[(s + i * way) % SPOKES]).find(|v| *v > 0.0).unwrap_or(0.0);
                    r[s] = 0.5 * (look(1) + look(SPOKES - 1));
                }
            }
            let joint = joints.iter().copied().rfind(|j| g.pos[*j].y <= y).unwrap_or(hips);
            rings.push(Ring { joint, at: g.rot[joint].inverse() * (c - g.pos[joint]), r });
        }
        Self { rings }
    }

    fn spoke(r: &[f32; SPOKES], way: f32) -> f32 {
        let s = way.rem_euclid(TAU) / TAU * SPOKES as f32;
        let (i, f) = (s as usize % SPOKES, s.fract());
        r[i] + (r[(i + 1) % SPOKES] - r[i]) * f
    }

    /// The skin `up` the rings (0 crotch, 1 crown), `way` round from the
    /// front to the left, and the way out of it there.
    #[must_use]
    pub fn point(&self, g: &Globals, up: f32, way: f32) -> (Vec3, Vec3) {
        let on = |up: f32, way: f32| {
            let u = up.clamp(0.0, 1.0) * (self.rings.len() - 1) as f32;
            let i = (u as usize).min(self.rings.len() - 2);
            let [a, b] = [i, i + 1].map(|i| {
                let k = &self.rings[i];
                g.pos[k.joint] + g.rot[k.joint] * (k.at + Vec3::new(way.sin(), 0.0, way.cos()) * Self::spoke(&k.r, way))
            });
            a.lerp(b, u - i as f32)
        };
        let step = 1.5 / (self.rings.len() - 1) as f32;
        let round = on(up, way + 0.3) - on(up, way - 0.3);
        let along = on(up + step, way) - on(up - step, way);
        (on(up, way), round.cross(along).normalize_or(Vec3::Y))
    }

    /// How far `p` is from the skin (negative inside).
    #[must_use]
    pub fn gap(&self, g: &Globals, p: Vec3) -> f32 {
        let mid = |k: &Ring| g.pos[k.joint] + g.rot[k.joint] * k.at;
        let mut least = f32::INFINITY;
        for w in self.rings.windows(2) {
            let (a, b) = (mid(&w[0]), mid(&w[1]));
            let ab = b - a;
            let long = ab.length().max(1e-4);
            let along = (p - a).dot(ab) / (long * long);
            let t = along.clamp(0.0, 1.0);
            let d = p - a - ab * along;
            let l = g.rot[w[0].joint].inverse() * d;
            let way = l.x.atan2(l.z);
            let r = Self::spoke(&w[0].r, way);
            let out = d.length() - (r + (Self::spoke(&w[1].r, way) - r) * t);
            // A slice says nothing about what is well above or below it; a
            // bent back opens them a little.
            let past = ((along - t).abs() - 0.3) * long;
            least = least.min(if past > 0.0 { out.max(0.0).hypot(past) } else { out });
        }
        least
    }

    /// Points all over the skin.
    fn skin<'a>(&'a self, g: &'a Globals) -> impl Iterator<Item = Vec3> + 'a {
        self.rings.iter().flat_map(move |k| {
            k.r.iter().enumerate().map(move |(s, r)| {
                let way = s as f32 / SPOKES as f32 * TAU;
                g.pos[k.joint] + g.rot[k.joint] * (k.at + Vec3::new(way.sin(), 0.0, way.cos()) * *r)
            })
        })
    }
}

/// A palm from its wrist joint, in the rest axes of the T-pose.
#[derive(Clone, Copy, Debug)]
pub struct Palm {
    /// Its middle, on the skin.
    pub at: Vec3,
    /// The way it faces.
    pub faces: Vec3,
    /// Along the fingers.
    pub fingers: Vec3,
}

/// One person, as far as somebody else can feel.
#[derive(Clone, Debug)]
pub struct Build {
    pub sk: Skeleton,
    pub shape: Shape,
    /// Left, right.
    pub palms: [Palm; 2],
    /// Their size against our 1.75 m skeleton.
    pub size: f32,
}

impl Build {
    /// Somebody of this height and average build, for tests and far away.
    /// Real people are measured from their skin (`foreplay-people`).
    #[must_use]
    pub fn plain(height: f32) -> Self {
        let size = height / 1.75;
        let sk = own::skeleton().scaled(size);
        // Height, half width, half depth, middle ahead.
        const LOOKS: [[f32; 4]; 12] = [
            [0.86, 0.165, 0.110, -0.01], [0.95, 0.170, 0.120, -0.01], [1.05, 0.150, 0.105, 0.00], [1.13, 0.140, 0.100, 0.00],
            [1.25, 0.160, 0.115, 0.00], [1.35, 0.175, 0.115, 0.00], [1.43, 0.170, 0.080, -0.01], [1.48, 0.075, 0.062, -0.01],
            [1.53, 0.060, 0.060, 0.00], [1.58, 0.070, 0.085, 0.02], [1.66, 0.077, 0.098, 0.01], [1.76, 0.040, 0.050, 0.00],
        ];
        let mut skin = vec![];
        for i in 0..=180 {
            let y = 0.86 + 0.005 * i as f32;
            let k = LOOKS.iter().rposition(|l| l[0] <= y).unwrap_or(0).min(LOOKS.len() - 2);
            let f = ((y - LOOKS[k][0]) / (LOOKS[k + 1][0] - LOOKS[k][0])).clamp(0.0, 1.0);
            let [_, w, d, z] = [0, 1, 2, 3].map(|n| LOOKS[k][n] + (LOOKS[k + 1][n] - LOOKS[k][n]) * f);
            skin.extend((0..96).map(|s| {
                let (sin, cos) = (s as f32 / 96.0 * TAU).sin_cos();
                Vec3::new(w * sin, y, z + d * cos) * size
            }));
        }
        let shape = Shape::measure(&sk, &Self::upright(&sk, size), &skin, height);
        let palms = [1.0, -1.0].map(|s| Palm { at: Vec3::new(0.085 * s, -0.022, 0.0) * size, faces: Vec3::NEG_Y, fingers: Vec3::X * s });
        Self { sk, shape, palms, size }
    }

    /// The pose a body is measured in: upright at the origin, arms out.
    #[must_use]
    pub fn upright(sk: &Skeleton, size: f32) -> Globals {
        let mut g = Globals::default();
        sk.fk(Vec3::Y * STAND * size, &vec![Quat::IDENTITY; sk.names.len()], &mut g);
        g
    }
}

/// Seconds into a hug when the first pat on the back starts.
const PAT: f32 = 0.35;

/// Height of the hips, a little less than the legs are long.
const STAND: f32 = 0.955;

/// Where somebody stands when a move starts.
#[derive(Clone, Copy, Debug, Default)]
pub struct Place {
    pub at: Vec3,
    /// 0 faces +Z.
    pub yaw: f32,
}

/// What the fingers do.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Fingers {
    /// 0 straight, 1 a fist.
    pub curl: f32,
    /// How far the index finger stays out of that.
    pub point: f32,
    /// How far the hand closes on the partner's hand.
    pub clasp: f32,
}

/// The two at one moment.
#[derive(Clone, Debug, Default)]
pub struct Together {
    pub bodies: [Globals; 2],
    /// Left, right hand of each.
    pub fingers: [[Fingers; 2]; 2],
    /// Each hand rests on the partner now.
    pub touching: [[bool; 2]; 2],
    /// Who has the word, when they talk or argue.
    pub speaks: Option<usize>,
}

/// Where a hand should be.
#[derive(Clone, Copy, Debug)]
struct Aim {
    wrist: Vec3,
    turn: Quat,
    /// The way the elbow points.
    pole: Vec3,
    /// How much the middle of the palm matters rather than the wrist, when
    /// the hand cannot turn all the way.
    palm: f32,
}

impl Aim {
    fn toward(self, to: Self, share: f32) -> Self {
        Self { wrist: self.wrist.lerp(to.wrist, share), turn: self.turn.slerp(to.turn, share), pole: self.pole.lerp(to.pole, share), palm: self.palm + (to.palm - self.palm) * share }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Trunk {
    /// Off the place the move starts at: to the left, up, ahead.
    shift: Vec3,
    /// Bow, lean to the left, turn to the left.
    bend: Vec3,
    /// Where the eyes go and how far the head follows.
    look: Vec3,
    /// The head leans to the left.
    tilt: f32,
}

/// A foot over its spot while standing: ahead, to the left, off the floor.
type Tread = [f32; 3];

/// A move for two, ready to play.
pub struct Duo {
    pub kind: Kind,
    builds: [Build; 2],
    rules: [Body; 2],
    joints: [Joints; 2],
    seed: u32,
    /// Seconds until they are together, that they stay so, and to part.
    touch: f32,
    stay: f32,
    part: f32,
    /// Between the two at the start and when together.
    from: f32,
    close: f32,
    /// How far each goes to the own left, so that heads pass.
    side: f32,
    /// How far round the partner each hand gets: over, under.
    round: [[f32; 2]; 2],
    /// How far up the partner, as [`Shape::point`] has it, and how the
    /// fingers slant there.
    level: [[f32; 2]; 2],
    slant: [[f32; 2]; 2],
    /// How far the hand rolls about its fingers there: it cups, as wrists
    /// do not turn far enough to lie flat.
    cup: [[f32; 2]; 2],
    /// How far the fingers curl to lie on the back.
    lay: [[f32; 2]; 2],
    /// The elbow's swing about the line from shoulder to wrist: over, under.
    swing: [[f32; 2]; 2],
    /// The easiest swing of the elbow for each sign, per person and hand.
    habits: [[[f32; SIGNS]; 2]; 2],
    /// The same for the hand that holds the other's hand.
    held: [f32; 2],
}

#[derive(Clone, Copy, Debug)]
struct Joints {
    trunk: [usize; 4],
    neck: [usize; 3],
    /// Collar bone, upper arm, forearm, hand.
    arms: [[usize; 4]; 2],
    legs: [[usize; 3]; 2],
}

impl Joints {
    fn of(sk: &Skeleton) -> Self {
        let f = |n: &str| sk.find(&[n]).expect("our own skeleton");
        let side = |s: &str, n: &str| f(&format!("{s}{n}"));
        Self {
            trunk: ["Hips", "Spine1", "Spine2", "Chest"].map(f),
            neck: ["Neck1", "Neck2", "Head"].map(f),
            arms: ["Left", "Right"].map(|s| ["Shoulder", "Arm", "ForeArm", "Hand"].map(|n| side(s, n))),
            legs: ["Left", "Right"].map(|s| ["Leg", "Shin", "Foot"].map(|n| side(s, n))),
        }
    }
}

impl Duo {
    /// `builds` stand on our own skeleton ([`own::skeleton`]) at any size.
    /// `seed` decides who starts and what the hands say.
    #[must_use]
    pub fn new(kind: Kind, builds: [Build; 2], seed: u32) -> Self {
        let size = 0.5 * (builds[0].size + builds[1].size);
        let (from, touch, stay, part) = match kind {
            Kind::Wave => (2.6, 0.8, 1.5, 0.85),
            Kind::Handshake => (1.06 * size, 0.75, 1.3, 0.6),
            Kind::Hug => (1.0 * size, 1.6, 2.2, 1.6),
            Kind::HoldHands => (0.62 * size, 0.8, 5.0, 0.7),
            Kind::Talk => (1.15 * size, 0.6, 9.0, 0.6),
            Kind::Argue => (1.05 * size, 0.7, 9.0, 0.7),
        };
        let rules = [0, 1].map(|k| Body::human(&builds[k].sk));
        let joints = [0, 1].map(|k| Joints::of(&builds[k].sk));
        let mut duo = Self {
            kind, builds, rules, joints, seed, touch, stay, part, from,
            close: from, side: 0.0, round: [[2.8, -2.75]; 2], level: [[0.52, 0.36]; 2], slant: [[-0.7, 0.2]; 2], cup: [[0.0; 2]; 2], lay: [[0.1; 2]; 2], swing: [[0.0; 2]; 2],
            habits: [[[0.0; SIGNS]; 2]; 2], held: [0.0; 2],
        };
        duo.fit_elbows();
        if kind == Kind::Hug {
            duo.fit_hug();
        }
        duo
    }

    /// Where the two stand when it starts, about the middle between them.
    #[must_use]
    pub fn places(&self) -> [Place; 2] {
        let h = 0.5 * self.from;
        if self.kind == Kind::HoldHands {
            // Side by side; the second is on the left of the first.
            return [Place { at: Vec3::X * -h, yaw: 0.0 }, Place { at: Vec3::X * h, yaw: 0.0 }];
        }
        [Place { at: Vec3::Z * -h, yaw: 0.0 }, Place { at: Vec3::Z * h, yaw: PI }]
    }

    /// Seconds from the start until they are together.
    #[must_use]
    pub fn touch(&self) -> f32 {
        self.touch
    }

    /// Seconds from the start until both are free again.
    #[must_use]
    pub fn seconds(&self) -> f32 {
        self.touch + self.stay + self.part
    }

    /// They stay together this long.
    pub fn stay(&mut self, seconds: f32) {
        self.stay = seconds.max(0.0);
    }

    /// At `t` one of them wants out: they part from then on, without a jump,
    /// and are free at [`Self::seconds`]. Before they are together they
    /// first get there.
    pub fn leave(&mut self, t: f32) {
        let mut since = (t - self.touch).max(0.0);
        if self.kind == Kind::Hug && since > PAT && since < PAT + 1.0 {
            // A pat on the back is finished first.
            since = PAT + 1.0;
        }
        self.stay = self.stay.min(since);
    }

    /// Between two times of the move, going and coming back alike.
    fn share(&self, t: f32, from: f32, to: f32) -> f32 {
        // `from` and `to` as shares of the way to and from each other.
        let end = self.touch + self.stay;
        let u = if t < end { t / self.touch } else { 1.0 - (t - end) / self.part };
        ease((u - from) / (to - from))
    }

    /// The two at `t` seconds since the start.
    pub fn at(&self, t: f32, out: &mut Together) {
        let t = t.clamp(0.0, self.seconds());
        out.touching = [[false; 2]; 2];
        out.speaks = None;
        let trunks = [0, 1].map(|k| self.trunk(k, t));
        // Eyes go to eyes, so both trunks come first.
        for k in 0..2 {
            self.stand(k, &trunks[k], self.feet(k, t), &mut out.bodies[k]);
        }
        let eyes = [0, 1].map(|k| self.eyes(k, &out.bodies[k]));
        for k in 0..2 {
            self.look(k, &trunks[k], eyes[1 - k], &mut out.bodies[k]);
        }
        let still = out.bodies.clone();
        for k in 0..2 {
            for hand in 0..2 {
                let (way, fingers, on) = self.hand(k, hand, t, &still);
                out.fingers[k][hand] = fingers;
                out.touching[k][hand] = on;
                self.arm_along(k, hand, &way, &mut out.bodies[k]);
                if self.kind == Kind::Hug {
                    self.stay_out(k, hand, &still[1 - k], &mut out.bodies[k]);
                }
            }
        }
        if matches!(self.kind, Kind::Talk | Kind::Argue) {
            out.speaks = Some(self.speaker(t));
        }
    }

    fn place(&self, k: usize) -> (Vec3, Quat) {
        let p = self.places()[k];
        (p.at, Quat::from_rotation_y(p.yaw))
    }

    fn trunk(&self, k: usize, t: f32) -> Trunk {
        let one = k as f32;
        // Breath and weight never stop, and never in step.
        let breath = (t * TAU / (3.6 + 0.5 * one) + 1.9 * one).sin();
        let weight = (t * TAU / (5.2 + 0.9 * one) + 2.4 * one).sin();
        let mut m = Trunk {
            shift: Vec3::new(0.010 * weight, -0.002 * weight.abs(), 0.0),
            bend: Vec3::new(0.02 - 0.008 * breath, -0.015 * weight, 0.0),
            look: Vec3::ONE,
            tilt: 0.0,
        };
        match self.kind {
            Kind::Wave => m.tilt = 0.06 * self.share(t, 0.2, 1.0),
            Kind::Handshake => {
                let on = self.share(t, 0.0, 1.0);
                m.bend += Vec3::new(0.10, 0.0, 0.14) * on;
                m.shift.z += 0.03 * on;
            }
            Kind::Hug => {
                let on = self.share(t, 0.05, 0.85);
                let rock = (t - self.touch) * TAU / 3.4;
                // They rock as one: the same way in the world.
                let way = 1.0 - 2.0 * one;
                m.shift = m.shift * (1.0 - on) + Vec3::new(0.5 * self.side, 0.0, 0.5 * (self.from - self.close)) * on;
                m.shift.x += 0.008 * rock.sin() * way * self.share(t, 0.8, 1.0);
                // The step sinks and rises.
                m.shift.y -= 0.018 * (on * (1.0 - on) * 4.0);
                m.bend = Vec3::new(0.02 + 0.07 * on, -0.02 * on, 0.0);
                m.look = Vec3::ONE * (1.0 - self.share(t, 0.35, 0.85));
                m.tilt = 0.10 * self.share(t, 0.4, 0.95);
            }
            Kind::HoldHands => {
                let toward = if k == 0 { 1.0 } else { -1.0 };
                m.bend.y += 0.02 * toward * self.share(t, 0.0, 1.0);
                // A glance at each other, then ahead.
                let glance = (t * TAU / 6.5 + 0.7 * one).sin().max(0.0);
                m.look *= (self.share(t, 0.0, 0.6) * (0.35 + 0.65 * glance)).min(1.0);
            }
            Kind::Talk | Kind::Argue => {
                let heat = self.heat();
                let word = self.word(k, t);
                let beat = self.beat(t);
                m.bend.x += (0.02 + 0.09 * heat) * word - 0.05 * heat * (1.0 - word);
                m.bend.z += 0.07 * heat * word * (t * 2.9).sin();
                m.shift.z += (0.05 * word - 0.02) * heat;
                // Nods with the words; the other nods along, or will not
                // have it.
                m.look.y -= word * beat * (0.06 + 0.10 * heat);
                let no = heat * (1.0 - word) * (t * 0.9 + one).sin().max(0.0);
                m.look.x += 0.30 * no * (t * TAU * 1.35).sin();
                m.look.y -= (1.0 - heat) * (1.0 - word) * 0.05 * (t * TAU * 0.8).sin().max(0.0);
                m.tilt = 0.05 * (1.0 - heat) * (t * 0.7 + one).sin();
            }
        }
        m
    }

    /// Each foot's way from where it stood: ahead, left, up.
    fn feet(&self, _k: usize, t: f32) -> [Tread; 2] {
        if self.kind != Kind::Hug {
            return [[0.0; 3]; 2];
        }
        let far = 0.5 * (self.from - self.close);
        let end = self.touch + self.stay;
        // The left foot leads and comes to stand ahead of the right.
        let step = |from: f32, to: f32, ahead: f32| {
            let on = self.share(t, from, to);
            let up = 4.0 * on * (1.0 - on) * if t < end { 0.055 } else { 0.045 };
            [ahead * on, 0.5 * self.side * on, up]
        };
        [step(0.05, 0.50, far + 0.03), step(0.45, 0.92, far - 0.15)]
    }

    /// Trunk and legs.
    fn stand(&self, k: usize, m: &Trunk, feet: [Tread; 2], g: &mut Globals) {
        let (b, j) = (&self.builds[k], &self.joints[k]);
        let (at, yaw) = self.place(k);
        let mut rot = vec![Quat::IDENTITY; b.sk.names.len()];
        // Mostly from the hips, the rest up the back.
        for (i, share) in j.trunk.into_iter().zip([0.34, 0.20, 0.22, 0.24]) {
            let v = m.bend * share;
            rot[i] = Quat::from_rotation_y(v.z) * Quat::from_rotation_z(-v.y) * Quat::from_rotation_x(v.x);
        }
        rot[j.trunk[0]] = yaw * rot[j.trunk[0]];
        // Hips go back as the chest goes forward.
        let back = Vec3::Z * (-0.16 * m.bend.x * b.size);
        // Never higher than the legs reach.
        let apart = 0.5 * (feet[0][0] - feet[1][0]).abs();
        let leg = 0.835 * b.size;
        let drop = leg - (leg * leg - apart * apart).sqrt();
        b.sk.fk(at + yaw * (m.shift + back) + Vec3::Y * (STAND * b.size - drop), &rot, g);
        for (leg, tread) in j.legs.iter().zip(feet) {
            let s = if leg == &j.legs[0] { 1.0 } else { -1.0 };
            let turn = yaw * Quat::from_rotation_y(0.14 * s) * Quat::from_rotation_x(5.0 * tread[2]);
            let spot = Vec3::new(0.10 * s * b.size + tread[1], ANKLE * b.size + tread[2], tread[0]);
            self.limb(k, *leg, at + yaw * spot, turn * Vec3::Z, Vec3::NEG_Y, Vec3::Z, g);
            self.set(k, leg[2], turn, g);
        }
    }

    fn set(&self, k: usize, j: usize, turn: Quat, g: &mut Globals) {
        let q = turn * g.rot[j].inverse();
        self.rules[k].spin(g, j, q);
    }

    fn eyes(&self, k: usize, g: &Globals) -> Vec3 {
        let head = self.joints[k].neck[2];
        g.pos[head] + g.rot[head] * Vec3::new(0.0, 0.08, 0.09) * self.builds[k].size
    }

    fn look(&self, k: usize, m: &Trunk, other: Vec3, g: &mut Globals) {
        let j = &self.joints[k];
        let (_, yaw) = self.place(k);
        let to = (yaw.inverse() * (other - self.eyes(k, g))).normalize_or(Vec3::Z);
        // `look` 1 is straight at them, 0 straight ahead; more is a nod or a
        // shake of the head on top.
        let whole = m.look.z;
        let side = (to.x.atan2(to.z).clamp(-1.0, 1.0) * whole) + (m.look.x - whole);
        let down = (-to.y.asin()).clamp(-0.45, 0.55) * whole - (m.look.y - whole);
        let want = yaw * Quat::from_rotation_y(side) * Quat::from_rotation_z(-m.tilt) * Quat::from_rotation_x(down);
        for (i, share) in j.neck.into_iter().zip([0.35, 0.5, 1.0]) {
            let q = want * g.rot[i].inverse();
            self.rules[k].spin(g, i, Quat::IDENTITY.slerp(q, share));
        }
    }

    /// A hand's way (see [`Self::arm_along`]), its fingers, and whether it
    /// rests on the partner.
    fn hand(&self, k: usize, hand: usize, t: f32, g: &[Globals; 2]) -> (Vec<(Aim, f32)>, Fingers, bool) {
        let rest = self.gesture(k, hand, Sign::Rest, g);
        let easy = Fingers { curl: 0.28, ..Fingers::default() };
        let on = |s: f32| s > 0.999;
        match (self.kind, hand) {
            (Kind::Wave, 1) => {
                let late = 0.22 * k as f32;
                let up = self.share(t, late, 1.0);
                let mut aim = self.gesture(k, hand, Sign::Hello, g);
                let (_, yaw) = self.place(k);
                let wag = 0.30 * ((t - late) * TAU * 1.7).sin();
                aim.turn = yaw * Quat::from_rotation_z(wag) * yaw.inverse() * aim.turn;
                aim.wrist += yaw * Vec3::X * (-0.06 * wag);
                (vec![(rest, 1.0), (aim, up)], Fingers { curl: 0.28 - 0.2 * up, ..easy }, false)
            }
            (Kind::Handshake, 1) => {
                let s = self.share(t, 0.0, 1.0);
                let since = t - self.touch;
                let shake = if since > 0.0 { 0.035 * (since * TAU * 2.3).sin() * (-1.3 * since).exp() * ease(since / 0.15) } else { 0.0 };
                let (_, yaw) = self.place(k);
                let aim = self.swung(k, hand, self.shaking(k, g, shake), self.held[k], &g[k]);
                // It comes from below on its own side.
                let swing = yaw * Vec3::new(-0.05, -0.02, 0.0) * (4.0 * s * (1.0 - s));
                let aim = Aim { wrist: aim.wrist + swing, ..aim };
                (vec![(rest, 1.0), (aim, s)], Fingers { curl: 0.28 * (1.0 - s), clasp: self.share(t, 0.85, 1.0), ..easy }, on(s))
            }
            (Kind::Hug, _) => self.embrace(k, hand, t, g, rest),
            (Kind::HoldHands, _) if hand == k => {
                let s = self.share(t, 0.0, 1.0);
                let aim = self.swung(k, hand, self.clasped(k, g), self.held[k], &g[k]);
                (vec![(rest, 1.0), (aim, s)], Fingers { curl: 0.28 * (1.0 - s), clasp: self.share(t, 0.85, 1.0), ..easy }, on(s))
            }
            (Kind::Talk | Kind::Argue, _) => {
                let ([was, is], over, f) = self.speech(k, hand, t, g);
                let s = self.share(t, 0.0, 1.0);
                (vec![(is, 1.0), (was, 1.0 - over), (rest, 1.0 - s)], Fingers { curl: 0.28 + (f.curl - 0.28) * s, point: f.point * s, clasp: 0.0 }, false)
            }
            _ => (vec![(rest, 1.0)], easy, false),
        }
    }

    /// Palm to palm, thumbs up, fingers a little down.
    fn shaking(&self, k: usize, g: &[Globals; 2], shake: f32) -> Aim {
        let chest = |k: usize| g[k].pos[self.joints[k].arms[1][1]].y;
        let up = 0.5 * (chest(0) + chest(1)) - 0.38 * 0.5 * (self.builds[0].size + self.builds[1].size) + shake;
        let (_, yaw) = self.place(k);
        self.palm_on(k, 1, Vec3::Y * up, yaw * Vec3::X, yaw * Vec3::new(0.0, -0.22, 1.0), yaw * Vec3::new(-0.45, -1.0, -0.3))
    }

    /// Wrist and hand that lay the palm on `point`, facing `faces`.
    fn palm_on(&self, k: usize, hand: usize, point: Vec3, faces: Vec3, fingers: Vec3, pole: Vec3) -> Aim {
        let p = self.builds[k].palms[hand];
        let square = |a: Vec3, b: Vec3| b.reject_from_normalized(a).normalize_or(a.any_orthonormal_vector());
        let (f, rf) = (faces.normalize(), p.faces.normalize());
        let turn = basis(rf, square(rf, p.fingers), f, square(f, fingers));
        Aim { wrist: point - turn * p.at, turn, pole, palm: 1.0 }
    }

    // ---- hug ----------------------------------------------------------

    /// The right arm goes over the partner's shoulder, the left round the
    /// waist; heads pass on the left.
    fn embrace(&self, k: usize, hand: usize, t: f32, g: &[Globals; 2], rest: Aim) -> (Vec<(Aim, f32)>, Fingers, bool) {
        let over = hand == 1;
        // First the arms open, then they go round.
        let open = self.share(t, 0.0, 0.5);
        let round = self.share(t, 0.32, 1.0);
        let since = t - self.touch - PAT - 0.2 * k as f32;
        // Two pats, if there is time for them.
        let pat = if over && since > 0.0 && since < 0.8 && t < self.touch + self.stay {
            let left = ease((self.touch + self.stay - t) / 0.2);
            0.022 * (since / 0.4 * PI).sin().powi(2) * left
        } else {
            0.0
        };
        let wide = self.gesture(k, hand, if over { Sign::High } else { Sign::Wide }, g);
        let s = Fingers { curl: 0.28 + (0.1 - 0.28) * open + (self.lay[k][usize::from(!over)] - 0.1) * ease(round * 4.0 - 3.0), ..Fingers::default() };
        if round <= 0.0 {
            return (vec![(rest, 1.0), (wide, open)], s, false);
        }
        let (there, out) = self.wrap(k, over, g);
        // Round the partner in one curve: over the shoulder or past the side,
        // then in from behind.
        let o = 1 - k;
        let size = self.builds[o].size;
        let past = if over {
            g[o].pos[self.joints[o].arms[0][1]] + Vec3::Y * 0.20 * size
        } else {
            let (p, out) = self.builds[o].shape.point(&g[o], self.level[k][1], -1.4);
            p + out * 0.13 * size
        };
        let behind = there.wrist + (out * 0.13 + Vec3::Y * if over { 0.08 } else { 0.0 }) * size;
        // The arm goes from open to round in its joints, so nothing twists on
        // the way; the curve only tells the wrist where to pass.
        let mut now = g[k].clone();
        self.arm_along(k, hand, &[(rest, 1.0), (wide, open)], &mut now);
        let [_, arm, fore, wrist] = self.joints[k].arms[hand];
        let from = now.pos[wrist];
        self.arm_along(k, hand, &[(rest, 1.0), (wide, open), (there, round)], &mut now);
        let (a, b) = (1.0 - round, round);
        let path = from * (a * a * a) + past * (3.0 * a * a * b) + behind * (3.0 * a * b * b) + there.wrist * (b * b * b);
        let elbow = (now.pos[fore] - now.pos[arm].midpoint(now.pos[wrist])).normalize_or(there.pole);
        let aim = Aim { wrist: path + out * pat, turn: now.rot[wrist], pole: elbow, palm: 0.0 }.toward(there, ease(round * 5.0 - 4.0));
        let aim = Aim { wrist: path + out * pat, ..aim };
        (vec![(aim, 1.0)], s, round > 0.999 && pat < 0.001)
    }

    /// Brings a palm that got into the partner back onto the skin.
    fn stay_out(&self, k: usize, hand: usize, other: &Globals, g: &mut Globals) {
        let shape = &self.builds[1 - k].shape;
        let [collar, arm, fore, wrist] = self.joints[k].arms[hand];
        let at = self.builds[k].palms[hand].at;
        for _ in 0..4 {
            let p = g.pos[wrist] + g.rot[wrist] * at;
            let gap = shape.gap(other, p);
            if gap > -PRESS {
                break;
            }
            let e = 0.01;
            let out = Vec3::from([Vec3::X, Vec3::Y, Vec3::Z].map(|d| shape.gap(other, p + d * e) - shape.gap(other, p - d * e)));
            let to = g.pos[wrist] + out.normalize_or(Vec3::Y) * (-0.5 * PRESS - gap);
            self.rules[k].reach(g, &[collar, arm, fore], wrist, to, &[]);
            if let Some(rule) = &self.rules[k].rules[wrist] {
                let q = g.rot[fore] * rule.ease(g.rot[fore].inverse() * g.rot[wrist]);
                self.set(k, wrist, q, g);
            }
        }
    }

    /// A hand on the partner's back, and the way out of the skin there.
    fn wrap(&self, k: usize, over: bool, g: &[Globals; 2]) -> (Aim, Vec3) {
        let (o, n, hand) = (1 - k, usize::from(!over), usize::from(over));
        let (p, out) = self.builds[o].shape.point(&g[o], self.level[k][n], self.round[k][n]);
        let (_, yaw) = self.place(k);
        let along = out.cross(Vec3::Y).normalize_or(Vec3::X) * if over { -1.0 } else { 1.0 };
        let (up, on) = self.slant[k][n].sin_cos();
        let pole = yaw * if over { Vec3::new(-1.0, 0.15, -0.2) } else { Vec3::new(1.0, -0.55, -0.2) };
        let fingers = (along * on + Vec3::Y * up).reject_from_normalized(out).normalize_or(along);
        let faces = Quat::from_axis_angle(fingers, self.cup[k][n]) * -out;
        let aim = self.palm_on(k, hand, p - out * PRESS * 0.25, faces, fingers, pole);
        (self.swung(k, hand, aim, self.swing[k][n], &g[k]), out)
    }

    /// How far the tip of the middle finger is off the partner's skin with
    /// the fingers bent so far.
    fn tip_gap(&self, k: usize, hand: usize, curl: f32, g: &Globals, other: &Globals) -> f32 {
        let p = self.builds[k].palms[hand];
        let wrist = self.joints[k].arms[hand][3];
        let mut at = p.at + p.fingers * 0.035 * self.builds[k].size - p.faces * 0.012;
        let mut turn = 0.0f32;
        for (long, bend) in [(0.045, 59.0f32), (0.028, 74.0), (0.022, 43.0)] {
            turn += (bend * curl).to_radians();
            at += (p.fingers * turn.cos() + p.faces * turn.sin()) * long * self.builds[k].size;
        }
        self.builds[1 - k].shape.gap(other, g.pos[wrist] + g.rot[wrist] * at) - 0.007
    }

    /// What it costs person `k` to have a hand at `aim`: strain, and what is
    /// missing to it. `now` is room to work in.
    fn effort(&self, k: usize, hand: usize, aim: Aim, g: &Globals, now: &mut Globals) -> f32 {
        now.clone_from(g);
        self.arm(k, hand, aim, now);
        let j = self.joints[k].arms[hand];
        let strain: f32 = j.iter().map(|j| self.rules[k].pain(now, *j)).map(|p| p + p * p).sum();
        strain + 2.0 * now.rot[j[3]].angle_between(aim.turn) + 20.0 * now.pos[j[3]].distance(aim.wrist)
    }

    /// How far to swing the elbow out of `aim`'s way so that the arm is at
    /// ease.
    fn easiest(&self, k: usize, hand: usize, aim: Aim, g: &Globals) -> f32 {
        let mut now = g.clone();
        let mut cost = |swing: f32| self.effort(k, hand, self.swung(k, hand, aim, swing, g), g, &mut now) + 0.12 * swing.abs();
        (-8..=8).map(|i| i as f32 * 0.2).map(|s| (cost(s), s)).min_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or_default().1
    }

    fn fit_elbows(&mut self) {
        let mut now = Together::default();
        for k in 0..2 {
            let m = Trunk::default();
            self.stand(k, &m, [[0.0; 3]; 2], &mut now.bodies[k]);
        }
        let g = &now.bodies;
        for k in 0..2 {
            for hand in 0..2 {
                for sign in Sign::ALL {
                    let aim = self.gesture(k, hand, sign, g);
                    self.habits[k][hand][sign as usize] = self.easiest(k, hand, aim, &g[k]);
                }
            }
            let aim = match self.kind {
                Kind::HoldHands => (k, self.clasped(k, g)),
                Kind::Handshake => (1, self.shaking(k, g, 0.0)),
                _ => continue,
            };
            self.held[k] = self.easiest(k, aim.0, aim.1, &g[k]);
        }
    }

    /// The elbow swung by `swing` about the line from shoulder to wrist.
    fn swung(&self, k: usize, hand: usize, aim: Aim, swing: f32, g: &Globals) -> Aim {
        let line = (aim.wrist - g.pos[self.joints[k].arms[hand][1]]).normalize_or(Vec3::Z);
        Aim { pole: Quat::from_axis_angle(line, swing) * aim.pole, ..aim }
    }

    /// How close they come, how far aside, how far round the hands get and
    /// where the elbows go, so that nothing meets that should not.
    fn fit_hug(&mut self) {
        let t = self.touch;
        let size = 0.5 * (self.builds[0].size + self.builds[1].size);
        let mut now = Together::default();
        let trunks = |duo: &Self, now: &mut Together| {
            for k in 0..2 {
                let m = duo.trunk(k, t);
                duo.stand(k, &m, duo.feet(k, t), &mut now.bodies[k]);
            }
            for k in 0..2 {
                duo.look(k, &duo.trunk(k, t), Vec3::ZERO, &mut now.bodies[k]);
            }
        };
        let heads = [0, 1].map(|k| self.joints[k].neck[1]);
        let room = |duo: &Self, now: &Together, head: bool| {
            let g = &now.bodies;
            (0..2).flat_map(|k| {
                let neck = g[k].pos[heads[k]].y;
                let other = &duo.builds[1 - k].shape;
                duo.builds[k].shape.skin(&g[k]).filter(move |p| (p.y > neck) == head).map(move |p| other.gap(&g[1 - k], p))
            }).fold(f32::INFINITY, f32::min)
        };
        for aside in 0..10 {
            self.side = (0.13 + 0.01 * aside as f32) * size;
            let (mut inside, mut clear) = (0.10, 0.60);
            for _ in 0..9 {
                self.close = 0.5 * (inside + clear);
                trunks(self, &mut now);
                if room(self, &now, false) < -SOFT { inside = self.close } else { clear = self.close }
            }
            self.close = clear;
            trunks(self, &mut now);
            if room(self, &now, true) > 0.004 {
                break;
            }
        }
        for k in 0..2 {
            for (n, over) in [(0, true), (1, false)] {
                let [_, arm, fore, hand] = self.joints[k].arms[usize::from(over)];
                let shoulder = now.bodies[k].pos[arm];
                // Where the arm comes down: shoulder blades, or the waist.
                let want = shoulder.y - if over { 0.10 } else { 0.24 } * self.builds[k].size;
                let (least, most) = if over { (0.42, 0.60) } else { (0.26, 0.46) };
                let height = |up: f32| self.builds[1 - k].shape.point(&now.bodies[1 - k], up, PI).0.y;
                self.level[k][n] = (0..=10).map(|i| least + (most - least) * 0.1 * i as f32).min_by(|a, b| (height(*a) - want).abs().total_cmp(&(height(*b) - want).abs())).unwrap_or(least);
                // Where a hand likes to lie: how far round, how its fingers
                // slant, how far it cups, and the elbow. From there each in
                // turn moves to where the arm is easiest and stays outside.
                let natural = if over { [2.85, -1.0, 0.0, 0.0] } else { [-2.75, -0.3, 0.0, 0.0] };
                let mut now_k = now.bodies[k].clone();
                let mut cost = |duo: &mut Self, v: [f32; 4]| {
                    (duo.round[k][n], duo.slant[k][n], duo.cup[k][n], duo.swing[k][n]) = (v[0], v[1], v[2], v[3]);
                    let aim = duo.wrap(k, over, &now.bodies).0;
                    let effort = duo.effort(k, usize::from(over), aim, &now.bodies[k], &mut now_k);
                    let mut inside = 0.0;
                    for (a, b, thick) in [(arm, fore, 0.046), (fore, hand, 0.034)] {
                        for i in 1..8 {
                            let p = now_k.pos[a].lerp(now_k.pos[b], i as f32 / 8.0);
                            inside += (thick * duo.builds[k].size - SOFT - duo.builds[1 - k].shape.gap(&now.bodies[1 - k], p)).max(0.0);
                        }
                    }
                    // Fingers lie on the back too, they do not stick out.
                    let off = (duo.tip_gap(k, usize::from(over), 0.25, &now_k, &now.bodies[1 - k]) - 0.01).max(0.0);
                    let odd: f32 = v.iter().zip(natural).zip([0.4, 0.3, 0.3, 0.12]).map(|((v, n), w)| w * (v - n).abs()).sum();
                    effort + 40.0 * inside + 25.0 * off + odd
                };
                let mut best = natural;
                let mut least = cost(self, best);
                for step in [1.0, 0.5, 0.25] {
                    for i in [3, 0, 1, 2, 3] {
                        let from = best;
                        for m in (-3..=3).filter(|m| *m != 0) {
                            let mut v = from;
                            v[i] += m as f32 * step * [0.16, 0.4, 0.3, 0.5][i];
                            v[0] = v[0].signum() * v[0].abs().clamp(2.0, 3.3);
                            v[2] = v[2].clamp(-0.7, 0.7);
                            let c = cost(self, v);
                            if c < least {
                                (least, best) = (c, v);
                            }
                        }
                    }
                }
                cost(self, best);
                // The fingers bend until they lie on the back.
                let bent = |i: i32| 0.1 + 0.02 * i as f32;
                self.lay[k][n] = (0..=20).map(bent).find(|c| self.tip_gap(k, usize::from(over), *c, &now_k, &now.bodies[1 - k]) < 0.008).unwrap_or(0.5);
            }
        }
    }

    // ---- holding hands ------------------------------------------------

    fn clasped(&self, k: usize, g: &[Globals; 2]) -> Aim {
        let shoulder = |k: usize| g[k].pos[self.joints[k].arms[k][1]];
        let mut at = 0.5 * (shoulder(0) + shoulder(1));
        // As low as the longer way down allows; the other bends the elbow.
        at.y = (0..2).map(|k| shoulder(k).y - 0.57 * self.builds[k].size).fold(f32::MIN, f32::max);
        let (_, yaw) = self.place(k);
        self.clasp_at(k, at + yaw * Vec3::Z * 0.03, yaw)
    }

    /// The first's left hand in front, palm back; the second's right hand
    /// behind it, palm ahead; the hands cross.
    fn clasp_at(&self, k: usize, at: Vec3, yaw: Quat) -> Aim {
        let s = if k == 0 { 1.0 } else { -1.0 };
        self.palm_on(k, k, at, yaw * Vec3::new(-0.5, 0.0, -0.85) * s, yaw * Vec3::new(0.35 * s, -1.0, 0.12), yaw * Vec3::new(0.35 * s, 0.0, -1.0))
    }

    // ---- words --------------------------------------------------------

    fn heat(&self) -> f32 {
        if self.kind == Kind::Argue { 1.0 } else { 0.0 }
    }

    /// Seconds one gesture lasts.
    fn slot(&self) -> f32 {
        if self.kind == Kind::Argue { 1.05 } else { 1.6 }
    }

    fn dice(&self, a: u32, b: u32) -> f32 {
        let mut x = self.seed.wrapping_mul(0x9E37_79B9) ^ a.wrapping_mul(0x85EB_CA6B) ^ b.wrapping_mul(0xC2B2_AE35);
        x ^= x >> 15;
        x = x.wrapping_mul(0x2C1B_3C6D);
        x ^= x >> 12;
        x = x.wrapping_mul(0x297A_2D39);
        ((x ^ (x >> 15)) & 0xFFFF) as f32 / 65535.0
    }

    /// Who speaks in gesture number `n`: turns of three, or two in a fight.
    fn turn(&self, n: u32) -> usize {
        let long = if self.kind == Kind::Argue { 2 } else { 3 };
        ((n / long + self.seed) % 2) as usize
    }

    /// Gesture number and how far the hands are over to it from the last.
    fn beat_of(&self, t: f32) -> (u32, f32) {
        let u = t.max(0.0) / self.slot();
        let quick = if self.kind == Kind::Argue { 0.46 } else { 0.48 };
        (u as u32, ease(u.fract() / quick))
    }

    fn speaker(&self, t: f32) -> usize {
        self.turn(self.beat_of(t).0)
    }

    /// How much person `k` has the word.
    fn word(&self, k: usize, t: f32) -> f32 {
        let (n, s) = self.beat_of(t);
        let has = |n: u32| f32::from(u8::from(self.turn(n) == k));
        let last = if n == 0 { 0.5 } else { has(n - 1) };
        (last + (has(n) - last) * s) * self.share(t, 0.0, 1.0)
    }

    /// The stress in the words: 0..1.
    fn beat(&self, t: f32) -> f32 {
        let hz = if self.kind == Kind::Argue { 2.3 } else { 1.5 };
        (t * PI * hz).sin().powi(2)
    }

    fn sign(&self, k: usize, hand: usize, n: u32) -> Sign {
        let d = self.dice(2 * n + k as u32, 1);
        // Mostly the right hand; both for the big ones.
        let both = self.dice(2 * n + k as u32, 2) < 0.4;
        let main = hand == 1;
        if self.turn(n) == k {
            if self.kind == Kind::Argue {
                match d {
                    d if d < 0.30 => if main { Sign::Jab } else { Sign::Rest },
                    d if d < 0.55 => Sign::Thrown,
                    d if d < 0.80 => Sign::Chop,
                    _ => if main { Sign::Away } else { Sign::Rest },
                }
            } else if main || both {
                match d {
                    d if d < 0.45 => Sign::Offer,
                    d if d < 0.75 => Sign::Chop,
                    _ => Sign::Open,
                }
            } else {
                Sign::Rest
            }
        } else if self.kind == Kind::Argue && d < 0.5 {
            // Not my fault.
            Sign::Shrug
        } else {
            Sign::Rest
        }
    }

    fn speech(&self, k: usize, hand: usize, t: f32, g: &[Globals; 2]) -> ([Aim; 2], f32, Fingers) {
        let (n, s) = self.beat_of(t);
        let was = if n == 0 { Sign::Rest } else { self.sign(k, hand, n - 1) };
        let is = self.sign(k, hand, n);
        // Words land with a small stroke.
        let live = was.live() + (is.live() - was.live()) * s;
        let stroke = live * self.beat(t) * (0.030 + 0.035 * self.heat());
        let (_, yaw) = self.place(k);
        let aims = [was, is].map(|sign| {
            let aim = self.gesture(k, hand, sign, g);
            Aim { wrist: aim.wrist + yaw * Vec3::new(0.0, -stroke, 0.35 * stroke), ..aim }
        });
        let (a, b) = (was.fingers(), is.fingers());
        (aims, s, Fingers { curl: a.curl + (b.curl - a.curl) * s, point: a.point + (b.point - a.point) * s, clasp: 0.0 })
    }

    fn gesture(&self, k: usize, hand: usize, sign: Sign, g: &[Globals; 2]) -> Aim {
        let j = &self.joints[k];
        let s = if hand == 0 { 1.0 } else { -1.0 };
        let chest = g[k].rot[j.trunk[3]];
        let v = |a: [f32; 3]| chest * Vec3::new(a[0] * s, a[1], a[2]);
        let (at, fingers, palm, pole) = sign.shape();
        let b = &self.builds[k];
        let r = b.palms[hand];
        let square = |a: Vec3, b: Vec3| b.reject_from_normalized(a).normalize_or(a.any_orthonormal_vector());
        let (f, rf) = (v(fingers).normalize(), r.fingers.normalize());
        let turn = basis(rf, square(rf, r.faces), f, square(f, v(palm)));
        let aim = Aim { wrist: g[k].pos[j.arms[hand][1]] + v(at) * b.size, turn, pole: v(pole), palm: 0.0 };
        self.swung(k, hand, aim, self.habits[k][hand][sign as usize], &g[k])
    }

    // ---- arms and legs ------------------------------------------------

    /// The arm at the first aim, then so much of the way to each of the next.
    /// It goes there in its joints: what is easy at both ends is easy between.
    fn arm_along(&self, k: usize, hand: usize, way: &[(Aim, f32)], g: &mut Globals) {
        let arm = self.joints[k].arms[hand];
        let sk = &self.builds[k].sk;
        let turns = |g: &Globals| arm.map(|j| sk.parents[j].map_or(g.rot[j], |up| g.rot[up].inverse() * g.rot[j]));
        let from = g.clone();
        let mut now: Option<[Quat; 4]> = None;
        for (i, (aim, share)) in way.iter().enumerate() {
            // Nothing is worked out that does not show.
            if way[i + 1..].iter().any(|w| w.1 >= 1.0) || (i > 0 && *share <= 0.0) {
                continue;
            }
            g.clone_from(&from);
            self.arm(k, hand, *aim, g);
            let there = turns(g);
            now = Some(now.map_or(there, |was| std::array::from_fn(|i| match &self.rules[k].rules[arm[i]] {
                // Elbow and wrist by fold, lean and twist: those have ends.
                Some(rule) if i > 1 => {
                    let (a, b) = (rule.read(was[i]), rule.read(there[i]));
                    rule.write(std::array::from_fn(|n| a[n] + (b[n] - a[n]) * share.min(1.0)))
                }
                _ => was[i].slerp(there[i], share.min(1.0)),
            })));
        }
        if let Some(now) = now {
            for (j, turn) in arm.into_iter().zip(now) {
                let up = sk.parents[j].map_or(Quat::IDENTITY, |up| g.rot[up]);
                self.set(k, j, up * turn, g);
            }
        }
    }

    fn arm(&self, k: usize, hand: usize, aim: Aim, g: &mut Globals) {
        let s = if hand == 0 { 1.0 } else { -1.0 };
        let [collar, arm, fore, wrist] = self.joints[k].arms[hand];
        let rules = &self.rules[k];
        let ease = |j: usize, q: Quat| rules.rules[j].map_or(q, |r| r.ease(q));
        let palm = self.builds[k].palms[hand].at * aim.palm;
        let spot = aim.wrist + aim.turn * palm;
        let mut to = aim.wrist;
        for _ in 0..5 {
            self.limb(k, [arm, fore, wrist], to, aim.pole, Vec3::X * s, Vec3::NEG_Z, g);
            // The collar bone helps, and what hurts gives way.
            rules.reach(g, &[collar, arm, fore], wrist, to, &[]);
            // The forearm turns with the hand, as far as it goes, and the
            // wrist does the rest, as far as it goes.
            let twist = turn_about(g.rot[fore].inverse() * aim.turn, Vec3::X);
            let q = g.rot[arm] * ease(fore, g.rot[arm].inverse() * g.rot[fore] * Quat::from_rotation_x(twist));
            self.set(k, fore, q, g);
            let q = g.rot[fore] * ease(wrist, g.rot[fore].inverse() * aim.turn);
            self.set(k, wrist, q, g);
            // The palm stays where it should be.
            to = spot - g.rot[wrist] * palm;
            if to.distance(g.pos[wrist]) < 5e-4 {
                break;
            }
        }
        let keep = to - g.pos[wrist];
        if keep.length() > 5e-4 {
            rules.reach(g, &[collar, arm, fore], wrist, to, &[]);
            let q = g.rot[fore] * ease(wrist, g.rot[fore].inverse() * aim.turn);
            self.set(k, wrist, q, g);
        }
    }

    /// Two bones to `target`, the middle joint towards `pole`. `bone` is the
    /// way they point at rest, `out` the side the middle joint is on. The
    /// last bit of reach is eased into, so nothing snaps straight.
    #[allow(clippy::too_many_arguments)]
    fn limb(&self, k: usize, [a, b, c]: [usize; 3], target: Vec3, pole: Vec3, bone: Vec3, out: Vec3, g: &mut Globals) {
        let sk = &self.builds[k].sk;
        let (la, lb) = (sk.offsets[b].length(), sk.offsets[c].length());
        let to = target - g.pos[a];
        let d = to.length().max(1e-3);
        let (soft, rest) = ((la + lb) * 0.975, (la + lb) * 0.024);
        let long = if d > soft { soft + rest * (1.0 - (-(d - soft) / rest).exp()) } else { d.max((la - lb).abs() + 0.05) };
        let dir = to / d;
        let side = pole.reject_from_normalized(dir).normalize_or(dir.any_orthonormal_vector());
        let cos = ((la * la + long * long - lb * lb) / (2.0 * la * long)).clamp(-1.0, 1.0);
        let mid = dir * (la * cos) + side * (la * (1.0 - cos * cos).sqrt());
        let (up, low) = (mid.normalize(), (dir * long - mid).normalize());
        let away = |d: Vec3| side.reject_from_normalized(d).normalize_or(d.any_orthonormal_vector());
        self.set(k, a, basis(bone, out, up, away(up)), g);
        self.set(k, b, basis(bone, out, low, away(low)), g);
    }
}

/// Joins the hands of two people who are moved by something else: they walk
/// side by side, the second on the left of the first. `bodies` are their
/// poses in the world, `yaw` the way they go, `share` 0 leaves the arms, 1
/// holds hands. The hands swing with the arms as far as both let them.
/// Gives the fingers of the first's left and the second's right hand.
pub fn join_hands(duo: &Duo, bodies: &mut [Globals; 2], yaw: f32, share: f32) -> Fingers {
    let share = ease(share);
    let yaw = Quat::from_rotation_y(yaw);
    let shoulder = |k: usize| bodies[k].pos[duo.joints[k].arms[k][1]];
    let ahead = |k: usize| (yaw.inverse() * (bodies[k].pos[duo.joints[k].arms[k][3]] - shoulder(k))).z;
    let mut at = 0.5 * (shoulder(0) + shoulder(1));
    let swing = (0.5 * (ahead(0) + ahead(1))).clamp(-0.12, 0.22);
    at.y = (0..2).map(|k| shoulder(k).y - (0.57 - swing * swing) * duo.builds[k].size).fold(f32::MIN, f32::max);
    let at = at + yaw * Vec3::Z * (0.03 + swing);
    for k in 0..2 {
        let [_, arm, fore, hand] = duo.joints[k].arms[k];
        let g = &mut bodies[k];
        let mid = g.pos[arm].midpoint(g.pos[hand]);
        let now = Aim { wrist: g.pos[hand], turn: g.rot[hand], pole: (g.pos[fore] - mid).normalize_or(yaw * Vec3::NEG_Z), palm: 0.0 };
        let held = duo.swung(k, k, duo.clasp_at(k, at, yaw), duo.held[k], g);
        duo.arm(k, k, now.toward(held, share), g);
    }
    Fingers { curl: 0.28 * (1.0 - share), point: 0.0, clasp: ease((share - 0.8) / 0.2) }
}

/// What a hand says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sign {
    Rest,
    Hello,
    /// Palm up, in front.
    Offer,
    /// Both sides of a thing.
    Chop,
    /// Out and open.
    Open,
    /// A finger at somebody.
    Jab,
    /// Hands thrown up.
    Thrown,
    /// Out of my sight.
    Away,
    Shrug,
    /// Arms open for a hug: round the waist, over the shoulder.
    Wide,
    High,
}

const SIGNS: usize = 11;

impl Sign {
    const ALL: [Self; SIGNS] = [Self::Rest, Self::Hello, Self::Offer, Self::Chop, Self::Open, Self::Jab, Self::Thrown, Self::Away, Self::Shrug, Self::Wide, Self::High];

    /// Wrist from the shoulder, way of the fingers, way of the palm, way of
    /// the elbow: out to the hand's own side, up, ahead.
    fn shape(self) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3]) {
        match self {
            Self::Rest => ([0.075, -0.515, 0.045], [-0.05, -1.0, 0.16], [-1.0, 0.0, -0.25], [0.35, 0.0, -1.0]),
            Self::Hello => ([0.15, 0.13, 0.20], [0.10, 1.0, 0.05], [0.0, -0.05, 1.0], [0.75, -1.0, -0.1]),
            Self::Offer => ([-0.01, -0.26, 0.33], [0.05, 0.12, 1.0], [-0.35, 1.0, 0.0], [0.5, -1.0, -0.5]),
            Self::Chop => ([-0.02, -0.20, 0.34], [-0.10, 0.20, 1.0], [-1.0, 0.15, 0.0], [0.6, -1.0, -0.4]),
            Self::Open => ([0.13, -0.24, 0.29], [0.45, 0.15, 1.0], [-0.35, 1.0, 0.15], [0.6, -1.0, -0.5]),
            Self::Jab => ([-0.06, -0.10, 0.40], [-0.08, 0.10, 1.0], [-0.45, -1.0, 0.0], [0.8, -1.0, -0.2]),
            Self::Thrown => ([0.20, 0.02, 0.30], [0.35, 0.85, 0.55], [-0.35, 0.45, -0.6], [0.6, -1.0, -0.3]),
            Self::Away => ([0.24, -0.08, 0.34], [0.75, 0.10, 0.75], [0.4, -1.0, 0.2], [0.7, -1.0, -0.3]),
            Self::Shrug => ([0.17, -0.27, 0.25], [0.75, 0.05, 0.75], [-0.15, 1.0, 0.2], [0.35, -1.0, -0.8]),
            Self::Wide => ([0.17, -0.27, 0.34], [0.15, 0.05, 1.0], [-1.0, 0.25, 0.1], [1.0, -0.6, -0.3]),
            Self::High => ([0.13, 0.03, 0.42], [0.10, 0.30, 1.0], [-1.0, -0.35, 0.1], [1.0, -0.5, -0.2]),
        }
    }

    fn fingers(self) -> Fingers {
        let (curl, point) = match self {
            Self::Rest => (0.28, 0.0),
            Self::Hello => (0.08, 0.0),
            Self::Jab => (0.85, 1.0),
            Self::Thrown | Self::Open | Self::Shrug => (0.15, 0.0),
            _ => (0.2, 0.0),
        };
        Fingers { curl, point, clasp: 0.0 }
    }

    /// How much it moves with the words.
    fn live(self) -> f32 {
        match self {
            Self::Rest => 0.0,
            Self::Shrug | Self::Away => 0.3,
            Self::Jab => 1.2,
            _ => 1.0,
        }
    }
}

/// 0 to 1 without a jolt at either end.
fn ease(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
}

/// The turn that takes two directions at right angles to two others.
fn basis(a: Vec3, b: Vec3, to_a: Vec3, to_b: Vec3) -> Quat {
    let m = Mat3::from_cols(a, b, a.cross(b));
    Quat::from_mat3(&(Mat3::from_cols(to_a, to_b, to_a.cross(to_b)) * m.transpose())).normalize()
}

/// How far a turn goes about one axis.
fn turn_about(q: Quat, axis: Vec3) -> f32 {
    wrap_pi(2.0 * q.xyz().dot(axis).atan2(q.w))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAIRS: [[f32; 2]; 4] = [[1.75, 1.75], [1.84, 1.66], [1.62, 1.80], [1.70, 1.58]];

    fn each(mut f: impl FnMut(&Duo, f32, &Together)) {
        let mut now = Together::default();
        for kind in Kind::ALL {
            for (i, pair) in PAIRS.into_iter().enumerate() {
                let duo = Duo::new(kind, pair.map(Build::plain), i as u32);
                for n in 0..=(duo.seconds() * 30.0) as usize {
                    let t = n as f32 / 30.0;
                    duo.at(t, &mut now);
                    f(&duo, t, &now);
                }
            }
        }
    }

    /// The worst of everything that went too far.
    #[derive(Default)]
    struct Worst(std::collections::BTreeMap<String, (f32, f32)>);

    impl Worst {
        fn over(&mut self, v: f32, most: f32, t: f32, what: impl Fn() -> String) {
            if v > most {
                let w = self.0.entry(what()).or_insert((v, t));
                if v > w.0 {
                    *w = (v, t);
                }
            }
        }

        fn none(&self) {
            assert!(self.0.is_empty(), "{:#?}", self.0);
        }
    }

    #[test]
    fn nothing_jumps_and_feet_stay_put() {
        let mut last: Option<(Kind, Together)> = None;
        let mut bad = Worst::default();
        each(|duo, t, now| {
            if let Some((_, was)) = last.as_ref().filter(|(k, _)| *k == duo.kind && t > 0.0) {
                for k in 0..2 {
                    for (j, (a, b)) in was.bodies[k].pos.iter().zip(&now.bodies[k].pos).enumerate() {
                        let v = a.distance(*b) * 30.0;
                        bad.over(v, 4.5, t, || format!("{:?} speed of {}", duo.kind, duo.builds[k].sk.names[j]));
                    }
                    if duo.kind != Kind::Hug {
                        for leg in duo.joints[k].legs {
                            assert!(was.bodies[k].pos[leg[2]].distance(now.bodies[k].pos[leg[2]]) < 2e-3, "{:?} a foot slides at {t}", duo.kind);
                        }
                    }
                }
            }
            last = Some((duo.kind, now.clone()));
        });
        bad.none();
    }

    #[test]
    fn joints_stay_easy() {
        let mut bad = Worst::default();
        each(|duo, t, now| {
            for k in 0..2 {
                for j in 0..duo.builds[k].sk.names.len() {
                    let p = duo.rules[k].pain(&now.bodies[k], j);
                    bad.over(p, 0.6, t, || format!("{:?} strain of {}", duo.kind, duo.builds[k].sk.names[j]));
                }
            }
        });
        bad.none();
    }

    #[test]
    fn hands_come_to_rest_on_the_partner_and_never_go_in() {
        let mut bad = Worst::default();
        each(|duo, t, now| {
            let palm = |k: usize, h: usize| {
                let w = duo.joints[k].arms[h][3];
                now.bodies[k].pos[w] + now.bodies[k].rot[w] * duo.builds[k].palms[h].at
            };
            for k in 0..2 {
                for h in 0..2 {
                    let gap = duo.builds[1 - k].shape.gap(&now.bodies[1 - k], palm(k, h));
                    bad.over(-gap, 0.010, t, || format!("{:?} hand {k}{h} inside", duo.kind));
                    if now.touching[k][h] {
                        let off = match duo.kind {
                            Kind::Hug => gap,
                            Kind::Handshake => palm(0, 1).distance(palm(1, 1)),
                            _ => palm(0, 0).distance(palm(1, 1)),
                        };
                        bad.over(off, 0.015, t, || format!("{:?} hand {k}{h} off", duo.kind));
                    }
                }
            }
        });
        bad.none();
    }

    #[test]
    fn bodies_touch_in_a_hug_but_do_not_mix() {
        for pair in PAIRS {
            let duo = Duo::new(Kind::Hug, pair.map(Build::plain), 0);
            let mut now = Together::default();
            let mut least = f32::INFINITY;
            for n in 0..(duo.seconds() * 20.0) as usize {
                duo.at(n as f32 / 20.0, &mut now);
                for p in duo.builds[0].shape.skin(&now.bodies[0]) {
                    least = least.min(duo.builds[1].shape.gap(&now.bodies[1], p));
                }
            }
            assert!((-0.015..0.01).contains(&least), "{pair:?}: {least}");
        }
    }

    #[test]
    fn leaving_early_does_not_jump() {
        for kind in Kind::ALL {
            let mut duo = Duo::new(kind, PAIRS[1].map(Build::plain), 3);
            let (mut a, mut b) = (Together::default(), Together::default());
            let t = duo.touch() + 0.8;
            duo.at(t, &mut a);
            duo.leave(t);
            duo.at(t, &mut b);
            for k in 0..2 {
                for (p, q) in a.bodies[k].pos.iter().zip(&b.bodies[k].pos) {
                    assert!(p.distance(*q) < 0.012, "{kind:?} jumps {}", p.distance(*q));
                }
            }
        }
    }

    #[test]
    fn the_way_out_of_the_skin_is_out() {
        let b = Build::plain(1.75);
        let g = Build::upright(&b.sk, b.size);
        for way in [0.0, 1.5, 3.0, -2.0] {
            let (p, out) = b.shape.point(&g, 0.4, way);
            assert!(b.shape.gap(&g, p + out * 0.05) > 0.03, "{way}");
        }
    }

    #[test]
    fn walkers_can_hold_hands() {
        let duo = Duo::new(Kind::HoldHands, PAIRS[1].map(Build::plain), 0);
        let mut now = Together::default();
        duo.at(0.0, &mut now);
        let mut g = now.bodies.clone();
        let f = join_hands(&duo, &mut g, 0.0, 1.0);
        assert!(f.clasp > 0.99);
        let palm = |k: usize| {
            let w = duo.joints[k].arms[k][3];
            g[k].pos[w] + g[k].rot[w] * duo.builds[k].palms[k].at
        };
        assert!(palm(0).distance(palm(1)) < 0.015);
    }
}
