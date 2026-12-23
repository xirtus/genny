// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Jiggle: flesh that lags, swings, settles and breathes, on every body.
//!
//! Fat and slack muscle are a soft layer on the bones. When the body speeds
//! up, stops or turns over, the layer comes after it. How fast it swings
//! follows from how thick it is: a layer of thickness `d`, shear stiffness
//! `G` and density `p` sways at `sqrt(G / p) / 4 d`, so a heavy belly rolls at
//! 2 or 3 Hz while a lean thigh only shivers. Tensed muscle is stiffer and
//! holds still. Breasts are not a layer: each hangs from the ribs as one mass
//! that swings, turns and stretches. The thickness comes from the person: their fat, spread the
//! way women and men carry it, and thickest where they differ most from a
//! lean copy of themselves.
//!
//! ```no_run
//! use foreplay_people::{Jiggle, JiggleDrive, Motion, Person, PersonRecipe};
//!
//! let hero = Person::new(&PersonRecipe::man(3, 1.78, 110.0)).unwrap();
//! let mut jiggle = Jiggle::new(&hero).unwrap();
//! let dt = 1.0 / 60.0;
//! for frame in 0..60 {
//!     let pose = Motion::Run.pose(&hero.anatomy, frame as f32 * dt);
//!     let mats = hero.bone_matrices(&pose).unwrap();
//!     let skin = hero.skin(&mats);
//!     let positions = jiggle.step(&mats, &skin, &JiggleDrive::default(), dt);
//!     # let _ = positions; // draw these, or hand them to LivingSkin::settle
//! }
//! ```
//!
//! Order each frame: pose, then muscles ([`crate::MuscleRig::bulge`]: add its
//! offsets to the skin and pass its tension), then Jiggle, then
//! [`crate::LivingSkin::settle`]. Flesh does not press against flesh or the
//! ground yet.

use crate::basis::Basis;
use crate::body_shape::BodyArea;
use crate::living::regions;
use crate::motion::Motion;
use crate::person::{Person, PersonError, PersonRecipe};
use bevy_math::{Mat3A, Quat, Vec3A};
use foreplay_anatomy::pose::{Affine, PoseSpec, Side};
use foreplay_skin::{BodyMotion, SkinRegion};

/// Seconds per tick; the result does not depend on the frame rate.
const TICK: f32 = 1.0 / 240.0;
const GRAVITY: Vec3A = Vec3A::new(0.0, -9.81, 0.0);
/// Stiffness over density, m^2/s^2, of fat and of slack muscle.
/// GUESS: 0.5 kPa and 2 kPa, inside the wide spread of published values.
const FAT: f32 = 0.55;
const MUSCLE: f32 = 2.0;
/// How much stiffer fully tensed muscle is. GUESS, elastography finds 5 to 15.
const TENSED: f32 = 9.0;
/// The breasts hang on the chest wall and swing as one mass each, not as a
/// layer. Swings per second for one that stands 5 cm off the ribs; deeper
/// ones are slower. GUESS, set to the loose side of what was measured
/// on the treadmill (vertical range about 44 mm running and 12 mm walking
/// without support, 14 to 34 mm running in sports tops, PMC6413842).
const HANG_HZ: f32 = 3.6;
/// How much of its movement is the whole breast sliding on the ribs; the rest
/// turns and stretches it about its root. GUESS.
const SLIDE: f32 = 0.6;
/// Skin stops a breast from below sooner than from above. GUESS.
const SKIN_STOP: f32 = 1.6;
/// Damping, as a share of what would stop any swing. GUESS.
const DAMPING: f32 = 0.3;
/// How much stiffer the front half's tie to the rest is. GUESS.
const TRAIL_STIFF: f32 = 4.0;
/// The same for the breasts. GUESS.
const HANG_DAMPING: f32 = 0.16;
/// Flesh resists being pressed or lifted off the bone more than sliding.
const PRESS: f32 = 3.0;
/// Nothing moves further than this share of the layer's own thickness.
const FAT_REACH: f32 = 0.8;
const MUSCLE_REACH: f32 = 0.2;

/// Dials; 1 is true to life, 0 is off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JiggleControls {
    /// How far flesh moves.
    pub amount: f32,
    /// How firm it is: 2 swings twice as fast and a quarter as far.
    pub firmness: f32,
    /// How deep the chest and belly breathe.
    pub breath: f32,
}

impl Default for JiggleControls {
    fn default() -> Self {
        Self {
            amount: 1.0,
            firmness: 1.0,
            breath: 1.0,
        }
    }
}

/// What the body is doing, besides its pose.
#[derive(Clone, Copy, Debug, Default)]
pub struct JiggleDrive<'a> {
    /// How tense the muscle under each vertex is, 0..1
    /// ([`crate::Bulge::tension`]). `None` is slack.
    pub tension: Option<&'a [f32]>,
    /// Breath and the rest, from [`foreplay_skin::Vitals::motion`].
    pub motion: BodyMotion,
}

/// One person's soft layer. Keeps its state between frames.
#[derive(Clone, Debug)]
pub struct Jiggle {
    pub controls: JiggleControls,
    fat: Vec<f32>,
    muscle: Vec<f32>,
    hangs: [Hang; 2],
    /// Extra stiffness from tight clothes.
    support: Vec<f32>,
    breath: Vec<f32>,
    normals: Vec<Vec3A>,
    rides: Vec<([u16; 4], [f32; 4])>,
    /// Neighbours of vertex `i`: `beside[from[i]..from[i + 1]]`.
    beside: Vec<(u32, f32)>,
    from: Vec<u32>,
    /// Down, seen from each bone when standing.
    stand: Vec<Vec3A>,
    /// Where the flesh is from the skin on the bones, and how fast it moves.
    off: Vec<Vec3A>,
    vel: Vec<Vec3A>,
    /// The skin last frame, how fast it went, and at the last tick.
    last: Vec<Vec3A>,
    speed: Vec<Vec3A>,
    pace: Vec<Vec3A>,
    left: f32,
    started: bool,
    out: Vec<[f32; 3]>,
}

/// One breast: a mass on a soft spring, and how much of its movement each
/// vertex takes.
#[derive(Clone, Debug, Default)]
struct Hang {
    share: Vec<(u32, f32)>,
    depth: f32,
    off: Vec3A,
    vel: Vec3A,
    /// The front half trails the whole: a second, lighter mass on the first.
    trail: Vec3A,
    trail_vel: Vec3A,
}

impl Hang {
    /// `depth` is how far the breasts stand off the chest at each vertex.
    fn new(depth: &[f32], rest: &[[f32; 3]], left: bool) -> Self {
        let mine = |i: usize| (rest[i][0] > 0.0) == left;
        let most = (0..depth.len()).filter(|&i| mine(i)).map(|i| depth[i]).fold(0.0, f32::max);
        if most < 0.008 {
            return Self::default();
        }
        // All of it rides along; only the rim is tied to the ribs.
        let share = |i: usize| {
            let s = (depth[i] / (0.35 * most)).min(1.0);
            // Fades out at the breastbone, where the two sides meet.
            s * s * (3.0 - 2.0 * s) * (rest[i][0].abs() / 0.025).min(1.0)
        };
        Self {
            share: (0..depth.len())
                .filter(|&i| mine(i) && depth[i] > 0.02 * most)
                .map(|i| (i as u32, share(i)))
                .collect(),
            depth: most,
            ..Self::default()
        }
    }

    /// Average of `v` over the breast.
    fn mean(&self, v: impl Fn(usize) -> Vec3A) -> Vec3A {
        let (sum, w) = self
            .share
            .iter()
            .fold((Vec3A::ZERO, 0.0), |(s, t), &(i, k)| (s + v(i as usize) * k, t + k));
        sum / f32::max(w, 1e-6)
    }

    /// Spring rate over mass, 1/s^2.
    fn stiffness(&self) -> f32 {
        (std::f32::consts::TAU * HANG_HZ).powi(2) * (0.05 / self.depth.max(0.01)).min(3.0)
    }

    /// One tick. `kick` is the chest's change of speed, `up` its upward side.
    fn tick(&mut self, kick: Vec3A, pull: Vec3A, up: Vec3A, out: Vec3A, firm: f32) {
        let k = self.stiffness() * firm;
        let reach = 1.4 * self.depth;
        let u = self.off;
        // Loose about rest, so small steps still show, and firm at the end.
        let tight = k * (0.8 + 2.0 * (u.length() / reach).powi(2));
        // Down against the skin, and into the ribs, it is stopped sooner.
        let low = u.dot(up).min(0.0) * (SKIN_STOP - 1.0) * tight;
        let inward = u.dot(out).min(0.0) * (PRESS - 1.0) * tight;
        let c = 2.0 * HANG_DAMPING * k.sqrt();
        let force = pull - u * tight - up * low - out * inward;
        let was = self.vel;
        self.vel = (self.vel + kick + force * TICK) / (1.0 + c * TICK);
        self.off = held(u + self.vel * TICK, reach);
        let force = pull - self.trail * (k * TRAIL_STIFF);
        let c = 2.0 * HANG_DAMPING * (k * TRAIL_STIFF).sqrt();
        self.trail_vel = (self.trail_vel + kick - (self.vel - was) + force * TICK) / (1.0 + c * TICK);
        self.trail = held(self.trail + self.trail_vel * TICK, 0.4 * reach);
    }

    /// Adds this breast's swing to `add`: it slides on the ribs, turns about
    /// its root and stretches or squashes, keeping its volume.
    fn swing(&self, ahead: f32, at: &[Vec3A], out: &[Vec3A], add: &mut [Vec3A]) {
        if self.share.is_empty() {
            return;
        }
        let long = self.depth + 0.03;
        let axis = self.mean(|i| out[i]).normalize_or(Vec3A::Z);
        let root = self.mean(|i| at[i]) - axis * long;
        let off = self.off + self.vel * ahead;
        let slide = off * SLIDE;
        let tip = axis * long + off - slide;
        let trail = self.trail + self.trail_vel * ahead;
        let stretch = (tip.length() / long).clamp(0.6, 1.6);
        let turn = Quat::from_rotation_arc(axis.into(), tip.normalize_or(axis).into());
        for &(i, k) in &self.share {
            let r = at[i as usize] - root;
            let along = axis * axis.dot(r);
            // How far forward it is: the front trails most.
            let front = (axis.dot(r) / long).clamp(0.0, 1.0);
            let swing = turn * (along * stretch + (r - along) / stretch.sqrt()) - r;
            add[i as usize] += (slide + swing + trail * (front * front)) * k;
        }
    }
}

/// Millimetres of fat under the skin of an ordinary woman and man, and of
/// muscle over the bone. GUESS: rounded by us from the usual skinfold and
/// ultrasound sites; only the proportions matter, the total is set by the
/// person's own fat.
fn typical(r: SkinRegion) -> [f32; 3] {
    match r {
        SkinRegion::Scalp | SkinRegion::Forehead => [0.0, 0.0, 0.0],
        SkinRegion::Face => [5.0, 4.0, 0.0],
        SkinRegion::Neck => [5.0, 5.0, 8.0],
        SkinRegion::Shoulders => [10.0, 7.0, 20.0],
        SkinRegion::Chest => [12.0, 8.0, 14.0],
        SkinRegion::Belly => [26.0, 20.0, 6.0],
        SkinRegion::UpperBack => [12.0, 11.0, 14.0],
        SkinRegion::LowerBack => [18.0, 16.0, 18.0],
        SkinRegion::UpperArms => [14.0, 6.0, 22.0],
        SkinRegion::Forearms => [5.0, 3.0, 15.0],
        SkinRegion::Hands => [1.0, 1.0, 0.0],
        SkinRegion::Hips => [32.0, 18.0, 40.0],
        SkinRegion::Thighs => [22.0, 10.0, 42.0],
        SkinRegion::Knees => [8.0, 5.0, 3.0],
        SkinRegion::Calves => [10.0, 5.0, 32.0],
        SkinRegion::Feet => [2.0, 2.0, 0.0],
    }
}

/// Fat as a share of the body. The everyday people of
/// [`PersonRecipe::woman`] and [`PersonRecipe::man`] all name one ordinary
/// share, so theirs follows their weight (1.2 % for each point of body mass
/// index, Deurenberg 1991).
#[must_use]
pub fn fat_share(r: &PersonRecipe) -> f32 {
    let more = match r.mass_kg {
        Some(kg) if r.measured > 0.0 => 0.012 * (kg / r.height_m.powi(2) - 22.5),
        _ => 0.0,
    };
    (r.body_fat + more).clamp(0.05, 0.6)
}

fn vec(p: &[f32; 3]) -> Vec3A {
    Vec3A::from_array(*p)
}

fn turn(m: &Affine) -> Mat3A {
    let c = |k: usize| Vec3A::new(m[0][k], m[1][k], m[2][k]);
    Mat3A::from_cols(c(0), c(1), c(2))
}

impl Jiggle {
    /// The soft layer of `person`. Builds a lean copy of them to see where
    /// their fat is, so it costs as much as [`Person::new`].
    ///
    /// # Errors
    /// If the lean copy cannot be built.
    pub fn new(person: &Person) -> Result<Self, PersonError> {
        let basis = Basis::builtin();
        let r = &person.recipe;
        let rest = &person.body.rest_positions;
        let n = rest.len();
        let normals: Vec<Vec3A> = crate::body_shape::normals(rest, &basis.triangles).iter().map(vec).collect();
        let (beside, from) = neighbours(rest, &basis.triangles);
        let even = |v: &mut Vec<f32>, rounds: usize| {
            for _ in 0..rounds {
                *v = (0..n)
                    .map(|i| {
                        let near = &beside[from[i] as usize..from[i + 1] as usize];
                        let sum: f32 = near.iter().map(|x| v[x.0 as usize]).sum();
                        0.5 * v[i] + 0.5 * sum / near.len().max(1) as f32
                    })
                    .collect();
            }
        };

        // The same bones and muscles with little fat.
        let share = fat_share(r);
        let mass = person.mass_kg;
        let lean_share = (0.12 - 0.05 * r.sex).min(share);
        let mut lean = *r;
        lean.body_fat = (r.body_fat - (share - lean_share)).max(0.05);
        lean.mass_kg = Some(mass * (1.0 - share) / (1.0 - lean_share));
        let lean = Person::new(&lean)?;
        let mut extra: Vec<f32> = (0..n)
            .map(|i| (vec(&rest[i]) - vec(&lean.body.rest_positions[i])).dot(normals[i]).max(0.0))
            .collect();
        let scale = person.height_m / crate::body_shape::MEAN_HEIGHT;
        let bust = crate::body_form::breast_depth(1.0 - r.sex.clamp(0.0, 1.0), r.body.get(BodyArea::Bust));
        let mut bust: Vec<f32> = bust.iter().map(|b| b * scale).collect();
        let place = regions(basis);
        let still = |i: usize| typical(place[i])[0] == 0.0 || matches!(place[i], SkinRegion::Hands | SkinRegion::Feet | SkinRegion::Face);
        extra.iter_mut().enumerate().filter(|(i, _)| still(*i)).for_each(|(_, e)| *e = 0.0);
        let mut usual: Vec<f32> = place
            .iter()
            .map(|&p| {
                let t = typical(p);
                (t[0] + (t[1] - t[0]) * r.sex) * 0.001
            })
            .collect();
        let mut muscle: Vec<f32> = (0..n)
            .map(|i| {
                // The shin is bare bone in front.
                let bare = if place[i] == SkinRegion::Calves && normals[i].z > 0.2 { 0.15 } else { 1.0 };
                typical(place[i])[2] * 0.001 * bare * r.muscle.clamp(0.4, 1.8)
            })
            .collect();
        even(&mut extra, 6);
        // Weight on the body is weight on the breasts as well.
        let most = bust.iter().copied().fold(1e-6, f32::max);
        bust.iter_mut().zip(&extra).for_each(|(b, e)| *b += 0.5 * e * (*b / most) * (1.0 - r.sex.clamp(0.0, 1.0)));
        even(&mut bust, 4);
        let hangs = [true, false].map(|left| Hang::new(&bust, rest, left));
        even(&mut usual, 12);
        even(&mut muscle, 12);

        // About four fifths of all fat lies under the skin.
        let mut area = vec![0.0f32; n];
        for t in &basis.triangles {
            let [a, b, c] = t.map(|i| vec(&rest[i as usize]));
            let s = (b - a).cross(c - a).length() / 6.0;
            t.iter().for_each(|&i| area[i as usize] += s);
        }
        let volume = |v: &[f32]| v.iter().zip(&area).map(|(d, a)| d * a).sum::<f32>();
        let want = 0.8 * share * mass / 920.0;
        let (e, u) = (volume(&extra), volume(&usual));
        let k = ((want - e) / u).max(0.25);
        let j = ((want - k * u) / e.max(1e-6)).clamp(0.0, 1.0);
        let fat: Vec<f32> = (0..n).map(|i| k * usual[i] + j * extra[i]).collect();

        let stand = person
            .bone_matrices(&Motion::Idle.pose(&person.anatomy, 0.0))?
            .iter()
            .map(|m| turn(m).transpose() * GRAVITY)
            .collect();
        let zero = vec![Vec3A::ZERO; n];
        Ok(Self {
            controls: JiggleControls::default(),
            fat,
            muscle,
            hangs,
            support: vec![0.0; n],
            breath: breath_field(person),
            normals,
            rides: person
                .body
                .bones
                .iter()
                .zip(&person.body.weights)
                .map(|(b, w)| (std::array::from_fn(|k| b[k] as u16), std::array::from_fn(|k| w[k])))
                .collect(),
            beside,
            from,
            stand,
            off: zero.clone(),
            vel: zero.clone(),
            last: zero.clone(),
            speed: zero.clone(),
            pace: zero,
            left: 0.0,
            started: false,
            out: vec![[0.0; 3]; n],
        })
    }

    /// Fat under each vertex, metres.
    #[must_use]
    pub fn fat(&self) -> &[f32] {
        &self.fat
    }

    /// Swings per second of the flesh at a vertex when its muscle is slack.
    #[must_use]
    pub fn frequency(&self, vertex: usize) -> f32 {
        self.stiffness(vertex, 0.0).sqrt() / std::f32::consts::TAU
    }

    /// Tight clothes: where `cover` is above 0, flesh is held `hold` times as
    /// firmly on top of its own (1.5 is a good sports top).
    pub fn wear(&mut self, cover: &[f32], hold: f32) {
        for (s, c) in self.support.iter_mut().zip(cover) {
            *s = if *c > 0.0 { hold.max(0.0) } else { 0.0 };
        }
    }

    /// Starts over with settled flesh, for a cut or a teleport.
    pub fn reset(&mut self) {
        self.started = false;
    }

    /// Spring rate over mass, 1/s^2: the fat and the muscle under it give way
    /// one after the other.
    fn stiffness(&self, i: usize, tension: f32) -> f32 {
        let (f, m) = (self.fat[i], self.muscle[i]);
        let give = f * f / FAT + m * m / (MUSCLE * (1.0 + TENSED * tension.clamp(0.0, 1.0)));
        let own = std::f32::consts::FRAC_PI_2.powi(2) / give.max(1e-6);
        own * (1.0 + self.support[i]) * self.controls.firmness.max(0.05).powi(2)
    }

    /// Moves the flesh on by `dt` seconds. `mats` are the pose's bone matrices
    /// and `skin` the skin they give, in the world, with any muscle bulge
    /// already added. Returns where the skin is now.
    pub fn step(&mut self, mats: &[Affine], skin: &[[f32; 3]], drive: &JiggleDrive, dt: f32) -> &[[f32; 3]] {
        let n = self.fat.len();
        assert_eq!(skin.len(), n, "skin of another body");
        let turns: Vec<Mat3A> = mats.iter().map(turn).collect();
        // What gravity does beyond standing upright, which the shape has.
        let tilt: Vec<Vec3A> = turns.iter().zip(&self.stand).map(|(t, s)| GRAVITY - *t * *s).collect();
        let ride = |i: usize| self.rides[i].0.iter().map(|b| *b as usize).zip(self.rides[i].1).filter(|x| x.1 > 0.0);
        let out: Vec<Vec3A> = (0..n)
            .map(|i| ride(i).map(|(b, w)| turns[b] * self.normals[i] * w).sum::<Vec3A>().normalize_or(Vec3A::Y))
            .collect();
        let up: Vec<Vec3A> = (0..n).map(|i| ride(i).map(|(b, w)| turns[b] * Vec3A::Y * w).sum()).collect();
        let pull: Vec<Vec3A> = (0..n).map(|i| ride(i).map(|(b, w)| tilt[b] * w).sum()).collect();
        let air = self.controls.breath * drive.motion.breath;
        let goal: Vec<Vec3A> = (0..n).map(|i| vec(&skin[i]) + out[i] * (self.breath[i] * air)).collect();
        let tense = |i: usize| drive.tension.and_then(|t| t.get(i)).copied().unwrap_or(0.0);
        let stiff: Vec<f32> = (0..n).map(|i| self.stiffness(i, tense(i))).collect();
        let reach: Vec<f32> = (0..n)
            .map(|i| FAT_REACH * self.fat[i] + MUSCLE_REACH * self.muscle[i] * (1.0 - 0.8 * tense(i).clamp(0.0, 1.0)) + 1e-4)
            .collect();

        // Nobody goes 60 m/s from one frame to the next: that is a cut.
        let far = |i: usize| (goal[i] - self.last[i]).length();
        let cut = !self.started || !(1e-6..=0.25).contains(&dt) || far(0).min(far(n / 2)) > 60.0 * dt;
        if cut {
            if !self.started || dt != 0.0 {
                for i in 0..n {
                    self.off[i] = held(pull[i] / stiff[i], reach[i]);
                    (self.vel[i], self.speed[i], self.pace[i]) = (Vec3A::ZERO, Vec3A::ZERO, Vec3A::ZERO);
                }
                for h in &mut self.hangs {
                    h.off = h.mean(|i| pull[i]) / h.stiffness();
                    h.off = held(h.off, h.depth);
                    h.vel = Vec3A::ZERO;
                    (h.trail, h.trail_vel) = (Vec3A::ZERO, Vec3A::ZERO);
                }
                (self.left, self.started) = (0.0, true);
            }
        } else {
            let speed: Vec<Vec3A> = (0..n).map(|i| (goal[i] - self.last[i]) / dt).collect();
            // What each breast feels: the ribs' speed at both ends of the frame.
            let firm: f32 = self.controls.firmness.max(0.05).powi(2);
            let mut hangs = std::mem::take(&mut self.hangs);
            let felt = hangs.each_ref().map(|h| {
                let held = h.mean(|i| Vec3A::splat(self.support[i])).x;
                (
                    h.mean(|i| self.speed[i]),
                    h.mean(|i| speed[i]),
                    h.mean(|i| pull[i]),
                    h.mean(|i| up[i]).normalize_or(Vec3A::Y),
                    h.mean(|i| out[i]).normalize_or(Vec3A::Z),
                    firm * (1.0 + held),
                    h.mean(|i| self.pace[i]),
                )
            });
            let mut paces = felt.map(|f| f.6);
            let mut at = TICK - self.left;
            let mut next = self.off.clone();
            while at <= dt + 1e-7 {
                // Between frames the speed goes evenly from the last to this.
                let s = (at / dt).min(1.0);
                for ((h, f), was) in hangs.iter_mut().zip(&felt).zip(&mut paces) {
                    let pace = f.0.lerp(f.1, s);
                    h.tick(*was - pace, f.2, f.3, f.4, f.5);
                    *was = pace;
                }
                for i in 0..n {
                    let pace = self.speed[i].lerp(speed[i], s);
                    let kick = self.pace[i] - pace;
                    self.pace[i] = pace;
                    let near = &self.beside[self.from[i] as usize..self.from[i + 1] as usize];
                    // Flesh pulls the flesh beside it along.
                    let (mut sum, mut w) = (Vec3A::ZERO, 0.0);
                    for &(j, k) in near {
                        sum += self.off[j as usize] * k;
                        w += k;
                    }
                    let (u, k) = (self.off[i], stiff[i]);
                    // Stretched flesh stiffens.
                    let k = k * (1.0 + 2.0 * (u.length() / reach[i]).powi(2));
                    let c = 2.0 * DAMPING * stiff[i].sqrt();
                    let lift = out[i] * out[i].dot(u) * (PRESS - 1.0) * k;
                    let force = pull[i] - u * (k + w) - lift + sum;
                    let v = (self.vel[i] + kick + force * TICK) / (1.0 + c * TICK + PRESS * k * TICK * TICK);
                    self.vel[i] = v;
                    next[i] = u + v * TICK;
                    let kept = held(next[i], reach[i]);
                    if kept != next[i] {
                        self.vel[i] = (kept - u) / TICK;
                        next[i] = kept;
                    }
                }
                std::mem::swap(&mut self.off, &mut next);
                at += TICK;
            }
            self.left = dt - (at - TICK);
            self.speed = speed;
            self.hangs = hangs;
        }
        self.last = goal;

        // Flesh keeps its volume: where it gathers it stands out.
        let mut rise: Vec<f32> = (0..n)
            .map(|i| {
                let near = &self.beside[self.from[i] as usize..self.from[i + 1] as usize];
                let (mut gather, mut w) = (0.0, 0.0);
                for &(j, _) in near {
                    let e = self.last[j as usize] - self.last[i];
                    gather -= (self.off[j as usize] - self.off[i]).dot(e) / e.length_squared().max(1e-8);
                    w += 1.0;
                }
                gather * 2.0 / f32::max(w, 1.0)
            })
            .collect();
        for _ in 0..3 {
            rise = (0..n)
                .map(|i| {
                    let near = &self.beside[self.from[i] as usize..self.from[i + 1] as usize];
                    let sum: f32 = near.iter().map(|x| rise[x.0 as usize]).sum();
                    0.4 * rise[i] + 0.6 * sum / near.len().max(1) as f32
                })
                .collect();
        }
        let mut swung = vec![Vec3A::ZERO; n];
        for h in &self.hangs {
            h.swing(self.left, &self.last, &out, &mut swung);
        }
        for i in 0..n {
            let swell = 0.5 * self.fat[i] * rise[i].clamp(-0.4, 0.4);
            let move_ = self.off[i] + self.vel[i] * self.left + out[i] * swell + swung[i];
            self.out[i] = (self.last[i] + move_ * self.controls.amount).to_array();
        }
        &self.out
    }

    /// How far each vertex is from the skin on the bones, metres.
    #[must_use]
    pub fn offsets(&self) -> Vec<[f32; 3]> {
        self.out.iter().zip(&self.last).map(|(o, l)| (vec(o) - *l).to_array()).collect()
    }
}

/// `v`, no longer than `most`.
fn held(v: Vec3A, most: f32) -> Vec3A {
    v.clamp_length_max(most.max(1e-6))
}

/// Who lies beside whom, with the pull between them, 1/s^2.
fn neighbours(p: &[[f32; 3]], tris: &[[u32; 3]]) -> (Vec<(u32, f32)>, Vec<u32>) {
    let mut sets = vec![Vec::new(); p.len()];
    for t in tris {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            sets[a as usize].push(b);
            sets[b as usize].push(a);
        }
    }
    let (mut all, mut from) = (Vec::new(), vec![0]);
    for (i, s) in sets.iter_mut().enumerate() {
        s.sort_unstable();
        s.dedup();
        for &j in s.iter() {
            let d = (vec(&p[i]) - vec(&p[j as usize])).length_squared().max(1e-6);
            // A sheet of shear stiffness G: G / p times the second difference,
            // no stiffer than a tick can follow.
            all.push((j, (4.0 * FAT / d).min(0.8 / (TICK * TICK)) / s.len() as f32));
        }
        from.push(all.len() as u32);
    }
    (all, from)
}

/// How far a full breath pushes each vertex out, metres: the ribs in front
/// and at the sides, and the belly under them. GUESS, by eye.
#[must_use]
pub fn breath_field(person: &Person) -> Vec<f32> {
    let k = person.rest_height() / 1.7;
    let hump = |y: f32, c: f32, w: f32| 0.5 + 0.5 * (((y - c) / w).abs().min(1.0) * std::f32::consts::PI).cos();
    person
        .body
        .rest_positions
        .iter()
        .map(|q| {
            let (x, y, z) = (q[0].abs() / k, q[1] / k, q[2] / k);
            let trunk = ((0.19 - x) / 0.05).clamp(0.0, 1.0);
            let front = (0.55 + z * 5.0).clamp(0.15, 1.0);
            trunk * front * (0.013 * hump(y, 1.24, 0.22) + 0.009 * hump(y, 1.06, 0.16)) * k
        })
        .collect()
}

/// Lifts the ribs and shoulders with the breath and shakes the arms when the
/// person shivers. `time` in seconds; put it on a pose before skinning.
pub fn breathe(p: &mut PoseSpec, m: &BodyMotion, time: f32) {
    const X: [f32; 3] = [1.0, 0.0, 0.0];
    const Y: [f32; 3] = [0.0, 1.0, 0.0];
    const Z: [f32; 3] = [0.0, 0.0, 1.0];
    p.rotate("thoracic_8", X, -2.6 * m.breath);
    p.rotate("cervical_5", X, 1.8 * m.breath);
    let shake = |k: f32| m.tremor * (std::f32::consts::TAU * m.tremor_hz * time * (1.0 + 0.07 * k) + 2.0 * k).sin();
    for (i, s) in [Side::Left, Side::Right].into_iter().enumerate() {
        let i = i as f32;
        let up = if i == 0.0 { 1.0 } else { -1.0 };
        p.rotate_side("humerus", s, Z, up * (1.6 * m.breath + 1.3 * shake(1.0 + i)));
        p.rotate_side("humerus", s, X, shake(3.0 + i));
        p.rotate_side("ulna", s, Y, 1.6 * shake(5.0 + i));
        p.rotate_side("radius", s, Y, 1.6 * shake(5.0 + i));
    }
    p.rotate("thoracic_4", Y, 0.5 * shake(7.0));
    p.rotate("cervical_5", Y, 0.7 * shake(8.0));
}
