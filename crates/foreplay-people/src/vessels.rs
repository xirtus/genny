// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Limb vessels and nerves drawn on one person.
//!
//! The open scan behind [`crate::BodyScan`] has the vessels of the trunk but
//! none of the arms and legs. These follow the named courses from anatomy
//! books, as our own lines: a course is a list of stops, each a place along a
//! limb, a direction around it and a depth, so it lands right on every body.

use crate::inner_body::{Tissue, person_joints};
use crate::person::Rng;
use crate::{Person, PersonError};
use bevy_math::{Mat3, Quat, Vec3};
use std::collections::HashMap;

/// One vessel or nerve: a smooth line with a radius at every point, metres.
#[derive(Clone, Debug)]
pub struct Vessel {
    pub name: &'static str,
    /// On the person's left side.
    pub left: bool,
    /// [`Tissue::Artery`], [`Tissue::Vein`] or [`Tissue::Nerve`].
    pub tissue: Tissue,
    /// Runs right under the skin, where it can show and swell.
    pub surface: bool,
    pub points: Vec<Vec3>,
    pub radii: Vec<f32>,
}

impl Vessel {
    /// The vessel as a closed tube with `sides` around: positions, triangles.
    pub fn tube(&self, sides: usize) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let n = self.points.len();
        let (mut p, mut t) = (Vec::with_capacity(n * sides), Vec::new());
        let ahead = |i: usize| (self.points[(i + 1).min(n - 1)] - self.points[i.saturating_sub(1)]).normalize_or(Vec3::Y);
        let mut side = ahead(0).any_orthonormal_vector();
        for i in 0..n {
            let d = ahead(i);
            side = (side - d * side.dot(d)).normalize_or(d.any_orthonormal_vector());
            let up = d.cross(side);
            for k in 0..sides {
                let (s, c) = (k as f32 / sides as f32 * std::f32::consts::TAU).sin_cos();
                p.push(self.points[i] + (side * c + up * s) * self.radii[i]);
            }
            if i > 0 {
                let (a, b) = (((i - 1) * sides) as u32, (i * sides) as u32);
                for k in 0..sides as u32 {
                    let q = (k + 1) % sides as u32;
                    t.push([a + k, a + q, b + k]);
                    t.push([a + q, b + q, b + k]);
                }
            }
        }
        (p, t)
    }
}

/// Which stretch of a limb a stop is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum At {
    Arm,
    Forearm,
    Hand,
    Thigh,
    Shin,
    Foot,
    Neck,
    Head,
}

/// A stop: where, how far along (0..1), the direction around the limb in
/// degrees, and the depth: 1 is just under the skin, 0 the middle of the limb.
///
/// The direction is 0 to the front, 90 away from the body, 180 to the back,
/// 270 toward the body. From the wrist on, 0 is the palm and 90 the thumb.
type Stop = (At, f32, f32, f32);

struct Course {
    name: &'static str,
    tissue: Tissue,
    surface: bool,
    /// Radius at the two ends, millimetres.
    mm: [f32; 2],
    stops: &'static [Stop],
}

const fn course(name: &'static str, tissue: Tissue, surface: bool, mm: [f32; 2], stops: &'static [Stop]) -> Course {
    Course { name, tissue, surface, mm, stops }
}

use At::{Arm, Foot, Forearm, Hand, Head, Neck, Shin, Thigh};
use Tissue::{Artery, Nerve, Vein};

/// Medical names, from hand to heart and foot to heart for veins.
const COURSES: &[Course] = &[
    course("cephalic vein", Vein, true, [1.1, 2.0], &[
        (Hand, 0.55, 150.0, 1.0), (Hand, 0.1, 115.0, 1.0), (Forearm, 0.9, 100.0, 1.0), (Forearm, 0.6, 75.0, 1.0),
        (Forearm, 0.25, 55.0, 1.0), (Forearm, 0.02, 45.0, 1.0), (Arm, 0.85, 35.0, 1.0), (Arm, 0.55, 40.0, 1.0),
        (Arm, 0.3, 25.0, 1.0), (Arm, 0.1, 5.0, 1.0),
    ]),
    course("basilic vein", Vein, true, [1.1, 2.0], &[
        (Hand, 0.55, 215.0, 1.0), (Hand, 0.1, 245.0, 1.0), (Forearm, 0.85, 250.0, 1.0), (Forearm, 0.5, 270.0, 1.0),
        (Forearm, 0.15, 300.0, 1.0), (Arm, 0.92, 300.0, 1.0), (Arm, 0.7, 290.0, 0.95), (Arm, 0.5, 280.0, 0.7),
    ]),
    course("median cubital vein", Vein, true, [1.5, 1.8], &[
        (Forearm, 0.14, 50.0, 1.0), (Forearm, 0.05, 15.0, 1.0), (Arm, 0.96, 335.0, 1.0), (Arm, 0.86, 300.0, 1.0),
    ]),
    course("median antebrachial vein", Vein, true, [0.8, 1.3], &[
        (Forearm, 0.95, 350.0, 1.0), (Forearm, 0.6, 0.0, 1.0), (Forearm, 0.35, 8.0, 1.0), (Forearm, 0.12, 20.0, 1.0),
    ]),
    course("dorsal vein of the hand 1", Vein, true, [0.7, 1.0], &[(Hand, 0.98, 152.0, 1.0), (Hand, 0.75, 158.0, 1.0), (Hand, 0.5, 168.0, 1.0)]),
    course("dorsal vein of the hand 2", Vein, true, [0.7, 1.0], &[(Hand, 1.0, 175.0, 1.0), (Hand, 0.75, 172.0, 1.0), (Hand, 0.48, 180.0, 1.0)]),
    course("dorsal vein of the hand 3", Vein, true, [0.7, 1.0], &[(Hand, 0.98, 200.0, 1.0), (Hand, 0.72, 195.0, 1.0), (Hand, 0.5, 205.0, 1.0)]),
    course("dorsal venous arch of the hand", Vein, true, [1.0, 1.0], &[
        (Hand, 0.55, 150.0, 1.0), (Hand, 0.48, 170.0, 1.0), (Hand, 0.47, 190.0, 1.0), (Hand, 0.55, 215.0, 1.0),
    ]),
    course("great saphenous vein", Vein, true, [1.3, 2.6], &[
        (Foot, 0.6, 330.0, 1.0), (Foot, 0.15, 310.0, 1.0), (Shin, 0.92, 315.0, 1.0), (Shin, 0.6, 300.0, 1.0), (Shin, 0.25, 285.0, 1.0),
        (Shin, 0.02, 260.0, 1.0), (Thigh, 0.9, 262.0, 1.0), (Thigh, 0.6, 290.0, 1.0), (Thigh, 0.3, 318.0, 1.0), (Thigh, 0.1, 345.0, 1.0),
    ]),
    course("small saphenous vein", Vein, true, [1.0, 1.8], &[
        (Shin, 0.95, 140.0, 1.0), (Shin, 0.7, 165.0, 1.0), (Shin, 0.4, 178.0, 1.0), (Shin, 0.12, 180.0, 1.0), (Thigh, 0.98, 180.0, 0.8),
    ]),
    course("external jugular vein", Vein, true, [1.4, 2.0], &[
        (Neck, 1.0, 90.0, 0.97), (Neck, 0.7, 70.0, 1.0), (Neck, 0.4, 60.0, 1.0), (Neck, 0.15, 52.0, 1.0),
    ]),
    course("superficial temporal vein", Vein, true, [0.6, 1.1], &[
        (Head, 0.62, 45.0, 1.0), (Head, 0.45, 55.0, 1.0), (Head, 0.25, 68.0, 1.0), (Head, -0.05, 78.0, 1.0),
    ]),
    course("brachial artery", Artery, false, [2.6, 2.1], &[
        (Arm, 0.18, 300.0, 0.4), (Arm, 0.4, 290.0, 0.55), (Arm, 0.7, 305.0, 0.55), (Arm, 0.95, 345.0, 0.6), (Forearm, 0.06, 0.0, 0.6),
    ]),
    course("radial artery", Artery, false, [1.7, 1.2], &[
        (Forearm, 0.06, 0.0, 0.6), (Forearm, 0.3, 35.0, 0.65), (Forearm, 0.65, 45.0, 0.75), (Forearm, 0.95, 45.0, 0.85), (Hand, 0.2, 80.0, 0.7),
    ]),
    course("ulnar artery", Artery, false, [1.8, 1.2], &[
        (Forearm, 0.06, 0.0, 0.6), (Forearm, 0.3, 320.0, 0.55), (Forearm, 0.65, 312.0, 0.7), (Forearm, 0.95, 315.0, 0.8), (Hand, 0.45, 330.0, 0.6),
    ]),
    course("femoral artery", Artery, false, [4.2, 3.0], &[
        (Thigh, -0.02, 350.0, 0.72), (Thigh, 0.2, 330.0, 0.62), (Thigh, 0.45, 300.0, 0.5), (Thigh, 0.7, 260.0, 0.42),
        (Thigh, 0.88, 200.0, 0.4), (Shin, 0.02, 180.0, 0.45), (Shin, 0.12, 180.0, 0.4),
    ]),
    course("anterior tibial artery", Artery, false, [2.0, 1.4], &[
        (Shin, 0.12, 180.0, 0.4), (Shin, 0.2, 80.0, 0.3), (Shin, 0.5, 35.0, 0.45), (Shin, 0.9, 5.0, 0.7), (Foot, 0.3, 0.0, 0.85), (Foot, 0.7, 10.0, 0.85),
    ]),
    course("posterior tibial artery", Artery, false, [2.2, 1.5], &[
        (Shin, 0.12, 180.0, 0.4), (Shin, 0.45, 205.0, 0.4), (Shin, 0.8, 225.0, 0.6), (Shin, 0.97, 235.0, 0.8),
    ]),
    course("femoral vein", Vein, false, [4.4, 3.4], &[
        (Thigh, -0.02, 338.0, 0.7), (Thigh, 0.2, 316.0, 0.6), (Thigh, 0.45, 288.0, 0.5), (Thigh, 0.7, 246.0, 0.44),
        (Thigh, 0.88, 186.0, 0.5), (Shin, 0.02, 172.0, 0.56), (Shin, 0.12, 172.0, 0.5),
    ]),
    course("sciatic nerve", Nerve, false, [5.0, 3.6], &[
        (Thigh, -0.12, 200.0, 0.45), (Thigh, 0.05, 190.0, 0.5), (Thigh, 0.35, 184.0, 0.5), (Thigh, 0.7, 180.0, 0.55), (Thigh, 0.95, 178.0, 0.7),
    ]),
    course("tibial nerve", Nerve, false, [3.0, 1.8], &[
        (Thigh, 0.95, 178.0, 0.7), (Shin, 0.08, 182.0, 0.6), (Shin, 0.45, 198.0, 0.45), (Shin, 0.8, 218.0, 0.6), (Shin, 0.97, 228.0, 0.75),
    ]),
    course("median nerve", Nerve, false, [2.2, 1.8], &[
        (Arm, 0.22, 306.0, 0.45), (Arm, 0.5, 300.0, 0.6), (Arm, 0.95, 335.0, 0.6), (Forearm, 0.3, 350.0, 0.5), (Forearm, 0.7, 0.0, 0.6), (Hand, 0.2, 0.0, 0.6),
    ]),
    course("ulnar nerve", Nerve, false, [2.0, 1.5], &[
        (Arm, 0.22, 285.0, 0.5), (Arm, 0.6, 262.0, 0.65), (Arm, 0.98, 235.0, 0.85), (Forearm, 0.3, 290.0, 0.6), (Forearm, 0.9, 305.0, 0.75), (Hand, 0.2, 310.0, 0.7),
    ]),
];

/// The straight core of a stretch of limb, with its front.
struct Core {
    a: Vec3,
    b: Vec3,
    /// Turns z to the front and y along the limb, at each end.
    ends: [Quat; 2],
}

fn frame(along: Vec3, front: Vec3) -> Quat {
    let y = along.normalize_or(Vec3::Y);
    let z = (front - y * front.dot(y)).normalize_or(Vec3::Z);
    Quat::from_mat3(&Mat3::from_cols(y.cross(z), y, z))
}

fn cores(j: &HashMap<String, Vec3>, left: bool) -> Option<HashMap<At, Core>> {
    let s = if left { "l" } else { "r" };
    let g = |n: &str| j.get(&format!("{s}_{n}")).copied();
    let both = |n: &str| Some((j.get(&format!("l_{n}"))? + j.get(&format!("r_{n}"))?) * 0.5);
    let mut m = HashMap::new();
    let plain = |a: Vec3, b: Vec3, z: Vec3| Core { a, b, ends: [frame(b - a, z); 2] };
    let (sh, el, wr, mid) = (g("shoulder")?, g("elbow")?, g("wrist")?, g("finger2_1")?);
    m.insert(Arm, plain(sh, el, Vec3::Z));
    // The palm faces from the back of the hand to the thumb's curl.
    let across = g("finger1_1")? - g("finger4_1")?;
    let mut palm = across.cross(mid - wr).normalize_or(Vec3::Z);
    let toward_body = Vec3::new(-wr.x, 0.0, 0.0);
    if palm.dot(toward_body) < 0.0 {
        palm = -palm;
    }
    m.insert(Forearm, Core { a: el, b: wr, ends: [frame(wr - el, Vec3::Z), frame(wr - el, palm)] });
    m.insert(Hand, plain(wr, mid, palm));
    let (hip, knee, ankle, ball) = (g("hip")?, g("knee")?, g("ankle")?, g("ball")?);
    m.insert(Thigh, plain(hip, knee, Vec3::Z));
    m.insert(Shin, plain(knee, ankle, Vec3::Z));
    m.insert(Foot, plain(ankle, ball, Vec3::Y));
    let (eyes, crown, nape) = (both("eye")?, *j.get("crown")?, *j.get("nape")?);
    let low = both("clavicle")?;
    let ear = Vec3::new(eyes.x, eyes.y - 0.03, nape.z);
    m.insert(Neck, plain(Vec3::new(low.x, low.y, nape.z), ear, Vec3::Z));
    m.insert(Head, plain(Vec3::new(eyes.x, eyes.y - 0.01, nape.z), Vec3::new(crown.x, crown.y, nape.z), Vec3::Z));
    Some(m)
}

/// Distance from `o` along `d` to the first skin triangle that faces away.
fn skin_at(o: Vec3, d: Vec3, skin: &[Vec3], tris: &[[u32; 3]]) -> Option<f32> {
    let mut best = f32::MAX;
    for t in tris {
        let [a, b, c] = t.map(|i| skin[i as usize]);
        let (e, g) = (b - a, c - a);
        let h = d.cross(g);
        let det = e.dot(h);
        // Only leaving the body counts.
        if det > -1e-12 {
            continue;
        }
        let w = o - a;
        let u = w.dot(h) / det;
        let q = w.cross(e);
        let v = d.dot(q) / det;
        let l = g.dot(q) / det;
        if u >= 0.0 && v >= 0.0 && u + v <= 1.0 && l > 0.0 {
            best = best.min(l);
        }
    }
    (best < 0.25).then_some(best)
}

/// Every limb vessel and nerve of `person`, placed in the pose that gave
/// `skin` (positions from [`Person::pose`] or [`Person::skin`]).
///
/// # Errors
/// If a joint of the person cannot be placed.
pub fn vessels(person: &Person, skin: &[[f32; 3]]) -> Result<Vec<Vessel>, PersonError> {
    let lost = || PersonError::Pose("a joint for the vessels is missing".into());
    let pos: Vec<Vec3> = skin.iter().map(|&p| p.into()).collect();
    let (joints, _) = person_joints(person, &pos).ok_or_else(lost)?;
    let tris = person.triangles();
    let depth = 0.0008 + 0.012 * (person.recipe.body_fat - 0.08).max(0.0);
    let mut out = Vec::new();
    for left in [true, false] {
        let core = cores(&joints, left).ok_or_else(lost)?;
        for (ci, c) in COURSES.iter().enumerate() {
            // Dense stops first, so the line hugs the skin between them.
            let mut dense: Vec<Vec3> = Vec::new();
            let place = |(at, t, deg, f): Stop| -> Option<Vec3> {
                let k = &core[&at];
                let q = k.ends[0].slerp(k.ends[1], t.clamp(0.0, 1.0));
                let (sn, cs) = deg.to_radians().sin_cos();
                let along = (k.b - k.a).normalize_or(Vec3::Y);
                let front = q * Vec3::Z;
                let mut outside = along.cross(front);
                let body = if left { Vec3::X } else { Vec3::NEG_X };
                if matches!(at, Forearm | Hand) {
                    let thumb = joints[&format!("{}_finger1_1", if left { "l" } else { "r" })]
                        - joints[&format!("{}_finger4_1", if left { "l" } else { "r" })];
                    let want = if at == Hand { thumb } else { body.lerp(thumb.normalize(), t.clamp(0.0, 1.0)) };
                    if outside.dot(want) < 0.0 {
                        outside = -outside;
                    }
                } else if outside.dot(body) < 0.0 {
                    outside = -outside;
                }
                let d = front * cs + outside * sn;
                let o = k.a + (k.b - k.a) * t;
                let r = skin_at(o, d, &pos, tris)?;
                // Near the trunk a ray can leave the limb and cross the chest.
                let r = r.min(match at {
                    // The deltoid is thicker than the arm below it.
                    Arm => 0.062 + 0.16 * (0.25 - t).max(0.0),
                    Thigh => 0.125,
                    _ => 0.2,
                });
                let r = if c.surface { (r - depth - 0.0004).max(0.0) * f } else { r * f };
                Some(o + d * r)
            };
            for w in c.stops.windows(2) {
                let (p, q) = (w[0], w[1]);
                let turn = (q.2 - p.2 + 540.0).rem_euclid(360.0) - 180.0;
                let n = 7;
                for i in 0..n {
                    let s = i as f32 / n as f32;
                    if p.0 == q.0 {
                        dense.extend(place((p.0, p.1 + (q.1 - p.1) * s, p.2 + turn * s, p.3 + (q.3 - p.3) * s)));
                    } else if i == 0 {
                        dense.extend(place(p));
                    }
                }
            }
            dense.extend(c.stops.last().and_then(|&s| place(s)));
            if dense.len() < 3 {
                continue;
            }
            let mut rng = Rng::new(person.recipe.seed ^ (ci as u64 * 2 + u64::from(left)).wrapping_mul(0x9E37_79B9));
            let points = settle(&dense, &mut rng, c.surface);
            let n = points.len();
            let radii = (0..n)
                .map(|i| (c.mm[0] + (c.mm[1] - c.mm[0]) * i as f32 / (n - 1) as f32) * 1e-3)
                .collect();
            out.push(Vessel { name: c.name, left, tissue: c.tissue, surface: c.surface, points, radii });
        }
    }
    Ok(out)
}

/// The veins right under the skin: the ones that show on lean people and
/// swell with effort.
///
/// # Errors
/// As [`vessels`].
pub fn surface_veins(person: &Person, skin: &[[f32; 3]]) -> Result<Vec<Vessel>, PersonError> {
    let mut v = vessels(person, skin)?;
    v.retain(|v| v.surface);
    Ok(v)
}

/// Evens out a line to one point every 4 mm, with a vein's slow wander.
fn settle(p: &[Vec3], rng: &mut Rng, wander: bool) -> Vec<Vec3> {
    let mut v = p.to_vec();
    for _ in 0..6 {
        let old = v.clone();
        for i in 1..v.len() - 1 {
            v[i] = old[i] * 0.5 + (old[i - 1] + old[i + 1]) * 0.25;
        }
    }
    let mut out = vec![v[0]];
    let mut left = 0.004;
    for w in v.windows(2) {
        let (a, b) = (w[0], w[1]);
        let l = a.distance(b);
        let mut at = left;
        while at <= l {
            out.push(a.lerp(b, at / l.max(1e-6)));
            at += 0.004;
        }
        left = at - l;
    }
    if out.len() < 3 {
        return v;
    }
    let wave: [f32; 4] = std::array::from_fn(|_| rng.uniform() * std::f32::consts::TAU);
    let n = out.len();
    if wander {
        let still = out.clone();
        for i in 1..n - 1 {
            let x = i as f32 * 0.004;
            let d = (still[i + 1] - still[i - 1]).normalize_or(Vec3::Y);
            let side = d.cross(if d.y.abs() > 0.8 { Vec3::Z } else { Vec3::Y }).normalize_or(Vec3::X);
            let sway = 0.0016 * (x * 95.0 + wave[0]).sin() + 0.0011 * (x * 210.0 + wave[1]).sin();
            // Sideways along the skin only: no step in or out worth seeing.
            out[i] += side * sway * ((i.min(n - 1 - i)) as f32 / 6.0).min(1.0);
        }
    }
    out
}
