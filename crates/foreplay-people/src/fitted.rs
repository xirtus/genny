// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Clothes that sit on the skin: swimwear, underwear, leggings, tights, sports
//! tops, socks. They are cut out of the person's own skin along lines a cutter
//! would draw, and stay on it in every pose with no cloth solver:
//! [`Fitted::cut`] once, then [`Fitted::on`] whenever the person has moved.
//! Stretch cloth bridges the hollows of a body instead of following each one.

use crate::person::{Person, PersonError};
use crate::wardrobe::measure;
use bevy_math::{Vec2, Vec3};
use foreplay_drape::Measures;
use foreplay_drape::trim::{normals, strap};
use std::collections::HashMap;

/// The part over the chest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bodice {
    /// How far under the shoulder the neck reaches, in front and behind, metres.
    pub front: f32,
    pub back: f32,
    /// 1 a V, 2 a scoop, 5 nearly square.
    pub shape: f32,
    /// Width of the straps; 0 for none, straight round the chest.
    pub strap: f32,
    /// Share of the arm that is covered.
    pub sleeve: f32,
    /// Ends this far under the middle of the chest; 0 goes on to the waist.
    pub under: f32,
    /// Two triangles on cords instead: half their width at the foot, and their height.
    pub cups: Option<[f32; 2]>,
}

/// The part over the hips.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bottom {
    /// Top edge over the waist, metres (below 0: under it). Does not count on a one-piece.
    pub rise: f32,
    /// How high the leg is cut at the side, metres over the crotch.
    pub cut: f32,
    /// Share of the leg that is covered: over 0 the leg is cut straight across.
    pub leg: f32,
    /// Front and back are tied together over the hips, with bows.
    pub ties: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fit {
    pub bodice: Option<Bodice>,
    pub bottom: Option<Bottom>,
    /// How far the cloth stands off at the hem of the leg: trunks hang a little.
    pub loose: f32,
    /// How firmly it bridges hollows, 0 to 1.
    pub firm: f32,
    pub thick: f32,
}

const SCOOP: Bodice = Bodice { front: 0.108, back: 0.19, shape: 2.2, strap: 0.034, sleeve: 0.0, under: 0.0, cups: None };
const SUIT: Fit = Fit { bodice: Some(SCOOP), bottom: Some(Bottom { rise: 0.0, cut: 0.195, leg: 0.0, ties: false }), loose: 0.0, firm: 0.8, thick: 0.0012 };

/// Low on the hips, a hand's breadth at the front, a few centimetres at the side.
const HIP: Bottom = Bottom { rise: -0.108, cut: 0.180, leg: 0.0, ties: false };

/// Cuts by name.
pub const FITS: [(&str, Fit); 18] = [
    // swimwear
    ("one-piece", SUIT),
    ("racing suit", Fit { bodice: Some(Bodice { front: 0.085, back: 0.13, strap: 0.045, ..SCOOP }), bottom: Some(Bottom { rise: 0.0, cut: 0.205, leg: 0.0, ties: false }), ..SUIT }),
    ("plunge one-piece", Fit { bodice: Some(Bodice { front: 0.140, back: 0.27, shape: 1.25, strap: 0.030, ..SCOOP }), bottom: Some(Bottom { rise: 0.0, cut: 0.225, leg: 0.0, ties: false }), ..SUIT }),
    ("strapless one-piece", Fit { bodice: Some(Bodice { strap: 0.0, front: 0.108, back: 0.17, ..SCOOP }), ..SUIT }),
    ("bikini", Fit { bodice: Some(Bodice { under: 0.050, strap: 0.010, cups: Some([0.066, 0.135]), ..SCOOP }), bottom: Some(HIP), ..SUIT }),
    ("tie bikini", Fit { bodice: Some(Bodice { under: 0.050, strap: 0.006, cups: Some([0.064, 0.140]), ..SCOOP }), bottom: Some(Bottom { rise: -0.112, cut: 0.235, ties: true, ..HIP }), ..SUIT }),
    ("bandeau bikini", Fit { bodice: Some(Bodice { strap: 0.0, front: 0.112, back: 0.20, under: 0.055, ..SCOOP }), bottom: Some(HIP), ..SUIT }),
    ("sporty bikini", Fit { bodice: Some(Bodice { front: 0.110, back: 0.17, strap: 0.026, under: 0.064, ..SCOOP }), bottom: Some(Bottom { rise: -0.085, cut: 0.185, ..HIP }), ..SUIT }),
    ("high-waist bikini", Fit { bodice: Some(Bodice { front: 0.120, back: 0.21, shape: 2.6, strap: 0.018, under: 0.055, ..SCOOP }), bottom: Some(Bottom { rise: -0.015, cut: 0.215, ..HIP }), ..SUIT }),
    ("swim trunks", Fit { bodice: None, bottom: Some(Bottom { rise: -0.085, cut: 0.0, leg: 0.19, ties: false }), loose: 0.026, firm: 1.0, thick: 0.0022 }),
    ("jammers", Fit { bodice: None, bottom: Some(Bottom { rise: -0.080, cut: 0.0, leg: 0.40, ties: false }), ..SUIT }),
    // underwear
    ("briefs", Fit { bodice: None, bottom: Some(Bottom { rise: -0.080, cut: 0.130, leg: 0.0, ties: false }), firm: 1.0, ..SUIT }),
    ("boxer briefs", Fit { bodice: None, bottom: Some(Bottom { rise: -0.080, cut: 0.0, leg: 0.15, ties: false }), firm: 1.0, ..SUIT }),
    ("bra top", Fit { bodice: Some(Bodice { front: 0.105, back: 0.19, shape: 2.4, strap: 0.024, under: 0.080, ..SCOOP }), bottom: None, ..SUIT }),
    // sport
    ("sports top", Fit { bodice: Some(Bodice { front: 0.105, back: 0.13, strap: 0.045, under: 0.110, ..SCOOP }), bottom: None, ..SUIT }),
    ("leggings", Fit { bodice: None, bottom: Some(Bottom { rise: 0.010, cut: 0.0, leg: 0.94, ties: false }), ..SUIT }),
    ("cycling shorts", Fit { bodice: None, bottom: Some(Bottom { rise: 0.0, cut: 0.0, leg: 0.42, ties: false }), ..SUIT }),
    ("rash guard", Fit { bodice: Some(Bodice { front: 0.030, back: 0.0, strap: 0.09, sleeve: 0.95, under: 0.34, ..SCOOP }), bottom: None, ..SUIT }),
];

/// A cut by name.
#[must_use]
pub fn fit(name: &str) -> Option<Fit> {
    FITS.iter().find(|f| f.0 == name).map(|f| f.1)
}

/// Stretch cloth cut for one person.
#[derive(Clone, Debug)]
pub struct Fitted {
    pub tris: Vec<[u32; 3]>,
    /// Corners on the flat cloth, metres: along x round the body, y up.
    pub flat: Vec<[Vec2; 3]>,
    /// Metres to the nearest border, per point.
    pub edge: Vec<f32>,
    /// Skin points each point lies between, and how much of each.
    from: Vec<([u32; 2], f32)>,
    /// How far each point stands off the skin.
    off: Vec<f32>,
    /// Cords after those: a triangle of the skin, where on it, and how far off in its own frame.
    cords: Vec<([u32; 3], [f32; 3], [f32; 3])>,
    /// Neighbours, for [`Fit::firm`].
    next: Vec<Vec<u32>>,
    firm: f32,
    skin_tris: Vec<[u32; 3]>,
    /// Points on the hem and the two beside each along it.
    rim: Vec<(u32, [u32; 2])>,
    /// Metres inside the cloth, per point of the skin.
    cover: Vec<f32>,
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Fit {
    /// Metres inside the garment (below 0: outside) at `p` of the skin, standing with the
    /// arms out and a little down.
    fn inside(&self, m: &Measures, [chest, fork, bust]: [f32; 3], p: Vec3) -> f32 {
        let [shoulder, elbow, hip, knee, ankle] = m.joints;
        let x = p.x.abs();
        let side = Vec3::new(x, p.y, p.z);
        // the middle of the body, front to back
        let back = p.z < shoulder.z;
        let mut best = f32::MIN;
        // down the arm: 0 at the shoulder, 1 at the elbow
        let arm = elbow - shoulder;
        let far = (side - shoulder).dot(arm) / arm.length();
        // seen from the front, the armhole runs from the tip of the shoulder to the armpit
        let on_arm = far - 0.028 - 0.3 * (shoulder.y - 0.02 - p.y).max(0.0);
        let hand = x > shoulder.x + 0.10 && far > 0.10;
        if let Some((b, [wide, high])) = self.bodice.and_then(|b| Some((b, b.cups?))) {
            // a triangle over each breast, its sides a little round
            let foot = chest - b.under;
            let t = ((p.y - foot) / high).clamp(0.0, 1.0);
            let bow = 0.010 * (t * (1.0 - t) * 4.0);
            let (inner, outer) = (bust - wide + bow, bust + wide + 0.012 + bow);
            let tip = bust - 0.010;
            let lean = |foot: f32| ((tip - foot) / high).hypot(1.0);
            let d = (x - (inner + (tip - inner) * t)) / lean(inner);
            let d = d.min((outer + (tip - outer) * t.powf(1.25) - x) / lean(outer)).min(p.y - foot).min(foot + high - p.y);
            best = best.max(d.min(if p.z > shoulder.z + 0.02 && !hand { 1.0 } else { -0.05 }));
        } else if let Some(b) = self.bodice {
            let dip = if back { b.back } else { b.front };
            let low = shoulder.y - dip;
            let d = if b.strap <= 0.0 {
                // straight round, a little higher over the front
                (low + 0.018 * smooth(0.0, 0.09, x) - p.y).min(if hand { -0.05 } else { shoulder.x + 0.05 - x })
            } else {
                let middle = 0.088 - 0.20 * (b.strap - 0.034).max(-0.02);
                let inner = middle - b.strap * 0.5;
                let up = shoulder.y + 0.06;
                let q = ((x / inner).powf(b.shape) + ((up - p.y).max(0.0) / (up - low)).powf(b.shape)).powf(1.0 / b.shape);
                // out of the scoop: inside where x or depth is beyond it
                let depth = (low - p.y).max(((x / inner).powf(b.shape) + ((up - p.y).max(0.0) / (up - low)).powf(b.shape) - 1.0).signum() * (q - 1.0).abs() * inner);
                let armhole = if b.sleeve > 0.0 {
                    (b.sleeve * 2.0 * arm.length() - far).min(1.0)
                } else {
                    // strap, then curving out under the arm
                    // a full chest is covered to its side: there the armhole runs further out
                    let full = smooth(0.02, 0.10, p.z - shoulder.z) * smooth(shoulder.y, shoulder.y - 0.13, p.y);
                    let edge = middle + b.strap * 0.5 + 0.075 * smooth(shoulder.y - 0.02, shoulder.y - 0.145, p.y) + 0.06 * full;
                    let under = smooth(shoulder.y - 0.105, shoulder.y - 0.150, p.y);
                    (edge - x).max(if hand { -1.0 } else { -0.05 + 0.10 * under }).min(-on_arm + 0.02)
                };
                depth.min(armhole)
            };
            let end = if b.under > 0.0 { p.y - (chest - b.under) } else { p.y - m.waist + 0.06 };
            best = best.max(d.min(end).min(m.neck - 0.012 - p.y).min(if hand && b.sleeve <= 0.0 { -0.05 } else { 1.0 }));
        }
        if let Some(b) = self.bottom {
            let one = self.bodice.is_some_and(|b| b.under <= 0.0);
            const GUSSET: f32 = 0.031;
            let top = if one { m.waist + 0.06 } else { m.waist + b.rise + 0.012 * smooth(0.02, 0.14, x) };
            let leg = if b.leg > 0.0 {
                let long = hip.y - ankle.y;
                p.y - (m.crotch + 0.02 - b.leg * (long - (hip.y - m.crotch)))
            } else {
                // from the gusset up to the side: hollow in front, full behind
                let wide = hip.x + 0.085;
                let t = ((x - GUSSET) / (wide - GUSSET)).clamp(0.0, 1.0);
                let line = fork + b.cut * if back { 0.30 * t + 0.70 * t.powf(3.0) } else { t.powf(0.80) } - if back { 0.022 * (t * (1.0 - t) * 4.0) } else { 0.0 };
                let slope = if back { 0.6 } else { b.cut / (wide - GUSSET) };
                let d = (p.y - line) / (1.0 + slope * slope).sqrt();
                // between the legs only the gusset
                if x < GUSSET { d.max((GUSSET - x).min(p.y - fork + 0.006)) } else { d }
            };
            let _ = knee;
            let d = (top - p.y).min(leg).min(if hand { -0.05 } else { 1.0 });
            best = best.max(d);
        }
        best
    }
}

impl Fitted {
    /// Cuts `f` for this person.
    ///
    /// # Errors
    /// As [`Person::pose`].
    pub fn cut(person: &Person, f: &Fit) -> Result<Self, PersonError> {
        let m = measure(person)?;
        let skin = crate::Dressed::new(person)?.skin().to_vec();
        let shoulder = m.joints[0];
        // where the chest stands out furthest
        let chest = skin.iter().filter(|p| p.x.abs() < 0.13 && p.y < shoulder.y - 0.06 && p.y > shoulder.y - 0.26).max_by(|a, b| a.z.total_cmp(&b.z)).map_or(shoulder.y - 0.15, |p| p.y);
        let bust = skin.iter().filter(|p| (p.y - chest).abs() < 0.03 && p.x > 0.03 && p.x < 0.15).max_by(|a, b| a.z.total_cmp(&b.z)).map_or(0.085, |p| p.x.clamp(0.070, 0.105));
        // a cup reaches down into the fold under the breast, however full it is
        let mut f = *f;
        if let Some((b, [wide, high])) = f.bodice.and_then(|b| Some((b, b.cups?))) {
            let line: Vec<Vec3> = (0..=26).map(|k| chest - k as f32 * 0.005).filter_map(|y| skin.iter().filter(|p| (p.y - y).abs() < 0.007 && (p.x - bust).abs() < 0.020).max_by(|a, b| a.z.total_cmp(&b.z)).map(|p| Vec3::new(p.x, y, p.z))).collect();
            if let (Some(a), Some(z)) = (line.first(), line.last()) {
                let hollow = |p: &Vec3| a.z + (z.z - a.z) * (a.y - p.y) / (a.y - z.y).max(0.01) - p.z;
                let fold = line.iter().max_by(|p, q| hollow(p).total_cmp(&hollow(q))).map_or(b.under, |p| chest - p.y);
                let under = (fold + 0.004).clamp(b.under, 0.100);
                f.bodice = Some(Bodice { under, cups: Some([wide, high + under - b.under]), ..b });
            }
        }
        if let Some(b) = f.bodice.as_mut().filter(|b| b.strap <= 0.0) {
            // straight across, and always well above the breast
            b.front = b.front.min(shoulder.y - chest - 0.056);
            b.back = b.back.min(b.front + 0.09);
        }
        let f = &f;
        // where the legs part, on the middle line: thighs that touch do not count
        let fork = skin.iter().filter(|p| p.x.abs() < 0.0015 && p.y > m.joints[3].y && p.y < m.joints[2].y).map(|p| p.y).fold(f32::MAX, f32::min);
        let fork = if fork < f32::MAX { fork } else { m.crotch };
        let mut rest = skin.clone();
        let mut from: Vec<([u32; 2], f32)> = (0..skin.len() as u32).map(|i| ([i, i], 0.0)).collect();
        // every triangle in four, so that the lines of the cut come out round
        let mut mids: HashMap<[u32; 2], u32> = HashMap::new();
        let mut small = Vec::with_capacity(person.triangles().len() * 4);
        for t in person.triangles() {
            let [x, y, z] = [0, 1, 2].map(|k| {
                let (a, b) = (t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3]));
                *mids.entry([a, b]).or_insert_with(|| {
                    rest.push((skin[a as usize] + skin[b as usize]) * 0.5);
                    from.push(([a, b], 0.5));
                    rest.len() as u32 - 1
                })
            });
            small.extend([[t[0], x, z], [x, t[1], y], [z, y, t[2]], [x, y, z]]);
        }
        let mut field: Vec<f32> = rest.iter().map(|p| f.inside(&m, [chest, fork, bust], *p)).collect();
        let cover = field[..skin.len()].to_vec();
        // the scissors do not follow every bump
        for _ in 0..4 {
            let mut round = vec![(0.0f32, 0u32); field.len()];
            for t in &small {
                for k in 0..3 {
                    let e = &mut round[t[k] as usize];
                    *e = (e.0 + field[t[(k + 1) % 3] as usize].clamp(-0.03, 0.03), e.1 + 1);
                }
            }
            field.iter_mut().zip(&round).for_each(|(v, (sum, n))| if *n > 0 && v.abs() < 0.025 { *v = *v * 0.5 + sum / *n as f32 * 0.5 });
        }
        let mut o = Self { tris: vec![], flat: vec![], edge: vec![], from: vec![], off: vec![], cords: vec![], next: vec![], rim: vec![], firm: f.firm, skin_tris: person.triangles().to_vec(), cover };
        let long = m.joints[2].y - m.joints[4].y;
        // points used so far, and points on the line between two of them
        let mut used: HashMap<u32, u32> = HashMap::new();
        let mut line: HashMap<[u32; 2], u32> = HashMap::new();
        let mut at: Vec<Vec3> = vec![];
        for t in &small {
            let v = t.map(|i| field[i as usize]);
            if v.iter().all(|v| *v <= 0.0) || v.iter().any(|v| *v < -0.2) {
                continue;
            }
            let take = |o: &mut Self, at: &mut Vec<Vec3>, way: ([u32; 2], f32), p: Vec3, e: f32| {
                let hang = f.bottom.map_or(0.0, |b| if b.leg > 0.0 { smooth(m.crotch + 0.09, m.crotch - b.leg * 0.6 * long, p.y) } else { 0.0 });
                at.push(p);
                o.from.push(way);
                o.edge.push(e.max(0.0));
                // a cup is lined, and stands a little off the fold under the breast
                let lined = if f.bodice.is_some_and(|b| b.cups.is_some()) && p.y > m.waist { 0.0032 } else { 0.0 };
                o.off.push((f.thick + lined * 0.6) * smooth(-0.0005, 0.0025, e) + 0.0018 + lined * 0.4 + f.loose * hang);
                at.len() as u32 - 1
            };
            let mut poly: Vec<u32> = vec![];
            for k in 0..3 {
                let (i, j) = (k, (k + 1) % 3);
                let ends = [i, j].map(|k| {
                    let id = t[k];
                    *used.entry(id).or_insert_with(|| take(&mut o, &mut at, from[id as usize], rest[id as usize], field[id as usize]))
                });
                if v[i] > 0.0 {
                    poly.push(ends[0]);
                }
                if (v[i] > 0.0) != (v[j] > 0.0) {
                    let (a, b, s) = if ends[0] < ends[1] { (ends[0], ends[1], v[i] / (v[i] - v[j])) } else { (ends[1], ends[0], v[j] / (v[j] - v[i])) };
                    poly.push(*line.entry([a, b]).or_insert_with(|| { let p = at[a as usize].lerp(at[b as usize], s); take(&mut o, &mut at, ([a | MID, b], s), p, 0.0) }));
                }
            }
            for k in 1..poly.len().saturating_sub(1) {
                o.tris.push([poly[0], poly[k], poly[k + 1]]);
            }
        }
        let rest = at;
        o.next = vec![vec![]; rest.len()];
        for t in &o.tris {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                if !o.next[a as usize].contains(&b) {
                    o.next[a as usize].push(b);
                }
                if !o.next[b as usize].contains(&a) {
                    o.next[b as usize].push(a);
                }
            }
        }
        let mut ends: HashMap<[u32; 2], u32> = HashMap::new();
        o.tris.iter().for_each(|t| (0..3).for_each(|k| { let (a, b) = (t[k], t[(k + 1) % 3]); *ends.entry([a.min(b), a.max(b)]).or_default() += 1 }));
        let mut beside: HashMap<u32, Vec<u32>> = HashMap::new();
        ends.iter().filter(|e| *e.1 == 1).for_each(|([a, b], _)| { beside.entry(*a).or_default().push(*b); beside.entry(*b).or_default().push(*a) });
        o.rim = beside.into_iter().filter(|(_, v)| v.len() == 2).map(|(i, v)| (i, [v[0], v[1]])).collect();
        o.rim.sort_unstable();
        // the flat cloth: unrolled round the trunk, and round each leg
        let hip = m.joints[2];
        o.flat = o.tris.iter().map(|t| {
            let p = t.map(|i| rest[i as usize]);
            let mid = (p[0] + p[1] + p[2]) / 3.0;
            let leg = mid.y < m.crotch;
            let (cx, r) = if leg { (hip.x * mid.x.signum(), 0.085) } else { (0.0, 0.145) };
            let turn = |p: Vec3| (p.x - cx).atan2(p.z - hip.z);
            let first = turn(mid);
            p.map(|p| {
                let mut a = turn(p);
                while a - first > std::f32::consts::PI { a -= std::f32::consts::TAU }
                while a - first < -std::f32::consts::PI { a += std::f32::consts::TAU }
                Vec2::new(a * r + if leg { mid.x.signum() * 0.8 } else { 0.0 }, p.y)
            })
        }).collect();
        o.tie(f, &m, [chest, bust], &skin);
        Ok(o)
    }

    /// The cords of a bikini, laid tight round the body.
    fn tie(&mut self, f: &Fit, m: &Measures, [chest, bust]: [f32; 2], skin: &[Vec3]) {
        let out = normals(skin, &self.skin_tris);
        let shoulder = m.joints[0];
        // the skin that is seen at (x, y) from the front or from behind
        let spot = |x: f32, y: f32, front: bool| {
            let k = (0..skin.len()).filter(|i| (skin[*i].z > shoulder.z) == front && skin[*i].x.abs() < shoulder.x + 0.03).min_by(|a, b| {
                let far = |i: usize| (skin[i].x - x).hypot(skin[i].y - y);
                far(*a).total_cmp(&far(*b))
            }).unwrap_or(0);
            Vec3::new(x, y, skin[k].z) + Vec3::Z * if front { 0.003 } else { -0.003 }
        };
        let beside = |s: f32, y: f32| skin.iter().filter(|p| (p.y - y).abs() < 0.010 && p.x.abs() < shoulder.x + 0.01).max_by(|a, b| (a.x * s).total_cmp(&(b.x * s))).map_or(Vec3::new(s * 0.15, y, 0.0), |p| Vec3::new(p.x + s * 0.003, y, p.z));
        let mut cords = vec![];
        let bow = |at: Vec3, along: Vec3, up: Vec3, size: f32, cords: &mut Vec<_>| {
            let o = along.cross(up);
            let go = |x: f32, y: f32, z: f32| at + (along * x - up * y + o * z) * size;
            for s in [-1.0f32, 1.0] {
                cords.push(strap(skin, &out, go(0.0, 0.0, 0.2), &[go(s * 0.5, -0.35, 0.3), go(s * 1.1, -0.15, 0.2), go(s * 1.0, 0.35, 0.2), go(s * 0.4, 0.25, 0.2)], go(0.0, 0.05, 0.2), 0.0042, 0.0022));
                cords.push(strap(skin, &out, go(0.0, 0.0, 0.2), &[go(s * 0.25, 0.9, 0.2)], go(s * 0.45, 2.1 + 0.25 * s, 0.1), 0.0042, 0.0022));
            }
            cords.push(strap(&[], &[], go(-0.16, 0.0, 0.25), &[], go(0.16, 0.0, 0.25), 0.0075, 0.0055));
        };
        if let Some((b, [_, high])) = f.bodice.and_then(|b| Some((b, b.cups?))) {
            let foot = chest - b.under + 0.003;
            let halter = b.strap < 0.008;
            for s in [-1.0f32, 1.0] {
                let round = beside(s, foot);
                cords.push(strap(skin, &out, spot(0.0, foot, true), &[spot(s * 0.06, foot, true), round], spot(0.0, foot + 0.004, false), b.strap.min(0.008), 0.0022));
                let tip = spot(s * (bust - 0.010), foot + high - 0.024, true);
                if halter {
                    let nape = spot(0.0, m.neck - 0.012, false);
                    let side = skin.iter().filter(|p| (p.y - m.neck - 0.012).abs() < 0.012 && p.x * s > 0.0 && p.x.abs() < 0.09).max_by(|a, b| a.x.abs().total_cmp(&b.x.abs())).copied().unwrap_or(nape);
                    cords.push(strap(skin, &out, tip, &[side + Vec3::X * (s * 0.004)], nape, b.strap, 0.0024));
                } else {
                    let x = s * 0.088;
                    let top = skin.iter().filter(|p| (p.x - x).abs() < 0.008 && p.y < shoulder.y + 0.075).max_by(|a, b| a.y.total_cmp(&b.y)).copied().unwrap_or(tip);
                    cords.push(strap(skin, &out, tip, &[top + Vec3::Y * 0.004], spot(s * 0.075, foot + 0.004, false), b.strap, 0.0022));
                }
            }
            if halter {
                bow(spot(0.0, foot + 0.004, false), Vec3::X, Vec3::Y, 0.024, &mut cords);
            }
        }
        if let Some(b) = f.bottom.filter(|b| b.ties) {
            let y = m.waist + b.rise + 0.006;
            for s in [-1.0f32, 1.0] {
                let side = beside(s, y + 0.004);
                let (front, back) = (spot(s * 0.085, y, true), spot(s * 0.105, y, false));
                cords.push(strap(skin, &out, front, &[side], back, 0.0065, 0.0024));
                bow(side + (front - side) * 0.12, Vec3::Z, Vec3::Y, 0.026, &mut cords);
            }
        }
        for c in cords {
            let first = (self.from.len() + self.cords.len()) as u32;
            for p in &c.at {
                // held by the piece of skin under it
                let mut best = (f32::MAX, [0u32; 3], [1.0, 0.0, 0.0], Vec3::ZERO);
                for t in &self.skin_tris {
                    let q = t.map(|i| skin[i as usize]);
                    if q[0].distance_squared(*p) > 0.0036 {
                        continue;
                    }
                    let n = (q[1] - q[0]).cross(q[2] - q[0]);
                    let w = [0, 1, 2].map(|k| ((q[(k + 1) % 3] - *p).cross(q[(k + 2) % 3] - *p).dot(n) / n.length_squared()).max(0.0));
                    let all: f32 = w.iter().sum();
                    let w = w.map(|x| x / all);
                    let foot = q[0] * w[0] + q[1] * w[1] + q[2] * w[2];
                    let d = foot.distance_squared(*p);
                    if d < best.0 {
                        best = (d, *t, w, *p - foot);
                    }
                }
                let (_, t, w, off) = best;
                let [a, b, c] = frame(t.map(|i| skin[i as usize]));
                self.cords.push((t, w, [off.dot(a), off.dot(b), off.dot(c)]));
                self.edge.push(0.05);
            }
            self.tris.extend(c.tris.iter().map(|t| t.map(|i| i + first)));
            self.flat.extend(&c.flat);
        }
    }

    /// Moves the posed skin a little in where cloth covers it, so that it never shows
    /// through. Do this after [`Self::on`].
    pub fn tuck(&self, skin: &mut [Vec3], under: f32) {
        let out = normals(skin, &self.skin_tris);
        for ((p, n), c) in skin.iter_mut().zip(out).zip(&self.cover) {
            *p -= n * (under * smooth(-0.004, 0.030, *c));
        }
    }

    /// Where its points are on the posed `skin` (from [`Person::pose`]).
    #[must_use]
    pub fn on(&self, skin: &[Vec3]) -> Vec<Vec3> {
        let out = normals(skin, &self.skin_tris);
        let mut p: Vec<Vec3> = Vec::with_capacity(self.from.len());
        let mut n: Vec<Vec3> = Vec::with_capacity(self.from.len());
        for ([a, b], s) in &self.from {
            let (i, j) = ((a & !MID) as usize, *b as usize);
            if a & MID != 0 {
                p.push(p[i].lerp(p[j], *s));
                n.push(n[i].lerp(n[j], *s).normalize_or(n[i]));
            } else {
                // rounded, not on the straight line between the two
                let (pi, pj, ni, nj) = (skin[i], skin[j], out[i], out[j]);
                let d = pj - pi;
                p.push(pi.lerp(pj, *s) + (ni * ni.dot(d) - nj * nj.dot(d)) * (0.5 * s * (1.0 - s)));
                n.push(ni.lerp(nj, *s).normalize_or(ni));
            }
        }
        // the scissors and the elastic make a clean line of the hem, along the skin and
        // never into it
        let lie: Vec<Vec3> = self.rim.iter().map(|(i, _)| p[*i as usize]).collect();
        for _ in 0..14 {
            let new: Vec<Vec3> = self.rim.iter().zip(&lie).map(|((i, [a, b]), l)| {
                let q = p[*i as usize] * 0.5 + (p[*a as usize] + p[*b as usize]) * 0.25;
                let n = n[*i as usize];
                q + n * (*l - q).dot(n).max(0.0)
            }).collect();
            self.rim.iter().zip(new).for_each(|((i, _), q)| p[*i as usize] = q);
        }
        let floor = p.clone();
        let mut at: Vec<Vec3> = p.iter().zip(&n).zip(&self.off).map(|((p, n), o)| *p + *n * *o).collect();
        // stretched cloth is as short as it can be, but outside the skin
        for _ in 0..(self.firm * 110.0) as usize {
            let old = at.clone();
            for (i, near) in self.next.iter().enumerate() {
                if near.len() < 4 || self.edge[i] <= 0.0 {
                    continue;
                }
                let mean = near.iter().map(|j| old[*j as usize]).sum::<Vec3>() / near.len() as f32;
                let to = old[i].lerp(mean, 0.6);
                // it slides nowhere: only off the skin or back to it
                let up = (to - floor[i]).dot(n[i]).clamp(self.off[i], self.off[i] + 0.028);
                at[i] = floor[i] + n[i] * up;
            }
        }
        at.extend(self.cords.iter().map(|(t, w, off)| {
            let q = t.map(|i| skin[i as usize]);
            let f = frame(q);
            (0..3).map(|k| q[k] * w[k] + f[k] * off[k]).sum::<Vec3>()
        }));
        at
    }
}

/// Along the first side, across it, and out.
fn frame(q: [Vec3; 3]) -> [Vec3; 3] {
    let a = (q[1] - q[0]).normalize_or(Vec3::X);
    let n = a.cross(q[2] - q[0]).normalize_or(Vec3::Z);
    [a, n.cross(a), n]
}

const MID: u32 = 1 << 31;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Motion, PersonRecipe};

    #[test]
    fn every_cut_covers_what_it_should_in_every_pose() {
        for (p, names) in [(PersonRecipe::man(1, 1.79, 77.0), &["swim trunks", "jammers", "briefs", "leggings"][..]), (PersonRecipe::woman(2, 1.68, 62.0), &["one-piece", "bikini", "tie bikini", "sporty bikini", "leggings", "bandeau bikini"][..])] {
            let p = Person::new(&p).unwrap();
            let skin: Vec<Vec3> = p.pose(&Motion::Walk.pose(&p.anatomy, 0.4)).unwrap().iter().map(|p| Vec3::from(*p)).collect();
            for n in names {
                let c = Fitted::cut(&p, &fit(n).unwrap()).unwrap();
                let at = c.on(&skin);
                assert!(c.tris.len() > 1500, "{n}: {}", c.tris.len());
                assert_eq!(c.tris.len(), c.flat.len());
                assert!(at.iter().all(|p| p.is_finite()));
                // no long slivers from one leg or arm to another
                let long = c.tris.iter().flat_map(|t| (0..3).map(|k| at[t[k] as usize].distance(at[t[(k + 1) % 3] as usize]))).fold(0.0, f32::max);
                assert!(long < 0.05, "{n}: side of {long}");
            }
        }
    }

    /// No cut for the chest leaves the front of a breast bare, on any figure.
    #[test]
    fn every_top_covers_the_breast() {
        for (seed, size) in [(1, 0.0), (2, 1.5), (3, 3.0), (4, -1.0)] {
            let mut r = PersonRecipe::woman(seed, 1.68, 60.0);
            r.body.set(crate::BodyArea::Bust, size);
            let p = Person::new(&r).unwrap();
            let m = measure(&p).unwrap();
            let skin = crate::Dressed::new(&p).unwrap().skin().to_vec();
            let y = m.joints[0].y;
            for s in [-1.0f32, 1.0] {
                let front = skin.iter().filter(|p| p.x * s > 0.045 && p.x * s < 0.14 && p.y < y - 0.07 && p.y > y - 0.24).max_by(|a, b| a.z.total_cmp(&b.z)).copied().unwrap();
                for (n, f) in FITS.iter().filter(|f| f.1.bodice.is_some()) {
                    let c = Fitted::cut(&p, f).unwrap();
                    let least = skin.iter().zip(&c.cover).filter(|(p, _)| p.distance(front) < 0.032).map(|(_, c)| *c).fold(f32::MAX, f32::min);
                    assert!(least > 0.004, "{n}, figure {seed}: {least}");
                }
            }
        }
    }

    #[test]
    fn a_full_chest_is_covered_to_its_side() {
        for size in [0.0, 1.5, 3.0] {
            let mut r = PersonRecipe::woman(2, 1.68, 66.0);
            r.body.set(crate::BodyArea::Bust, size);
            let p = Person::new(&r).unwrap();
            let m = measure(&p).unwrap();
            let skin = crate::Dressed::new(&p).unwrap().skin().to_vec();
            let c = Fitted::cut(&p, &fit("one-piece").unwrap()).unwrap();
            let y = m.joints[0];
            let side = skin.iter().zip(&c.cover).filter(|(p, _)| p.x.abs() > 0.115 && p.x.abs() < y.x + 0.02 && p.z > y.z + 0.085 && p.y < y.y - 0.07 && p.y > y.y - 0.20);
            let (least, n) = side.fold((f32::MAX, 0), |(l, n), (_, c)| (l.min(*c), n + 1));
            println!("size {size}: {n} points, least {least}");
            assert!(n == 0 || least > 0.0, "size {size}: bare by {least} m");
        }
    }
}
