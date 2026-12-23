// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What is under a person's skin: bones, muscles, vessels and organs.
//!
//! [`BodyScan`] reads a cooked `.fpan` file: a real adult's anatomy in about
//! 900 named parts, from BodyParts3D ("BodyParts3D, (c) The Database Center
//! for Life Science licensed under CC Attribution 4.0 International"), made
//! by `scripts/anatomy/cook_bodyparts3d.py`. [`BodyScan::fit`] carries all of
//! it into any [`Person`] in any standing pose:
//!
//! 1. Bones follow the person's own joints, segment by segment (upper arm,
//!    forearm, each finger bone, ...). The forearm twists along its length, so
//!    a palm that faces the thigh crosses radius over ulna as in life.
//! 2. Soft parts blend between the segments of the bones they touch, so a
//!    muscle never listens to a limb that only happens to be near.
//! 3. The scan's own skin is then pulled onto the person's skin, less the
//!    person's fat, and everything beneath moves with it, less and less with
//!    depth.
//! 4. Whatever still pokes out is set back under the skin.
//!
//! Space: metres, +Y up, +Z front, +X the person's left.

use std::collections::HashMap;
use std::sync::OnceLock;

use bevy_math::{Mat3, Quat, Vec3};

use crate::basis::Basis;
use crate::person::{Person, PersonError};

static BUILTIN_SCAN: &[u8] = include_bytes!("../data/inner_body.fpan");

/// The words to show wherever parts of a [`BodyScan`] are seen.
pub const CREDIT: &str = "BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International";

/// The tissue a part is made of, outermost clue for how to draw it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Tissue {
    /// The scan's own skin: only a guide for the fit, never drawn.
    Guide,
    Bone,
    Cartilage,
    Tooth,
    Muscle,
    /// Ligaments, tendon sheets and membranes.
    Fascia,
    Artery,
    Vein,
    Nerve,
    Lung,
    Heart,
    Liver,
    Gut,
    Gland,
    Kidney,
    Airway,
    Eye,
    Brain,
}

const TISSUES: [Tissue; 18] = [
    Tissue::Guide,
    Tissue::Bone,
    Tissue::Cartilage,
    Tissue::Tooth,
    Tissue::Muscle,
    Tissue::Fascia,
    Tissue::Artery,
    Tissue::Vein,
    Tissue::Nerve,
    Tissue::Lung,
    Tissue::Heart,
    Tissue::Liver,
    Tissue::Gut,
    Tissue::Gland,
    Tissue::Kidney,
    Tissue::Airway,
    Tissue::Eye,
    Tissue::Brain,
];

/// Where a muscle vertex lies in its muscle.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Fibre {
    /// 0 at the origin .. 1 at the insertion.
    pub along: f32,
    /// 0 red muscle .. 1 white tendon.
    pub tendon: f32,
    /// Two numbers (metres) that stay the same along a fibre: lines of equal
    /// grain are the fibres.
    pub grain: [f32; 2],
}

/// One named part.
#[derive(Clone, Debug)]
pub struct Part {
    pub name: String,
    pub tissue: Tissue,
    pub positions: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
    /// One per vertex for muscles, empty for everything else.
    pub fibres: Vec<Fibre>,
}

/// A whole scanned body in its own shape.
#[derive(Clone, Debug)]
pub struct BodyScan {
    pub parts: Vec<Part>,
    joints: HashMap<String, Vec3>,
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], PersonError> {
        let s = self.at.checked_add(n).and_then(|e| self.b.get(self.at..e));
        self.at += n;
        s.ok_or_else(|| PersonError::Pose("body scan file ends early".into()))
    }
    fn u8(&mut self) -> Result<u8, PersonError> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, PersonError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn vec3(&mut self) -> Result<Vec3, PersonError> {
        let mut v = [0.0; 3];
        for x in &mut v {
            *x = f32::from_bits(self.u32()?);
        }
        Ok(Vec3::from(v))
    }
    fn name(&mut self, n: usize) -> Result<String, PersonError> {
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
}

/// Static k-d tree over points.
pub(crate) struct Tree {
    pts: Vec<(Vec3, u32)>,
}

impl Tree {
    pub(crate) fn new(points: impl IntoIterator<Item = Vec3>) -> Self {
        let mut pts: Vec<(Vec3, u32)> =
            points.into_iter().enumerate().map(|(i, p)| (p, i as u32)).collect();
        fn build(s: &mut [(Vec3, u32)], axis: usize) {
            if s.len() > 1 {
                let m = s.len() / 2;
                s.select_nth_unstable_by(m, |a, b| a.0[axis].total_cmp(&b.0[axis]));
                let (l, r) = s.split_at_mut(m);
                build(l, (axis + 1) % 3);
                build(&mut r[1..], (axis + 1) % 3);
            }
        }
        build(&mut pts, 0);
        Self { pts }
    }

    /// Squared distance and index of the nearest point that `ok` accepts.
    pub(crate) fn nearest(&self, p: Vec3, reach: f32, ok: impl Fn(u32) -> bool + Copy) -> Option<(f32, u32)> {
        fn go(
            s: &[(Vec3, u32)],
            axis: usize,
            p: Vec3,
            best: &mut (f32, u32),
            ok: impl Fn(u32) -> bool + Copy,
        ) {
            if s.is_empty() {
                return;
            }
            let m = s.len() / 2;
            let (q, i) = s[m];
            let d = q.distance_squared(p);
            if d < best.0 && ok(i) {
                *best = (d, i);
            }
            let gap = p[axis] - q[axis];
            let (near, far) = if gap < 0.0 { (&s[..m], &s[m + 1..]) } else { (&s[m + 1..], &s[..m]) };
            go(near, (axis + 1) % 3, p, best, ok);
            if gap * gap < best.0 {
                go(far, (axis + 1) % 3, p, best, ok);
            }
        }
        let mut best = (reach * reach, u32::MAX);
        go(&self.pts, 0, p, &mut best, ok);
        (best.1 != u32::MAX).then_some(best)
    }
}

/// Runs `f` over `items` on all cores, keeping order.
pub(crate) fn parallel<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let n = std::thread::available_parallelism().map_or(4, usize::from);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut out: Vec<Option<R>> = Vec::new();
    out.resize_with(items.len(), || None);
    let made: Vec<Vec<(usize, R)>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..n)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(x) = items.get(i) else { return mine };
                        mine.push((i, f(x)));
                    }
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join()).collect()
    });
    for (i, r) in made.into_iter().flatten() {
        out[i] = Some(r);
    }
    out.into_iter().flatten().collect()
}

fn normals(p: &[Vec3], t: &[[u32; 3]]) -> Vec<Vec3> {
    let mut n = vec![Vec3::ZERO; p.len()];
    for f in t {
        let [a, b, c] = f.map(|i| p[i as usize]);
        let x = (b - a).cross(c - a);
        for &i in f {
            n[i as usize] += x;
        }
    }
    n.into_iter().map(|v| v.normalize_or(Vec3::Y)).collect()
}

/// One stretch of the body between two joints, with a direction across it at
/// each end, so a segment can twist.
#[derive(Clone, Copy, Debug)]
struct Segment {
    a: Vec3,
    b: Vec3,
    side_a: Vec3,
    side_b: Vec3,
}

impl Segment {
    fn frame(&self, side: Vec3) -> Mat3 {
        let y = (self.b - self.a).normalize_or(Vec3::Y);
        let x = (side - y * side.dot(y)).normalize_or(y.any_orthonormal_vector());
        Mat3::from_cols(x, y, x.cross(y))
    }
    fn frame_at(&self, t: f32) -> Mat3 {
        let (p, q) = (self.frame(self.side_a), self.frame(self.side_b));
        Mat3::from_quat(Quat::from_mat3(&p).slerp(Quat::from_mat3(&q), t.clamp(0.0, 1.0)))
    }
    /// Position in the segment: across, along (0..1 between the joints), depth.
    fn local(&self, p: Vec3, twist: bool) -> Vec3 {
        let ax = self.b - self.a;
        let t = (p - self.a).dot(ax) / ax.length_squared();
        let f = self.frame_at(if twist { t } else { 0.0 });
        let r = p - (self.a + ax * t);
        Vec3::new(r.dot(f.x_axis), t, r.dot(f.z_axis))
    }
    fn world(&self, l: Vec3, twist: bool) -> Vec3 {
        let f = self.frame_at(if twist { l.y } else { 0.0 });
        self.a + (self.b - self.a) * l.y + f.x_axis * l.x + f.z_axis * l.z
    }
}

const TURNS: usize = 32;
const ROWS: usize = 20;
/// The outline reaches a little past both joints.
const PAST: f32 = 0.25;

/// Skin radius of a segment by row (along) and turn (around); 0 = unknown.
fn outline(s: &Segment, tris: &[[Vec3; 3]], twist: bool) -> Vec<f32> {
    let mut r = vec![0.0_f32; TURNS * ROWS];
    for row in 0..ROWS {
        let t = (row as f32 + 0.5) / ROWS as f32 * (1.0 + 2.0 * PAST) - PAST;
        let o = s.a + (s.b - s.a) * t;
        let f = s.frame_at(if twist { t } else { 0.0 });
        let level: Vec<&[Vec3; 3]> = tris
            .iter()
            .filter(|q| {
                let h = q.map(|p| (p - o).dot(f.y_axis));
                h.iter().any(|x| *x >= 0.0) && h.iter().any(|x| *x <= 0.0)
            })
            .collect();
        for k in 0..TURNS {
            let (sn, cs) = (k as f32 / TURNS as f32 * std::f32::consts::TAU).sin_cos();
            let d = f.x_axis * cs + f.z_axis * sn;
            for [a, b, c] in &level {
                let (e, g) = (*b - *a, *c - *a);
                let h = d.cross(g);
                let det = e.dot(h);
                if det.abs() < 1e-14 {
                    continue;
                }
                let w = o - *a;
                let u = w.dot(h) / det;
                let q = w.cross(e);
                let v = d.dot(q) / det;
                let l = g.dot(q) / det;
                if u >= 0.0 && v >= 0.0 && u + v <= 1.0 && l > r[row * TURNS + k] {
                    r[row * TURNS + k] = l;
                }
            }
        }
    }
    r
}

/// How much wider the person is than the scan, by row and turn.
#[derive(Clone, Debug)]
struct Girth(Vec<f32>);

impl Default for Girth {
    fn default() -> Self {
        Self::even(1.0)
    }
}

impl Girth {
    fn even(k: f32) -> Self {
        Self(vec![k; TURNS * ROWS])
    }
    fn mean(&self) -> f32 {
        self.0.iter().sum::<f32>() / self.0.len() as f32
    }
    fn new(ours: &[f32], theirs: &[f32], fat: f32) -> Self {
        let known: Vec<Option<f32>> = ours
            .iter()
            .zip(theirs)
            .map(|(&a, &b)| (a > 0.002 && b > 0.002).then(|| ((b - fat) / a).clamp(0.6, 1.8)))
            .collect();
        let have: Vec<f32> = known.iter().flatten().copied().collect();
        if have.is_empty() {
            return Self::default();
        }
        let mean = have.iter().sum::<f32>() / have.len() as f32;
        let mut g: Vec<f32> = known.iter().map(|k| k.unwrap_or(mean)).collect();
        // Gaps fill in from their neighbours; what is known stays close to
        // what was measured, only smoother.
        for pass in 0..60 {
            let old = g.clone();
            for r in 0..ROWS {
                for k in 0..TURNS {
                    let i = r * TURNS + k;
                    let around = old[r * TURNS + (k + 1) % TURNS] + old[r * TURNS + (k + TURNS - 1) % TURNS];
                    let along = old[r.saturating_sub(1) * TURNS + k] + old[(r + 1).min(ROWS - 1) * TURNS + k];
                    let soft = (around + along) * 0.25;
                    match known[i] {
                        Some(_) if pass < 57 => {}
                        _ => g[i] = 0.5 * (old[i] + soft),
                    }
                }
            }
        }
        Self(g)
    }
    /// The same girth for bones: only a width and a depth, slow along the way.
    fn bony(&self) -> Self {
        let row = |r: usize, across: bool| {
            let pick = |k: &usize| {
                let c = (*k as f32 / TURNS as f32 * std::f32::consts::TAU).cos().abs();
                if across { c > 0.8 } else { c < 0.6 }
            };
            let v: Vec<f32> = (0..TURNS).filter(pick).map(|k| self.0[r * TURNS + k]).collect();
            v.iter().sum::<f32>() / v.len() as f32
        };
        let mut wide: Vec<[f32; 2]> = (0..ROWS).map(|r| [row(r, true), row(r, false)].map(|g| g.clamp(0.8, 1.25))).collect();
        for _ in 0..25 {
            let old = wide.clone();
            for r in 0..ROWS {
                let (a, b) = (old[r.saturating_sub(1)], old[(r + 1).min(ROWS - 1)]);
                wide[r] = [0, 1].map(|k| 0.5 * old[r][k] + 0.25 * (a[k] + b[k]));
            }
        }
        Self(
            (0..ROWS * TURNS)
                .map(|i| {
                    let c = ((i % TURNS) as f32 / TURNS as f32 * std::f32::consts::TAU).cos();
                    wide[i / TURNS][0] * c * c + wide[i / TURNS][1] * (1.0 - c * c)
                })
                .collect(),
        )
    }
    fn apply(&self, l: Vec3) -> Vec3 {
        let row = ((l.y + PAST) / (1.0 + 2.0 * PAST) * ROWS as f32 - 0.5).clamp(0.0, ROWS as f32 - 1.001);
        let turn = l.z.atan2(l.x).rem_euclid(std::f32::consts::TAU) / std::f32::consts::TAU * TURNS as f32;
        let (r, k) = (row as usize, turn as usize % TURNS);
        let (fr, fk) = (row.fract(), turn.fract());
        let at = |r: usize, k: usize| self.0[r * TURNS + k % TURNS];
        let k0 = at(r, k) * (1.0 - fk) + at(r, k + 1) * fk;
        let k1 = at(r + 1, k) * (1.0 - fk) + at(r + 1, k + 1) * fk;
        let mut g = k0 * (1.0 - fr) + k1 * fr;
        // On the axis the direction is noise: use the row's mean there.
        let near = (l.x.hypot(l.z) / 0.012).min(1.0);
        if near < 1.0 {
            let row = &self.0[r * TURNS..(r + 1) * TURNS];
            g = g * near + row.iter().sum::<f32>() / TURNS as f32 * (1.0 - near);
        }
        Vec3::new(l.x * g, l.y, l.z * g)
    }
}

/// The segments of the fit, in order.
pub(crate) fn segment_names() -> Vec<String> {
    let mut v: Vec<String> = ["torso", "neck", "head"].map(String::from).to_vec();
    for s in ["l", "r"] {
        for n in ["arm", "ulna", "radius", "hand", "thigh", "shin", "foot", "toes"] {
            v.push(format!("{s}_{n}"));
        }
        for f in 0..5 {
            for k in 0..3 {
                v.push(format!("{s}_f{f}{k}"));
            }
        }
    }
    // The shoulder girdle rides on the trunk but follows the shoulder joint.
    v.extend(["l_clav", "r_clav", "l_scap", "r_scap"].map(String::from));
    v
}

/// Marks sheets, and muscles where they thin out to a cord, as tendon.
fn whiten(tissue: Tissue, at: &[Vec3], fibres: &mut [Fibre]) {
    const SLICES: usize = 24;
    if tissue != Tissue::Muscle {
        fibres.iter_mut().for_each(|f| f.tendon = 1.0);
        return;
    }
    let slice = |f: &Fibre| ((f.along * SLICES as f32) as usize).min(SLICES - 1);
    let mut mid = [(Vec3::ZERO, 0.0_f32); SLICES];
    for (p, f) in at.iter().zip(&*fibres) {
        let m = &mut mid[slice(f)];
        *m = (m.0 + *p, m.1 + 1.0);
    }
    let line: Vec<Option<Vec3>> = mid.iter().map(|m| (m.1 > 0.0).then(|| m.0 / m.1)).collect();
    let axis = |k: usize| {
        let a = line[..k].iter().rev().find_map(|p| *p).or(line[k]);
        let b = line[k + 1..].iter().find_map(|p| *p).or(line[k]);
        a.zip(b).map_or(Vec3::Y, |(a, b)| (b - a).normalize_or(Vec3::Y))
    };
    let mut wide = [0.0_f32; SLICES];
    for (p, f) in at.iter().zip(&*fibres) {
        let k = slice(f);
        wide[k] += (*p - line[k].unwrap_or(*p)).reject_from(axis(k)).length_squared();
    }
    for (w, m) in wide.iter_mut().zip(&mid) {
        *w = (*w / m.1.max(1.0)).sqrt();
    }
    let most = wide.iter().copied().fold(1e-6, f32::max);
    let long: f32 = line.iter().flatten().zip(line.iter().flatten().skip(1)).map(|(a, b)| a.distance(*b)).sum();
    // A broad sheet narrows without turning into a cord.
    if long < most * 7.0 {
        return;
    }
    for f in fibres {
        let x = (f.along * SLICES as f32 - 0.5).clamp(0.0, SLICES as f32 - 1.001);
        let k = x as usize;
        let w = (wide[k] + (wide[k + 1] - wide[k]) * x.fract()) / most;
        let t = ((0.5 - w) / 0.2).clamp(0.0, 1.0);
        f.tendon = f.tendon.max(t * t * (3.0 - 2.0 * t));
    }
}

/// Which segment a bone belongs to.
fn bone_segment(name: &str) -> String {
    let s = if name.contains("left") { "l" } else { "r" };
    let has = |x: &str| name.contains(x);
    let toe = has(" toe");
    if has("phalanx") {
        if toe {
            return format!("{s}_toes");
        }
        let f = ["thumb", "index", "middle finger", "ring", "little"]
            .iter()
            .position(|x| has(x))
            .unwrap_or(2);
        let k = match () {
            () if name.starts_with("proximal") => usize::from(f == 0),
            () if name.starts_with("middle") => 1,
            () => 2,
        };
        return format!("{s}_f{f}{k}");
    }
    if has("first metacarpal") {
        return format!("{s}_f00");
    }
    for (keys, seg) in [
        (&["clavicle"][..], "clav"),
        (&["scapula"], "scap"),
        (&["humerus"], "arm"),
        (&["ulna"], "ulna"),
        (&["radius"], "radius"),
        (&["metacarpal", "scaphoid", "lunate", "triquetral", "pisiform", "trapezium", "trapezoid", "capitate", "hamate"], "hand"),
        (&["femur", "patella"], "thigh"),
        (&["tibia", "fibula"], "shin"),
        (&["metatarsal", "calcaneus", "talus", "navicular", "cuboid", "cuneiform", "sesamoid"], "foot"),
    ] {
        if keys.iter().any(|k| has(k)) {
            return format!("{s}_{seg}");
        }
    }
    let cervical = has("cervical") || name == "atlas" || name == "axis" || name.ends_with("of axis");
    if cervical || has("hyoid") || has("thyroid cart") {
        return "neck".into();
    }
    let trunk = ["vertebra", "rib", "costal", "sternum", "manubrium", "xiphoid", "sacrum", "hip bone"];
    if trunk.iter().any(|k| has(k)) { "torso".into() } else { "head".into() }
}

fn mid(a: Vec3, b: Vec3) -> Vec3 {
    (a + b) * 0.5
}

/// Builds the segments from joint positions named as in the scan file.
fn segments(j: &HashMap<String, Vec3>, arm_side: [Vec3; 2]) -> Option<Vec<Segment>> {
    let g = |n: &str| j.get(n).copied();
    let both = |n: &str| Some(mid(g(&format!("l_{n}"))?, g(&format!("r_{n}"))?));
    let across = |n: &str| Some(g(&format!("l_{n}"))? - g(&format!("r_{n}"))?);
    let one = |a, b, s| Segment { a, b, side_a: s, side_b: s };
    let mut v = Vec::new();
    let (hips, shoulders) = (both("hip")?, both("shoulder")?);
    let (eyes, crown) = (both("eye")?, g("crown")?);
    v.push(Segment { a: hips, b: shoulders, side_a: across("hip")?, side_b: across("shoulder")? });
    // The head pivots below the skull, level with the ears' lobes.
    let base = Vec3::new(eyes.x, eyes.y - 0.42 * (crown.y - eyes.y), g("nape")?.z);
    let clav = both("clavicle")?;
    v.push(Segment { a: mid(shoulders, clav), b: base, side_a: across("shoulder")?, side_b: across("eye")? });
    v.push(Segment { a: Vec3::new(eyes.x, eyes.y, base.z), b: Vec3::new(eyes.x, crown.y, base.z), side_a: across("eye")?, side_b: across("eye")? });
    for (si, s) in ["l", "r"].into_iter().enumerate() {
        let k = |n: &str| g(&format!("{s}_{n}"));
        let (sh, el, wr) = (k("shoulder")?, k("elbow")?, k("wrist")?);
        let knuckles = k("finger1_1")? - k("finger4_1")?;
        v.push(one(sh, el, arm_side[si]));
        v.push(one(el, wr, arm_side[si]));
        v.push(Segment { a: el, b: wr, side_a: arm_side[si], side_b: knuckles });
        v.push(one(wr, k("finger2_1")?, knuckles));
        let (hip, knee, ankle, ball, tip) = (k("hip")?, k("knee")?, k("ankle")?, k("ball")?, k("toe")?);
        let out = Vec3::Y.cross(ball - ankle);
        v.push(Segment { a: hip, b: knee, side_a: Vec3::X, side_b: mid(Vec3::X, out.normalize()) });
        v.push(Segment { a: knee, b: ankle, side_a: mid(Vec3::X, out.normalize()), side_b: out });
        v.push(one(ankle, ball, out));
        v.push(one(ball, tip, out));
        for f in 0..5 {
            let n = if f == 0 { ["finger0_0", "finger0_1", "finger0_2", "finger0_tip"].map(String::from) } else {
                ["1", "2", "3", "tip"].map(|x| format!("finger{f}_{x}"))
            };
            let p = [k(&n[0])?, k(&n[1])?, k(&n[2])?, k(&n[3])?];
            // The thumb's nail faces sideways from the palm.
            let side = if f == 0 { knuckles.cross(p[3] - p[0]).cross(p[3] - p[0]) } else { knuckles };
            for q in 0..3 {
                v.push(one(p[q], p[q + 1], side));
            }
        }
    }
    let trunk = v[0];
    v.extend([trunk; 4]);
    Some(v)
}

/// A scan fitted into one person: same parts, triangles and fibres as the
/// [`BodyScan`], with the person's own positions.
#[derive(Clone, Debug)]
pub struct InnerBody {
    /// Vertex positions of each part of the scan, in the pose of the fit.
    pub positions: Vec<Vec<Vec3>>,
    /// The person's fat under the skin, metres, that the fit left free.
    pub fat: f32,
    /// The fit segments each vertex follows, and their shares.
    pub(crate) follows: Vec<Vec<[(u8, f32); 4]>>,
}

impl BodyScan {
    /// Reads a cooked `.fpan` file.
    ///
    /// # Errors
    /// If the bytes are not a body scan.
    pub fn from_bytes(b: &[u8]) -> Result<Self, PersonError> {
        let bad = |s: &str| PersonError::Pose(format!("body scan: {s}"));
        let mut r = Reader { b, at: 0 };
        if r.take(4)? != b"FPAN" || r.u32()? != 1 {
            return Err(bad("not a version 1 .fpan file"));
        }
        let (np, nj) = (r.u32()?, r.u32()?);
        let mut joints = HashMap::new();
        for _ in 0..nj {
            let n = r.u8()? as usize;
            joints.insert(r.name(n)?, r.vec3()?);
        }
        let mut parts = Vec::new();
        for _ in 0..np {
            let (kind, fib, wide, n) = (r.u8()?, r.u8()?, r.u8()? != 0, r.u8()? as usize);
            let name = r.name(n)?;
            let tissue = *TISSUES.get(kind as usize).ok_or_else(|| bad("unknown tissue"))?;
            let (nv, nt) = (r.u32()? as usize, r.u32()? as usize);
            let (lo, hi) = (r.vec3()?, r.vec3()?);
            let u16s = |s: &[u8]| -> Vec<u16> {
                s.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
            };
            let q = u16s(r.take(nv * 6)?);
            let positions: Vec<Vec3> = q
                .chunks_exact(3)
                .map(|c| lo + (hi - lo) * Vec3::new(c[0].into(), c[1].into(), c[2].into()) / 65535.0)
                .collect();
            let mut fibres = Vec::new();
            if fib != 0 {
                let (u, t) = (r.take(nv)?, r.take(nv)?);
                let (ga, gb) = (u16s(r.take(nv * 2)?), u16s(r.take(nv * 2)?));
                let g = |x: u16| f32::from(x as i16) * 1e-5;
                fibres = (0..nv)
                    .map(|i| Fibre {
                        along: f32::from(u[i]) / 255.0,
                        tendon: f32::from(t[i]) / 255.0,
                        grain: [g(ga[i]), g(gb[i])],
                    })
                    .collect();
            }
            let idx: Vec<u32> = if wide {
                r.take(nt * 12)?.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
            } else {
                u16s(r.take(nt * 6)?).into_iter().map(u32::from).collect()
            };
            if idx.iter().any(|&i| i as usize >= nv) {
                return Err(bad("triangle points past the vertices"));
            }
            let triangles = idx.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            whiten(tissue, &positions, &mut fibres);
            parts.push(Part { name, tissue, positions, triangles, fibres });
        }
        let mut s = Self { parts, joints };
        s.extra_joints().ok_or_else(|| bad("joints are missing"))?;
        Ok(s)
    }

    /// The light scan that ships with this crate. Whoever shows it has to show
    /// the credit in `data/LICENSE-BODYPARTS3D.txt`, also in [`CREDIT`].
    ///
    /// # Panics
    /// Never with the file as shipped.
    #[must_use]
    pub fn builtin() -> &'static BodyScan {
        static SCAN: OnceLock<BodyScan> = OnceLock::new();
        SCAN.get_or_init(|| BodyScan::from_bytes(BUILTIN_SCAN).expect("built-in body scan is valid"))
    }

    /// The part with this exact name.
    #[must_use]
    pub fn part(&self, name: &str) -> Option<usize> {
        self.parts.iter().position(|p| p.name == name)
    }

    fn extra_joints(&mut self) -> Option<()> {
        for s in ["l", "r"] {
            let toe = |i: usize, e: &str| self.joints.get(&format!("{s}_toe{i}_{e}")).copied();
            let ball = (toe(0, "1")? + toe(1, "1")? + toe(2, "1")?) / 3.0;
            let tip = (toe(0, "tip")? + toe(1, "tip")? + toe(2, "tip")?) / 3.0;
            self.joints.insert(format!("{s}_ball"), ball);
            self.joints.insert(format!("{s}_toe"), tip);
        }
        let skin = self.parts.iter().find(|p| p.tissue == Tissue::Guide)?;
        head_ends(&skin.positions, &mut self.joints)
    }

    /// Fits the scan into `person` standing in the pose that gave `skin`
    /// (positions from [`Person::skin`]). `cover` is the skin the parts must
    /// stay under, as positions and triangles; pass the person's render mesh to
    /// respect its real hands and toes.
    ///
    /// # Errors
    /// If a joint of the person or the scan cannot be placed.
    pub fn fit(
        &self,
        person: &Person,
        skin: &[[f32; 3]],
        cover: (&[Vec3], &[[u32; 3]]),
    ) -> Result<InnerBody, PersonError> {
        let lost = || PersonError::Pose("a joint for the inner body is missing".into());
        let skin: Vec<Vec3> = skin.iter().map(|&p| p.into()).collect();
        let (theirs, side) = person_joints(person, &skin).ok_or_else(lost)?;
        let own = |s: &str| {
            Some(*self.joints.get(&format!("{s}_epicondyle_in"))? - *self.joints.get(&format!("{s}_epicondyle_out"))?)
        };
        let from = segments(&self.joints, [own("l").ok_or_else(lost)?, own("r").ok_or_else(lost)?]).ok_or_else(lost)?;
        let to = segments(&theirs, side).ok_or_else(lost)?;
        let names = segment_names();
        let index = |n: &str| names.iter().position(|x| x == n).unwrap_or(0);

        let fat = 0.0015 + 0.022 * (person.recipe.body_fat - 0.08).max(0.0);

        // 1. Bones by segment, with a tree of bone points per segment.
        let mut cloud: Vec<Vec<Vec3>> = vec![Vec::new(); names.len()];
        let hard = |t: Tissue| matches!(t, Tissue::Bone | Tissue::Tooth);
        let seg_of: Vec<Option<usize>> = self
            .parts
            .iter()
            .map(|p| hard(p.tissue).then(|| index(&bone_segment(&p.name))))
            .collect();
        for (p, s) in self.parts.iter().zip(&seg_of) {
            if let Some(s) = s {
                cloud[*s].extend(&p.positions);
            }
        }
        let trees: Vec<Tree> = cloud.into_iter().map(Tree::new).collect();
        let trunk = [index("torso"), index("neck"), index("head")];

        // 2. Soft parts listen to the bones they touch.
        let mut weights: Vec<Vec<[(u8, f32); 4]>> = parallel(&(0..self.parts.len()).collect::<Vec<_>>(), |&i| {
            let p = &self.parts[i];
            if let Some(s) = seg_of[i] {
                return vec![[(s as u8, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)]; p.positions.len()];
            }
            if p.tissue == Tissue::Guide {
                return Vec::new();
            }
            let inside = !matches!(p.tissue, Tissue::Muscle | Tissue::Fascia | Tissue::Cartilage);
            let mut touched: Vec<usize> = if inside {
                trunk.to_vec()
            } else {
                let step = (p.positions.len() / 700).max(1);
                (0..trees.len())
                    .filter(|&s| {
                        let near = p.positions.iter().step_by(step);
                        near.filter(|q| trees[s].nearest(**q, 0.007, |_| true).is_some()).count() > 1
                    })
                    .collect()
            };
            if touched.is_empty() {
                let c = p.positions.iter().sum::<Vec3>() / p.positions.len().max(1) as f32;
                let d = |s: &usize| trees[*s].nearest(c, 9.0, |_| true).map_or(9.0, |x| x.0);
                touched.extend((0..trees.len()).min_by(|a, b| d(a).total_cmp(&d(b))));
            }
            // The Achilles tendon has to reach the muscles that pull it.
            if p.name.contains("calcaneal tendon") {
                touched.push(index(if p.name.contains("left") { "l_shin" } else { "r_shin" }));
            }
            // A tendon that jumps a whole segment still runs along it.
            for (above, between, below) in [("thigh", "shin", "foot"), ("arm", "radius", "hand"), ("shin", "foot", "toes")] {
                for s in ["l", "r"] {
                    let [a, b, c] = [above, between, below].map(|n| index(&format!("{s}_{n}")));
                    if touched.contains(&a) && touched.contains(&c) && !touched.contains(&b) {
                        touched.push(b);
                    }
                }
            }
            p.positions.iter().map(|&q| blend(q, &touched, &trees)).collect()
        });
        // The guide skin copies the weights of the soft part beneath it.
        let mut soft = Vec::new();
        let mut at = Vec::new();
        for (i, p) in self.parts.iter().enumerate() {
            let step = if p.positions.len() > 3000 { 3 } else { 1 };
            if p.tissue != Tissue::Guide {
                for (k, &q) in p.positions.iter().enumerate().step_by(step) {
                    soft.push(q);
                    at.push((i as u32, k as u32));
                }
            }
        }
        let under = Tree::new(soft);
        let guide = self.parts.iter().position(|p| p.tissue == Tissue::Guide).ok_or_else(lost)?;
        weights[guide] = parallel(&self.parts[guide].positions, |&q| {
            let (_, k) = under.nearest(q, 1.0, |_| true).unwrap_or((0.0, 0));
            let (i, v) = at[k as usize];
            weights[i as usize][v as usize]
        });

        // Girth of each segment, all the way round and along it, from the two skins.
        let base = &Basis::builtin().triangles;
        let their_seg = skin_segments(&names);
        let girdle = names.len() - 4;
        let our_seg: Vec<usize> = weights[guide].iter().map(|w| w[0].0 as usize).map(|s| if s >= girdle { 0 } else { s }).collect();
        let ids: Vec<usize> = (0..names.len()).collect();
        let mut girth: Vec<Girth> = parallel(&ids, |&s| {
            let n = &names[s];
            if n.ends_with("ulna") || s >= girdle {
                return Girth::default();
            }
            let twist = true;
            // Neighbours whose skin still belongs to this segment's outline.
            let near = |x: usize| {
                let m = &names[x];
                x == s
                    || (n == "torso" && (m == "neck" || m.ends_with("thigh")))
                    || (n == "neck" && (m == "torso" || m == "head"))
                    || (n == "head" && m == "neck")
                    || (m[..1] == n[..1]
                        && n.contains('_')
                        && [["arm", "radius"], ["arm", "ulna"], ["radius", "hand"], ["ulna", "radius"], ["thigh", "shin"], ["shin", "foot"], ["foot", "toes"]]
                            .iter()
                            .any(|p| (n.ends_with(p[0]) && m.ends_with(p[1])) || (n.ends_with(p[1]) && m.ends_with(p[0]))))
                    || (n.contains("_f") && n.len() == 5 && m.len() == 5 && n[..4] == m[..4])
            };
            let pick = |pos: &[Vec3], tri: &[[u32; 3]], seg: &[usize]| -> Vec<[Vec3; 3]> {
                tri.iter().filter(|t| t.iter().all(|&i| near(seg[i as usize]))).map(|t| t.map(|i| pos[i as usize])).collect()
            };
            let p = &self.parts[guide];
            let ours = outline(&from[s], &pick(&p.positions, &p.triangles, &our_seg), twist);
            let them = outline(&to[s], &pick(&skin, base, &their_seg), twist);
            Girth::new(&ours, &them, fat)
        });
        for s in 0..names.len() {
            if names[s].ends_with("ulna") {
                // The ulna keeps the elbow's frame, so it takes the mean girth.
                let g = girth[s + 1].mean();
                girth[s] = Girth::even(g);
            }
        }

        for s in girdle..names.len() {
            girth[s] = girth[0].clone();
        }
        // Bones keep their shape: they stretch with the segment's length and
        // widen evenly. Only the trunk changes slowly along its height.
        let frame: Vec<Girth> = (0..names.len())
            .map(|s| {
                if s < 3 || s >= girdle {
                    return girth[s].bony();
                }
                let long = to[s].a.distance(to[s].b) / from[s].a.distance(from[s].b).max(1e-4);
                Girth::even((long * girth[s].mean()).sqrt().clamp(0.85, 1.2))
            })
            .collect();
        let place = |s: usize, p: Vec3, g: &[Girth], to: &[Segment]| {
            let twist = !names[s].ends_with("ulna");
            to[s].world(g[s].apply(from[s].local(p, twist)), twist)
        };
        // What the shoulder still lacks once the trunk is in place.
        let carry = |p: Vec3, w: &[(u8, f32); 4], (g, to, joints): (&[Girth], &[Segment], &HashMap<String, Vec3>)| -> Vec3 {
            w.iter()
                .filter(|x| x.1 > 0.0)
                .map(|&(s, w)| {
                    let s = s as usize;
                    let mut q = place(s, p, g, to);
                    if s >= girdle {
                        let n = &names[s][..1];
                        let [inner, outer] = ["clavicle", "shoulder"].map(|j| self.joints[&format!("{n}_{j}")]);
                        let goal = joints[&format!("{n}_shoulder")];
                        let along = ((p.x - inner.x) / (outer.x - inner.x)).clamp(0.0, 1.0);
                        let share = if s >= girdle + 2 { 1.0 } else { along };
                        q += (goal - place(s, outer, g, to)) * share;
                    }
                    q * w
                })
                .sum()
        };
        let all: Vec<usize> = (0..self.parts.len()).collect();
        let mut out: Vec<Vec<Vec3>> = parallel(&all, |&i| {
            let by = (&girth[..], &to[..], &theirs);
            self.parts[i].positions.iter().zip(&weights[i]).map(|(&q, w)| carry(q, w, by)).collect()
        });
        // Left and right limbs never pull on each other.
        let side_of: Vec<Vec<u8>> = weights
            .iter()
            .map(|w| {
                w.iter()
                    .map(|w| match &names[w[0].0 as usize][..2] {
                        "l_" => 1,
                        "r_" => 2,
                        _ => 0,
                    })
                    .collect()
            })
            .collect();

        // 3. The guide skin settles onto the person's skin, less their fat.
        let tris = &Basis::builtin().triangles;
        let n = normals(&skin, tris);
        let target: Vec<Vec3> = skin.iter().zip(&n).map(|(p, n)| *p - *n * fat).collect();
        let goal = Tree::new(target.iter().copied());
        let hands: Vec<bool> = weights[guide]
            .iter()
            .map(|w| names[w[0].0 as usize].contains("_f") && !names[w[0].0 as usize].ends_with("foot"))
            .collect();
        for reach in [0.07_f32, 0.06, 0.05, 0.04, 0.035] {
            let g = &out[guide];
            let gn = normals(g, &self.parts[guide].triangles);
            let step = ((reach / 0.012) as usize).max(1);
            let ids: Vec<usize> = (0..g.len()).step_by(step).collect();
            let pull: Vec<Option<(Vec3, Vec3, u8)>> = parallel(&ids, |&i| {
                if hands[i] && reach > 0.03 {
                    return None;
                }
                let far = if hands[i] { 0.008 } else { 0.03 };
                let (_, k) = goal.nearest(g[i], far, |k| n[k as usize].dot(gn[i]) > 0.55)?;
                let d = target[k as usize] - g[i];
                // Slide freely along the surface, close the gap across it.
                let m = n[k as usize];
                Some((g[i], m * d.dot(m) + (d - m * d.dot(m)) * 0.1, side_of[guide][i]))
            });
            let field = Field::new(pull.into_iter().flatten().collect(), reach);
            out = parallel(&all, |&i| {
                if seg_of[i].is_some() {
                    return out[i].clone();
                }
                out[i].iter().zip(&side_of[i]).map(|(&p, &s)| p + field.at(p, s)).collect()
            });
        }

        // With the skin settled, each big joint sits in the person's limb the
        // way it sits in the scan's limb.
        let mut seat = theirs.clone();
        for (n, q) in &mut seat {
            if ["shoulder", "elbow", "wrist", "hip", "knee", "ankle"].iter().any(|k| n.ends_with(k)) {
                let side = if n.starts_with('l') { 1 } else { 2 };
                let ok = |i: usize| side_of[guide][i] % 3 != 3 - side;
                *q = q.lerp(ring_map(&self.parts[guide].positions, &out[guide], self.joints[n], 1.8, ok).1, 0.8);
            }
        }
        let to = segments(&seat, side).ok_or_else(lost)?;
        let by = (&frame[..], &to[..], &seat);

        // What fills the ribs and the skull goes with the bones alone.
        let within = |p: &Part| {
            !matches!(p.tissue, Tissue::Muscle | Tissue::Fascia | Tissue::Cartilage | Tissue::Gland)
                || ["intercostal", "diaphragm", "transversus thoracis", "levatores costarum"].iter().any(|n| p.name.contains(n))
        };

        // Soft parts leave the bones where the bones are and reach the skin
        // where the skin is, with every layer in between keeping its depth.
        let crust = Tree::new(self.parts[guide].positions.iter().copied());
        out = parallel(&all, |&i| {
            let p = &self.parts[i];
            if seg_of[i].is_some() {
                return p.positions.iter().zip(&weights[i]).map(|(&q, w)| carry(q, w, by)).collect();
            }
            if i == guide {
                return out[i].clone();
            }
            let deep = within(p);
            p.positions
                .iter()
                .zip(&weights[i])
                .zip(&out[i])
                .map(|((&q, w), &outer)| {
                    let inner = carry(q, w, by);
                    let bone = w.iter().filter(|x| x.1 > 0.01).filter_map(|x| trees[x.0 as usize].nearest(q, 0.3, |_| true)).map(|x| x.0).fold(0.09, f32::min).sqrt();
                    let skin = crust.nearest(q, 0.3, |_| true).map_or(0.3, |x| x.0.sqrt());
                    let f = bone / (bone + skin).max(1e-6);
                    let trunk = deep || p.tissue == Tissue::Cartilage && w[0].0 == 0;
                    inner.lerp(outer, if trunk { 0.0 } else { f * f * (3.0 - 2.0 * f) })
                })
                .collect()
        });

        // Each soft part moves as one sheet: wrinkles in the move, not in the
        // part, are ironed out.
        let ring: Vec<Vec<[u32; 2]>> = parallel(&all, |&i| {
            if seg_of[i].is_some() || i == guide {
                return Vec::new();
            }
            let mut e: Vec<[u32; 2]> = self.parts[i]
                .triangles
                .iter()
                .flat_map(|t| [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]])
                .map(|[a, b]| [a.min(b), a.max(b)])
                .collect();
            e.sort_unstable();
            e.dedup();
            e
        });
        let iron = |i: usize, v: &[Vec3], rounds: usize| -> Vec<Vec3> {
            if ring[i].is_empty() {
                return v.to_vec();
            }
            let p = &self.parts[i].positions;
            let mut u: Vec<Vec3> = v.iter().zip(p).map(|(a, b)| *a - *b).collect();
            for _ in 0..rounds {
                let mut sum = vec![(Vec3::ZERO, 0.0_f32); u.len()];
                for &[a, b] in &ring[i] {
                    let (a, b) = (a as usize, b as usize);
                    sum[a].0 += u[b];
                    sum[a].1 += 1.0;
                    sum[b].0 += u[a];
                    sum[b].1 += 1.0;
                }
                for (u, (s, n)) in u.iter_mut().zip(sum) {
                    if n > 0.0 {
                        *u = u.lerp(s / n, 0.6);
                    }
                }
            }
            u.iter().zip(p).map(|(u, p)| *u + *p).collect()
        };
        out = parallel(&all, |&i| iron(i, &out[i], 24));

        // 4. Nothing stays outside the skin. First whole neighbourhoods sink
        // together, so layers keep their order; then single points.
        let cn = normals(cover.0, cover.1);
        let mut used = vec![false; cover.0.len()];
        for t in cover.1 {
            let [a, b, c] = t.map(|i| cover.0[i as usize]);
            if (b - a).cross(c - a).length_squared() > 1e-16 {
                t.iter().for_each(|&i| used[i as usize] = true);
            }
        }
        let shell = Tree::new(cover.0.iter().copied());
        // Hands and feet carry almost no fat over the bones.
        let thin: Vec<bool> = weights
            .iter()
            .map(|w| {
                let lean = |w: &&[(u8, f32); 4]| {
                    let n = &names[w[0].0 as usize];
                    ["_hand", "_foot", "_toes", "_f"].iter().any(|k| n.contains(k))
                };
                w.iter().filter(lean).count() * 2 > w.len()
            })
            .collect();
        let keep = |i: usize| {
            let t = self.parts[i].tissue;
            if seg_of[i].is_none() && within(&self.parts[i]) {
                return None;
            }
            let room = if thin[i] { 0.0008 } else { fat.max(0.0012) };
            match t {
                Tissue::Guide | Tissue::Eye | Tissue::Tooth => None,
                Tissue::Muscle | Tissue::Fascia => Some(room),
                _ => Some(room + 0.0006),
            }
        };
        let over = |p: Vec3, keep: f32| -> Option<Vec3> {
            let (_, k) = shell.nearest(p, 0.06, |k| used[k as usize])?;
            let (q, m) = (cover.0[k as usize], cn[k as usize]);
            let (off, d) = (p.distance(q), (p - q).dot(m) + keep);
            // In a crease the nearest skin point does not face this one.
            let faces = off < 2.0 * keep || (p - q).dot(m) > 0.6 * off;
            (d > 0.0 && faces).then_some(m * -d)
        };
        // Bones move whole, each end by its own few millimetres, so a shin
        // can settle in a slim ankle without leaving the knee.
        let nudge = |i: usize, v: &[Vec3]| -> Vec<Vec3> {
            let k = keep(i).unwrap_or(0.001);
            let far = |from: Vec3| v.iter().copied().max_by(|a, b| a.distance_squared(from).total_cmp(&b.distance_squared(from)));
            let Some((a, b)) = far(v[0]).and_then(|a| Some((a, far(a)?))) else { return v.to_vec() };
            let along: Vec<f32> = v.iter().map(|&p| ((p - a).dot(b - a) / a.distance_squared(b).max(1e-9)).clamp(0.0, 1.0)).collect();
            let step = (v.len() / 1500).max(1);
            let mut ends = [Vec3::ZERO; 2];
            // Whichever stand pokes out least wins, the first one included.
            let mut best = (f32::MAX, ends);
            for _ in 0..24 {
                let (mut sum, mut worst) = (0.0, [Vec3::ZERO; 2]);
                for (&p, &t) in v.iter().zip(&along).step_by(step) {
                    if let Some(d) = over(p + ends[0].lerp(ends[1], t), k) {
                        sum += d.length_squared();
                        let w = &mut worst[usize::from(t > 0.5)];
                        if d.length_squared() > w.length_squared() {
                            *w = d;
                        }
                    }
                }
                if sum < best.0 {
                    best = (sum, ends);
                }
                if sum == 0.0 {
                    break;
                }
                for (e, w) in ends.iter_mut().zip(worst) {
                    *e = (*e + w * 0.4).clamp_length_max(0.022);
                }
            }
            v.iter().zip(&along).map(|(&p, &t)| p + best.1[0].lerp(best.1[1], t)).collect()
        };
        out = parallel(&all, |&i| {
            // The ribs and the spine hold each other in place.
            if seg_of[i].is_some_and(|s| s > 2) { nudge(i, &out[i]) } else { out[i].clone() }
        });
        // The back muscles of a strong person stand up beside the spine and
        // leave a furrow over it: there the vertebrae sink in, as one bent
        // column, and the ribs go with them where they join it.
        let (foot, up) = (to[0].a, (to[0].b - to[0].a).normalize_or(Vec3::Y));
        const RUNGS: usize = 40;
        let rung = |p: Vec3| ((p - foot).dot(up) / 0.02 + 6.0).clamp(0.0, (RUNGS - 1) as f32);
        let mut sunk = [Vec3::ZERO; RUNGS];
        let column = |i: usize| ["vertebra", "sacrum"].iter().any(|n| self.parts[i].name.contains(n)) && seg_of[i].is_some();
        let spine: Vec<Vec3> = all.iter().filter(|&&i| column(i)).flat_map(|&i| out[i].iter().step_by(5).copied()).collect();
        for &p in &spine {
            if let Some(d) = over(p, fat.max(0.0012)) {
                let r = &mut sunk[rung(p).round() as usize];
                if d.length_squared() > r.length_squared() {
                    *r = d.clamp_length_max(0.03);
                }
            }
        }
        for _ in 0..6 {
            let from = sunk;
            for i in 1..RUNGS - 1 {
                let mean = (from[i - 1] + from[i + 1]) * 0.5;
                // Never less than the skin asks for.
                if mean.length_squared() > from[i].length_squared() {
                    sunk[i] = mean;
                }
            }
        }
        let middle = |p: Vec3| {
            let near = |q: &&Vec3| (**q - p).dot(up).abs() < 0.015;
            let (sum, n) = spine.iter().filter(near).fold((Vec3::ZERO, 0.0), |(s, n), q| (s + *q, n + 1.0));
            if n > 0.0 { p.distance(sum / n) } else { f32::MAX }
        };
        if sunk.iter().any(|d| *d != Vec3::ZERO) {
            out = parallel(&all, |&i| {
                if seg_of[i].is_none_or(|s| s > 1) {
                    return out[i].clone();
                }
                let whole = column(i);
                let shift = |&p: &Vec3| {
                    let r = rung(p);
                    let d = sunk[r as usize].lerp(sunk[(r as usize + 1).min(RUNGS - 1)], r.fract());
                    let share = if whole { 1.0 } else { (1.3 - middle(p) / 0.08).clamp(0.0, 1.0) };
                    p + d * share
                };
                out[i].iter().map(shift).collect()
            });
        }
        for reach in [0.03, 0.02, 0.014, 0.010] {
            let sink: Vec<Vec<(Vec3, Vec3, u8)>> = parallel(&all, |&i| {
                let Some(k) = keep(i) else { return Vec::new() };
                if seg_of[i].is_some() {
                    return Vec::new();
                }
                let step = if reach > 0.015 { 3 } else { 2 };
                out[i]
                    .iter()
                    .zip(&side_of[i])
                    .step_by(step)
                    .filter_map(|(&p, &s)| over(p, k).map(|d| (p, d, s)))
                    .collect()
            });
            let field = Field::new(sink.into_iter().flatten().collect(), reach);
            out = parallel(&all, |&i| {
                if seg_of[i].is_some() {
                    return out[i].clone();
                }
                out[i].iter().zip(&side_of[i]).map(|(&p, &s)| p + field.at(p, s)).collect()
            });
        }
        // Last, the outer few millimetres are pressed together, not cut off, so
        // thin sheets keep their two sides and layers their order.
        let band = 0.004;
        out = parallel(&all, |&i| {
            let Some(k) = keep(i).filter(|_| seg_of[i].is_none()) else { return out[i].clone() };
            let press = |p: Vec3| {
                let Some((_, near)) = shell.nearest(p, 0.03, |k| used[k as usize]) else { return p };
                let (q, m) = (cover.0[near as usize], cn[near as usize]);
                let deep = (q - p).dot(m);
                let faces = deep > 0.0 || -deep > 0.6 * p.distance(q);
                if deep >= k + band || !faces {
                    return p;
                }
                p - m * (k + band * ((deep - k - band) / band).exp() - deep)
            };
            iron(i, &out[i], 6).iter().map(|&p| press(p)).collect()
        });
        Ok(InnerBody { positions: out, fat, follows: weights })
    }
}

/// Weights of a soft point from the bones of the segments it may follow.
fn blend(q: Vec3, touched: &[usize], trees: &[Tree]) -> [(u8, f32); 4] {
    let mut w: Vec<(u8, f32)> = touched
        .iter()
        .map(|&s| {
            let d2 = trees[s].nearest(q, 2.0, |_| true).map_or(4.0, |x| x.0);
            (s as u8, (1e-4 / (d2 + 1.6e-5)).powi(3))
        })
        .collect();
    w.sort_by(|a, b| b.1.total_cmp(&a.1));
    w.resize(4, (0, 0.0));
    let sum: f32 = w.iter().map(|x| x.1).sum::<f32>().max(1e-30);
    [0, 1, 2, 3].map(|k| (w[k].0, w[k].1 / sum))
}

/// Smooth pushes around sample points, fading to nothing away from them.
struct Field {
    samples: Vec<(Vec3, Vec3, u8)>,
    cells: HashMap<[i32; 3], Vec<u32>>,
    reach: f32,
}

impl Field {
    fn new(samples: Vec<(Vec3, Vec3, u8)>, reach: f32) -> Self {
        let mut cells: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
        for (i, s) in samples.iter().enumerate() {
            cells.entry((s.0 / reach).floor().as_ivec3().to_array()).or_default().push(i as u32);
        }
        Self { samples, cells, reach }
    }
    fn at(&self, p: Vec3, side: u8) -> Vec3 {
        let c = (p / self.reach).floor().as_ivec3();
        let (mut sum, mut all) = (Vec3::ZERO, 0.0);
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    let key = [c.x + x, c.y + y, c.z + z];
                    for &i in self.cells.get(&key).into_iter().flatten() {
                        let (q, d, s) = self.samples[i as usize];
                        if s != side && s * side != 0 {
                            continue;
                        }
                        let r2 = q.distance_squared(p) / (self.reach * self.reach);
                        if r2 < 1.0 {
                            let w = (1.0 - r2).powi(3);
                            sum += d * w;
                            all += w;
                        }
                    }
                }
            }
        }
        sum / (all + 0.6)
    }
}

/// Crown and nape, read off a skin.
fn head_ends(skin: &[Vec3], j: &mut HashMap<String, Vec3>) -> Option<()> {
    let crown = skin.iter().copied().max_by(|a, b| a.y.total_cmp(&b.y))?;
    let eyes = mid(*j.get("l_eye")?, *j.get("r_eye")?);
    let level = skin.iter().filter(|p| (p.y - eyes.y).abs() < 0.015 && (p.x - eyes.x).abs() < 0.12);
    let (lo, hi) = level.fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p.z), b.max(p.z)));
    j.insert("crown".into(), crown);
    j.insert("nape".into(), Vec3::new(eyes.x, eyes.y, lo + 0.45 * (hi - lo)));
    Some(())
}

/// Where `p` goes when the ring of skin around it moves from `rest` to `now`,
/// with the turn and stretch there.
fn ring_map(rest: &[Vec3], now: &[Vec3], p: Vec3, reach: f32, ok: impl Fn(usize) -> bool) -> (Mat3, Vec3) {
    let near = |i: &usize| ok(*i);
    let first = (0..rest.len()).filter(near).map(|i| rest[i].distance_squared(p)).fold(f32::MAX, f32::min).sqrt();
    let r2 = (first * reach).powi(2);
    let (mut sw, mut ca, mut cb) = (0.0, Vec3::ZERO, Vec3::ZERO);
    let mut ring: Vec<(usize, f32)> = Vec::new();
    for i in (0..rest.len()).filter(near) {
        let w = (1.0 - rest[i].distance_squared(p) / r2).max(0.0).powi(2);
        if w > 0.0 {
            ring.push((i, w));
            sw += w;
            ca += rest[i] * w;
            cb += now[i] * w;
        }
    }
    (ca, cb) = (ca / sw, cb / sw);
    let (mut h, mut g) = (Mat3::from_diagonal(Vec3::splat(1e-9)), Mat3::ZERO);
    for (i, w) in ring {
        let (a, b) = (rest[i] - ca, now[i] - cb);
        h += Mat3::from_cols(a * a.x, a * a.y, a * a.z) * w;
        g += Mat3::from_cols(b * a.x, b * a.y, b * a.z) * w;
    }
    let m = g * h.inverse();
    (m, cb + m * (p - ca))
}

/// The person's joints in the pose of `skin`, named as in the scan file, and
/// the direction across each elbow (left, right) toward its inner side.
pub(crate) fn person_joints(person: &Person, skin: &[Vec3]) -> Option<(HashMap<String, Vec3>, [Vec3; 2])> {
    let basis = Basis::builtin();
    let (mut rest, mut joints) = basis.evaluate(&person.body_coefficients, &person.head_coefficients);
    let means = basis.base.iter().chain(&basis.joint_rest);
    for (p, m) in rest.iter_mut().chain(joints.iter_mut()).zip(means) {
        let d = crate::basis::head_size_offset(*m, person.recipe.sex);
        for a in 0..3 {
            p[a] += d[a] * person.recipe.head_size;
        }
    }
    let rest: Vec<Vec3> = rest.into_iter().map(Vec3::from).collect();
    let find = |n: &str| basis.joints.iter().position(|j| j.name == n).map(|i| Vec3::from(joints[i]));
    // A joint moves with the ring of skin around it.
    let carry = |p: Vec3, reach: f32| ring_map(&rest, skin, p, reach, |_| true);
    let mut j = HashMap::new();
    let mut sides = [Vec3::X; 2];
    for (si, s) in ["l", "r"].into_iter().enumerate() {
        for (mhr, ours) in [
            ("uparm", "shoulder"),
            ("lowarm", "elbow"),
            ("wrist", "wrist"),
            ("upleg", "hip"),
            ("lowleg", "knee"),
            ("foot", "ankle"),
            ("ball", "ball"),
            ("clavicle", "clavicle"),
            ("eye", "eye"),
            ("thumb1", "finger0_0"),
            ("thumb2", "finger0_1"),
            ("thumb3", "finger0_2"),
            ("thumb_null", "finger0_tip"),
            ("index1", "finger1_1"),
            ("index2", "finger1_2"),
            ("index3", "finger1_3"),
            ("index_null", "finger1_tip"),
            ("middle1", "finger2_1"),
            ("middle2", "finger2_2"),
            ("middle3", "finger2_3"),
            ("middle_null", "finger2_tip"),
            ("ring1", "finger3_1"),
            ("ring2", "finger3_2"),
            ("ring3", "finger3_3"),
            ("ring_null", "finger3_tip"),
            ("pinky1", "finger4_1"),
            ("pinky2", "finger4_2"),
            ("pinky3", "finger4_3"),
            ("pinky_null", "finger4_tip"),
        ] {
            let p = find(&format!("{s}_{mhr}"))?;
            let reach = if ours.starts_with("finger") { 1.7 } else { 1.8 };
            j.insert(format!("{s}_{ours}"), carry(p, reach).1);
        }
        let k = |n: &str| find(&format!("{s}_{n}"));
        let reach = k("wrist")? - k("uparm")?;
        // The inner side of an elbow looks down and toward the body, and a
        // little back: a relaxed arm is turned in. A nearly straight elbow's own
        // hinge is only noise.
        let inner = Vec3::new(-reach.x.signum(), -1.0, 0.0).reject_from(reach).normalize_or(Vec3::NEG_Y);
        let (turn, _) = carry(mid(k("uparm")?, k("lowarm")?), 1.8);
        sides[si] = turn * (inner - Vec3::Z * 0.45);
        let (ankle, ball) = (j[&format!("{s}_ankle")], j[&format!("{s}_ball")]);
        let ahead = Vec3::new(ball.x - ankle.x, 0.0, ball.z - ankle.z).normalize();
        let left = ankle.x > 0.0;
        let far = skin
            .iter()
            .filter(|p| p.y < 0.05 && (p.x > 0.0) == left)
            .map(|p| (*p - ball).dot(ahead))
            .fold(0.0, f32::max);
        let tip = ball + ahead * (far - 0.004);
        j.insert(format!("{s}_toe"), Vec3::new(tip.x, 0.012, tip.z));
    }
    head_ends(skin, &mut j)?;
    Some((j, sides))
}

/// The person's joints (shoulders `l_shoulder`, knees, finger joints, eyes,
/// crown ...) in the pose that gave `skin`, by name, metres.
///
/// # Errors
/// If a joint cannot be placed.
pub fn landmarks(person: &Person, skin: &[[f32; 3]]) -> Result<HashMap<String, Vec3>, PersonError> {
    let skin: Vec<Vec3> = skin.iter().map(|&p| p.into()).collect();
    let found = person_joints(person, &skin);
    found.map(|x| x.0).ok_or_else(|| PersonError::Pose("a joint of the person is missing".into()))
}

/// The fit segment that owns each vertex of a person's skin.
fn skin_segments(names: &[String]) -> Vec<usize> {
    let b = Basis::builtin();
    let index = |n: &str| names.iter().position(|x| x == n).unwrap_or(0);
    let of: Vec<usize> = b
        .joints
        .iter()
        .map(|j| {
            let n = j.name.as_str();
            let (s, r) = n.split_once('_').unwrap_or(("c", n));
            let seg = match r {
                _ if s == "c" && r.starts_with("neck") => "neck".into(),
                _ if s == "c" && !r.starts_with("spine") => "head".into(),
                _ if s != "l" && s != "r" || r.starts_with("clav") => "torso".into(),
                _ if r.starts_with("eye") => "head".into(),
                _ if r.starts_with("uparm") => format!("{s}_arm"),
                _ if r.starts_with("lowarm") || r.starts_with("wrist_twist") => format!("{s}_radius"),
                _ if r.starts_with("wrist") || r.starts_with("pinky0") || r.starts_with("thumb0") => format!("{s}_hand"),
                _ if r.starts_with("upleg") => format!("{s}_thigh"),
                _ if r.starts_with("lowleg") => format!("{s}_shin"),
                _ if r.starts_with("ball") => format!("{s}_toes"),
                _ => {
                    let f = ["thumb", "index", "middle", "ring", "pinky"].iter().position(|f| r.starts_with(f));
                    let k = r.bytes().last().filter(u8::is_ascii_digit).map_or(2, |d| (d - b'1').min(2));
                    f.map_or(format!("{s}_foot"), |f| format!("{s}_f{f}{k}"))
                }
            };
            index(&seg)
        })
        .collect();
    b.skin_joints
        .iter()
        .zip(&b.skin_weights)
        .map(|(j, w)| {
            let k = (0..8).max_by(|&a, &c| w[a].total_cmp(&w[c])).unwrap_or(0);
            of[j[k] as usize]
        })
        .collect()
}
