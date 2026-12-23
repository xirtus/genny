// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Turn any adult body model into our sliders.
//!
//! Give [`fit`] the triangles of a body model in any mesh layout, any
//! units, Y or Z up, facing any way, in a T-pose, A-pose or arms down. It
//! stands the model up ([`align`]), takes the same tape measurements on it
//! and on our own body ([`Profile`]), and moves sex, mass and the 19
//! [`BodyShape`] sliders until the two agree. The answer is a
//! [`BodyPreset`]: a dozen numbers that rebuild the body with our own smooth
//! procedural mesh, skeleton and muscles. Nothing of the model itself is
//! kept: no vertex, triangle or texture ends up in the preset.
//!
//! Measurements are taken in horizontal slices, like a tape measure, at 48
//! heights from the ankles to the chin: girth around every piece of the
//! slice, how far the front and the back stand out on the middle line, and
//! how far the body reaches to each side. Our body is first posed with the
//! same arm and leg angles, so a T-pose model and our T-pose rest body are
//! compared the same way as two A-poses. Hands, feet, head and face are not
//! fitted, and neither is detail between the legs: a tape slice there sees
//! only the outline, and our body stays smooth.
//!
//! Adults only: the answer is always inside our adult range (sliders held to
//! +-3 standard deviations, adult mass per height).

use crate::body_shape::{AREAS, BodyArea, BodyDetail, BodyShape, DETAILS};
use crate::person::{BODY_COMPONENTS, Person, PersonError, PersonRecipe};
use foreplay_anatomy::pose::PoseSpec;
use std::collections::HashMap;
use std::fmt::Write as _;

/// A triangle mesh: positions and triangles (indices into positions).
#[derive(Clone, Debug, Default)]
pub struct FitMesh {
    pub positions: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

/// Why a model could not be fitted.
#[derive(Debug)]
pub enum FitError {
    /// No triangles, or indices outside the positions.
    Empty,
    /// The model's size could not be read as a standing adult; pass its
    /// height in [`FitOptions::height_m`].
    UnknownUnits(f32),
    /// Building one of our bodies failed.
    Person(PersonError),
    /// A file that should hold a mesh or a wrap doesn't.
    BadMesh(String),
}

impl std::fmt::Display for FitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "the model has no usable triangles"),
            Self::UnknownUnits(h) => write!(
                f,
                "the model is {h} units tall and that does not read as metres, centimetres, millimetres or inches of a standing adult; give its height in metres"
            ),
            Self::Person(e) => write!(f, "could not build our body: {e:?}"),
            Self::BadMesh(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for FitError {}

impl From<PersonError> for FitError {
    fn from(e: PersonError) -> Self {
        Self::Person(e)
    }
}

/// How the model was stood up.
#[derive(Clone, Debug, PartialEq)]
pub struct Alignment {
    /// Which source axis was up: "+Y", "-Z" and so on.
    pub up: String,
    /// Which source axis the person faces.
    pub facing: String,
    /// Source units per metre that were divided out (1 = metres, 100 = cm).
    pub units_per_metre: f32,
    /// True when the facing came from the feet; false when it was a guess.
    pub facing_from_feet: bool,
}

/// Choices for [`fit`].
#[derive(Clone, Debug)]
pub struct FitOptions {
    /// The person's real height, metres, when the model's units are unknown.
    pub height_m: Option<f32>,
    /// 0 woman .. 1 man, when known; `None` lets the fit choose.
    pub sex: Option<f32>,
    /// Body fat fraction for the preset (sets density, so it changes the
    /// mass that comes out, not the shape).
    pub body_fat: f32,
    /// Gauss-Newton rounds.
    pub rounds: usize,
    /// Threads for building bodies (0 = all cores).
    pub threads: usize,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            height_m: None,
            sex: None,
            body_fat: 0.25,
            rounds: 5,
            threads: 0,
        }
    }
}

// ---------------------------------------------------------------- align

fn bounds(p: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for v in p {
        for a in 0..3 {
            lo[a] = lo[a].min(v[a]);
            hi[a] = hi[a].max(v[a]);
        }
    }
    (lo, hi)
}

const AXES: [&str; 3] = ["X", "Y", "Z"];

/// Stands a model up in our space: metres, feet at y = 0, +Y up, facing +Z,
/// centred on the middle line. `height_m` overrides the unit guess.
///
/// # Errors
/// If the mesh is empty or its units can't be read.
pub fn align(mesh: &FitMesh, height_m: Option<f32>) -> Result<(FitMesh, Alignment), FitError> {
    let n = mesh.positions.len() as u32;
    if mesh.triangles.is_empty() || mesh.triangles.iter().flatten().any(|&i| i >= n) {
        return Err(FitError::Empty);
    }
    // Up: the axis along which the skin spreads most, weighting by surface
    // area. Torso and legs, most of the skin, run the full height; arms are
    // thin, so even a T-pose (as wide as it is tall) reads right.
    let mut sum = [0.0f64; 3];
    let mut sq = [0.0f64; 3];
    let mut total = 0.0f64;
    for t in &mesh.triangles {
        let [a, b, c] = t.map(|i| mesh.positions[i as usize]);
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let w = f64::from((n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt());
        total += w;
        for k in 0..3 {
            let m = f64::from(a[k] + b[k] + c[k]) / 3.0;
            sum[k] += w * m;
            sq[k] += w * m * m;
        }
    }
    let var = |k: usize| sq[k] / total.max(1e-30) - (sum[k] / total.max(1e-30)).powi(2);
    let up = (0..3)
        .max_by(|&a, &b| var(a).total_cmp(&var(b)))
        .unwrap_or(1);
    let mut p: Vec<[f32; 3]> = mesh.positions.clone();
    // Rotate so `up` becomes +Y (sign fixed below).
    for v in &mut p {
        *v = match up {
            1 => *v,
            2 => [v[0], v[2], -v[1]],
            _ => [-v[1], v[0], v[2]],
        };
    }
    let (lo, hi) = bounds(&p);
    let h = hi[1] - lo[1];
    // Feet at the bottom: the bottom 4% (two feet) spreads wider than the
    // top 4% (crown of the head).
    let band_area = |from: f32, to: f32| {
        let pts: Vec<[f32; 3]> = p
            .iter()
            .filter(|v| v[1] >= from && v[1] <= to)
            .cloned()
            .collect();
        if pts.is_empty() {
            return 0.0;
        }
        let (a, b) = bounds(&pts);
        (b[0] - a[0]) * (b[2] - a[2])
    };
    let flipped = band_area(hi[1] - 0.04 * h, hi[1]) > band_area(lo[1], lo[1] + 0.04 * h) * 1.15;
    if flipped {
        for v in &mut p {
            *v = [v[0], -v[1], -v[2]];
        }
    }
    // Units.
    let scale = match height_m {
        Some(m) => h / m,
        None => [1.0, 100.0, 1000.0, 39.37, 10.0]
            .into_iter()
            .find(|u| (1.2..=2.4).contains(&(h / u)))
            .ok_or(FitError::UnknownUnits(h))?,
    };
    let (lo, _) = bounds(&p);
    for v in &mut p {
        *v = [v[0] / scale, (v[1] - lo[1]) / scale, v[2] / scale];
    }
    let h = h / scale;
    // Width axis: the torso is wider than deep. Covariance of the points
    // between hips and chest, in the ground plane.
    let torso: Vec<[f32; 2]> = p
        .iter()
        .filter(|v| v[1] > 0.5 * h && v[1] < 0.68 * h)
        .map(|v| [v[0], v[2]])
        .collect();
    let c = torso
        .iter()
        .fold([0.0, 0.0], |a, q| [a[0] + q[0], a[1] + q[1]]);
    let c = [
        c[0] / torso.len().max(1) as f32,
        c[1] / torso.len().max(1) as f32,
    ];
    let (mut sxx, mut szz, mut sxz) = (0.0, 0.0, 0.0);
    for q in &torso {
        let (dx, dz) = (q[0] - c[0], q[1] - c[1]);
        sxx += dx * dx;
        szz += dz * dz;
        sxz += dx * dz;
    }
    let angle = 0.5 * (2.0 * sxz).atan2(sxx - szz); // major axis from +X
    let (s, co) = angle.sin_cos();
    for v in &mut p {
        let (x, z) = (v[0] - c[0], v[2] - c[1]);
        *v = [x * co + z * s, v[1], -x * s + z * co];
    }
    // Facing: toes reach further from the ankles than the heels do.
    let ank: Vec<&[f32; 3]> = p
        .iter()
        .filter(|v| v[1] > 0.055 * h && v[1] < 0.075 * h)
        .collect();
    let foot: Vec<&[f32; 3]> = p.iter().filter(|v| v[1] < 0.025 * h).collect();
    let mut facing_from_feet = false;
    let mut turn = false;
    if !ank.is_empty() && !foot.is_empty() {
        let az = ank.iter().map(|v| v[2]).sum::<f32>() / ank.len() as f32;
        let (fmin, fmax) = foot
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(v[2]), b.max(v[2])));
        let (fore, back) = (fmax - az, az - fmin);
        if (fore - back).abs() > 0.02 {
            facing_from_feet = true;
            turn = back > fore;
        }
    }
    if !facing_from_feet {
        // Buttocks stand out further behind the hip line than the belly
        // does in front, on most adults.
        let hips: Vec<f32> = p
            .iter()
            .filter(|v| v[1] > 0.47 * h && v[1] < 0.53 * h && v[0].abs() < 0.05 * h)
            .map(|v| v[2])
            .collect();
        if !hips.is_empty() {
            let m = hips.iter().sum::<f32>() / hips.len() as f32;
            let fwd = hips.iter().cloned().fold(f32::MIN, f32::max) - m;
            let bwd = m - hips.iter().cloned().fold(f32::MAX, f32::min);
            turn = fwd > bwd;
        }
    }
    if turn {
        for v in &mut p {
            *v = [-v[0], v[1], -v[2]];
        }
    }
    // Name the source axes that became up and front.
    let to_ours = |v: [f32; 3]| {
        let v = match up {
            1 => v,
            2 => [v[0], v[2], -v[1]],
            _ => [-v[1], v[0], v[2]],
        };
        let v = if flipped { [v[0], -v[1], -v[2]] } else { v };
        let v = [v[0] * co + v[2] * s, v[1], -v[0] * s + v[2] * co];
        if turn { [-v[0], v[1], -v[2]] } else { v }
    };
    let name_of = |want: usize| {
        let mut best = (0.0f32, String::new());
        for a in 0..3 {
            let mut e = [0.0; 3];
            e[a] = 1.0;
            let d = to_ours(e)[want];
            if d.abs() > best.0 {
                best = (
                    d.abs(),
                    format!("{}{}", if d > 0.0 { "+" } else { "-" }, AXES[a]),
                );
            }
        }
        best.1
    };
    let (up_name, facing) = (name_of(1), name_of(2));
    Ok((
        FitMesh {
            positions: p,
            triangles: mesh.triangles.clone(),
        },
        Alignment {
            up: up_name,
            facing,
            units_per_metre: scale,
            facing_from_feet,
        },
    ))
}

// ---------------------------------------------------------------- slices

/// Points where a horizontal plane cuts the mesh, grouped into the closed
/// pieces a tape would go around (torso, each leg, each arm).
fn slice(p: &[[f32; 3]], tris: &[[u32; 3]], y: f32) -> Vec<Vec<[f32; 2]>> {
    let mut pts: Vec<[f32; 2]> = Vec::new();
    let mut keys: HashMap<(i32, i32), usize> = HashMap::new();
    let mut parent: Vec<usize> = Vec::new();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut id = |q: [f32; 2], pts: &mut Vec<[f32; 2]>, parent: &mut Vec<usize>| {
        let k = (
            (q[0] * 5000.0).round() as i32,
            (q[1] * 5000.0).round() as i32,
        );
        *keys.entry(k).or_insert_with(|| {
            pts.push(q);
            parent.push(pts.len() - 1);
            pts.len() - 1
        })
    };
    for t in tris {
        let v = t.map(|i| p[i as usize]);
        let mut cut: [[f32; 2]; 3] = [[0.0; 2]; 3];
        let mut n = 0;
        for e in 0..3 {
            let (a, b) = (v[e], v[(e + 1) % 3]);
            // Same edge, same point, whichever triangle it comes from (meshes
            // that are not welded give each triangle its own corners).
            let (a, b) = if (a[0], a[1], a[2]) < (b[0], b[1], b[2]) {
                (a, b)
            } else {
                (b, a)
            };
            if (a[1] < y) != (b[1] < y) {
                let s = (y - a[1]) / (b[1] - a[1]);
                cut[n] = [a[0] + s * (b[0] - a[0]), a[2] + s * (b[2] - a[2])];
                n += 1;
            }
        }
        if n == 2 {
            let i = id(cut[0], &mut pts, &mut parent);
            let j = id(cut[1], &mut pts, &mut parent);
            let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
            if ri != rj {
                parent[ri] = rj;
            }
        }
    }
    let mut groups: HashMap<usize, Vec<[f32; 2]>> = HashMap::new();
    for i in 0..pts.len() {
        let r = find(&mut parent, i);
        groups.entry(r).or_default().push(pts[i]);
    }
    let mut out: Vec<Vec<[f32; 2]>> = groups.into_values().filter(|g| g.len() >= 6).collect();
    // Bits of a model (buttons, an unwelded seam) that sit inside a bigger
    // piece are not separate limbs: fold pieces whose box lies inside another.
    out.sort_by_key(|g| std::cmp::Reverse(g.len()));
    let mut kept: Vec<Vec<[f32; 2]>> = Vec::new();
    for g in out {
        let gb = box2(&g);
        if let Some(k) = kept.iter_mut().find(|k| {
            let kb = box2(k);
            gb[0] >= kb[0] - 0.005
                && gb[1] >= kb[1] - 0.005
                && gb[2] <= kb[2] + 0.005
                && gb[3] <= kb[3] + 0.005
        }) {
            k.extend(g);
        } else {
            kept.push(g);
        }
    }
    kept
}

/// Girth of the torso at a height, leaving out arms that touch it: only
/// points within `half` of the middle line count.
fn torso_tape(p: &[[f32; 3]], tris: &[[u32; 3]], y: f32, half: f32) -> f32 {
    slice(p, tris, y)
        .iter()
        .filter(|g| g.iter().any(|q| q[0].abs() < 0.03))
        .map(|g| {
            let pts: Vec<[f32; 2]> = g.iter().filter(|q| q[0].abs() < half).copied().collect();
            hull_perimeter(&pts)
        })
        .fold(0.0, f32::max)
}

/// Every segment where a horizontal plane cuts the mesh, as (x, z) pairs.
fn slice_segments(p: &[[f32; 3]], tris: &[[u32; 3]], y: f32) -> Vec<[[f32; 2]; 2]> {
    let mut out = Vec::new();
    for t in tris {
        let v = t.map(|i| p[i as usize]);
        let mut cut = [[0.0f32; 2]; 2];
        let mut n = 0;
        for e in 0..3 {
            let (a, b) = (v[e], v[(e + 1) % 3]);
            if (a[1] < y) != (b[1] < y) && n < 2 {
                let s = (y - a[1]) / (b[1] - a[1]);
                cut[n] = [a[0] + s * (b[0] - a[0]), a[2] + s * (b[2] - a[2])];
                n += 1;
            }
        }
        if n == 2 {
            out.push(cut);
        }
    }
    out
}

/// Front-most skin straight ahead of `x` on a cut (exact, between points).
fn front_at(segs: &[[[f32; 2]; 2]], x: f32) -> Option<f32> {
    segs.iter()
        .filter(|s| (s[0][0] - x) * (s[1][0] - x) <= 0.0 && (s[0][0] - s[1][0]).abs() > 1e-7)
        .map(|s| s[0][1] + (x - s[0][0]) / (s[1][0] - s[0][0]) * (s[1][1] - s[0][1]))
        .fold(None, |m: Option<f32>, z| Some(m.map_or(z, |m| m.max(z))))
}

fn box2(g: &[[f32; 2]]) -> [f32; 4] {
    g.iter()
        .fold([f32::MAX, f32::MAX, f32::MIN, f32::MIN], |b, q| {
            [
                b[0].min(q[0]),
                b[1].min(q[1]),
                b[2].max(q[0]),
                b[3].max(q[1]),
            ]
        })
}

/// Perimeter of the convex hull: what a tape measure reads.
fn hull_perimeter(pts: &[[f32; 2]]) -> f32 {
    let mut p: Vec<[f32; 2]> = pts.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup();
    if p.len() < 3 {
        return 0.0;
    }
    let cross = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut h: Vec<[f32; 2]> = Vec::with_capacity(2 * p.len());
    for pass in 0..2 {
        let start = h.len();
        let it: Box<dyn Iterator<Item = &[f32; 2]>> = if pass == 0 {
            Box::new(p.iter())
        } else {
            Box::new(p.iter().rev())
        };
        for &q in it {
            while h.len() >= start + 2 && cross(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
                h.pop();
            }
            h.push(q);
        }
        h.pop();
    }
    (0..h.len())
        .map(|i| {
            let (a, b) = (h[i], h[(i + 1) % h.len()]);
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
        })
        .sum()
}

/// Slice heights, as fractions of standing height: ankles to chin.
pub const SLICES: usize = 64;

fn slice_height(i: usize) -> f32 {
    0.03 + 0.85 * i as f32 / (SLICES - 1) as f32
}

fn slice_index(f: f32) -> usize {
    (((f - 0.03) / 0.85 * (SLICES - 1) as f32).round().max(0.0) as usize).min(SLICES - 1)
}

/// Columns across the body where the front and back outlines are read, as
/// fractions of height from the middle line (+ is the person's left). At
/// chest height they run through the breastbone, each breast's inner slope
/// and peak and its outer side; at the hips through the buttocks.
pub const BANDS: usize = 7;
const BAND_X: [f32; BANDS] = [-0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09];
const BAND_HALF: f32 = 0.012;

/// The tape measurements and outlines of one standing body.
#[derive(Clone, Debug)]
pub struct Profile {
    /// Standing height, metres.
    pub height_m: f32,
    /// How far each arm hangs below horizontal, degrees (0 = T-pose).
    pub arm_drop_deg: f32,
    /// Gap between the ankles over leg length, as an angle, degrees.
    pub leg_spread_deg: f32,
    /// Per slice: sum of the girths of every piece, metres.
    pub girth: [f32; SLICES],
    /// Per slice: girth of the piece on the middle line (torso), metres.
    pub torso: [f32; SLICES],
    /// Per slice: width of that piece, metres.
    pub width: [f32; SLICES],
    /// Per slice and column: front of the body (+Z), metres.
    pub front: [[f32; BANDS]; SLICES],
    /// Per slice and column: back of the body (-Z), metres.
    pub back: [[f32; BANDS]; SLICES],
    /// Per slice: half the full width, arms included.
    pub reach: [f32; SLICES],
    /// Per slice, average of both sides: the gap from the middle line to
    /// the first skin (between the thighs; 0 where they touch or join), and
    /// the widest gap further out (between arm and chest, or hand and hip).
    /// These change smoothly where the count of pieces jumps.
    pub gaps: [[f32; 2]; SLICES],
    /// Named anatomical measures (see [`Profile::measures`]).
    pub tape: Vec<(&'static str, f32)>,
    /// Middle of the waist, front to back, before centring (metres).
    pub mid_z: f32,
}

/// Body regions for the gap report, by slice height.
pub const REGIONS: [(&str, f32, f32); 6] = [
    ("lower legs", 0.0, 0.30),
    ("thighs", 0.30, 0.46),
    ("hips and buttocks", 0.46, 0.57),
    ("waist and belly", 0.57, 0.66),
    ("chest and breasts", 0.66, 0.80),
    ("shoulders and neck", 0.80, 1.0),
];

impl Profile {
    /// Measures an aligned body (metres, +Y up, feet at 0, facing +Z).
    #[must_use]
    pub fn measure(p: &[[f32; 3]], tris: &[[u32; 3]]) -> Self {
        let (lo, hi) = bounds(p);
        let h = hi[1] - lo[1];
        let mut girth = [0.0; SLICES];
        let mut torso = [0.0; SLICES];
        let mut width = [0.0; SLICES];
        let mut front = [[0.0; BANDS]; SLICES];
        let mut back = [[0.0; BANDS]; SLICES];
        let mut reach = [0.0; SLICES];
        let mut gaps = [[0.0; 2]; SLICES];
        let mut slices = Vec::with_capacity(SLICES);
        for i in 0..SLICES {
            let pieces = slice(p, tris, lo[1] + slice_height(i) * h);
            girth[i] = pieces.iter().map(|g| hull_perimeter(g)).sum();
            if let Some(t) = pieces
                .iter()
                .filter(|g| g.iter().any(|q| q[0].abs() < 0.05 * h))
                .max_by(|a, b| hull_perimeter(a).total_cmp(&hull_perimeter(b)))
            {
                torso[i] = hull_perimeter(t);
                let b = box2(t);
                width[i] = b[2] - b[0];
            }
            // Outlines: only points near the trunk, so arms hanging close
            // by don't count as chest or hips.
            let near: Vec<[f32; 2]> = pieces
                .iter()
                .flatten()
                .filter(|q| q[0].abs() < 0.11 * h)
                .copied()
                .collect();
            for (k, &bx) in BAND_X.iter().enumerate() {
                let x = bx * h;
                let mut col: Vec<f32> = near
                    .iter()
                    .filter(|q| (q[0] - x).abs() < BAND_HALF * h)
                    .map(|q| q[1])
                    .collect();
                if col.is_empty() {
                    // A gap (between the legs, beside a narrow waist): the
                    // nearest skin to that column.
                    let d = near.iter().fold(f32::MAX, |m, q| m.min((q[0] - x).abs()));
                    col = near
                        .iter()
                        .filter(|q| (q[0] - x).abs() < d + 0.005 * h)
                        .map(|q| q[1])
                        .collect();
                }
                if !col.is_empty() {
                    front[i][k] = col.iter().copied().fold(f32::MIN, f32::max);
                    back[i][k] = col.iter().copied().fold(f32::MAX, f32::min);
                }
            }
            let (l, r) = pieces
                .iter()
                .flatten()
                .fold((0.0f32, 0.0f32), |(l, r), q| (l.max(q[0]), r.max(-q[0])));
            reach[i] = 0.5 * (l + r);
            for side in [1.0f32, -1.0] {
                let mut xs: Vec<f32> = pieces
                    .iter()
                    .filter(|g| g.iter().any(|q| q[0] * side > 0.0))
                    .flat_map(|g| {
                        // A piece across the middle line closes the inner gap.
                        let across = g.iter().any(|q| q[0] * side <= 0.0);
                        g.iter()
                            .map(move |q| if across { 0.0 } else { q[0] * side })
                            .filter(|x| *x >= 0.0)
                    })
                    .collect();
                if xs.is_empty() {
                    continue;
                }
                xs.sort_by(f32::total_cmp);
                gaps[i][0] += 0.5 * xs[0];
                let outer = xs
                    .windows(2)
                    .filter(|w| w[0] > 0.03 * h)
                    .map(|w| w[1] - w[0])
                    .fold(0.0f32, f32::max);
                gaps[i][1] += 0.5 * outer;
            }
            slices.push(near);
        }
        let mid = BANDS / 2;
        let wi = slice_index(0.61);
        let zc = 0.5 * (front[wi][mid] + back[wi][mid]);
        for i in 0..SLICES {
            for k in 0..BANDS {
                front[i][k] -= zc;
                back[i][k] -= zc;
            }
        }
        for s in &mut slices {
            for q in s.iter_mut() {
                q[1] -= zc;
            }
        }
        // Arm angle: the points beyond the shoulders, above the hips.
        let mut drops = Vec::new();
        for side in [1.0f32, -1.0] {
            let arm: Vec<[f32; 2]> = p
                .iter()
                .filter(|v| v[0] * side > 0.2 * h && v[1] > lo[1] + 0.4 * h)
                .map(|v| [v[0] * side, v[1]])
                .collect();
            if arm.len() < 30 {
                drops.push(80.0);
                continue;
            }
            let n = arm.len() as f32;
            let c = arm
                .iter()
                .fold([0.0, 0.0], |a, q| [a[0] + q[0] / n, a[1] + q[1] / n]);
            let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
            for q in &arm {
                let (dx, dy) = (q[0] - c[0], q[1] - c[1]);
                sxx += dx * dx;
                syy += dy * dy;
                sxy += dx * dy;
            }
            let a = 0.5 * (2.0 * sxy).atan2(sxx - syy);
            drops.push((-a).to_degrees().clamp(-30.0, 85.0));
        }
        let arm_drop_deg = 0.5 * (drops[0] + drops[1]);
        let ank = slice(p, tris, lo[1] + 0.06 * h);
        let mut cx: Vec<f32> = ank
            .iter()
            .map(|g| g.iter().map(|q| q[0]).sum::<f32>() / g.len() as f32)
            .collect();
        cx.sort_by(f32::total_cmp);
        let gap = if cx.len() >= 2 {
            cx[cx.len() - 1] - cx[0]
        } else {
            0.0
        };
        let leg_spread_deg = (0.5 * gap / (0.45 * h)).atan().to_degrees();
        let mut prof = Self {
            height_m: h,
            arm_drop_deg,
            leg_spread_deg,
            girth,
            torso,
            width,
            front,
            back,
            reach,
            gaps,
            tape: Vec::new(),
            mid_z: zc,
        };
        let _ = slices;
        prof.tape = prof.measures(p, tris, lo[1]);
        prof
    }

    /// Named anatomical measures, centimetres (heights in % of height,
    /// slopes in degrees).
    fn measures(&self, p: &[[f32; 3]], tris: &[[u32; 3]], floor: f32) -> Vec<(&'static str, f32)> {
        let h = self.height_m;
        let cm = |m: f32| m * 100.0;
        let range = |a: f32, b: f32| slice_index(a)..=slice_index(b);
        let arg = |a: f32, b: f32, f: &dyn Fn(usize) -> f32, max: bool| {
            range(a, b)
                .filter(|&i| f(i) > 0.0 || !max)
                .max_by(|&i, &j| {
                    if max {
                        f(i).total_cmp(&f(j))
                    } else {
                        f(j).total_cmp(&f(i))
                    }
                })
                .unwrap_or(slice_index(a))
        };
        let pct = |i: usize| 100.0 * slice_height(i);
        let side_front = |i: usize| {
            self.front[i][1]
                .max(self.front[i][2])
                .max(self.front[i][4])
                .max(self.front[i][5])
        };
        let side_back = |i: usize| {
            -self.back[i][1]
                .min(self.back[i][2])
                .min(self.back[i][4])
                .min(self.back[i][5])
        };
        let t = |i: usize| self.torso[i];
        // Chest: the bust is the slice where the breasts stand out most.
        // A flat-topped profile has no single peak: take the middle of the
        // slices within 3 mm of the most forward one.
        let bust = {
            let top = range(0.66, 0.78).map(side_front).fold(f32::MIN, f32::max);
            let near: Vec<usize> = range(0.66, 0.78)
                .filter(|&i| side_front(i) >= top - 0.003)
                .collect();
            near[near.len() / 2]
        };
        let fold = arg(0.60, slice_height(bust), &side_front, false);
        let under = arg(0.62, slice_height(bust), &t, false);
        let upper = slice_index(slice_height(bust) + 0.06);
        // Across the bust, 5 mm columns: two peaks and the valley. The bust
        // slice may sit a little off the peaks, so take the fullest of the
        // cuts around it.
        let mut best: Option<(f32, f32, f32)> = None; // spacing, cleavage, peak z
        for dy in [-0.01f32, -0.005, 0.0, 0.005, 0.01] {
            let segs = slice_segments(p, tris, floor + (slice_height(bust) + dy) * h);
            let cols: Vec<(f32, f32)> = (-24..=24)
                .filter_map(|k| {
                    let x = k as f32 * 0.005;
                    front_at(&segs, x).map(|z| (x, z - self.mid_z))
                })
                .filter(|c| c.0.abs() < 0.12 * h)
                .collect();
            let peak = |sd: f32| {
                cols.iter()
                    .filter(|c| c.0 * sd > 0.01 * h)
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .copied()
            };
            if let (Some(l), Some(r)) = (peak(1.0), peak(-1.0)) {
                let valley = cols
                    .iter()
                    .filter(|c| c.0 > r.0 && c.0 < l.0)
                    .map(|c| c.1)
                    .fold(f32::MAX, f32::min);
                let top = 0.5 * (l.1 + r.1);
                if best.is_none_or(|b| top > b.2) {
                    best = Some((
                        l.0 - r.0,
                        if valley < f32::MAX { top - valley } else { 0.0 },
                        top,
                    ));
                }
            }
        }
        let (spacing, cleavage) = best.map_or((0.0, 0.0), |b| (b.0, b.1));
        // The ribcage below the breasts sets how wide the torso is, so arms
        // resting against the chest stay out of the bust tape.
        let half = {
            let pieces = slice(p, tris, floor + 0.62 * h);
            let w = pieces
                .iter()
                .filter(|g| g.iter().any(|q| q[0].abs() < 0.03))
                .flatten()
                .fold(0.0f32, |m, q| m.max(q[0].abs()));
            1.15 * w
        };
        let projection = side_front(bust) - side_front(fold);
        let slope = ((side_front(bust) - side_front(upper))
            / ((slice_height(upper) - slice_height(bust)) * h))
            .atan()
            .to_degrees();
        // Buttocks.
        let seat = arg(0.42, 0.58, &side_back, true);
        let small = arg(slice_height(seat), 0.66, &side_back, false);
        let gfold = range(0.30, slice_height(seat))
            .rev()
            .find(|&i| side_back(i) < side_back(seat) - 0.6 * (side_back(seat) - side_back(small)))
            .unwrap_or(slice_index(0.40));
        vec![
            ("height", cm(h)),
            (
                "bust girth",
                // The fullest of the cuts within a slice of the bust: one slice
                // up or down mustn't change the reading.
                cm((-4..=4)
                    .map(|d| {
                        let y = slice_height(bust)
                            + 0.25 * d as f32 * (slice_height(1) - slice_height(0));
                        torso_tape(p, tris, floor + y * h, half)
                    })
                    .fold(0.0f32, f32::max)),
            ),
            (
                "underbust girth",
                cm(torso_tape(p, tris, floor + slice_height(under) * h, half)),
            ),
            ("bust height %", pct(bust)),
            ("breast projection", cm(projection)),
            ("breast spacing", cm(spacing)),
            ("cleavage depth", cm(cleavage)),
            ("upper breast slope deg", slope),
            ("breast fold height %", pct(fold)),
            (
                "waist girth",
                cm({
                    let w = range(0.57, 0.66)
                        .map(t)
                        .filter(|&g| g > 0.0)
                        .fold(f32::MAX, f32::min);
                    if w == f32::MAX { 0.0 } else { w }
                }),
            ),
            (
                "hip girth",
                cm(range(0.45, 0.56).map(t).fold(0.0, f32::max)),
            ),
            (
                "hip width",
                cm(range(0.45, 0.56).map(|i| self.width[i]).fold(0.0, f32::max)),
            ),
            ("buttock projection", cm(side_back(seat) - side_back(small))),
            ("buttock height %", pct(seat)),
            ("gluteal fold height %", pct(gfold)),
            (
                "belly depth",
                cm(range(0.52, 0.64)
                    .map(|i| self.front[i][BANDS / 2] - self.back[i][BANDS / 2])
                    .fold(0.0, f32::max)),
            ),
            (
                "thigh girth (two-leg average)",
                cm(range(0.36, 0.45).map(|i| self.girth[i]).fold(0.0, f32::max) * 0.5),
            ),
            (
                "calf girth",
                cm(range(0.15, 0.26).map(|i| self.girth[i]).fold(0.0, f32::max) * 0.5),
            ),
            (
                "shoulder slice width",
                cm(range(0.78, 0.82).map(|i| self.width[i]).fold(0.0, f32::max)),
            ),
        ]
    }

    /// Differences from `target`, centimetres, one number per measurement.
    #[must_use]
    pub fn residuals(&self, target: &Profile) -> Vec<f32> {
        let mut r = Vec::with_capacity((7 + 2 * BANDS) * SLICES);
        for i in 0..SLICES {
            r.push(50.0 * (self.girth[i] - target.girth[i]));
            r.push(50.0 * (self.torso[i] - target.torso[i]));
            r.push(50.0 * (self.width[i] - target.width[i]));
            r.push(50.0 * (self.reach[i] - target.reach[i]));
            // Where one body has its legs (or arms) joined to the trunk and
            // the other not, the trunk's girth jumps (the cost caps it); the
            // gaps carry that difference smoothly, so the fit can follow it.
            for g in 0..2 {
                r.push(140.0 * (self.gaps[i][g] - target.gaps[i][g]));
            }
            for k in 0..BANDS {
                r.push(70.0 * (self.front[i][k] - target.front[i][k]));
                r.push(70.0 * (self.back[i][k] - target.back[i][k]));
            }
            r.push(0.0);
        }
        r
    }

    /// Root mean square difference per [`REGIONS`] entry, centimetres:
    /// where our body can't follow the model.
    #[must_use]
    pub fn region_gaps(&self, target: &Profile) -> Vec<(&'static str, f32)> {
        let r = self.residuals(target);
        let per = r.len() / SLICES;
        REGIONS
            .iter()
            .map(|&(name, a, b)| {
                let rows: Vec<f32> = (0..SLICES)
                    .filter(|&i| slice_height(i) >= a && slice_height(i) < b)
                    .flat_map(|i| r[i * per..(i + 1) * per].iter().copied())
                    .collect();
                (name, rms(&rows))
            })
            .collect()
    }
}

// ---------------------------------------------------------------- preset

/// A body that came out of [`fit`]: only numbers, nothing of the source.
#[derive(Clone, Debug, PartialEq)]
pub struct BodyPreset {
    pub name: String,
    /// 0 woman .. 1 man (face and skeleton; the shape is in `scan`).
    pub sex: f32,
    pub height_m: f32,
    /// Mass of the finished body, kg (from its volume and `body_fat`).
    pub mass_kg: f32,
    pub body_fat: f32,
    /// Scan body shape components ([`BODY_COMPONENTS`] numbers, standard
    /// deviations of Meta's MHR scan space). `None` = the average scan body
    /// at `mass_kg`, shaped by the sliders only.
    pub scan: Option<[f32; BODY_COMPONENTS]>,
    /// Sliders and detail controls.
    pub shape: BodyShape,
    /// [`PersonRecipe::head_size`] (1 = the usual head).
    pub head_size: f32,
    /// [`PersonRecipe::sculpt`] and [`PersonRecipe::measured`]. Presets
    /// written before the sculpted body have neither line and read as 0,
    /// so they keep the plain scan body they were fitted on.
    pub sculpt: f32,
    pub measured: f32,
    /// A wrap ([`crate::body_wrap`]): one rest offset per skin vertex,
    /// added after the sliders. Kept in its own `.fpwrap` file beside the
    /// preset, never in the `.fpbody` text.
    pub wrap: Option<std::sync::Arc<Vec<[f32; 3]>>>,
}

impl BodyPreset {
    /// The recipe for this body (without `scan`, the whole shape; with it,
    /// use [`BodyPreset::person`]). Faces and skin come from `seed`.
    #[must_use]
    pub fn recipe(&self, seed: u64) -> PersonRecipe {
        PersonRecipe {
            seed,
            sex: self.sex,
            height_m: self.height_m,
            mass_kg: if self.scan.is_some() {
                None
            } else {
                Some(self.mass_kg)
            },
            body_fat: self.body_fat,
            variety: 0.0,
            body: self.shape,
            head_size: self.head_size,
            sculpt: self.sculpt,
            measured: self.measured,
            ..PersonRecipe::default()
        }
    }

    /// Builds the person.
    ///
    /// # Errors
    /// If the anatomy fit fails.
    pub fn person(&self, seed: u64) -> Result<Person, PersonError> {
        let mut p = match self.scan {
            Some(c) => Person::from_measured(&self.recipe(seed), c)?,
            None => Person::new(&self.recipe(seed))?,
        };
        if let Some(w) = &self.wrap {
            if w.len() == p.body.rest_positions.len() {
                p.add_rest_offsets(w);
            }
        }
        Ok(p)
    }

    /// Reads `NAME.fpbody` and, when there is one beside it, `NAME.fpwrap`.
    ///
    /// # Errors
    /// If the preset can't be read, or the wrap file is broken.
    pub fn load(path: &std::path::Path) -> Result<Self, FitError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| FitError::BadMesh(format!("{}: {e}", path.display())))?;
        let mut p = Self::from_text(&text);
        let w = path.with_extension("fpwrap");
        if let Ok(bytes) = std::fs::read(&w) {
            p.wrap = Some(std::sync::Arc::new(crate::body_wrap::read_wrap(&bytes)?));
        }
        Ok(p)
    }

    /// A built-in body: a lean, muscular man of 1.69 m, wrapped onto Blender
    /// Studio's CC0 realistic male sculpt with muscle, forearms, buttocks
    /// and calves shaped on top (`data/README.md`). Our own head, hands and
    /// feet; the face comes from the seed given to [`BodyPreset::person`].
    #[must_use]
    pub fn athletic_man() -> Self {
        let mut p = Self::from_text(include_str!("../data/athletic_man.fpbody"));
        let wrap = crate::body_wrap::read_wrap(include_bytes!("../data/athletic_man.fpwrap"))
            .expect("the built-in wrap reads");
        p.wrap = Some(std::sync::Arc::new(wrap));
        p
    }

    /// The same body without its wrap: sliders only.
    #[must_use]
    pub fn without_wrap(&self) -> Self {
        Self { wrap: None, ..self.clone() }
    }

    /// The preset as a small text file (`.fpbody`).
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(
            s,
            "# Foreplay body preset: our own procedural body, fitted by tape measure."
        );
        let _ = writeln!(
            s,
            "# Load with foreplay_people::body_fit::BodyPreset::from_text, build with .person(seed)."
        );
        let _ = writeln!(s, "name = {:?}", self.name);
        let _ = writeln!(s, "sex = {:.3}", self.sex);
        let _ = writeln!(s, "height_m = {:.3}", self.height_m);
        let _ = writeln!(s, "mass_kg = {:.1}", self.mass_kg);
        let _ = writeln!(s, "body_fat = {:.3}", self.body_fat);
        if let Some(c) = &self.scan {
            let v: Vec<String> = c.iter().map(|x| format!("{x:.3}")).collect();
            let _ = writeln!(s, "scan = {}", v.join(", "));
        }
        let _ = writeln!(s, "head_size = {:.3}", self.head_size);
        let _ = writeln!(s, "sculpt = {:.3}", self.sculpt);
        let _ = writeln!(s, "measured = {:.3}", self.measured);
        for a in BodyArea::ALL {
            let _ = writeln!(s, "{} = {:.2}", a.name(), self.shape.get(a));
        }
        for d in BodyDetail::ALL {
            let _ = writeln!(s, "{} = {:.2}", d.name(), self.shape.detail(d));
        }
        s
    }

    /// Reads [`BodyPreset::to_text`]. Unknown lines are skipped, missing
    /// sliders stay 0.
    #[must_use]
    pub fn from_text(text: &str) -> Self {
        let mut p = BodyPreset {
            name: String::new(),
            sex: 0.5,
            height_m: 1.70,
            mass_kg: 65.0,
            body_fat: 0.25,
            scan: None,
            shape: BodyShape::SCAN,
            head_size: 1.0,
            sculpt: 0.0,
            measured: 0.0,
            wrap: None,
        };
        for line in text.lines() {
            let line = line.trim();
            if line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let (k, v) = (k.trim(), v.trim());
            if k == "name" {
                p.name = v.trim_matches('"').to_string();
                continue;
            }
            if k == "scan" {
                let mut c = [0.0; BODY_COMPONENTS];
                for (slot, w) in c.iter_mut().zip(v.split(',')) {
                    *slot = w.trim().parse().unwrap_or(0.0);
                }
                p.scan = Some(c);
                continue;
            }
            let Ok(x) = v.parse::<f32>() else { continue };
            match k {
                "sex" => p.sex = x.clamp(0.0, 1.0),
                "height_m" => p.height_m = x,
                "mass_kg" => p.mass_kg = x,
                "body_fat" => p.body_fat = x,
                "head_size" => p.head_size = x.clamp(0.0, 2.5),
                "sculpt" => p.sculpt = x.clamp(0.0, 1.0),
                "measured" => p.measured = x.clamp(0.0, 1.0),
                _ => {
                    if let Some(a) = BodyArea::from_name(k) {
                        p.shape.set(a, x);
                    } else if let Some(d) = BodyDetail::from_name(k) {
                        p.shape.set_detail(d, x);
                    }
                }
            }
        }
        p
    }
}

// ---------------------------------------------------------------- fit

/// What [`fit`] found.
#[derive(Clone, Debug)]
pub struct BodyFit {
    pub preset: BodyPreset,
    pub alignment: Alignment,
    /// The source model, stood up (for pictures; never saved by us).
    pub source: FitMesh,
    pub source_profile: Profile,
    pub fitted_profile: Profile,
    /// Our body, posed like the source.
    pub fitted: FitMesh,
    /// Root mean square of every tape difference, centimetres.
    pub rms_cm: f32,
    /// Same, for the best plain body of that height and mass, before any
    /// shape was fitted.
    pub start_rms_cm: f32,
    /// [`Profile::region_gaps`] of the fit: where our body can't follow.
    pub gaps: Vec<(&'static str, f32)>,
    /// Sliders or scan components that ended on their limit (the model is
    /// beyond our range there).
    pub at_limit: Vec<String>,
    /// How many of our bodies were built.
    pub builds: usize,
    /// The pose our body was fitted in, and the move from that pose's
    /// skin to `fitted` (for [`crate::body_wrap::wrap`]).
    pub pose: PoseSpec,
    pub shift: [f32; 3],
}

/// Parameters: sex, the scan components, then the sliders.
const C0: usize = 1;
const S0: usize = C0 + BODY_COMPONENTS;
/// Then the detail controls (centimetres).
const D0: usize = S0 + AREAS;
/// Then the pose of the feet: toes pointed down, tens of degrees (feet
/// shaped for heels). Pose only; not part of the preset.
const FOOT: usize = D0 + DETAILS;
/// Then the arms swung back (+) or forward, tens of degrees. Pose only.
const SWING: usize = FOOT + 1;
/// Then the head and neck tipped forward (+) or back, tens of degrees.
/// Pose only.
const NOD: usize = SWING + 1;
/// Then the head size, as [`PersonRecipe::head_size`] minus 1.
const HEAD: usize = NOD + 1;
const P: usize = HEAD + 1;
/// Sliders may go this far (standard deviations among adults).
pub const SLIDER_LIMIT: f32 = 4.0;
/// Scan components may go this far: the 90 lb to 300 lb range needs the
/// mass component well past the scanned population.
pub const SCAN_LIMIT: f32 = 6.0;

/// Cost of one standard deviation, in centimetres of tape difference, so
/// shapes the tape can't see stay at the average.
fn prior(k: usize) -> f32 {
    match k {
        0 => 0.0,
        k if k == C0 || k == C0 + 1 => 0.05,
        k if k < S0 => 0.25,
        k if k < D0 => 0.5,
        k if k < FOOT => 0.3,
        FOOT | SWING | NOD => 0.05,
        _ => 0.3,
    }
}

fn limit(k: usize) -> (f32, f32) {
    match k {
        0 => (0.0, 1.0),
        k if k < S0 => (-SCAN_LIMIT, SCAN_LIMIT),
        k if k < D0 => (-SLIDER_LIMIT, SLIDER_LIMIT),
        k if k < FOOT => {
            let d = BodyDetail::ALL[k - D0];
            // Too fine for 64 cuts to see; set by hand.
            if matches!(d, BodyDetail::Navel | BodyDetail::BreastFold) {
                return (0.0, 0.0);
            }
            let probe = BodyShape::SCAN.with_detail(d, -100.0).detail(d);
            (probe, d.limit_cm())
        }
        FOOT => (-2.0, 6.0),
        SWING | NOD => (-3.0, 3.0),
        _ => (-1.0, 1.5),
    }
}

fn preset_of(x: &[f32; P], height: f32, body_fat: f32) -> BodyPreset {
    let mut shape = BodyShape::SCAN;
    for (k, a) in BodyArea::ALL.into_iter().enumerate() {
        shape.set(a, x[S0 + k]);
    }
    for (k, d) in BodyDetail::ALL.into_iter().enumerate() {
        shape.set_detail(d, x[D0 + k]);
    }
    let mut scan = [0.0; BODY_COMPONENTS];
    scan.copy_from_slice(&x[C0..S0]);
    BodyPreset {
        name: String::new(),
        sex: x[0].clamp(0.0, 1.0),
        height_m: height,
        mass_kg: 0.0,
        body_fat,
        scan: Some(scan),
        shape,
        head_size: 1.0 + x[HEAD],
        sculpt: 1.0,
        measured: 1.0,
        wrap: None,
    }
}

/// The fitted pose beyond the arm and leg angles, degrees.
#[derive(Clone, Copy, Default)]
struct Stance {
    toes_down: f32,
    arms_back: f32,
    nod: f32,
}

impl Stance {
    fn of(x: &[f32; P]) -> Self {
        Stance {
            toes_down: 10.0 * x[FOOT],
            arms_back: 10.0 * x[SWING],
            nod: 10.0 * x[NOD],
        }
    }
}

fn pose_of(arm: f32, legs: f32, st: Stance) -> PoseSpec {
    let mut p = PoseSpec::rest();
    p.rotate_sym("humerus", [0.0, 0.0, 1.0], -arm);
    p.rotate_sym("femur", [0.0, 0.0, 1.0], legs);
    if st.arms_back != 0.0 {
        p.rotate_sym("humerus", [1.0, 0.0, 0.0], st.arms_back);
    }
    if st.toes_down != 0.0 {
        p.rotate_sym("talus", [1.0, 0.0, 0.0], -st.toes_down);
    }
    if st.nod != 0.0 {
        p.rotate("cervical_4", [1.0, 0.0, 0.0], st.nod);
    }
    p
}

fn posed(person: &Person, arm: f32, legs: f32, st: Stance) -> Result<FitMesh, PersonError> {
    Ok(posed_shift(person, arm, legs, st)?.0)
}

fn posed_shift(
    person: &Person,
    arm: f32,
    legs: f32,
    st: Stance,
) -> Result<(FitMesh, f32), PersonError> {
    let positions = person.pose(&pose_of(arm, legs, st))?;
    let (lo, _) = bounds(&positions);
    let floor = lo[1];
    Ok((FitMesh {
        positions: positions
            .into_iter()
            .map(|v| [v[0], v[1] - floor, v[2]])
            .collect(),
        triangles: person.triangles().to_vec(),
    }, floor))
}

fn run_parallel<T: Send, F: Fn(usize) -> T + Sync>(n: usize, threads: usize, f: F) -> Vec<T> {
    let threads = if threads == 0 {
        std::thread::available_parallelism().map_or(4, |n| n.get())
    } else {
        threads
    }
    .clamp(1, n.max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<T>>> =
        (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let v = f(i);
                    *slots[i].lock().unwrap() = Some(v);
                }
            });
        }
    });
    slots
        .into_iter()
        .map(|s| s.into_inner().unwrap().expect("every job ran"))
        .collect()
}

fn cost(r: &[f32]) -> f32 {
    // Huber at 3 cm: one bad slice (a hand touching a hip) can't pull the
    // whole fit.
    r.iter()
        .map(|&e| {
            let a = e.abs();
            if a < 3.0 { e * e } else { 6.0 * a - 9.0 }
        })
        .sum()
}

/// Fits sex, the scan shape components and the body sliders to a body
/// model.
///
/// # Errors
/// If the model can't be read or our body can't be built.
pub fn fit(mesh: &FitMesh, opt: &FitOptions) -> Result<BodyFit, FitError> {
    let (source, alignment) = align(mesh, opt.height_m)?;
    let target = Profile::measure(&source.positions, &source.triangles);
    let height = target.height_m;
    let sexes: Vec<f32> = match opt.sex {
        Some(s) => vec![s.clamp(0.0, 1.0)],
        None => vec![0.0, 0.5, 1.0],
    };
    let mut builds = 0usize;
    let base = |sex: f32| PersonRecipe {
        sex,
        height_m: height,
        body_fat: opt.body_fat,
        variety: 0.0,
        ..PersonRecipe::default()
    };
    // Pose: match arm and leg angles on the average body (one build, many
    // poses).
    let person = Person::new(&PersonRecipe {
        mass_kg: Some(22.0 * height * height),
        ..base(sexes[sexes.len() / 2])
    })?;
    builds += 1;
    let (mut arm, mut legs) = (target.arm_drop_deg, target.leg_spread_deg);
    for _ in 0..4 {
        let m = posed(&person, arm, legs, Stance::default())?;
        let prof = Profile::measure(&m.positions, &m.triangles);
        arm = (arm + target.arm_drop_deg - prof.arm_drop_deg).clamp(-30.0, 88.0);
        legs = (legs + target.leg_spread_deg - prof.leg_spread_deg).clamp(-5.0, 30.0);
    }
    let eval = |x: &[f32; P]| -> Result<(Vec<f32>, Profile, Person), PersonError> {
        let preset = preset_of(x, height, opt.body_fat);
        let person = preset.person(1)?;
        let m = posed(&person, arm, legs, Stance::of(x))?;
        let prof = Profile::measure(&m.positions, &m.triangles);
        let mut r = prof.residuals(&target);
        for k in C0..P {
            r.push(prior(k) * x[k]);
        }
        Ok((r, prof, person))
    };
    // Start: for each sex, the plain scan body whose size matches best over
    // a range of builds from very thin to very heavy.
    let bmis = [13.5f32, 16.0, 19.0, 22.5, 27.0, 32.0, 38.0, 45.0, 52.0];
    let starts: Vec<(f32, f32)> = sexes
        .iter()
        .flat_map(|&s| bmis.iter().map(move |&b| (s, b)))
        .collect();
    let tried = run_parallel(
        starts.len(),
        opt.threads,
        |i| -> Result<([f32; P], f32), PersonError> {
            let (sex, bmi) = starts[i];
            let p = Person::new(&PersonRecipe {
                mass_kg: Some(bmi * height * height),
                ..base(sex)
            })?;
            let mut x = [0.0; P];
            x[0] = sex;
            x[C0..S0].copy_from_slice(&p.body_coefficients);
            for k in C0..S0 {
                x[k] = x[k].clamp(-SCAN_LIMIT, SCAN_LIMIT);
            }
            let (r, _, _) = eval(&x)?;
            Ok((x, cost(&r)))
        },
    );
    builds += 2 * starts.len();
    let mut best: Option<([f32; P], f32)> = None;
    for t in tried {
        let t = t?;
        if best.is_none_or(|b| t.1 < b.1) {
            best = Some(t);
        }
    }
    let mut x = best.expect("at least one start").0;
    let (mut r, _, _) = eval(&x)?;
    builds += 1;
    let start_rms = rms(&r[..r.len() - (P - C0)]);
    // Sex only picks the start (the face and skeleton); the scan components
    // carry the shape from here.
    for _ in 0..opt.rounds {
        let steps: Vec<f32> = (0..P)
            .map(|k| {
                if k < S0 {
                    if x[k] > 0.0 { -0.25 } else { 0.25 }
                } else if x[k] > 0.0 {
                    -0.35
                } else {
                    0.35
                }
            })
            .collect();
        let cols = run_parallel(P - C0, opt.threads, |j| {
            let k = j + C0;
            let mut y = x;
            y[k] += steps[k];
            eval(&y).map(|(d, _, _)| {
                d.iter()
                    .zip(&r)
                    .map(|(a, b)| (a - b) / steps[k])
                    .collect::<Vec<f32>>()
            })
        });
        builds += P - C0;
        let mut jac: Vec<Vec<f32>> = vec![vec![0.0; r.len()]];
        for c in cols {
            jac.push(c?);
        }
        let w: Vec<f32> = r
            .iter()
            .map(|e| if e.abs() < 3.0 { 1.0 } else { 3.0 / e.abs() })
            .collect();
        let mut a = [[0.0f32; P]; P];
        let mut b = [0.0f32; P];
        for i in C0..P {
            for j in C0..P {
                a[i][j] = (0..r.len()).map(|n| w[n] * jac[i][n] * jac[j][n]).sum();
            }
            b[i] = -(0..r.len()).map(|n| w[n] * jac[i][n] * r[n]).sum::<f32>();
        }
        a[0][0] = 1.0;
        let c0 = cost(&r);
        let mut improved = false;
        for lambda in [0.02f32, 0.2, 2.0, 20.0] {
            let mut m = a;
            for i in C0..P {
                m[i][i] += lambda * (a[i][i] + 1.0);
            }
            let step = solve_n(m, b);
            let mut y = x;
            for k in C0..P {
                let (lo, hi) = limit(k);
                y[k] = (y[k] + step[k]).clamp(lo, hi);
            }
            let (d, _, _) = eval(&y)?;
            builds += 1;
            if cost(&d) < c0 {
                x = y;
                r = d;
                improved = true;
                break;
            }
        }
        if !improved || c0 - cost(&r) < 1e-3 * c0 {
            break;
        }
    }
    let mut preset = preset_of(&x, height, opt.body_fat);
    let (_, fitted_profile, person) = eval(&x)?;
    builds += 1;
    preset.mass_kg = (person.mass_kg * 10.0).round() / 10.0;
    let (mut fitted, floor) = posed_shift(&person, arm, legs, Stance::of(&x))?;
    let rms_cm = rms(&fitted_profile.residuals(&target));
    let gaps = fitted_profile.region_gaps(&target);
    let mut at_limit = Vec::new();
    for k in C0..P {
        let (lo, hi) = limit(k);
        if hi > lo && (x[k] <= lo + 1e-3 || x[k] >= hi - 1e-3) {
            at_limit.push(match k {
                k if k < S0 => format!("scan component {}", k - C0),
                k if k < D0 => BodyArea::ALL[k - S0].name().to_string(),
                k if k < FOOT => BodyDetail::ALL[k - D0].name().to_string(),
                FOOT => "feet pointed".to_string(),
                SWING => "arms swung".to_string(),
                NOD => "head tipped".to_string(),
                _ => "head_size".to_string(),
            });
        }
    }
    // Both stand on the same middle line for pictures.
    let mid_z = fitted_profile.mid_z;
    let mut source = source;
    for v in &mut fitted.positions {
        v[2] -= fitted_profile.mid_z;
    }
    for v in &mut source.positions {
        v[2] -= target.mid_z;
    }
    Ok(BodyFit {
        preset,
        alignment,
        source,
        source_profile: target,
        fitted_profile,
        fitted,
        rms_cm,
        start_rms_cm: start_rms,
        gaps,
        at_limit,
        builds,
        pose: pose_of(arm, legs, Stance::of(&x)),
        shift: [0.0, -floor, -mid_z],
    })
}

fn rms(r: &[f32]) -> f32 {
    (r.iter().map(|e| e * e).sum::<f32>() / r.len().max(1) as f32).sqrt()
}

fn solve_n(mut a: [[f32; P]; P], mut b: [f32; P]) -> [f32; P] {
    for c in 0..P {
        let piv = (c..P)
            .max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))
            .unwrap_or(c);
        a.swap(c, piv);
        b.swap(c, piv);
        let d = a[c][c];
        if d.abs() < 1e-9 {
            continue;
        }
        for r in 0..P {
            if r != c {
                let f = a[r][c] / d;
                for k in c..P {
                    a[r][k] -= f * a[c][k];
                }
                b[r] -= f * b[c];
            }
        }
    }
    std::array::from_fn(|i| {
        if a[i][i].abs() < 1e-9 {
            0.0
        } else {
            b[i] / a[i][i]
        }
    })
}

// ---------------------------------------------------------------- files

/// Reads the plain binary mesh that `scripts/people/fit_body.py` writes:
/// magic `FPM1`, u32 vertex count, u32 triangle count, f32 xyz per vertex,
/// u32 x3 per triangle, little endian.
///
/// # Errors
/// If the bytes are not such a mesh.
pub fn read_fpm(bytes: &[u8]) -> Result<FitMesh, FitError> {
    if bytes.len() < 12 || &bytes[..4] != b"FPM1" {
        return Err(FitError::Empty);
    }
    let u = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
    let (nv, nt) = (u(4) as usize, u(8) as usize);
    if bytes.len() < 12 + 12 * nv + 12 * nt {
        return Err(FitError::Empty);
    }
    let f = |o: usize| f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
    let positions = (0..nv)
        .map(|i| {
            let o = 12 + 12 * i;
            [f(o), f(o + 4), f(o + 8)]
        })
        .collect();
    let base = 12 + 12 * nv;
    let triangles = (0..nt)
        .map(|i| {
            let o = base + 12 * i;
            [u(o), u(o + 4), u(o + 8)]
        })
        .collect();
    Ok(FitMesh {
        positions,
        triangles,
    })
}

/// Reads the vertices and faces of a Wavefront OBJ (polygons are fanned).
#[must_use]
pub fn read_obj(text: &str) -> FitMesh {
    let mut m = FitMesh::default();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("v") => {
                let c: Vec<f32> = it.take(3).filter_map(|s| s.parse().ok()).collect();
                if c.len() == 3 {
                    m.positions.push([c[0], c[1], c[2]]);
                }
            }
            Some("f") => {
                let n = m.positions.len() as i64;
                let idx: Vec<u32> = it
                    .filter_map(|s| s.split('/').next()?.parse::<i64>().ok())
                    .map(|i| {
                        if i < 0 {
                            (n + i) as u32
                        } else {
                            (i - 1) as u32
                        }
                    })
                    .collect();
                for k in 1..idx.len().saturating_sub(1) {
                    m.triangles.push([idx[0], idx[k], idx[k + 1]]);
                }
            }
            _ => {}
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn our(recipe: &PersonRecipe, arm: f32) -> FitMesh {
        let p = Person::new(recipe).unwrap();
        FitMesh {
            positions: p.pose(&pose_of(arm, 0.0, Stance::default())).unwrap(),
            triangles: p.triangles().to_vec(),
        }
    }

    /// The built-in man is there with his whole shape, whatever face he
    /// gets, and tapers the way legs do: no step above the ankle.
    #[test]
    fn athletic_man_is_built_in() {
        let p = BodyPreset::athletic_man();
        let plain = p.without_wrap().person(1).unwrap();
        let n = plain.body.rest_positions.len();
        assert_eq!(p.wrap.as_ref().unwrap().len(), n);
        for seed in [1, 7] {
            let man = p.person(seed).unwrap();
            // Standing at ease, as he is seen.
            let idle = crate::Motion::Idle.pose(&man.anatomy, 0.0);
            let r = man.skin(&man.bone_matrices(&idle).unwrap());
            let floor = r.iter().map(|q| q[1]).fold(f32::MAX, f32::min);
            let k = man.rest_height() / 1.7;
            // Outline of the outer lower leg, every centimetre from the calf
            // to the ankle, where the skin crosses each height.
            let outer: Vec<f32> = (0..24)
                .map(|i| {
                    let y = floor + (0.36 - 0.01 * i as f32) * k;
                    let mut far = 0.0f32;
                    for t in man.triangles() {
                        for e in 0..3 {
                            let (a, b) = (r[t[e] as usize], r[t[(e + 1) % 3] as usize]);
                            if a[0] > 0.0 && (a[1] - y) * (b[1] - y) < 0.0 {
                                far = far.max(a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]));
                            }
                        }
                    }
                    far
                })
                .collect();
            let step = outer.windows(3).map(|w| w[0] - w[2]).fold(0.0, f32::max);
            println!("seed {seed}: outer leg {outer:.3?}, steepest 2 cm {step:.4}");
            assert!(step < 0.0095, "a step of {step} m down the calf");
        }
    }

    #[test]
    fn preset_text_round_trips() {
        let p = BodyPreset {
            name: "Test".into(),
            sex: 0.2,
            height_m: 1.66,
            mass_kg: 58.5,
            body_fat: 0.24,
            scan: Some(std::array::from_fn(|i| 0.125 * i as f32 - 1.0)),
            shape: BodyShape::of(&[(BodyArea::Waist, -1.25), (BodyArea::Hips, 0.75)])
                .with_detail(BodyDetail::ThighGap, 1.5)
                .with_detail(BodyDetail::Navel, 0.25),
            head_size: 1.1,
            sculpt: 1.0,
            measured: 0.5,
            wrap: None,
        };
        assert_eq!(BodyPreset::from_text(&p.to_text()), p);
        // A preset from before the sculpted body keeps the plain scan.
        let old: String = p
            .to_text()
            .lines()
            .filter(|l| !l.starts_with("sculpt") && !l.starts_with("measured"))
            .map(|l| format!("{l}\n"))
            .collect();
        let o = BodyPreset::from_text(&old);
        assert_eq!((o.sculpt, o.measured), (0.0, 0.0));
    }

    #[test]
    fn stands_up_a_z_up_centimetre_model_facing_x() {
        let m = our(&PersonRecipe::woman(3, 1.70, 62.0), 40.0);
        // Z up, centimetres, facing +X, moved somewhere else.
        let turned = FitMesh {
            positions: m
                .positions
                .iter()
                .map(|v| [100.0 * v[2] + 30.0, -100.0 * v[0], 100.0 * v[1] + 7.0])
                .collect(),
            triangles: m.triangles.clone(),
        };
        let (a, al) = align(&turned, None).unwrap();
        assert_eq!(al.units_per_metre, 100.0);
        assert_eq!(al.up, "+Z");
        assert_eq!(al.facing, "+X");
        let pa = Profile::measure(&a.positions, &a.triangles);
        let (lo, _) = bounds(&m.positions);
        let mm: Vec<[f32; 3]> = m
            .positions
            .iter()
            .map(|v| [v[0], v[1] - lo[1], v[2]])
            .collect();
        let pm = Profile::measure(&mm, &m.triangles);
        let r = rms(&pa.residuals(&pm));
        assert!(r < 1.0, "realigned profile differs by {r} cm");
    }

    /// Builds a body with known sliders in an A-pose, scrambles its layout,
    /// and checks the fit follows it to within a few millimetres. Slow in
    /// debug builds: `cargo test --release -p foreplay-people body_fit -- --ignored`.
    #[test]
    #[ignore = "builds a few hundred bodies; run in release"]
    fn follows_a_known_body() {
        let mut r = PersonRecipe::woman(5, 1.64, 58.0);
        r.variety = 1.0;
        r.body = BodyShape::of(&[
            (BodyArea::Waist, -1.0),
            (BodyArea::Hips, 1.2),
            (BodyArea::Bust, 1.0),
        ]);
        let m = our(&r, 50.0);
        let soup = FitMesh {
            positions: m
                .triangles
                .iter()
                .rev()
                .flat_map(|t| t.map(|i| m.positions[i as usize]))
                .collect(),
            triangles: (0..m.triangles.len() as u32)
                .map(|k| [3 * k, 3 * k + 1, 3 * k + 2])
                .collect(),
        };
        let f = fit(&soup, &FitOptions::default()).unwrap();
        assert!(f.rms_cm < 0.4, "rms {}", f.rms_cm);
        assert!(f.preset.sex < 0.3);
        for ((n, a), (_, b)) in f.source_profile.tape.iter().zip(&f.fitted_profile.tape) {
            if n.ends_with("cm") || n.contains("girth") || n.contains("projection") {
                assert!((a - b).abs() < 2.5, "{n}: model {a}, ours {b}");
            }
        }
        // The preset rebuilds the same body.
        let again = BodyPreset::from_text(&f.preset.to_text())
            .person(1)
            .unwrap();
        assert!((again.mass_kg - f.preset.mass_kg).abs() < 0.5);
    }
}
