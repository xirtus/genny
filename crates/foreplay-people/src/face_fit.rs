// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Reads the face of any adult head model into our own face numbers: the
//! 170 shapes of [`ScanFaces`], learned from real heads. The result is numbers
//! only and always a believable face, because a change that real people do not
//! have costs more than it gains.
//!
//! The model needs no marks and no particular mesh. Our mean head is laid
//! over it, and each round every point of our face looks for the nearest
//! skin of the model that looks the same way; then the move, turn, size and
//! face that bring all of them closest are solved together.

use crate::basis::{Basis, head_size_offset};
use crate::body_fit::{BodyFit, BodyPreset, FitError, FitMesh};
use crate::body_wrap::TriGrid;
use crate::person::{Person, PersonError, PersonRecipe};
use crate::scan_face::{IDENTITY, ScanFaces};
use bevy_math::{DMat3, DQuat, DVec3};

/// Move, turn and size, then the face.
const N: usize = 7 + IDENTITY;

/// How [`fit_face`] runs.
#[derive(Clone, Copy, Debug)]
pub struct FaceOptions {
    pub rounds: usize,
    /// How unsure the model's skin is, metres. Larger keeps the face closer to
    /// the average, for rough or stylised models.
    pub noise_m: f64,
}

impl Default for FaceOptions {
    fn default() -> Self {
        Self { rounds: 40, noise_m: 0.0008 }
    }
}

/// A face read off a model.
#[derive(Clone, Debug)]
pub struct FaceFit {
    /// For [`Person::with_scan_face`], with `scan_face: 1.0`.
    pub face: Vec<f32>,
    /// Average distance from our face to the model's skin, millimetres: the
    /// average face laid over the model, and the fitted one.
    pub before_mm: f32,
    pub after_mm: f32,
    /// Size of the model's head over the size of ours before the fit.
    pub size: f32,
    /// How unusual the face is: 1 is as far from the average as real people
    /// are, much more means that the model is stylised.
    pub unusual: f32,
}

/// Where our mean head stands: `size * turn * p + at`.
#[derive(Clone, Copy, Debug)]
struct Place {
    size: f64,
    turn: DQuat,
    at: DVec3,
}

impl Place {
    fn of(&self, p: DVec3) -> DVec3 {
        self.turn * p * self.size + self.at
    }

    /// The place that brings the points `a` nearest to their twins `b`.
    fn between(a: &[DVec3], b: &[DVec3]) -> Self {
        let n = a.len().max(1) as f64;
        let (ma, mb) = (a.iter().sum::<DVec3>() / n, b.iter().sum::<DVec3>() / n);
        let mut h = DMat3::ZERO;
        let mut spread = 0.0;
        for (p, q) in a.iter().zip(b) {
            let (p, q) = (*p - ma, *q - mb);
            h += DMat3::from_cols(q * p.x, q * p.y, q * p.z);
            spread += p.length_squared();
        }
        // the turn nearest to `h`, by repeated averaging with its inverse
        let mut r = h * (1.0 / h.determinant().abs().cbrt().max(1e-18));
        for _ in 0..40 {
            r = (r + r.inverse().transpose()) * 0.5;
        }
        let turn = DQuat::from_mat3(&r).normalize();
        let along: f64 = a.iter().zip(b).map(|(p, q)| (turn * (*p - ma)).dot(*q - mb)).sum();
        let size = along / spread.max(1e-18);
        Self { size, turn, at: mb - turn * ma * size }
    }
}

fn d(p: [f32; 3]) -> DVec3 {
    DVec3::from(p.map(f64::from))
}

/// The head of the people mesh with everything the fit needs.
struct Head {
    /// Mean place of each vertex that a face moves.
    mean: Vec<DVec3>,
    /// `shape[i * IDENTITY + k]`: how one spread of number `k` moves it.
    shape: Vec<DVec3>,
    /// How much each vertex says about a likeness.
    weight: Vec<f64>,
    /// Triangles among those vertices.
    tris: Vec<[u32; 3]>,
}

impl Head {
    fn new() -> Self {
        let (b, f) = (Basis::builtin(), ScanFaces::builtin());
        let index = &f.identity.index;
        let mean: Vec<DVec3> = index.iter().map(|&i| d(b.base[i as usize])).collect();
        let mut shape = vec![DVec3::ZERO; index.len() * IDENTITY];
        for (k, s) in f.identity.shapes.iter().enumerate() {
            for (i, v) in s.iter().enumerate() {
                shape[i * IDENTITY + k] = d(*v) * f64::from(f.spread[k]);
            }
        }
        let mut own = vec![u32::MAX; b.base.len()];
        for (i, &v) in index.iter().enumerate() {
            own[v as usize] = i as u32;
        }
        let tris = b
            .triangles
            .iter()
            .map(|t| t.map(|i| own[i as usize]))
            .filter(|t| t.iter().all(|&i| i != u32::MAX))
            .collect();
        let at = |v: usize| d(b.base[v]);
        let (nasion, chin, cheek) = (at(NASION), at(CHIN), at(CHEEK));
        let long = nasion.y - chin.y;
        let weight = mean
            .iter()
            .map(|p| {
                // the face in front counts in full, ears and skull a little: hair hides them
                let front = ((p.z - cheek.z) / (0.25 * long) + 1.0).clamp(0.0, 1.0);
                let low = ((p.y - chin.y) / (0.15 * long) + 1.2).clamp(0.0, 1.0);
                let high = ((nasion.y + 0.75 * long - p.y) / (0.3 * long)).clamp(0.0, 1.0);
                (front * high).max(0.12) * low
            })
            .collect();
        Self { mean, shape, weight, tris }
    }

    fn row(&self, i: usize) -> &[DVec3] {
        &self.shape[i * IDENTITY..(i + 1) * IDENTITY]
    }

    fn formed(&self, z: &[f64]) -> Vec<DVec3> {
        (0..self.mean.len())
            .map(|i| self.mean[i] + self.row(i).iter().zip(z).map(|(s, z)| *s * *z).sum::<DVec3>())
            .collect()
    }

    fn normals(&self, p: &[DVec3]) -> Vec<DVec3> {
        let mut n = vec![DVec3::ZERO; p.len()];
        for t in &self.tris {
            let [a, b, c] = t.map(|i| p[i as usize]);
            let f = (b - a).cross(c - a);
            for i in t {
                n[*i as usize] += f;
            }
        }
        n.iter().map(|v| v.normalize_or(DVec3::Z)).collect()
    }
}

pub(crate) const NASION: usize = 2781;
pub(crate) const CHIN: usize = 2834;
pub(crate) const CHEEK: usize = 1037;

/// Reads the face of the body that [`crate::body_fit::fit`] was made for.
///
/// # Errors
/// When no head of the model is where ours is.
pub fn fit_face(body: &BodyFit, opt: &FaceOptions) -> Result<FaceFit, FitError> {
    let index = &ScanFaces::builtin().identity.index;
    let ours: Vec<DVec3> = index.iter().map(|&i| d(body.fitted.positions[i as usize])).collect();
    let mean: Vec<DVec3> = index.iter().map(|&i| d(Basis::builtin().base[i as usize])).collect();
    fit_at(&body.source, Place::between(&mean, &ours), body.preset.sex, opt)
}

/// Reads the face of a head that stands anywhere: `marks` are our vertices and
/// where the same points are on the model (three or more, such as the eye
/// corners, the nose tip and the chin).
///
/// # Errors
/// With fewer than three marks, or when the marks do not lie on the model.
pub fn fit_marked_face(model: &FitMesh, marks: &[(usize, [f32; 3])], sex: f32, opt: &FaceOptions) -> Result<FaceFit, FitError> {
    let base = &Basis::builtin().base;
    if marks.len() < 3 || marks.iter().any(|m| m.0 >= base.len()) {
        return Err(FitError::BadMesh("a face needs three or more marks".into()));
    }
    let (a, b): (Vec<DVec3>, Vec<DVec3>) = marks.iter().map(|m| (d(base[m.0]), d(m.1))).unzip();
    fit_at(model, Place::between(&a, &b), sex, opt)
}

fn fit_at(model: &FitMesh, start: Place, sex: f32, opt: &FaceOptions) -> Result<FaceFit, FitError> {
    let faces = ScanFaces::builtin();
    let head = Head::new();
    // only the skin near the head matters
    let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
    for p in &head.mean {
        let q = start.of(*p);
        (lo, hi) = (lo.min(q), hi.max(q));
    }
    let (lo, hi) = (lo - 0.05, hi + 0.05);
    let near: Vec<[u32; 3]> = model
        .triangles
        .iter()
        .copied()
        .filter(|t| t.iter().any(|&i| { let q = d(model.positions[i as usize]); q.cmpge(lo).all() && q.cmple(hi).all() }))
        .collect();
    let grid = TriGrid::new(&model.positions, &near, 0.006);
    let average = faces.average(sex, [1.0; 4]);
    // in spreads, away from the mean head
    let zero: Vec<f64> = (0..IDENTITY).map(|k| f64::from((average[k] - faces.origin[k]) / faces.spread[k].max(1e-9))).collect();
    let mut z = zero.clone();
    let mut place = start;
    let mut before = None;
    let total: f64 = head.weight.iter().sum();
    let rounds = opt.rounds.max(2);
    for round in 0..rounds {
        let t = round as f64 / (rounds - 1) as f64;
        let formed = head.formed(&z);
        let normals = head.normals(&formed);
        let reach = 0.030 * (1.0 - t).powi(2) + 0.006;
        // first the move alone, then broad shapes, then everything
        let trust = if t < 0.15 { 1.0e4 } else { 1.0 + 60.0 * (1.0 - t).powi(4) };
        let one = |range: std::ops::Range<usize>| {
            let mut a = vec![0.0f64; N * N];
            let mut b = vec![0.0f64; N];
            let (mut found, mut gap) = (0.0, 0.0);
            let mut row = [0.0f64; N];
            for i in range {
                let w = head.weight[i];
                if w <= 0.0 {
                    continue;
                }
                let arm = place.turn * formed[i] * place.size;
                let q = arm + place.at;
                let n = place.turn * normals[i];
                let Some((y, m, far)) = grid.closest(q.as_vec3().to_array(), reach as f32) else { continue };
                let (y, m) = (d(y), d(m));
                if n.dot(m) < 0.55 {
                    continue;
                }
                found += w;
                gap += w * f64::from(far);
                // far points pull less, they are often the wrong ones
                let s = 0.3 * reach;
                let w = w / (1.0 + (f64::from(far) / s).powi(2));
                // onto the skin in full, along it only a little
                let side = m.any_orthonormal_vector();
                for (axis, much) in [(m, 1.0), (side, 0.03), (m.cross(side), 0.03)] {
                    let w = w * much;
                    let turn = arm.cross(axis);
                    row[..3].copy_from_slice(&turn.to_array());
                    row[3..6].copy_from_slice(&axis.to_array());
                    row[6] = arm.dot(axis);
                    let back = place.turn.inverse() * axis * place.size;
                    for (r, s) in row[7..].iter_mut().zip(head.row(i)) {
                        *r = back.dot(*s);
                    }
                    let miss = axis.dot(y - q);
                    for u in 0..N {
                        let f = w * row[u];
                        b[u] += f * miss;
                        for (c, r) in a[u * N..u * N + u + 1].iter_mut().zip(&row) {
                            *c += f * r;
                        }
                    }
                }
            }
            (a, b, found, gap)
        };
        let threads = std::thread::available_parallelism().map_or(4, usize::from).min(16);
        let count = formed.len();
        let step = count.div_ceil(threads);
        let parts: Vec<_> = std::thread::scope(|s| {
            let one = &one;
            let runs: Vec<_> = (0..count).step_by(step).map(|i| s.spawn(move || one(i..(i + step).min(count)))).collect();
            runs.into_iter().map(|r| r.join().expect("a worker of the face fit failed")).collect()
        });
        let mut a = vec![0.0f64; N * N];
        let mut b = vec![0.0f64; N];
        let (mut found, mut gap) = (0.0, 0.0);
        for (pa, pb, f, g) in parts {
            a.iter_mut().zip(pa).for_each(|(x, y)| *x += y);
            b.iter_mut().zip(pb).for_each(|(x, y)| *x += y);
            found += f;
            gap += g;
        }
        if found < 0.2 * total {
            return Err(FitError::BadMesh("found no face where the head should be".into()));
        }
        let mean_gap = gap / found;
        if t >= 0.15 && before.is_none() {
            before = Some(mean_gap);
        }
        // neighbouring points say much the same: count about 400 honest ones
        let each = 400.0 / total / opt.noise_m.powi(2);
        for v in a.iter_mut().chain(&mut b) {
            *v *= each;
        }
        for k in 0..IDENTITY {
            let u = 7 + k;
            a[u * N + u] += trust;
            b[u] += trust * (zero[k] - z[k]);
        }
        // the size follows the face numbers where it can
        a[6 * N + 6] += 1.0 / 0.05f64.powi(2);
        for u in 0..7 {
            a[u * N + u] += 1.0e-6 * (1.0 + a[u * N + u]);
        }
        let step = solve(&mut a, b);
        for (z, s) in z.iter_mut().zip(&step[7..]) {
            *z += s;
        }
        // turned and sized about the origin of the head
        let turn = DVec3::new(step[0], step[1], step[2]);
        place.turn = (DQuat::from_scaled_axis(turn) * place.turn).normalize();
        place.at += DVec3::new(step[3], step[4], step[5]);
        place.size *= 1.0 + step[6].clamp(-0.2, 0.2);
    }
    let formed = head.formed(&z);
    let (mut sum, mut all) = (0.0, 0.0);
    for (p, w) in formed.iter().zip(&head.weight).filter(|(_, w)| **w > 0.5) {
        if let Some((_, _, far)) = grid.closest(place.of(*p).as_vec3().to_array(), 0.03) {
            sum += w * f64::from(far);
            all += w;
        }
    }
    let far = z.iter().zip(&zero).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / IDENTITY as f64;
    Ok(FaceFit {
        face: (0..IDENTITY).map(|k| faces.origin[k] + (z[k] as f32) * faces.spread[k]).collect(),
        before_mm: before.unwrap_or(0.0) as f32 * 1000.0,
        after_mm: (1000.0 * sum / all.max(1e-9)) as f32,
        size: (place.size / start.size) as f32,
        unusual: far.sqrt() as f32,
    })
}

/// Solves `a x = b` for a symmetric positive matrix given by its lower half.
pub(crate) fn solve(a: &mut [f64], mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for i in 0..n {
        for j in 0..=i {
            let (above, row) = a.split_at_mut(i * n);
            let s: f64 = if i == j {
                row[..j].iter().map(|x| x * x).sum()
            } else {
                row[..j].iter().zip(&above[j * n..j * n + j]).map(|(x, y)| x * y).sum()
            };
            let v = row[j] - s;
            row[j] = if i == j { v.max(1.0e-30).sqrt() } else { v / above[j * n + j] };
        }
    }
    for i in 0..n {
        let s: f64 = (0..i).map(|k| a[i * n + k] * b[k]).sum();
        b[i] = (b[i] - s) / a[i * n + i];
    }
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|k| a[k * n + i] * b[k]).sum();
        b[i] = (b[i] - s) / a[i * n + i];
    }
    b
}

/// How much larger [`PersonRecipe::head_size`] makes a head than size 0 does.
fn head_scale(size: f32, sex: f32) -> f64 {
    let base = &Basis::builtin().base;
    let (a, b): (Vec<DVec3>, Vec<DVec3>) = ScanFaces::builtin()
        .identity
        .index
        .iter()
        .map(|&i| {
            let p = base[i as usize];
            (d(p), d(p) + d(head_size_offset(p, sex)) * f64::from(size))
        })
        .unzip();
    Place::between(&a, &b).size
}

/// A whole person read off a model: body and face as numbers.
#[derive(Clone, Debug, PartialEq)]
pub struct Likeness {
    pub body: BodyPreset,
    /// Numbers for [`ScanFaces`]; empty for a face from the seed.
    pub face: Vec<f32>,
    /// 0 very fair .. 1 very deep; `None` for the seed's own.
    pub skin_tone: Option<f32>,
}

impl Likeness {
    /// Puts a body and a face together; the head gets the model's size.
    #[must_use]
    pub fn new(body: &BodyPreset, face: &FaceFit) -> Self {
        let mut body = body.clone();
        let want = head_scale(body.head_size, body.sex) * f64::from(face.size);
        let (mut lo, mut hi) = (0.0f32, 2.5f32);
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            if head_scale(mid, body.sex) < want { lo = mid } else { hi = mid }
        }
        body.head_size = 0.5 * (lo + hi);
        Self { body, face: face.face.clone(), skin_tone: None }
    }

    /// The recipe; build with [`Likeness::person`], which knows the face too.
    #[must_use]
    pub fn recipe(&self, seed: u64) -> PersonRecipe {
        let mut r = self.body.recipe(seed);
        if !self.face.is_empty() {
            r.scan_face = 1.0;
        }
        if let Some(t) = self.skin_tone {
            r.skin_tone = t;
        }
        r
    }

    /// Builds the person. `seed` picks only what the numbers do not say.
    ///
    /// # Errors
    /// If the anatomy fit fails.
    pub fn person(&self, seed: u64) -> Result<Person, PersonError> {
        if self.face.is_empty() {
            return self.body.person(seed);
        }
        let r = self.recipe(seed);
        let mut p = match self.body.scan {
            Some(c) => Person::from_body_and_scan_face(&r, c, &self.face)?,
            None => Person::with_scan_face(&r, &self.face)?,
        };
        if let Some(w) = self.body.wrap.as_ref().filter(|w| w.len() == p.body.rest_positions.len()) {
            p.add_rest_offsets(w);
        }
        Ok(p)
    }

    /// The same text file as [`BodyPreset::to_text`] with the face added.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut s = self.body.to_text();
        if !self.face.is_empty() {
            let v: Vec<String> = self.face.iter().map(|x| format!("{x:.4}")).collect();
            s += &format!("face = {}\n", v.join(", "));
        }
        if let Some(t) = self.skin_tone {
            s += &format!("skin_tone = {t:.3}\n");
        }
        s
    }

    /// Reads [`Likeness::to_text`] and every `.fpbody`, with a face or without.
    #[must_use]
    pub fn from_text(text: &str) -> Self {
        let line = |name: &str| {
            text.lines().filter_map(|l| l.split_once('=')).find(|(k, _)| k.trim() == name).map(|(_, v)| v.trim().to_string())
        };
        let mut face: Vec<f32> = line("face").map(|v| v.split(',').map(|x| x.trim().parse().unwrap_or(0.0)).collect()).unwrap_or_default();
        if !face.is_empty() {
            face.resize(IDENTITY, 0.0);
        }
        Self {
            body: BodyPreset::from_text(text),
            face,
            skin_tone: line("skin_tone").and_then(|v| v.parse().ok()),
        }
    }
}
