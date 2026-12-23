// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Wrap: our body laid onto a model's skin, past what the sliders can do.
//!
//! [`crate::body_fit::fit`] matches tape measures and outlines with sliders;
//! that gets a body of the same size and build, but not the same surface:
//! the shape of a chest, a stomach or a face is finer than any slider. A
//! wrap moves every vertex of our own fitted body onto the model's skin
//! (closest points both ways, held together by a stiffness that is eased
//! off round by round, so the mesh slides on without tearing) and keeps the
//! result as one smooth offset per vertex, in our rest pose. Played back on
//! the same preset, it rebuilds the model's shape as our own procedural
//! person: our mesh, skeleton, muscles and skin.
//!
//! **A wrap is close to a copy of the model's shape.** Only wrap models you
//! made yourself, CC0 models, or models whose owner lets you; adults only.
//! The offsets are kept beside the preset in their own `.fpwrap` file, so a
//! preset can always be shared without its wrap.
//!
//! Between the legs only the broad shape is followed (how high the legs
//! part, the gap between the thighs): the skin there is made 40 times
//! stiffer, so no detail of the model's comes across and our body stays
//! smooth. Holes in the model (skin cut away under an add-on piece) are
//! never matched.

use crate::body_fit::{BodyFit, FitError, FitMesh};
use crate::person::Person;
use std::collections::HashMap;

/// How [`wrap`] runs.
#[derive(Clone, Debug)]
pub struct WrapOptions {
    /// Skin further away than this is not matched (metres).
    pub reach_m: f32,
    /// Stiffness of each round, stiff to soft. The last is repeated four
    /// more times, each time stiffer wherever the skin folded over.
    pub rounds: Vec<f32>,
    /// Smallest cosine between the two skins' normals for a match.
    pub min_cos: f32,
    /// How much of each pull goes along the model's surface normal only
    /// (0 = straight to the closest point, 1 = onto its tangent plane).
    /// Sliding along the skin is what folds thin parts such as ears and
    /// fingers.
    pub along_normal: f32,
    /// Keep our own head (and fade the wrap out up the neck), for when the
    /// face comes from our own face tools rather than the model.
    pub keep_head: bool,
    /// Keep our own hands (with nails and creases), posed finger by finger
    /// and then moved, turned and sized as a whole onto the model's.
    pub keep_hands: bool,
    /// Keep our own feet (with toes and nails), moved, turned and sized as a
    /// whole onto the model's.
    pub keep_feet: bool,
}

impl Default for WrapOptions {
    fn default() -> Self {
        Self {
            reach_m: 0.06,
            rounds: vec![40.0, 20.0, 10.0, 5.0, 2.5, 1.2, 0.6, 0.3],
            min_cos: 0.3,
            along_normal: 0.7,
            keep_head: false,
            keep_hands: true,
            keep_feet: false,
        }
    }
}

/// What [`wrap`] found.
#[derive(Clone, Debug)]
pub struct BodyWrap {
    /// The fit's pose with each limb joint turned onto the model.
    pub pose: foreplay_anatomy::pose::PoseSpec,
    /// One offset per skin vertex of the fitted person, in its rest pose
    /// (metres); add with [`Person::add_rest_offsets`].
    pub offsets: Vec<[f32; 3]>,
    /// Our body, posed like the model, with the wrap on.
    pub wrapped: FitMesh,
    /// The same, without the wrap (sliders only).
    pub unwrapped: FitMesh,
    /// Average distance from our skin to the model's, before and after (mm).
    pub before_mm: f32,
    pub after_mm: f32,
    /// Same, the model's skin to ours (finds parts we don't cover).
    pub back_before_mm: f32,
    pub back_after_mm: f32,
    /// Vertices between the legs that follow only the broad shape.
    pub held_smooth: usize,
}

// ------------------------------------------------------------ geometry

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn mul(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt();
    if l > 1e-12 {
        mul(a, 1.0 / l)
    } else {
        [0.0, 1.0, 0.0]
    }
}

fn face_normals(p: &[[f32; 3]], tris: &[[u32; 3]]) -> Vec<[f32; 3]> {
    tris.iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| p[i as usize]);
            norm(cross(sub(b, a), sub(c, a)))
        })
        .collect()
}

fn vertex_normals(p: &[[f32; 3]], tris: &[[u32; 3]]) -> Vec<[f32; 3]> {
    let mut n = vec![[0.0f32; 3]; p.len()];
    for t in tris {
        let [a, b, c] = t.map(|i| i as usize);
        let f = cross(sub(p[b], p[a]), sub(p[c], p[a]));
        for i in [a, b, c] {
            n[i] = add(n[i], f);
        }
    }
    n.into_iter().map(norm).collect()
}

/// Closest point on triangle `abc` to `p` (Ericson, Real-Time Collision
/// Detection, 5.1.5).
fn closest_on_triangle(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return add(a, mul(ab, d1 / (d1 - d3)));
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return add(a, mul(ac, d2 / (d2 - d6)));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return add(b, mul(sub(c, b), w));
    }
    let denom = 1.0 / (va + vb + vc);
    add(a, add(mul(ab, vb * denom), mul(ac, vc * denom)))
}

/// Uniform grid of triangles for closest-point queries.
pub(crate) struct TriGrid<'a> {
    p: &'a [[f32; 3]],
    tris: &'a [[u32; 3]],
    normals: Vec<[f32; 3]>,
    cell: f32,
    cells: HashMap<[i32; 3], Vec<u32>>,
}

impl<'a> TriGrid<'a> {
    pub(crate) fn new(p: &'a [[f32; 3]], tris: &'a [[u32; 3]], cell: f32) -> Self {
        let mut cells: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
        let mut normals = Vec::with_capacity(tris.len());
        for (k, t) in tris.iter().enumerate() {
            let v = t.map(|i| p[i as usize]);
            normals.push(norm(cross(sub(v[1], v[0]), sub(v[2], v[0]))));
            let mut lo = [i32::MAX; 3];
            let mut hi = [i32::MIN; 3];
            for q in v {
                for a in 0..3 {
                    let c = (q[a] / cell).floor() as i32;
                    lo[a] = lo[a].min(c);
                    hi[a] = hi[a].max(c);
                }
            }
            for x in lo[0]..=hi[0] {
                for y in lo[1]..=hi[1] {
                    for z in lo[2]..=hi[2] {
                        cells.entry([x, y, z]).or_default().push(k as u32);
                    }
                }
            }
        }
        Self {
            p,
            tris,
            normals,
            cell,
            cells,
        }
    }

    /// Closest point within `reach` and its face normal.
    pub(crate) fn closest(&self, q: [f32; 3], reach: f32) -> Option<([f32; 3], [f32; 3], f32)> {
        let c = q.map(|v| (v / self.cell).floor() as i32);
        let r = (reach / self.cell).ceil() as i32;
        let mut best: Option<([f32; 3], [f32; 3], f32)> = None;
        // Grow the search ring by ring; stop once the ring is further than
        // the best found.
        for ring in 0..=r {
            if let Some((_, _, d)) = best {
                if d < (ring as f32 - 1.0).max(0.0) * self.cell {
                    break;
                }
            }
            for x in -ring..=ring {
                for y in -ring..=ring {
                    for z in -ring..=ring {
                        if x.abs().max(y.abs()).max(z.abs()) != ring {
                            continue;
                        }
                        let Some(list) = self.cells.get(&[c[0] + x, c[1] + y, c[2] + z]) else {
                            continue;
                        };
                        for &k in list {
                            let t = self.tris[k as usize];
                            let v = t.map(|i| self.p[i as usize]);
                            let s = closest_on_triangle(q, v[0], v[1], v[2]);
                            let d = dot(sub(s, q), sub(s, q)).sqrt();
                            if d <= reach && best.is_none_or(|b| d < b.2) {
                                best = Some((s, self.normals[k as usize], d));
                            }
                        }
                    }
                }
            }
        }
        best
    }
}

impl TriGrid<'_> {
    /// Whether a ray from `o` along unit `dir` hits a triangle within
    /// `len` (skips triangles touching vertex `skip`).
    fn hits(&self, o: [f32; 3], dir: [f32; 3], len: f32, skip: Option<u32>) -> bool {
        self.ray(o, dir, len, skip, true).is_some()
    }

    /// Nearest hit of a ray from `o` along unit `dir` within `len`:
    /// distance and triangle (skips triangles touching vertex `skip`).
    /// With `first`, returns the first hit found, not the nearest.
    fn ray(
        &self,
        o: [f32; 3],
        dir: [f32; 3],
        len: f32,
        skip: Option<u32>,
        first: bool,
    ) -> Option<(f32, u32)> {
        let steps = (len / (0.5 * self.cell)).ceil().max(1.0) as i32;
        let mut seen: Vec<[i32; 3]> = Vec::new();
        let mut best: Option<(f32, u32)> = None;
        for k in 0..=steps {
            let q = add(o, mul(dir, len * k as f32 / steps as f32));
            let c = q.map(|v| (v / self.cell).floor() as i32);
            if seen.contains(&c) {
                continue;
            }
            seen.push(c);
            let Some(list) = self.cells.get(&c) else {
                continue;
            };
            for &t in list {
                let tri = self.tris[t as usize];
                if skip.is_some_and(|s| tri.contains(&s)) {
                    continue;
                }
                let v = tri.map(|i| self.p[i as usize]);
                // Moller-Trumbore.
                let e1 = sub(v[1], v[0]);
                let e2 = sub(v[2], v[0]);
                let pv = cross(dir, e2);
                let det = dot(e1, pv);
                if det.abs() < 1e-12 {
                    continue;
                }
                let inv = 1.0 / det;
                let tv = sub(o, v[0]);
                let u = dot(tv, pv) * inv;
                if !(0.0..=1.0).contains(&u) {
                    continue;
                }
                let qv = cross(tv, e1);
                let w = dot(dir, qv) * inv;
                if w < 0.0 || u + w > 1.0 {
                    continue;
                }
                let d = dot(e2, qv) * inv;
                if d > 1e-4 && d <= len && best.is_none_or(|b| d < b.0) {
                    best = Some((d, t));
                    if first {
                        return best;
                    }
                }
            }
            // Cells are walked in order along the ray; a hit in an earlier
            // cell can still be beaten only by the next cell or so.
            if let Some((d, _)) = best {
                if d < len * (k as f32 - 1.0) / steps as f32 {
                    return best;
                }
            }
        }
        best
    }
}

/// Skin that faces other skin within `gap` along its normal: inside the
/// mouth, behind the ears, in the eye corners. Only for points above
/// `above_y`.
fn tucked(p: &[[f32; 3]], tris: &[[u32; 3]], gap: f32, above_y: f32) -> Vec<bool> {
    let g = TriGrid::new(p, tris, 0.02);
    let n = vertex_normals(p, tris);
    (0..p.len())
        .map(|i| p[i][1] > above_y && g.hits(add(p[i], mul(n[i], 2e-4)), n[i], gap, Some(i as u32)))
        .collect()
}

/// Uniform grid of points for nearest-vertex queries.
struct PointGrid {
    cell: f32,
    cells: HashMap<[i32; 3], Vec<u32>>,
}

impl PointGrid {
    fn new(p: &[[f32; 3]], cell: f32) -> Self {
        let mut cells: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
        for (i, q) in p.iter().enumerate() {
            cells
                .entry(q.map(|v| (v / cell).floor() as i32))
                .or_default()
                .push(i as u32);
        }
        Self { cell, cells }
    }

    fn nearest(
        &self,
        p: &[[f32; 3]],
        q: [f32; 3],
        reach: f32,
        ok: impl Fn(usize) -> bool,
    ) -> Option<(usize, f32)> {
        let c = q.map(|v| (v / self.cell).floor() as i32);
        let r = (reach / self.cell).ceil() as i32;
        let mut best: Option<(usize, f32)> = None;
        for x in -r..=r {
            for y in -r..=r {
                for z in -r..=r {
                    let Some(list) = self.cells.get(&[c[0] + x, c[1] + y, c[2] + z]) else {
                        continue;
                    };
                    for &i in list {
                        let i = i as usize;
                        let d = dot(sub(p[i], q), sub(p[i], q)).sqrt();
                        if d <= reach && best.is_none_or(|b| d < b.1) && ok(i) {
                            best = Some((i, d));
                        }
                    }
                }
            }
        }
        best
    }
}

fn mean_distance(from: &[[f32; 3]], to: &TriGrid<'_>, reach: f32) -> f32 {
    let mut s = 0.0f64;
    let mut n = 0usize;
    for &q in from {
        if let Some((_, _, d)) = to.closest(q, reach) {
            s += f64::from(d);
            n += 1;
        } else {
            s += f64::from(reach);
            n += 1;
        }
    }
    (s / n.max(1) as f64) as f32 * 1000.0
}

/// Edges of the mesh, each vertex's neighbours.
fn neighbours(n: usize, tris: &[[u32; 3]]) -> Vec<Vec<u32>> {
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); n];
    for t in tris {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if !nb[a as usize].contains(&b) {
                nb[a as usize].push(b);
            }
            if !nb[b as usize].contains(&a) {
                nb[b as usize].push(a);
            }
        }
    }
    nb
}

/// Solves `(W + s L) d = W t` for the offsets `d`, one axis at a time, by
/// conjugate gradients from the last answer. `L` is the graph Laplacian.
/// `k` scales the stiffness around each vertex (edge `ij` gets the mean of
/// `k[i]` and `k[j]`). Vertices marked in `pin` are held exactly at `t[i]`
/// (Dirichlet boundary condition), so kept regions keep their exact shape
/// while surrounding vertices blend smoothly into the boundary.
fn solve_pinned(
    nb: &[Vec<u32>],
    w: &[f32],
    t: &[[f32; 3]],
    s: f32,
    k: &[f32],
    pin: Option<&[bool]>,
    d: &mut [[f32; 3]],
) {
    let n = w.len();
    let is_pinned = |i: usize| pin.is_some_and(|p| p[i]);
    let apply = |x: &[f32], out: &mut [f32]| {
        for i in 0..n {
            if is_pinned(i) {
                out[i] = 0.0;
                continue;
            }
            let mut l = 0.0;
            for &j in &nb[i] {
                let j = j as usize;
                l += 0.5 * (k[i] + k[j]) * (x[i] - x[j]);
            }
            out[i] = w[i] * x[i] + s * l;
        }
    };
    for a in 0..3 {
        let b: Vec<f32> = (0..n)
            .map(|i| if is_pinned(i) { 0.0 } else { w[i] * t[i][a] })
            .collect();
        let mut x: Vec<f32> = (0..n)
            .map(|i| if is_pinned(i) { t[i][a] } else { d[i][a] })
            .collect();
        let mut ax = vec![0.0; n];
        apply(&x, &mut ax);
        let mut r: Vec<f32> = (0..n)
            .map(|i| if is_pinned(i) { 0.0 } else { b[i] - ax[i] })
            .collect();
        let mut p = r.clone();
        let mut rr: f32 = r.iter().map(|v| v * v).sum();
        let bb: f32 = b.iter().map(|v| v * v).sum::<f32>().max(1e-20);
        let mut ap = vec![0.0; n];
        for _ in 0..400 {
            if rr < 1e-10 * bb {
                break;
            }
            apply(&p, &mut ap);
            let pap: f32 = p.iter().zip(&ap).map(|(u, v)| u * v).sum();
            if pap <= 0.0 {
                break;
            }
            let alpha = rr / pap;
            for i in 0..n {
                if !is_pinned(i) {
                    x[i] += alpha * p[i];
                    r[i] -= alpha * ap[i];
                }
            }
            let rr2: f32 = r.iter().map(|v| v * v).sum();
            let beta = rr2 / rr;
            rr = rr2;
            for i in 0..n {
                p[i] = if is_pinned(i) { 0.0 } else { r[i] + beta * p[i] };
            }
        }
        for i in 0..n {
            d[i][a] = x[i];
        }
    }
}

fn invert3(m: [[f32; 3]; 3]) -> Option<[[f32; 3]; 3]> {
    let c0 = cross(m[1], m[2]);
    let det = dot(m[0], c0);
    if det.abs() < 1e-9 {
        return None;
    }
    let c1 = cross(m[2], m[0]);
    let c2 = cross(m[0], m[1]);
    let k = 1.0 / det;
    // Rows of m; inverse columns are the cross products.
    Some([
        [c0[0] * k, c1[0] * k, c2[0] * k],
        [c0[1] * k, c1[1] * k, c2[1] * k],
        [c0[2] * k, c1[2] * k, c2[2] * k],
    ])
}

/// Pulls the vertices in `share` (0..1 each) toward one move of their own
/// rest shape: a shift, a size change within 15 % and, with `turn`, a
/// rotation, fitted to where their matches want them.
/// Returns the fitted rigid/similarity offset per vertex when matches exist.
fn keep_whole(
    base: &[[f32; 3]],
    acc: &mut [[f32; 3]],
    w: &mut [f32],
    share: &[f32],
    turn: bool,
) -> Option<Vec<[f32; 3]>> {
    let n = base.len();
    let (mut sw, mut c, mut m) = (0.0f64, [0.0f64; 3], [0.0f64; 3]);
    let to = |i: usize, acc: &[[f32; 3]], w: &[f32]| add(base[i], mul(acc[i], 1.0 / w[i]));
    for i in 0..n {
        let a = f64::from(share[i] * w[i]);
        if a > 0.0 {
            let t = to(i, acc, w);
            sw += a;
            for k in 0..3 {
                c[k] += a * f64::from(base[i][k]);
                m[k] += a * f64::from(t[k]);
            }
        }
    }
    if sw <= 0.0 {
        return None;
    }
    let c = c.map(|v| v / sw);
    let m = m.map(|v| v / sw);
    // Cross-covariance of rest shape against targets.
    let mut cov = [[0.0f64; 3]; 3];
    let (mut den, mut tt) = (0.0f64, 0.0f64);
    for i in 0..n {
        let a = f64::from(share[i] * w[i]);
        if a > 0.0 {
            let t = to(i, acc, w);
            let x = [0, 1, 2].map(|k| f64::from(base[i][k]) - c[k]);
            let y = [0, 1, 2].map(|k| f64::from(t[k]) - m[k]);
            for r in 0..3 {
                for q in 0..3 {
                    cov[r][q] += a * x[r] * y[q];
                }
            }
            den += a * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
            tt += a * (x[0] * y[0] + x[1] * y[1] + x[2] * y[2]);
        }
    }
    // Best rotation (Horn's quaternion), by power iteration.
    let mut rot = [[1.0f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    if turn {
        let s = cov;
        let nm = [
            [
                s[0][0] + s[1][1] + s[2][2],
                s[1][2] - s[2][1],
                s[2][0] - s[0][2],
                s[0][1] - s[1][0],
            ],
            [
                s[1][2] - s[2][1],
                s[0][0] - s[1][1] - s[2][2],
                s[0][1] + s[1][0],
                s[2][0] + s[0][2],
            ],
            [
                s[2][0] - s[0][2],
                s[0][1] + s[1][0],
                -s[0][0] + s[1][1] - s[2][2],
                s[1][2] + s[2][1],
            ],
            [
                s[0][1] - s[1][0],
                s[2][0] + s[0][2],
                s[1][2] + s[2][1],
                -s[0][0] - s[1][1] + s[2][2],
            ],
        ];
        let shift: f64 = nm.iter().flatten().map(|v| v.abs()).sum();
        let mut q = [1.0f64, 0.0, 0.0, 0.0];
        for _ in 0..200 {
            let mut nq = [0.0f64; 4];
            for r in 0..4 {
                nq[r] = shift * q[r] + (0..4).map(|k| nm[r][k] * q[k]).sum::<f64>();
            }
            let l = nq.iter().map(|v| v * v).sum::<f64>().sqrt();
            if l <= 0.0 {
                break;
            }
            q = nq.map(|v| v / l);
        }
        let [qw, qx, qy, qz] = q;
        rot = [
            [
                1.0 - 2.0 * (qy * qy + qz * qz),
                2.0 * (qx * qy - qw * qz),
                2.0 * (qx * qz + qw * qy),
            ],
            [
                2.0 * (qx * qy + qw * qz),
                1.0 - 2.0 * (qx * qx + qz * qz),
                2.0 * (qy * qz - qw * qx),
            ],
            [
                2.0 * (qx * qz - qw * qy),
                2.0 * (qy * qz + qw * qx),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ],
        ];
        // Size after turning.
        tt = 0.0;
        for i in 0..n {
            let a = f64::from(share[i] * w[i]);
            if a > 0.0 {
                let t = to(i, acc, w);
                let x = [0, 1, 2].map(|k| f64::from(base[i][k]) - c[k]);
                let rx = [0, 1, 2].map(|r| (0..3).map(|k| rot[r][k] * x[k]).sum::<f64>());
                tt += a
                    * (0..3)
                        .map(|k| rx[k] * (f64::from(t[k]) - m[k]))
                        .sum::<f64>();
            }
        }
    }
    let grow = if den > 0.0 {
        (tt / den).clamp(0.85, 1.15)
    } else {
        1.0
    };
    let mut whole_out = vec![[0.0f32; 3]; n];
    for i in 0..n {
        if share[i] > 0.0 {
            let x = [0, 1, 2].map(|k| f64::from(base[i][k]) - c[k]);
            let p = [0, 1, 2]
                .map(|r| (m[r] + grow * (0..3).map(|k| rot[r][k] * x[k]).sum::<f64>()) as f32);
            let whole = sub(p, base[i]);
            whole_out[i] = whole;
            acc[i] = add(
                mul(acc[i], 1.0 - share[i]),
                mul(whole, HEAD_HOLD * share[i]),
            );
            w[i] = w[i] * (1.0 - share[i]) + HEAD_HOLD * share[i];
        }
    }
    Some(whole_out)
}

/// How far the model's hand skin looks for ours.
const HAND_REACH: f32 = 0.06;

/// The wrist, then each finger at its knuckle (the thumb from its
/// metacarpal), with the bones each one carries. The finger ends are left
/// as they are: matched one by one they curl onto the model's palm.
const HAND_JOINTS: &[(&[&str], &[&str])] = &[
    (&["carpal_proximal"], &["carpal", "finger"]),
    (
        &["metacarpal_1"],
        &["metacarpal_1", "finger_proximal_1", "finger_distal_1"],
    ),
    (
        &["finger_proximal_1"],
        &["finger_proximal_1", "finger_distal_1"],
    ),
    (
        &["finger_proximal_2"],
        &["finger_proximal_2", "finger_middle_2", "finger_distal_2"],
    ),
    (
        &["finger_proximal_3"],
        &["finger_proximal_3", "finger_middle_3", "finger_distal_3"],
    ),
    (
        &["finger_proximal_4"],
        &["finger_proximal_4", "finger_middle_4", "finger_distal_4"],
    ),
    (
        &["finger_proximal_5"],
        &["finger_proximal_5", "finger_middle_5", "finger_distal_5"],
    ),
];

/// Turns shoulders, elbows, hips, knees and ankles, one joint at a time,
/// to bring each limb's skin onto the model.
fn refine_limbs(
    person: &Person,
    pose: &foreplay_anatomy::pose::PoseSpec,
    shift: [f32; 3],
    grid: &TriGrid<'_>,
) -> Result<foreplay_anatomy::pose::PoseSpec, FitError> {
    use foreplay_anatomy::pose::Side;
    const REACH: f32 = 0.12;
    let mut pose = pose.clone();
    for side in [Side::Left, Side::Right] {
        let sfx = match side {
            Side::Left => ".L",
            Side::Right => ".R",
        };
        let mut hand: Option<(Vec<usize>, Vec<[f32; 3]>)> = None;
        for (joints, below) in [
            (
                &["humerus"][..],
                &[
                    "humerus",
                    "ulna",
                    "radius",
                    "carpal",
                    "metacarpal",
                    "phalanx",
                    "finger",
                ][..],
            ),
            (
                &["ulna", "radius"][..],
                &[
                    "ulna",
                    "radius",
                    "carpal",
                    "metacarpal",
                    "phalanx",
                    "finger",
                ][..],
            ),
            (
                &["femur"][..],
                &[
                    "femur",
                    "tibia",
                    "fibula",
                    "talus",
                    "calcaneus",
                    "tarsal",
                    "toe",
                    "cuboid",
                    "navicular",
                    "cuneiform",
                ][..],
            ),
            (
                &["tibia"][..],
                &[
                    "tibia",
                    "fibula",
                    "talus",
                    "calcaneus",
                    "tarsal",
                    "toe",
                    "cuboid",
                    "navicular",
                    "cuneiform",
                ][..],
            ),
        ]
        .into_iter()
        .chain(HAND_JOINTS.iter().copied())
        {
            let is_hand = joints[0] == "carpal_proximal"
                || joints[0].starts_with("finger")
                || joints[0].starts_with("metacarpal");
            if is_hand && hand.is_none() {
                // Our hand, and the model's skin around it, as the arm now lies.
                let ours: Vec<usize> = on_bones(person, |n| {
                    n.ends_with(sfx) && (n.contains("carpal") || n.starts_with("finger"))
                })
                .iter()
                .enumerate()
                .filter_map(|(i, &h)| h.then_some(i))
                .collect();
                // Start from whichever is closer: the hand as the fit left
                // it, or a flat one (many models stand with open hands).
                let mut flat = pose.clone();
                flat.joints.retain(|j| {
                    !(j.bone.ends_with(sfx)
                        && (j.bone.starts_with("carpal_proximal")
                            || j.bone.starts_with("finger")
                            || j.bone.starts_with("metacarpal")))
                });
                let mut near = vec![false; grid.p.len()];
                let mut posed = Vec::new();
                for p in [&pose, &flat] {
                    let v = person.pose(p)?;
                    let pts: Vec<[f32; 3]> = ours.iter().map(|&i| add(v[i], shift)).collect();
                    let pg = PointGrid::new(&pts, 0.01);
                    for (k, &q) in grid.p.iter().enumerate() {
                        near[k] |= pg.nearest(&pts, q, 0.05, |_| true).is_some();
                    }
                    posed.push(pts);
                }
                let theirs: Vec<[f32; 3]> = grid
                    .p
                    .iter()
                    .zip(&near)
                    .filter_map(|(&q, &n)| n.then_some(q))
                    .step_by(2)
                    .collect();
                let both_ways = |pts: &[[f32; 3]]| {
                    let pg = PointGrid::new(pts, 0.01);
                    let a: f32 = pts
                        .iter()
                        .map(|&q| grid.closest(q, REACH).map_or(REACH, |c| c.2))
                        .sum::<f32>()
                        / pts.len().max(1) as f32;
                    let b: f32 = theirs
                        .iter()
                        .map(|&q| {
                            pg.nearest(pts, q, HAND_REACH, |_| true)
                                .map_or(HAND_REACH, |c| c.1)
                        })
                        .sum::<f32>()
                        / theirs.len().max(1) as f32;
                    a + b
                };
                if both_ways(&posed[1]) < both_ways(&posed[0]) {
                    pose = flat;
                }
                hand = Some((ours, theirs));
            }
            let skin_of = on_bones(person, |n| {
                n.ends_with(sfx) && below.iter().any(|b| n.contains(b))
            });
            let idx: Vec<usize> = (0..skin_of.len()).filter(|&i| skin_of[i]).collect();
            if idx.is_empty() {
                continue;
            }
            let cost = |p: &foreplay_anatomy::pose::PoseSpec| -> Result<f32, FitError> {
                let v = person.pose(p)?;
                let mut s = 0.0;
                for &i in idx.iter().step_by(3) {
                    let q = add(v[i], shift);
                    s += grid.closest(q, REACH).map_or(REACH, |c| c.2);
                }
                if let Some((ours, theirs)) = hand.as_ref().filter(|_| is_hand) {
                    // Both ways on the hand, or a finger can hide inside the
                    // palm and still sit close to the model's skin.
                    let pts: Vec<[f32; 3]> = ours.iter().map(|&i| add(v[i], shift)).collect();
                    let pg = PointGrid::new(&pts, 0.01);
                    let mut back = 0.0;
                    for &q in theirs {
                        back += pg
                            .nearest(&pts, q, HAND_REACH, |_| true)
                            .map_or(HAND_REACH, |c| c.1);
                    }
                    s = s / (idx.len() / 3).max(1) as f32 + back / theirs.len().max(1) as f32;
                }
                Ok(s)
            };
            let mut best = cost(&pose)?;
            let steps: &[f32] = if joints[0] == "carpal_proximal" {
                &[16.0, 8.0, 4.0, 2.0, 1.0]
            } else {
                &[6.0, 3.0, 1.5, 0.75]
            };
            for &step in steps {
                let mut moved = true;
                let mut rounds = 0;
                while moved && rounds < 6 {
                    moved = false;
                    rounds += 1;
                    // Fingers only bend (about the front axis, a T-pose
                    // hand pointing out sideways); turned other ways they
                    // bunch onto one of the model's fingers.
                    let bends_only = joints[0].starts_with("finger_middle")
                        || joints[0].starts_with("finger_distal")
                        || (joints[0].starts_with("finger_proximal")
                            && joints[0] != "finger_proximal_1");
                    let axes: &[[f32; 3]] = if bends_only {
                        &[[0.0, 0.0, 1.0]]
                    } else {
                        &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                    };
                    for &axis in axes {
                        for sign in [1.0, -1.0] {
                            let mut p = pose.clone();
                            for j in joints {
                                p.rotate_side(j, side, axis, sign * step);
                            }
                            let c = cost(&p)?;
                            if c < best - 1e-6 {
                                best = c;
                                pose = p;
                                moved = true;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(pose)
}

/// Vertices mostly bound to bones whose names pass `pick`.
fn on_bones(person: &Person, pick: impl Fn(&str) -> bool) -> Vec<bool> {
    weight_on(person, pick)
        .into_iter()
        .map(|w| w > 0.3)
        .collect()
}

/// Each vertex's skinning weight on bones whose names pass `pick`.
fn weight_on(person: &Person, pick: impl Fn(&str) -> bool) -> Vec<f32> {
    let names = person.anatomy.bone_names();
    let picked: Vec<bool> = names
        .iter()
        .map(|n| foreplay_anatomy::soa::fixed_name_str(n).is_some_and(&pick))
        .collect();
    person
        .body
        .bones
        .iter()
        .zip(&person.body.weights)
        .map(|(b, w)| {
            (0..4)
                .filter(|&k| picked.get(b[k] as usize).copied().unwrap_or(false))
                .map(|k| w[k])
                .sum::<f32>()
        })
        .collect()
}

/// Vertices within `reach` of a hole in the mesh (an open edge, once
/// vertices at the same place are taken as one). A model with an add-on
/// piece often has the skin under it cut away; the cut is not body and is
/// not matched.
fn near_holes(p: &[[f32; 3]], tris: &[[u32; 3]], reach: f32) -> Vec<bool> {
    let mut id: HashMap<[i32; 3], u32> = HashMap::new();
    let weld: Vec<u32> = p
        .iter()
        .enumerate()
        .map(|(i, v)| {
            *id.entry(v.map(|c| (c * 1e5).round() as i32))
                .or_insert(i as u32)
        })
        .collect();
    let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
    for t in tris {
        let t = t.map(|i| weld[i as usize]);
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *edges.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let open: Vec<[f32; 3]> = edges
        .iter()
        .filter(|&(_, &n)| n == 1)
        .map(|(&(a, b), _)| mul(add(p[a as usize], p[b as usize]), 0.5))
        .collect();
    if open.is_empty() {
        return vec![false; p.len()];
    }
    let g = PointGrid::new(&open, reach);
    p.iter()
        .map(|&q| g.nearest(&open, q, reach, |_| true).is_some())
        .collect()
}

/// Skin of the model's this close to other skin of its own, along its
/// normal, is the wall of a fold.
const FOLD_GAP: f32 = 0.025;
/// How much an armpit vertex lifted into a fold pulls, against 1 to 2 for
/// other skin.
const FOLD_WEIGHT: f32 = 4.0;
/// How far above an armpit vertex a fold's top may be, and how far to the
/// side.
const FOLD_DEPTH: f32 = 0.07;
const FOLD_WIDTH: f32 = 0.02;

/// How hard a kept head holds on to moving only as a whole.
const HEAD_HOLD: f32 = 4.0;
/// Bones of the foot, by part of their name.
const FOOT_BONES: [&str; 7] = [
    "talus",
    "calcaneus",
    "tarsal",
    "toe",
    "cuboid",
    "navicular",
    "cuneiform",
];
/// Smoothing passes over where a kept hand or foot gives way to the wrap.
const HAND_BLEND_STEPS: usize = 16;
/// Smoothing passes over where the kept head gives way to the wrap.
/// Kept localized to the neck below the pinned skull/mandible boundary so
/// the fade neither leaks up into the face nor down onto the shoulders.
const HEAD_BLEND_STEPS: usize = 12;

/// Stiffness between the legs, against 1 elsewhere.
const LEGS_STIFF: f32 = 40.0;
/// The model-to-ours pass looks this much further than `reach_m`: it is
/// what pulls our skin up into an armpit or a crotch that sits higher than
/// ours.
const BACK_REACH: f32 = 1.7;

/// Vertices between the legs, on our posed body: kept smooth.
fn between_the_legs(p: &[[f32; 3]]) -> Vec<bool> {
    let h = p.iter().map(|v| v[1]).fold(f32::MIN, f32::max);
    // The crotch is the lowest point of the middle line between knee and
    // chest height.
    let mut crotch: Option<[f32; 3]> = None;
    for &v in p {
        if v[0].abs() < 0.012
            && v[1] > 0.3 * h
            && v[1] < 0.7 * h
            && crotch.is_none_or(|c| v[1] < c[1])
        {
            crotch = Some(v);
        }
    }
    let Some(c) = crotch else {
        return vec![false; p.len()];
    };
    p.iter()
        .map(|v| {
            let (dx, dy) = (v[0] / 0.075, (v[1] - (c[1] + 0.03)) / 0.075);
            dx * dx + dy * dy < 1.0 && v[2] > c[2] - 0.02
        })
        .collect()
}

/// Lays `fit`'s body onto its source model. See the module notes.
///
/// # Errors
/// If our body can't be built or posed.
pub fn wrap(fit: &BodyFit, opt: &WrapOptions) -> Result<BodyWrap, FitError> {
    wrap_person(fit, &fit.preset.person(1)?, opt)
}

/// As [`wrap`], onto a person built from `fit.preset` some other way (with
/// its own face, say). The offsets belong to that person.
///
/// # Errors
/// If the person can't be posed.
pub fn wrap_person(
    fit: &BodyFit,
    person: &Person,
    opt: &WrapOptions,
) -> Result<BodyWrap, FitError> {
    let src = &fit.source;
    let grid = TriGrid::new(&src.positions, &src.triangles, 0.02);
    // The fit only matched arm and leg angles; first turn each limb
    // joint until its skin lies on the model's (a misplaced arm would
    // otherwise be dragged over by the wrap and fold).
    let pose = refine_limbs(&person, &fit.pose, fit.shift, &grid)?;
    let mats = person.bone_matrices(&pose)?;
    let base: Vec<[f32; 3]> = person
        .skin(&mats)
        .into_iter()
        .map(|v| add(v, fit.shift))
        .collect();
    let tris = person.triangles().to_vec();
    let n = base.len();
    let src_normals = vertex_normals(&src.positions, &src.triangles);
    let nb = neighbours(n, &tris);
    let legs = between_the_legs(&base);
    let hands = on_bones(&person, |n| {
        n.contains("carpal") || (n.contains("phalanx") && !n.starts_with("toe"))
    });
    let top = base.iter().map(|v| v[1]).fold(f32::MIN, f32::max);
    let inner = tucked(&base, &tris, 0.012, 0.84 * top);
    let held: Vec<bool> = (0..base.len())
        .map(|i| (hands[i] && !opt.keep_hands) || inner[i])
        .collect();
    // The source's own vertices between the legs, and its own tucked-in
    // skin, are not matched either.
    let src_top = src.positions.iter().map(|v| v[1]).fold(f32::MIN, f32::max);
    let src_inner = tucked(&src.positions, &src.triangles, 0.012, 0.84 * src_top);
    let src_open = near_holes(&src.positions, &src.triangles, 0.04);
    let src_held = {
        let pg = PointGrid::new(&base, 0.03);
        src.positions
            .iter()
            .enumerate()
            .map(|(k, &q)| {
                src_inner[k]
                    || src_open[k]
                    || pg
                        .nearest(&base, q, 0.06, |_| true)
                        .is_some_and(|(i, _)| hands[i])
            })
            .collect::<Vec<bool>>()
    };
    // Armpits: skin shared between the upper arm and the trunk. With the
    // arms down, a model's armpit is often a deep narrow fold, and our
    // skin there spans it as a web. Those vertices are lifted to the top
    // of the fold right above them.
    let armpit: Vec<bool> = weight_on(&person, |n| n.starts_with("humerus"))
        .into_iter()
        .map(|w| w > 0.08 && w < 0.92)
        .collect();
    let folds: Vec<[f32; 3]> = tucked(&src.positions, &src.triangles, FOLD_GAP, 0.5 * src_top)
        .into_iter()
        .zip(&src.positions)
        .filter(|(t, p)| *t && p[1] < 0.84 * src_top)
        .map(|(_, p)| *p)
        .collect();
    // How much each vertex belongs to the head: skull and jaw stay strictly
    // pinned at 1.0 (exact similarity transform, zero face deformation),
    // fading out only downward across the neck.
    let head_keep: Option<(Vec<f32>, Vec<bool>)> = opt.keep_head.then(|| {
        let skull = weight_on(person, |n| {
            n.starts_with("skull") || n.starts_with("mandible")
        });
        let neck = weight_on(person, |n| n.starts_with("cervical"));
        let core: Vec<bool> = skull.iter().map(|&s| s >= 0.90).collect();
        let mut h: Vec<f32> = skull
            .iter()
            .zip(&neck)
            .enumerate()
            .map(|(i, (s, c))| if core[i] { 1.0 } else { (s + 0.6 * c).min(1.0) })
            .collect();
        // Bone weights change sharply under the jaw; spread the change out
        // strictly across non-core neck vertices so the pinned head and the
        // wrapped neck meet without a ridge and zero face vertices soften.
        for _ in 0..HEAD_BLEND_STEPS {
            h = (0..n)
                .map(|i| {
                    if core[i] {
                        return 1.0;
                    }
                    if nb[i].is_empty() {
                        return h[i];
                    }
                    let m = nb[i].iter().map(|&j| h[j as usize]).sum::<f32>() / nb[i].len() as f32;
                    0.5 * (h[i] + m)
                })
                .collect();
        }
        (h, core)
    });
    // Each kept hand and foot by itself, fading out over the wrist or ankle.
    let keep_part = |sfx: &str, part: &dyn Fn(&str) -> bool| -> Vec<f32> {
        let mut h = weight_on(person, |n| n.ends_with(sfx) && part(n));
        for _ in 0..HAND_BLEND_STEPS {
            h = (0..n)
                .map(|i| {
                    if nb[i].is_empty() {
                        return h[i];
                    }
                    let m = nb[i].iter().map(|&j| h[j as usize]).sum::<f32>() / nb[i].len() as f32;
                    0.5 * (h[i] + m)
                })
                .collect();
        }
        h
    };
    let mut whole_parts: Vec<Vec<f32>> = Vec::new();
    for sfx in [".L", ".R"] {
        if opt.keep_hands {
            whole_parts.push(keep_part(sfx, &|n| {
                n.contains("carpal") || n.starts_with("finger")
            }));
        }
        if opt.keep_feet {
            whole_parts.push(keep_part(sfx, &|n| {
                FOOT_BONES.iter().any(|b| n.contains(b))
            }));
        }
    }
    let before_mm = mean_distance(&base, &grid, 2.0 * opt.reach_m);
    let ours = |p: &[[f32; 3]]| FitMesh {
        positions: p.to_vec(),
        triangles: tris.clone(),
    };
    let back_before_mm = {
        let m = ours(&base);
        let g = TriGrid::new(&m.positions, &m.triangles, 0.02);
        mean_distance(&src.positions, &g, 2.0 * opt.reach_m)
    };

    let mut d = vec![[0.0f32; 3]; n];
    let base_n = face_normals(&base, &tris);
    // Stiffer where the skin folded over in an earlier round.
    // Between the legs the skin follows only the broad shape (how high
    // the legs part, the gap between the thighs): stiff enough there that
    // no detail of the model's comes across.
    let mut k: Vec<f32> = legs
        .iter()
        .map(|&l| if l { LEGS_STIFF } else { 1.0 })
        .collect();
    let last = *opt.rounds.last().unwrap_or(&1.0);
    let rounds: Vec<f32> = opt.rounds.iter().copied().chain([last; 4]).collect();
    for (round, &stiff) in rounds.iter().enumerate() {
        if round >= 4 {
            let cur: Vec<[f32; 3]> = (0..n).map(|i| add(base[i], d[i])).collect();
            let now = face_normals(&cur, &tris);
            for (t, (a, b)) in tris.iter().zip(base_n.iter().zip(&now)) {
                if dot(*a, *b) < 0.5 {
                    for &i in t {
                        k[i as usize] = (k[i as usize] * 4.0).min(200.0);
                    }
                }
            }
        }
        let cur: Vec<[f32; 3]> = (0..n).map(|i| add(base[i], d[i])).collect();
        let nrm = vertex_normals(&cur, &tris);
        let mut w = vec![0.0f32; n];
        let mut acc = vec![[0.0f32; 3]; n];
        // Ours to theirs.
        for i in 0..n {
            if held[i] {
                continue;
            }
            if let Some((s, fnrm, _)) = grid.closest(cur[i], opt.reach_m) {
                if dot(fnrm, nrm[i]) >= opt.min_cos {
                    acc[i] = add(
                        acc[i],
                        add(d[i], pull(sub(s, cur[i]), fnrm, opt.along_normal)),
                    );
                    w[i] += 1.0;
                }
            }
        }
        // Along our own normal, both ways: finds the model's skin across a
        // gap the closest point can't see, such as the top of an armpit or
        // the crotch sitting higher than ours (our skin there faces down,
        // the sides of the model's notch face sideways).
        for i in 0..n {
            if held[i] {
                continue;
            }
            let mut hit: Option<([f32; 3], [f32; 3], f32)> = None;
            for sign in [-1.0f32, 1.0] {
                let dir = mul(nrm[i], sign);
                if let Some((t, tri)) = grid.ray(cur[i], dir, 2.0 * opt.reach_m, None, false) {
                    let fnrm = grid.normals[tri as usize];
                    if dot(fnrm, nrm[i]) >= opt.min_cos && hit.is_none_or(|h| t < h.2) {
                        hit = Some((add(cur[i], mul(dir, t)), fnrm, t));
                    }
                }
            }
            if let Some((s, fnrm, _)) = hit {
                acc[i] = add(
                    acc[i],
                    add(d[i], pull(sub(s, cur[i]), fnrm, opt.along_normal)),
                );
                w[i] += 1.0;
            }
        }
        // Theirs to ours: pulls our skin out into bumps the first pass
        // misses (a chest, a stomach, a nose).
        let pg = PointGrid::new(&cur, 0.02);
        for (k, &q) in src.positions.iter().enumerate() {
            if src_held[k] {
                continue;
            }
            let sn = src_normals[k];
            if let Some((i, _)) = pg.nearest(&cur, q, BACK_REACH * opt.reach_m, |i| {
                !held[i] && dot(sn, nrm[i]) >= opt.min_cos
            }) {
                acc[i] = add(
                    acc[i],
                    add(d[i], pull(sub(q, cur[i]), sn, opt.along_normal)),
                );
                w[i] += 1.0;
            }
        }
        let head_whole = head_keep.as_ref().and_then(|(h, _)| {
            // The head keeps its exact shape via a similarity transform
            // (translation, uniform scale, rotation): preserves face ratios
            // while aligning subtle head nod/turn for better silhouette IoU.
            keep_whole(&base, &mut acc, &mut w, h, true)
        });
        for h in &whole_parts {
            // So do hands and feet (ours have nails and creases), turning too.
            let _ = keep_whole(&base, &mut acc, &mut w, h, true);
        }
        for i in 0..n {
            if !armpit[i] || held[i] {
                continue;
            }
            let c = cur[i];
            let mut top: Option<[f32; 3]> = None;
            for &q in &folds {
                let (dx, dz) = (q[0] - c[0], q[2] - c[2]);
                if q[1] > c[1]
                    && q[1] - c[1] < FOLD_DEPTH
                    && dx * dx + dz * dz < FOLD_WIDTH * FOLD_WIDTH
                    && top.is_none_or(|t| q[1] > t[1])
                {
                    top = Some(q);
                }
            }
            if let Some(q) = top {
                acc[i] = mul(add(d[i], sub(q, c)), FOLD_WEIGHT);
                w[i] = FOLD_WEIGHT;
            }
        }
        let mut t: Vec<[f32; 3]> = (0..n)
            .map(|i| {
                if w[i] > 0.0 {
                    mul(acc[i], 1.0 / w[i])
                } else {
                    d[i]
                }
            })
            .collect();
        let pin = if let (Some((_, core)), Some(whole)) = (&head_keep, &head_whole) {
            for i in 0..n {
                if core[i] {
                    t[i] = whole[i];
                }
            }
            Some(core.as_slice())
        } else {
            None
        };
        let w: Vec<f32> = w.iter().map(|&x| x.min(FOLD_WEIGHT)).collect();
        solve_pinned(&nb, &w, &t, stiff, &k, pin, &mut d);
    }

    let wrapped: Vec<[f32; 3]> = (0..n).map(|i| add(base[i], d[i])).collect();
    let after_mm = mean_distance(&wrapped, &grid, 2.0 * opt.reach_m);
    let back_after_mm = {
        let g = TriGrid::new(&wrapped, &tris, 0.02);
        mean_distance(&src.positions, &g, 2.0 * opt.reach_m)
    };
    // Back to the rest pose: undo each vertex's blend of bone matrices.
    let offsets = unpose(&person, &mats, &d, &nb);
    Ok(BodyWrap {
        pose,
        offsets,
        unwrapped: FitMesh {
            positions: base,
            triangles: tris.clone(),
        },
        wrapped: FitMesh {
            positions: wrapped,
            triangles: tris,
        },
        before_mm,
        after_mm,
        back_before_mm,
        back_after_mm,
        held_smooth: legs.iter().filter(|&&h| h).count(),
    })
}

/// A pull `v` toward the model, part of it only along the normal `n`.
fn pull(v: [f32; 3], n: [f32; 3], along: f32) -> [f32; 3] {
    add(mul(v, 1.0 - along), mul(n, along * dot(v, n)))
}

/// Posed offsets to rest offsets, through each vertex's skinning blend.
/// Where the blend squashes the skin (deep in an armpit, the matrices of
/// two bones averaged), undoing it would blow the offset up; there the
/// offset is taken from the neighbours instead (as
/// `scripts/people/cook_body_form.py` does).
fn unpose(
    person: &Person,
    mats: &[foreplay_anatomy::pose::Affine],
    d: &[[f32; 3]],
    nb: &[Vec<u32>],
) -> Vec<[f32; 3]> {
    let b = &person.body;
    let mut squashed = vec![false; d.len()];
    let mut out: Vec<[f32; 3]> = d
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let mut m = [[0.0f32; 3]; 3];
            for k in 0..4 {
                let wk = b.weights[i][k];
                if wk > 0.0 {
                    let a = &mats[b.bones[i][k] as usize];
                    for r in 0..3 {
                        for c in 0..3 {
                            m[r][c] += wk * a[r][c];
                        }
                    }
                }
            }
            if dot(m[0], cross(m[1], m[2])) < 0.6 {
                squashed[i] = true;
            }
            invert3(m).map_or(v, |inv| [dot(inv[0], v), dot(inv[1], v), dot(inv[2], v)])
        })
        .collect();
    for _ in 0..20 {
        for i in 0..out.len() {
            if squashed[i] && !nb[i].is_empty() {
                let mut s = [0.0f32; 3];
                for &j in &nb[i] {
                    s = add(s, out[j as usize]);
                }
                out[i] = mul(s, 1.0 / nb[i].len() as f32);
            }
        }
    }
    out
}

/// Multi-view orthographic silhouette IoU summary matching the 7 standard
/// gate angles (front 0°, 30°, 60°, side 90°, 120°, 150°, back 180°).
#[derive(Clone, Debug)]
pub struct SilhouetteScore {
    pub views: Vec<(&'static str, f32)>,
    pub mean: f32,
    pub min: f32,
}

/// Computes common-origin orthographic silhouette IoU across 7 azimuth views
/// at raster resolution `cell_m` (e.g. `0.002` m = 2 mm).
#[must_use]
pub fn silhouette_iou(a: &FitMesh, b: &FitMesh, cell_m: f32) -> SilhouetteScore {
    const ANGLES: [(&str, f32); 7] = [
        ("front", 0.0),
        ("30deg", 30.0),
        ("60deg", 60.0),
        ("side", 90.0),
        ("120deg", 120.0),
        ("150deg", 150.0),
        ("back", 180.0),
    ];
    let cell = cell_m.max(0.0005);
    let mut views = Vec::with_capacity(ANGLES.len());
    for (name, deg) in ANGLES {
        let (s, c) = deg.to_radians().sin_cos();
        let proj = |v: [f32; 3]| (v[0] * c - v[2] * s, v[1]);
        let (mut x0, mut x1, mut y0, mut y1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for v in a.positions.iter().chain(&b.positions) {
            let (px, py) = proj(*v);
            x0 = x0.min(px);
            x1 = x1.max(px);
            y0 = y0.min(py);
            y1 = y1.max(py);
        }
        let w = ((x1 - x0) / cell).ceil().max(1.0) as usize + 2;
        let h = ((y1 - y0) / cell).ceil().max(1.0) as usize + 2;
        let raster = |m: &FitMesh| {
            let mut mask = vec![false; w * h];
            for t in &m.triangles {
                let pa = proj(m.positions[t[0] as usize]);
                let pb = proj(m.positions[t[1] as usize]);
                let pc = proj(m.positions[t[2] as usize]);
                let to_px = |p: (f32, f32)| ((p.0 - x0) / cell + 1.0, (p.1 - y0) / cell + 1.0);
                let (pa, pb, pc) = (to_px(pa), to_px(pb), to_px(pc));
                let bx0 = pa.0.min(pb.0).min(pc.0).floor().max(0.0) as usize;
                let bx1 = (pa.0.max(pb.0).max(pc.0).ceil().max(0.0) as usize).min(w - 1);
                let by0 = pa.1.min(pb.1).min(pc.1).floor().max(0.0) as usize;
                let by1 = (pa.1.max(pb.1).max(pc.1).ceil().max(0.0) as usize).min(h - 1);
                let area = (pb.0 - pa.0) * (pc.1 - pa.1) - (pb.1 - pa.1) * (pc.0 - pa.0);
                if area.abs() < 1e-6 {
                    // Thin/edge-on triangle: still mark corner pixels.
                    for (px, py) in [pa, pb, pc] {
                        let ix = (px as usize).min(w - 1);
                        let iy = (py as usize).min(h - 1);
                        mask[iy * w + ix] = true;
                    }
                    continue;
                }
                for y in by0..=by1 {
                    let py = y as f32 + 0.5;
                    for x in bx0..=bx1 {
                        let px = x as f32 + 0.5;
                        let w0 = ((pb.0 - px) * (pc.1 - py) - (pb.1 - py) * (pc.0 - px)) / area;
                        let w1 = ((pc.0 - px) * (pa.1 - py) - (pc.1 - py) * (pa.0 - px)) / area;
                        let w2 = 1.0 - w0 - w1;
                        if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                            mask[y * w + x] = true;
                        }
                    }
                }
            }
            mask
        };
        let ma = raster(a);
        let mb = raster(b);
        let (mut inter, mut uni) = (0usize, 0usize);
        for (&ea, &eb) in ma.iter().zip(&mb) {
            if ea && eb {
                inter += 1;
            }
            if ea || eb {
                uni += 1;
            }
        }
        let iou = if uni == 0 {
            1.0
        } else {
            inter as f32 / uni as f32
        };
        views.push((name, iou));
    }
    let mean = views.iter().map(|v| v.1).sum::<f32>() / views.len() as f32;
    let min = views.iter().map(|v| v.1).fold(f32::MAX, f32::min);
    SilhouetteScore { views, mean, min }
}

/// `.fpwrap` file: `FPWRAP1\0`, vertex count (u32 LE), then each offset as
/// three i16 LE in tenths of a millimetre.
#[must_use]
pub fn write_wrap(offsets: &[[f32; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + offsets.len() * 6);
    out.extend_from_slice(b"FPWRAP1\0");
    out.extend_from_slice(&(offsets.len() as u32).to_le_bytes());
    for v in offsets {
        for a in v {
            let q = (a * 10_000.0).round().clamp(-32767.0, 32767.0) as i16;
            out.extend_from_slice(&q.to_le_bytes());
        }
    }
    out
}

/// Reads [`write_wrap`].
///
/// # Errors
/// If the bytes are not a wrap file.
pub fn read_wrap(bytes: &[u8]) -> Result<Vec<[f32; 3]>, FitError> {
    if bytes.len() < 12 || &bytes[..8] != b"FPWRAP1\0" {
        return Err(FitError::BadMesh("not a .fpwrap file".into()));
    }
    let n = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if bytes.len() != 12 + n * 6 {
        return Err(FitError::BadMesh(".fpwrap has the wrong length".into()));
    }
    Ok((0..n)
        .map(|i| {
            let o = 12 + i * 6;
            let g = |k: usize| {
                f32::from(i16::from_le_bytes([bytes[o + k], bytes[o + k + 1]])) / 10_000.0
            };
            [g(0), g(2), g(4)]
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body_fit::{FitOptions, fit};
    use crate::person::PersonRecipe;
    use foreplay_anatomy::pose::PoseSpec;

    #[test]
    fn wrap_file_round_trips() {
        let v = vec![
            [0.0123, -0.0456, 0.0789],
            [0.0, 0.0, 0.0],
            [-0.3, 0.3, 0.001],
        ];
        let back = read_wrap(&write_wrap(&v)).unwrap();
        for (a, b) in v.iter().zip(&back) {
            for k in 0..3 {
                assert!((a[k] - b[k]).abs() < 1e-4);
            }
        }
        assert!(read_wrap(b"nope").is_err());
    }

    /// A body with a shape no slider makes (a soft bump on the belly and a
    /// flattened upper back): the sliders can't follow it, the wrap can.
    #[test]
    #[ignore = "builds a few hundred bodies; run in release"]
    fn wrap_follows_what_sliders_cannot() {
        let r = PersonRecipe::woman(3, 1.68, 62.0);
        let person = Person::sculpted(&r, None, &|skin: &mut [[f32; 3]], _| {
            for v in skin.iter_mut() {
                let (dx, dy) = (v[0] / 0.07, (v[1] - 1.0) / 0.07);
                let bump = (-(dx * dx + dy * dy)).exp();
                if v[2] > 0.0 {
                    v[2] += 0.02 * bump;
                }
                if v[2] < -0.05 && v[1] > 1.25 && v[1] < 1.4 {
                    v[2] = v[2].max(-0.09);
                }
            }
        })
        .unwrap();
        let mut pose = PoseSpec::rest();
        pose.rotate_sym("humerus", [0.0, 0.0, 1.0], -50.0);
        let model = FitMesh {
            positions: person.pose(&pose).unwrap(),
            triangles: person.triangles().to_vec(),
        };
        let f = fit(
            &model,
            &FitOptions {
                sex: Some(0.0),
                ..FitOptions::default()
            },
        )
        .unwrap();
        let w = wrap(&f, &WrapOptions::default()).unwrap();
        assert!(w.after_mm < 2.0, "{} mm after", w.after_mm);
        assert!(
            w.after_mm < 0.4 * w.before_mm,
            "{} -> {} mm",
            w.before_mm,
            w.after_mm
        );
        assert!(w.held_smooth > 0, "nothing held between the legs");
        // The preset plays it back.
        let mut p = f.preset.clone();
        p.wrap = Some(std::sync::Arc::new(w.offsets.clone()));
        let again = p.person(1).unwrap().pose(&w.pose).unwrap();
        for (a, b) in again.iter().zip(&w.wrapped.positions) {
            let d: f32 = (0..3)
                .map(|k| (a[k] + f.shift[k] - b[k]).powi(2))
                .sum::<f32>()
                .sqrt();
            assert!(d < 1e-3, "played back {d} m off");
        }

        // Our own feet kept: the toes only move, turn and grow as a whole.
        let kept = wrap(
            &f,
            &WrapOptions {
                keep_feet: true,
                ..WrapOptions::default()
            },
        )
        .unwrap();
        assert!(kept.after_mm < 2.5, "{} mm with our feet", kept.after_mm);
        let ours = f.preset.without_wrap().person(1).unwrap();
        let toes = weight_on(&ours, |n| n.ends_with(".L") && n.contains("toe_phalanx"));
        let rest = &ours.body.rest_positions;
        let ratio = |o: &[[f32; 3]]| {
            let (mut lo, mut hi, mut n) = (f32::MAX, 0.0f32, 0);
            for t in ours.triangles() {
                let (a, b) = (t[0] as usize, t[1] as usize);
                if toes[a] < 0.99 || toes[b] < 0.99 {
                    continue;
                }
                let len = |p: &dyn Fn(usize, usize) -> f32| {
                    (0..3)
                        .map(|k| (p(a, k) - p(b, k)).powi(2))
                        .sum::<f32>()
                        .sqrt()
                };
                let was = len(&|i, k| rest[i][k]);
                if was < 2e-3 {
                    continue;
                }
                let r = len(&|i, k| rest[i][k] + o[i][k]) / was;
                (lo, hi, n) = (lo.min(r), hi.max(r), n + 1);
            }
            assert!(n > 20, "only {n} toe edges");
            hi / lo
        };
        let (free, held) = (ratio(&w.offsets), ratio(&kept.offsets));
        println!("toe edge spread: wrapped {free:.3}, kept {held:.3}");
        assert!(held < 1.05, "toes bent: {held}");
        assert!(held < free, "keeping the feet changed nothing");
    }

    #[test]
    fn crotch_stiffness_stays_40x() {
        assert_eq!(LEGS_STIFF, 40.0);
        let p = Person::new(&PersonRecipe::woman(3, 1.68, 62.0)).unwrap();
        let legs = between_the_legs(&p.body.rest_positions);
        assert!(
            legs.iter().any(|&x| x),
            "between_the_legs should mark crotch region vertices"
        );
    }

    #[test]
    fn solve_pinned_holds_core_vertices_exact() {
        let nb = vec![vec![1], vec![0, 2], vec![1, 3], vec![2]];
        let w = vec![1.0, 1.0, 1.0, 1.0];
        let t = vec![
            [0.05, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [-0.05, 0.0, 0.0],
        ];
        let k = vec![1.0, 1.0, 1.0, 1.0];
        let pin = vec![true, false, false, false];
        let mut d = vec![[0.0; 3]; 4];
        solve_pinned(&nb, &w, &t, 40.0, &k, Some(&pin), &mut d);
        assert!(
            (d[0][0] - 0.05).abs() < 1e-6,
            "pinned vertex drifted to {}",
            d[0][0]
        );
        assert!(
            d[1][0] > d[2][0] && d[2][0] > d[3][0],
            "free neighbors should blend monotonically: {d:?}"
        );
    }

    #[test]
    fn keep_whole_recovers_rigid_rotation_and_scale() {
        let base = vec![
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.1, 0.0],
            [0.0, 0.0, 0.1],
            [-0.1, -0.05, 0.02],
        ];
        let angle = 0.25f32;
        let (s, c) = angle.sin_cos();
        let scale = 1.08f32;
        let shift = [0.02f32, -0.01, 0.03];
        let mut acc = Vec::with_capacity(base.len());
        let mut w = vec![1.0f32; base.len()];
        for &p in &base {
            let rp = [p[0] * c - p[2] * s, p[1], p[0] * s + p[2] * c];
            let tp = [
                rp[0] * scale + shift[0],
                rp[1] * scale + shift[1],
                rp[2] * scale + shift[2],
            ];
            acc.push(sub(tp, p));
        }
        let share = vec![1.0f32; base.len()];
        let expected = acc.clone();
        let whole = keep_whole(&base, &mut acc, &mut w, &share, true).unwrap();
        for (got, exp) in whole.iter().zip(&expected) {
            for k in 0..3 {
                assert!(
                    (got[k] - exp[k]).abs() < 1e-4,
                    "similarity mismatch: got {got:?}, exp {exp:?}"
                );
            }
        }
    }

    #[test]
    fn silhouette_iou_identity_and_perturbation() {
        let a = FitMesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [0.2, 0.0, 0.0],
                [0.2, 0.4, 0.0],
                [0.0, 0.4, 0.0],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
        };
        let same = silhouette_iou(&a, &a, 0.005);
        assert!((same.mean - 1.0).abs() < 1e-5, "self IoU {}", same.mean);
        let mut b = a.clone();
        for v in &mut b.positions {
            v[0] *= 1.1;
        }
        let diff = silhouette_iou(&a, &b, 0.005);
        assert!(diff.mean < 0.99 && diff.mean > 0.7, "perturbed IoU {}", diff.mean);
    }

    /// Verifies that `keep_head: true` keeps skull/face vertices on an exact
    /// similarity transform (preserving face shape), improves 7-view silhouette
    /// IoU over the unwrapped mesh, and leaves 40x crotch stiffness intact.
    #[test]
    #[ignore = "runs a full wrap; run in release"]
    fn keep_head_preserves_face_shape_and_improves_iou() {
        assert_eq!(LEGS_STIFF, 40.0);
        let r = PersonRecipe::woman(3, 1.68, 62.0);
        let target_person = Person::sculpted(&r, None, &|skin: &mut [[f32; 3]], _| {
            for v in skin.iter_mut() {
                // Broad torso offset (should wrap) + nose/cheek bump (must NOT
                // leak into kept head when keep_head is true).
                let (dx, dy) = (v[0] / 0.09, (v[1] - 1.02) / 0.09);
                let torso_bump = (-(dx * dx + dy * dy)).exp();
                if v[2] > 0.0 {
                    v[2] += 0.022 * torso_bump;
                }
                if v[1] > 1.48 && v[2] > 0.04 {
                    v[2] += 0.018;
                }
            }
        })
        .unwrap();
        let base_person = Person::new(&r).unwrap();
        let pose = PoseSpec::rest();
        let base_pos = base_person.pose(&pose).unwrap();
        let target_pos = target_person.pose(&pose).unwrap();
        let tris = base_person.triangles().to_vec();
        let model = FitMesh {
            positions: target_pos.clone(),
            triangles: tris.clone(),
        };
        let prof = crate::body_fit::Profile::measure(&model.positions, &model.triangles);
        let f = BodyFit {
            preset: crate::body_fit::BodyPreset {
                name: "head-keep-test".into(),
                sex: 0.0,
                height_m: 1.68,
                mass_kg: 62.0,
                body_fat: 0.28,
                scan: None,
                shape: crate::body_shape::BodyShape::SCAN,
                head_size: 1.0,
                sculpt: 1.0,
                measured: 1.0,
                wrap: None,
            },
            alignment: crate::body_fit::Alignment {
                up: "+Y".into(),
                facing: "+Z".into(),
                units_per_metre: 1.0,
                facing_from_feet: true,
            },
            source: model.clone(),
            source_profile: prof.clone(),
            fitted_profile: prof,
            fitted: FitMesh {
                positions: base_pos,
                triangles: tris.clone(),
            },
            rms_cm: 0.0,
            start_rms_cm: 0.0,
            gaps: Vec::new(),
            at_limit: Vec::new(),
            builds: 1,
            pose,
            shift: [0.0; 3],
        };
        let w = wrap_person(
            &f,
            &base_person,
            &WrapOptions {
                keep_head: true,
                ..WrapOptions::default()
            },
        )
        .unwrap();
        let iou_before = silhouette_iou(&w.unwrapped, &model, 0.004);
        let iou_after = silhouette_iou(&w.wrapped, &model, 0.004);
        assert!(
            iou_after.mean > iou_before.mean,
            "silhouette IoU did not improve: {:.5} -> {:.5}",
            iou_before.mean,
            iou_after.mean
        );
        // Check pairwise edge-length preservation on core skull/mandible vertices.
        let skull = weight_on(&base_person, |n| {
            n.starts_with("skull") || n.starts_with("mandible")
        });
        let core: Vec<bool> = skull.iter().map(|&s| s >= 0.90).collect();
        let mut lo = f32::MAX;
        let mut hi = 0.0f32;
        let mut edges = 0usize;
        for t in &tris {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let (a, b) = (a as usize, b as usize);
                if !core[a] || !core[b] {
                    continue;
                }
                let d0 = dot(
                    sub(w.unwrapped.positions[a], w.unwrapped.positions[b]),
                    sub(w.unwrapped.positions[a], w.unwrapped.positions[b]),
                )
                .sqrt();
                if d0 < 2e-3 {
                    continue;
                }
                let d1 = dot(
                    sub(w.wrapped.positions[a], w.wrapped.positions[b]),
                    sub(w.wrapped.positions[a], w.wrapped.positions[b]),
                )
                .sqrt();
                let ratio = d1 / d0;
                lo = lo.min(ratio);
                hi = hi.max(ratio);
                edges += 1;
            }
        }
        assert!(edges > 500, "too few head edges checked: {edges}");
        let spread = hi / lo;
        assert!(
            spread < 1.005,
            "kept head face/skull edges deformed: spread={spread:.5} (lo={lo:.5}, hi={hi:.5})"
        );
        assert!(w.held_smooth > 0, "crotch region was not held smooth");
    }
}
