// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Skin that slides over the body instead of being glued to it.
//!
//! The posed body surface (bones, muscle and fat already in place) is a track
//! the skin rests on. Every skin vertex is a point that may wander over that
//! track: stretched edges pull it, a soft tie to its own spot holds it back,
//! and it can go no further than the skin there is loose. So a bent elbow draws
//! skin from the whole arm, a kneecap glides under the skin, and skin that has
//! nowhere to go is left squeezed, which [`crate::wrinkle`] turns into folds.

type V3 = [f32; 3];

pub(crate) fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub(crate) fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub(crate) fn mul(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub(crate) fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub(crate) fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub(crate) fn len(a: V3) -> f32 {
    dot(a, a).sqrt()
}
pub(crate) fn unit(a: V3) -> V3 {
    let l = len(a);
    if l > 1e-12 { mul(a, 1.0 / l) } else { [0.0; 3] }
}

const NONE: u32 = u32::MAX;

/// A skin mesh at rest and how loose it is. Build once per person.
#[derive(Clone, Debug)]
pub struct SkinMesh {
    pub rest: Vec<V3>,
    pub triangles: Vec<[u32; 3]>,
    /// How far each vertex may slide, metres (0 = glued down).
    pub slack: Vec<f32>,
    /// Two edges of every triangle at the size where its skin is at ease,
    /// laid in the rest triangle's plane.
    shape: Vec<[V3; 2]>,
    /// Triangle across each edge (edge k runs from corner k to k + 1).
    across: Vec<[u32; 3]>,
    /// One triangle of every vertex.
    home: Vec<u32>,
    /// Neighbours of vertex `i`: `near[start[i]..start[i + 1]]`.
    start: Vec<u32>,
    near: Vec<(u32, f32)>,
}

impl SkinMesh {
    /// A mesh in its rest pose with the looseness of each vertex.
    ///
    /// # Panics
    /// If `slack` does not have one number per vertex, or a triangle names a
    /// vertex that is not there.
    #[must_use]
    pub fn new(rest: Vec<V3>, triangles: Vec<[u32; 3]>, slack: Vec<f32>) -> Self {
        assert_eq!(rest.len(), slack.len(), "one slack per vertex");
        let mut edge = std::collections::HashMap::new();
        for (t, tri) in triangles.iter().enumerate() {
            for k in 0..3 {
                edge.insert((tri[k], tri[(k + 1) % 3]), t as u32);
            }
        }
        let across = triangles
            .iter()
            .map(|t| [0, 1, 2].map(|k| edge.get(&(t[(k + 1) % 3], t[k])).copied().unwrap_or(NONE)))
            .collect();
        let mut home = vec![NONE; rest.len()];
        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); rest.len()];
        for (t, tri) in triangles.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                home[a as usize] = t as u32;
                for (x, y) in [(a, b), (b, a)] {
                    if !lists[x as usize].contains(&y) {
                        lists[x as usize].push(y);
                    }
                }
            }
        }
        let mut start = vec![0];
        let mut near = Vec::new();
        for (i, l) in lists.iter().enumerate() {
            near.extend(l.iter().map(|&j| (j, len(sub(rest[i], rest[j as usize])).max(1e-6))));
            start.push(near.len() as u32);
        }
        let shape = triangles
            .iter()
            .map(|t| {
                let r = t.map(|v| rest[v as usize]);
                [sub(r[1], r[0]), sub(r[2], r[0])]
            })
            .collect();
        Self {
            rest,
            triangles,
            slack,
            shape,
            across,
            home,
            start,
            near,
        }
    }

    /// Tells the skin which poses it feels at ease in. The rest pose is often
    /// a T-pose, which stretches the armpits; skin fits the middle of what a
    /// body does all day, so its natural size is the mean over these poses.
    pub fn relax(&mut self, poses: &[&[V3]]) {
        if poses.is_empty() {
            return;
        }
        let mean = |a: u32, b: u32| {
            poses.iter().map(|p| len(sub(p[a as usize], p[b as usize]))).sum::<f32>() / poses.len() as f32
        };
        for i in 0..self.rest.len() {
            for k in self.start[i] as usize..self.start[i + 1] as usize {
                self.near[k].1 = mean(i as u32, self.near[k].0).max(1e-6);
            }
        }
        for (t, shape) in self.triangles.iter().zip(&mut self.shape) {
            let (a, b, c) = (mean(t[0], t[1]), mean(t[0], t[2]), mean(t[1], t[2]));
            let normal = unit(cross(shape[0], shape[1]));
            let x = unit(shape[0]);
            let y = cross(normal, x);
            let along = ((a * a + b * b - c * c) / (2.0 * a.max(1e-9))).clamp(-b, b);
            let up = (b * b - along * along).max(1e-12).sqrt();
            *shape = [mul(x, a), add(mul(x, along), mul(y, up))];
        }
    }

    /// Neighbours of a vertex with the distance they are at ease at.
    pub fn neighbours(&self, i: usize) -> &[(u32, f32)] {
        &self.near[self.start[i] as usize..self.start[i + 1] as usize]
    }

    /// Blends `values` with their neighbours `rounds` times.
    pub fn soften(&self, values: &mut Vec<f32>, rounds: usize) {
        for _ in 0..rounds {
            *values = (0..values.len())
                .map(|i| {
                    let n = self.neighbours(i);
                    let sum: f32 = n.iter().map(|&(j, _)| values[j as usize]).sum();
                    if n.is_empty() {
                        values[i]
                    } else {
                        0.5 * values[i] + 0.5 * sum / n.len() as f32
                    }
                })
                .collect();
        }
    }
}

/// How the skin pulls. The defaults suit adult skin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlideTuning {
    /// Overall sliding: 0 glued, 1 real, more is looser than life.
    pub slide: f32,
    /// Skin is a little too small for the body, so it is under tension at
    /// rest: 0.05 = 5 percent.
    pub tension: f32,
    /// Pull towards the glued place, against a neighbour's pull of 1.
    pub tie: f32,
    /// Resistance to being squeezed, against 1 for being stretched. Skin
    /// buckles, so this is small.
    pub squeeze: f32,
    /// Passes per frame. Each frame starts from the last one, so few are
    /// needed; after a [`SkinSlide::reset`] the first frame takes ten times as
    /// many.
    pub passes: u32,
}

impl Default for SlideTuning {
    fn default() -> Self {
        Self {
            slide: 1.0,
            tension: 0.05,
            tie: 0.015,
            squeeze: 0.18,
            passes: 6,
        }
    }
}

/// The skin's place on a moving body, kept from frame to frame.
#[derive(Clone, Debug)]
pub struct SkinSlide {
    pub tuning: SlideTuning,
    /// Triangle each skin vertex rests on, and where in it.
    tri: Vec<u32>,
    bary: Vec<V3>,
    pos: Vec<V3>,
    next: Vec<V3>,
    fresh: bool,
}

/// Skin measured against its rest shape, per vertex.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strain {
    /// Largest stretch: 1 unchanged, 1.2 a fifth longer.
    pub most: f32,
    /// Smallest stretch: 0.8 squeezed by a fifth.
    pub least: f32,
    /// Direction of the squeeze in the rest pose (unit).
    pub across: V3,
}

impl Default for Strain {
    fn default() -> Self {
        Self {
            most: 1.0,
            least: 1.0,
            across: [0.0; 3],
        }
    }
}

impl SkinSlide {
    /// Skin in its rest place.
    #[must_use]
    pub fn new(mesh: &SkinMesh, tuning: SlideTuning) -> Self {
        let mut s = Self {
            tuning,
            tri: mesh.home.clone(),
            bary: vec![[0.0; 3]; mesh.rest.len()],
            pos: mesh.rest.clone(),
            next: mesh.rest.clone(),
            fresh: true,
        };
        s.reset(mesh);
        s
    }

    /// Puts every vertex back on its own spot (after a cut or a teleport).
    pub fn reset(&mut self, mesh: &SkinMesh) {
        self.fresh = true;
        for i in 0..mesh.rest.len() {
            let t = mesh.home[i];
            self.tri[i] = t;
            if t != NONE {
                let c = mesh.triangles[t as usize];
                self.bary[i] = [0, 1, 2].map(|k| f32::from(u8::from(c[k] == i as u32)));
            }
        }
    }

    /// Slides the skin over the posed `body` (same vertex order as the mesh)
    /// and returns where every skin vertex is now.
    pub fn solve(&mut self, mesh: &SkinMesh, body: &[V3]) -> &[V3] {
        let t = self.tuning;
        let n = mesh.rest.len();
        for i in 0..n {
            self.pos[i] = self.on_body(mesh, body, i);
        }
        let shrink = 1.0 - t.tension;
        let passes = if std::mem::take(&mut self.fresh) { 10 * t.passes } else { t.passes };
        for _ in 0..passes {
            for (i, &under) in body.iter().enumerate().take(n) {
                let slack = mesh.slack[i] * t.slide;
                if slack < 1e-5 {
                    self.next[i] = under;
                    continue;
                }
                let p = self.pos[i];
                let (mut pull, mut weight) = ([0.0; 3], 0.0);
                for &(j, rest) in mesh.neighbours(i) {
                    let d = sub(self.pos[j as usize], p);
                    let l = len(d).max(1e-9);
                    let want = rest * shrink;
                    let e = l / want - 1.0;
                    // Skin stiffens steeply once it is taut.
                    // Squeezed, it gives until folds pack against each other.
                    let packed = (-e - 0.2).max(0.0);
                    let k = if e > 0.0 { 1.0 + 6.0 * e } else { t.squeeze + 12.0 * packed * packed };
                    pull = add(pull, mul(d, k * (1.0 - want / l)));
                    weight += k;
                }
                let home = sub(under, p);
                let far = len(home) / slack;
                let tie = t.tie * weight * (1.0 + 12.0 * far * far * far);
                pull = add(pull, mul(home, tie));
                self.next[i] = add(p, mul(pull, 0.85 / (weight + tie)));
            }
            for i in 0..n {
                self.walk(mesh, body, i);
            }
        }
        &self.pos
    }

    fn on_body(&self, mesh: &SkinMesh, body: &[V3], i: usize) -> V3 {
        if self.tri[i] == NONE {
            return body[i];
        }
        let c = mesh.triangles[self.tri[i] as usize];
        let b = self.bary[i];
        let mut p = [0.0; 3];
        for k in 0..3 {
            p = add(p, mul(body[c[k] as usize], b[k]));
        }
        p
    }

    /// Moves vertex `i` over the body's triangles towards `next[i]`.
    fn walk(&mut self, mesh: &SkinMesh, body: &[V3], i: usize) {
        if self.tri[i] == NONE {
            self.pos[i] = body[i];
            return;
        }
        let goal = self.next[i];
        let mut t = self.tri[i];
        for hop in 0..6 {
            let c = mesh.triangles[t as usize].map(|v| body[v as usize]);
            let (e1, e2, d) = (sub(c[1], c[0]), sub(c[2], c[0]), sub(goal, c[0]));
            let (a, b, g) = (dot(e1, e1), dot(e1, e2), dot(e2, e2));
            let det = a * g - b * b;
            if det < 1e-18 {
                break;
            }
            let (u, v) = (dot(d, e1), dot(d, e2));
            let w = [
                1.0 - (g * u - b * v + a * v - b * u) / det,
                (g * u - b * v) / det,
                (a * v - b * u) / det,
            ];
            // The corner with the most negative weight: the way out is the
            // edge facing it.
            let k = (0..3).fold(0, |m, k| if w[k] < w[m] { k } else { m });
            let out = mesh.across[t as usize][(k + 1) % 3];
            if w[k] >= 0.0 || out == NONE || hop == 5 {
                let w = w.map(|x| x.max(0.0));
                let sum = w[0] + w[1] + w[2];
                self.tri[i] = t;
                self.bary[i] = w.map(|x| x / sum);
                break;
            }
            t = out;
        }
        self.pos[i] = self.on_body(mesh, body, i);
    }

    /// Where the skin is now.
    #[must_use]
    pub fn positions(&self) -> &[V3] {
        &self.pos
    }

    /// The body vertex values (normals, colours of what lies beneath) under
    /// each skin vertex.
    #[must_use]
    pub fn beneath(&self, mesh: &SkinMesh, values: &[V3]) -> Vec<V3> {
        (0..self.pos.len()).map(|i| self.on_body(mesh, values, i)).collect()
    }
}

/// How `now` stretches and squeezes the mesh against its natural size
/// (see [`SkinMesh::relax`]).
#[must_use]
pub fn strain(mesh: &SkinMesh, now: &[V3]) -> Vec<Strain> {
    // The metric is averaged per vertex as a symmetric tensor in rest space:
    // C = F^T F, xx xy xz yy yz zz, weighted by triangle area.
    let mut sum = vec![([0.0f32; 6], 0.0f32, [0.0f32; 3]); now.len()];
    for (t, &[e1, e2]) in mesh.triangles.iter().zip(&mesh.shape) {
        let p = t.map(|v| now[v as usize]);
        let normal = cross(e1, e2);
        let area = len(normal);
        if area < 1e-14 {
            continue;
        }
        // Dual basis of the rest edges, in the triangle's plane.
        let n = mul(normal, 1.0 / area);
        let d1 = mul(cross(e2, n), 1.0 / area);
        let d2 = mul(cross(n, e1), 1.0 / area);
        let (q1, q2) = (sub(p[1], p[0]), sub(p[2], p[0]));
        let (a, b, c) = (dot(q1, q1), dot(q1, q2), dot(q2, q2));
        let mut m = [0.0; 6];
        for (o, (i, j)) in m.iter_mut().zip([(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]) {
            // The last term fills in the direction off the skin, so facets that
            // meet at an angle still average to "unchanged".
            *o = a * d1[i] * d1[j] + b * (d1[i] * d2[j] + d2[i] * d1[j]) + c * d2[i] * d2[j] + n[i] * n[j];
        }
        for &v in t {
            let s = &mut sum[v as usize];
            for (x, y) in s.0.iter_mut().zip(m) {
                *x += y * area;
            }
            s.1 += area;
            s.2 = add(s.2, normal);
        }
    }
    sum.into_iter()
        .map(|(m, w, n)| {
            if w <= 0.0 {
                return Strain::default();
            }
            let m = m.map(|x| x / w);
            let n = unit(n);
            let u = unit(cross(n, if n[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] }));
            let v = cross(n, u);
            let by = |p: V3| {
                [
                    m[0] * p[0] + m[1] * p[1] + m[2] * p[2],
                    m[1] * p[0] + m[3] * p[1] + m[4] * p[2],
                    m[2] * p[0] + m[4] * p[1] + m[5] * p[2],
                ]
            };
            let (a, b, c) = (dot(u, by(u)), dot(u, by(v)), dot(v, by(v)));
            let (mid, half) = (0.5 * (a + c), (0.25 * (a - c) * (a - c) + b * b).sqrt());
            // Angle of the smaller stretch.
            let turn = 0.5 * (2.0 * b).atan2(a - c) + std::f32::consts::FRAC_PI_2;
            Strain {
                most: (mid + half).max(0.0).sqrt(),
                least: (mid - half).max(0.0).sqrt(),
                across: add(mul(u, turn.cos()), mul(v, turn.sin())),
            }
        })
        .collect()
}
