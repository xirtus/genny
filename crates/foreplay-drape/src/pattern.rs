// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Flat pieces of cloth, and sewing them together.

use bevy_math::{Vec2, Vec3};
use std::collections::HashMap;

/// A flat piece: `x` to the wearer's left, `y` up, metres. The warp runs up.
#[derive(Clone, Debug, Default)]
pub struct Panel {
    /// Round the edge, either way.
    pub outline: Vec<Vec2>,
    /// Is the stretch from this point to the next an open edge? Else it is sewn.
    pub open: Vec<bool>,
}

impl Panel {
    /// Goes on along `points`; what leads away from each is `open` or sewn.
    pub fn go(&mut self, open: bool, points: &[Vec2]) -> &mut Self {
        self.outline.extend(points);
        self.open.resize(self.outline.len(), open);
        self
    }

    /// Closest place on the outline: distance, which stretch, place, metres
    /// along the outline. Only looks at stretches that pass `ok`.
    pub(crate) fn edge(&self, p: Vec2, ok: impl Fn(bool) -> bool) -> (f32, usize, Vec2, f32) {
        let mut best = (f32::INFINITY, 0, p, 0.0);
        let mut run = 0.0;
        for i in 0..self.outline.len() {
            let (a, b) = (self.outline[i], self.outline[(i + 1) % self.outline.len()]);
            let l = a.distance(b);
            if ok(self.open[i]) {
                let t = ((p - a).dot(b - a) / (l * l).max(1e-12)).clamp(0.0, 1.0);
                let q = a.lerp(b, t);
                if p.distance(q) < best.0 {
                    best = (p.distance(q), i, q, run + l * t);
                }
            }
            run += l;
        }
        best
    }

    pub(crate) fn holds(&self, p: Vec2) -> bool {
        let n = self.outline.len();
        (0..n).filter(|i| { let (a, b) = (self.outline[*i], self.outline[(i + 1) % n]); (a.y > p.y) != (b.y > p.y) && p.x < a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x) }).count() % 2 == 1
    }

    /// Triangles about `edge` wide: places, on a seam?, triangles.
    pub(crate) fn cut(&self, edge: f32) -> (HashMap<[i32; 2], (Vec2, bool)>, Vec<[[i32; 2]; 3]>) {
        let up = edge * 0.75f32.sqrt();
        let spot = |[i, j]: [i32; 2]| Vec2::new((i as f32 + 0.5 * (j & 1) as f32) * edge, j as f32 * up);
        let (lo, hi) = self.outline.iter().fold((Vec2::MAX, Vec2::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
        let ends = [lo.x / edge - 2.0, hi.x / edge + 2.0, lo.y / up - 2.0, hi.y / up + 2.0].map(|v| v.floor() as i32);
        let mut at: HashMap<[i32; 2], (Vec2, bool)> = HashMap::new();
        // corners first
        let n = self.outline.len();
        for i in 0..n {
            let (a, b, c) = (self.outline[(i + n - 1) % n], self.outline[i], self.outline[(i + 1) % n]);
            let turn = (b - a).angle_to(c - b).abs() > 0.6;
            let change = self.open[(i + n - 1) % n] != self.open[i];
            if turn || change {
                let j = (b.y / up).round() as i32;
                let near = (j - 1..=j + 1)
                    .flat_map(|j| { let i = (b.x / edge - 0.5 * (j & 1) as f32).round() as i32; [[i - 1, j], [i, j], [i + 1, j]] })
                    .filter(|k| !at.contains_key(k))
                    .min_by(|p, q| spot(*p).distance(b).total_cmp(&spot(*q).distance(b)));
                if let Some(k) = near {
                    at.insert(k, (b, change || !self.open[i]));
                }
            }
        }
        let mut inside = HashMap::new();
        for j in ends[2]..=ends[3] {
            for i in ends[0]..=ends[1] {
                let k = [i, j];
                if at.contains_key(&k) {
                    inside.insert(k, true);
                    continue;
                }
                let p = spot(k);
                let (d, e, q, _) = self.edge(p, |_| true);
                if d < 0.5 * edge {
                    at.insert(k, (q, !self.open[e]));
                    inside.insert(k, true);
                } else {
                    inside.insert(k, self.holds(p));
                    at.insert(k, (p, false));
                }
            }
        }
        let mut tris = Vec::new();
        for j in ends[2]..ends[3] {
            for i in ends[0]..ends[1] - 1 {
                let o = j & 1;
                for t in [[[i, j], [i + 1, j], [i + o, j + 1]], [[i + 1, j], [i + 1 + o, j + 1], [i + o, j + 1]]] {
                    let p = t.map(|k| at[&k]);
                    let wide = (p[1].0 - p[0].0).perp_dot(p[2].0 - p[0].0);
                    if t.iter().all(|k| inside[k]) && wide > 0.05 * edge * edge && self.holds((p[0].0 + p[1].0 + p[2].0) / 3.0) && !p.iter().all(|p| p.1) {
                        tris.push(t);
                    }
                }
            }
        }
        (at, tris)
    }
}

/// A garment, sewn, puffed up round where the body goes.
#[derive(Clone, Debug, Default)]
pub struct Sewn {
    pub at: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
    /// Where each corner of each triangle lies on its flat piece.
    pub flat: Vec<[Vec2; 3]>,
    /// The same as cut, where a full skirt is spread out like a fan; empty when it is no different.
    pub rest: Vec<[Vec2; 3]>,
    /// The triangle is of the back.
    pub back: Vec<bool>,
    /// Per point: metres to the nearest open edge and along it, metres to the
    /// nearest seam and along it.
    pub edge: Vec<[f32; 4]>,
    /// Elastic: per triangle which way it is drawn together, and to what share
    /// of its length (1 = not at all). Empty when nothing is.
    pub snug: Vec<(Vec2, f32)>,
    /// A sleeve: tip of the shoulder, the armpit, and the way of the arm, all on
    /// the left. Cloth beyond the line between the first two has its warp along the arm.
    pub arm: Option<[Vec2; 3]>,
}

impl Sewn {
    /// Where a spot of the pattern lies on the bolt: a sleeve is cut out along
    /// the arm. Also metres past the armhole (less than 0 on the body).
    #[must_use]
    pub fn bolt(&self, p: Vec2) -> (Vec2, f32) {
        let Some([point, pit, along]) = self.arm else { return (p, -1.0) };
        let side = if p.x < 0.0 { -1.0 } else { 1.0 };
        let q = Vec2::new(p.x * side, p.y);
        let line = (pit - point).normalize_or(Vec2::NEG_Y);
        // the armhole curves in a little, as it is cut
        let t = ((q - point).dot(line) / pit.distance(point)).clamp(0.0, 1.0);
        let past = line.perp().dot(q - point) + 0.055 * (t * (1.0 - t) * 4.0) * (1.0 - 0.45 * t);
        if past < 0.0 {
            return (p, past);
        }
        let r = q - point;
        (Vec2::new(side * along.perp().dot(r) + 0.31 * side, -along.dot(r)), past)
    }

    /// Every triangle cut in four. The surface stays where it is, so what did
    /// not cross before does not cross after. Old points keep their numbers;
    /// also says which new point halves which old edge.
    #[must_use]
    pub fn finer(&self) -> (Self, HashMap<[u32; 2], u32>) {
        let mut s = Self { at: self.at.clone(), edge: self.edge.clone(), arm: self.arm, ..Self::default() };
        s.snug = self.snug.iter().flat_map(|x| [*x; 4]).collect();
        s.rest = self.rest.iter().flat_map(|q| {
            let [x, y, z] = [0, 1, 2].map(|k| (q[k] + q[(k + 1) % 3]) * 0.5);
            [[q[0], x, z], [x, q[1], y], [z, y, q[2]], [x, y, z]]
        }).collect();
        let mut halves = HashMap::new();
        for ((t, q), back) in self.tris.iter().zip(&self.flat).zip(&self.back) {
            let mid = [0, 1, 2].map(|k| {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                *halves.entry([a.min(b), a.max(b)]).or_insert_with(|| {
                    let (i, j) = (a as usize, b as usize);
                    s.at.push((s.at[i] + s.at[j]) * 0.5);
                    let (e, f) = (s.edge[i], s.edge[j]);
                    s.edge.push([0, 1, 2, 3].map(|k| (e[k] + f[k]) * 0.5));
                    s.at.len() as u32 - 1
                })
            });
            let half = [0, 1, 2].map(|k| (q[k] + q[(k + 1) % 3]) * 0.5);
            for (t, q) in [
                ([t[0], mid[0], mid[2]], [q[0], half[0], half[2]]),
                ([mid[0], t[1], mid[1]], [half[0], q[1], half[1]]),
                ([mid[2], mid[1], t[2]], [half[2], half[1], q[2]]),
                (mid, half),
            ] {
                s.tris.push(t);
                s.flat.push(q);
                s.back.push(*back);
            }
        }
        (s, halves)
    }
}

/// Sews `front` to `back` wherever both have the same sewn edge. `middle` says
/// how far forward the middle of the body is at a place on the pattern; `deep`
/// is how deep the puffed garment is next to how wide.
#[must_use]
pub fn sew(front: &Panel, back: &Panel, edge: f32, deep: f32, middle: &dyn Fn(Vec2) -> f32) -> Sewn {
    sew_all(std::slice::from_ref(front), back, edge, deep, middle)
}

/// The same with a front of several pieces, as of a jacket worn open.
#[must_use]
pub fn sew_all(fronts: &[Panel], back: &Panel, edge: f32, deep: f32, middle: &dyn Fn(Vec2) -> f32) -> Sewn {
    let mut s = Sewn::default();
    let mut joined: HashMap<[i32; 2], (u32, Vec2)> = HashMap::new();
    for (panel, behind) in fronts.iter().map(|f| (f, false)).chain([(back, true)]) {
        let (at, tris) = panel.cut(edge);
        let mut own: HashMap<[i32; 2], u32> = HashMap::new();
        let mut seam = Vec::new();
        let first = s.at.len();
        for t in &tris {
            let ids = t.map(|k| {
                *own.entry(k).or_insert_with(|| {
                    let (p, sewn) = at[&k];
                    if behind && sewn && let Some((i, q)) = joined.get(&k) && q.distance(p) < 1e-5 {
                        return *i;
                    }
                    let i = s.at.len() as u32;
                    s.at.push(p.extend(0.0));
                    let (o, w) = (panel.edge(p, |o| o), panel.edge(p, |o| !o));
                    s.edge.push([o.0, o.3, w.0, w.3]);
                    seam.push(sewn);
                    if sewn && !behind {
                        joined.insert(k, (i, p));
                    }
                    i
                })
            });
            let uv = t.map(|k| at[&k].0);
            // faces look out of the garment
            s.tris.push(if behind { [ids[0], ids[2], ids[1]] } else { ids });
            s.flat.push(if behind { [uv[0], uv[2], uv[1]] } else { uv });
            s.back.push(behind);
        }
        // A bag of cloth is round where it is widest: height² solves a soap film.
        let own: Vec<(u32, bool)> = (first..s.at.len()).map(|i| (i as u32, seam[i - first])).collect();
        let mut near: Vec<Vec<u32>> = vec![Vec::new(); s.at.len()];
        for t in &s.tris[s.tris.len() - tris.len()..] {
            for k in 0..3 {
                near[t[k] as usize].extend([t[(k + 1) % 3], t[(k + 2) % 3]]);
            }
        }
        let mut film = vec![0.0f32; s.at.len()];
        for _ in 0..(3.0 / edge) as usize {
            for (i, _) in own.iter().filter(|o| !o.1) {
                let n = &near[*i as usize];
                let mean = n.iter().map(|j| film[*j as usize]).sum::<f32>() / n.len().max(1) as f32;
                let was = film[*i as usize];
                film[*i as usize] = was + 1.8 * (mean + edge * edge * 0.25 - was);
            }
        }
        for (i, _) in &own {
            let z = (2.0 * film[*i as usize].max(0.0)).sqrt() * deep;
            s.at[*i as usize].z = if behind { -z } else { z };
        }
    }
    for p in &mut s.at {
        p.z += middle(p.truncate());
    }
    s
}
