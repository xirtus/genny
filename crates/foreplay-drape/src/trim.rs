// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What is sewn on once the cloth hangs: collars, lapels, hoods, pockets,
//! plackets, buttons, zips, bands and straps. Each piece is laid on the worn
//! cloth, so it goes along with every fold.

use crate::pattern::{Panel, Sewn};
use bevy_math::{Vec2, Vec3};
use std::collections::HashMap;

/// What a piece is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stuff {
    /// The cloth of the garment.
    Cloth,
    /// Ribbed knit.
    Rib,
    Button,
    /// Zip: tape either side of teeth; `flat.x` counts from the teeth.
    Zip,
    Strap,
    Metal,
    /// Belt leather.
    Leather,
    /// Silk of a tie.
    Silk,
    /// Heavy cloth with rows of tape sewn across it, to hang pouches from.
    Webbing,
}

/// A piece of trim. Same layout as [`Sewn`].
#[derive(Clone, Debug)]
pub struct Piece {
    pub at: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
    pub flat: Vec<[Vec2; 3]>,
    /// Metres to the border of the piece, per point.
    pub edge: Vec<f32>,
    pub stuff: Stuff,
}

impl Piece {
    /// Takes out the triangles whose points are all `hidden`.
    pub fn leave_out(&mut self, hidden: &[bool]) {
        let keep: Vec<bool> = self.tris.iter().map(|t| !t.iter().all(|i| hidden[*i as usize])).collect();
        let mut k = keep.iter();
        self.tris.retain(|_| *k.next().unwrap_or(&true));
        let mut k = keep.iter();
        self.flat.retain(|_| *k.next().unwrap_or(&true));
    }
}

/// Worn cloth to lay things on.
pub struct Lay<'a> {
    at: &'a [Vec3],
    sewn: &'a Sewn,
    out: Vec<Vec3>,
    cells: HashMap<(i32, i32, bool), Vec<u32>>,
    space: HashMap<[i32; 3], Vec<u32>>,
}

const CELL: f32 = 0.02;
const ROOM: f32 = 0.03;

/// Smooth normals.
#[must_use]
pub fn normals(at: &[Vec3], tris: &[[u32; 3]]) -> Vec<Vec3> {
    let mut n = vec![Vec3::ZERO; at.len()];
    for t in tris {
        let p = t.map(|i| at[i as usize]);
        let f = (p[1] - p[0]).cross(p[2] - p[0]);
        t.iter().for_each(|i| n[*i as usize] += f);
    }
    n.into_iter().map(|v| v.normalize_or(Vec3::Y)).collect()
}

impl<'a> Lay<'a> {
    /// `at` are the points of `sewn` as worn.
    #[must_use]
    pub fn new(at: &'a [Vec3], sewn: &'a Sewn) -> Self {
        let mut cells: HashMap<(i32, i32, bool), Vec<u32>> = HashMap::new();
        for (t, q) in sewn.flat.iter().enumerate() {
            let (lo, hi) = (q[0].min(q[1]).min(q[2]) / CELL, q[0].max(q[1]).max(q[2]) / CELL);
            for x in lo.x.floor() as i32..=hi.x.floor() as i32 {
                for y in lo.y.floor() as i32..=hi.y.floor() as i32 {
                    cells.entry((x, y, sewn.back[t])).or_default().push(t as u32);
                }
            }
        }
        let mut space: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
        for (i, p) in at.iter().enumerate() {
            space.entry((*p / ROOM).floor().to_array().map(|v| v as i32)).or_default().push(i as u32);
        }
        Self { at, sewn, out: normals(at, &sewn.tris), cells, space }
    }

    /// Place and outward normal at `p` of the pattern; beside it, the nearest.
    #[must_use]
    pub fn spot(&self, p: Vec2, back: bool) -> Option<(Vec3, Vec3)> {
        let c = (p / CELL).floor();
        let mut best: Option<(f32, usize, Vec3)> = None;
        for r in 0..7i32 {
            for x in -r..=r {
                for y in -r..=r {
                    if x.abs().max(y.abs()) != r {
                        continue;
                    }
                    for t in self.cells.get(&(c.x as i32 + x, c.y as i32 + y, back)).into_iter().flatten() {
                        let q = self.sewn.flat[*t as usize];
                        let area = (q[1] - q[0]).perp_dot(q[2] - q[0]);
                        let b = Vec3::new((q[1] - p).perp_dot(q[2] - p), (q[2] - p).perp_dot(q[0] - p), (q[0] - p).perp_dot(q[1] - p)) / area;
                        let miss = -b.min_element();
                        if best.is_none_or(|o| miss < o.0) {
                            best = Some((miss, *t as usize, b));
                        }
                    }
                }
            }
            if best.is_some_and(|b| b.0 < 1e-3 || r > 0) {
                break;
            }
        }
        let (_, t, b) = best?;
        let b = b.max(Vec3::ZERO);
        let b = b / b.element_sum();
        let ids = self.sewn.tris[t];
        let mix = |v: &[Vec3]| (0..3).map(|k| v[ids[k] as usize] * b[k]).sum::<Vec3>();
        Some((mix(self.at), mix(&self.out).normalize_or(Vec3::Z)))
    }

    /// How far the nearest point of the cloth is, if one is near, and how far `p` stands out over it.
    #[must_use]
    pub fn near(&self, p: Vec3) -> Option<(f32, f32)> {
        let c = (p / ROOM).floor().to_array().map(|v| v as i32);
        let mut best: Option<(f32, u32)> = None;
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    for i in self.space.get(&[c[0] + x, c[1] + y, c[2] + z]).into_iter().flatten() {
                        let d = self.at[*i as usize].distance_squared(p);
                        if best.is_none_or(|b| d < b.0) {
                            best = Some((d, *i));
                        }
                    }
                }
            }
        }
        best.map(|(d, i)| (d.sqrt(), (p - self.at[i as usize]).dot(self.out[i as usize])))
    }

    /// `p` put down on the cloth, `off` over it.
    #[must_use]
    pub fn drape(&self, p: Vec3, off: f32) -> Vec3 {
        let c = (p / ROOM).floor().to_array().map(|v| v as i32);
        let mut near: Vec<(f32, u32)> = Vec::new();
        for r in 1..4i32 {
            near.clear();
            for x in -r..=r {
                for y in -r..=r {
                    for z in -r..=r {
                        near.extend(self.space.get(&[c[0] + x, c[1] + y, c[2] + z]).into_iter().flatten().map(|i| (self.at[*i as usize].distance_squared(p), *i)));
                    }
                }
            }
            if near.len() > 5 {
                break;
            }
        }
        if near.is_empty() {
            return p;
        }
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        let near = &near[..near.len().min(6)];
        // a plane through the few points nearest
        let (mut o, mut n, mut all) = (Vec3::ZERO, Vec3::ZERO, 0.0);
        for (d, i) in near {
            let w = 1.0 / (d + 1e-5);
            o += self.at[*i as usize] * w;
            n += self.out[*i as usize] * w;
            all += w;
        }
        let (o, n) = (o / all, n.normalize_or(Vec3::Z));
        p + n * ((o - p).dot(n) + off)
    }

    /// Cloth cut to `outline` (on the pattern) and sewn on, `thick` over what is
    /// under it and `lift` over that in its middle.
    #[must_use]
    pub fn patch(&self, outline: &[Vec2], back: bool, thick: f32, lift: f32, step: f32, stuff: Stuff) -> Option<Piece> {
        let panel = Panel { outline: outline.to_vec(), open: vec![true; outline.len()] };
        let (spots, tris) = panel.cut(step);
        let mut ids: HashMap<[i32; 2], u32> = HashMap::new();
        let mut o = Piece { at: Vec::new(), tris: Vec::new(), flat: Vec::new(), edge: Vec::new(), stuff };
        for t in &tris {
            let mut n = [0; 3];
            for k in 0..3 {
                n[k] = if let Some(i) = ids.get(&t[k]) { *i } else {
                    let p = spots[&t[k]].0;
                    let (at, out) = self.spot(p, back)?;
                    let e = panel.edge(p, |_| true).0;
                    let up = (1.0 - (1.0 - (e / (thick * 2.0)).min(1.0)).powi(2)).max(0.0).sqrt();
                    let puff = (e / 0.03).min(1.0);
                    o.at.push(at + out * (thick * (0.25 + 0.75 * up) + lift * puff * (2.0 - puff)));
                    o.edge.push(e);
                    ids.insert(t[k], o.at.len() as u32 - 1);
                    o.at.len() as u32 - 1
                };
            }
            let q = t.map(|k| spots[&k].0);
            o.tris.push(if back { [n[0], n[2], n[1]] } else { n });
            o.flat.push(if back { [q[0], q[2], q[1]] } else { q });
        }
        (!o.tris.is_empty()).then_some(o)
    }

    /// A button: a dished disc with a rim, standing on its thread.
    #[must_use]
    pub fn button(&self, p: Vec2, back: bool, r: f32, off: f32, stuff: Stuff) -> Option<Piece> {
        let (at, n) = self.spot(p, back)?;
        let a = n.any_orthonormal_vector();
        let b = n.cross(a);
        let rings = [(0.0f32, 0.55f32), (0.35, 0.55), (0.66, 0.60), (0.80, 0.95), (0.92, 1.0), (1.0, 0.72), (0.98, 0.25), (0.80, 0.0)];
        let (high, m) = (r * 0.42, 28);
        let mut o = Piece { at: Vec::new(), tris: Vec::new(), flat: Vec::new(), edge: Vec::new(), stuff };
        let mut flat = Vec::new();
        for (x, y) in rings {
            for k in 0..m {
                let (s, c) = (k as f32 / m as f32 * std::f32::consts::TAU).sin_cos();
                o.at.push(at + n * (off + high * y) + (a * c + b * s) * (r * x));
                o.edge.push(r * (1.0 - x));
                flat.push(Vec2::new(c, s) * (r * x));
            }
        }
        for i in 0..rings.len() - 1 {
            for k in 0..m {
                let q = |i: usize, k: usize| (i * m + k % m) as u32;
                for t in [[q(i, k), q(i + 1, k), q(i + 1, k + 1)], [q(i, k), q(i + 1, k + 1), q(i, k + 1)]] {
                    o.tris.push(t);
                    o.flat.push(t.map(|j| flat[j as usize]));
                }
            }
        }
        Some(o)
    }

    /// The edge of the neck as worn, from the front on the right round the back to
    /// the front on the left: place, along, over the cloth away from the neck, out of it.
    #[must_use]
    pub fn neckline(&self) -> Vec<[Vec3; 4]> {
        let mut next: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut sides: HashMap<[u32; 2], (u32, u32, u32)> = HashMap::new();
        let mut place: HashMap<u32, Vec2> = HashMap::new();
        for (t, q) in self.sewn.tris.iter().zip(&self.sewn.flat) {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                sides.entry([a.min(b), a.max(b)]).or_insert((a, b, 0)).2 += 1;
                place.insert(a, q[k]);
            }
        }
        sides.values().filter(|s| s.2 == 1).for_each(|(a, b, _)| next.entry(*a).or_default().push(*b));
        // loops
        let mut loops: Vec<Vec<u32>> = Vec::new();
        let mut starts: Vec<u32> = next.keys().copied().collect();
        starts.sort_unstable();
        for s in starts {
            let mut at = s;
            let mut l = Vec::new();
            while let Some(n) = next.get_mut(&at).and_then(Vec::pop) {
                l.push(at);
                at = n;
            }
            if l.len() > 8 {
                loops.push(l);
            }
        }
        let high = |l: &[u32]| l.iter().map(|i| place[i].y).sum::<f32>() / l.len() as f32;
        let both = |l: &&Vec<u32>| l.iter().any(|i| place[i].x > 0.03) && l.iter().any(|i| place[i].x < -0.03);
        let Some(mut l) = loops.iter().filter(both).max_by(|a, b| high(a).total_cmp(&high(b))).cloned() else { return Vec::new() };
        let front = |i: u32| self.at[i as usize].z;
        let low = l.iter().map(|i| place[i].y).fold(f32::MAX, f32::min);
        let top = l.iter().map(|i| place[i].y).fold(f32::MIN, f32::max);
        if top - low > 0.35 {
            // it goes down an open front as well: keep what lies between the two corners up there
            let bend = |k: usize| {
                let n = l.len();
                let p = |j: usize| place[&l[j % n]];
                let (a, b) = (p(k + n - 3) - p(k), p(k + 3) - p(k));
                a.normalize_or_zero().dot(b.normalize_or_zero())
            };
            let corner = |side: f32| (0..l.len()).filter(|k| { let p = place[&l[*k]]; p.x * side > 0.0 && p.x.abs() < 0.05 && p.y > low + 0.2 && front(l[*k]) > 0.0 }).max_by(|a, b| bend(*a).total_cmp(&bend(*b)));
            if let (Some(a), Some(b)) = (corner(-1.0), corner(1.0)) {
                let arc = |a: usize, b: usize| -> Vec<u32> { (0..=(b + l.len() - a) % l.len()).map(|k| l[(a + k) % l.len()]).collect() };
                let (p, q) = (arc(a, b), arc(b, a));
                l = if high(&p) > high(&q) { p } else { q };
            }
        } else {
            // cut the ring open at the front
            let k = (0..l.len()).max_by(|a, b| { let f = |k: usize| front(l[k]) - 3.0 * place[&l[k]].x.abs(); f(*a).total_cmp(&f(*b)) }).unwrap_or(0);
            l.rotate_left(k);
            l.push(l[0]);
        }
        if place[&l[l.len() / 5]].x > 0.0 {
            l.reverse();
        }
        // even and smooth
        let ring = l[0] == l[l.len() - 1];
        let mut p: Vec<Vec3> = l.iter().map(|i| self.at[*i as usize]).collect();
        let mut n: Vec<Vec3> = l.iter().map(|i| self.out[*i as usize]).collect();
        for _ in 0..6 {
            let (q, m) = (p.clone(), n.clone());
            let k = p.len();
            for i in 1..k - 1 {
                p[i] = q[i] * 0.5 + (q[i - 1] + q[i + 1]) * 0.25;
                n[i] = m[i] * 0.5 + (m[i - 1] + m[i + 1]) * 0.25;
            }
            if ring {
                p[0] = q[0] * 0.5 + (q[1] + q[k - 2]) * 0.25;
                n[0] = m[0] * 0.5 + (m[1] + m[k - 2]) * 0.25;
                (p[k - 1], n[k - 1]) = (p[0], n[0]);
            }
        }
        let long: f32 = p.windows(2).map(|w| w[0].distance(w[1])).sum();
        let count = (long / 0.005) as usize + 2;
        let (mut out, mut k, mut run) = (Vec::with_capacity(count), 0, 0.0);
        for i in 0..count {
            let want = long * i as f32 / (count - 1) as f32;
            while k + 2 < p.len() && run + p[k].distance(p[k + 1]) < want {
                run += p[k].distance(p[k + 1]);
                k += 1;
            }
            let f = ((want - run) / p[k].distance(p[k + 1]).max(1e-6)).clamp(0.0, 1.0);
            out.push((p[k].lerp(p[k + 1], f), n[k].lerp(n[k + 1], f).normalize_or(Vec3::Z)));
        }
        let m = out.len();
        let mid = out.iter().map(|o| o.0).sum::<Vec3>() / m as f32;
        (0..m).map(|i| {
            let (a, b) = if ring { ((i + m - 2) % (m - 1), (i + 1) % (m - 1)) } else { (i.saturating_sub(1), (i + 1).min(m - 1)) };
            let along = (out[b].0 - out[a].0).normalize_or(Vec3::X);
            let (at, n) = out[i];
            let away = along.cross(n).normalize_or(Vec3::NEG_Y);
            let away = if away.dot(at - mid) + 0.02 * away.dot(Vec3::NEG_Y) < 0.0 { -away } else { away };
            [at, along, away, n]
        }).collect()
    }

    /// Something that goes round the neck. `shape(s, t)` with `s` 0..1 round the
    /// neck and `t` 0..1 across the piece says: how far up off the neckline, how far out over
    /// the cloth, how far off the cloth, and how far on along the neck.
    fn round(&self, rows: usize, stuff: Stuff, wide: f32, rise: f32, shape: impl Fn(f32, f32) -> [f32; 4]) -> Option<Piece> {
        let ring = self.neckline();
        if ring.len() < 8 {
            return None;
        }
        let m = ring.len();
        let mid = ring.iter().map(|r| r[0]).sum::<Vec3>() / m as f32;
        let mut o = Piece { at: Vec::new(), tris: Vec::new(), flat: Vec::new(), edge: Vec::new(), stuff };
        let mut uv = Vec::new();
        let mut run = 0.0;
        for (i, [at, along, away, n]) in ring.iter().enumerate() {
            if i > 0 {
                run += at.distance(ring[i - 1][0]);
            }
            let s = i as f32 / (m - 1) as f32;
            // up is along the neck, not in to it
            let lean = (mid - *at).with_y(0.0).normalize_or(Vec3::ZERO);
            let up = (-*away * (1.0 - rise) + Vec3::Y * rise + lean * 0.10).normalize();
            for j in 0..=rows {
                let t = j as f32 / rows as f32;
                let [h, d, off, on] = shape(s, t);
                let base = *at + *along * on;
                let q = if d > 0.0 { self.drape(base + *away * d, off.max(0.001)) } else { base + *n * off };
                // hanging over from the fold, down to where it rests
                let k = (h / 0.02).clamp(0.0, 1.0);
                let free = base + *away * d.max(0.0) + *n * off + up * h;
                o.at.push(q.lerp(free, if d > 0.0 { k } else { 1.0 }));
                o.edge.push((t.min(1.0 - t) * wide).min(run.min(0.05)).min((m - 1 - i) as f32 * 0.005));
                uv.push(Vec2::new(run, -t * wide));
            }
        }
        for i in 0..m - 1 {
            for j in 0..rows {
                let q = |i: usize, j: usize| (i * (rows + 1) + j) as u32;
                for t in [[q(i, j), q(i, j + 1), q(i + 1, j + 1)], [q(i, j), q(i + 1, j + 1), q(i + 1, j)]] {
                    o.tris.push(t);
                    o.flat.push(t.map(|k| uv[k as usize]));
                }
            }
        }
        Some(o)
    }

    /// Ribbed band standing up from the neckline, doubled over.
    #[must_use]
    pub fn neckband(&self, high: f32, thick: f32) -> Option<Piece> {
        self.round(10, Stuff::Rib, high * 2.0, 0.22, |_, t| {
            // up outside, over, and down again inside
            let a = (t * 2.0 - 1.0).abs();
            let side = if t < 0.5 { 1.0 } else { -0.4 };
            [high * (1.0 - a.powi(6)).max(0.0).powf(0.5) * 0.98 - 0.002 * a, 0.0, thick * side * a.powf(0.35), 0.0]
        })
    }

    /// A collar that stands `stand` high, folds over and falls `fall` wide, with points
    /// drawn out by `point` at the front.
    #[must_use]
    pub fn collar(&self, stand: f32, fall: f32, point: f32) -> Option<Piece> {
        self.round(18, Stuff::Cloth, stand + fall, 0.60, move |s, t| {
            let front = (2.0 * s - 1.0).abs();
            let turn = stand / (stand + fall);
            let stand = stand * (1.0 - 0.25 * front.powi(4));
            if t < turn {
                let k = t / turn;
                return [stand * k, 0.0, 0.0012 + 0.001 * k, 0.0];
            }
            let k = (t - turn) / (1.0 - turn);
            let wide = fall + point * front.powi(6);
            let h = stand * (1.0 - k * 1.25).max(0.0).powf(0.8) + 0.003 * (1.0 - (k * 6.0 - 0.6).abs()).max(0.0);
            // the leaf swings out toward its points, and the two do not meet
            let on = (if s < 0.5 { 1.0 } else { -1.0 }) * front.powi(5) * (0.003 + (0.012 + point) * k);
            [h, 0.004 + wide * k * 0.92, 0.0045 - 0.0015 * k, on]
        })
    }

    /// A hood hanging down the back.
    #[must_use]
    pub fn hood(&self, size: f32) -> Option<Piece> {
        self.round(30, Stuff::Cloth, size * 2.2, 0.55, move |s, t| {
            let back = 1.0 - (2.0 * s - 1.0).abs();
            let k = back * back * (3.0 - 2.0 * back);
            let wide = 0.045 + (size - 0.045) * k;
            let fold = 0.010 * k * ((s * 23.0).sin() * (t * 9.0).sin() + 0.6 * (s * 41.0 + t * 5.0).sin());
            // out from the neck, over a soft roll, down the back, and in again under itself
            if t < 0.12 {
                return [0.050 * (t / 0.12).sqrt(), 0.0, 0.002 + 0.004 * t, 0.0];
            }
            let a = (t - 0.12) / 0.88;
            let puff = 0.012 + 0.060 * k;
            if a < 0.72 {
                let b = a / 0.72;
                let h = 0.050 * (1.0 - b * 2.4).max(0.0).powf(0.7);
                [h, 0.006 + wide * b, puff * (1.0 - (2.0 * b - 0.9).powi(2)).max(0.12).sqrt() + fold, 0.0]
            } else {
                let b = (a - 0.72) / 0.28;
                [0.0, 0.006 + wide * (1.0 - 0.45 * b), 0.003 + puff * 0.30 * (1.0 - b) * b, 0.0]
            }
        })
    }

    /// Both rows of a zip and its tape, down the middle of the front from `top` to `low`.
    #[must_use]
    pub fn zip(&self, top: f32, low: f32) -> Option<Piece> {
        self.patch(&[Vec2::new(-0.011, low), Vec2::new(0.011, low), Vec2::new(0.011, top), Vec2::new(-0.011, top)], false, 0.0018, 0.0, 0.004, Stuff::Zip)
    }
}

/// A strap `wide` across that runs from `a` to `b` over the skin the shortest way round,
/// passing near the points `by`.
#[must_use]
pub fn strap(skin: &[Vec3], out: &[Vec3], a: Vec3, by: &[Vec3], b: Vec3, wide: f32, thick: f32) -> Piece {
    let mut path = vec![a];
    let stops: Vec<Vec3> = std::iter::once(a).chain(by.iter().copied()).chain([b]).collect();
    for w in stops.windows(2) {
        let n = (w[0].distance(w[1]) / 0.012).ceil().max(2.0) as usize;
        path.extend((1..=n).map(|k| w[0].lerp(w[1], k as f32 / n as f32)));
    }
    let (lo, hi) = path.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(*p), h.max(*p)));
    let near: Vec<usize> = (0..skin.len()).filter(|i| { let p = skin[*i]; (p - lo).min_element() > -0.12 && (hi - p).min_element() > -0.12 }).collect();
    let nearest = |p: Vec3| near.iter().copied().min_by(|i, j| skin[*i].distance_squared(p).total_cmp(&skin[*j].distance_squared(p)));
    let mut face = vec![Vec3::Z; path.len()];
    for round in 0..40 {
        let old = path.clone();
        for i in 1..path.len() - 1 {
            path[i] = old[i] * 0.4 + (old[i - 1] + old[i + 1]) * 0.3;
        }
        if round % 4 == 3 {
            for i in 0..path.len() {
                if let Some(k) = nearest(path[i]) {
                    let deep = (path[i] - skin[k]).dot(out[k]) - thick;
                    if deep < 0.0 && i > 0 && i + 1 < path.len() {
                        path[i] -= out[k] * deep;
                    }
                    face[i] = out[k];
                }
            }
        }
    }
    let mut o = Piece { at: Vec::new(), tris: Vec::new(), flat: Vec::new(), edge: Vec::new(), stuff: Stuff::Strap };
    let mut uv = Vec::new();
    let mut run = 0.0;
    const M: usize = 8;
    for i in 0..path.len() {
        let along = (path[(i + 1).min(path.len() - 1)] - path[i.saturating_sub(1)]).normalize_or(Vec3::Y);
        let n = (face[i] - along * face[i].dot(along)).normalize_or(Vec3::Z);
        let across = along.cross(n);
        run += if i > 0 { path[i].distance(path[i - 1]) } else { 0.0 };
        for k in 0..M {
            let (s, c) = (k as f32 / M as f32 * std::f32::consts::TAU + 0.39).sin_cos();
            let (x, y) = (c.signum() * c.abs().powf(0.4), s.signum() * s.abs().powf(0.4));
            o.at.push(path[i] + across * (x * wide * 0.5) + n * (y * thick * 0.5));
            o.edge.push(wide * 0.5 * (1.0 - x.abs()));
            uv.push(Vec2::new(x * wide * 0.5, run));
        }
    }
    for i in 0..path.len() - 1 {
        for k in 0..M {
            let q = |i: usize, k: usize| (i * M + k % M) as u32;
            for t in [[q(i, k), q(i, k + 1), q(i + 1, k + 1)], [q(i, k), q(i + 1, k + 1), q(i + 1, k)]] {
                o.tris.push(t);
                o.flat.push(t.map(|j| uv[j as usize]));
            }
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_patch_lies_on_the_cloth() {
        let square = |z: f32| { let _ = z; let mut p = Panel::default(); p.go(true, &[Vec2::new(-0.2, 0.0), Vec2::new(0.2, 0.0), Vec2::new(0.2, 0.4), Vec2::new(-0.2, 0.4)]); p };
        let s = crate::sew(&square(0.0), &square(0.0), 0.02, 0.5, &|_| 0.0);
        let bent: Vec<Vec3> = s.at.iter().map(|p| Vec3::new(p.x, p.y, 0.05 * (p.x * 12.0).cos())).collect();
        let l = Lay::new(&bent, &s);
        let p = l.patch(&[Vec2::new(-0.06, 0.1), Vec2::new(0.06, 0.1), Vec2::new(0.06, 0.25), Vec2::new(-0.06, 0.25)], false, 0.001, 0.0, 0.008, Stuff::Cloth).unwrap();
        assert!(p.tris.len() > 200);
        for q in &p.at {
            let under = 0.05 * (q.x * 12.0).cos();
            assert!((q.z - under).abs() < 0.0035, "{q}: {under}");
        }
    }
}
