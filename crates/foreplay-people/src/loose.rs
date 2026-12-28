// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Loose everyday clothes for people in motion: a T-shirt, baggy trousers and
//! shoes with soles, cut from the person's own skin where [`Outfit`] paints
//! them.
//!
//! Each garment stands off the body, tight at waist and shoulders, wide at the
//! hems. It lags behind the body, swings past it and settles, folds up where a
//! limb bends, and never goes inside. One step costs well under a millisecond
//! per thousand points. For tailored cloth with real patterns see
//! `foreplay-persona`'s garments.
//!
//! [`Outfit`]: crate::Outfit

use crate::outfit::Region;
use crate::person::Person;
use bevy_math::Vec3;
use std::collections::HashMap;

/// How a garment sits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Piece {
    Shirt,
    Trousers,
    Shoes,
}

/// One garment, worn.
#[derive(Clone, Debug)]
pub struct LooseGarment {
    pub piece: Piece,
    /// The skin points it hangs on.
    skin: Vec<u32>,
    coarse: Vec<[u32; 3]>,
    /// How far it stands off (`m`), per point.
    room: Vec<f32>,
    /// Neighbours along edges.
    near: Vec<Vec<u32>>,
    /// Points on a hem with the next ones along it on either side.
    hems: Vec<[u32; 3]>,
    /// Mean edge length at rest.
    edge: Vec<f32>,
    /// Where it is and how fast it goes.
    at: Vec<Vec3>,
    speed: Vec<Vec3>,
    started: bool,
    /// Two parents of every point of the finer drawn mesh; the first points are
    /// their own.
    pub parents: Vec<[u32; 2]>,
    pub triangles: Vec<[u32; 3]>,
    /// Drawn points at rest, for patterns and colours.
    pub rest: Vec<Vec3>,
}

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn normals(at: &[Vec3], tris: &[[u32; 3]]) -> Vec<Vec3> {
    let mut n = vec![Vec3::ZERO; at.len()];
    for t in tris {
        let [a, b, c] = t.map(|i| at[i as usize]);
        let f = (b - a).cross(c - a);
        for i in t {
            n[*i as usize] += f;
        }
    }
    n.iter().map(|n| n.normalize_or(Vec3::Y)).collect()
}

/// The open edges of a mesh: each point with its two neighbours along the edge.
fn hems(tris: &[[u32; 3]]) -> Vec<[u32; 3]> {
    let mut sides = HashMap::new();
    for t in tris {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *sides.entry((a.min(b), a.max(b))).or_insert(0) += 1;
        }
    }
    let mut next: HashMap<u32, Vec<u32>> = HashMap::new();
    for ((a, b), _) in sides.into_iter().filter(|(_, n)| *n == 1) {
        next.entry(a).or_default().push(b);
        next.entry(b).or_default().push(a);
    }
    let mut out: Vec<[u32; 3]> = next
        .into_iter()
        .filter(|(_, n)| n.len() == 2)
        .map(|(i, n)| [i, n[0].min(n[1]), n[0].max(n[1])])
        .collect();
    out.sort_unstable();
    out
}

impl LooseGarment {
    /// Shirt, trousers and shoes for `person`; put them on with [`Self::step`].
    #[must_use]
    pub fn outfit(person: &Person) -> Vec<Self> {
        [Piece::Trousers, Piece::Shirt, Piece::Shoes]
            .into_iter()
            .filter_map(|p| Self::cut(person, p))
            .collect()
    }

    fn cut(person: &Person, piece: Piece) -> Option<Self> {
        let raw_rest = person.rest_skin();
        let rest: Vec<Vec3> = raw_rest.iter().map(|p| Vec3::from(*p)).collect();
        let regions = person.outfit.garment_regions(&raw_rest);
        let height = rest.iter().map(|p| p.y).fold(0.0, f32::max);
        // The painted waistline.
        let mut waist: Vec<f32> = (0..rest.len())
            .filter(|i| regions[*i] == Region::Top)
            .map(|i| rest[i].y)
            .collect();
        waist.sort_by(f32::total_cmp);
        let waist = *waist.get(waist.len() / 200)?;
        let ankle = (0..rest.len())
            .filter(|i| regions[*i] == Region::Shoes)
            .map(|i| rest[i].y)
            .fold(0.0, f32::max);
        let over = 0.052 * height;
        let wears = |i: usize| match piece {
            // The shirt hangs over the waistband, the trousers over the shoes.
            Piece::Shirt => {
                regions[i] == Region::Top
                    || (regions[i] == Region::Bottom && rest[i].y > waist - over)
            }
            Piece::Trousers => {
                regions[i] == Region::Bottom
                    || (regions[i] == Region::Shoes && rest[i].y > ankle - 0.022 * height)
            }
            Piece::Shoes => regions[i] == Region::Shoes,
        };
        let mut index = HashMap::new();
        let mut skin = Vec::new();
        let mut coarse = Vec::new();
        for t in person.triangles() {
            if t.iter().all(|i| wears(*i as usize)) {
                coarse.push(t.map(|i| {
                    *index.entry(i).or_insert_with(|| {
                        skin.push(i);
                        skin.len() as u32 - 1
                    })
                }));
            }
        }
        if coarse.is_empty() {
            return None;
        }
        let points: Vec<Vec3> = skin.iter().map(|i| rest[*i as usize]).collect();
        let reach = points.iter().map(|p| p.x.abs()).fold(0.0, f32::max);
        let k = height / 1.75;
        let room = points
            .iter()
            .map(|p| {
                k * match piece {
                    Piece::Shirt => {
                        let sleeve = smooth((p.x.abs() / k - 0.17) / 0.10);
                        let down = smooth((height * 0.80 - p.y) / (height * 0.22));
                        // Lies on the shoulders and at the neck.
                        let body = 0.007 + 0.026 * down;
                        let arm = 0.012
                            + 0.020 * smooth((p.x.abs() - 0.19 * k) / (reach - 0.19 * k).max(0.05));
                        body + (arm - body) * sleeve
                    }
                    Piece::Trousers => {
                        let down = smooth((waist - 0.02 - p.y) / (0.30 * height));
                        let hem = smooth((0.30 * height - p.y) / (0.22 * height));
                        0.006 + 0.021 * down + 0.014 * hem
                    }
                    Piece::Shoes => 0.005 + 0.004 * smooth((0.03 * k - p.y) / 0.02),
                }
            })
            .collect();
        let mut near = vec![Vec::new(); points.len()];
        for t in &coarse {
            for (a, b) in [(0, 1), (1, 2), (2, 0)] {
                for (a, b) in [(t[a], t[b]), (t[b], t[a])] {
                    if !near[a as usize].contains(&b) {
                        near[a as usize].push(b);
                    }
                }
            }
        }
        let edge = near
            .iter()
            .enumerate()
            .map(|(i, n)| {
                n.iter()
                    .map(|j| points[i].distance(points[*j as usize]))
                    .sum::<f32>()
                    / n.len().max(1) as f32
            })
            .collect();

        // Every triangle in four, so that folds are round.
        let mut parents: Vec<[u32; 2]> = (0..points.len() as u32).map(|i| [i, i]).collect();
        let mut middle = HashMap::new();
        let mut triangles = Vec::with_capacity(coarse.len() * 4);
        for t in &coarse {
            let m = [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])].map(|(a, b)| {
                *middle.entry((a.min(b), a.max(b))).or_insert_with(|| {
                    parents.push([a, b]);
                    parents.len() as u32 - 1
                })
            });
            triangles.extend([
                [t[0], m[0], m[2]],
                [m[0], t[1], m[1]],
                [m[2], m[1], t[2]],
                m,
            ]);
        }
        let fine = parents
            .iter()
            .map(|[a, b]| (points[*a as usize] + points[*b as usize]) * 0.5)
            .collect();
        Some(Self {
            piece,
            hems: hems(&coarse),
            speed: vec![Vec3::ZERO; points.len()],
            at: points,
            skin,
            coarse,
            room,
            near,
            edge,
            started: false,
            parents,
            triangles,
            rest: fine,
        })
    }

    /// Mean of the neighbours' values.
    fn spread(&self, v: &[Vec3], share: f32) -> Vec<Vec3> {
        v.iter()
            .zip(&self.near)
            .map(|(p, n)| {
                if n.is_empty() {
                    *p
                } else {
                    p.lerp(
                        n.iter().map(|j| v[*j as usize]).sum::<Vec3>() / n.len() as f32,
                        share,
                    )
                }
            })
            .collect()
    }

    /// Follows the posed `skin` of [`Person::pose`] for `dt` seconds. With `dt`
    /// 0, or the first time, it hangs at rest there.
    pub fn step(&mut self, skin: &[[f32; 3]], dt: f32) {
        let body: Vec<Vec3> = self
            .skin
            .iter()
            .map(|i| Vec3::from(skin[*i as usize]))
            .collect();
        let out = normals(&body, &self.coarse);
        let mut goal: Vec<Vec3> = body
            .iter()
            .zip(&out)
            .zip(&self.room)
            .map(|((p, n), r)| *p + *n * *r)
            .collect();
        // Cloth bridges what skin follows: behind knees, between muscles.
        let rounds = if self.piece == Piece::Shoes { 3 } else { 7 };
        for _ in 0..rounds {
            goal = self.spread(&goal, 0.5);
            // It is cut along the skin's triangles; a hem runs straight.
            for _ in 0..3 {
                let was = goal.clone();
                for [i, a, b] in self.hems.iter().map(|h| h.map(|i| i as usize)) {
                    goal[i] = was[i].lerp((was[a] + was[b]) * 0.5, 0.6);
                }
            }
        }
        let hold = |p: Vec3, i: usize| {
            let off = (p - body[i]).dot(out[i]);
            p + out[i] * (0.0045 - off).max(0.0)
        };
        let fresh = !self.started || dt <= 0.0;
        self.started = true;
        let before = self.at.clone();
        for i in 0..goal.len() {
            let g = hold(goal[i], i);
            if fresh || self.piece == Piece::Shoes {
                self.at[i] = g;
                self.speed[i] = Vec3::ZERO;
                continue;
            }
            // Tight cloth is dragged along, wide cloth swings.
            let loose = ((self.room[i] - 0.008) / 0.032).clamp(0.0, 1.0);
            let w = std::f32::consts::TAU * (11.0 - 6.4 * loose);
            let was = self.at[i];
            let pull = (g - was) * w * w - self.speed[i] * (2.0 * 0.42 * w);
            let v = self.speed[i] + pull * dt / (1.0 + 2.0 * 0.42 * w * dt + w * w * dt * dt);
            let lag = (was + v * dt - g).clamp_length_max(0.010 + 1.5 * self.room[i] * loose);
            let p = hold(g + lag, i);
            self.speed[i] = (p - was) / dt;
            self.at[i] = p;
        }
        if !fresh && self.piece != Piece::Shoes {
            // Threads do not let one point go alone.
            let smooth = self.spread(&self.at, 0.35);
            for i in 0..self.at.len() {
                self.at[i] = hold(smooth[i], i);
                self.speed[i] = (self.at[i] - before[i]) / dt;
            }
        }
    }

    /// Skin points under it, well inside its edges: nothing is seen of those.
    #[must_use]
    pub fn covers(&self) -> Vec<u32> {
        let mut rim = vec![false; self.skin.len()];
        let mut sides = HashMap::new();
        for t in &self.coarse {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                *sides.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        for ((a, b), n) in sides {
            if n == 1 {
                rim[a as usize] = true;
                rim[b as usize] = true;
            }
        }
        // Three rows in from the hem.
        for _ in 0..3 {
            let was = rim.clone();
            for (i, near) in self.near.iter().enumerate() {
                rim[i] |= near.iter().any(|j| was[*j as usize]);
            }
        }
        self.skin
            .iter()
            .zip(rim)
            .filter(|(_, r)| !r)
            .map(|(i, _)| *i)
            .collect()
    }

    /// Points and normals to draw with [`Self::triangles`], folds included.
    #[must_use]
    pub fn mesh(&self) -> (Vec<Vec3>, Vec<Vec3>) {
        let n = normals(&self.at, &self.coarse);
        // Shortened cloth stands up in folds.
        let mut slack: Vec<f32> = (0..self.at.len())
            .map(|i| {
                let near = &self.near[i];
                let now = near
                    .iter()
                    .map(|j| self.at[i].distance(self.at[*j as usize]))
                    .sum::<f32>()
                    / near.len().max(1) as f32;
                (1.12 - now / self.edge[i].max(1e-4)).clamp(0.0, 0.5)
            })
            .collect();
        // A fold is wider than a stitch or two, and a sewn hem stays flat.
        for _ in 0..3 {
            for [i, ..] in &self.hems {
                slack[*i as usize] = 0.0;
            }
            slack = (slack.iter().zip(&self.near))
                .map(|(s, near)| {
                    let sum: f32 = near.iter().map(|j| slack[*j as usize]).sum();
                    0.4 * s + 0.6 * sum / near.len().max(1) as f32
                })
                .collect();
        }
        // Normals of the coarse mesh round the split edges out a little.
        let mut at: Vec<Vec3> = self
            .parents
            .iter()
            .map(|[a, b]| {
                let (a, b) = (*a as usize, *b as usize);
                if a == b {
                    return self.at[a];
                }
                let (p, q) = (self.at[a], self.at[b]);
                (p + q) * 0.5 + ((q - p).dot(n[b]) * n[b] - (q - p).dot(n[a]) * n[a]) * -0.125
            })
            .collect();
        if self.piece != Piece::Shoes {
            for (i, p) in at.iter_mut().enumerate() {
                let [a, b] = self.parents[i].map(|a| a as usize);
                let (s, room) = (
                    (slack[a] + slack[b]) * 0.5,
                    (self.room[a] + self.room[b]) * 0.5,
                );
                let deep = room * (0.10 + 1.5 * s);
                *p += (n[a] + n[b]).normalize_or(Vec3::Y) * folds(self.rest[i], self.piece) * deep;
            }
        }
        // Cloth is rounder than its triangles: light it so.
        let mut n = normals(&at, &self.triangles);
        for _ in 0..2 {
            let mut sum = n.clone();
            for t in &self.triangles {
                let whole = t.iter().map(|i| n[*i as usize]).sum::<Vec3>() * 0.5;
                t.iter().for_each(|i| sum[*i as usize] += whole);
            }
            n = sum.iter().map(|v| v.normalize_or(Vec3::Y)).collect();
        }
        (at, n)
    }
}

/// Where cloth folds, about -0.4..1, from the place on the garment at rest.
fn folds(p: Vec3, piece: Piece) -> f32 {
    // Narrow ridges, wide valleys.
    let ridge = |a: f32| (1.0 - (a * 0.5).sin().abs()).powi(2) * 1.6 - 0.6;
    // A fold runs a hand's width or two and dies away.
    let part = |a: f32| {
        let t = (0.5 + 0.8 * a.sin()).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let wander = (p.x * 9.0 + p.y * 5.0).sin() * 1.3 + (p.z * 13.0 - p.y * 7.0).sin();
    if piece == Piece::Trousers {
        // Round each leg: two sets of slanted folds that cross and take turns,
        // and the cloth hanging down in pleats between them.
        let round = p.z.atan2(p.x.abs() - 0.10);
        let side = p.x * 11.0;
        let rising =
            ridge(p.y * 62.0 + round * 2.0 + wander * 1.5) * part(p.y * 13.0 - round + side);
        let falling = ridge(p.y * 49.0 - round * 3.0 + wander * 1.8 + 2.0)
            * part(p.y * 10.0 + round * 2.0 - side + 2.4);
        let hanging =
            ridge(round * 4.0 + p.y * 9.0 + wander) * part(p.y * 7.0 + round + side + 4.0);
        return 0.60 * rising + 0.55 * falling + 0.35 * hanging;
    }
    // From chest to hem on a shirt they run down.
    let a = p.x * 74.0 - p.y * 38.0 + p.z * 40.0 + wander * 1.4;
    let b = p.y * 61.0 - p.x * 47.0 + p.z * 52.0 + wander;
    0.7 * ridge(a) + 0.3 * ridge(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PoseSpec;

    #[test]
    fn clothes_stay_outside_and_settle() {
        let person = Person::random(5).unwrap();
        let skin = person.pose(&PoseSpec::rest()).unwrap();
        let moved: Vec<[f32; 3]> = skin.iter().map(|p| [p[0] + 0.08, p[1], p[2]]).collect();
        let mut clothes = LooseGarment::outfit(&person);
        assert_eq!(clothes.len(), 3);
        for c in &mut clothes {
            c.step(&skin, 0.0);
            let start = c.at.clone();
            c.step(&moved, 1.0 / 60.0);
            let lag =
                c.at.iter()
                    .zip(&start)
                    .map(|(a, b)| 0.08 - (a.x - b.x))
                    .fold(0.0, f32::max);
            assert_eq!(
                lag > 0.004,
                c.piece != Piece::Shoes,
                "{:?} lags {lag}",
                c.piece
            );
            for _ in 0..240 {
                c.step(&moved, 1.0 / 60.0);
            }
            let body: Vec<Vec3> = c
                .skin
                .iter()
                .map(|i| Vec3::from(moved[*i as usize]))
                .collect();
            let out = normals(&body, &c.coarse);
            for i in 0..body.len() {
                assert!((c.at[i] - body[i]).dot(out[i]) > 0.003);
            }
            let left = c.speed.iter().map(|v| v.length()).fold(0.0, f32::max);
            assert!(left < 0.05, "{:?} still moves at {left} m/s", c.piece);
            let (at, n) = c.mesh();
            assert!(at.iter().chain(&n).all(|v| v.is_finite()));
        }
    }
}
