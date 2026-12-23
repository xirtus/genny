// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Shoes, built the way a shoemaker does: a last after the foot that will wear
//! it, an upper drawn over the last, a sole under it, and laces through the eyelets.
//!
//! Places on a shoe are given in its own space, metres: `x` across (outward),
//! `y` up from the ground the foot stood on, `z` from the heel to the toes.

use crate::trim::{Piece, Stuff, strap};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// Shape in front of the toes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Toe {
    /// Room before the longest toe.
    pub room: f32,
    /// 1 comes to a point, 2 is round, 4 is square.
    pub shape: f32,
    /// Height of the front.
    pub high: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sole {
    /// Rubber shell stitched round the upper.
    Cup { heel: f32, fore: f32, wide: f32 },
    /// Strips of rubber round a flat sole.
    Taped { thick: f32 },
    /// Foam that swells out under the heel.
    Foam { heel: f32, fore: f32, wide: f32 },
    /// Leather with a welt, and a heel of its own.
    Welted { thick: f32, heel: f32, welt: f32 },
}

/// How a shoe closes and how far up it goes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Close {
    /// Rows of eyelets, and how far they lie from the middle.
    Laces { rows: usize, gap: f32 },
    /// Nothing: one slips in.
    Slip,
    /// Elastic at both ankles.
    Gore,
}

/// What a spot of the upper belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Panel {
    Body,
    ToeCap,
    Eyestay,
    Counter,
    /// Band or flash on the side.
    Flash,
    Collar,
    Gore,
    Inside,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shoe {
    pub toe: Toe,
    pub sole: Sole,
    pub close: Close,
    /// Height of the back, and how far the sides dip under the ankle.
    pub collar: [f32; 2],
    /// How thick the padding at the collar is.
    pub padding: f32,
    /// Where the opening ends in front, share of the foot from the heel.
    pub throat: f32,
    /// Panels it is put together from.
    pub panels: &'static [Panel],
    /// How far an overlay stands up.
    pub ply: f32,
}

/// A finished shoe on the right or the left foot.
#[derive(Clone, Debug)]
pub struct Shod {
    pub upper: Piece,
    /// Own space of the shoe, per point of `upper`.
    pub local: Vec<Vec3>,
    /// Metres round the collar and throat edge inward (below 0: the lining), per point.
    pub rim: Vec<f32>,
    pub sole: Piece,
    pub sole_local: Vec<Vec3>,
    pub tongue: Option<Piece>,
    pub laces: Vec<Piece>,
    pub eyelets: Vec<Piece>,
    /// Length of the foot.
    pub long: f32,
    shoe: Shoe,
}

const ROUND: usize = 96;

#[derive(Clone)]
struct Ring {
    /// Where the plane is anchored, and its direction away from the instep; (z, y).
    from: Vec2,
    way: Vec2,
    middle: Vec2,
    r: [f32; ROUND],
}

impl Ring {
    fn at(&self, turn: f32, more: f32) -> Vec3 {
        let k = turn.rem_euclid(TAU) / TAU * ROUND as f32;
        let (i, f) = (k as usize % ROUND, k.fract());
        let r = self.r[i] * (1.0 - f) + self.r[(i + 1) % ROUND] * f + more;
        let (s, c) = turn.sin_cos();
        let q = self.from + self.way * (self.middle.y - r * c);
        Vec3::new(self.middle.x + r * s, q.y, q.x)
    }
}

/// Convex outline, and its distance from `m` along every spoke.
fn spokes(mut p: Vec<Vec2>) -> Option<(Vec2, [f32; ROUND])> {
    p.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    p.dedup_by(|a, b| a.distance(*b) < 1e-5);
    if p.len() < 3 {
        return None;
    }
    let half = |p: &mut dyn Iterator<Item = &Vec2>| {
        let mut h: Vec<Vec2> = Vec::new();
        for q in p {
            while h.len() > 1 && (h[h.len() - 1] - h[h.len() - 2]).perp_dot(*q - h[h.len() - 1]) <= 0.0 {
                h.pop();
            }
            h.push(*q);
        }
        h.pop();
        h
    };
    let mut h = half(&mut p.iter());
    h.extend(half(&mut p.iter().rev()));
    let (lo, hi) = h.iter().fold((Vec2::MAX, Vec2::MIN), |(a, b), q| (a.min(*q), b.max(*q)));
    let m = (lo + hi) * 0.5;
    let r = std::array::from_fn(|k| {
        let (s, c) = (k as f32 / ROUND as f32 * TAU).sin_cos();
        let d = Vec2::new(s, -c);
        (0..h.len()).map(|i| {
            let (a, b) = (h[i] - m, h[(i + 1) % h.len()] - m);
            let e = b - a;
            let k = d.perp_dot(e);
            if k.abs() < 1e-9 { return 0.0 }
            let (t, u) = (a.perp_dot(e) / k, a.perp_dot(d) / k);
            if (-1e-4..=1.0001).contains(&u) { t } else { 0.0 }
        }).fold(0.001, f32::max)
    });
    Some((m, r))
}

fn soft(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Shoe {
    /// Above 0 inside a panel: metres to its border. `out` is 1 on the outer side of the foot.
    #[must_use]
    pub fn inside(&self, what: Panel, p: Vec3, long: f32, rim: f32) -> f32 {
        let (z, y) = (p.z / long, p.y / long);
        let d = match what {
            Panel::Body => 1.0,
            Panel::Inside => return -rim,
            Panel::Collar => return 0.022 - rim,
            // straight across, bowed forward in the middle
            Panel::ToeCap => z - 0.775 - 0.055 * (1.0 - (p.x / (0.19 * long)).powi(2)),
            Panel::Eyestay => {
                let foot = if self.throat > 0.6 { 0.0 } else { 0.02 };
                (0.075 - rim / long).min(z - 0.33).min(self.throat + 0.085 + foot - z).min(y - 0.10)
            }
            Panel::Counter => 0.24 - z - 0.35 * (y - 0.10).max(0.0) - 0.05 * (y * 26.0).sin(),
            // a band that rises from the front of the sole to the heel
            Panel::Flash => {
                let line = 0.075 + 0.16 * ((0.66 - z) / 0.5).clamp(0.0, 1.4).powf(1.25);
                (0.030 * (1.0 - ((z - 0.40) / 0.34).powi(2)).max(-0.3) - (y - line).abs()).min(0.68 - z).min(z - 0.13)
            }
            Panel::Gore => (0.095 - (z - 0.26 - 0.10 * (y - 0.3)).abs() * 1.15).min(y - 0.30),
        };
        d * long
    }

    /// Which panel lies on top at `p`, and how far its border is.
    #[must_use]
    pub fn panel(&self, p: Vec3, long: f32, rim: f32) -> (Panel, f32) {
        if rim < 0.0 {
            return (Panel::Inside, -rim);
        }
        let mut best = (Panel::Body, f32::MAX);
        for w in self.panels {
            let d = self.inside(*w, p, long, rim);
            if d > 0.0 {
                best = (*w, d);
            } else {
                best.1 = best.1.min(-d);
            }
        }
        best
    }

    /// Makes it for the foot with `ankle` as its joint, of the body `skin`.
    #[must_use]
    pub fn make(&self, skin: &[Vec3], tris: &[[u32; 3]], ankle: Vec3) -> Option<Shod> {
        let side = ankle.x.signum();
        let own = |p: Vec3| p.x * side > 0.0 && p.y < ankle.y + 0.32;
        let faces: Vec<[Vec3; 3]> = tris.iter().map(|t| t.map(|i| skin[i as usize])).filter(|q| q.iter().all(|p| own(*p))).collect();
        let ground = faces.iter().flatten().map(|p| p.y).fold(f32::MAX, f32::min);
        // the way the foot points
        let low: Vec<Vec2> = faces.iter().flatten().filter(|p| p.y < ground + 0.035).map(|p| Vec2::new(p.x, p.z)).collect();
        let mean = low.iter().sum::<Vec2>() / low.len().max(1) as f32;
        let (mut xx, mut xz, mut zz) = (0.0, 0.0, 0.0);
        for p in &low {
            let d = *p - mean;
            xx += d.x * d.x;
            xz += d.x * d.y;
            zz += d.y * d.y;
        }
        let turn = 0.5 * (2.0 * xz).atan2(zz - xx);
        let front = Vec3::new(turn.sin(), 0.0, turn.cos());
        let out = Vec3::new(turn.cos(), 0.0, -turn.sin()) * side;
        let reach = low.iter().map(|p| Vec3::new(p.x, 0.0, p.y).dot(front)).fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(v), b.max(v)));
        let long = reach.1 - reach.0;
        let mid = Vec3::new(mean.x, 0.0, mean.y).dot(out);
        let zero = front * reach.0 + out * mid + Vec3::Y * ground;
        let to = |p: Vec3| { let d = p - zero; Vec3::new(d.dot(out), d.y, d.dot(front)) };
        let back = |p: Vec3| zero + out * p.x + Vec3::Y * p.y + front * p.z;
        let faces: Vec<[Vec3; 3]> = faces.iter().map(|q| q.map(to)).collect();
        let slice = |from: Vec2, way: Vec2| {
            let n = way.perp();
            let far = |p: Vec3| (Vec2::new(p.z, p.y) - from).dot(n);
            let mut o = Vec::new();
            for q in &faces {
                let d = q.map(far);
                for k in 0..3 {
                    let (a, b) = (d[k], d[(k + 1) % 3]);
                    if (a < 0.0) != (b < 0.0) {
                        let p = q[k].lerp(q[(k + 1) % 3], a / (a - b));
                        let y = (Vec2::new(p.z, p.y) - from).dot(way);
                        if y > -0.03 {
                            o.push(Vec2::new(p.x, y));
                        }
                    }
                }
            }
            spokes(o)
        };
        // Planes fan about the crease of the instep, from level round the shin to
        // upright across the foot.
        let crease = Vec2::new(0.62, 0.43) * long;
        let mut rings: Vec<Ring> = Vec::new();
        let high = (self.collar[0] + 0.03 - crease.y).max(0.0);
        let ups = (high / 0.005) as usize;
        for k in 0..ups {
            let from = crease + Vec2::Y * (high * (1.0 - k as f32 / ups as f32));
            if let Some((middle, r)) = slice(from, Vec2::NEG_X) {
                rings.push(Ring { from, way: Vec2::NEG_X, middle, r });
            }
        }
        for k in 0..=72 {
            let a = k as f32 / 72.0 * PI * 0.5;
            let way = Vec2::new(-a.cos(), -a.sin());
            if let Some((middle, r)) = slice(crease, way) {
                rings.push(Ring { from: crease, way, middle, r });
            }
        }
        // forward to the toes, and past them
        let clear = 0.0035_f32;
        let tip = long + self.toe.room;
        let ball = 0.68 * long;
        let steps = 56;
        let (mut ball_w, mut ball_x, mut ball_h) = (0.045, 0.0, 0.05);
        for k in 1..=steps {
            let t = k as f32 / steps as f32;
            // closer together toward the front, where it curves
            let z = crease.x + (tip - 0.0008 - crease.x) * (1.0 - (1.0 - t).powf(1.35));
            let from = Vec2::new(z, crease.y);
            let cut = slice(Vec2::new(z.min(long * 0.965), crease.y), Vec2::NEG_Y);
            let Some((m, r)) = cut else { continue };
            let wide = |r: &[f32; ROUND]| (r[ROUND / 4], r[ROUND * 3 / 4]);
            if z < ball {
                let (a, b) = wide(&r);
                (ball_w, ball_x) = ((a + b) * 0.5, m.x + (a - b) * 0.5);
                ball_h = crease.y - (m.y - r[0]);
                rings.push(Ring { from, way: Vec2::NEG_Y, middle: m, r });
                continue;
            }
            let u = (z - ball) / (tip - ball);
            let p = self.toe.shape;
            let fade = (1.0 - u.powf(p.max(1.4))).max(0.0).powf(1.0 / p.max(1.15));
            let w = (ball_w * fade).max(0.0012);
            // the big toe is on the inside, and the last leans to it
            let x = ball_x - 0.017 * soft(0.0, 1.0, u);
            let top = (ball_h + (self.toe.high - ball_h) * soft(0.0, 0.70, u)) * (1.0 - u.powf(7.0)).max(0.0).powf(0.42) + 0.004;
            let blend = soft(0.0, 0.28, u);
            let made: [f32; ROUND] = std::array::from_fn(|j| {
                let (s, c) = (j as f32 / ROUND as f32 * TAU).sin_cos();
                // half an egg on a flat bottom
                let (a, b) = (w, top * 0.5);
                let n = if c > 0.0 { 2.15 } else { 4.5 };
                1.0 / ((s.abs() / a).powf(n) + (c.abs() / b).powf(n)).powf(1.0 / n)
            });
            let centre = Vec2::new(x, crease.y - top * 0.5);
            let middle = m.lerp(centre, blend);
            // toes that need more room get it
            let inner = (1.0 - ((z - long * 0.93) / (0.05 * long)).clamp(0.0, 1.0)).max(0.0);
            let r = std::array::from_fn(|j| {
                let (s, c) = (j as f32 / ROUND as f32 * TAU).sin_cos();
                let shift = (m - middle).dot(Vec2::new(s, -c));
                let foot = r[j] + shift;
                (r[j] * (1.0 - blend) + made[j] * blend).max(foot * inner)
            });
            rings.push(Ring { from, way: Vec2::NEG_Y, middle, r });
        }
        if rings.len() < 40 {
            return None;
        }
        // closed at the very tip
        let mut end = rings[rings.len() - 1].clone();
        end.from.x = tip + 0.0004;
        end.r = end.r.map(|r| r * 0.12);
        rings.push(end);
        // leather bridges the hollows
        for _ in 0..5 {
            let old = rings.clone();
            for i in 1..rings.len() - 1 {
                if old[i].from.x > long * 0.95 {
                    continue;
                }
                for j in 0..ROUND {
                    let o = &old[i].r;
                    rings[i].r[j] = o[j] * 0.4 + (old[i - 1].r[j] + old[i + 1].r[j]) * 0.2 + (o[(j + 1) % ROUND] + o[(j + ROUND - 1) % ROUND]) * 0.1;
                }
                rings[i].middle = old[i].middle * 0.5 + (old[i - 1].middle + old[i + 1].middle) * 0.25;
            }
        }
        rings.iter_mut().for_each(|r| {
            let small = r.r.iter().copied().fold(f32::MAX, f32::min);
            r.r.iter_mut().for_each(|v| *v += clear.min(small));
        });
        // The edge of the opening on every ring: half the angle that stays open.
        let collar = |z: f32| {
            let t = z / long;
            let [top, dip] = self.collar;
            let side = top - dip * soft(0.02, 0.26, t);
            match self.close {
                // one line all round, up over the instep
                Close::Slip => side + 0.10 * soft(self.throat - 0.24, self.throat + 0.03, t).powf(1.6),
                // the facings stand higher than the quarters
                _ => side + (0.75 * dip + if top < 0.10 { 0.030 } else { 0.0 }) * soft(0.31, 0.50, t),
            }
        };
        let gap = match self.close {
            Close::Laces { gap, .. } => gap,
            _ => 0.0,
        };
        let throat = self.throat * long;
        let mut open: Vec<[f32; 2]> = rings.iter().map(|r| {
            [1.0f32, -1.0].map(|s| {
                let mut a = 0.0;
                while a < PI {
                    let p = r.at(a * s, 0.0);
                    let over = p.y > collar(p.z);
                    // the throat narrows to its end like a tongue
                    let slot = p.z < throat && p.y > 0.12 * long && matches!(self.close, Close::Laces { .. }) && (p.x - r.middle.x).abs() < gap * ((throat - p.z) / (0.05 * long)).clamp(0.0, 1.0).sqrt() && a < 1.5;
                    if !over && !slot {
                        break;
                    }
                    a += 0.01;
                }
                a
            })
        }).collect();
        for _ in 0..8 {
            let o = open.clone();
            for i in 1..o.len() - 1 {
                for e in 0..2 {
                    if o[i][e] > 0.0 && o[i][e] < 2.6 {
                        open[i][e] = o[i][e] * 0.5 + (o[i - 1][e] + o[i + 1][e]) * 0.25;
                    }
                }
            }
        }
        let first = open.iter().position(|o| o[0] < PI - 0.08 && o[1] < PI - 0.08)?;
        // points of the upper
        let deep = 0.030;
        let turns = 88usize;
        let lining = 7usize;
        let thick = 0.0022 + self.padding;
        let mut upper = Piece { at: vec![], tris: vec![], flat: vec![], edge: vec![], stuff: Stuff::Cloth };
        let (mut local, mut rim_of, mut uv) = (vec![], vec![], vec![]);
        let cols = turns + 1 + 2 * lining;
        let mut run = 0.0;
        for i in first..rings.len() {
            let r = &rings[i];
            let [a, b] = open[i];
            let whole = a < 0.02 && b < 0.02;
            if i > first {
                run += r.at(PI * 0.5, 0.0).distance(rings[i - 1].at(PI * 0.5, 0.0));
            }
            // round from the right edge, under the foot, to the left edge
            let place = |t: f32| a + (TAU - a - b) * t;
            let line: Vec<Vec3> = (0..=turns).map(|k| r.at(place(k as f32 / turns as f32), 0.0)).collect();
            let mut along = vec![0.0; turns + 1];
            (1..=turns).for_each(|k| along[k] = along[k - 1] + line[k].distance(line[k - 1]));
            let all = along[turns];
            for c in 0..cols {
                let (t, inner) = if c < lining { (0.0, lining - c) } else if c > lining + turns { (1.0, c - lining - turns) } else { ((c - lining) as f32 / turns as f32, 0) };
                let edge = {
                    let k = (t * turns as f32) as usize;
                    // near the first ring the collar itself is close
                    let up = (collar(line[k].z) - line[k].y).max(0.0);
                    let round = along[k].min(all - along[k]);
                    if whole { up.max(0.03) } else { round.min(up.max(0.0) + 0.001) }
                };
                let (more, turn, rim) = if inner == 0 {
                    let puff = self.padding * (1.0 - soft(0.004, 0.030, edge)) * soft(-0.004, 0.004, edge);
                    (0.0016 + puff, place(t), edge)
                } else {
                    // over the edge and down inside
                    let k = inner as f32 / lining as f32;
                    let down = if whole { 0.0 } else { deep * (k - 0.25).max(0.0) / r.r[0].max(0.02) * 1.2 };
                    if whole {
                        // closed over the toes: it only laps over itself
                        (0.0016 - 0.0004 * k, if c < lining { a - 0.05 * k } else { place(1.0) + 0.05 * k }, 0.03)
                    } else {
                        let turn = if c < lining { place(0.0) + down } else { place(1.0) - down };
                        ((0.0016 + self.padding * 0.4) - thick * soft(0.0, 0.45, k), turn, -deep * k)
                    }
                };
                let mut p = r.at(turn, more);
                p.y = p.y.max(-0.001);
                let mut lift = 0.0;
                if rim > 0.0 {
                    for w in self.panels {
                        if !matches!(w, Panel::Collar | Panel::Gore | Panel::Inside) {
                            lift += self.ply * soft(-0.0004, 0.0010, self.inside(*w, p, long, rim));
                        }
                    }
                }
                let p = r.at(turn, more + lift);
                let p = Vec3::new(p.x, p.y.max(-0.001), p.z);
                upper.at.push(back(p));
                upper.edge.push(rim.abs());
                local.push(p);
                rim_of.push(rim);
                uv.push(Vec2::new(all * t, run));
            }
        }
        let rows = rings.len() - first;
        for i in 0..rows - 1 {
            for c in 0..cols - 1 {
                let q = |i: usize, c: usize| (i * cols + c) as u32;
                for t in [[q(i, c), q(i + 1, c), q(i + 1, c + 1)], [q(i, c), q(i + 1, c + 1), q(i, c + 1)]] {
                    let t = if side > 0.0 { t } else { [t[0], t[2], t[1]] };
                    upper.tris.push(t);
                    upper.flat.push(t.map(|k| uv[k as usize]));
                }
            }
        }
        // --- the sole, along the outline of the upper near the ground
        let slots = 90usize;
        let (z0, z1) = local.iter().zip(&rim_of).filter(|(p, r)| p.y < 0.030 && **r > 0.0).fold((f32::MAX, f32::MIN), |(a, b), (p, _)| (a.min(p.z), b.max(p.z)));
        let mut wide = vec![[f32::MIN; 2]; slots + 1];
        for (p, r) in local.iter().zip(&rim_of) {
            if p.y < 0.026 && *r > 0.0 {
                let k = (((p.z - z0) / (z1 - z0)).clamp(0.0, 1.0) * slots as f32).round() as usize;
                wide[k][0] = wide[k][0].max(p.x);
                wide[k][1] = wide[k][1].max(-p.x);
            }
        }
        for e in 0..2 {
            // holes between rings, then smooth
            let known: Vec<(usize, f32)> = wide.iter().enumerate().filter(|(_, w)| w[e] > -1.0).map(|(k, w)| (k, w[e])).collect();
            for k in 0..=slots {
                let b = known.iter().find(|n| n.0 >= k).or(known.last())?;
                let a = known.iter().rev().find(|n| n.0 <= k).unwrap_or(b);
                wide[k][e] = if b.0 > a.0 { a.1 + (b.1 - a.1) * (k - a.0) as f32 / (b.0 - a.0) as f32 } else { a.1 };
            }
            for _ in 0..4 {
                let o: Vec<f32> = wide.iter().map(|w| w[e]).collect();
                for k in 2..slots - 1 {
                    wide[k][e] = o[k] * 0.5 + (o[k - 1] + o[k + 1]) * 0.25;
                }
            }
        }
        let mut line: Vec<Vec2> = (0..=slots).map(|k| Vec2::new(wide[k][0], z0 + (z1 - z0) * k as f32 / slots as f32)).collect();
        line.extend((0..=slots).rev().map(|k| Vec2::new(-wide[k][1], z0 + (z1 - z0) * k as f32 / slots as f32)));
        // even steps round it
        let total: f32 = (0..line.len()).map(|i| line[i].distance(line[(i + 1) % line.len()])).sum();
        let m = 220usize;
        let mut ring = Vec::with_capacity(m);
        let (mut i, mut went) = (0, 0.0);
        for k in 0..m {
            let want = total * k as f32 / m as f32;
            while went + line[i].distance(line[(i + 1) % line.len()]) < want {
                went += line[i].distance(line[(i + 1) % line.len()]);
                i = (i + 1) % line.len();
            }
            let (a, b) = (line[i], line[(i + 1) % line.len()]);
            ring.push(a.lerp(b, ((want - went) / a.distance(b).max(1e-6)).clamp(0.0, 1.0)));
        }
        for _ in 0..9 {
            let o = ring.clone();
            (0..m).for_each(|k| ring[k] = o[k] * 0.5 + (o[(k + 1) % m] + o[(k + m - 1) % m]) * 0.25);
        }
        let normal: Vec<Vec2> = (0..m).map(|k| { let d = ring[(k + 2) % m] - ring[(k + m - 2) % m]; Vec2::new(d.y, -d.x).normalize_or(Vec2::X) }).collect();
        // thickness under the foot at `t` from heel (0) to toe (1), and the wall: (height over the
        // ground of the foot, how far out), top to bottom
        let wall = |t: f32| -> Vec<(f32, f32)> {
            let spring = 0.010 * soft(0.72, 1.0, t).powi(2);
            match self.sole {
                Sole::Cup { heel, fore, wide } => {
                    let low = -(heel + (fore - heel) * soft(0.15, 0.65, t)) + spring;
                    let top = 0.010 + 0.006 * soft(0.88, 1.0, t) + 0.003 * soft(0.2, 0.0, t);
                    vec![(top, -0.006), (top + 0.0006, wide * 0.4), (top - 0.0012, wide * 0.85), (top - 0.004, wide), (top - 0.010, wide * 1.04), (low * 0.5, wide * 1.10), (low + 0.004, wide * 1.10), (low + 0.001, wide * 0.95), (low, wide * 0.5)]
                }
                Sole::Taped { thick } => {
                    let low = -thick + spring;
                    let top = 0.014 + 0.008 * soft(0.84, 1.0, t);
                    vec![(top, -0.006), (top + 0.0003, 0.0018), (top - 0.001, 0.0028), (0.004, 0.0032), (0.0030, 0.0025), (0.0020, 0.0034), (low + 0.003, 0.0036), (low + 0.0006, 0.0030), (low, 0.0)]
                }
                Sole::Foam { heel, fore, wide } => {
                    let low = -(heel + (fore - heel) * soft(0.12, 0.70, t)) + spring * 1.6;
                    let top = 0.014 + 0.010 * soft(0.25, 0.0, t) + 0.006 * soft(0.88, 1.0, t) + 0.0025 * (t * 21.0).sin();
                    let swell = wide * (1.0 + 0.55 * soft(0.45, 0.0, t));
                    vec![(top, -0.006), (top + 0.0008, swell * 0.35), (top - 0.003, swell * 0.75), (top - 0.010, swell), (low * 0.35, swell * 0.82), (low * 0.62, swell * 1.18), (low + 0.007, swell * 1.12), (low + 0.004, swell * 0.95), (low + 0.0035, swell * 1.0), (low + 0.0005, swell * 0.9), (low, swell * 0.5)]
                }
                Sole::Welted { thick, heel, welt } => {
                    let spring = spring * 0.8;
                    // the waist is cut close, and the heel starts under it
                    let close = welt * (0.35 + 0.65 * soft(0.36, 0.50, t).max(soft(0.24, 0.10, t)));
                    let under = -0.0015 + spring;
                    let step = soft(0.262, 0.254, t);
                    let low = under - thick - heel * step;
                    vec![(0.0044 + spring, -0.007), (0.0040 + spring, close * 0.7), (0.0034 + spring, close), (under + 0.0002, close), (under, close * 0.80), (under - 0.0006, close * 0.95), (under - thick + 0.0008, close * 0.95), (under - thick, close * 0.8), (under - thick - 0.0004 * step, close * 0.55), (low + 0.0008, close * 0.45), (low, close * 0.3)]
                }
            }
        };
        let mut sole = Piece { at: vec![], tris: vec![], flat: vec![], edge: vec![], stuff: Stuff::Cloth };
        let mut sole_local = vec![];
        let mut suv = vec![];
        let rows = wall(0.5).len();
        let drop = 6usize;
        for k in 0..m {
            let t = (ring[k].y - z0) / (z1 - z0);
            let w = wall(t);
            let mut down = 0.0;
            for j in 0..rows + drop {
                let (y, o) = w[j.min(rows - 1)];
                let mut q = ring[k] + normal[k] * (o + 0.0008);
                if j >= rows {
                    // the tread closes toward the middle line
                    q.x *= 1.0 - (j + 1 - rows) as f32 / drop as f32;
                }
                let p = Vec3::new(q.x, y, q.y);
                if j > 0 {
                    down += p.distance(sole_local[sole_local.len() - 1]);
                }
                sole.at.push(back(p));
                sole.edge.push(1.0);
                sole_local.push(p);
                suv.push(Vec2::new(total * k as f32 / m as f32, down));
            }
        }
        let all = rows + drop;
        for k in 0..m {
            for j in 0..all - 1 {
                let q = |k: usize, j: usize| ((k % m) * all + j) as u32;
                for t in [[q(k, j), q(k, j + 1), q(k + 1, j + 1)], [q(k, j), q(k + 1, j + 1), q(k + 1, j)]] {
                    let t = if side > 0.0 { [t[0], t[2], t[1]] } else { t };
                    let mut f = t.map(|i| suv[i as usize]);
                    if k + 1 == m {
                        f.iter_mut().filter(|u| u.x < total * 0.5).for_each(|u| u.x += total);
                    }
                    sole.tris.push(t);
                    sole.flat.push(f);
                }
            }
        }
        // --- tongue and laces
        let mut shod = Shod { upper, local, rim: rim_of, sole, sole_local, tongue: None, laces: vec![], eyelets: vec![], long, shoe: *self };
        if let Close::Laces { rows, gap } = self.close {
            let mut t = Piece { at: vec![], tris: vec![], flat: vec![], edge: vec![], stuff: Stuff::Cloth };
            let mut tuv = vec![];
            let pad = 0.002 + self.padding * 0.8;
            let top = self.collar[0].min(collar(0.40 * long) + 0.02) + 0.022;
            // from inside the vamp up the shin
            let mut spine: Vec<&Ring> = rings.iter().filter(|r| { let p = r.at(0.0, 0.0); p.z < throat + 0.035 && p.y < top }).collect();
            spine.dedup_by(|a, b| a.at(0.0, 0.0).distance(b.at(0.0, 0.0)) < 1e-4);
            let across = 18usize;
            let n = spine.len();
            let mut run = 0.0;
            for (i, r) in spine.iter().enumerate() {
                if i > 0 {
                    run += r.at(0.0, 0.0).distance(spine[i - 1].at(0.0, 0.0));
                }
                let up = ((n - 1 - i) as f32 / 5.0).min(1.0);
                for k in 0..=across {
                    let s = k as f32 / across as f32 * 2.0 - 1.0;
                    let half = (gap + 0.017) * (0.80 + 0.20 * (i as f32 / 4.0).min(1.0));
                    let turn = (s * half / r.r[0].max(0.012)).clamp(-1.3, 1.3);
                    let bulge = pad * (1.0 - s.abs().powi(4)) * up.sqrt() - 0.0010;
                    let p = r.at(turn, bulge);
                    t.at.push(back(p));
                    t.edge.push(((1.0 - s.abs()) * half).min(run));
                    tuv.push(Vec2::new(s * half, -run));
                }
            }
            for i in 0..n.saturating_sub(1) {
                for k in 0..across {
                    let q = |i: usize, k: usize| (i * (across + 1) + k) as u32;
                    for f in [[q(i, k), q(i + 1, k), q(i + 1, k + 1)], [q(i, k), q(i + 1, k + 1), q(i, k + 1)]] {
                        let f = if side > 0.0 { f } else { [f[0], f[2], f[1]] };
                        t.tris.push(f);
                        t.flat.push(f.map(|j| tuv[j as usize]));
                    }
                }
            }
            shod.tongue = Some(t.clone());
            // eyelets, evenly from the end of the throat to the collar
            let hole = |f: f32, s: f32| {
                let from = throat - 0.016;
                let here: Vec<(usize, Vec3)> = (first..rings.len()).filter(|i| open[*i][0] < 1.4).map(|i| (i, rings[i].at(0.0, 0.0))).filter(|(_, p)| p.z < from).filter(|(i, _)| [0, 1].iter().all(|e| { let q = rings[*i].at(open[*i][*e] * (1.0 - 2.0 * *e as f32), 0.0); q.y < collar(q.z) - 0.007 && open[*i][*e] > 0.0 })).collect();
                let k = ((1.0 - f) * (here.len().max(1) - 1) as f32) as usize;
                let i = here.get(k)?.0;
                let r = &rings[i];
                let a = open[i][usize::from(s < 0.0)] + 0.0085 / r.r[0].max(0.02);
                let p = r.at(a * s, 0.0016 + 0.0010 + self.ply);
                let q = r.at(a * s, 0.02);
                Some((back(p), (back(q) - back(p)).normalize_or(Vec3::Y)))
            };
            let mut cover = shod.upper.at.clone();
            cover.extend(&t.at);
            let mut faces = shod.upper.tris.clone();
            let k = shod.upper.at.len() as u32;
            faces.extend(t.tris.iter().map(|f| f.map(|i| i + k)));
            let mut n = crate::trim::normals(&cover, &faces);
            // whichever way they were wound, out is away from the last
            let heart = back(Vec3::new(rings[rings.len() / 2].middle.x, 0.045, 0.45 * long));
            cover.iter().zip(&mut n).for_each(|(p, n)| if n.dot(*p - heart) < 0.0 { *n = -*n });
            // laces lie on the outside, not on the lining a leather's thickness under it, nor on
            // the sides of the tongue, which are under the leather too
            let shows = |i: usize| shod.rim.get(i).map_or_else(|| t.edge[i - shod.rim.len()] > 0.012, |r| *r >= 0.0);
            let (cover, n): (Vec<Vec3>, Vec<Vec3>) = cover.into_iter().zip(n).enumerate().filter(|(i, _)| shows(*i)).map(|x| x.1).unzip();
            let lace = |a: Vec3, by: &[Vec3], b: Vec3| strap(&cover, &n, a, by, b, 0.0062, 0.0024);
            // `p`, at least `off` outside
            let clear = |p: Vec3, off: f32| {
                let k = (0..cover.len()).min_by(|i, j| cover[*i].distance_squared(p).total_cmp(&cover[*j].distance_squared(p))).unwrap_or(0);
                p + n[k] * (off - (p - cover[k]).dot(n[k])).max(0.0)
            };
            let hole = |f: f32, s: f32| hole(f, s).map(|(p, d)| (clear(p, 0.0006), d));
            let holes: Vec<Option<[(Vec3, Vec3); 2]>> = (0..rows).map(|k| { let f = k as f32 / (rows - 1).max(1) as f32; Some([hole(f, 1.0)?, hole(f, -1.0)?]) }).collect();
            for (k, h) in holes.iter().enumerate() {
                let Some(h) = h else { continue };
                for (p, d) in h {
                    shod.eyelets.push(eyelet(*p + *d * 0.0004, *d, 0.0036));
                }
                if k == 0 {
                    shod.laces.push(lace(h[0].0 - h[0].1 * 0.001, &[(h[0].0 + h[1].0) * 0.5 + h[0].1 * 0.006], h[1].0 - h[1].1 * 0.001));
                } else if let Some(Some(l)) = holes.get(k - 1) {
                    for s in 0..2 {
                        let (a, b) = (l[s], h[1 - s]);
                        let m = (a.0 + b.0) * 0.5 + (a.1 + b.1) * (0.004 + 0.0012 * s as f32);
                        shod.laces.push(lace(a.0 - a.1 * 0.002, &[m], b.0 - b.1 * 0.001));
                    }
                }
            }
            // the bow: knot, two loops, two ends
            if let Some(Some(h)) = holes.last() {
                let up = (h[0].1 + h[1].1).normalize_or(Vec3::Y);
                let mid = (h[0].0 + h[1].0) * 0.5 + up * (0.004 + pad);
                let low = holes.iter().rev().nth(1).and_then(|h| *h).map_or(mid + front, |h| (h[0].0 + h[1].0) * 0.5);
                let ahead = { let d = low - mid; (d - up * d.dot(up)).normalize_or(front) };
                // the bow of a high shoe hangs down the tongue, not round the shaft
                let o = ahead.cross(up) * if self.collar[0] > 0.10 { 0.55 } else { 1.0 };
                for s in [-1.0f32, 1.0] {
                    let e = h[usize::from((h[0].0 - mid).dot(o) * s < 0.0)];
                    shod.laces.push(lace(e.0, &[], mid));
                    let at = |x: f32, z: f32, y: f32| mid + o * (s * x) + ahead * z + up * y;
                    let ring = |list: &[[f32; 3]]| list.iter().map(|q| clear(at(q[0], q[1], q[2]), 0.0034)).collect::<Vec<_>>();
                    let l = ring(&[[0.012, 0.006, 0.008], [0.030, 0.014, 0.008], [0.041, 0.024, 0.001], [0.037, 0.031, -0.004], [0.022, 0.022, 0.000]]);
                    shod.laces.push(lace(mid, &l, at(0.001, 0.004, 0.002)));
                    let l = ring(&[[0.010, 0.016, 0.004], [0.022, 0.034, -0.002], [0.031, 0.050, -0.010]]);
                    shod.laces.push(lace(mid, &l, clear(at(0.036 + 0.004 * s, 0.066, -0.018), 0.0034)));
                }
                shod.laces.push(strap(&[], &[], mid - ahead * 0.005 + up * 0.002, &[], mid + ahead * 0.005 + up * 0.002, 0.009, 0.0055));
            }
        }
        Some(shod)
    }
}

fn eyelet(at: Vec3, n: Vec3, r: f32) -> Piece {
    let a = n.any_orthonormal_vector();
    let b = n.cross(a);
    let mut o = Piece { at: vec![], tris: vec![], flat: vec![], edge: vec![], stuff: Stuff::Metal };
    let (m, k) = (20usize, 6usize);
    let mut uv = vec![];
    for i in 0..m {
        let (s, c) = (i as f32 / m as f32 * TAU).sin_cos();
        for j in 0..k {
            let (t, u) = (j as f32 / (k - 1) as f32 * PI).sin_cos();
            o.at.push(at + (a * c + b * s) * (r * (0.76 + 0.24 * u)) + n * (0.0009 * t - 0.0002));
            o.edge.push(0.001);
            uv.push(Vec2::new(c, s) * r);
        }
    }
    for i in 0..m {
        for j in 0..k - 1 {
            let q = |i: usize, j: usize| ((i % m) * k + j) as u32;
            for t in [[q(i, j), q(i, j + 1), q(i + 1, j + 1)], [q(i, j), q(i + 1, j + 1), q(i + 1, j)]] {
                o.tris.push(t);
                o.flat.push(t.map(|x| uv[x as usize]));
            }
        }
    }
    o
}

impl Shod {
    /// The panel of the upper at a triangle and the weights in it, and metres to its border.
    #[must_use]
    pub fn panel(&self, tri: usize, b: Vec3) -> (Panel, f32, Vec3) {
        let t = self.upper.tris[tri];
        let p = (0..3).map(|k| self.local[t[k] as usize] * b[k]).sum::<Vec3>();
        let rim = (0..3).map(|k| self.rim[t[k] as usize] * b[k]).sum::<f32>();
        let (w, d) = self.shoe.panel(p, self.long, rim);
        (w, d, p)
    }
}
