// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Sewn clothes in a game. [`Dressed`] takes minutes to hang a suit with every
//! fold; [`Ready`] takes the result and wears it from then on for a fraction of
//! a millisecond.
//!
//! Every garment gets a net of a thousand or so knots, a few centimetres
//! apart. The knots follow the bones they lie on, lag behind, swing and settle,
//! keep their distance from each other, and stay outside the skin and outside
//! the clothes beneath. The drawn cloth, with its folds, collar and buttons,
//! rides on the knots as skin rides on bones, so a graphics card can do that
//! part ([`ReadyCloth::holds`]).
//!
//! ```no_run
//! # use foreplay_people::{Dressed, Motion, Person, ready::Ready};
//! # fn go(person: &Person, dressed: &Dressed) -> Result<(), foreplay_people::PersonError> {
//! let worn = Motion::Idle.pose(&person.anatomy, 0.0); // how they stood when `dressed` had settled
//! let mut clothes = Ready::new(person, &worn, dressed)?;
//! std::fs::write("suit.wear", clothes.to_bytes()).ok(); // the slow part never again
//! for k in 0..600 {
//!     let mats = person.bone_matrices(&Motion::Walk.pose(&person.anatomy, k as f32 / 60.0))?;
//!     let skin = person.skin(&mats);
//!     clothes.step(&mats, &skin, 1.0 / 60.0);
//!     let (at, normals) = clothes.cloths[0].mesh();
//! }
//! # Ok(()) }
//! ```

use crate::person::{Person, PersonError};
use crate::wardrobe::Dressed;
use bevy_math::{Mat3, Quat, Vec3};
use foreplay_anatomy::pose::{Affine, PoseSpec};
use foreplay_drape::trim::{Piece, normals};
use std::collections::{BinaryHeap, HashMap, HashSet};

/// Metres between knots.
const KNOTS: f32 = 0.032;
/// Times a step that the threads pull the knots back together.
const PULLS: usize = 5;

/// Lists of different length, one after the other.
#[derive(Clone, Debug, Default, PartialEq)]
struct Lists {
    from: Vec<u32>,
    all: Vec<u32>,
}

impl Lists {
    fn new(lists: &[Vec<u32>]) -> Self {
        let mut s = Self { from: vec![0], all: Vec::new() };
        for l in lists {
            s.all.extend(l);
            s.from.push(s.all.len() as u32);
        }
        s
    }

    fn of(&self, i: u32) -> &[u32] {
        &self.all[self.from[i as usize] as usize..self.from[i as usize + 1] as usize]
    }
}

/// How the points of a surface hang together.
#[derive(Clone, Debug, Default, PartialEq)]
struct Surface {
    tris: Vec<[u32; 3]>,
    /// Neighbours, and triangles, of each point.
    near: Lists,
    fan: Lists,
}

impl Surface {
    fn new(points: usize, tris: &[[u32; 3]]) -> Self {
        let (mut near, mut fan) = (vec![Vec::new(); points], vec![Vec::new(); points]);
        for (n, t) in tris.iter().enumerate() {
            for k in 0..3 {
                fan[t[k] as usize].push(n as u32);
                for j in [t[(k + 1) % 3], t[(k + 2) % 3]] {
                    if !near[t[k] as usize].contains(&j) {
                        near[t[k] as usize].push(j);
                    }
                }
            }
        }
        Self { tris: tris.to_vec(), near: Lists::new(&near), fan: Lists::new(&fan) }
    }

    /// From `j` over the surface to where it is nearest to `p`.
    fn walk(&self, at: &[Vec3], mut j: u32, p: Vec3, most: usize) -> u32 {
        let mut d = at[j as usize].distance_squared(p);
        for _ in 0..most {
            let was = j;
            for n in self.near.of(was) {
                let e = at[*n as usize].distance_squared(p);
                if e < d {
                    (d, j) = (e, *n);
                }
            }
            if j == was {
                break;
            }
        }
        j
    }

    fn out(&self, at: &[Vec3], j: u32) -> Vec3 {
        let mut n = Vec3::ZERO;
        for t in self.fan.of(j) {
            let [a, b, c] = self.tris[*t as usize].map(|i| at[i as usize]);
            n += (b - a).cross(c - a);
        }
        n.normalize_or(Vec3::Y)
    }
}

/// A knot must stay `gap` metres outside point `on` of the skin (`under` 0) or
/// of the knots of cloth `under` - 1.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Rest {
    knot: u32,
    under: u32,
    on: u32,
    gap: f32,
}

/// One garment, or what is sewn on it, ready to draw.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Part {
    /// Its points in [`ReadyCloth::rest`].
    pub from: u32,
    pub count: u32,
    /// Numbered from `from`.
    pub tris: Vec<[u32; 3]>,
}

/// One garment that is being worn.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ReadyCloth {
    net: Surface,
    /// Pairs of knots and how far they are from each other.
    threads: Vec<([u32; 2], f32)>,
    /// Knots on both sides of a thread, and how near they may come: cloth bends, but not to a point.
    struts: Vec<([u32; 2], f32)>,
    /// Knots where the garment was fitted.
    fitted: Vec<Vec3>,
    outs: Vec<Vec3>,
    /// The bones the knots follow.
    ride: Rider,
    /// 0 lies close, 1 hangs free.
    loose: Vec<f32>,
    rests: Vec<Rest>,
    /// Metres to the hem.
    hem: Vec<f32>,
    /// Drawn points where the garment was fitted, and their normals.
    pub rest: Vec<Vec3>,
    pub rest_normals: Vec<Vec3>,
    /// The knots that carry each drawn point, and how much: four, as for bones.
    pub holds: Vec<([u16; 4], [f32; 4])>,
    /// The garment itself, then its trims.
    pub parts: Vec<Part>,
    at: Vec<Vec3>,
    speed: Vec<Vec3>,
    goal: Vec<Vec3>,
    turn: Vec<Quat>,
}

/// A person's sewn clothes, inner ones first.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ready {
    pub cloths: Vec<ReadyCloth>,
    skin: Surface,
    started: bool,
    body: Vec<Vec3>,
}

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn nearest(at: &[Vec3], p: Vec3, of: impl Fn(usize) -> bool) -> Option<(f32, u32)> {
    let mut best: Option<(f32, u32)> = None;
    for (i, q) in at.iter().enumerate() {
        let d = q.distance_squared(p);
        if best.is_none_or(|b| d < b.0) && of(i) {
            best = Some((d, i as u32));
        }
    }
    best.map(|(d, i)| (d.sqrt(), i))
}

/// The shortest way over the surface from any of `from` (by whose number) to every point within `far`.
fn reach(at: &[Vec3], s: &Surface, from: &[u32], far: f32, done: &mut [(f32, u32)]) {
    #[derive(PartialEq)]
    struct Next(f32, u32);
    impl Eq for Next {}
    impl Ord for Next {
        fn cmp(&self, o: &Self) -> std::cmp::Ordering {
            o.0.total_cmp(&self.0)
        }
    }
    impl PartialOrd for Next {
        fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(o))
        }
    }
    let mut open = BinaryHeap::new();
    for i in from {
        open.push(Next(0.0, *i));
    }
    while let Some(Next(d, i)) = open.pop() {
        if d > done[i as usize].0 {
            continue;
        }
        let who = done[i as usize].1;
        for j in s.near.of(i) {
            let e = d + at[i as usize].distance(at[*j as usize]);
            if e < far && e < done[*j as usize].0 {
                done[*j as usize] = (e, who);
                open.push(Next(e, *j));
            }
        }
    }
}

fn apply(m: &Affine, p: Vec3) -> Vec3 {
    let row = |r: &[f32; 4]| r[0] * p.x + r[1] * p.y + r[2] * p.z + r[3];
    Vec3::new(row(&m[0]), row(&m[1]), row(&m[2]))
}

fn undo(m: &Affine, p: Vec3) -> Vec3 {
    let col = |k: usize| Vec3::new(m[0][k], m[1][k], m[2][k]);
    Mat3::from_cols(col(0), col(1), col(2)).inverse() * (p - col(3))
}

impl Ready {
    /// Takes over the clothes as they hang on `person` standing in `pose`.
    ///
    /// # Errors
    /// As [`Person::pose`].
    pub fn new(person: &Person, pose: &PoseSpec, d: &Dressed) -> Result<Self, PersonError> {
        let mats = person.bone_matrices(pose)?;
        let body: Vec<Vec3> = person.skin(&mats).iter().map(|p| Vec3::from(*p)).collect();
        let mut s = Self { skin: Surface::new(body.len(), person.triangles()), ..Self::default() };
        for w in &d.worn {
            let at = &d.cloth.at[w.point..w.point + w.sewn.at.len()];
            let hem: Vec<f32> = w.sewn.edge.iter().map(|e| e[0]).collect();
            let c = ReadyCloth::new(person, &mats, &body, &s, at, &w.sewn.tris, &hem);
            s.cloths.push(c);
        }
        s.body = body;
        s.leave_out_covered();
        Ok(s)
    }

    /// Cloth well under other cloth is not drawn, and near the edge of what is drawn it lies
    /// deeper, so that a fold of a shirt never looks through the sleeve of a coat.
    fn leave_out_covered(&mut self) {
        for i in 0..self.cloths.len() {
            let (c, over) = self.cloths.split_at_mut(i + 1);
            let c = &mut c[i];
            let covered: Vec<bool> = c.rest.iter().map(|p| {
                over.iter().any(|o| {
                    let hit = nearest(&o.fitted, *p, |_| true);
                    hit.is_some_and(|(d, k)| d < 0.10 && o.hem[k as usize] > 0.045 && (o.fitted[k as usize] - *p).dot(o.outs[k as usize]) > -0.012)
                })
            }).collect();
            for ((p, n), h) in c.rest.iter_mut().zip(&c.rest_normals).zip(&covered) {
                *p -= *n * if *h { 0.007 } else { 0.0 };
            }
            c.parts[0].tris.retain(|t| !t.iter().all(|k| covered[*k as usize]));
        }
    }

    /// Sews `trims` (collars, buttons, pockets: [`crate::closet::Garment::finish`]) on garment `which`.
    pub fn sew_on(&mut self, which: usize, trims: &[Piece]) {
        let c = &mut self.cloths[which];
        let own = c.parts[0].count as usize;
        for t in trims {
            let from = c.rest.len() as u32;
            for (p, n) in t.at.iter().zip(normals(&t.at, &t.tris)) {
                let hold = nearest(&c.rest[..own], *p, |_| true).map_or(([0; 4], [1.0, 0.0, 0.0, 0.0]), |x| c.holds[x.1 as usize]);
                c.rest.push(*p);
                c.rest_normals.push(n);
                c.holds.push(hold);
            }
            c.parts.push(Part { from, count: t.at.len() as u32, tris: t.tris.clone() });
        }
    }

    /// Follows the body for `dt` seconds: the matrices of [`Person::bone_matrices`] and the skin
    /// that [`Person::skin`] makes of them. The first time, after a jump, or with `dt` 0, the
    /// clothes hang at rest there.
    pub fn step(&mut self, mats: &[Affine], skin: &[[f32; 3]], dt: f32) {
        self.body.clear();
        self.body.extend(skin.iter().map(|p| Vec3::from(*p)));
        let fresh = !self.started || dt <= 0.0;
        self.started = true;
        for i in 0..self.cloths.len() {
            let (under, rest) = self.cloths.split_at_mut(i);
            rest[0].step(mats, &self.skin, &self.body, under, fresh, dt.min(1.0 / 30.0));
        }
    }

    /// Skin that is well under the clothes and need not be drawn, per point.
    #[must_use]
    pub fn covers(&self, person: &Person, fitted_skin: &[[f32; 3]]) -> Vec<bool> {
        let at: Vec<Vec3> = fitted_skin.iter().map(|p| Vec3::from(*p)).collect();
        let mut hidden = vec![false; at.len()];
        for c in &self.cloths {
            for (i, (k, n)) in c.fitted.iter().zip(&c.outs).enumerate() {
                if c.hem[i] < 0.055 {
                    continue;
                }
                for (j, p) in at.iter().enumerate() {
                    let to = *k - *p;
                    // an arm that hangs beside a shirt is not under it
                    let same = || (0..4).any(|a| person.body.weights[j][a] > 0.3 && (0..4).any(|b| c.ride.shares[i][b] > 0.1 && c.ride.bones[i][b] == person.body.bones[j][a]));
                    if !hidden[j] && to.length_squared() < 0.042 * 0.042 && to.dot(*n) > -0.002 && same() {
                        hidden[j] = true;
                    }
                }
            }
        }
        hidden
    }
}

impl ReadyCloth {
    fn new(person: &Person, mats: &[Affine], body: &[Vec3], worn: &Ready, at: &[Vec3], tris: &[[u32; 3]], hem: &[f32]) -> Self {
        let fine = Surface::new(at.len(), tris);
        // Knots: first along the hems, which show most, then everywhere.
        let mut order: Vec<u32> = (0..at.len() as u32).collect();
        order.sort_by_key(|i| (hem[*i as usize] > 0.004, i.wrapping_mul(2_654_435_761)));
        let mut done = vec![(f32::MAX, u32::MAX); at.len()];
        let mut knots: Vec<u32> = Vec::new();
        for i in order {
            if done[i as usize].0 == f32::MAX {
                done[i as usize] = (0.0, knots.len() as u32);
                knots.push(i);
                reach(at, &fine, &[i], KNOTS, &mut done);
            }
        }
        let own: Vec<u32> = done.iter().map(|d| d.1).collect();
        let fitted: Vec<Vec3> = knots.iter().map(|i| at[*i as usize]).collect();
        // Where three knots meet there is a triangle of the net.
        let mut seen = HashSet::new();
        let mut net = Vec::new();
        let mut threads = HashSet::new();
        for t in tris {
            let k = t.map(|i| own[i as usize]);
            for (a, b) in [(k[0], k[1]), (k[1], k[2]), (k[2], k[0])] {
                if a != b {
                    threads.insert([a.min(b), a.max(b)]);
                }
            }
            if k[0] != k[1] && k[1] != k[2] && k[0] != k[2] {
                let mut s = k;
                s.sort_unstable();
                if seen.insert(s) {
                    net.push(k);
                }
            }
        }
        let mut threads: Vec<[u32; 2]> = threads.into_iter().collect();
        threads.sort_unstable();
        let mut near = vec![Vec::new(); knots.len()];
        for [a, b] in &threads {
            near[*a as usize].push(*b);
            near[*b as usize].push(*a);
        }
        let net = Surface { near: Lists::new(&near), ..Surface::new(knots.len(), &net) };
        let mut sides: HashMap<[u32; 2], Vec<u32>> = HashMap::new();
        for t in &net.tris {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                sides.entry([a.min(b), a.max(b)]).or_default().push(t[(k + 2) % 3]);
            }
        }
        let mut struts: Vec<([u32; 2], f32)> = sides.values().filter(|s| s.len() == 2 && s[0] != s[1]).map(|s| ([s[0].min(s[1]), s[0].max(s[1])], 0.80 * fitted[s[0] as usize].distance(fitted[s[1] as usize]))).collect();
        struts.sort_by_key(|s| s.0);
        let fine_out = normals(at, tris);
        let outs: Vec<Vec3> = knots.iter().map(|i| fine_out[*i as usize]).collect();

        // What lies beneath, and how far.
        let crotch = foreplay_anatomy::pose::bone_index(&person.anatomy, "femur.L").map_or(0.8, |i| {
            let h = person.anatomy.bones()[i].head;
            apply(&mats[i], Vec3::from([h[0], h[1], h[2]])).y - 0.07
        });
        let mut rests = Vec::new();
        let mut far = Vec::with_capacity(knots.len());
        let mut on = Vec::with_capacity(knots.len());
        for (i, p) in fitted.iter().enumerate() {
            let mut rest = |under: usize, points: &[Vec3], s: &Surface, hit: Option<(f32, u32)>, most: f32| {
                if let Some((d, j)) = hit.filter(|h| h.0 < most) {
                    let off = (*p - points[j as usize]).dot(s.out(points, j));
                    rests.push(Rest { knot: i as u32, under: under as u32, on: j, gap: off.min(0.012) });
                    let _ = d;
                }
            };
            let first = nearest(body, *p, |_| true);
            rest(0, body, &worn.skin, first, 0.30);
            // Between the legs either can come and push.
            if p.y < crotch && p.x.abs() < 0.30 {
                let side = first.is_some_and(|h| body[h.1 as usize].x > 0.0);
                rest(0, body, &worn.skin, nearest(body, *p, |j| (body[j].x > 0.0) != side && body[j].y < crotch), 0.30);
            }
            for (u, c) in worn.cloths.iter().enumerate() {
                rest(u + 1, &c.fitted, &c.net, nearest(&c.fitted, *p, |_| true), 0.05);
            }
            let (d, j) = first.unwrap_or((0.0, 0));
            far.push(d);
            on.push(j);
        }

        // Cloth that lies on a limb goes with it; what hangs free goes with the cloth it hangs from.
        let mut shares: Vec<HashMap<u32, f32>> = on.iter().map(|j| {
            let (b, w) = (person.body.bones[*j as usize], person.body.weights[*j as usize]);
            let mut m = HashMap::new();
            (0..4).filter(|k| w[*k] > 0.0).for_each(|k| *m.entry(b[k]).or_insert(0.0) += w[k]);
            m
        }).collect();
        // A skirt spans from leg to leg, hangs from the hips, and the legs only push it.
        let skirt = net.tris.iter().any(|t| { let p = t.iter().map(|k| fitted[*k as usize]).sum::<Vec3>() / 3.0; p.y < crotch - 0.03 && p.x.abs() < 0.015 });
        let sure: Vec<f32> = far.iter().zip(&fitted).map(|(d, p)| {
            let hangs = if skirt { smooth((crotch + 0.13 - p.y) / 0.12) } else { 0.0 };
            (1.0 - 0.96 * smooth((d - 0.018) / 0.07)) * (1.0 - 0.97 * hangs)
        }).collect();
        let first = shares.clone();
        for round in 0..90 {
            shares = (0..knots.len()).map(|i| {
                let ns = net.near.of(i as u32);
                // at first also evened out where it lies close
                let keep = if round < 5 { sure[i] * 0.5 } else { sure[i] };
                let mut m: HashMap<u32, f32> = HashMap::new();
                let (mine, from) = if round < 5 { (&shares[i], &shares) } else { (&first[i], &shares) };
                mine.iter().for_each(|(b, w)| *m.entry(*b).or_insert(0.0) += w * keep);
                let mut all = 0.0;
                ns.iter().for_each(|j| all += sure[*j as usize] + 0.02);
                for j in ns {
                    let k = (1.0 - keep) * (sure[*j as usize] + 0.02) / all;
                    from[*j as usize].iter().for_each(|(b, w)| *m.entry(*b).or_insert(0.0) += w * k);
                }
                m
            }).collect();
        }
        let mut ride = Rider::default();
        shares.iter().zip(&fitted).for_each(|(m, p)| ride.hang(m, *p, mats));
        let mut loose: Vec<f32> = far.iter().map(|d| smooth((d - 0.008) / 0.055)).collect();
        for _ in 0..4 {
            loose = (0..loose.len()).map(|i| {
                let ns = net.near.of(i as u32);
                0.5 * loose[i] + 0.5 * ns.iter().map(|j| loose[*j as usize]).sum::<f32>() / ns.len().max(1) as f32
            }).collect();
        }

        // The drawn points hang on the knots round them.
        let holds = at.iter().zip(&own).map(|(p, k)| {
            let mut l: Vec<(f32, u32)> = std::iter::once(k).chain(net.near.of(*k)).map(|j| ((1.0 - fitted[*j as usize].distance(*p) / (2.0 * KNOTS)).max(0.0).powi(3), *j)).collect();
            l.sort_by(|a, b| b.0.total_cmp(&a.0));
            if l[0].0 <= 0.0 {
                l[0] = (1.0, *k);
            }
            // the fifth fades out, so that nothing jumps from one point to the next
            let least = l.get(4).map_or(0.0, |x| x.0);
            l.iter_mut().for_each(|x| x.0 -= least * 0.999);
            l.resize(4, (0.0, 0));
            let all: f32 = l.iter().map(|x| x.0).sum();
            ([0, 1, 2, 3].map(|j| l[j].1 as u16), [0, 1, 2, 3].map(|j| l[j].0 / all))
        }).collect();
        let n = knots.len();
        Self {
            net,
            threads: threads.into_iter().map(|e| (e, fitted[e[0] as usize].distance(fitted[e[1] as usize]))).collect(),
            struts,
            outs,
            ride,
            loose,
            rests,
            hem: knots.iter().map(|i| hem[*i as usize]).collect(),
            rest: at.to_vec(),
            rest_normals: fine_out,
            holds,
            parts: vec![Part { from: 0, count: at.len() as u32, tris: tris.to_vec() }],
            at: fitted.clone(),
            goal: fitted.clone(),
            fitted,
            speed: vec![Vec3::ZERO; n],
            turn: vec![Quat::IDENTITY; n],
        }
    }

    fn step(&mut self, mats: &[Affine], skin: &Surface, body: &[Vec3], under: &[Self], fresh: bool, dt: f32) {
        let was = std::mem::take(&mut self.goal);
        self.goal = self.ride.on(mats);
        let jump = was.iter().zip(&self.goal).step_by(7).any(|(a, b)| a.distance_squared(*b) > 0.35 * 0.35);
        let fresh = fresh || jump;
        let before = self.at.clone();
        for i in 0..self.at.len() {
            let g = self.goal[i];
            if fresh {
                self.at[i] = g;
                continue;
            }
            // Close cloth is dragged along, free cloth swings.
            let w = std::f32::consts::TAU * (13.0 * (1.0 - self.loose[i]).powi(2) + 1.7);
            let k = 2.0 * 0.32 * w;
            // most of the drag is by the cloth round it, a little by the air
            let with = (g - was[i]) / dt * 0.93;
            let v = self.speed[i] + ((g - self.at[i]) * w * w + (with - self.speed[i]) * k) * dt / (1.0 + k * dt + w * w * dt * dt);
            self.at[i] += v * dt;
        }
        for round in 0..PULLS {
            for ([a, b], long) in &self.threads {
                let (a, b) = (*a as usize, *b as usize);
                let d = self.at[b] - self.at[a];
                let l = d.length().max(1e-6);
                // cloth does not stretch, but gives way when pushed together
                let k = if l > *long { 0.5 } else { 0.20 };
                let m = d * (k * (l - long) / l);
                self.at[a] += m;
                self.at[b] -= m;
            }
            for ([a, b], least) in &self.struts {
                let (a, b) = (*a as usize, *b as usize);
                let d = self.at[b] - self.at[a];
                let l = d.length().max(1e-6);
                if l < *least {
                    let m = d * (0.35 * (l - least) / l);
                    self.at[a] += m;
                    self.at[b] -= m;
                }
            }
            if round % 2 == 0 {
                for r in &mut self.rests {
                    let p = self.at[r.knot as usize];
                    let (s, points) = if r.under == 0 { (skin, body) } else { let c = &under[r.under as usize - 1]; (&c.net, c.at.as_slice()) };
                    if round == 0 {
                        r.on = s.walk(points, r.on, p, if fresh { 60 } else { 4 });
                    }
                    let q = points[r.on as usize];
                    if q.distance_squared(p) > 0.09 * 0.09 {
                        continue;
                    }
                    let n = s.out(points, r.on);
                    self.at[r.knot as usize] += n * (r.gap - (p - q).dot(n)).clamp(0.0, 0.05);
                }
            }
        }
        for i in 0..self.at.len() {
            self.speed[i] = if fresh { Vec3::ZERO } else { ((self.at[i] - before[i]) / dt).clamp_length_max(12.0) };
        }
        // How each knot has turned (Müller et al. 2016), from where its neighbours are now.
        for i in 0..self.at.len() {
            let mut a = [Vec3::ZERO; 3];
            let mut size = 0.0;
            let mut add = |now: Vec3, then: Vec3| {
                a[0] += now * then.x;
                a[1] += now * then.y;
                a[2] += now * then.z;
            };
            for j in self.net.near.of(i as u32) {
                let then = self.fitted[*j as usize] - self.fitted[i];
                size += then.length_squared();
                add(self.at[*j as usize] - self.at[i], then);
            }
            add(self.net.out(&self.at, i as u32) * size * 0.5, self.net.out(&self.fitted, i as u32));
            let mut q = if fresh { Quat::IDENTITY } else { self.turn[i] };
            for _ in 0..if fresh { 24 } else { 2 } {
                let r = Mat3::from_quat(q);
                let w = r.x_axis.cross(a[0]) + r.y_axis.cross(a[1]) + r.z_axis.cross(a[2]);
                let w = w / ((r.x_axis.dot(a[0]) + r.y_axis.dot(a[1]) + r.z_axis.dot(a[2])).abs() + 1e-9);
                q = (Quat::from_scaled_axis(w) * q).normalize();
            }
            self.turn[i] = q;
        }
    }

    /// How many knots do the work.
    #[must_use]
    pub fn knots(&self) -> usize {
        self.at.len()
    }

    /// What each knot does to the drawn points it holds: for skinning on a graphics card with
    /// [`Self::rest`] and [`Self::holds`].
    #[must_use]
    pub fn moves(&self) -> Vec<Affine> {
        (0..self.at.len()).map(|i| {
            let r = Mat3::from_quat(self.turn[i]);
            let t = self.at[i] - r * self.fitted[i];
            [0, 1, 2].map(|k| [r.x_axis[k], r.y_axis[k], r.z_axis[k], t[k]])
        }).collect()
    }

    /// Points and normals of all [`Self::parts`] as they are worn now.
    #[must_use]
    pub fn mesh(&self) -> (Vec<Vec3>, Vec<Vec3>) {
        let moves: Vec<(Mat3, Vec3)> = (0..self.at.len()).map(|i| {
            let r = Mat3::from_quat(self.turn[i]);
            (r, self.at[i] - r * self.fitted[i])
        }).collect();
        self.rest.iter().zip(&self.rest_normals).zip(&self.holds).map(|((p, n), (k, w))| {
            let (mut r, mut t) = (Mat3::ZERO, Vec3::ZERO);
            for j in 0..4 {
                let m = &moves[k[j] as usize];
                r += m.0 * w[j];
                t += m.1 * w[j];
            }
            (r * *p + t, (r * *n).normalize_or(Vec3::Y))
        }).unzip()
    }
}

/// Numbers, one after the other.
trait Kept: Sized {
    fn put(&self, to: &mut Vec<u8>);
    fn get(from: &mut &[u8]) -> Option<Self>;
}

macro_rules! kept_number {
    ($($t:ty),*) => {$(impl Kept for $t {
        fn put(&self, to: &mut Vec<u8>) { to.extend(self.to_le_bytes()); }
        fn get(from: &mut &[u8]) -> Option<Self> {
            let (a, b) = from.split_first_chunk()?;
            *from = b;
            Some(<$t>::from_le_bytes(*a))
        }
    })*};
}
kept_number!(u16, u32, f32);

macro_rules! kept_struct {
    ($($t:ident { $($f:ident),* }),*) => {$(impl Kept for $t {
        fn put(&self, to: &mut Vec<u8>) { $(self.$f.put(to);)* }
        fn get(from: &mut &[u8]) -> Option<Self> { Some(Self { $($f: Kept::get(from)?,)* ..Default::default() }) }
    })*};
}
kept_struct!(Lists { from, all }, Surface { tris, near, fan }, Rest { knot, under, on, gap }, Part { from, count, tris }, Rider { bones, shares, from_bones }, ReadyCloth { net, threads, struts, fitted, outs, ride, loose, rests, hem, rest, rest_normals, holds, parts });

impl Default for Rest {
    fn default() -> Self {
        Self { knot: 0, under: 0, on: 0, gap: 0.0 }
    }
}

impl Kept for Vec3 {
    fn put(&self, to: &mut Vec<u8>) {
        self.to_array().put(to);
    }
    fn get(from: &mut &[u8]) -> Option<Self> {
        <[f32; 3]>::get(from).map(Self::from_array)
    }
}

impl<T: Kept, const N: usize> Kept for [T; N] {
    fn put(&self, to: &mut Vec<u8>) {
        self.iter().for_each(|x| x.put(to));
    }
    fn get(from: &mut &[u8]) -> Option<Self> {
        let v: Vec<T> = (0..N).map(|_| T::get(from)).collect::<Option<_>>()?;
        v.try_into().ok()
    }
}

impl<A: Kept, B: Kept> Kept for (A, B) {
    fn put(&self, to: &mut Vec<u8>) {
        self.0.put(to);
        self.1.put(to);
    }
    fn get(from: &mut &[u8]) -> Option<Self> {
        Some((A::get(from)?, B::get(from)?))
    }
}

impl<T: Kept> Kept for Vec<T> {
    fn put(&self, to: &mut Vec<u8>) {
        (self.len() as u32).put(to);
        self.iter().for_each(|x| x.put(to));
    }
    fn get(from: &mut &[u8]) -> Option<Self> {
        (0..u32::get(from)?).map(|_| T::get(from)).collect()
    }
}

/// Shoes, or anything else stiff that was made on the standing person: rides on the bones.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Rider {
    bones: Vec<[u32; 4]>,
    shares: Vec<[f32; 4]>,
    from_bones: Vec<[Vec3; 4]>,
}

impl Rider {
    /// `at` where the points are on `person` in `pose`.
    ///
    /// # Errors
    /// As [`Person::pose`].
    pub fn new(person: &Person, pose: &PoseSpec, at: &[Vec3]) -> Result<Self, PersonError> {
        let mats = person.bone_matrices(pose)?;
        let skin: Vec<Vec3> = person.skin(&mats).iter().map(|p| Vec3::from(*p)).collect();
        let (mut s, wide) = (Self::default(), 0.030f32);
        let (low, high) = at.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
        let round: Vec<(usize, Vec3)> = skin.iter().copied().enumerate().filter(|(_, q)| q.cmpge(low - 0.06).all() && q.cmple(high + 0.06).all()).collect();
        for p in at {
            let first = round.iter().map(|q| q.1.distance_squared(*p)).fold(f32::MAX, f32::min).sqrt();
            // a sole does not bend over one toe but over all
            let mut m: HashMap<u32, f32> = HashMap::new();
            for (j, q) in &round {
                let j = *j;
                let d = q.distance(*p) - first;
                if d < wide {
                    let k = (1.0 - d / wide).powi(2);
                    (0..4).for_each(|i| *m.entry(person.body.bones[j][i]).or_insert(0.0) += k * person.body.weights[j][i]);
                }
            }
            s.hang(&m, *p, &mats);
        }
        Ok(s)
    }

    fn hang(&mut self, m: &HashMap<u32, f32>, p: Vec3, mats: &[Affine]) {
        let mut l: Vec<(u32, f32)> = m.iter().map(|(b, w)| (*b, *w)).collect();
        l.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        l.resize(4, (0, 0.0));
        let all: f32 = l.iter().map(|x| x.1).sum::<f32>().max(1e-6);
        let b = [0, 1, 2, 3].map(|k| l[k].0);
        self.bones.push(b);
        self.shares.push([0, 1, 2, 3].map(|k| l[k].1 / all));
        self.from_bones.push(b.map(|b| undo(&mats[b as usize], p)));
    }

    /// Where the points are for the matrices of [`Person::bone_matrices`].
    #[must_use]
    pub fn on(&self, mats: &[Affine]) -> Vec<Vec3> {
        (0..self.bones.len()).map(|i| (0..4).map(|k| apply(&mats[self.bones[i][k] as usize], self.from_bones[i][k]) * self.shares[i][k]).sum()).collect()
    }
}

const MARK: &[u8; 8] = b"fpwear01";

impl Ready {
    /// Fitted clothes as a file. They fit this person only.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = MARK.to_vec();
        self.skin.put(&mut b);
        self.cloths.put(&mut b);
        b
    }

    /// The other way; `None` when the file is something else or cut short.
    #[must_use]
    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        let mut b = b.strip_prefix(MARK)?;
        let skin = Surface::get(&mut b)?;
        let mut cloths = Vec::<ReadyCloth>::get(&mut b)?;
        let points = skin.near.from.len().checked_sub(1)?;
        for (i, c) in cloths.iter_mut().enumerate() {
            let n = c.fitted.len();
            let ok = c.net.near.from.len() == n + 1 && c.net.fan.from.len() == n + 1
                && [c.outs.len(), c.ride.bones.len(), c.ride.shares.len(), c.ride.from_bones.len(), c.loose.len(), c.hem.len()].iter().all(|l| *l == n)
                && c.rest.len() == c.holds.len() && c.rest.len() == c.rest_normals.len()
                && c.holds.iter().all(|h| h.0.iter().all(|k| usize::from(*k) < n))
                && c.rests.iter().all(|r| (r.knot as usize) < n && r.under as usize <= i && (r.under > 0 || (r.on as usize) < points));
            if !ok {
                return None;
            }
            c.at.clone_from(&c.fitted);
            c.goal.clone_from(&c.fitted);
            c.speed = vec![Vec3::ZERO; n];
            c.turn = vec![Quat::IDENTITY; n];
        }
        Some(Self { cloths, skin, ..Self::default() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Motion, PersonRecipe};
    use crate::wardrobe::Cut;
    use foreplay_drape::{Fabric, Style};

    #[test]
    fn a_shirt_walks_along_and_comes_back_from_a_file() {
        let p = Person::new(&PersonRecipe::man(1, 1.79, 77.0)).unwrap();
        let mut d = Dressed::new(&p).unwrap();
        d.put_on(Cut::Shirt, &Style { ease: 0.16, length: 0.5, sleeve: 0.4, flare: 0.0, edge: 0.04 }, &Fabric::JERSEY);
        let stood = Motion::Idle.pose(&p.anatomy, 0.0);
        for k in 0..30 {
            d.step(&p.pose(&Dressed::towards(&stood, (k + 1) as f32 / 30.0)).unwrap(), 1.0 / 60.0);
        }
        let mut worn = Ready::new(&p, &stood, &d).unwrap();
        let mut again = Ready::from_bytes(&worn.to_bytes()).expect("kept");
        assert!(Ready::from_bytes(&worn.to_bytes()[..900]).is_none(), "half a file is no shirt");
        for k in 0..90 {
            let mats = p.bone_matrices(&Motion::Walk.pose(&p.anatomy, k as f32 / 60.0)).unwrap();
            let skin = p.skin(&mats);
            worn.step(&mats, &skin, 1.0 / 60.0);
            again.step(&mats, &skin, 1.0 / 60.0);
            let body: Vec<Vec3> = skin.iter().map(|p| Vec3::from(*p)).collect();
            let far = worn.cloths[0].at.iter().map(|q| nearest(&body, *q, |_| true).map_or(1.0, |n| n.0)).fold(0.0, f32::max);
            assert!(far < 0.20, "step {k}: {far} m from the skin");
        }
        let (a, n) = worn.cloths[0].mesh();
        assert!(a.iter().chain(&n).all(|p| p.is_finite()));
        assert_eq!(a, again.cloths[0].mesh().0);
    }
}
