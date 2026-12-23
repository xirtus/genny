// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Grows new clips from one steady gait: starts, stops, turns and other
//! speeds that nobody recorded.
//!
//! A gait clip is a body moving along a path plus feet standing at places.
//! [`Gait::grow`] plans a new path ([`Plan`]), puts the footprints where the
//! new path needs them, and moves each foot from print to print with the
//! recorded swing. The body rides the path, leans into turns, looks where it
//! is going, and leg IK joins the two. Planted feet cannot slide, because
//! each stance is one rigid move of the recorded stance.

use crate::database::ground_track;
use crate::ik::two_bone;
use crate::skeleton::{Clip, Globals, Rig, Skeleton, wrap_pi, yaw_of, yaw_quat};
use bevy_math::{Quat, Vec3};

/// One turn on the way.
#[derive(Clone, Copy, Debug)]
pub struct Turn {
    /// Seconds after the start of the plan.
    pub at: f32,
    pub seconds: f32,
    /// Positive = to the character's left.
    pub degrees: f32,
    /// Speed kept in the middle of the turn, 0..1.
    pub slow_to: f32,
}

/// What a grown clip does.
#[derive(Clone, Debug)]
pub struct Plan {
    pub seconds: f32,
    /// Begin standing and step off / end standing.
    pub from_stand: bool,
    pub to_stand: bool,
    /// Speed as a share of the recorded gait's.
    pub speed: f32,
    pub turns: Vec<Turn>,
    /// Where in the gait to begin, in steps (0 or 1: which foot goes first).
    pub first_step: usize,
}

impl Default for Plan {
    fn default() -> Self {
        Self { seconds: 3.0, from_stand: false, to_stand: false, speed: 1.0, turns: vec![], first_step: 0 }
    }
}

/// Seconds of standing kept before a start and after a stop.
const STAND_IN: f32 = 0.35;
const STAND_OUT: f32 = 1.6;
/// The body begins to move this long before the first foot lifts.
const ANTICIPATE: f32 = 0.22;

/// A foot standing still, in source frames `from..=to`.
#[derive(Clone, Copy, Debug)]
struct Stance {
    from: usize,
    to: usize,
}

impl Stance {
    fn mid(&self) -> usize {
        (self.from + self.to) / 2
    }
}

/// A steady gait (and a stand) to grow clips from.
pub struct Gait<'a> {
    skel: &'a Skeleton,
    rig: Rig,
    clip: Clip,
    stand: &'a Clip,
    path: Vec<Vec3>,
    heading: Vec<f32>,
    globals: Vec<Globals>,
    stances: [Vec<Stance>; 2],
    /// Steady part of the clip, source frames.
    steady: (usize, usize),
}

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Rigid move of a recorded stance to its new print.
#[derive(Clone, Copy, Debug)]
struct Print {
    src: Vec3,
    dst: Vec3,
    yaw: f32,
}

impl Print {
    fn apply(&self, p: Vec3) -> Vec3 {
        self.dst + yaw_quat(self.yaw) * (p - self.src)
    }
}

/// One planned output frame.
#[derive(Clone, Copy, Debug)]
struct Beat {
    /// Source frame (fractional).
    u: f32,
    pos: Vec3,
    yaw: f32,
    speed: f32,
    /// 1 = gait, 0 = stand.
    alive: f32,
}

impl<'a> Gait<'a> {
    /// `clip` should hold one steady gait, straight ahead: a few seconds, or
    /// a stride or two that can be repeated. `None` when no steady steps are
    /// found.
    pub fn new(skel: &'a Skeleton, clip: &Clip, stand: &'a Clip) -> Option<Self> {
        let long = Self::analyse(skel, clip.clone(), stand)?;
        if (long.steady.1 - long.steady.0) as f32 > clip.fps * 4.5 {
            return Some(long);
        }
        let gait = Self::analyse(skel, long.repeat(6.5)?, stand)?;
        (gait.steps().len() >= 6).then_some(gait)
    }

    /// The best single stride of the steady part, played over and over.
    fn repeat(&self, seconds: f32) -> Option<Clip> {
        let c = &self.clip;
        let fps = c.fps;
        // A little of the speeding up and slowing down may join in, or a
        // short run has no whole stride to offer.
        let more = (fps * 0.5) as usize;
        let (lo, hi) = (self.steady.0.saturating_sub(more), (self.steady.1 + more / 2).min(c.len() - 2));
        let feature = |i: usize| -> Vec<Vec3> {
            let inv = yaw_quat(self.heading[i]).inverse();
            let at = |i: usize, j: usize| inv * (self.globals[i].pos[j] - self.path[i]);
            // Pose and speed of every joint, so arms and legs both match.
            (0..self.skel.len()).flat_map(|j| [at(i, j), (self.globals[i + 1].pos[j] - self.globals[i].pos[j]) * 4.0]).collect()
        };
        let (short, long) = ((fps * 0.45) as usize, (fps * 1.4) as usize);
        const FADE: usize = 5;
        let mut best = (f32::INFINITY, 0, 0);
        for a in lo.max(FADE)..hi {
            let fa = feature(a);
            for b in a + short..(a + long).min(hi).min(c.len() - 1) {
                let cost: f32 = fa.iter().zip(feature(b)).map(|(x, y)| (*x - y).length_squared()).sum();
                if cost < best.0 {
                    best = (cost, a, b);
                }
            }
        }
        let (_, a, b) = best;
        if b == 0 {
            return None;
        }
        // Straight ahead along +Z, one stride further each time.
        let turn = yaw_quat(-self.heading[(a + b) / 2]);
        let local = |i: usize| (turn * (c.root[i] - self.path[a]), turn);
        let stride = turn * (self.path[b] - self.path[a]);
        let mut out = Clip { fps, root: vec![], rot: vec![] };
        for i in 0..(seconds * fps) as usize {
            let (lap, k) = (i / (b - a), i % (b - a));
            let left = b - a - k;
            // The last frames ease into the frames before the first.
            let w = if left <= FADE { 1.0 - left as f32 / (FADE + 1) as f32 } else { 0.0 };
            let (p0, p1) = (local(a + k).0, local(a - left.min(a)).0 + stride);
            let mut rot: Vec<Quat> = c.rot[a + k].clone();
            if w > 0.0 {
                rot = rot.iter().zip(&c.rot[a - left]).map(|(x, y)| x.slerp(*y, w)).collect();
            }
            rot[0] = turn * rot[0];
            let p = if w > 0.0 { p0.lerp(p1, w) } else { p0 };
            out.root.push(p + Vec3::new(stride.x, 0.0, stride.z) * lap as f32);
            out.rot.push(rot);
        }
        Some(out)
    }

    fn analyse(skel: &'a Skeleton, clip: Clip, stand: &'a Clip) -> Option<Self> {
        let rig = Rig::detect(skel)?;
        let (path, heading) = ground_track(skel, &clip, clip.fps * 0.4);
        let n = clip.len();
        let speed: Vec<f32> = path.windows(2).map(|w| (w[1] - w[0]).length()).collect();
        let mut sorted = speed.clone();
        sorted.sort_by(f32::total_cmp);
        let usual = sorted.get(sorted.len() * 3 / 4).copied().unwrap_or(0.0);
        // Longest run near the usual speed, away from the clip's ends (the
        // smoothing is one-sided there).
        let pad = (clip.fps * 0.5) as usize;
        let mut steady = (0, 0);
        let mut begin = None;
        for i in pad..n.saturating_sub(pad) {
            if speed[i] > usual * 0.85 && speed[i] < usual * 1.2 {
                let b = *begin.get_or_insert(i);
                if i - b > steady.1 - steady.0 {
                    steady = (b, i);
                }
            } else {
                begin = None;
            }
        }
        let globals: Vec<Globals> = clip.rot.iter().zip(&clip.root).map(|(r, p)| {
            let mut g = Globals::default();
            skel.fk(*p, r, &mut g);
            g
        }).collect();
        // A foot stands when toe or ankle is low and nearly still; a runner's
        // foot is on the floor so briefly that "nearly" grows with speed.
        let still = (usual * 0.2).max(0.45 / clip.fps);
        let low = |j: usize| {
            let mut y: Vec<f32> = globals.iter().map(|g| g.pos[j].y).collect();
            y.sort_by(f32::total_cmp);
            y[y.len() / 20] + 0.05
        };
        let mut stances: [Vec<Stance>; 2] = Default::default();
        for (list, leg) in stances.iter_mut().zip(rig.legs) {
            let joints = [leg.ankle, leg.toe].map(|j| (j, low(j)));
            for i in 0..n {
                let (a, b) = (i.saturating_sub(1), (i + 1).min(n - 1));
                let rests = |(j, low): (usize, f32)| globals[i].pos[j].y < low && (globals[b].pos[j] - globals[a].pos[j]).length() < still * (b - a) as f32;
                if !joints.into_iter().any(rests) {
                    continue;
                }
                match list.last_mut() {
                    Some(s) if i - s.to <= 3 => s.to = i,
                    _ => list.push(Stance { from: i, to: i }),
                }
            }
            // A sprinter's foot stands for only two or three frames.
            let least = if usual * clip.fps > 5.0 { 1 } else { 2 };
            list.retain(|s| s.to - s.from >= least);
        }
        Some(Self { skel, rig, clip, stand, path, heading, globals, stances, steady })
    }

    /// Metres per second of the recorded gait.
    pub fn speed(&self) -> f32 {
        let (a, b) = self.steady;
        (self.path[b] - self.path[a]).length() / (b - a).max(1) as f32 * self.clip.fps
    }

    /// Foot lifts in the steady part: (source frame, foot).
    fn steps(&self) -> Vec<(usize, usize)> {
        let (a, b) = self.steady;
        let mut v: Vec<(usize, usize)> = (0..2).flat_map(|k| self.stances[k].iter().map(move |s| (s.to, k))).filter(|s| s.0 >= a && s.0 < b).collect();
        v.sort();
        v
    }

    fn sample<T>(&self, u: f32, f: impl Fn(usize) -> T, mix: impl Fn(T, T, f32) -> T) -> T {
        let i = (u.max(0.0) as usize).min(self.clip.len() - 1);
        let j = (i + 1).min(self.clip.len() - 1);
        mix(f(i), f(j), (u - i as f32).clamp(0.0, 1.0))
    }

    /// Times and path of the new clip; also the time the last foot lands
    /// when it ends standing.
    fn beats(&self, plan: &Plan) -> Option<Vec<Beat>> {
        let fps = self.clip.fps;
        let steps = self.steps();
        let first = *steps.get(plan.first_step)?;
        let u0 = first.0 as f32;
        let lift = if plan.from_stand { STAND_IN } else { 0.0 };
        // When stopping, the gait ends as a swinging foot lands.
        let walk_until = plan.seconds;
        let speed_at = |t: f32| {
            let mut s = plan.speed;
            if plan.from_stand {
                s *= smooth((t - lift + ANTICIPATE) / 1.0);
            }
            if plan.to_stand {
                s *= smooth((walk_until + 0.12 - t) / 0.95);
            }
            for turn in &plan.turns {
                let x = (t - turn.at) / turn.seconds;
                if (-0.25..1.25).contains(&x) {
                    s *= 1.0 - (1.0 - turn.slow_to) * smooth((x + 0.25) / 0.6) * smooth((1.25 - x) / 0.6);
                }
            }
            s
        };
        let yaw_at = |t: f32| plan.turns.iter().map(|w| w.degrees.to_radians() * smooth((t - w.at) / w.seconds)).sum::<f32>();
        let total = plan.seconds + if plan.to_stand { STAND_OUT } else { 0.0 };
        // Natural cadence falls a little when steps get short.
        let rate = |s: f32| 0.82 + 0.18 * s.min(1.0) + 0.25 * (s - 1.0).max(0.0);
        // A stop must end on a foot landing: stretch time a little to fit.
        let stretch = if plan.to_stand {
            let mut u = u0;
            for i in 0..(plan.seconds * fps) as usize {
                let t = i as f32 / fps;
                if t >= lift {
                    u += rate(speed_at(t));
                }
            }
            let land = self.stances.iter().flatten().map(|s| s.from as f32).min_by(|a, b| (a - u).abs().total_cmp(&(b - u).abs()))?;
            (land - u0) / (u - u0)
        } else {
            1.0
        };
        let mut out = Vec::new();
        let (mut u, mut pos) = (u0, Vec3::ZERO);
        for i in 0..(total * fps) as usize {
            let t = i as f32 / fps;
            let s = speed_at(t);
            let rise = if plan.from_stand { smooth((t - lift + 0.1) / 0.45) } else { 1.0 };
            let fall = if plan.to_stand { smooth((walk_until + 0.25 - t) / 0.55) } else { 1.0 };
            out.push(Beat { u, pos, yaw: yaw_at(t), speed: s, alive: rise.min(fall) });
            let r = rate(s) * stretch;
            let v = self.speed() / fps * s;
            pos += yaw_quat(yaw_at(t + 0.5 / fps)) * Vec3::Z * v;
            if t >= lift && t < walk_until {
                u += r;
                if u as usize + 2 >= self.clip.len() {
                    return None;
                }
            }
        }
        Some(out)
    }

    /// Make the clip. `None` when the recorded gait is too short for it.
    pub fn grow(&self, plan: &Plan) -> Option<Clip> {
        let fps = self.clip.fps;
        let beats = self.beats(plan)?;
        let (first, last) = (beats[0], *beats.last()?);
        let beat_of = |u: f32| beats.iter().position(|b| b.u >= u);
        // The stand, relative to its own ground point.
        let stand_mid = self.stand.len() / 2;
        let (sp, sy) = ground_track(self.skel, self.stand, fps * 0.4);
        let mut sg = Globals::default();
        self.skel.fk(self.stand.root[stand_mid], &self.stand.rot[stand_mid], &mut sg);
        let stand_inv = yaw_quat(sy[stand_mid]).inverse();
        let stand_foot = |k: usize| stand_inv * (sg.pos[self.rig.legs[k].ankle] - sp[stand_mid]);
        let stand_foot_yaw = |k: usize| wrap_pi(yaw_of(sg.rot[self.rig.legs[k].ankle]) - sy[stand_mid]);

        // A print for every stance the new clip touches.
        let prints: [Vec<(Stance, Print)>; 2] = [0, 1].map(|k| {
            let ankle = self.rig.legs[k].ankle;
            self.stances[k]
                .iter()
                .filter(|s| s.to as f32 + 40.0 >= first.u && s.from as f32 <= last.u + 40.0)
                .map(|s| {
                    let m = s.mid();
                    let src = self.globals[m].pos[ankle];
                    let foot_yaw = yaw_of(self.globals[m].rot[ankle]);
                    let on_stand = |b: &Beat| Print {
                        src,
                        dst: b.pos + yaw_quat(b.yaw) * stand_foot(k),
                        yaw: wrap_pi(b.yaw + stand_foot_yaw(k) - foot_yaw),
                    };
                    let print = if plan.from_stand && s.from as f32 <= first.u {
                        on_stand(&first)
                    } else if plan.to_stand && s.to as f32 >= last.u {
                        on_stand(&last)
                    } else {
                        // Outside the clip, carry on straight.
                        let b = beat_of(m as f32).map(|i| beats[i]).unwrap_or_else(|| {
                            let d = (m as f32 - last.u) / fps * self.speed() * last.speed;
                            Beat { pos: last.pos + yaw_quat(last.yaw) * Vec3::Z * d, ..last }
                        });
                        let b = if (m as f32) < first.u {
                            let d = (m as f32 - first.u) / fps * self.speed() * first.speed;
                            Beat { pos: first.pos + yaw_quat(first.yaw) * Vec3::Z * d, ..first }
                        } else {
                            b
                        };
                        let local = yaw_quat(self.heading[m]).inverse() * (src - self.path[m]);
                        Print { src, dst: b.pos + yaw_quat(b.yaw) * local, yaw: wrap_pi(b.yaw - self.heading[m]) }
                    };
                    (*s, print)
                })
                .collect()
        });

        // Where a foot is at source frame `u`: planted on a print, or on its
        // way, as far along as the recorded foot.
        let foot = |k: usize, u: f32| -> Option<(Vec3, Quat)> {
            let ankle = self.rig.legs[k].ankle;
            let p = self.sample(u, |i| self.globals[i].pos[ankle], |a, b, t| a.lerp(b, t));
            let q = self.sample(u, |i| self.globals[i].rot[ankle], |a, b, t| a.slerp(b, t));
            let list = &prints[k];
            let next = list.iter().position(|(s, _)| s.to as f32 >= u)?;
            let (s1, p1) = list[next];
            if u >= s1.from as f32 || next == 0 {
                return Some((p1.apply(p), yaw_quat(p1.yaw) * q));
            }
            let (s0, p0) = list[next - 1];
            let (a, b) = (self.globals[s0.to].pos[ankle], self.globals[s1.from].pos[ankle]);
            let way = Vec3::new(b.x - a.x, 0.0, b.z - a.z);
            let w = ((p - a).dot(way) / way.length_squared().max(1e-6)).clamp(0.0, 1.0);
            let turn = wrap_pi(p1.yaw - p0.yaw) * smooth(w);
            let mut to = p0.apply(p).lerp(p1.apply(p), w);
            // A short step swings low and flat, a full one as recorded.
            let ratio = ((p1.dst - p0.dst).length() / (p1.src - p0.src).length().max(1e-3)).min(1.0);
            let ease = (1.0 - ratio) * 0.6 * smooth(w * 4.0) * smooth((1.0 - w) * 4.0);
            let flat_q = self.globals[s1.mid()].rot[ankle];
            to.y += (p1.src.y.min(p.y) - p.y) * ease;
            Some((to, yaw_quat(p0.yaw + turn) * q.slerp(flat_q, ease)))
        };

        let n = beats.len();
        let mut clip = Clip { fps, root: Vec::with_capacity(n), rot: Vec::with_capacity(n) };
        let mut feet = Vec::with_capacity(n);
        let mut g = Globals::default();
        let look = ["Neck1", "Neck2", "Head", "Chest"].map(|j| self.skel.find(&[j]));
        for (i, b) in beats.iter().enumerate() {
            // Body from the gait, in its path frame.
            let place = |p: Vec3| b.pos + yaw_quat(b.yaw) * p;
            let local = |i: usize| yaw_quat(self.heading[i]).inverse() * (self.clip.root[i] - self.path[i]);
            let hips_gait = self.sample(b.u, local, |a, b, t| a.lerp(b, t));
            let mut rot = self.sample(
                b.u,
                |i| {
                    let mut r = self.clip.rot[i].clone();
                    r[0] = yaw_quat(self.heading[i]).inverse() * r[0];
                    r
                },
                |a, b, t| a.iter().zip(&b).map(|(a, b)| a.slerp(*b, t)).collect(),
            );
            // Ease to and from the stand.
            let si = (stand_mid + i) % self.stand.len();
            let mut hips = hips_gait;
            if b.alive < 1.0 {
                let hips_stand = stand_inv * (self.stand.root[si] - sp[stand_mid]);
                hips = hips_stand.lerp(hips_gait, b.alive);
                for (j, r) in rot.iter_mut().enumerate() {
                    let q = if j == 0 { stand_inv * self.stand.rot[si][0] } else { self.stand.rot[si][j] };
                    *r = q.slerp(*r, b.alive);
                }
            }
            // Lean into the turn; the lean is what balances the turn.
            let ahead = beats[(i + 1).min(n - 1)];
            let behind = beats[i.saturating_sub(1)];
            let spin = wrap_pi(ahead.yaw - behind.yaw) * fps * 0.5;
            let lean = (b.speed * self.speed() * spin / 9.81).atan().clamp(-0.35, 0.35) * 0.7;
            let tilt = Quat::from_rotation_z(-lean);
            hips = tilt * hips;
            rot[0] = (yaw_quat(b.yaw) * tilt * rot[0]).normalize();
            let root = place(hips);
            // Eyes, then head, then chest go first into a turn.
            let coming = beats[(i + (fps * 0.4) as usize).min(n - 1)];
            let lead = wrap_pi(coming.yaw - b.yaw).clamp(-1.0, 1.0);
            for (j, share) in look.iter().zip([0.18, 0.18, 0.24, 0.15]) {
                let Some(j) = *j else { continue };
                self.skel.fk(root, &rot, &mut g);
                let parent = self.skel.parents[j].map_or(Quat::IDENTITY, |p| g.rot[p]);
                rot[j] = (parent.inverse() * yaw_quat(lead * share) * parent * rot[j]).normalize();
            }
            // Feet.
            let t = i as f32 / fps;
            let planted = if plan.from_stand { smooth((t - STAND_IN + 0.05) / 0.25) } else { 1.0 };
            let planted = if plan.to_stand { planted.min(smooth((plan.seconds + 0.2 - t) / 0.25)) } else { planted };
            let mut target = [(Vec3::ZERO, Quat::IDENTITY); 2];
            for (k, target) in target.iter_mut().enumerate() {
                let (mut p, mut q) = foot(k, b.u)?;
                if planted < 1.0 {
                    let home = if plan.from_stand && t < STAND_IN + 0.5 { first } else { last };
                    let hy = yaw_quat(home.yaw);
                    p = (home.pos + hy * stand_foot(k)).lerp(p, planted);
                    q = (hy * stand_inv * sg.rot[self.rig.legs[k].ankle]).slerp(q, planted);
                }
                *target = (p, q);
            }
            clip.root.push(root);
            clip.rot.push(rot);
            feet.push(target);
        }

        // Lower the hips, smoothly, wherever a leg could not reach.
        let drop: Vec<f32> = (0..n)
            .map(|i| {
                self.skel.fk(clip.root[i], &clip.rot[i], &mut g);
                (0..2)
                    .map(|k| {
                        let l = self.rig.legs[k];
                        let reach = (self.skel.offsets[l.knee].length() + self.skel.offsets[l.ankle].length()) * 0.997;
                        let d = feet[i][k].0 - g.pos[l.hip];
                        let flat = d.x * d.x + d.z * d.z;
                        if d.length() <= reach || flat >= reach * reach { 0.0 } else { -d.y - (reach * reach - flat).sqrt() }
                    })
                    .fold(0.0f32, f32::max)
                    .min(0.12)
            })
            .collect();
        let r = (fps * 0.12) as isize;
        let window = |v: &[f32], i: usize, f: fn(f32, f32) -> f32| (-r..=r).map(|d| v[(i as isize + d).clamp(0, n as isize - 1) as usize]).fold(0.0, f);
        let high: Vec<f32> = (0..n).map(|i| window(&drop, i, f32::max)).collect();
        for i in 0..n {
            clip.root[i].y -= window(&high, i, |a, b| a + b) / (2 * r + 1) as f32;
            let root = clip.root[i];
            let rot = &mut clip.rot[i];
            self.skel.fk(root, rot, &mut g);
            for (k, l) in self.rig.legs.iter().enumerate() {
                let (p, q) = feet[i][k];
                two_bone(self.skel, rot, &mut g, root, *l, p);
                rot[l.ankle] = (g.rot[l.knee].inverse() * q).normalize();
                self.skel.fk(root, rot, &mut g);
            }
        }
        Some(clip)
    }

    /// The clips a walking (or running) character misses most: starts in
    /// every direction, turns, bends, a stop and other speeds. Mirror them
    /// for the other foot.
    pub fn grow_set(&self, name: &str) -> Vec<(String, Clip)> {
        let turn = |at, seconds, degrees: f32, slow_to| vec![Turn { at, seconds, degrees, slow_to }];
        let mut plans: Vec<(String, Plan)> = vec![
            ("start".into(), Plan { from_stand: true, seconds: 3.2, ..Plan::default() }),
            ("stop_a".into(), Plan { to_stand: true, seconds: 2.0, ..Plan::default() }),
            ("stop_b".into(), Plan { to_stand: true, seconds: 2.4, ..Plan::default() }),
            ("slow".into(), Plan { speed: 0.6, seconds: 4.0, ..Plan::default() }),
            ("fast".into(), Plan { speed: 1.25, seconds: 3.4, ..Plan::default() }),
        ];
        for deg in [45.0f32, 90.0, 135.0, 180.0] {
            for d in [deg, -deg] {
                let size = deg / 180.0;
                plans.push((format!("start_turn_{d}"), Plan { from_stand: true, seconds: 3.4, turns: turn(0.2, 0.7 + 0.7 * size, d, 1.0 - 0.45 * size), ..Plan::default() }));
                for step in 0..2 {
                    let slow = 1.0 - 0.75 * size * size - 0.1 * size;
                    plans.push((format!("turn_{d}_{step}"), Plan { seconds: 3.2, first_step: step, turns: turn(0.6, 0.6 + 0.6 * size, d, slow), ..Plan::default() }));
                }
            }
        }
        for d in [120.0, -120.0, 220.0, -220.0] {
            plans.push((format!("bend_{d}"), Plan { seconds: 4.0, turns: turn(0.2, 3.4, d, 0.92), ..Plan::default() }));
        }
        plans.into_iter().filter_map(|(n, p)| Some((format!("{name}_{n}"), self.grow(&p)?))).collect()
    }
}
