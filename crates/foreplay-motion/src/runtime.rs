// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Two ways to move a character from the same wishes:
//! [`Matcher`] (motion matching + inertialization + foot locks) and
//! [`LoopBaseline`] (looping clips moved by the game, cross-faded).

use crate::control::{Simulation, Wish};
use crate::database::{DIMS, Database, FUTURE_S};
use crate::ik::FootLocks;
use crate::inertia::{Inertializer, PoseVel, ang_vel};
use crate::skeleton::{Globals, wrap_pi, yaw_quat};
use bevy_math::{Quat, Vec3};
use std::sync::Arc;

/// One displayed frame.
#[derive(Clone, Debug, Default)]
pub struct Output {
    /// World hips position.
    pub root: Vec3,
    /// Local rotations, joint 0 in world space.
    pub rot: Vec<Quat>,
    pub globals: Globals,
    /// Feet planted according to the motion being shown.
    pub contact: [bool; 2],
    /// Character ground point and heading.
    pub pos: Vec3,
    pub yaw: f32,
    /// Where the game wanted the character (simulation).
    pub sim_pos: Vec3,
    pub sim_yaw: f32,
    /// Clip name + frame shown (for captions).
    pub clip: String,
    pub frame: usize,
}

fn pose_vel(db: &Database, i: usize) -> PoseVel {
    let f = &db.frames[i];
    let n = if f.runway > 0 || db.frames.get(i + 1).is_some_and(|g| g.clip == f.clip) { (i + 1).min(db.frames.len() - 1) } else { i };
    let g = &db.frames[n];
    let dt = 1.0 / db.fps;
    let same = g.clip == f.clip && n != i;
    PoseVel {
        rot: f.rot.clone(),
        hips: f.hips,
        ang: f.rot.iter().zip(&g.rot).map(|(a, b)| if same { ang_vel(*a, *b, dt) } else { Vec3::ZERO }).collect(),
        hips_vel: if same { (g.hips - f.hips) / dt } else { Vec3::ZERO },
    }
}

fn place(db: &Database, pose: &PoseVel, pos: Vec3, yaw: f32, out: &mut Output) {
    let yq = yaw_quat(yaw);
    out.rot.clone_from(&pose.rot);
    out.rot[0] = (yq * pose.rot[0]).normalize();
    out.root = pos + yq * pose.hips;
    db.skeleton.fk(out.root, &out.rot, &mut out.globals);
    out.pos = pos;
    out.yaw = yaw;
}

fn yaw_of_dir(d: Vec3) -> f32 {
    d.x.atan2(d.z)
}

/// Motion matching runtime.
pub struct Matcher {
    pub db: Arc<Database>,
    pub sim: Simulation,
    pub cur: usize,
    pos: Vec3,
    yaw: f32,
    inert: Inertializer,
    locks: FootLocks,
    shown: PoseVel,
    since_search: u32,
    /// Search every N frames (3 = 0.1 s at 30 fps).
    pub search_every: u32,
    /// Character is pulled toward the simulation with this halflife, s.
    pub sync_halflife: f32,
    /// Most the character may lag the simulation, metres.
    pub sync_max: f32,
    /// A jump must be better than playing on by this much (feature cost), so
    /// the body does not hop between equals.
    pub stay: f32,
    /// Per clip: may the matcher use it now (empty = all).
    pub allowed: Vec<bool>,
    /// Frames spent moving some other way than facing.
    sideways: u32,
    pub transitions: usize,
    pub last_search_us: f64,
}

impl Matcher {
    pub fn new(db: Arc<Database>, start_clip: &str, pos: Vec3, yaw: f32) -> Self {
        let cur = db
            .clip_index(start_clip)
            .map(|c| db.clip_start[c])
            .unwrap_or(0);
        let (joints, shown) = (db.skeleton.len(), pose_vel(&db, cur));
        Self {
            db,
            sim: Simulation::new(pos, yaw),
            cur,
            pos,
            yaw,
            inert: Inertializer::new(joints, 0.1),
            locks: FootLocks::default(),
            shown,
            since_search: 0,
            search_every: 3,
            sync_halflife: 1.0,
            sync_max: 0.5,
            stay: 0.5,
            allowed: Vec::new(),
            sideways: 0,
            transitions: 0,
            last_search_us: 0.0,
        }
    }

    /// Go into the current clip where leg `foot` (0 = left) comes down, as
    /// after a jump. A clip that never lifts it stays as it is.
    pub fn start_on(&mut self, foot: usize) {
        let clip = self.db.frames[self.cur].clip;
        let end = self.db.clip_start.get(clip + 1).copied().unwrap_or(self.db.frames.len());
        // Not in the first steps, whose speeds are smoothed from one side.
        let from = self.cur + self.db.fps as usize / 2;
        let down = |i: &usize| self.db.frames[*i].contact[foot] && !self.db.frames[*i - 1].contact[foot];
        if let Some(i) = (from..end).find(down) {
            self.cur = i;
            self.shown = pose_vel(&self.db, i);
        }
    }

    fn query(&self, wish: &Wish) -> [f32; DIMS] {
        let mut raw = self.db.frames[self.cur].raw;
        let inv = yaw_quat(self.yaw).inverse();
        for (k, (p, y)) in self.sim.predict(wish).iter().enumerate() {
            let lp = inv * (*p - self.pos);
            let d = yaw_quat(wrap_pi(*y - self.yaw)) * Vec3::Z;
            raw[15 + k * 2] = lp.x;
            raw[16 + k * 2] = lp.z;
            raw[21 + k * 2] = d.x;
            raw[22 + k * 2] = d.z;
        }
        let _ = FUTURE_S;
        self.db.norm(&raw)
    }

    /// One frame on from the player's or AI's wish.
    pub fn step(&mut self, wish: &Wish, out: &mut Output) {
        self.sim.step(wish, 1.0 / self.db.fps);
        self.advance(wish, out);
    }

    /// One frame on when the game moves the character itself (a crowd walker
    /// on its route, a networked player): the body follows `pos` / `yaw`.
    pub fn follow(&mut self, pos: Vec3, yaw: f32, velocity: Vec3, out: &mut Output) {
        // A jump (respawn, teleport) is not something to walk to.
        if pos.distance(self.sim.pos) > 2.0 {
            (self.pos, self.yaw) = (pos, yaw);
            self.locks = FootLocks::default();
        }
        // Going another way than facing without turning towards it is moving
        // sideways or backing up, until it goes ahead again; else it is a turn.
        let moving = velocity.length() > 0.3;
        let off = wrap_pi(yaw_of_dir(velocity) - yaw).abs() > 0.45;
        let turning = wrap_pi(yaw - self.sim.yaw).abs() * self.db.fps > 1.5;
        if turning || (moving && !off) {
            self.sideways = 0;
        } else if moving {
            self.sideways += 1;
        }
        self.sim.acc = Vec3::ZERO;
        let rate = wrap_pi(yaw - self.sim.yaw) * self.db.fps;
        self.sim.yaw_vel += (rate - self.sim.yaw_vel) * 0.4;
        (self.sim.pos, self.sim.yaw, self.sim.vel) = (pos, yaw, velocity);
        let facing = if moving {
            self.sim.yaw_vel = 0.0;
            (self.sideways >= 2).then_some(yaw)
        } else if self.sim.yaw_vel.abs() > 0.3 {
            // Turning on the spot: it goes on a little.
            Some(yaw + (self.sim.yaw_vel * 0.3).clamp(-1.0, 1.0))
        } else {
            self.sim.yaw_vel = 0.0;
            Some(yaw)
        };
        self.advance(&Wish { velocity, facing }, out);
    }

    fn advance(&mut self, wish: &Wish, out: &mut Output) {
        let db = self.db.clone();
        let db = &*db;
        let dt = 1.0 / db.fps;
        // Play on.
        let f = &db.frames[self.cur];
        let banned = |m: &Self| !m.allowed.get(db.frames[m.cur].clip).copied().unwrap_or(true);
        let mut forced = f.runway == 0;
        // Root motion of the frame being left.
        self.pos += yaw_quat(self.yaw) * f.step_pos;
        self.yaw = wrap_pi(self.yaw + f.step_yaw);
        if !forced {
            self.cur += 1;
            forced = db.frames[self.cur].runway == 0;
        }
        forced |= banned(self);
        self.since_search += 1;
        if forced || self.since_search >= self.search_every {
            self.since_search = 0;
            let q = self.query(wish);
            let t0 = std::time::Instant::now();
            let (best, cost) = db.search(&q, &self.allowed, (wish.facing.is_some() && wish.velocity.length() > 0.3) || db.is_sideways(db.frames[self.cur].clip));
            self.last_search_us = t0.elapsed().as_secs_f64() * 1e6;
            let cur_cost = if forced { f32::INFINITY } else { db.cost(self.cur, &q) };
            let near = db.frames[best].clip == db.frames[self.cur].clip && db.frames[best].index.abs_diff(db.frames[self.cur].index) <= 3;
            if forced || (!near && cost + self.stay < cur_cost) {
                let dst = pose_vel(db, best);
                self.inert.transition(&self.shown, &dst);
                self.cur = best;
                self.transitions += 1;
            }
        }
        // Pull the character toward the simulation (bounded lag).
        // Only a stepping body catches up; one that stands stays where it
        // stands, or its feet would creep.
        let stepping = (db.frames[self.cur].step_pos.length() / dt / 0.5
            + db.frames[self.cur].step_yaw.abs() / dt)
            .min(1.0);
        let k = (1.0 - (-dt * std::f32::consts::LN_2 / self.sync_halflife).exp()) * stepping;
        self.pos = self.pos.lerp(self.sim.pos, k);
        let lag = self.sim.pos - self.pos;
        if lag.length() > self.sync_max {
            self.pos = self.sim.pos - lag.normalize() * self.sync_max;
        }
        self.yaw = wrap_pi(self.yaw + wrap_pi(self.sim.yaw - self.yaw) * k);
        // Pose.
        let mut p = pose_vel(db, self.cur);
        self.inert.apply(&mut p, dt);
        self.shown = p.clone();
        place(db, &p, self.pos, self.yaw, out);
        let fr = &db.frames[self.cur];
        out.contact = fr.contact;
        self.locks.solve(&db.skeleton, db.rig.legs, fr.contact, &mut out.rot, out.root, &mut out.globals, dt);
        for (c, f) in out.contact.iter_mut().zip(&self.locks.feet) {
            *c &= !f.wait_lift;
        }
        out.sim_pos = self.sim.pos;
        out.sim_yaw = self.sim.yaw;
        out.clip.clone_from(&db.names[fr.clip]);
        out.frame = fr.index;
    }
}

/// A looping clip segment (start..end frames, global db indices).
#[derive(Clone, Copy, Debug)]
struct LoopSeg {
    start: usize,
    len: usize,
    speed: f32,
}

fn find_loop(db: &Database, clip: usize) -> LoopSeg {
    let s = db.clip_start[clip];
    let e = db.clip_start.get(clip + 1).copied().unwrap_or(db.frames.len());
    let n = e - s;
    // Start where the clip moves fastest (the steady part of a gait), or a
    // third in for clips that stand still.
    let spd = |i: usize| (i..(i + 15).min(e - 1)).map(|k| db.frames[k].step_pos.length()).sum::<f32>();
    let lo = s + n / 5;
    let hi = (e - 1).saturating_sub(45).max(lo + 1);
    let fastest = (lo..hi).max_by(|x, y| spd(*x).total_cmp(&spd(*y))).unwrap_or(lo);
    let a = if spd(fastest) > 0.05 { fastest } else { s + n / 3 };
    let mut best = (a + 30, f32::INFINITY);
    for b in a + 18..(a + 60).min(e - 2) {
        let c: f32 = (0..15).map(|d| (db.features[a][d] - db.features[b][d]).powi(2)).sum();
        if c < best.1 {
            best = (b, c);
        }
    }
    let len = best.0 - a;
    let dist: f32 = (a..best.0).map(|i| db.frames[i].step_pos.length()).sum();
    LoopSeg { start: a, len, speed: dist / (len as f32 / db.fps) }
}

/// The "before": idle / walk / jog loops picked by speed, cross-faded over
/// 0.25 s, played faster or slower to match speed; the game moves and turns
/// the body directly. This is how a hand-made cycle or a simple state
/// machine drives a character.
pub struct LoopBaseline<'a> {
    pub db: &'a Database,
    pub sim: Simulation,
    loops: [LoopSeg; 3],
    phase: [f32; 3],
    weight: [f32; 3],
    pub fade: f32,
}

impl<'a> LoopBaseline<'a> {
    pub fn new(db: &'a Database, idle: &str, walk: &str, jog: &str, pos: Vec3, yaw: f32) -> Self {
        let l = |n: &str| find_loop(db, db.clip_index(n).unwrap_or(0));
        let mut loops = [l(idle), l(walk), l(jog)];
        loops[0].speed = 0.0;
        Self { db, sim: Simulation::new(pos, yaw), loops, phase: [0.0; 3], weight: [1.0, 0.0, 0.0], fade: 0.25 }
    }

    pub fn step(&mut self, wish: &Wish, out: &mut Output) {
        let db = self.db;
        let dt = 1.0 / db.fps;
        self.sim.step(wish, dt);
        let speed = Vec3::new(self.sim.vel.x, 0.0, self.sim.vel.z).length();
        let want = if speed < 0.2 { 0 } else if speed < (self.loops[1].speed + self.loops[2].speed) * 0.5 { 1 } else { 2 };
        for k in 0..3 {
            let goal = if k == want { 1.0 } else { 0.0 };
            let r = dt / self.fade;
            self.weight[k] = if goal > self.weight[k] { (self.weight[k] + r).min(goal) } else { (self.weight[k] - r).max(goal) };
            let rate = if k == 0 { 1.0 } else { (speed / self.loops[k].speed.max(0.1)).clamp(0.5, 1.6) };
            self.phase[k] = (self.phase[k] + rate) % self.loops[k].len as f32;
        }
        let total: f32 = self.weight.iter().sum();
        let mut pose: Option<PoseVel> = None;
        let mut acc = 0.0;
        let mut contact = [false; 2];
        let mut top = (0usize, -1.0f32);
        for k in 0..3 {
            let w = self.weight[k] / total;
            if w <= 0.0 {
                continue;
            }
            let i = self.loops[k].start + self.phase[k] as usize;
            let p = pose_vel(db, i);
            if w > top.1 {
                top = (i, w);
                contact = db.frames[i].contact;
            }
            acc += w;
            match &mut pose {
                None => pose = Some(p),
                Some(q) => {
                    let t = w / acc;
                    for (a, b) in q.rot.iter_mut().zip(&p.rot) {
                        *a = a.slerp(*b, t);
                    }
                    q.hips = q.hips.lerp(p.hips, t);
                }
            }
        }
        let pose = pose.expect("one loop has weight");
        place(db, &pose, self.sim.pos, self.sim.yaw, out);
        out.contact = contact;
        out.sim_pos = self.sim.pos;
        out.sim_yaw = self.sim.yaw;
        let fr = &db.frames[top.0];
        out.clip.clone_from(&db.names[fr.clip]);
        out.frame = fr.index;
    }
}
