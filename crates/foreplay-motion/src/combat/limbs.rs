//! Arms and kicking legs planned over a whole move.
//!
//! A hand (or foot) that must be somewhere leaves its elbow (or knee) free to
//! swing round the line from shoulder to hand. Chosen moment by moment, that
//! ends in a wrung shoulder or an arm through the chest sooner or later. Here
//! every choice at every moment is weighed at once: what the joints of a
//! person allow, where the trunk is, and how far the elbow would have to
//! travel from the moment before. The cheapest way through all of them wins.

use super::*;
use crate::joints::{limit, Joint};

/// Cost of what is not even tried.
const NEVER: f32 = 1e5;
/// Ways round for the elbow or knee.
const WAYS: usize = 24;

/// The trunk and head as something limbs cannot enter.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Trunk {
    hips: Vec3,
    neck: Vec3,
    skull: Vec3,
    turn: Quat,
}

impl Trunk {
    pub fn of(sk: &Skeleton, rig: &Rig, g: &Globals) -> Self {
        let n = |s: &str| sk.find(&[s]).unwrap_or(0);
        let turn = g.rot[n("Chest")];
        Self { hips: g.pos[rig.hips], neck: g.pos[n("Neck1")], skull: g.pos[n("Head")] + g.rot[n("Head")] * Vec3::Y * 0.10, turn }
    }

    /// How far inside `p` is, metres; below 0 outside.
    pub fn depth(&self, p: Vec3) -> f32 {
        let up = self.neck - self.hips;
        let s = ((p - self.hips).dot(up) / up.length_squared()).clamp(0.0, 1.0);
        let d = self.turn.inverse() * (p - (self.hips + up * s));
        // Half as deep as wide, narrowing over the shoulders to the neck.
        let thin = smooth((s - 0.86) / 0.08);
        let (wide, deep) = (0.15 - 0.09 * thin, 0.105 - 0.045 * thin);
        let r = Vec3::new(d.x / wide, d.y / 0.06, d.z / deep).length();
        ((1.0 - r) * deep).max(0.095 - p.distance(self.skull))
    }

    /// `p` brought to at least `gap` outside, the short way.
    pub fn clear(&self, mut p: Vec3, gap: f32) -> Vec3 {
        // Given way to before it is touched, so that nothing bounces off it.
        const SOFT: f32 = 0.02;
        let d = self.depth(p) + gap;
        if d < -5.0 * SOFT {
            return p;
        }
        let goal = d - SOFT * ((d / SOFT).exp() + 1.0).ln();
        for _ in 0..6 {
            let d = self.depth(p) + gap - goal;
            if d <= 1e-4 {
                break;
            }
            const E: f32 = 0.004;
            let slope = Vec3::new(self.depth(p + Vec3::X * E), self.depth(p + Vec3::Y * E), self.depth(p + Vec3::Z * E)) - Vec3::splat(self.depth(p));
            p -= slope.normalize_or(self.turn * Vec3::NEG_Z) * d;
        }
        p
    }

    /// How deep a forearm from `elbow` to `wrist` is in it.
    pub fn forearm(&self, elbow: Vec3, wrist: Vec3) -> f32 {
        (0..=4).map(|k| self.depth(elbow.lerp(wrist, k as f32 / 4.0)) + 0.04).fold(0.0, f32::max)
    }
}

/// What a hand does.
#[derive(Clone, Copy, Debug)]
pub(super) enum Hold {
    /// On a grip: direction and back of the blade.
    Grip { dir: Vec3, back: Vec3 },
    /// A fist or an open hand in line with its forearm: where the palm looks.
    Palm(Vec3),
}

/// What one arm is asked for at one moment.
#[derive(Clone, Copy, Debug)]
pub(super) struct Ask {
    /// Where the upper arm starts, and the shoulder blade's turn.
    pub from: Vec3,
    pub base: Quat,
    pub hand: Vec3,
    pub hold: Hold,
    /// Where the elbow likes to be.
    pub ease: Vec3,
    pub trunk: Trunk,
    /// How much the hand's own direction matters now, 0..1.
    pub true_: f32,
    /// The other hand has to reach the grip too: where its arm starts, and
    /// how far behind this hand it sits along the shaft (metres).
    pub other: Option<(Vec3, f32)>,
    /// Whether to keep the held blade clear of the trunk (false for the rear
    /// support hand on a two-handed grip, since the primary hand checks it).
    pub check_blade: bool,
}

/// An arm that fits: turns of upper arm, forearm and hand, each against its
/// parent, and the blade it ends up holding.
#[derive(Clone, Copy, Debug)]
pub(super) struct Arm {
    pub turns: [Quat; 3],
    pub dir: Vec3,
    pub back: Vec3,
    pub elbow: Vec3,
    pub cost: f32,
}

/// The elbow at `way` (0..1 round), the forearm rolled by `roll`.
pub(super) fn arm(a: &Ask, lengths: (f32, f32), s: f32, way: f32, roll: f32) -> Arm {
    fist(a, lengths, s, &elbow(a, lengths, s, way), roll)
}

/// Upper arm and forearm before the forearm rolls.
#[derive(Clone, Copy)]
struct Elbow {
    at: Vec3,
    fore: Vec3,
    upper: Quat,
    straight: Quat,
    turn: Quat,
    cost: f32,
}

fn elbow(a: &Ask, lengths: (f32, f32), s: f32, way: f32) -> Elbow {
    let (upper, fore) = lengths;
    let to = a.hand - a.from;
    let line = to.normalize_or(Vec3::NEG_Y);
    // Measured from where the elbow hangs with the hand held out in front, and
    // carried along from there; only a hand behind the other shoulder has no
    // such measure, and none ever gets there.
    let ahead = Vec3::new(0.5 * s, -0.25, 0.83).normalize();
    let hang = (Vec3::NEG_Y - ahead * ahead.dot(Vec3::NEG_Y)).normalize();
    let down = a.trunk.turn * (Quat::from_rotation_arc(ahead, a.trunk.turn.inverse() * line) * hang);
    let (sn, cs) = (way * std::f32::consts::TAU).sin_cos();
    let out = down * cs + line.cross(down) * sn;
    let (u, f) = two_bones(to, out, upper, fore, 0.995);
    let hinge = u.cross(f).normalize_or(out.cross(u).normalize_or(u.any_orthonormal_vector()));
    let qa = basis(u * s, hinge.cross(u));
    let straight = basis(f * s, hinge.cross(f));
    let turn = (a.base.inverse() * qa).normalize();
    let at = a.from + u * upper;
    let wrung = turn.angle_between(limit(Joint::Shoulder, s > 0.0, turn));
    let deep = a.trunk.forearm(at, a.hand) / 0.03;
    let cost = 140.0 * wrung * wrung + 30.0 * wrung + 26.0 * deep * deep + 0.30 * (1.0 - out.dot(a.ease));
    Elbow { at, fore: f, upper: qa, straight, turn, cost }
}

fn fist(a: &Ask, lengths: (f32, f32), s: f32, e: &Elbow, roll: f32) -> Arm {
    let (upper, fore) = lengths;
    let (f, qa, straight) = (e.fore, e.upper, e.straight);
    // The forearm rolls as planned, the wrist does the rest.
    let qf = Quat::from_axis_angle(f, roll) * straight;
    let (wrist, dir, held_back, off, edge) = match a.hold {
        Hold::Grip { dir, back } => {
            let tilt = grip_tilt(dir, f);
            // Asked to point straight back along itself, a hand could turn
            // either way: the further past its reach, the less it tries.
            let own = (qf * grip_axes(tilt, s).0).normalize();
            let far = own.angle_between(dir);
            let bend = Quat::IDENTITY.slerp(Quat::from_rotation_arc(own, dir), 1.0 - smooth((far - 1.2) / 1.9));
            let wrist = limit(Joint::Wrist, s > 0.0, (qf.inverse() * bend * qf).normalize());
            let qh = (qf * wrist).normalize();
            let (d, b) = held(qh, tilt, s);
            // Only the hand that leads the blade has to mind its edge.
            (wrist, d, b, d.angle_between(dir), if a.other.is_some() || a.check_blade { b.angle_between(back) } else { 0.0 })
        }
        // A fist stays in line with its forearm.
        Hold::Palm(palm) => (Quat::IDENTITY, f, qf * Vec3::Y, 0.0, 1.6 * (qf * Vec3::NEG_Y).angle_between(palm - f * palm.dot(f))),
    };
    let turns = [e.turn, (qa.inverse() * qf).normalize(), wrist];
    let bent = wrist.angle_between(Quat::IDENTITY);
    let mut cost = e.cost + 0.25 * bent * bent
        + (0.8 + 9.0 * a.true_) * off * off + (0.05 + 0.5 * a.true_) * edge * edge + 0.1 * roll * roll;
    if a.check_blade && matches!(a.hold, Hold::Grip { .. }) {
        // Nor does the blade go through its owner.
        let cuts = [0.15, 0.30, 0.45, 0.65].map(|k| a.trunk.depth(a.hand + dir * k) + 0.02).into_iter().fold(0.0, f32::max) / 0.03;
        cost += 3.0 * cuts * cuts;
    }
    if let Some((o, gap)) = a.other {
        let grip2 = a.hand - dir * gap;
        let far = ((grip2 - o).length() - 0.96 * (upper + fore)).max(0.0) / 0.05;
        let in_ = (a.trunk.depth(grip2) + 0.05).max(0.0) / 0.03;
        // Behind its shoulder, or tight across the chest, it cannot follow.
        let to = a.trunk.turn.inverse() * (grip2 - o);
        let behind = (0.13 - to.z).max(0.0) / 0.05;
        cost += 3.0 * (far * far + in_ * in_ + behind * behind);
    }
    Arm { turns, dir, back: held_back, elbow: e.at, cost }
}

/// The elbow's way and the roll on the grip for every moment, smooth.
pub(super) fn plan(asks: &[(f32, Ask)], lengths: (f32, f32), s: f32, rolls: &[f32]) -> Track<2> {
    let all: Vec<Vec<Arm>> = asks.iter().map(|(_, a)| {
        let elbows: [Elbow; WAYS] = std::array::from_fn(|w| elbow(a, lengths, s, w as f32 / WAYS as f32));
        // An elbow that hurts far more than another one is not worth a hand.
        let most = 60.0 + elbows.iter().map(|e| e.cost).fold(f32::INFINITY, f32::min);
        rolls.iter().flat_map(|roll| elbows.iter().map(|e| {
            if e.cost > most {
                Arm { turns: [Quat::IDENTITY; 3], dir: e.fore, back: Vec3::Y, elbow: e.at, cost: NEVER }
            } else {
                fist(a, lengths, s, e, *roll)
            }
        }).collect::<Vec<_>>()).collect()
    }).collect();
    let way = way_through(&all, asks, rolls, |a| a.cost, apart);
    ease(asks, lengths, s, rolls, way)
}

/// How far apart two moments of an arm are.
fn apart(a: &Arm, b: &Arm) -> f32 {
    (a.elbow - b.elbow).length_squared() / 0.02 + 8.0 * (a.dir - b.dir).length_squared()
}

/// A plan went in steps, or was made for something slightly different: every
/// moment eases into its own best place between its neighbours.
pub(super) fn ease(asks: &[(f32, Ask)], lengths: (f32, f32), s: f32, rolls: &[f32], mut way: Track<2>) -> Track<2> {
    let at = |k: usize, w: [f32; 2]| arm(&asks[k].1, lengths, s, w[0], w[1]);
    let most = rolls.last().copied().unwrap_or(0.0);
    // Both ends stand alone, so that every move leaves and finds the guard the
    // same.
    for k in [0, way.0.len() - 1] {
        let mut best = (at(k, way.0[k].1).cost, way.0[k].1);
        for step in [0.02, 0.01, 0.005, 0.002, 0.001] {
            for _ in 0..8 {
                let w = best.1;
                for (x, y) in [(step, 0.0), (-step, 0.0), (0.0, 8.0 * step), (0.0, -8.0 * step)] {
                    let w = [w[0] + x, (w[1] + y).clamp(-most, most)];
                    let c = at(k, w).cost;
                    if c < best.0 {
                        best = (c, w);
                    }
                }
                if best.1 == w {
                    break;
                }
            }
        }
        way.0[k].1 = best.1;
    }
    let mut arms: Vec<Arm> = way.0.iter().enumerate().map(|(k, w)| at(k, w.1)).collect();
    for (dw, dr) in [(0.03, 0.15), (0.03, 0.15), (0.015, 0.08), (0.015, 0.08), (0.008, 0.04), (0.008, 0.04), (0.008, 0.04), (0.004, 0.02), (0.004, 0.02)] {
        for k in 1..arms.len().saturating_sub(1) {
            let [t0, t1, t2] = [asks[k - 1].0, asks[k].0, asks[k + 1].0];
            let [before, after] = [(t1 - t0).max(1e-3) / 0.033, (t2 - t1).max(1e-3) / 0.033];
            let (left, right) = (way.0[k - 1].1, way.0[k + 1].1);
            let total = |a: &Arm, w: [f32; 2]| {
                // Even in its own terms too, not only where the elbow is.
                let bend = [0, 1].map(|c| w[c] - 0.5 * (left[c] + right[c]));
                a.cost * before + apart(&arms[k - 1], a) / before + apart(a, &arms[k + 1]) / after + 300.0 * bend[0] * bend[0] + 3.0 * bend[1] * bend[1]
            };
            let mut best = (total(&arms[k], way.0[k].1), way.0[k].1, arms[k]);
            for (x, y) in [(dw, 0.0), (-dw, 0.0), (0.0, dr), (0.0, -dr)] {
                let w = way.0[k].1;
                let w = [w[0] + x, (w[1] + y).clamp(-most, most)];
                let a = at(k, w);
                let c = total(&a, w);
                if c < best.0 {
                    best = (c, w, a);
                }
            }
            (way.0[k].1, arms[k]) = (best.1, best.2);
        }
    }
    way
}

fn way_through<T, A>(all: &[Vec<T>], asks: &[(f32, A)], rolls: &[f32], cost: impl Fn(&T) -> f32, apart: impl Fn(&T, &T) -> f32) -> Track<2> {
    let n = WAYS * rolls.len();
    // Both ends are the guard, which is the same whatever comes between.
    let best = |k: usize| (0..n).min_by(|a, b| cost(&all[k][*a]).total_cmp(&cost(&all[k][*b]))).unwrap_or(0);
    let (first, last) = (best(0), best(all.len() - 1));
    let mut sums: Vec<f32> = (0..n).map(|i| if i == first { 0.0 } else { 1e7 }).collect();
    let mut from: Vec<Vec<usize>> = vec![];
    for k in 1..all.len() {
        // A slow way costs less than a jump, whatever the frame rate.
        let dt = (asks[k].0 - asks[k - 1].0).max(1e-3) / 0.033;
        let (mut next, mut came) = (vec![f32::INFINITY; n], vec![0; n]);
        for i in 0..n {
            let (w, r) = ((i % WAYS) as i32, (i / WAYS) as i32);
            let here = cost(&all[k][i]);
            if here >= NEVER {
                (next[i], came[i]) = (sums[i] + here, i);
                continue;
            }
            for dr in -1..=1 {
                if r + dr < 0 || r + dr >= rolls.len() as i32 {
                    continue;
                }
                for dw in -3..=3 {
                    let j = (r + dr) as usize * WAYS + (w + dw).rem_euclid(WAYS as i32) as usize;
                    if sums[j] + here * dt >= next[i] {
                        continue;
                    }
                    let c = sums[j] + here * dt + (apart(&all[k - 1][j], &all[k][i]) + 0.035 * (dw * dw) as f32 + 0.10 * (dr * dr) as f32) / dt;
                    if c < next[i] {
                        (next[i], came[i]) = (c, j);
                    }
                }
            }
        }
        sums = next;
        from.push(came);
    }
    let mut i = last;
    let mut picks = vec![i];
    for came in from.iter().rev() {
        i = came[i];
        picks.push(i);
    }
    picks.reverse();
    let mut out: Vec<[f32; 2]> = Vec::with_capacity(picks.len());
    for i in picks {
        let mut w = (i % WAYS) as f32 / WAYS as f32;
        if let Some(last) = out.last() {
            w += (last[0] - w).round();
        }
        out.push([w, rolls[i / WAYS]]);
    }
    // Between the steps of the search the way is even.
    for _ in 0..3 {
        let was = out.clone();
        for k in 1..out.len().saturating_sub(1) {
            out[k] = std::array::from_fn(|c| 0.25 * was[k - 1][c] + 0.5 * was[k][c] + 0.25 * was[k + 1][c]);
        }
    }
    Track(asks.iter().zip(out).map(|((t, _), w)| (*t, w)).collect())
}

/// What a kicking leg is asked for at one moment.
#[derive(Clone, Copy, Debug)]
pub(super) struct LegAsk {
    pub hip: Vec3,
    /// The hips' turn.
    pub base: Quat,
    pub ankle: Vec3,
    /// Where the knee would best point, and how much that matters.
    pub ease: Vec3,
}

/// Which way the knee points at `way` (0..1 round), measured from the front of
/// the hips.
pub(super) fn knee_way(a: &LegAsk, way: f32) -> Vec3 {
    let line = (a.ankle - a.hip).normalize_or(Vec3::NEG_Y);
    // The front a thigh has when it swings there without turning in its hip.
    let front = a.base * (Quat::from_rotation_arc(Vec3::NEG_Y, a.base.inverse() * line) * Vec3::Z);
    let (sn, cs) = (way * std::f32::consts::TAU).sin_cos();
    front * cs + line.cross(front) * sn
}

pub(super) fn plan_leg(asks: &[(f32, LegAsk)], lengths: (f32, f32), left: bool) -> Track<2> {
    let all: Vec<Vec<(f32, Vec3)>> = asks.iter().map(|(_, a)| (0..WAYS).map(|i| {
        let out = knee_way(a, i as f32 / WAYS as f32);
        let (u, f) = two_bones(a.ankle - a.hip, out, lengths.0, lengths.1, 0.995);
        let front = (out - u * u.dot(out)).normalize_or(Vec3::Z);
        let _ = f;
        let thigh = Quat::from_mat3(&Mat3::from_cols((-u).cross(front), -u, front));
        let turn = (a.base.inverse() * thigh).normalize();
        let wrung = turn.angle_between(limit(Joint::Hip, left, turn));
        (14.0 * wrung * wrung + 3.0 * wrung + 0.25 * (1.0 - out.dot(a.ease)), a.hip + u * lengths.0)
    }).collect()).collect();
    way_through(&all, asks, &[0.0], |a| a.0, |a, b| (a.1 - b.1).length_squared() / 0.02)
}
