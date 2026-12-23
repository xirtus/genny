// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A body's instinct: tell it where the hands, the feet and the head are and
//! it knows how the spine, collar bones, elbows and knees go with them.
//!
//! A small network learned from many moves (`foreplay-rehearsal` trains it).
//! It holds no clip and no timing: one pose question in, one pose out, so our
//! own moves only plan hands, feet and hips, and the rest of the body follows
//! the way people's bodies do. [`crate::comfort`] then brings the hands and
//! feet exactly where they belong.

use crate::skeleton::{Globals, Skeleton};
use bevy_math::{Mat3, Quat, Vec3};
use std::f32::consts::{PI, TAU};

pub use crate::rig_instinct::{
    InstinctBus, RIG_INSTINCT_MAGIC, RigChannel, RigClass, RigError, RigInstinct, RigSchema,
    is_biped_anatomy_bone,
};

/// The parts that are asked for, in this order.
pub const TIPS: [&str; 5] = ["LeftHand", "RightHand", "LeftFoot", "RightFoot", "Head"];
/// The joints it answers for; hips and ends stay with the caller.
pub const JOINTS: [&str; 22] = [
    "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "RightShoulder", "RightArm", "RightForeArm", "RightHand", "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase", "RightLeg", "RightShin", "RightFoot", "RightToeBase",
];
pub const IN: usize = 18;
pub const OUT: usize = JOINTS.len() * 6;
/// Leg length that makes a place a plain number near one.
const REACH: f32 = 0.84;
const MAGIC: &[u8; 8] = b"FPINST01";

/// Fully connected layers with smooth bends between them.
#[derive(Clone, Debug, PartialEq)]
pub struct Instinct {
    pub mean: [f32; IN],
    pub scale: [f32; IN],
    /// Sizes from `IN` to `OUT`, and per layer weights (row per output) then
    /// offsets.
    pub sizes: Vec<usize>,
    pub layers: Vec<(Vec<f32>, Vec<f32>)>,
    /// Where it learned, one line per source, as written by the trainer.
    pub sources: String,
}

/// The question for a pose: places seen from the hips, and which way is up.
#[must_use]
pub fn ask(hips: (Vec3, Quat), tips: [Vec3; 5]) -> [f32; IN] {
    let back = hips.1.inverse();
    let mut x = [0.0; IN];
    for (k, t) in tips.iter().enumerate() {
        x[k * 3..k * 3 + 3].copy_from_slice(&(back * (*t - hips.0) / REACH).to_array());
    }
    x[15..].copy_from_slice(&(back * Vec3::Y).to_array());
    x
}

/// A turn as its first two axes, which a network can learn without jumps.
#[must_use]
pub fn axes(q: Quat) -> [f32; 6] {
    let m = Mat3::from_quat(q);
    let (a, b) = (m.x_axis, m.y_axis);
    [a.x, a.y, a.z, b.x, b.y, b.z]
}

#[must_use]
pub fn turn(v: &[f32]) -> Quat {
    let a = Vec3::new(v[0], v[1], v[2]).normalize_or(Vec3::X);
    let b = Vec3::new(v[3], v[4], v[5]);
    let c = a.cross(b).normalize_or(Vec3::Z);
    Quat::from_mat3(&Mat3::from_cols(a, c.cross(a), c)).normalize()
}

/// Smooth bend and its slope.
#[must_use]
pub fn bend(x: f32) -> (f32, f32) {
    let s = 1.0 / (1.0 + (-x).exp());
    (x * s, s + x * s * (1.0 - s))
}

impl Instinct {
    /// Raw answer for a question from [`ask`].
    #[must_use]
    pub fn answer(&self, x: &[f32; IN]) -> Vec<f32> {
        let mut v: Vec<f32> = (0..IN).map(|i| (x[i] - self.mean[i]) * self.scale[i]).collect();
        let last = self.layers.len() - 1;
        for (l, (w, b)) in self.layers.iter().enumerate() {
            v = w.chunks_exact(v.len()).zip(b).map(|(row, b)| {
                let s = row.iter().zip(&v).map(|(a, b)| a * b).sum::<f32>() + b;
                if l == last { s } else { bend(s).0 }
            }).collect();
        }
        v
    }

    /// Local turns for `sk` (joints it does not know keep what `rot` has).
    /// Left and right are asked both ways round, so nobody is one-sided.
    pub fn pose(&self, sk: &Skeleton, hips: (Vec3, Quat), tips: [Vec3; 5], rot: &mut [Quat]) {
        let x = ask(hips, tips);
        let straight = self.answer(&x);
        let other = self.answer(&mirror(&x));
        for (k, n) in JOINTS.iter().enumerate() {
            let Some(j) = sk.names.iter().position(|m| m == n) else { continue };
            let o = twin(k);
            let q = turn(&other[o * 6..o * 6 + 6]);
            let q = Quat::from_xyzw(q.x, -q.y, -q.z, q.w);
            rot[j] = turn(&straight[k * 6..k * 6 + 6]).slerp(q, 0.5);
        }
        rot[0] = hips.1;
    }

    /// The whole answer: instinct, then every limb brought to its place by
    /// the joints that mind it least.
    pub fn fill(&self, sk: &Skeleton, body: &crate::comfort::Body, hips: (Vec3, Quat), tips: [Vec3; 5], g: &mut Globals) {
        let mut rot = vec![Quat::IDENTITY; sk.len()];
        self.pose(sk, hips, tips, &mut rot);
        sk.fk(hips.0, &rot, g);
        bring(sk, body, tips, g);
    }

    /// Lets a planned pose have the back, collar bones, elbows and knees that
    /// go with it: `share` of the way (`0..=1`) to what instinct says. Hips,
    /// hands, feet and head stay as they were planned, places and turns.
    pub fn advise(&self, sk: &Skeleton, body: &crate::comfort::Body, share: f32, g: &mut Globals) {
        let Some(at) = TIPS.iter().map(|n| sk.names.iter().position(|m| m == n)).collect::<Option<Vec<_>>>() else { return };
        let tips = std::array::from_fn(|k| g.pos[at[k]]);
        let hips = (g.pos[0], g.rot[0]);
        let mut rot = vec![Quat::IDENTITY; sk.len()];
        self.pose(sk, hips, tips, &mut rot);
        let mut said = Globals::default();
        sk.fk(hips.0, &rot, &mut said);
        let keep = g.rot.clone();
        let planned = |j: usize| at.contains(&j) || !JOINTS.contains(&sk.names[j].as_str()) || sk.names[j].ends_with("ToeBase");
        // Turns in the world, then back to local ones.
        let world: Vec<Quat> = (0..sk.len()).map(|j| if planned(j) { keep[j] } else { keep[j].slerp(said.rot[j], share) }).collect();
        for j in 0..sk.len() {
            rot[j] = sk.parents[j].map_or(world[j], |p| world[p].inverse() * world[j]).normalize();
        }
        sk.fk(hips.0, &rot, g);
        bring(sk, body, tips, g);
        for &j in &at[..4] {
            body.spin(g, j, keep[j] * g.rot[j].inverse());
        }
        // Most sources turn the palm in the wrist. In a real arm the forearm
        // rolls: it takes over what the wrist would have to twist.
        for &hand in &at[..2] {
            let Some(arm) = sk.parents[hand] else { continue };
            let bone = sk.offsets[hand].normalize_or(Vec3::X);
            let q = g.rot[arm].inverse() * keep[hand];
            let roll = 2.0 * q.xyz().dot(bone).atan2(q.w);
            let roll = (roll + PI).rem_euclid(TAU) - PI;
            body.spin(g, arm, Quat::from_axis_angle((g.rot[arm] * bone).normalize(), roll));
            body.spin(g, hand, keep[hand] * g.rot[hand].inverse());
        }
    }

    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut o = MAGIC.to_vec();
        let mut n = |x: usize| o.extend((x as u32).to_le_bytes());
        n(self.sizes.len());
        self.sizes.iter().for_each(|s| n(*s));
        n(self.sources.len());
        o.extend(self.sources.as_bytes());
        for v in self.mean.iter().chain(&self.scale).chain(self.layers.iter().flat_map(|l| l.0.iter().chain(&l.1))) {
            o.extend(v.to_le_bytes());
        }
        o
    }

    /// `None` if the bytes are not one of these or do not fit together.
    #[must_use]
    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        let mut at = b.strip_prefix(MAGIC)?;
        let mut take = |n: usize| -> Option<&[u8]> { let (a, r) = at.split_at_checked(n)?; at = r; Some(a) };
        let mut n = || -> Option<usize> { Some(u32::from_le_bytes(take(4)?.try_into().ok()?) as usize) };
        let count = n()?;
        if !(2..=9).contains(&count) { return None }
        let sizes = (0..count).map(|_| n()).collect::<Option<Vec<_>>>()?;
        let len = n()?;
        if sizes[0] != IN || sizes[count - 1] != OUT || sizes.iter().any(|s| *s == 0 || *s > 4096) { return None }
        let sources = String::from_utf8(take(len)?.to_vec()).ok()?;
        let mut f = |n: usize| -> Option<Vec<f32>> { let v: Vec<f32> = take(n * 4)?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(); v.iter().all(|x| x.is_finite()).then_some(v) };
        let mean = f(IN)?.try_into().ok()?;
        let scale = f(IN)?.try_into().ok()?;
        let layers = sizes.windows(2).map(|s| Some((f(s[0] * s[1])?, f(s[1])?))).collect::<Option<Vec<_>>>()?;
        at.is_empty().then_some(Self { mean, scale, sizes, layers, sources })
    }
}

/// Hands and feet to their places, whoever minds least moving most.
pub fn bring(sk: &Skeleton, body: &crate::comfort::Body, tips: [Vec3; 5], g: &mut Globals) {
    let j = |n: &str| sk.names.iter().position(|m| m == n);
    for _ in 0..2 {
        for (k, (tip, top)) in [("LeftHand", "LeftShoulder"), ("RightHand", "RightShoulder"), ("LeftFoot", "LeftLeg"), ("RightFoot", "RightLeg")].iter().enumerate() {
            let (Some(tip), Some(top)) = (j(tip), j(top)) else { continue };
            let chain = body.chain(top, tip);
            body.reach(g, &chain, tip, tips[k], &[]);
        }
    }
}

/// The question a mirror would ask.
#[must_use]
pub fn mirror(x: &[f32; IN]) -> [f32; IN] {
    let mut m = *x;
    for (a, b) in [(0, 3), (3, 0), (6, 9), (9, 6)] {
        m[a..a + 3].copy_from_slice(&x[b..b + 3]);
    }
    for i in (0..IN).step_by(3) {
        m[i] = -m[i];
    }
    m
}

/// The same joint on the other side.
#[must_use]
pub fn twin(k: usize) -> usize {
    match k { 0..=5 => k, 6..=9 => k + 4, 10..=13 => k - 4, 14..=17 => k + 4, _ => k - 4 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn some() -> Instinct {
        let sizes = vec![IN, 8, OUT];
        let mut s = 1u32;
        let mut r = |n: usize| (0..n).map(|_| { s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); (s >> 16) as f32 / 65536.0 - 0.5 }).collect::<Vec<_>>();
        let layers = sizes.windows(2).map(|w| (r(w[0] * w[1]), r(w[1]))).collect();
        Instinct { mean: [0.1; IN], scale: [1.0; IN], sizes, layers, sources: "own".into() }
    }

    #[test]
    fn it_reads_back_as_written_and_refuses_the_rest() {
        let a = some();
        let b = a.to_bytes();
        assert_eq!(Instinct::from_bytes(&b), Some(a));
        assert!(Instinct::from_bytes(&b[..b.len() - 1]).is_none());
        assert!(Instinct::from_bytes(b"something else entirely").is_none());
    }

    #[test]
    fn a_turn_survives_as_axes() {
        let q = Quat::from_euler(bevy_math::EulerRot::XYZ, 0.4, -1.1, 2.0);
        assert!(turn(&axes(q)).angle_between(q) < 1e-3);
    }

    /// Whatever the network says, a mirrored question gets the mirrored pose.
    #[test]
    fn nobody_is_one_sided() {
        let (n, sk) = (some(), crate::own::skeleton());
        let tips = [Vec3::new(0.5, 1.2, 0.2), Vec3::new(-0.2, 1.0, 0.4), Vec3::new(0.1, 0.1, 0.2), Vec3::new(-0.2, 0.1, -0.1), Vec3::new(0.05, 1.6, 0.1)];
        let x = |v: Vec3| Vec3::new(-v.x, v.y, v.z);
        let other = [x(tips[1]), x(tips[0]), x(tips[3]), x(tips[2]), x(tips[4])];
        let (mut a, mut b) = (vec![Quat::IDENTITY; sk.len()], vec![Quat::IDENTITY; sk.len()]);
        n.pose(&sk, (Vec3::Y, Quat::IDENTITY), tips, &mut a);
        n.pose(&sk, (Vec3::Y, Quat::IDENTITY), other, &mut b);
        for (k, name) in JOINTS.iter().enumerate() {
            let j = sk.find(&[name]).unwrap();
            let o = sk.find(&[JOINTS[twin(k)]]).unwrap();
            let q = Quat::from_xyzw(b[o].x, -b[o].y, -b[o].z, b[o].w);
            assert!(a[j].angle_between(q) < 2e-3, "{name}");
        }
    }
}

#[cfg(test)]
mod advice {
    use super::*;
    use crate::{comfort::Body, swim};

    /// Whatever the network says (this one always says T-pose), hands, feet
    /// and head stay where the move wants them, turned as it wants them.
    #[test]
    fn advice_leaves_hands_and_feet_in_their_places() {
        let rest = axes(Quat::IDENTITY);
        let net = Instinct { mean: [0.0; IN], scale: [1.0; IN], sizes: vec![IN, OUT], layers: vec![(vec![0.0; IN * OUT], (0..OUT).map(|i| rest[i % 6]).collect())], sources: String::new() };
        let s = swim::Swimmer::default();
        let body = Body::human(&s.sk);
        let tips = TIPS.map(|n| s.sk.find(&[n]).expect("our own skeleton"));
        let mut m = swim::Moment::default();
        for i in 0..20 {
            s.at(swim::Stroke::Crawl, i as f32 / 20.0, 0.0, &mut m);
            let mut plan = Globals::default();
            s.sk.fk(m.root, &m.rot, &mut plan);
            let mut g = plan.clone();
            net.advise(&s.sk, &body, 0.5, &mut g);
            for j in &tips[..4] {
                let off = g.pos[*j].distance(plan.pos[*j]);
                assert!(off < 0.02, "{} is {off} m off", s.sk.names[*j]);
                assert!(g.rot[*j].angle_between(plan.rot[*j]) < 0.01);
            }
            assert!(g.pos.iter().all(|p| p.is_finite()));
        }
    }
}
