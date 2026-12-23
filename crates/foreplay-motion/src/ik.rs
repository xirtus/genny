// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Foot locking: a planted foot keeps its world position until the motion
//! lifts it; two-bone leg IK reaches the lock, the foot keeps its animated
//! orientation, and locks fade in / out so nothing snaps.

use crate::skeleton::{Globals, Leg, Skeleton};
use bevy_math::{Mat3, Quat, Vec3};

fn angle_between(a: Vec3, b: Vec3) -> f32 {
    a.normalize_or_zero().dot(b.normalize_or_zero()).clamp(-1.0, 1.0).acos()
}

/// Two-bone IK on hip->knee->ankle reaching `target`; edits local
/// rotations of hip and knee and keeps the ankle's global rotation.
pub fn two_bone(sk: &Skeleton, rot: &mut [Quat], g: &mut Globals, root: Vec3, leg: Leg, target: Vec3) {
    // A second pass removes what acos loses near a straight knee.
    for _ in 0..2 {
        two_bone_once(sk, rot, g, root, leg, target);
        if (g.pos[leg.ankle] - target).length() < 5e-4 {
            break;
        }
    }
}

fn two_bone_once(sk: &Skeleton, rot: &mut [Quat], g: &mut Globals, root: Vec3, leg: Leg, target: Vec3) {
    let (a, b, c) = (g.pos[leg.hip], g.pos[leg.knee], g.pos[leg.ankle]);
    let foot_global = g.rot[leg.ankle];
    let lab = (b - a).length();
    let lcb = (b - c).length();
    let lat = (target - a).length().clamp(1e-3, lab + lcb - 1e-3);
    let ac_ab_0 = angle_between(c - a, b - a);
    let ba_bc_0 = angle_between(a - b, c - b);
    let ac_at_0 = angle_between(c - a, target - a);
    let ac_ab_1 = ((lcb * lcb - lab * lab - lat * lat) / (-2.0 * lab * lat)).clamp(-1.0, 1.0).acos();
    let ba_bc_1 = ((lat * lat - lab * lab - lcb * lcb) / (-2.0 * lab * lcb)).clamp(-1.0, 1.0).acos();
    // Bend plane; a straight leg (heel strike) has none, so use the plane
    // that puts the knee in front of the body (hips face +Z).
    let bent = (c - a).cross(b - a);
    let axis0 = if bent.length() > 1e-3 * lab * lcb { bent.normalize() } else { (c - a).cross(g.rot[0] * Vec3::Z).normalize_or_zero() };
    let axis1 = (c - a).cross(target - a).normalize_or_zero();
    let a_gr = g.rot[leg.hip];
    let b_gr = g.rot[leg.knee];
    let r0 = Quat::from_axis_angle(a_gr.inverse() * axis0, ac_ab_1 - ac_ab_0);
    let r1 = Quat::from_axis_angle(b_gr.inverse() * axis0, ba_bc_1 - ba_bc_0);
    let r2 = if axis1 == Vec3::ZERO { Quat::IDENTITY } else { Quat::from_axis_angle(a_gr.inverse() * axis1, ac_at_0) };
    rot[leg.hip] = (rot[leg.hip] * (r0 * r2)).normalize();
    rot[leg.knee] = (rot[leg.knee] * r1).normalize();
    sk.fk(root, rot, g);
    // Keep the animated foot orientation.
    rot[leg.ankle] = (g.rot[leg.knee].inverse() * foot_global).normalize();
    sk.fk(root, rot, g);
}

/// Two bones from `joints[0]` to `goal`, the middle joint towards `out`.
/// Arms rest along ±X with the elbow behind, legs along -Y with the knee ahead.
pub fn limb(sk: &Skeleton, g: &mut Globals, joints: [usize; 3], goal: Vec3, out: Vec3) {
    let [a, b, c] = joints;
    let (l1, l2) = (
        sk.offsets[b].length(),
        sk.offsets[c].length(),
    );
    let root = g.pos[a];
    let d = goal - root;
    let far = d.length().clamp((l1 - l2).abs() + 0.02, (l1 + l2) * 0.9985);
    let dir = d.normalize_or(Vec3::NEG_Y);
    let pole = (out - dir * out.dot(dir)).normalize_or(dir.any_orthonormal_vector());
    let along = (l1 * l1 - l2 * l2 + far * far) / (2.0 * far);
    let mid = root + dir * along + pole * (l1 * l1 - along * along).max(0.0).sqrt();
    let end = root + dir * far;
    let rest = sk.offsets[b].normalize();
    // The knee points forward (+Z), the elbow back.
    let front = if rest.y.abs() > 0.5 { pole } else { -pole };
    let turn = |to: Vec3| {
        let to = to.normalize();
        let front = (front - to * front.dot(to)).normalize_or(to.any_orthonormal_vector());
        let from = Mat3::from_cols(rest, Vec3::Z, rest.cross(Vec3::Z));
        Quat::from_mat3(&(Mat3::from_cols(to, front, to.cross(front)) * from.transpose()))
            .normalize()
    };
    g.rot[a] = turn(mid - root);
    g.rot[b] = turn(end - mid);
    g.pos[b] = mid;
    g.pos[c] = end;
}

/// Per-foot lock state.
#[derive(Clone, Copy, Debug, Default)]
pub struct FootLock {
    pub locked: bool,
    pub lock_pos: Vec3,
    /// 0..1 blend of the IK target between animation and lock.
    pub weight: f32,
    /// Last target (for smooth release).
    pub target: Vec3,
    /// Where the solved foot was last frame.
    pub shown: Vec3,
    /// Stretched out of a lock: wait for the motion to lift this foot.
    pub wait_lift: bool,
    /// Seconds this foot has stood beside where a standing body wants it.
    pub beside: f32,
}

pub struct FootLocks {
    pub feet: [FootLock; 2],
    /// Seconds to fade a lock in / out.
    pub fade: f32,
    /// Unlock when the animation foot drifts further than this, metres.
    pub max_stretch: f32,
    /// Standing on both feet, a foot this far (metres) from where the motion
    /// has it gets put right by a small step.
    pub settle: f32,
}

impl Default for FootLocks {
    fn default() -> Self {
        Self { feet: [FootLock::default(); 2], fade: 0.15, max_stretch: 0.3, settle: 0.035 }
    }
}

impl FootLocks {
    /// Update locks from contact flags and pin feet. `g` holds globals of
    /// `rot`/`root` on entry and is updated.
    pub fn solve(&mut self, sk: &Skeleton, legs: [Leg; 2], contact: [bool; 2], rot: &mut [Quat], root: Vec3, g: &mut Globals, dt: f32) {
        for (k, leg) in legs.iter().enumerate() {
            let anim = g.pos[leg.ankle];
            let standing = contact == [true; 2] && self.feet.iter().all(|f| f.locked);
            let f = &mut self.feet[k];
            let off = Vec3::new(anim.x - f.lock_pos.x, 0.0, anim.z - f.lock_pos.z).length();
            f.beside = if standing && off > self.settle { f.beside + dt } else { 0.0 };
            if !contact[k] {
                f.wait_lift = false;
            }
            if contact[k] && !f.locked && !f.wait_lift {
                f.locked = true;
                // Plant exactly where the foot is shown and hold it at full
                // weight at once: nothing to blend, so nothing slides.
                f.lock_pos = if f.weight > 0.0 { f.shown } else { anim };
                f.weight = 1.0;
            }
            if f.locked && (!contact[k] || (anim - f.lock_pos).length() > self.max_stretch || f.beside > 0.25) {
                f.wait_lift = contact[k];
                f.locked = false;
            }
            let rate = dt / self.fade.max(1e-3);
            f.weight = if f.locked { (f.weight + rate).min(1.0) } else { (f.weight - rate).max(0.0) };
            if f.locked {
                f.target = f.lock_pos;
            }
            if f.weight > 0.0 {
                let w = f.weight * f.weight * (3.0 - 2.0 * f.weight);
                let mut target = anim.lerp(f.target, w);
                if f.wait_lift {
                    // The print is out of reach but the motion still stands:
                    // take a quick step to the new one, never drag the foot.
                    let far = Vec3::new(anim.x - f.target.x, 0.0, anim.z - f.target.z).length();
                    target.y += (far * 0.45).min(0.08) * (std::f32::consts::PI * f.weight).sin();
                }
                two_bone(sk, rot, g, root, *leg, target);
            }
            f.shown = g.pos[leg.ankle];
            if f.weight == 0.0 {
                // The quick step has landed: plant again.
                f.wait_lift = false;
            }
        }
    }
}
