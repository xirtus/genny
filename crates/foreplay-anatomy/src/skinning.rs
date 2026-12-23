// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Skin that keeps its thickness round a bent joint.
//!
//! Averaging bone matrices pulls the skin between two bones toward the joint:
//! a hip raised for a kick or a folded elbow creases like paper. Here each
//! point turns about the joint instead (dual quaternion blending, Kavan et
//! al. 2007). Between trunk and upper arm the plain average stays, because
//! [`GennyBody::raise_arms`](crate::rigged::GennyBody::raise_arms) already
//! mends that joint for it.

use crate::pose::{Affine, affine_point};

/// A bone's turn and shift: a unit quaternion (x, y, z, w) and its dual part.
#[derive(Clone, Copy, Debug)]
struct Dual {
    real: [f32; 4],
    dual: [f32; 4],
}

impl Dual {
    /// `m` must be a turn and a shift only.
    fn new(m: &Affine) -> Self {
        let r = turn(m);
        let [x, y, z, w] = r;
        let t = [0.5 * m[0][3], 0.5 * m[1][3], 0.5 * m[2][3]];
        Self {
            real: r,
            dual: [
                t[0] * w + t[1] * z - t[2] * y,
                -t[0] * z + t[1] * w + t[2] * x,
                t[0] * y - t[1] * x + t[2] * w,
                -(t[0] * x + t[1] * y + t[2] * z),
            ],
        }
    }
}

/// The unit quaternion of a rotation matrix.
fn turn(m: &Affine) -> [f32; 4] {
    let (a, b, c) = (m[0][0], m[1][1], m[2][2]);
    let q = if a + b + c > 0.0 {
        [m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1], 1.0 + a + b + c]
    } else if a >= b && a >= c {
        [1.0 + a - b - c, m[0][1] + m[1][0], m[0][2] + m[2][0], m[2][1] - m[1][2]]
    } else if b >= c {
        [m[0][1] + m[1][0], 1.0 + b - a - c, m[1][2] + m[2][1], m[0][2] - m[2][0]]
    } else {
        [m[0][2] + m[2][0], m[1][2] + m[2][1], 1.0 + c - a - b, m[1][0] - m[0][1]]
    };
    let n = dot(q, q).sqrt().recip();
    q.map(|v| v * n)
}

fn dot(a: [f32; 4], b: [f32; 4]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Blends a rest skin between bones, up to four per point. `arms` are the
/// upper arm bones.
pub fn blend(rest: &[[f32; 3]], bones: &[[u32; 4]], weights: &[[f32; 4]], mats: &[Affine], arms: [Arm; 2]) -> Vec<[f32; 3]> {
    let duals: Vec<Dual> = mats.iter().map(Dual::new).collect();
    rest.iter()
        .zip(bones.iter().zip(weights))
        .map(|(p, (b, w))| {
            let flat = shoulder(b, w, &arms);
            let round = if flat < 1.0 { about(&duals, b, w, *p) } else { [0.0; 3] };
            if flat <= 0.0 {
                return round;
            }
            let mut plain = [0.0f32; 3];
            for k in 0..4 {
                if w[k] > 0.0 {
                    let q = affine_point(&mats[b[k] as usize], *p);
                    for a in 0..3 {
                        plain[a] += q[a] * w[k];
                    }
                }
            }
            [0, 1, 2].map(|a| round[a] + (plain[a] - round[a]) * flat)
        })
        .collect()
}

/// The bones of one arm that meet at its elbow.
#[derive(Clone, Copy, Debug, Default)]
pub struct Arm {
    pub humerus: u32,
    pub forearm: u32,
}

/// How far a point lies on a shoulder joint: 1 where trunk and upper arm both
/// pull on it, 0 out on either of them.
fn shoulder(b: &[u32; 4], w: &[f32; 4], arms: &[Arm; 2]) -> f32 {
    let (mut arm, mut trunk) = (0.0f32, 0.0f32);
    for k in 0..4 {
        if arms.iter().any(|a| a.humerus == b[k]) {
            arm += w[k];
        } else if !arms.iter().any(|a| a.forearm == b[k]) {
            trunk += w[k];
        }
    }
    (arm.min(trunk) * 10.0).min(1.0)
}

/// `p` carried by the blended turn and shift.
fn about(duals: &[Dual], b: &[u32; 4], w: &[f32; 4], p: [f32; 3]) -> [f32; 3] {
    let first = duals[b[0] as usize].real;
    let (mut r, mut d) = ([0.0f32; 4], [0.0f32; 4]);
    for k in 0..4 {
        if w[k] > 0.0 {
            let q = &duals[b[k] as usize];
            // The same turn has two signs: take the near one.
            let s = if dot(q.real, first) < 0.0 { -w[k] } else { w[k] };
            for a in 0..4 {
                r[a] += q.real[a] * s;
                d[a] += q.dual[a] * s;
            }
        }
    }
    let n = dot(r, r).sqrt().max(1e-9).recip();
    let (r, d) = (r.map(|v| v * n), d.map(|v| v * n));
    let (v, e) = ([r[0], r[1], r[2]], [d[0], d[1], d[2]]);
    let inner = cross(v, p);
    let swing = cross(v, [inner[0] + r[3] * p[0], inner[1] + r[3] * p[1], inner[2] + r[3] * p[2]]);
    let side = cross(v, e);
    [0, 1, 2].map(|a| p[a] + 2.0 * (swing[a] + r[3] * e[a] - d[3] * v[a] + side[a]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A turn by `deg` about the z axis through `at`.
    fn bend(deg: f32, at: [f32; 3]) -> Affine {
        let (s, c) = deg.to_radians().sin_cos();
        [[c, -s, 0.0, at[0] - c * at[0] + s * at[1]], [s, c, 0.0, at[1] - s * at[0] - c * at[1]], [0.0, 0.0, 1.0, 0.0]]
    }

    #[test]
    fn a_single_bone_carries_its_skin_exactly() {
        for deg in [-179.0, -120.0, -5.0, 0.0, 60.0, 175.0] {
            let m = bend(deg, [0.3, 1.1, -0.2]);
            let p = [0.7, 0.9, 0.1];
            let got = blend(&[p], &[[0; 4]], &[[1.0, 0.0, 0.0, 0.0]], &[m], [Arm { humerus: 9, forearm: 9 }; 2])[0];
            let want = affine_point(&m, p);
            assert!((0..3).all(|a| (got[a] - want[a]).abs() < 1e-5), "{deg}: {got:?} {want:?}");
        }
    }

    #[test]
    fn a_folded_joint_keeps_its_thickness() {
        let still = bend(0.0, [0.0; 3]);
        let at = [0.2, 1.0, 0.0];
        let p = [0.2, 1.06, 0.0];
        let arms = [Arm { humerus: 9, forearm: 9 }; 2];
        for deg in [30.0, 90.0, 140.0] {
            let q = blend(&[p], &[[0, 1, 0, 0]], &[[0.5, 0.5, 0.0, 0.0]], &[still, bend(deg, at)], arms)[0];
            let r = ((q[0] - at[0]).powi(2) + (q[1] - at[1]).powi(2) + q[2].powi(2)).sqrt();
            assert!((r - 0.06).abs() < 1e-4, "{deg}: {r}");
        }
    }
}
