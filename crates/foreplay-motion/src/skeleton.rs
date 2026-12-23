// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Skeletons, clips, forward kinematics and the leg roles the runtime needs.

use bevy_math::{Quat, Vec3};

/// Joint tree; joint 0 is the root (hips). Parents come before children.
#[derive(Clone, Debug)]
pub struct Skeleton {
    pub names: Vec<String>,
    pub parents: Vec<Option<usize>>,
    /// Rest offset from the parent, metres.
    pub offsets: Vec<Vec3>,
}

/// Local rotations per frame plus the root (hips) position per frame.
#[derive(Clone, Debug)]
pub struct Clip {
    pub fps: f32,
    pub root: Vec<Vec3>,
    pub rot: Vec<Vec<Quat>>,
}

impl Clip {
    pub fn len(&self) -> usize {
        self.rot.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rot.is_empty()
    }

    /// The same motion for a body `k` times the size.
    pub fn scaled(&self, k: f32) -> Clip {
        Clip { root: self.root.iter().map(|p| *p * k).collect(), ..self.clone() }
    }
}

/// Global joint positions and rotations.
#[derive(Clone, Debug, Default)]
pub struct Globals {
    pub pos: Vec<Vec3>,
    pub rot: Vec<Quat>,
}

impl Skeleton {
    pub fn len(&self) -> usize {
        self.names.len()
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// The same skeleton `k` times the size.
    pub fn scaled(&self, k: f32) -> Skeleton {
        Skeleton { offsets: self.offsets.iter().map(|o| *o * k).collect(), ..self.clone() }
    }

    pub fn find(&self, candidates: &[&str]) -> Option<usize> {
        candidates.iter().find_map(|c| self.names.iter().position(|n| n.eq_ignore_ascii_case(c)))
    }

    /// Forward kinematics from root position + local rotations.
    pub fn fk(&self, root: Vec3, rot: &[Quat], out: &mut Globals) {
        let n = self.len();
        out.pos.resize(n, Vec3::ZERO);
        out.rot.resize(n, Quat::IDENTITY);
        for j in 0..n {
            match self.parents[j] {
                None => {
                    out.pos[j] = root;
                    out.rot[j] = rot[j];
                }
                Some(p) => {
                    out.rot[j] = out.rot[p] * rot[j];
                    out.pos[j] = out.pos[p] + out.rot[p] * self.offsets[j];
                }
            }
        }
    }
}

/// One leg: hip (thigh) -> knee -> ankle -> toe.
#[derive(Clone, Copy, Debug)]
pub struct Leg {
    pub hip: usize,
    pub knee: usize,
    pub ankle: usize,
    pub toe: usize,
}

/// The joints the runtime reads by role.
#[derive(Clone, Copy, Debug)]
pub struct Rig {
    pub hips: usize,
    pub legs: [Leg; 2],
}

impl Rig {
    /// Find roles by common names (Motifect/SOMA, Mixamo, Genny-style).
    pub fn detect(sk: &Skeleton) -> Option<Rig> {
        let leg = |s: &str| -> Option<Leg> {
            Some(Leg {
                hip: sk.find(&[&format!("{s}UpLeg"), &format!("{s}Leg"), &format!("{s}Thigh"), &format!("femur.{}", &s[..1])])?,
                knee: sk.find(&[&format!("{s}Shin"), &format!("{s}Knee"), &format!("{s}Calf"), &format!("tibia.{}", &s[..1])]).or_else(|| {
                    // Mixamo: UpLeg -> Leg -> Foot
                    sk.find(&[&format!("{s}UpLeg")]).and_then(|_| sk.find(&[&format!("{s}Leg")]))
                })?,
                ankle: sk.find(&[&format!("{s}Foot"), &format!("{s}Ankle"), &format!("talus.{}", &s[..1])])?,
                toe: sk.find(&[&format!("{s}ToeBase"), &format!("{s}Toe"), &format!("{s}Ball")])?,
            })
        };
        Some(Rig { hips: 0, legs: [leg("Left")?, leg("Right")?] })
    }
}

/// Heading (yaw about +Y) of a rotation whose forward is +Z.
pub fn yaw_of(q: Quat) -> f32 {
    let f = q * Vec3::Z;
    f.x.atan2(f.z)
}

pub fn yaw_quat(yaw: f32) -> Quat {
    Quat::from_rotation_y(yaw)
}

pub fn wrap_pi(a: f32) -> f32 {
    (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

/// Mirror a clip left <-> right (reflect across the character's YZ plane,
/// swap `Left*` and `Right*` joints). Assumes a symmetric rest skeleton.
pub fn mirror_clip(sk: &Skeleton, clip: &Clip) -> Clip {
    let swap: Vec<usize> = sk
        .names
        .iter()
        .enumerate()
        .map(|(j, n)| {
            let other = if let Some(r) = n.strip_prefix("Left") {
                format!("Right{r}")
            } else if let Some(r) = n.strip_prefix("Right") {
                format!("Left{r}")
            } else {
                return j;
            };
            sk.names.iter().position(|m| *m == other).unwrap_or(j)
        })
        .collect();
    let mq = |q: Quat| Quat::from_xyzw(q.x, -q.y, -q.z, q.w);
    Clip {
        fps: clip.fps,
        root: clip.root.iter().map(|p| Vec3::new(-p.x, p.y, p.z)).collect(),
        rot: clip.rot.iter().map(|r| (0..r.len()).map(|j| mq(r[swap[j]])).collect()).collect(),
    }
}
