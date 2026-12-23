// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The inner body in motion: one fit, then any pose in milliseconds.
//!
//! [`InnerRig::new`] fits a [`BodyScan`] into a person once, standing with the
//! arms lowered, and works out which bones carry every point. [`InnerRig::pose`]
//! then follows the same bone matrices as the skin. Bones stay rigid. Soft
//! parts go with the bones where they touch them and with the skin where they
//! lie under it, so a layer never crosses the one above it by much.

use bevy_math::{Affine3A, Mat3A, Quat, Vec3, Vec3A};
use foreplay_anatomy::pose::{Affine, PoseSpec, bone_index};

use crate::inner_body::{BodyScan, Tissue, Tree, parallel, segment_names};
use crate::person::{Person, PersonError};

/// Bones of a person's skeleton and their shares in moving one point.
pub(crate) type Ride = [(u16, f32); 4];

/// The stance the scan is fitted in: upright, arms lowered 66 degrees.
#[must_use]
pub fn fit_stance() -> PoseSpec {
    let mut p = PoseSpec::rest();
    p.rotate_sym("humerus", [0.0, 0.0, 1.0], -66.0);
    p.rotate_sym("femur", [0.0, 0.0, 1.0], 4.0);
    p
}

/// A scan fitted into one person and tied to their skeleton.
#[derive(Clone, Debug)]
pub struct InnerRig {
    pub scan: &'static BodyScan,
    /// Every part in [`fit_stance`], metres.
    pub stance: Vec<Vec<Vec3>>,
    /// The skin in the same stance.
    pub stance_skin: Vec<Vec3>,
    /// What each point rides on.
    pub(crate) rides: Vec<Vec<Ride>>,
    pub(crate) skin_rides: Vec<Ride>,
    /// Nearest skin point and how closely the point follows it, 0..1.
    pub(crate) under: Vec<Vec<(u32, f32)>>,
    /// Takes a point of the stance back to the skeleton's own rest.
    undo: Vec<Affine3A>,
    /// Thigh, shin and the knee between them in the stance, left then right.
    knees: [(usize, usize, Vec3A); 2],
}

/// How far a kneecap turns with the shin, the thigh holding still.
pub(crate) const KNEECAP: f32 = 0.55;

pub(crate) fn affine(m: &Affine) -> Affine3A {
    let c = |k: usize| Vec3A::new(m[0][k], m[1][k], m[2][k]);
    Affine3A { matrix3: Mat3A::from_cols(c(0), c(1), c(2)), translation: c(3) }
}

/// The moves of a point that several bones share.
pub(crate) fn mix(moves: &[Affine3A], ride: &Ride) -> Affine3A {
    let mut m = Mat3A::ZERO;
    let mut t = Vec3A::ZERO;
    for &(b, w) in ride {
        if w > 0.0 {
            let a = &moves[b as usize];
            m += a.matrix3 * w;
            t += a.translation * w;
        }
    }
    Affine3A { matrix3: m, translation: t }
}

fn gather(all: impl IntoIterator<Item = (u16, f32)>) -> Ride {
    let mut v: Vec<(u16, f32)> = Vec::new();
    for (b, w) in all {
        match v.iter_mut().find(|x| x.0 == b) {
            Some(x) => x.1 += w,
            None => v.push((b, w)),
        }
    }
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v.resize(4, (0, 0.0));
    let sum = v[..4].iter().map(|x| x.1).sum::<f32>().max(1e-12);
    [0, 1, 2, 3].map(|k| (v[k].0, v[k].1 / sum))
}

impl InnerRig {
    /// Fits the scan into `person`. Takes seconds: do it at load.
    ///
    /// # Errors
    /// If the person's skeleton lacks a bone or the fit fails.
    pub fn new(person: &Person, scan: &'static BodyScan) -> Result<Self, PersonError> {
        let mats = person.bone_matrices(&fit_stance())?;
        let skin = person.skin(&mats);
        let mesh = person.mesh(&skin);
        let cover: Vec<Vec3> = mesh.positions.iter().map(|&p| p.into()).collect();
        let faces: Vec<[u32; 3]> = mesh.indices.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let body = scan.fit(person, &skin, (&cover, &faces))?;

        let names = segment_names();
        let bone = |n: &str| bone_index(&person.anatomy, n).map(|i| i as u16).ok_or_else(|| PersonError::Pose(format!("no bone {n}")));
        // The skeleton's bone for each segment of the fit; the trunk has many.
        let mut carrier = Vec::new();
        for n in &names {
            let Some((s, part)) = n.split_once('_') else {
                carrier.push(if n == "head" { Some(bone("skull")?) } else { None });
                continue;
            };
            let s = s.to_uppercase();
            let b = part.as_bytes();
            let name = match part {
                "arm" => "humerus".into(),
                "ulna" => "ulna".into(),
                "radius" => "radius".into(),
                "hand" => "carpal_proximal".into(),
                "thigh" => "femur".into(),
                "shin" => "tibia".into(),
                "foot" => "talus".into(),
                "toes" => "toe_phalanx_proximal_3".into(),
                "clav" => "clavicle".into(),
                "scap" => "scapula".into(),
                "f00" => "metacarpal_1".into(),
                "f01" => "finger_proximal_1".into(),
                "f02" => "finger_distal_1".into(),
                _ => format!("finger_{}_{}", ["proximal", "middle", "distal"][usize::from(b[2] - b'0').min(2)], b[1] - b'0' + 1),
            };
            carrier.push(Some(bone(&format!("{name}.{s}"))?));
        }

        let stance_skin: Vec<Vec3> = skin.iter().map(|&p| p.into()).collect();
        let skin_rides: Vec<Ride> = person
            .body
            .bones
            .iter()
            .zip(&person.body.weights)
            .map(|(b, w)| [0, 1, 2, 3].map(|k| (b[k] as u16, w[k])))
            .collect();
        // Points of the trunk take the spine's shares of the skin beside them.
        let limb: Vec<bool> = (0..person.anatomy.bones().len())
            .map(|i| person.anatomy.bone_name(i).is_none_or(|n| n.ends_with(".L") || n.ends_with(".R") || n == "mandible"))
            .collect();
        let spine: Vec<Option<Ride>> = skin_rides
            .iter()
            .map(|r| {
                let own = || r.iter().copied().filter(|x| x.1 > 0.0 && !limb[x.0 as usize]);
                (own().map(|x| x.1).sum::<f32>() > 0.6).then(|| gather(own()))
            })
            .collect();
        let spine_of = |p: Vec3, tree: &Tree| -> Ride {
            // A few heights around the point, so the spine bends evenly.
            let near = [-0.03, 0.0, 0.03].into_iter().filter_map(|y| tree.nearest(p + Vec3::Y * y, 1.0, |k| spine[k as usize].is_some()));
            gather(near.filter_map(|(_, k)| spine[k as usize]).flatten())
        };
        let tree = Tree::new(stance_skin.iter().copied());
        let hard = |t: Tissue| matches!(t, Tissue::Bone | Tissue::Tooth);
        let bones = Tree::new(scan.parts.iter().zip(&body.positions).filter(|(p, _)| hard(p.tissue)).flat_map(|(_, q)| q.iter().copied()));
        let mandible = bone("mandible")?;
        let all: Vec<usize> = (0..scan.parts.len()).collect();
        let made: Vec<(Vec<Ride>, Vec<(u32, f32)>)> = parallel(&all, |&i| {
            let (part, pos, follows) = (&scan.parts[i], &body.positions[i], &body.follows[i]);
            let deep = !matches!(part.tissue, Tissue::Muscle | Tissue::Fascia | Tissue::Guide | Tissue::Vein | Tissue::Gland);
            let whole = pos.iter().sum::<Vec3>() / pos.len().max(1) as f32;
            if hard(part.tissue) {
                let seg = follows.first().map_or(0, |f| f[0].0 as usize);
                let side = if part.name.contains("left") { "L" } else { "R" };
                let jaw = part.name == "mandible" || part.tissue == Tissue::Tooth && pos.iter().all(|p| p.y < bones_mouth(scan, &body.positions));
                let ride = if jaw {
                    gather([(mandible, 1.0)])
                } else if part.name.contains("patella") {
                    // Held by its tendon to the shin, gliding on the thigh.
                    gather([((mats.len() + usize::from(side == "R")) as u16, 1.0)])
                } else {
                    carrier[seg].map_or_else(|| spine_of(whole, &tree), |b| gather([(b, 1.0)]))
                };
                return (vec![ride; pos.len()], vec![(0, 0.0); pos.len()]);
            }
            let mut under = Vec::with_capacity(pos.len());
            let mut rides: Vec<Ride> = pos
                .iter()
                .zip(follows)
                .map(|(&p, f)| {
                    let bony = f.iter().filter(|x| x.1 > 0.0).flat_map(|&(s, w)| {
                        let r = carrier[s as usize].map_or_else(|| spine_of(p, &tree), |b| gather([(b, 1.0)]));
                        r.map(|(b, x)| (b, x * w))
                    });
                    let (d, k) = tree.nearest(p, 0.4, |_| true).unwrap_or((0.16, 0));
                    let bone = bones.nearest(p, 0.2, |_| true).map_or(0.2, |x| x.0.sqrt());
                    let f = if deep { 0.0 } else { bone / (bone + d.sqrt()).max(1e-6) };
                    under.push((k, f * f * (3.0 - 2.0 * f)));
                    gather(bony.map(|(b, w)| (b, w * (1.0 - f))).chain(skin_rides[k as usize].map(|(b, w)| (b, w * f))))
                })
                .collect();
            // Even out, so no fold starts at a border between two carriers.
            let mut ring: Vec<[u32; 2]> = part.triangles.iter().flat_map(|t| [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]]).map(|[a, b]| [a.min(b), a.max(b)]).collect();
            ring.sort_unstable();
            ring.dedup();
            let mut beside = vec![Vec::new(); pos.len()];
            for [a, b] in ring {
                beside[a as usize].push(b);
                beside[b as usize].push(a);
            }
            for _ in 0..6 {
                rides = (0..pos.len())
                    .map(|v| {
                        let share = 0.6 / beside[v].len().max(1) as f32;
                        let own = rides[v].map(|(b, w)| (b, w * 0.4));
                        gather(own.into_iter().chain(beside[v].iter().flat_map(|&u| rides[u as usize].map(|(b, w)| (b, w * share)))))
                    })
                    .collect();
            }
            (rides, under)
        });
        let mut knees = [(0, 0, Vec3A::ZERO); 2];
        for (k, s) in knees.iter_mut().zip(["L", "R"]) {
            let (thigh, shin) = (usize::from(bone(&format!("femur.{s}"))?), usize::from(bone(&format!("tibia.{s}"))?));
            let h = person.anatomy.bones()[shin].head;
            *k = (thigh, shin, affine(&mats[shin]).transform_point3a(Vec3A::new(h[0], h[1], h[2])));
        }
        let (rides, under) = made.into_iter().unzip();
        Ok(Self {
            scan,
            stance: body.positions,
            stance_skin,
            rides,
            skin_rides,
            under,
            undo: mats.iter().map(|m| affine(m).inverse()).collect(),
            knees,
        })
    }

    /// How each bone moves a point of the stance to the pose of `mats`, and
    /// after them the left and right kneecap.
    pub(crate) fn moves(&self, mats: &[Affine]) -> Vec<Affine3A> {
        let mut moves: Vec<Affine3A> = mats.iter().zip(&self.undo).map(|(m, u)| affine(m) * *u).collect();
        for (thigh, shin, knee) in self.knees {
            let t = moves[thigh];
            let bent = Quat::from_mat3a(&(t.matrix3.transpose() * moves[shin].matrix3)).normalize();
            let part = Mat3A::from_quat(Quat::IDENTITY.slerp(bent, KNEECAP));
            moves.push(t * Affine3A { matrix3: part, translation: knee - part * knee });
        }
        moves
    }

    /// Every part in the pose of `mats` ([`Person::bone_matrices`]), with
    /// `skin` the person's skin in that same pose.
    #[must_use]
    pub fn pose(&self, mats: &[Affine], skin: &[[f32; 3]]) -> Vec<Vec<Vec3>> {
        self.pose_with(mats, skin, |_, _| Vec3::ZERO)
    }

    /// [`InnerRig::pose`] with an extra move, in the stance, per part and point.
    pub(crate) fn pose_with(&self, mats: &[Affine], skin: &[[f32; 3]], add: impl Fn(usize, usize) -> Vec3 + Sync) -> Vec<Vec<Vec3>> {
        let moves = self.moves(mats);
        // What the skin did beyond following its bones.
        let more: Vec<Vec3> = self
            .stance_skin
            .iter()
            .zip(&self.skin_rides)
            .zip(skin)
            .map(|((&p, r), &now)| Vec3::from(now) - mix(&moves, r).transform_point3(p))
            .collect();
        let all: Vec<usize> = (0..self.stance.len()).collect();
        parallel(&all, |&i| {
            let points = self.stance[i].iter().zip(&self.rides[i]).zip(&self.under[i]).enumerate();
            points.map(|(v, ((&p, r), &(k, f)))| mix(&moves, r).transform_point3(p + add(i, v)) + more[k as usize] * f).collect()
        })
    }
}

/// The height between the two rows of teeth.
fn bones_mouth(scan: &BodyScan, at: &[Vec<Vec3>]) -> f32 {
    let teeth = scan.parts.iter().zip(at).filter(|(p, _)| p.tissue == Tissue::Tooth);
    let mid: Vec<f32> = teeth.map(|(_, q)| q.iter().map(|p| p.y).sum::<f32>() / q.len().max(1) as f32).collect();
    let (lo, hi) = mid.iter().fold((f32::MAX, f32::MIN), |(l, h), &y| (l.min(y), h.max(y)));
    (lo + hi) * 0.5
}
