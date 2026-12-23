// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Real people in moves for two ([`foreplay_motion::duo`]): what a partner
//! can feel of them is measured from their own skin.
//!
//! ```no_run
//! use foreplay_motion::duo::{Duo, Kind, Together};
//! use foreplay_people::{Partner, Person};
//! let people = [Person::random(1).unwrap(), Person::random(2).unwrap()];
//! let mut two = [0, 1].map(|k| Partner::new(&people[k]).unwrap());
//! let hug = Duo::new(Kind::Hug, [two[0].build.clone(), two[1].build.clone()], 7);
//! let mut now = Together::default();
//! hug.at(1.5, &mut now);
//! let skins = [0, 1].map(|k| people[k].pose(&two[k].pose(&now, k)));
//! ```

use crate::grip::Hands;
use crate::motion::bend_fingers;
use crate::mover::{body_bones, pose_spec};
use crate::{Person, PoseSpec, Side};
use bevy_math::{Quat, Vec3};
use foreplay_motion::body::{BodyDriver, BodyPose, GENNY};
use foreplay_motion::duo::{Build, Fingers, Palm, Shape, Together};
use foreplay_motion::own;

/// Somebody who can do things together with somebody else.
pub struct Partner {
    /// For [`foreplay_motion::duo::Duo::new`].
    pub build: Build,
    driver: BodyDriver,
    pose: BodyPose,
}

impl Partner {
    /// Measures `person` (a few milliseconds). `None` without leg or finger
    /// joints.
    #[must_use]
    pub fn new(person: &Person) -> Option<Self> {
        let bones = body_bones(person);
        let sk = own::skeleton();
        let size = BodyDriver::new(&sk, &GENNY, bones.clone())?.leg_ratio;
        let mut sk = sk.scaled(size);
        // Their own shoulders and arms, so that a hand gets where it is sent
        // without a bend that nobody asked for.
        let first = BodyDriver::new(&sk, &GENNY, bones.clone())?;
        let mut pose = BodyPose::default();
        let mut upright = Build::upright(&sk, size);
        first.copy(&upright, 0.0, &mut pose);
        for (side, name) in ["Left", "Right"].into_iter().enumerate() {
            let [arm, fore, hand] = ["Arm", "ForeArm", "Hand"].map(|j| sk.find(&[&format!("{name}{j}")]));
            let (arm, fore, hand) = (arm?, fore?, hand?);
            let elbow = first.bones[first.hand(side)].parent?;
            let at = [first.shoulder(side, &pose), pose.pos[elbow], pose.pos[first.hand(side)]];
            sk.offsets[arm] += at[0] - upright.pos[arm];
            sk.offsets[fore] = sk.offsets[fore].normalize() * at[1].distance(at[0]);
            sk.offsets[hand] = sk.offsets[hand].normalize() * at[2].distance(at[1]);
        }
        let driver = BodyDriver::new(&sk, &GENNY, bones)?;
        upright = Build::upright(&sk, size);
        driver.copy(&upright, 1.0, &mut pose);
        let skin = person.pose(&pose_spec(&driver, &pose, 0.0)).ok()?;
        // Arms are not in the way of a hand on the back.
        let arm = |mut b: usize| loop {
            let bone = &driver.bones[b];
            if bone.name.starts_with("humerus") {
                return true;
            }
            match bone.parent {
                Some(p) => b = p,
                None => return false,
            }
        };
        let arms: Vec<bool> = (0..driver.bones.len()).map(arm).collect();
        let mut trunk = vec![];
        for t in person.triangles() {
            if t.iter().any(|v| arms[person.body.bones[*v as usize][0] as usize]) {
                continue;
            }
            let [a, b, c] = t.map(|v| Vec3::from(skin[v as usize]));
            let n = (a.distance(b).max(b.distance(c)).max(c.distance(a)) / 0.006).ceil().max(1.0);
            for i in 0..=n as u32 {
                for j in 0..=n as u32 - i {
                    trunk.push(a + (b - a) * (i as f32 / n) + (c - a) * (j as f32 / n));
                }
            }
        }
        let shape = Shape::measure(&sk, &upright, &trunk, person.height_m);
        // On the way from rest to a flat hand straight out.
        let mut palms = Hands::new(person)?.flat();
        for (side, p) in palms.iter_mut().enumerate() {
            let q = pose.world[driver.hand(side)];
            *p = Palm { at: q * p.at, faces: q * p.faces, fingers: q * p.fingers };
        }
        Some(Self { build: Build { sk, shape, palms, size }, driver, pose })
    }

    /// The pose of partner `who` (0 or 1) for [`Person::pose`]; the middle
    /// between the two is the origin.
    pub fn pose(&mut self, now: &Together, who: usize) -> PoseSpec {
        self.driver.copy(&now.bodies[who], 1.0, &mut self.pose);
        let mut spec = pose_spec(&self.driver, &self.pose, 0.0);
        for (side, f) in [Side::Left, Side::Right].into_iter().zip(now.fingers[who]) {
            bend_fingers(&mut spec, side, bends(f));
        }
        spec
    }

    /// Where the skull's joint is after [`Self::pose`], and its turn from
    /// rest: for eyes, hair and hats that ride on the head.
    #[must_use]
    pub fn skull(&self) -> (Vec3, Quat) {
        let bone = self.driver.bones.iter().position(|b| b.name == "skull");
        bone.map_or((Vec3::ZERO, Quat::IDENTITY), |i| (self.pose.pos[i], self.pose.world[i]))
    }
}

/// How far each finger bends, from the thumb on.
fn bends(f: Fingers) -> [f32; 5] {
    let fist = f.curl;
    let all = fist + (0.5 - fist) * f.clasp;
    [all, all * (1.0 - f.point), all, all, all]
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_motion::duo::{Duo, Kind};

    /// Every hand that touches lies on the partner's real skin, whose
    /// vertices are about a centimetre apart.
    #[test]
    fn hands_lie_on_real_skin() {
        for pair in [[1, 2], [4, 5], [6, 7]] {
            let people = pair.map(|n| Person::random(n).unwrap());
            let mut two = [0, 1].map(|k| Partner::new(&people[k]).unwrap());
            for (kind, hands, at, near) in [(Kind::Hug, 0..2, 1.5, 0.035), (Kind::Handshake, 1..2, 0.8, 0.012)] {
                let duo = Duo::new(kind, [two[0].build.clone(), two[1].build.clone()], 7);
                let mut now = Together::default();
                duo.at(duo.touch() + at, &mut now);
                let skins = [0, 1].map(|k| people[k].pose(&two[k].pose(&now, k)).unwrap());
                for (k, h) in (0..2).flat_map(|k| hands.clone().map(move |h| (k, h))) {
                    let b = &two[k].build;
                    let wrist = b.sk.find(&[["LeftHand", "RightHand"][h]]).unwrap();
                    let palm = now.bodies[k].pos[wrist] + now.bodies[k].rot[wrist] * b.palms[h].at;
                    let to = |skin: &[[f32; 3]]| skin.iter().map(|p| Vec3::from(*p).distance(palm)).fold(f32::MAX, f32::min);
                    let (own, other) = (to(&skins[k]), to(&skins[1 - k]));
                    assert!(own < 0.012, "{pair:?} {kind:?}: palm {h} of {k} is {own:.3} m from where it should be");
                    assert!(other < near, "{pair:?} {kind:?}: palm {h} of {k} is {other:.3} m off the other's skin");
                }
            }
        }
    }
}
