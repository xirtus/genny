// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A person on a motorcycle, scooter or bicycle: [`Astride`]'s pose on their
//! own bones, fingers closed round the grips.

use crate::mover::{body_bones, pose_spec};
use crate::motion::curl_fingers;
use crate::{Person, PoseSpec};
use bevy_math::{Quat, Vec3};
use foreplay_motion::body::{BodyBone, BodyDriver, BodyPose, GENNY};
use foreplay_motion::joints::Ankle;
use foreplay_motion::own;
use foreplay_motion::riding::{Astride, Perch};

/// Fingers this far closed go round a grip.
pub const GRIP: f32 = 0.82;

/// Half the thickness of a grip (m).
const TUBE: f32 = 0.016;

/// Where a closed hand has its grip, from the wrist: along the hand, under
/// the palm, towards the thumb. Read off the skin, which is what is seen.
fn fist(person: &Person, bones: &[BodyBone]) -> Option<Vec3> {
    let at = |n: &str| bones.iter().find(|b| b.name == n).map(|b| b.head);
    let (wrist, knuckle) = (at("carpal_proximal.L")?, at("finger_proximal_3.L")?);
    let skin = person.pose(&PoseSpec::rest()).ok()?;
    let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
    // the roots of the fingers, past the thumb
    for p in skin.iter().map(|p| Vec3::from(*p)).filter(|p| (0.012..0.045).contains(&(p.x - knuckle.x))) {
        if p.distance(knuckle) < 0.12 {
            (lo, hi) = (lo.min(p), hi.max(p));
        }
    }
    // The driver lays the hand in line with the forearm, along X.
    let laid = Quat::from_rotation_arc((knuckle - wrist).normalize_or(Vec3::X), Vec3::X);
    (lo.x < hi.x).then(|| laid * Vec3::new(knuckle.x - wrist.x + 0.004, wrist.y - lo.y + TUBE - 0.004, 0.5 * (lo.z + hi.z) - wrist.z))
}

/// One person's bones on two wheels.
#[allow(missing_debug_implementations)]
pub struct AstrideBody {
    astride: Astride,
    driver: BodyDriver,
    pose: BodyPose,
    skull: usize,
}

impl AstrideBody {
    /// `None` when the person's skeleton misses a needed joint.
    #[must_use]
    pub fn new(person: &Person) -> Option<Self> {
        let bones = body_bones(person);
        let scale = BodyDriver::new(&own::skeleton(), &GENNY, bones.clone())?.leg_ratio;
        let astride = Astride::new(scale).with_fist(fist(person, &bones)?);
        let driver = BodyDriver::new(astride.skeleton(), &GENNY, bones)?;
        let skull = driver.bones.iter().position(|b| b.name == "skull")?;
        Some(Self { astride, driver, pose: BodyPose::default(), skull })
    }

    /// Their bones in the bike's frame, in the order of [`body_bones`].
    pub fn bones(&mut self, perch: &Perch) -> &BodyPose {
        self.driver.copy(&self.astride.pose(perch), 1.0, &mut self.pose);
        &self.pose
    }

    /// The pose for [`Person::pose`], and the skull's place and turn from rest.
    pub fn pose(&mut self, perch: &Perch) -> (PoseSpec, Vec3, Quat) {
        self.bones(perch);
        let mut spec = pose_spec(&self.driver, &self.pose, 0.0);
        curl_fingers(&mut spec, GRIP);
        (spec, self.pose.pos[self.skull], self.pose.world[self.skull])
    }

    /// Where a bone's joint is in the last pose.
    #[must_use]
    pub fn place(&self, bone: &str) -> Option<Vec3> {
        self.pose.pos.get(self.driver.bones.iter().position(|b| b.name == bone)?).copied()
    }

    /// How far the ankles of the last pose are bent, left first.
    #[must_use]
    pub fn ankles(&self) -> [Ankle; 2] {
        self.driver.ankles(&self.pose)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PersonRecipe;

    /// Small and tall, on low bars and high ones: the palm lies on the grip,
    /// the ball of the foot on the peg, and no ankle is bent past human.
    #[test]
    fn everyone_holds_on() {
        for recipe in [PersonRecipe::woman(3, 1.60, 56.0), PersonRecipe::man(5, 1.90, 84.0)] {
            let person = Person::new(&recipe).expect("a person");
            let mut body = AstrideBody::new(&person).expect("a whole skeleton");
            for (y, z) in [(0.88, 0.62), (1.05, 0.48), (1.25, 0.40)] {
                let p = Perch { grips: [Vec3::new(0.32, y, z), Vec3::new(-0.32, y, z)], ..Perch::default() };
                let (spec, _, _) = body.pose(&p);
                let (rest, skin) = (person.pose(&PoseSpec::rest()).expect("rest"), person.pose(&spec).expect("posed"));
                let tips = |side: f32| {
                    let hand = body.driver.bones.iter().find(|b| b.name == "finger_proximal_3.L").expect("a finger").head.x;
                    let near = |r: &Vec3| (0.0..0.03).contains(&(r.x * side - hand));
                    let all: Vec<Vec3> = rest.iter().zip(&skin).filter(|(r, _)| near(&Vec3::from(**r))).map(|(_, s)| Vec3::from(*s)).collect();
                    all.iter().sum::<Vec3>() / all.len() as f32
                };
                for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
                    let off = tips(side) - p.grips[i];
                    println!("{:.2} m, bars at {y}: fingers {off:.3} from the grip, {:?}", person.height_m, body.ankles()[i]);
                    assert!(off.x.abs() < 0.02 && off.length() < 0.05, "fingers are {off} from the grip");
                    let ball = body.place(&format!("toe_phalanx_proximal_3.{}", if i == 0 { "L" } else { "R" })).expect("toes");
                    assert!(ball.distance(p.feet[i]) < 0.045, "the ball of the foot is {} from the peg", ball - p.feet[i]);
                    assert!(body.ankles()[i].is_human());
                }
            }
        }
    }
}
