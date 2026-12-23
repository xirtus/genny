// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! People who step off, turn, run and stop with their feet on the ground.
//!
//! [`MotionLibrary`] holds the motion (our own by default, see
//! [`foreplay_motion::own`]); one is shared by any number of people.
//! A [`Mover`] is one person's body in motion: tell it every frame where the
//! game has the person, get a pose for [`Person::pose`].

use crate::motion::curl_fingers;
use crate::{Person, PoseSpec};
use bevy_math::{Quat, Vec3};
use foreplay_motion::body::{BodyBone, BodyDriver, BodyPose, GENNY};
use foreplay_motion::joints::Ankle;
use foreplay_motion::database::Database;
use foreplay_motion::own::{self, Style};
use foreplay_motion::runtime::{Matcher, Output};
use foreplay_motion::skeleton::Globals;
use std::sync::Arc;

/// Faster than this (at 1.75 m) people run, m/s.
const RUN_FROM: f32 = 1.95;

/// Motion shared by many people of one style.
#[derive(Clone)]
pub struct MotionLibrary {
    db: Arc<Database>,
    /// Per clip: is it a running clip.
    runs: Arc<Vec<bool>>,
}

impl MotionLibrary {
    /// Foreplay's own motion in a style. Takes a fraction of a second; build
    /// it on a worker thread.
    pub fn own(style: &Style) -> Self {
        Self::from_database(own::database(style))
    }

    /// Your own clips. Running clips must be named `run*`, the standing one
    /// `stand`, and the floor must be at y = 0.
    pub fn from_database(db: Database) -> Self {
        let runs = db.names.iter().map(|n| n.starts_with("run")).collect();
        Self {
            db: Arc::new(db),
            runs: Arc::new(runs),
        }
    }
}

/// One person's motion.
pub struct Mover {
    library: MotionLibrary,
    matcher: Matcher,
    driver: BodyDriver,
    out: Output,
    scaled: Globals,
    pose: BodyPose,
    /// How far the fingers are bent, see [`curl_fingers`].
    curl: f32,
    clock: f32,
    /// Person size / library size.
    scale: f32,
}

/// A person's bones at rest, for a [`BodyDriver`].
pub fn body_bones(person: &Person) -> Vec<BodyBone> {
    let asset = &person.anatomy;
    let v = |p: [f32; 4]| Vec3::new(p[0], p[1], p[2]);
    let count = asset.bones().len();
    asset
        .bones()
        .iter()
        .enumerate()
        .map(|(i, b)| BodyBone {
            name: asset.bone_name(i).unwrap_or_default().to_string(),
            parent: Some(b.parent as usize).filter(|p| *p < count),
            head: v(b.head),
            tail: v(b.tail),
        })
        .collect()
}

/// A driven body's pose for [`Person::pose`], raised by `ground`.
pub fn pose_spec(driver: &BodyDriver, pose: &BodyPose, ground: f32) -> PoseSpec {
    let r = pose.root;
    let mut spec = PoseSpec {
        root_translation: [r.x, r.y + ground, r.z],
        joints: vec![],
    };
    for (i, axis, degrees) in pose.turns() {
        spec.rotate(&driver.bones[i].name, axis.to_array(), degrees);
    }
    spec
}

impl Mover {
    /// `pos` is the ground point, `yaw` the heading (0 = +Z).
    /// `None` when the library's skeleton misses a leg joint.
    pub fn new(library: &MotionLibrary, person: &Person, pos: [f32; 3], yaw: f32) -> Option<Self> {
        let bones = body_bones(person);
        let scale = BodyDriver::new(&library.db.skeleton, &GENNY, bones.clone())?.leg_ratio;
        // The motion is scaled to the person, so the driver sees equal legs.
        let driver = BodyDriver::new(&library.db.skeleton.scaled(scale), &GENNY, bones)?;
        let flat = Vec3::new(pos[0], 0.0, pos[2]);
        let mut mover = Self {
            matcher: Matcher::new(library.db.clone(), "stand", flat / scale, yaw),
            library: library.clone(),
            driver,
            out: Output::default(),
            scaled: Globals::default(),
            pose: BodyPose::default(),
            curl: 0.35,
            clock: 0.0,
            scale,
        };
        mover.advance(flat, yaw, Vec3::ZERO);
        Some(mover)
    }

    /// The game moved the person: ground point, heading and velocity now,
    /// `dt` seconds after the last call.
    pub fn follow(&mut self, pos: [f32; 3], yaw: f32, velocity: [f32; 3], dt: f32) {
        let frame = 1.0 / self.library.db.fps;
        // After a long gap only the latest moment matters.
        self.clock = (self.clock + dt).min(0.25);
        let (pos, vel) = (
            Vec3::new(pos[0], 0.0, pos[2]),
            Vec3::new(velocity[0], 0.0, velocity[2]),
        );
        while self.clock >= frame {
            self.clock -= frame;
            // Where the person was at that frame.
            self.advance(pos - vel * self.clock, yaw, vel);
        }
    }

    fn advance(&mut self, pos: Vec3, yaw: f32, vel: Vec3) {
        let k = self.scale;
        let run = vel.length() / k > RUN_FROM;
        // Hands close over about a third of a second when a run starts.
        let want = if run { 0.8 } else { 0.35 };
        self.curl += (want - self.curl) * (3.0 / self.library.db.fps).min(1.0);
        self.matcher.allowed.clear();
        self.matcher
            .allowed
            .extend(self.library.runs.iter().map(|r| run || !r));
        self.matcher.follow(pos / k, yaw, vel / k, &mut self.out);
        self.scaled.rot.clone_from(&self.out.globals.rot);
        self.scaled.pos.clear();
        self.scaled
            .pos
            .extend(self.out.globals.pos.iter().map(|p| *p * k));
        self.driver.drive(
            &self.scaled,
            self.out.contact,
            0.0,
            1.0 / self.library.db.fps,
            &mut self.pose,
        );
    }

    /// The pose in the world: skin from it is already at the person's place
    /// and heading, on a floor at `ground` height.
    pub fn pose(&self, ground: f32) -> PoseSpec {
        let mut spec = pose_spec(&self.driver, &self.pose, ground);
        curl_fingers(&mut spec, self.curl);
        spec
    }

    /// Where the skull's joint is over a floor at 0, and its turn from rest:
    /// for eyes, hair and hats that ride on the head.
    pub fn skull(&self) -> (Vec3, Quat) {
        let bone = self.driver.bones.iter().position(|b| b.name == "skull");
        bone.map_or((Vec3::ZERO, Quat::IDENTITY), |i| {
            (self.pose.pos[i], self.pose.world[i])
        })
    }

    /// How far the ankles are bent: left, right.
    pub fn ankles(&self) -> [Ankle; 2] {
        self.driver.ankles(&self.pose)
    }

    /// The feet over a floor at 0: left, right.
    pub fn feet(&self) -> [Foot; 2] {
        let legs = self.driver.legs();
        [0, 1].map(|k| Foot {
            ankle: self.pose.pos[legs[k].ankle].to_array(),
            ball: self.pose.pos[legs[k].toe].to_array(),
            stands: self.out.contact[k],
        })
    }
}

/// Where a foot is, and whether it stands (flat or on its ball).
#[derive(Clone, Copy, Debug)]
pub struct Foot {
    pub ankle: [f32; 3],
    pub ball: [f32; 3],
    pub stands: bool,
}
