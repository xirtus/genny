// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Procedural body motion on Genny's skeleton: idle, walk, run.
//!
//! Angles are written from gait references (sagittal hip about +-20 deg and
//! knee to about 60 deg in swing when walking); they are hand-tuned curves,
//! not captured data.

use foreplay_anatomy::AnatomyAsset;
use foreplay_anatomy::pose::{PoseSpec, ProtocolPose, Side, protocol_pose, segment_length};

const X: [f32; 3] = [1.0, 0.0, 0.0];
const Y: [f32; 3] = [0.0, 1.0, 0.0];
const Z: [f32; 3] = [0.0, 0.0, 1.0];
/// Humerus from T-pose down to the side.
const ARMS_DOWN_DEG: f32 = 81.0;
use std::f32::consts::{PI, TAU};

/// A looping body motion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Motion {
    /// Arms-out rest pose (Genny's bind pose).
    TPose,
    /// Standing, breathing, arms relaxed.
    Idle,
    /// Walking at about 1.3 m/s, 1.05 s per stride.
    Walk,
    /// Running, 0.67 s per stride.
    Run,
}

impl Motion {
    /// Seconds per loop.
    pub fn period(self) -> f32 {
        match self {
            Motion::TPose => 1.0,
            Motion::Idle => 4.0,
            Motion::Walk => 1.05,
            Motion::Run => 0.67,
        }
    }

    /// Ground speed in metres per second (scaled by body height / 1.75 m).
    pub fn speed(self, stature_m: f32) -> f32 {
        let k = stature_m / 1.75;
        match self {
            Motion::Walk => 1.3 * k,
            Motion::Run => 3.6 * k,
            _ => 0.0,
        }
    }

    /// The pose at time `t` seconds (loops).
    pub fn pose(self, asset: &AnatomyAsset, t: f32) -> PoseSpec {
        let phase = (t / self.period()).rem_euclid(1.0);
        let mut pose = match self {
            Motion::TPose => PoseSpec::rest(),
            Motion::Idle => idle(phase),
            Motion::Walk => walk(asset, phase),
            Motion::Run => protocol_pose(
                asset,
                ProtocolPose::Run {
                    phase: phase * 16.0,
                },
            ),
        };
        curl_fingers(
            &mut pose,
            match self {
                Motion::TPose => 0.0,
                Motion::Idle | Motion::Walk => 0.35,
                Motion::Run => 0.8,
            },
        );
        pose
    }
}

/// Bends the fingers of both hands: 0 flat, 0.35 at rest by the side, 1 a
/// loose fist. The little finger bends most, the thumb folds across.
pub fn curl_fingers(p: &mut PoseSpec, amount: f32) {
    curl_hand(p, Side::Left, amount);
    curl_hand(p, Side::Right, amount);
}

/// [`curl_fingers`] for one hand.
pub fn curl_hand(p: &mut PoseSpec, side: Side, amount: f32) {
    bend_fingers(p, side, [amount; 5]);
}

/// [`curl_hand`] with an amount for each finger, from the thumb to the little
/// finger.
pub fn bend_fingers(p: &mut PoseSpec, side: Side, amounts: [f32; 5]) {
    for (finger, more) in [(2, 0.8), (3, 0.95), (4, 1.05), (5, 1.15)] {
        for (bone, degrees) in [("proximal", 62.0), ("middle", 78.0), ("distal", 45.0)] {
            p.rotate_side(
                &format!("finger_{bone}_{finger}"),
                side,
                Z,
                -degrees * more * amounts[finger - 1],
            );
        }
    }
    p.rotate_side("metacarpal_1", side, X, 25.0 * amounts[0]);
    p.rotate_side("finger_proximal_1", side, Y, 25.0 * amounts[0]);
    p.rotate_side("finger_distal_1", side, Y, 40.0 * amounts[0]);
}

fn relaxed_arms(p: &mut PoseSpec, swing: [f32; 2], elbow: f32) {
    for (side, s) in [(Side::Left, swing[0]), (Side::Right, swing[1])] {
        p.rotate_side("humerus", side, Z, -ARMS_DOWN_DEG);
        p.rotate_side("humerus", side, X, s);
        for b in ["ulna", "radius"] {
            p.rotate_side(b, side, Y, -elbow);
        }
        // At rest a hand hangs in line with the forearm.
        p.rotate_side("carpal_proximal", side, Y, 13.0);
    }
}

/// The scans stand with the head poked forward, as people do in a scanner.
/// This brings it back over the shoulders and keeps the gaze level.
fn stand_tall(p: &mut PoseSpec) {
    p.rotate("thoracic_4", X, -5.0);
    p.rotate("cervical_7", X, -7.0);
    p.rotate("cervical_2", X, 12.0);
}

fn idle(phase: f32) -> PoseSpec {
    let mut p = PoseSpec::rest();
    let breath = (TAU * phase).sin();
    p.root_translation = [0.0, -0.004 + 0.002 * breath, 0.0];
    p.rotate("thoracic_4", X, -1.0 * breath);
    p.rotate("cervical_5", X, 2.0 + 0.6 * breath);
    // Feet under the hips.
    p.rotate_sym("femur", Z, -0.5);
    stand_tall(&mut p);
    relaxed_arms(&mut p, [3.0 + 1.0 * breath, 3.0 + 1.0 * breath], 9.0);
    p
}

fn walk(asset: &AnatomyAsset, phase: f32) -> PoseSpec {
    let mut p = PoseSpec::rest();
    let w = TAU * phase;
    let thigh = segment_length(asset, "femur.L").unwrap_or(0.41);
    stand_tall(&mut p);
    // Two dips per stride (double support), highest at mid-stance.
    let bob = 0.018 * (thigh / 0.41) * (2.0 * w).cos();
    p.root_translation = [0.0, bob - 0.012, 0.0];
    p.rotate("lumbar_1", X, 3.0);
    p.rotate("lumbar_1", Y, 4.0 * w.sin());
    for (side, off) in [(Side::Left, 0.0f32), (Side::Right, PI)] {
        let a = w + off;
        // Hip: +20 flexed at heel strike (a = 0), -12 extended at push-off.
        let hip = 4.0 + 16.0 * a.cos();
        // Knee: small bump in loading, ~60 in swing (around a = 4.0).
        let swing = (0.5 - 0.5 * (a - 4.0).cos()).powf(3.0);
        let load = (0.5 - 0.5 * (a - 0.6).cos()).powf(8.0);
        let knee = 4.0 + 56.0 * swing + 12.0 * load;
        let ankle = 8.0 * (a + 0.9).sin();
        p.rotate_side("femur", side, X, -hip);
        p.rotate_side("tibia", side, X, knee);
        p.rotate_side("talus", side, X, -ankle);
    }
    // Arms swing opposite the same-side leg.
    relaxed_arms(&mut p, [14.0 * w.cos(), -14.0 * w.cos()], 18.0);
    p
}
