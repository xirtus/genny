// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Numbers for "graceful": how far planted feet slide, how hard joints
//! snap, how far the body lags the wish.

use crate::runtime::Output;
use crate::skeleton::{Leg, wrap_pi};
use bevy_math::{Quat, Vec3};

#[derive(Default)]
pub struct Recorder {
    frames: Vec<(Vec<Quat>, [Vec3; 2], [bool; 2], Vec3, f32, Vec3, f32)>,
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    /// Planted-foot slide, cm per second of foot contact.
    pub skate_cm_per_s: f32,
    /// Share of contact frames that slide more than 1 cm.
    pub skate_frames_pct: f32,
    /// 99th percentile change of joint angular speed, deg/s^2 (pops).
    pub pop_p99_deg_s2: f32,
    /// Mean distance between character and the game's wish, cm.
    pub lag_cm: f32,
    /// Mean angle between the character's heading and the game's, degrees.
    pub mean_heading_error_deg: f32,
}

impl Recorder {
    pub fn push(&mut self, o: &Output, legs: [Leg; 2]) {
        let feet = [o.globals.pos[legs[0].ankle], o.globals.pos[legs[1].ankle]];
        let world_rot: Vec<Quat> = o.globals.rot.clone();
        self.frames.push((world_rot, feet, o.contact, o.pos, o.yaw, o.sim_pos, o.sim_yaw));
    }

    pub fn report(&self, fps: f32) -> Report {
        let dt = 1.0 / fps;
        let mut slide = 0.0;
        let mut contact_frames = 0usize;
        let mut slid_frames = 0usize;
        for w in self.frames.windows(2) {
            for k in 0..2 {
                if w[0].2[k] && w[1].2[k] {
                    let d = w[1].1[k] - w[0].1[k];
                    let h = Vec3::new(d.x, 0.0, d.z).length();
                    slide += h;
                    contact_frames += 1;
                    if h > 0.01 {
                        slid_frames += 1;
                    }
                }
            }
        }
        let mut acc = Vec::new();
        for w in self.frames.windows(3) {
            for j in 0..w[0].0.len() {
                let v0 = (w[1].0[j] * w[0].0[j].inverse()).to_axis_angle().1;
                let v1 = (w[2].0[j] * w[1].0[j].inverse()).to_axis_angle().1;
                let a = |x: f32| if x > std::f32::consts::PI { std::f32::consts::TAU - x } else { x };
                acc.push(((a(v1) - a(v0)) / (dt * dt)).abs().to_degrees());
            }
        }
        acc.sort_by(f32::total_cmp);
        let n = self.frames.len().max(1) as f32;
        Report {
            skate_cm_per_s: if contact_frames > 0 { slide * 100.0 / (contact_frames as f32 * dt) } else { 0.0 },
            skate_frames_pct: if contact_frames > 0 { slid_frames as f32 * 100.0 / contact_frames as f32 } else { 0.0 },
            pop_p99_deg_s2: acc.get(acc.len() * 99 / 100).copied().unwrap_or(0.0),
            lag_cm: self.frames.iter().map(|f| (f.5 - f.3).length()).sum::<f32>() * 100.0 / n,
            mean_heading_error_deg: self.frames.iter().map(|f| wrap_pi(f.6 - f.4).abs()).sum::<f32>().to_degrees() / n,
        }
    }
}
