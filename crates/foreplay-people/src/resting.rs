// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The face someone has when they are doing nothing in particular.
//!
//! A face with every muscle off reads as a mask. A living one keeps a little
//! tone, more on one side than the other, and is never quite still: it blinks,
//! the eyes hop from spot to spot, the nostrils follow the breath.
//! [`RestingFace`] gives one person's own, the same every time for a seed:
//!
//! ```
//! use foreplay_people::{Expression, RestingFace};
//! let rest = RestingFace::of(7);
//! let picture = rest.still();                                  // for a still
//! let frame = rest.at(12.5);                                   // for a game
//! let smiling = rest.under(&Expression::Smile.muscles(), 12.5); // with a meaning
//! ```
//!
//! Only muscles move. The shape of the face stays as it is.

use crate::face::FaceMuscles;
use crate::person::Rng;

/// Seconds between the starts of two blinks, on average.
const BLINK_EVERY: f32 = 4.2;
/// Seconds the eyes stay on one spot, on average.
const LOOK_EVERY: f32 = 1.7;
/// Seconds of one breath.
const BREATH: f32 = 4.0;

/// One person's face at rest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RestingFace {
    /// The muscles that never quite let go.
    pub tone: FaceMuscles,
    /// How much it moves by itself: 0 holds still, 1 is natural.
    pub liveliness: f32,
    seed: u64,
}

impl RestingFace {
    /// Someone's own resting face, the same every time for a `seed`.
    #[must_use]
    pub fn of(seed: u64) -> Self {
        let mut r = Rng::new(seed ^ 0x4E57_FACE);
        // Both sides between `lo` and `hi`, one up to `lopsided` ahead.
        let mut pair = |lo: f32, hi: f32, lopsided: f32| {
            let both = lo + (hi - lo) * r.uniform();
            let side = 0.5 * lopsided * (2.0 * r.uniform() - 1.0);
            [(both + side).max(0.0), (both - side).max(0.0)]
        };
        let mut tone = FaceMuscles {
            // Corners of the mouth just up, eyes a little warm.
            zygomaticus_major: pair(0.13, 0.25, 0.10),
            orbicularis_oculi: pair(0.02, 0.09, 0.04),
            buccinator: pair(0.0, 0.12, 0.10),
            frontalis_inner: pair(0.0, 0.14, 0.06),
            frontalis_outer: pair(0.04, 0.20, 0.10),
            corrugator: pair(0.0, 0.04, 0.02),
            // Awake; one lid always hangs a touch lower.
            levator_palpebrae: pair(0.02, 0.09, 0.04),
            blink: pair(0.0, 0.02, 0.03),
            ..FaceMuscles::default()
        };
        tone.mouth_side = 0.08 * (2.0 * r.uniform() - 1.0);
        Self { tone, liveliness: 1.0, seed }
    }

    /// The best moment for a picture: eyes open, looking straight at whoever
    /// they are turned to.
    #[must_use]
    pub fn still(&self) -> FaceMuscles {
        self.tone
    }

    /// The face `t` seconds in, with blinks, small eye movements and breath.
    /// It starts out as [`RestingFace::still`].
    #[must_use]
    pub fn at(&self, t: f32) -> FaceMuscles {
        let live = self.liveliness.clamp(0.0, 1.0);
        let t = t.max(0.0);
        let mut m = self.tone;
        // Slow drift, each part at its own pace; 0 at the start.
        let drift = |salt: u32, seconds: f32| {
            let turn = std::f32::consts::TAU * (t / (seconds * (0.8 + 0.4 * self.random(salt, 0))));
            live * 0.5 * (turn.sin() + (1.0 - (0.37 * turn).cos()))
        };
        let brow = drift(1, 11.0);
        let mouth = drift(2, 14.0);
        for k in 0..2 {
            let more = |v: f32, by: f32| (v + by).max(0.0);
            m.frontalis_inner[k] = more(m.frontalis_inner[k], 0.05 * brow);
            m.frontalis_outer[k] = more(m.frontalis_outer[k], 0.05 * brow);
            m.zygomaticus_major[k] = more(m.zygomaticus_major[k], 0.04 * mouth);
            m.lip_press[k] = more(0.0, 0.08 * drift(3, 9.0));
        }
        // In through the nose: quick in, slow out.
        let phase = (t / BREATH).fract();
        let breath = if phase < 0.4 { smooth(phase / 0.4) } else { 1.0 - smooth((phase - 0.4) / 0.6) };
        m.nostril_flare = [0.22 * live * breath; 2];

        let [side, up] = self.gaze(t).map(|v| v * live);
        m.look_side = [side; 2];
        m.look_up = [up; 2];
        let shut = self.blink(t) * live;
        m.blink = m.blink.map(|v| v + (1.0 - v) * shut);
        m
    }

    /// `meant` on top of this face: the stronger the expression, the less of
    /// the resting tone is left. Blinks, glances and breath go on underneath,
    /// except where `meant` moves the eyes itself.
    #[must_use]
    pub fn under(&self, meant: &FaceMuscles, t: f32) -> FaceMuscles {
        let nothing = FaceMuscles::default();
        if *meant == nothing {
            return self.at(t);
        }
        let mut live = self.at(t);
        let (still, own_look) = (self.still(), meant.look_side != [0.0; 2] || meant.look_up != [0.0; 2]);
        let shut = [0, 1].map(|k| ((live.blink[k] - still.blink[k]) / (1.0 - still.blink[k])).max(0.0));
        let (side, up) = (live.look_side, live.look_up);
        live.blink = still.blink;
        live.look_side = [0.0; 2];
        live.look_up = [0.0; 2];
        let left = 1.0 - smooth(effort(meant) / 0.6);
        // The sum of the two, without a list of every muscle.
        let mut m = nothing.lerp(&meant.lerp(&nothing.lerp(&live, left), 0.5), 2.0);
        for k in 0..2 {
            m.blink[k] = m.blink[k].max(shut[k]).min(1.0);
            if !own_look {
                m.look_side[k] = side[k];
                m.look_up[k] = up[k];
            }
        }
        m
    }

    /// How shut the lids are, 0..1.
    fn blink(&self, t: f32) -> f32 {
        let slot = (t / BLINK_EVERY) as u32;
        // Late enough in its slot that the first picture has open eyes.
        let start = |s: u32| (s as f32 + 0.25 + 0.6 * self.random(10, s)) * BLINK_EVERY;
        let one = |since: f32| {
            // Shuts in a tenth of a second, opens in twice that.
            if since < 0.0 {
                0.0
            } else if since < 0.09 {
                smooth(since / 0.09)
            } else if since < 0.13 {
                1.0
            } else {
                1.0 - smooth((since - 0.13) / 0.2)
            }
        };
        let since = t - start(slot);
        // Now and then two in a row.
        let twice = if self.random(11, slot) < 0.15 { one(since - 0.38) } else { 0.0 };
        one(since).max(twice)
    }

    /// Where the eyes are, sideways and up, in the units of
    /// [`FaceMuscles::look_side`] and [`FaceMuscles::look_up`].
    fn gaze(&self, t: f32) -> [f32; 2] {
        let start = |s: u32| if s == 0 { 0.0 } else { (s as f32 + 0.7 * (self.random(20, s) - 0.5)) * LOOK_EVERY };
        let mut slot = (t / LOOK_EVERY) as u32;
        if t >= start(slot + 1) {
            slot += 1;
        } else if t < start(slot) {
            slot -= 1;
        }
        let spot = |s: u32| {
            if s == 0 {
                return [0.0; 2];
            }
            // Mostly from eye to eye and to the mouth of whoever is in front;
            // sometimes away, and back again.
            let away = s % 2 == 1 && self.random(21, s) < 0.3;
            let (wide, tall) = if away { (0.42, 0.22) } else { (0.045, 0.05) };
            [wide * (2.0 * self.random(22, s) - 1.0), tall * (2.0 * self.random(23, s) - 1.2)]
        };
        let (to, from) = (spot(slot), spot(slot.saturating_sub(1)));
        // The eyes jump; they do not glide.
        let k = smooth((t - start(slot)) / 0.05);
        [0, 1].map(|i| from[i] + (to[i] - from[i]) * k)
    }

    /// 0..1, the same every time for a person, a use and a moment.
    fn random(&self, salt: u32, n: u32) -> f32 {
        let key = u64::from(salt) << 32 | u64::from(n);
        Rng::new(self.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ key.wrapping_mul(0xD1B5_4A32_D192_ED03)).uniform()
    }
}

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// The strongest muscle of an expression, leaving out where the eyes look.
fn effort(m: &FaceMuscles) -> f32 {
    let pairs = [
        m.frontalis_inner, m.frontalis_outer, m.corrugator, m.levator_palpebrae, m.orbicularis_oculi,
        m.levator_labii_alaeque_nasi, m.levator_labii, m.zygomaticus_major, m.buccinator,
        m.depressor_anguli_oris, m.depressor_labii, m.risorius, m.orbicularis_oris, m.cheek_raiser,
        m.cheek_puff, m.cheek_suck, m.funnel, m.roll_upper_lip, m.roll_lower_lip, m.lip_press,
        m.lip_tighten, m.lips_together, m.zygomaticus_minor, m.nostril_flare, m.nostril_press,
    ];
    let single = [m.mentalis, m.jaw_open, m.upper_lip_shrug, m.jaw_side, m.jaw_forward, m.mouth_side, m.tongue_out];
    pairs.into_iter().flatten().chain(single).fold(0.0, |a, v| a.max(v.abs()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::face::Expression;

    #[test]
    fn everyone_rests_their_own_way_and_a_little_unevenly() {
        let all: Vec<_> = (0..40).map(RestingFace::of).collect();
        assert_eq!(all[3], RestingFace::of(3));
        for (i, a) in all.iter().enumerate() {
            let m = a.still();
            assert!(all[..i].iter().all(|b| b.tone != a.tone));
            assert_ne!(m.zygomaticus_major[0], m.zygomaticus_major[1]);
            assert!(effort(&m) < 0.35, "{m:?} is an expression, not a rest");
            // Not sleepy, not staring off, and the lips stay together.
            assert!(m.blink.iter().all(|v| *v < 0.1) && m.look_side == [0.0; 2] && m.jaw_open == 0.0);
        }
    }

    #[test]
    fn it_blinks_glances_and_breathes_without_jumps() {
        for seed in 0..12 {
            let face = RestingFace::of(seed);
            let start = face.at(0.0);
            assert!((start.zygomaticus_major[0] - face.tone.zygomaticus_major[0]).abs() < 1e-6 && start.blink == face.tone.blink);
            let (mut blinks, mut shut, mut looks, mut flare) = (0, false, 0.0_f32, 0.0_f32);
            let mut before = start;
            for i in 1..=60 * 240 {
                let m = face.at(i as f32 / 240.0);
                assert!((m.blink[0] - before.blink[0]).abs() < 0.12, "the lids jump at {i}");
                assert!((m.look_side[0] - before.look_side[0]).abs() < 0.13, "the eyes jump at {i}");
                blinks += i32::from(m.blink[0] > 0.95 && !shut);
                shut = m.blink[0] > 0.95;
                looks = looks.max(m.look_side[0].abs());
                flare = flare.max(m.nostril_flare[0]);
                before = m;
            }
            assert!((10..=25).contains(&blinks), "{blinks} blinks a minute");
            assert!(looks > 0.02 && looks < 0.45 && flare > 0.2, "{looks} {flare}");
            assert_eq!(RestingFace { liveliness: 0.0, ..face }.at(7.3).look_side, [0.0; 2]);
        }
    }

    #[test]
    fn a_strong_expression_takes_over_and_the_eyes_live_on() {
        let face = RestingFace::of(5);
        let smile = Expression::BigSmile.muscles();
        let m = face.under(&smile, 0.0);
        assert!((m.zygomaticus_major[0] - smile.zygomaticus_major[0]).abs() < 1e-5);
        assert!(m.corrugator[0] < 1e-6);
        let shuts = (0..6000).any(|i| face.under(&smile, i as f32 * 0.01).blink[1] > 0.99);
        assert!(shuts, "nobody smiles for a minute without blinking");
        let aside = FaceMuscles { look_side: [0.5; 2], ..FaceMuscles::default() };
        assert_eq!(face.under(&aside, 9.0).look_side, [0.5; 2]);
    }
}
