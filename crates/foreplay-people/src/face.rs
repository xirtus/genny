// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Face controls named after the facial muscles (FACS action units).
//!
//! Each muscle drives MHR's learned expression shapes (scan data, block
//! `3`). Which MHR shape belongs to which muscle was read off the shapes
//! themselves (where on the face they move and which way; see
//! `docs/people/README.md`). This is the control layer that a physical
//! face-muscle simulation will drive later; today it is a linear mix.
//!
//! Sides are the character's own: `[left, right]`; MHR's even shape of a
//! pair moves the character's left (+X).

/// Activation `[left, right]` per facial muscle, each 0..1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FaceMuscles {
    /// AU1 inner brow raiser.
    pub frontalis_inner: [f32; 2],
    /// AU2 outer brow raiser.
    pub frontalis_outer: [f32; 2],
    /// AU4 brow lowerer.
    pub corrugator: [f32; 2],
    /// AU5 upper lid raiser (eyes wide).
    pub levator_palpebrae: [f32; 2],
    /// AU6 cheek raiser (the "real smile" eye crinkle) and AU7 lid tightener.
    pub orbicularis_oculi: [f32; 2],
    /// AU45 lid closed (blink).
    pub blink: [f32; 2],
    /// AU9 nose wrinkler.
    pub levator_labii_alaeque_nasi: [f32; 2],
    /// AU10 upper lip raiser.
    pub levator_labii: [f32; 2],
    /// AU12 lip corner puller (smile).
    pub zygomaticus_major: [f32; 2],
    /// AU14 dimpler.
    pub buccinator: [f32; 2],
    /// AU15 lip corner depressor.
    pub depressor_anguli_oris: [f32; 2],
    /// AU16 lower lip depressor.
    pub depressor_labii: [f32; 2],
    /// AU20 lip stretcher.
    pub risorius: [f32; 2],
    /// AU18/22 lip pucker / funneler.
    pub orbicularis_oris: [f32; 2],
    /// AU17 chin raiser.
    pub mentalis: f32,
    /// AU26/27 jaw drop (0 closed .. 1 wide open).
    pub jaw_open: f32,
    /// AU6 alone: the cheek pushes up under the eye.
    pub cheek_raiser: [f32; 2],
    /// AU34 cheeks blown up.
    pub cheek_puff: [f32; 2],
    /// AU35 cheeks sucked in between the teeth.
    pub cheek_suck: [f32; 2],
    /// AU22 lips pushed out and open, as in "sh".
    pub funnel: [f32; 2],
    /// AU28 upper lip rolled in over the teeth.
    pub roll_upper_lip: [f32; 2],
    /// AU28 lower lip rolled in over the teeth.
    pub roll_lower_lip: [f32; 2],
    /// AU24 lips pressed together.
    pub lip_press: [f32; 2],
    /// AU23 lips tightened.
    pub lip_tighten: [f32; 2],
    /// Upper lip lifted by the chin (AU17 with closed lips).
    pub upper_lip_shrug: f32,
    /// Closes the lips over an open jaw.
    pub lips_together: [f32; 2],
    /// AU11 the fold from nose to mouth deepens.
    pub zygomaticus_minor: [f32; 2],
    /// AU38 nostrils flared.
    pub nostril_flare: [f32; 2],
    /// AU39 nostrils pressed in.
    pub nostril_press: [f32; 2],
    /// AU30 jaw to the side, -1 the person's right .. 1 left.
    pub jaw_side: f32,
    /// AU29 jaw pushed forward.
    pub jaw_forward: f32,
    /// Mouth pulled to the side, -1 the person's right .. 1 left.
    pub mouth_side: f32,
    /// Where each eye looks, `[left, right]` eye: sideways, -1 the person's
    /// right .. 1 left. The lids follow; the eyeballs are the drawer's to turn.
    pub look_side: [f32; 2],
    /// Where each eye looks: -1 down .. 1 up. The lids follow.
    pub look_up: [f32; 2],
    /// AU19 tongue out. The tongue is the drawer's to move.
    pub tongue_out: f32,
    /// Tongue to the side, -1 the person's right .. 1 left.
    pub tongue_side: f32,
    /// Tongue tip -1 down .. 1 up.
    pub tongue_up: f32,
}

/// Ready-made expressions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Expression {
    Neutral,
    Smile,
    BigSmile,
    Sad,
    Angry,
    Surprised,
    Disgusted,
    Afraid,
    /// Eyes closed.
    Blink,
    /// Mid-word open mouth ("ah").
    TalkAh,
    /// Rounded lips ("oo").
    TalkOo,
    /// One corner of a closed mouth up.
    Smirk,
    Wink,
    Pucker,
    PuffedCheeks,
    TongueOut,
}

impl Expression {
    pub const ALL: [Expression; 16] = [
        Expression::Neutral,
        Expression::Smile,
        Expression::BigSmile,
        Expression::Sad,
        Expression::Angry,
        Expression::Surprised,
        Expression::Disgusted,
        Expression::Afraid,
        Expression::Blink,
        Expression::TalkAh,
        Expression::TalkOo,
        Expression::Smirk,
        Expression::Wink,
        Expression::Pucker,
        Expression::PuffedCheeks,
        Expression::TongueOut,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Expression::Neutral => "neutral",
            Expression::Smile => "smile",
            Expression::BigSmile => "big_smile",
            Expression::Sad => "sad",
            Expression::Angry => "angry",
            Expression::Surprised => "surprised",
            Expression::Disgusted => "disgusted",
            Expression::Afraid => "afraid",
            Expression::Blink => "blink",
            Expression::TalkAh => "talk_ah",
            Expression::TalkOo => "talk_oo",
            Expression::Smirk => "smirk",
            Expression::Wink => "wink",
            Expression::Pucker => "pucker",
            Expression::PuffedCheeks => "puffed_cheeks",
            Expression::TongueOut => "tongue_out",
        }
    }

    /// The muscles behind this expression (FACS recipes).
    pub fn muscles(self) -> FaceMuscles {
        let b = |v: f32| [v, v];
        let n = FaceMuscles::default();
        match self {
            Expression::Neutral => n,
            // AU6 + AU12, lips closed.
            Expression::Smile => FaceMuscles {
                zygomaticus_major: b(0.7),
                orbicularis_oculi: b(0.35),
                ..n
            },
            Expression::BigSmile => FaceMuscles {
                zygomaticus_major: b(1.0),
                orbicularis_oculi: b(0.6),
                levator_labii: b(0.25),
                jaw_open: 0.15,
                ..n
            },
            // AU1 + AU4 + AU15.
            Expression::Sad => FaceMuscles {
                frontalis_inner: b(0.8),
                corrugator: b(0.4),
                depressor_anguli_oris: b(0.8),
                mentalis: 0.3,
                ..n
            },
            // AU4 + AU5 + AU7 + AU23-ish press.
            Expression::Angry => FaceMuscles {
                corrugator: b(1.0),
                levator_palpebrae: b(0.4),
                orbicularis_oculi: b(0.3),
                mentalis: 0.4,
                levator_labii: b(0.2),
                ..n
            },
            // AU1 + AU2 + AU5 + AU26.
            Expression::Surprised => FaceMuscles {
                frontalis_inner: b(1.0),
                frontalis_outer: b(1.0),
                levator_palpebrae: b(0.8),
                jaw_open: 0.45,
                ..n
            },
            // AU9 + AU10 + AU15.
            Expression::Disgusted => FaceMuscles {
                levator_labii_alaeque_nasi: b(1.0),
                levator_labii: b(0.7),
                corrugator: b(0.4),
                depressor_anguli_oris: b(0.4),
                ..n
            },
            // AU1 + AU2 + AU4 + AU5 + AU20 + AU26.
            Expression::Afraid => FaceMuscles {
                frontalis_inner: b(0.9),
                frontalis_outer: b(0.5),
                corrugator: b(0.4),
                levator_palpebrae: b(0.9),
                risorius: b(0.7),
                jaw_open: 0.25,
                ..n
            },
            Expression::Blink => FaceMuscles { blink: b(1.0), ..n },
            Expression::TalkAh => FaceMuscles {
                jaw_open: 0.55,
                depressor_labii: b(0.3),
                ..n
            },
            Expression::TalkOo => FaceMuscles {
                orbicularis_oris: b(0.9),
                jaw_open: 0.2,
                ..n
            },
            Expression::Smirk => FaceMuscles {
                zygomaticus_major: [0.8, 0.0],
                orbicularis_oculi: [0.25, 0.05],
                ..n
            },
            Expression::Wink => FaceMuscles {
                blink: [1.0, 0.0],
                zygomaticus_major: [0.6, 0.0],
                cheek_raiser: [0.4, 0.0],
                ..n
            },
            Expression::Pucker => FaceMuscles { orbicularis_oris: b(1.0), ..n },
            Expression::PuffedCheeks => FaceMuscles { cheek_puff: b(1.0), ..n },
            Expression::TongueOut => FaceMuscles { tongue_out: 1.0, ..n },
        }
    }
}

/// Number of MHR expression shapes in the basis.
pub const MHR_EXPRESSIONS: usize = 72;

/// Expression shapes a person can have: MHR's, then four of their own.
pub const FACE_SHAPES: usize = MHR_EXPRESSIONS + 4;

impl FaceMuscles {
    /// Blend toward `other` by `t` (0 = self, 1 = other).
    pub fn lerp(&self, other: &FaceMuscles, t: f32) -> FaceMuscles {
        let l2 = |a: [f32; 2], b: [f32; 2]| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        let l = |a: f32, b: f32| a + (b - a) * t;
        FaceMuscles {
            frontalis_inner: l2(self.frontalis_inner, other.frontalis_inner),
            frontalis_outer: l2(self.frontalis_outer, other.frontalis_outer),
            corrugator: l2(self.corrugator, other.corrugator),
            levator_palpebrae: l2(self.levator_palpebrae, other.levator_palpebrae),
            orbicularis_oculi: l2(self.orbicularis_oculi, other.orbicularis_oculi),
            blink: l2(self.blink, other.blink),
            levator_labii_alaeque_nasi: l2(
                self.levator_labii_alaeque_nasi,
                other.levator_labii_alaeque_nasi,
            ),
            levator_labii: l2(self.levator_labii, other.levator_labii),
            zygomaticus_major: l2(self.zygomaticus_major, other.zygomaticus_major),
            buccinator: l2(self.buccinator, other.buccinator),
            depressor_anguli_oris: l2(self.depressor_anguli_oris, other.depressor_anguli_oris),
            depressor_labii: l2(self.depressor_labii, other.depressor_labii),
            risorius: l2(self.risorius, other.risorius),
            orbicularis_oris: l2(self.orbicularis_oris, other.orbicularis_oris),
            mentalis: l(self.mentalis, other.mentalis),
            jaw_open: l(self.jaw_open, other.jaw_open),
            cheek_raiser: l2(self.cheek_raiser, other.cheek_raiser),
            cheek_puff: l2(self.cheek_puff, other.cheek_puff),
            cheek_suck: l2(self.cheek_suck, other.cheek_suck),
            funnel: l2(self.funnel, other.funnel),
            roll_upper_lip: l2(self.roll_upper_lip, other.roll_upper_lip),
            roll_lower_lip: l2(self.roll_lower_lip, other.roll_lower_lip),
            lip_press: l2(self.lip_press, other.lip_press),
            lip_tighten: l2(self.lip_tighten, other.lip_tighten),
            lips_together: l2(self.lips_together, other.lips_together),
            zygomaticus_minor: l2(self.zygomaticus_minor, other.zygomaticus_minor),
            nostril_flare: l2(self.nostril_flare, other.nostril_flare),
            nostril_press: l2(self.nostril_press, other.nostril_press),
            look_side: l2(self.look_side, other.look_side),
            look_up: l2(self.look_up, other.look_up),
            upper_lip_shrug: l(self.upper_lip_shrug, other.upper_lip_shrug),
            jaw_side: l(self.jaw_side, other.jaw_side),
            jaw_forward: l(self.jaw_forward, other.jaw_forward),
            mouth_side: l(self.mouth_side, other.mouth_side),
            tongue_out: l(self.tongue_out, other.tongue_out),
            tongue_side: l(self.tongue_side, other.tongue_side),
            tongue_up: l(self.tongue_up, other.tongue_up),
        }
    }

    /// Upper-lid rest (MHR blink weight) for an unstaring neutral face.
    pub const LID_REST: f32 = 0.2;

/// Weights of the expression shapes for these activations; the last four stay 0.
    pub fn mhr_weights(&self) -> [f32; FACE_SHAPES] {
        let mut w = [0.0f32; FACE_SHAPES];
        let c = |v: f32| v.clamp(0.0, 1.0);
        let pair = |w: &mut [f32; FACE_SHAPES], l: usize, r: usize, a: [f32; 2], gain: f32| {
            w[l] += c(a[0]) * gain;
            w[r] += c(a[1]) * gain;
        };
        pair(&mut w, 22, 23, self.frontalis_inner, 1.0);
        pair(&mut w, 66, 67, self.frontalis_outer, 1.0);
        pair(&mut w, 0, 1, self.corrugator, 1.0);
        pair(&mut w, 20, 21, self.levator_palpebrae, 0.8);
        pair(&mut w, 28, 29, self.orbicularis_oculi, 1.0);
        pair(&mut w, 12, 13, self.orbicularis_oculi, 0.3);
        pair(&mut w, 14, 15, self.blink, 1.0);
        // Relaxed upper lids rest a little over the iris; the scan mean stares.
        // Raising the lids (surprise) lifts them out of this rest.
        w[14] += Self::LID_REST * (1.0 - c(self.levator_palpebrae[0]));
        w[15] += Self::LID_REST * (1.0 - c(self.levator_palpebrae[1]));
        pair(&mut w, 60, 61, self.levator_labii_alaeque_nasi, 1.2);
        pair(&mut w, 70, 71, self.levator_labii_alaeque_nasi, 0.25);
        pair(&mut w, 70, 71, self.levator_labii, 1.0);
        // A full MHR smile shape reads as a grimace; 0.6 is the natural top.
        pair(&mut w, 32, 33, self.zygomaticus_major, 0.6);
        pair(&mut w, 10, 11, self.buccinator, 0.8);
        pair(&mut w, 30, 31, self.depressor_anguli_oris, 1.2);
        pair(&mut w, 54, 55, self.depressor_labii, 1.0);
        pair(&mut w, 42, 43, self.risorius, 1.0);
        pair(&mut w, 40, 41, self.orbicularis_oris, 0.85);
        w[50] += c(self.mentalis) * 0.35;
        w[52] += c(self.mentalis) * 0.35;
        w[8] += c(self.mentalis) * 0.45;
        // The tongue needs an open mouth to come out.
        w[24] += c(self.jaw_open).max(0.42 * c(self.tongue_out));
        pair(&mut w, 4, 5, self.cheek_raiser, 1.0);
        pair(&mut w, 2, 3, self.cheek_puff, 0.8);
        pair(&mut w, 6, 7, self.cheek_suck, 1.0);
        pair(&mut w, 34, 36, self.funnel, 1.0);
        pair(&mut w, 35, 37, self.funnel, 1.0);
        pair(&mut w, 45, 47, self.roll_upper_lip, 1.0);
        pair(&mut w, 44, 46, self.roll_lower_lip, 0.7);
        pair(&mut w, 38, 39, self.lip_press, 1.0);
        pair(&mut w, 48, 49, self.lip_tighten, 1.0);
        pair(&mut w, 50, 52, self.lips_together, 1.0);
        pair(&mut w, 51, 53, self.lips_together, 1.0);
        pair(&mut w, 58, 59, self.zygomaticus_minor, 1.0);
        pair(&mut w, 62, 63, self.nostril_press, 1.0);
        pair(&mut w, 64, 65, self.nostril_flare, 1.0);
        w[9] += c(self.upper_lip_shrug);
        let mut way = |plus: usize, minus: usize, v: f32| {
            w[plus] += c(v);
            w[minus] += c(-v);
        };
        way(25, 26, self.jaw_side);
        way(56, 57, self.mouth_side);
        for k in 0..2 {
            way(16 + k, 18 + k, self.look_side[k]);
            // Shut lids take the whole of 14; looking down lowers them half way.
            way(20 + k, 14 + k, self.look_up[k] * if self.look_up[k] < 0.0 { 0.5 } else { 1.0 });
        }
        w[27] += c(self.jaw_forward);
        // A smile lifts the lower lids a little (keeps the eyes alive).
        let smile = [c(self.zygomaticus_major[0]), c(self.zygomaticus_major[1])];
        w[14] += 0.15 * smile[0];
        w[15] += 0.15 * smile[1];
        for v in &mut w {
            *v = v.clamp(0.0, 1.2);
        }
        w
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_added_muscles_leave_a_calm_face_alone() {
        let calm = FaceMuscles::default().mhr_weights();
        for (k, w) in calm.iter().enumerate() {
            let lid = k == 14 || k == 15;
            assert_eq!(*w, if lid { FaceMuscles::LID_REST } else { 0.0 }, "shape {k}");
        }
    }

    #[test]
    fn sideways_muscles_go_both_ways() {
        let to = |v: f32| {
            let m = FaceMuscles {
                jaw_side: v,
                mouth_side: v,
                look_side: [v; 2],
                look_up: [v; 2],
                ..FaceMuscles::default()
            };
            m.mhr_weights()
        };
        let (left, right) = (to(1.0), to(-1.0));
        for (l, r) in [(25, 26), (56, 57), (16, 18), (17, 19), (20, 14), (21, 15)] {
            assert!(left[l] > right[l] && right[r] > left[r], "{l} {r}");
        }
    }
}
