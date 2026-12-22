// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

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
}

impl Expression {
    pub const ALL: [Expression; 11] = [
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
        }
    }
}

/// Number of MHR expression shapes in the basis.
pub const MHR_EXPRESSIONS: usize = 72;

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
        }
    }

    /// Upper-lid rest (MHR blink weight) for an unstaring neutral face.
pub const LID_REST: f32 = 0.2;

/// Weights of MHR's 72 expression shapes for these activations.
    pub fn mhr_weights(&self) -> [f32; MHR_EXPRESSIONS] {
        let mut w = [0.0f32; MHR_EXPRESSIONS];
        let c = |v: f32| v.clamp(0.0, 1.0);
        let pair = |w: &mut [f32; MHR_EXPRESSIONS], l: usize, r: usize, a: [f32; 2], gain: f32| {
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
        pair(&mut w, 60, 61, self.levator_labii_alaeque_nasi, 1.0);
        pair(&mut w, 70, 71, self.levator_labii, 1.0);
        // A full MHR smile shape reads as a grimace; 0.6 is the natural top.
        pair(&mut w, 32, 33, self.zygomaticus_major, 0.6);
        pair(&mut w, 10, 11, self.buccinator, 0.8);
        pair(&mut w, 30, 31, self.depressor_anguli_oris, 1.0);
        pair(&mut w, 34, 36, self.depressor_labii, 1.0);
        pair(&mut w, 42, 43, self.risorius, 1.0);
        pair(&mut w, 40, 41, self.orbicularis_oris, 1.0);
        w[50] += c(self.mentalis) * 0.6;
        w[52] += c(self.mentalis) * 0.6;
        w[8] += c(self.mentalis) * 0.6;
        w[24] += c(self.jaw_open);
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
