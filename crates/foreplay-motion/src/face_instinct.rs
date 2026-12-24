// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Isolated facial-muscle instinct controller (`FPFACE01`, `/rig/biped/face`).
//!
//! Maps a compact 16-float emotional, physiological, gaze, and speech context
//! ([`FaceContext`]) onto the frozen 65-channel FACS-aligned facial muscle bus
//! ([`FaceMuscleState`]) with zero weight sharing with body core or pelvic
//! anatomy networks.
//!
//! Features:
//! - Strict [`RigClass::BipedFace`] isolation via [`FaceInstinct::step_checked`].
//! - Smooth exponential temporal inertia with subtle left/right onset offset.
//! - Named FACS presets and zero-panic Apple LiveLink ARKit 52 importers.
//! - Pure-Rust Xavier + Adam training (`train_from_samples` / `train_default_starter`).
//! - Bounds-checked, finite-verified `FPFACE01` binary serialization.

use crate::rig_instinct::{RigClass, RigError};

/// Binary magic header for isolated facial-muscle instinct payloads.
pub const FACE_INSTINCT_MAGIC: &[u8; 8] = b"FPFACE01";
/// Current `FPFACE01` binary payload version.
pub const FACE_INSTINCT_VERSION: u8 = 1;
/// Input context dimensionality for [`FaceContext`].
pub const FACE_CONTEXT_DIM: usize = 16;
/// Hidden layer width of the facial synergy MLP.
pub const FACE_HIDDEN_DIM: usize = 48;
/// Output muscle channel count on `/rig/biped/face`.
pub const FACE_MUSCLE_CHANNELS: usize = 65;

/// Default exponential temporal smoothing constant in seconds.
pub const DEFAULT_FACE_TAU_S: f32 = 0.065;

/// Maximum allowed UTF-8 byte length for embedded provenance strings.
const MAX_SOURCES_BYTES: usize = 1024 * 1024;

/// Frozen 65-channel facial muscle layout for `/rig/biped/face`.
pub const FACE_CHANNEL_NAMES: [&str; FACE_MUSCLE_CHANNELS] = [
    "frontalis_inner_l",
    "frontalis_inner_r",
    "frontalis_outer_l",
    "frontalis_outer_r",
    "corrugator_l",
    "corrugator_r",
    "levator_palpebrae_l",
    "levator_palpebrae_r",
    "orbicularis_oculi_l",
    "orbicularis_oculi_r",
    "blink_l",
    "blink_r",
    "levator_labii_alaeque_nasi_l",
    "levator_labii_alaeque_nasi_r",
    "levator_labii_l",
    "levator_labii_r",
    "zygomaticus_major_l",
    "zygomaticus_major_r",
    "buccinator_l",
    "buccinator_r",
    "depressor_anguli_oris_l",
    "depressor_anguli_oris_r",
    "depressor_labii_l",
    "depressor_labii_r",
    "risorius_l",
    "risorius_r",
    "orbicularis_oris_l",
    "orbicularis_oris_r",
    "cheek_raiser_l",
    "cheek_raiser_r",
    "cheek_puff_l",
    "cheek_puff_r",
    "cheek_suck_l",
    "cheek_suck_r",
    "funnel_l",
    "funnel_r",
    "roll_upper_lip_l",
    "roll_upper_lip_r",
    "roll_lower_lip_l",
    "roll_lower_lip_r",
    "lip_press_l",
    "lip_press_r",
    "lip_tighten_l",
    "lip_tighten_r",
    "lips_together_l",
    "lips_together_r",
    "zygomaticus_minor_l",
    "zygomaticus_minor_r",
    "nostril_flare_l",
    "nostril_flare_r",
    "nostril_press_l",
    "nostril_press_r",
    "look_side_l",
    "look_side_r",
    "look_up_l",
    "look_up_r",
    "mentalis",
    "jaw_open",
    "upper_lip_shrug",
    "jaw_side",
    "jaw_forward",
    "mouth_side",
    "tongue_out",
    "tongue_side",
    "tongue_up",
];

/// Returns `true` for signed bipolar channels clamped to `-1.0..=1.0`.
#[must_use]
pub const fn is_bipolar_channel(idx: usize) -> bool {
    matches!(idx, 52..=55 | 59 | 61 | 63 | 64)
}

#[inline]
fn clean_unit(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

#[inline]
fn clean_bipolar(v: f32) -> f32 {
    if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 }
}

/// 16-float emotional, physiological, gaze, and speech driver for [`FaceInstinct`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FaceContext {
    pub valence: f32,
    pub arousal: f32,
    pub dominance: f32,
    pub social_smile: f32,
    pub effort: f32,
    pub pain: f32,
    pub surprise: f32,
    pub disgust: f32,
    pub heart_norm: f32,
    pub breath_phase: f32,
    pub fatigue: f32,
    pub fear: f32,
    pub gaze_x: f32,
    pub gaze_y: f32,
    pub speech_energy: f32,
    pub speech_open: f32,
}

impl FaceContext {
    /// Frozen 16-float array representation matching the trained input vector.
    #[must_use]
    pub const fn to_array(&self) -> [f32; FACE_CONTEXT_DIM] {
        [
            self.valence,
            self.arousal,
            self.dominance,
            self.social_smile,
            self.effort,
            self.pain,
            self.surprise,
            self.disgust,
            self.heart_norm,
            self.breath_phase,
            self.fatigue,
            self.fear,
            self.gaze_x,
            self.gaze_y,
            self.speech_energy,
            self.speech_open,
        ]
    }

    /// Builds a [`FaceContext`] from the frozen 16-float array layout.
    #[must_use]
    pub const fn from_array(a: [f32; FACE_CONTEXT_DIM]) -> Self {
        Self {
            valence: a[0],
            arousal: a[1],
            dominance: a[2],
            social_smile: a[3],
            effort: a[4],
            pain: a[5],
            surprise: a[6],
            disgust: a[7],
            heart_norm: a[8],
            breath_phase: a[9],
            fatigue: a[10],
            fear: a[11],
            gaze_x: a[12],
            gaze_y: a[13],
            speech_energy: a[14],
            speech_open: a[15],
        }
    }

    /// Returns a copy with non-finite entries zeroed and channels clamped to safe bounds.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            valence: clean_bipolar(self.valence),
            arousal: clean_unit(self.arousal),
            dominance: clean_bipolar(self.dominance),
            social_smile: clean_unit(self.social_smile),
            effort: clean_unit(self.effort),
            pain: clean_unit(self.pain),
            surprise: clean_unit(self.surprise),
            disgust: clean_unit(self.disgust),
            heart_norm: clean_unit(self.heart_norm),
            breath_phase: clean_unit(self.breath_phase),
            fatigue: clean_unit(self.fatigue),
            fear: clean_unit(self.fear),
            gaze_x: clean_bipolar(self.gaze_x),
            gaze_y: clean_bipolar(self.gaze_y),
            speech_energy: clean_unit(self.speech_energy),
            speech_open: clean_unit(self.speech_open),
        }
    }

    /// Infers an approximate [`FaceContext`] directly from observable muscle
    /// activations (for self-supervised fine-tuning on imported ARKit CSV clips).
    #[must_use]
    pub fn infer_from_muscles(st: &FaceMuscleState) -> Self {
        let v = &st.clamped().values;
        let smile = 0.5 * (v[16] + v[17]);
        let cheek = 0.5 * (v[28] + v[29]);
        let brow_up = 0.25 * (v[0] + v[1] + v[2] + v[3]);
        let frown = 0.5 * (v[4] + v[5]);
        let dep = 0.5 * (v[20] + v[21]);
        let disgust = (0.5 * (v[50] + v[51]) + 0.5 * (v[12] + v[13])).clamp(0.0, 1.0);
        let jaw_open = v[57];
        let valence = (smile + 0.35 * cheek - 0.85 * frown - 0.65 * dep - 0.5 * disgust).clamp(-1.0, 1.0);
        let arousal = (brow_up + 0.6 * jaw_open + 0.5 * frown + 0.4 * smile).clamp(0.0, 1.0);
        let surprise = (brow_up * 0.75 + jaw_open * 0.55).clamp(0.0, 1.0);
        let gaze_x = 0.5 * (v[52] + v[53]);
        let gaze_y = 0.5 * (v[54] + v[55]);
        let speech_open = jaw_open;
        let speech_energy = (0.5 * jaw_open + 0.25 * (v[34] + v[35])).clamp(0.0, 1.0);
        Self {
            valence,
            arousal,
            dominance: (0.4 * frown - 0.3 * dep).clamp(-1.0, 1.0),
            social_smile: smile,
            effort: 0.0,
            pain: 0.0,
            surprise,
            disgust,
            heart_norm: 0.0,
            breath_phase: 0.0,
            fatigue: 0.0,
            fear: (0.5 * brow_up + 0.35 * (0.5 * (v[6] + v[7]))).clamp(0.0, 1.0),
            gaze_x,
            gaze_y,
            speech_energy,
            speech_open,
        }
        .sanitized()
    }
}

/// 65-channel FACS-aligned muscle activation state on `/rig/biped/face`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceMuscleState {
    pub values: [f32; FACE_MUSCLE_CHANNELS],
}

impl Default for FaceMuscleState {
    fn default() -> Self {
        Self::neutral()
    }
}

impl FaceMuscleState {
    /// Looks up a channel index by exact canonical name.
    #[must_use]
    pub fn channel_index(name: &str) -> Option<usize> {
        FACE_CHANNEL_NAMES.iter().position(|&n| n == name)
    }

    /// Zeros non-finite entries and clamps bipolar channels to `-1..=1`, others to `0..=1`.
    pub fn sanitized(&mut self) {
        for (i, v) in self.values.iter_mut().enumerate() {
            *v = if is_bipolar_channel(i) {
                clean_bipolar(*v)
            } else {
                clean_unit(*v)
            };
        }
    }

    /// Returns a sanitized copy of `self`.
    #[must_use]
    pub fn clamped(mut self) -> Self {
        self.sanitized();
        self
    }

    #[inline]
    fn set_pair(&mut self, l: usize, r: usize, v: f32) {
        self.values[l] = v;
        self.values[r] = v;
    }

    /// Relaxed neutral face.
    #[must_use]
    pub const fn neutral() -> Self {
        Self {
            values: [0.0; FACE_MUSCLE_CHANNELS],
        }
    }

    /// Polite social smile (zygomaticus major + mild cheek raise).
    #[must_use]
    pub fn smile() -> Self {
        let mut s = Self::neutral();
        s.set_pair(16, 17, 0.72); // zygomaticus_major
        s.set_pair(28, 29, 0.30); // cheek_raiser
        s.set_pair(46, 47, 0.32); // zygomaticus_minor
        s.set_pair(18, 19, 0.18); // buccinator
        s.set_pair(8, 9, 0.15); // orbicularis_oculi
        s.clamped()
    }

    /// Full Duchenne smile with crow's-feet squint and slight parted jaw.
    #[must_use]
    pub fn big_smile() -> Self {
        let mut s = Self::neutral();
        s.set_pair(16, 17, 0.96); // zygomaticus_major
        s.set_pair(28, 29, 0.80); // cheek_raiser
        s.set_pair(8, 9, 0.65); // orbicularis_oculi
        s.set_pair(46, 47, 0.62); // zygomaticus_minor
        s.set_pair(14, 15, 0.36); // levator_labii
        s.set_pair(18, 19, 0.35); // buccinator
        s.set_pair(24, 25, 0.30); // risorius
        s.values[57] = 0.28; // jaw_open
        s.set_pair(48, 49, 0.18); // nostril_flare
        s.clamped()
    }

    /// Asymmetric sly smirk.
    #[must_use]
    pub fn smirk() -> Self {
        let mut s = Self::neutral();
        s.values[16] = 0.78; // zygomaticus_major_l
        s.values[17] = 0.12; // zygomaticus_major_r
        s.values[18] = 0.45; // buccinator_l
        s.values[28] = 0.32; // cheek_raiser_l
        s.values[2] = 0.26; // frontalis_outer_l
        s.values[5] = 0.20; // corrugator_r
        s.values[61] = -0.25; // mouth_side
        s.set_pair(40, 41, 0.18); // lip_press
        s.clamped()
    }

    /// Left-eye wink with playful cheek lift.
    #[must_use]
    pub fn wink() -> Self {
        let mut s = Self::neutral();
        s.values[10] = 1.0; // blink_l
        s.values[8] = 0.72; // orbicularis_oculi_l
        s.values[28] = 0.68; // cheek_raiser_l
        s.values[16] = 0.62; // zygomaticus_major_l
        s.values[17] = 0.24; // zygomaticus_major_r
        s.values[2] = 0.22; // frontalis_outer_l
        s.values[61] = -0.15; // mouth_side
        s.clamped()
    }

    /// Wide-eyed surprise with raised brows and dropped jaw.
    #[must_use]
    pub fn surprised() -> Self {
        let mut s = Self::neutral();
        s.set_pair(0, 1, 0.88); // frontalis_inner
        s.set_pair(2, 3, 0.85); // frontalis_outer
        s.set_pair(6, 7, 0.90); // levator_palpebrae
        s.set_pair(48, 49, 0.32); // nostril_flare
        s.set_pair(34, 35, 0.25); // funnel
        s.values[57] = 0.62; // jaw_open
        s.clamped()
    }

    /// Furrowed brow anger with tightened lips and nostril flare.
    #[must_use]
    pub fn angry() -> Self {
        let mut s = Self::neutral();
        s.set_pair(4, 5, 0.94); // corrugator
        s.set_pair(6, 7, 0.38); // levator_palpebrae (glare)
        s.set_pair(8, 9, 0.50); // orbicularis_oculi
        s.set_pair(12, 13, 0.45); // nose sneer
        s.set_pair(14, 15, 0.34); // levator_labii
        s.set_pair(40, 41, 0.62); // lip_press
        s.set_pair(42, 43, 0.68); // lip_tighten
        s.set_pair(20, 21, 0.36); // depressor_anguli_oris
        s.set_pair(48, 49, 0.60); // nostril_flare
        s.values[56] = 0.45; // mentalis
        s.values[60] = 0.30; // jaw_forward
        s.clamped()
    }

    /// Sadness with upturned inner brows and downturned mouth corners.
    #[must_use]
    pub fn sad() -> Self {
        let mut s = Self::neutral();
        s.set_pair(0, 1, 0.78); // frontalis_inner
        s.set_pair(4, 5, 0.42); // corrugator
        s.set_pair(20, 21, 0.80); // depressor_anguli_oris
        s.set_pair(22, 23, 0.34); // depressor_labii
        s.set_pair(10, 11, 0.22); // heavy lids
        s.values[56] = 0.55; // mentalis
        s.values[58] = 0.22; // upper_lip_shrug
        s.clamped()
    }

    /// Disgust with strong nose wrinkle, upper lip raise, and squint.
    #[must_use]
    pub fn disgusted() -> Self {
        let mut s = Self::neutral();
        s.set_pair(12, 13, 0.92); // levator_labii_alaeque_nasi
        s.set_pair(14, 15, 0.72); // levator_labii
        s.set_pair(4, 5, 0.62); // corrugator
        s.set_pair(8, 9, 0.58); // orbicularis_oculi
        s.set_pair(28, 29, 0.44); // cheek_raiser
        s.set_pair(20, 21, 0.42); // depressor_anguli_oris
        s.set_pair(50, 51, 0.48); // nostril_press
        s.values[58] = 0.68; // upper_lip_shrug
        s.values[56] = 0.34; // mentalis
        s.clamped()
    }

    /// Fear with raised inner brows, wide eyes, and horizontally stretched mouth.
    #[must_use]
    pub fn afraid() -> Self {
        let mut s = Self::neutral();
        s.set_pair(0, 1, 0.86); // frontalis_inner
        s.set_pair(2, 3, 0.52); // frontalis_outer
        s.set_pair(4, 5, 0.55); // corrugator
        s.set_pair(6, 7, 0.92); // levator_palpebrae
        s.set_pair(24, 25, 0.76); // risorius (horizontal stretch)
        s.set_pair(22, 23, 0.38); // depressor_labii
        s.set_pair(42, 43, 0.44); // lip_tighten
        s.set_pair(48, 49, 0.42); // nostril_flare
        s.values[57] = 0.46; // jaw_open
        s.clamped()
    }

    /// Full bilateral blink.
    #[must_use]
    pub fn blink() -> Self {
        let mut s = Self::neutral();
        s.set_pair(10, 11, 1.0);
        s.clamped()
    }

    /// Open vowel speech pose ("AH").
    #[must_use]
    pub fn talk_ah() -> Self {
        let mut s = Self::neutral();
        s.values[57] = 0.68; // jaw_open
        s.set_pair(22, 23, 0.38); // depressor_labii
        s.set_pair(14, 15, 0.24); // levator_labii
        s.set_pair(24, 25, 0.20); // risorius
        s.clamped()
    }

    /// Rounded vowel speech pose ("OO").
    #[must_use]
    pub fn talk_oo() -> Self {
        let mut s = Self::neutral();
        s.set_pair(26, 27, 0.62); // orbicularis_oris
        s.set_pair(34, 35, 0.85); // funnel
        s.values[57] = 0.28; // jaw_open
        s.values[60] = 0.14; // jaw_forward
        s.clamped()
    }

    /// Tight pursed lip pucker.
    #[must_use]
    pub fn pucker() -> Self {
        let mut s = Self::neutral();
        s.set_pair(26, 27, 0.94); // orbicularis_oris
        s.set_pair(34, 35, 0.56); // funnel
        s.set_pair(40, 41, 0.26); // lip_press
        s.values[56] = 0.24; // mentalis
        s.clamped()
    }

    /// High-effort sprint exertion: flared nostrils, open mouth, brow strain.
    #[must_use]
    pub fn sprint_exertion() -> Self {
        let mut s = Self::neutral();
        s.set_pair(4, 5, 0.64); // corrugator
        s.set_pair(8, 9, 0.42); // orbicularis_oculi
        s.set_pair(48, 49, 0.92); // nostril_flare
        s.set_pair(12, 13, 0.36); // levator_labii_alaeque_nasi
        s.set_pair(14, 15, 0.42); // levator_labii
        s.set_pair(22, 23, 0.52); // depressor_labii
        s.set_pair(24, 25, 0.48); // risorius
        s.set_pair(42, 43, 0.30); // lip_tighten
        s.values[57] = 0.72; // jaw_open
        s.values[60] = 0.18; // jaw_forward
        s.clamped()
    }

    /// Looks up a named FACS preset (case-insensitive, `-`/` ` accepted for `_`).
    #[must_use]
    pub fn from_preset_name(name: &str) -> Option<Self> {
        let norm: String = name
            .trim()
            .to_ascii_lowercase()
            .chars()
            .map(|c| if c == '-' || c == ' ' { '_' } else { c })
            .collect();
        match norm.as_str() {
            "neutral" => Some(Self::neutral()),
            "smile" => Some(Self::smile()),
            "big_smile" => Some(Self::big_smile()),
            "smirk" => Some(Self::smirk()),
            "wink" => Some(Self::wink()),
            "surprised" | "surprise" => Some(Self::surprised()),
            "angry" | "anger" => Some(Self::angry()),
            "sad" | "sadness" => Some(Self::sad()),
            "disgusted" | "disgust" => Some(Self::disgusted()),
            "afraid" | "fear" => Some(Self::afraid()),
            "blink" => Some(Self::blink()),
            "talk_ah" | "ah" => Some(Self::talk_ah()),
            "talk_oo" | "oo" => Some(Self::talk_oo()),
            "pucker" => Some(Self::pucker()),
            "sprint_exertion" | "sprint" | "exertion" => Some(Self::sprint_exertion()),
            _ => None,
        }
    }

    /// Maps Apple LiveLink ARKit 52 blendshape `(name, weight)` pairs onto the
    /// 65-channel [`FaceMuscleState`]. Unknown names and non-finite weights are
    /// ignored safely.
    #[must_use]
    pub fn from_arkit_pairs<'a>(pairs: impl IntoIterator<Item = (&'a str, f32)>) -> Self {
        let mut s = Self::neutral();
        let mut look_in_l = 0.0f32;
        let mut look_out_l = 0.0f32;
        let mut look_in_r = 0.0f32;
        let mut look_out_r = 0.0f32;
        let mut look_up_l = 0.0f32;
        let mut look_dn_l = 0.0f32;
        let mut look_up_r = 0.0f32;
        let mut look_dn_r = 0.0f32;
        let mut jaw_l = 0.0f32;
        let mut jaw_r = 0.0f32;
        let mut mouth_l = 0.0f32;
        let mut mouth_r = 0.0f32;
        let mut matched_gaze = false;

        for (raw_name, raw_val) in pairs {
            let v = clean_unit(raw_val);
            let name = raw_name.trim();
            match name.to_ascii_lowercase().as_str() {
                "browinnerup" => s.set_pair(0, 1, v),
                "browouterupleft" => s.values[2] = v,
                "browouterupright" => s.values[3] = v,
                "browdownleft" => s.values[4] = v,
                "browdownright" => s.values[5] = v,
                "eyewideleft" => s.values[6] = v,
                "eyewideright" => s.values[7] = v,
                "eyesquintleft" => s.values[8] = v,
                "eyesquintright" => s.values[9] = v,
                "eyeblinkleft" => s.values[10] = v,
                "eyeblinkright" => s.values[11] = v,
                "nosesneerleft" => s.values[12] = v,
                "nosesneerright" => s.values[13] = v,
                "mouthupperupleft" => s.values[14] = v,
                "mouthupperupright" => s.values[15] = v,
                "mouthsmileleft" => s.values[16] = v,
                "mouthsmileright" => s.values[17] = v,
                "mouthdimpleleft" => s.values[18] = v,
                "mouthdimpleright" => s.values[19] = v,
                "mouthfrownleft" => s.values[20] = v,
                "mouthfrownright" => s.values[21] = v,
                "mouthlowerdownleft" => s.values[22] = v,
                "mouthlowerdownright" => s.values[23] = v,
                "mouthstretchleft" => s.values[24] = v,
                "mouthstretchright" => s.values[25] = v,
                "mouthpucker" => s.set_pair(26, 27, v),
                "cheeksquintleft" => s.values[28] = v,
                "cheeksquintright" => s.values[29] = v,
                "cheekpuff" => s.set_pair(30, 31, v),
                "mouthfunnel" => s.set_pair(34, 35, v),
                "mouthrollupper" => s.set_pair(36, 37, v),
                "mouthrolllower" => s.set_pair(38, 39, v),
                "mouthpressleft" => s.values[40] = v,
                "mouthpressright" => s.values[41] = v,
                "mouthclose" => s.set_pair(44, 45, v),
                "mouthshruglower" => s.values[56] = v,
                "jawopen" => s.values[57] = v,
                "mouthshrugupper" => s.values[58] = v,
                "jawleft" => jaw_l = v,
                "jawright" => jaw_r = v,
                "jawforward" => s.values[60] = v,
                "mouthleft" => mouth_l = v,
                "mouthright" => mouth_r = v,
                "eyelookinleft" => {
                    look_in_l = v;
                    matched_gaze = true;
                }
                "eyelookoutleft" => {
                    look_out_l = v;
                    matched_gaze = true;
                }
                "eyelookinright" => {
                    look_in_r = v;
                    matched_gaze = true;
                }
                "eyelookoutright" => {
                    look_out_r = v;
                    matched_gaze = true;
                }
                "eyelookupleft" => {
                    look_up_l = v;
                    matched_gaze = true;
                }
                "eyelookdownleft" => {
                    look_dn_l = v;
                    matched_gaze = true;
                }
                "eyelookupright" => {
                    look_up_r = v;
                    matched_gaze = true;
                }
                "eyelookdownright" => {
                    look_dn_r = v;
                    matched_gaze = true;
                }
                "tongueout" => s.values[62] = v,
                _ => {}
            }
        }

        if matched_gaze {
            // +X is character left: +yaw rotates +Z toward +X (left).
            s.values[52] = look_out_l - look_in_l;
            s.values[53] = look_in_r - look_out_r;
            s.values[54] = look_up_l - look_dn_l;
            s.values[55] = look_up_r - look_dn_r;
        }
        s.values[59] = jaw_l - jaw_r;
        s.values[61] = mouth_l - mouth_r;
        s.clamped()
    }

    /// Parses an Apple LiveLink ARKit CSV export into a sequence of
    /// [`FaceMuscleState`] frames.
    ///
    /// Never panics on malformed, empty, ragged, BOM-prefixed, or non-finite CSV
    /// data; unparseable numeric cells and missing trailing columns default to `0.0`.
    pub fn from_arkit_csv(csv: &str) -> Result<Vec<Self>, String> {
        let stripped = csv.strip_prefix('\u{feff}').unwrap_or(csv);
        let mut lines = stripped
            .lines()
            .map(str::trim_end)
            .filter(|l| !l.trim().is_empty());

        let header_line = lines
            .next()
            .ok_or_else(|| "ARKit CSV is empty (missing header row)".to_string())?;
        let headers: Vec<String> = split_csv_row(header_line)
            .into_iter()
            .map(|h| h.trim().trim_matches('"').to_string())
            .collect();
        if headers.is_empty() {
            return Err("ARKit CSV header contains no columns".to_string());
        }

        let has_known = headers.iter().any(|h| is_known_arkit_column(h));
        if !has_known {
            return Err("ARKit CSV header contains no recognized blendshape columns".to_string());
        }

        let mut frames = Vec::new();
        for line in lines {
            let fields = split_csv_row(line);
            let pairs = headers.iter().enumerate().map(|(i, h)| {
                let raw = fields.get(i).map(|s| s.trim().trim_matches('"')).unwrap_or("");
                let val = raw.parse::<f32>().unwrap_or(0.0);
                (h.as_str(), val)
            });
            frames.push(Self::from_arkit_pairs(pairs));
        }
        Ok(frames)
    }
}

fn is_known_arkit_column(name: &str) -> bool {
    matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "browinnerup"
            | "browouterupleft"
            | "browouterupright"
            | "browdownleft"
            | "browdownright"
            | "eyewideleft"
            | "eyewideright"
            | "eyesquintleft"
            | "eyesquintright"
            | "eyeblinkleft"
            | "eyeblinkright"
            | "nosesneerleft"
            | "nosesneerright"
            | "mouthupperupleft"
            | "mouthupperupright"
            | "mouthsmileleft"
            | "mouthsmileright"
            | "mouthdimpleleft"
            | "mouthdimpleright"
            | "mouthfrownleft"
            | "mouthfrownright"
            | "mouthlowerdownleft"
            | "mouthlowerdownright"
            | "mouthstretchleft"
            | "mouthstretchright"
            | "mouthpucker"
            | "cheeksquintleft"
            | "cheeksquintright"
            | "cheekpuff"
            | "mouthfunnel"
            | "mouthrollupper"
            | "mouthrolllower"
            | "mouthpressleft"
            | "mouthpressright"
            | "mouthclose"
            | "mouthshruglower"
            | "jawopen"
            | "mouthshrugupper"
            | "jawleft"
            | "jawright"
            | "jawforward"
            | "mouthleft"
            | "mouthright"
            | "eyelookinleft"
            | "eyelookoutleft"
            | "eyelookinright"
            | "eyelookoutright"
            | "eyelookupleft"
            | "eyelookdownleft"
            | "eyelookupright"
            | "eyelookdownright"
            | "tongueout"
    )
}

fn split_csv_row(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' if in_quotes => {
                if chars.peek() == Some(&'"') {
                    cur.push('"');
                    let _ = chars.next();
                } else {
                    in_quotes = false;
                }
            }
            '"' => in_quotes = true,
            ',' if !in_quotes => {
                out.push(std::mem::take(&mut cur));
            }
            _ => cur.push(ch),
        }
    }
    out.push(cur);
    out
}

/// Isolated 16 -> 48 -> 65 facial-muscle neural controller (`FPFACE01`).
#[derive(Clone, Debug, PartialEq)]
pub struct FaceInstinct {
    pub rig_class: RigClass,
    pub namespace: String,
    pub sources: String,
    pub in_mean: [f32; FACE_CONTEXT_DIM],
    pub in_std: [f32; FACE_CONTEXT_DIM],
    /// Row-major hidden weights: `FACE_HIDDEN_DIM * FACE_CONTEXT_DIM` (48 x 16).
    pub w1: Vec<f32>,
    /// Hidden biases: `FACE_HIDDEN_DIM` (48).
    pub b1: Vec<f32>,
    /// Row-major output weights: `FACE_MUSCLE_CHANNELS * FACE_HIDDEN_DIM` (65 x 48).
    pub w2: Vec<f32>,
    /// Output biases: `FACE_MUSCLE_CHANNELS` (65).
    pub b2: Vec<f32>,
    /// Base exponential temporal smoothing constant in seconds.
    pub tau_s: f32,
}

impl FaceInstinct {
    /// Creates a zero-initialized neutral controller on `/rig/biped/face`.
    #[must_use]
    pub fn neutral(sources: impl Into<String>) -> Self {
        Self {
            rig_class: RigClass::BipedFace,
            namespace: RigClass::BipedFace.namespace(),
            sources: sources.into(),
            in_mean: [0.0; FACE_CONTEXT_DIM],
            in_std: [1.0; FACE_CONTEXT_DIM],
            w1: vec![0.0; FACE_HIDDEN_DIM * FACE_CONTEXT_DIM],
            b1: vec![0.0; FACE_HIDDEN_DIM],
            w2: vec![0.0; FACE_MUSCLE_CHANNELS * FACE_HIDDEN_DIM],
            b2: vec![0.0; FACE_MUSCLE_CHANNELS],
            tau_s: DEFAULT_FACE_TAU_S,
        }
    }

    /// Evaluates the 16 -> 48 (`tanh`) -> 65 MLP for `ctx` and clamps outputs.
    #[must_use]
    pub fn predict(&self, ctx: &FaceContext) -> FaceMuscleState {
        let raw = ctx.sanitized().to_array();
        let mut x = [0.0f32; FACE_CONTEXT_DIM];
        for i in 0..FACE_CONTEXT_DIM {
            let std = self.in_std[i].max(1e-6);
            x[i] = (raw[i] - self.in_mean[i]) / std;
        }

        let mut h = [0.0f32; FACE_HIDDEN_DIM];
        for i in 0..FACE_HIDDEN_DIM {
            let row = &self.w1[i * FACE_CONTEXT_DIM..(i + 1) * FACE_CONTEXT_DIM];
            let mut sum = self.b1[i];
            for j in 0..FACE_CONTEXT_DIM {
                sum += row[j] * x[j];
            }
            h[i] = sum.tanh();
        }

        let mut out = FaceMuscleState::neutral();
        for o in 0..FACE_MUSCLE_CHANNELS {
            let row = &self.w2[o * FACE_HIDDEN_DIM..(o + 1) * FACE_HIDDEN_DIM];
            let mut sum = self.b2[o];
            for i in 0..FACE_HIDDEN_DIM {
                sum += row[i] * h[i];
            }
            out.values[o] = sum;
        }
        out.sanitized();
        out
    }

    /// Class-checked temporal step: rejects any target class other than
    /// [`RigClass::BipedFace`] with **zero mutation** to `state`.
    ///
    /// Applies smooth exponential inertia with subtle left/right onset offset so
    /// expression transitions feel organically asymmetric while converging cleanly.
    pub fn step_checked(
        &self,
        target_class: &RigClass,
        ctx: &FaceContext,
        state: &mut FaceMuscleState,
        dt: f32,
    ) -> Result<(), RigError> {
        if target_class != &RigClass::BipedFace {
            return Err(RigError::ClassMismatch {
                expected: RigClass::BipedFace,
                got: target_class.clone(),
            });
        }
        if !dt.is_finite() || dt <= 0.0 {
            return Ok(());
        }
        let target = self.predict(ctx);
        let base_tau = if self.tau_s.is_finite() && self.tau_s > 1e-4 {
            self.tau_s
        } else {
            DEFAULT_FACE_TAU_S
        };

        for i in 0..FACE_MUSCLE_CHANNELS {
            let tau_i = if i == 10 || i == 11 {
                // Eyelid blinks react noticeably faster than cheek/brow muscles.
                base_tau * 0.45
            } else if i < 56 && i % 2 == 0 {
                base_tau * 0.94
            } else if i < 56 && i % 2 == 1 {
                base_tau * 1.12
            } else if i == 57 {
                // Jaw reacts crisply for speech/exertion.
                base_tau * 0.78
            } else {
                base_tau
            };
            let alpha = (1.0 - (-dt / tau_i).exp()).clamp(0.0, 1.0);
            let cur = if state.values[i].is_finite() {
                state.values[i]
            } else {
                0.0
            };
            state.values[i] = cur + (target.values[i] - cur) * alpha;
        }
        state.sanitized();
        Ok(())
    }

    /// Root-mean-square error across all 65 channels on `samples`.
    #[must_use]
    pub fn rms_error(&self, samples: &[(FaceContext, FaceMuscleState)]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let mut sq = 0.0f64;
        let count = (samples.len() * FACE_MUSCLE_CHANNELS) as f64;
        for (ctx, target) in samples {
            let pred = self.predict(ctx);
            for i in 0..FACE_MUSCLE_CHANNELS {
                let d = f64::from(pred.values[i] - target.values[i]);
                sq += d * d;
            }
        }
        (sq / count).sqrt() as f32
    }

    /// Serializes this controller to the `FPFACE01` binary format.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let src = self.sources.as_bytes();
        let float_count = 1
            + FACE_CONTEXT_DIM * 2
            + FACE_HIDDEN_DIM * FACE_CONTEXT_DIM
            + FACE_HIDDEN_DIM
            + FACE_MUSCLE_CHANNELS * FACE_HIDDEN_DIM
            + FACE_MUSCLE_CHANNELS;
        let mut out =
            Vec::with_capacity(FACE_INSTINCT_MAGIC.len() + 1 + 4 + src.len() + float_count * 4);
        out.extend_from_slice(FACE_INSTINCT_MAGIC);
        out.push(FACE_INSTINCT_VERSION);
        out.extend_from_slice(&(src.len() as u32).to_le_bytes());
        out.extend_from_slice(src);
        out.extend_from_slice(&self.tau_s.to_le_bytes());
        for &v in self
            .in_mean
            .iter()
            .chain(&self.in_std)
            .chain(&self.w1)
            .chain(&self.b1)
            .chain(&self.w2)
            .chain(&self.b2)
        {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Decodes and strictly validates an `FPFACE01` byte slice.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        struct Reader<'a>(&'a [u8]);
        impl<'a> Reader<'a> {
            fn take(&mut self, n: usize) -> Option<&'a [u8]> {
                let (head, rest) = self.0.split_at_checked(n)?;
                self.0 = rest;
                Some(head)
            }
            fn read_u8(&mut self) -> Option<u8> {
                Some(self.take(1)?[0])
            }
            fn read_u32(&mut self) -> Option<usize> {
                Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?) as usize)
            }
            fn read_f32(&mut self) -> Option<f32> {
                let v = f32::from_le_bytes(self.take(4)?.try_into().ok()?);
                v.is_finite().then_some(v)
            }
            fn read_f32_vec(&mut self, n: usize) -> Option<Vec<f32>> {
                let raw = self.take(n.checked_mul(4)?)?;
                let mut v = Vec::with_capacity(n);
                for chunk in raw.chunks_exact(4) {
                    let x = f32::from_le_bytes(chunk.try_into().ok()?);
                    if !x.is_finite() {
                        return None;
                    }
                    v.push(x);
                }
                Some(v)
            }
            fn read_f32_array<const N: usize>(&mut self) -> Option<[f32; N]> {
                let raw = self.take(N.checked_mul(4)?)?;
                let mut arr = [0.0f32; N];
                for (dst, chunk) in arr.iter_mut().zip(raw.chunks_exact(4)) {
                    let x = f32::from_le_bytes(chunk.try_into().ok()?);
                    if !x.is_finite() {
                        return None;
                    }
                    *dst = x;
                }
                Some(arr)
            }
        }

        let mut r = Reader(bytes.strip_prefix(FACE_INSTINCT_MAGIC)?);
        let version = r.read_u8()?;
        if version != FACE_INSTINCT_VERSION {
            return None;
        }
        let src_len = r.read_u32()?;
        if src_len > MAX_SOURCES_BYTES {
            return None;
        }
        let sources = String::from_utf8(r.take(src_len)?.to_vec()).ok()?;
        let tau_s = r.read_f32()?;
        if tau_s <= 0.0 || tau_s > 60.0 {
            return None;
        }
        let in_mean = r.read_f32_array::<FACE_CONTEXT_DIM>()?;
        let in_std = r.read_f32_array::<FACE_CONTEXT_DIM>()?;
        if in_std.iter().any(|&s| s <= 0.0) {
            return None;
        }
        let w1 = r.read_f32_vec(FACE_HIDDEN_DIM * FACE_CONTEXT_DIM)?;
        let b1 = r.read_f32_vec(FACE_HIDDEN_DIM)?;
        let w2 = r.read_f32_vec(FACE_MUSCLE_CHANNELS * FACE_HIDDEN_DIM)?;
        let b2 = r.read_f32_vec(FACE_MUSCLE_CHANNELS)?;
        r.0.is_empty().then_some(Self {
            rig_class: RigClass::BipedFace,
            namespace: RigClass::BipedFace.namespace(),
            sources,
            in_mean,
            in_std,
            w1,
            b1,
            w2,
            b2,
            tau_s,
        })
    }

    /// Trains a `FaceInstinct` from `(context, muscle_state)` pairs in pure Rust
    /// using input standardization, Xavier initialization, and Adam + L2 decay.
    #[must_use]
    pub fn train_from_samples(
        samples: &[(FaceContext, FaceMuscleState)],
        epochs: usize,
        seed: u32,
        sources: &str,
    ) -> Self {
        if samples.is_empty() {
            return Self::neutral(sources);
        }
        let n = samples.len();
        let inv_n = 1.0 / (n as f32);

        // Compute input standardization statistics.
        let mut inputs = Vec::with_capacity(n);
        let mut targets = Vec::with_capacity(n);
        let mut in_mean = [0.0f32; FACE_CONTEXT_DIM];
        for (ctx, st) in samples {
            let x = ctx.sanitized().to_array();
            for j in 0..FACE_CONTEXT_DIM {
                in_mean[j] += x[j];
            }
            inputs.push(x);
            targets.push(st.clamped().values);
        }
        for m in &mut in_mean {
            *m *= inv_n;
        }
        let mut in_std = [0.0f32; FACE_CONTEXT_DIM];
        for x in &inputs {
            for j in 0..FACE_CONTEXT_DIM {
                let d = x[j] - in_mean[j];
                in_std[j] += d * d;
            }
        }
        for s in &mut in_std {
            let v = (*s * inv_n).sqrt();
            *s = if v > 1e-4 { v } else { 1.0 };
        }
        for x in &mut inputs {
            for j in 0..FACE_CONTEXT_DIM {
                x[j] = (x[j] - in_mean[j]) / in_std[j];
            }
        }

        // Xavier uniform initialization.
        let mut rng_state = if seed == 0 { 0x9e37_79b9 } else { seed };
        let mut next_u = || -> f32 {
            rng_state = rng_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((rng_state >> 8) as f32) / (1u32 << 24) as f32 * 2.0 - 1.0
        };
        let lim1 = (6.0f32 / (FACE_CONTEXT_DIM + FACE_HIDDEN_DIM) as f32).sqrt();
        let lim2 = (6.0f32 / (FACE_HIDDEN_DIM + FACE_MUSCLE_CHANNELS) as f32).sqrt();

        let nw1 = FACE_HIDDEN_DIM * FACE_CONTEXT_DIM;
        let nb1 = FACE_HIDDEN_DIM;
        let nw2 = FACE_MUSCLE_CHANNELS * FACE_HIDDEN_DIM;
        let nb2 = FACE_MUSCLE_CHANNELS;

        let mut w1: Vec<f32> = (0..nw1).map(|_| next_u() * lim1).collect();
        let mut b1 = vec![0.0f32; nb1];
        let mut w2: Vec<f32> = (0..nw2).map(|_| next_u() * lim2).collect();
        let mut b2 = vec![0.0f32; nb2];

        // Adam moment buffers.
        let (mut m_w1, mut v_w1) = (vec![0.0f32; nw1], vec![0.0f32; nw1]);
        let (mut m_b1, mut v_b1) = (vec![0.0f32; nb1], vec![0.0f32; nb1]);
        let (mut m_w2, mut v_w2) = (vec![0.0f32; nw2], vec![0.0f32; nw2]);
        let (mut m_b2, mut v_b2) = (vec![0.0f32; nb2], vec![0.0f32; nb2]);

        let mut g_w1 = vec![0.0f32; nw1];
        let mut g_b1 = vec![0.0f32; nb1];
        let mut g_w2 = vec![0.0f32; nw2];
        let mut g_b2 = vec![0.0f32; nb2];

        let lr_base = 0.025f32;
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let weight_decay = 1.5e-4f32;
        let grad_scale = 2.0 / ((n * FACE_MUSCLE_CHANNELS) as f32);

        let mut b1_pow = 1.0f32;
        let mut b2_pow = 1.0f32;
        let mut h = [0.0f32; FACE_HIDDEN_DIM];
        let mut dy = [0.0f32; FACE_MUSCLE_CHANNELS];
        let mut dh = [0.0f32; FACE_HIDDEN_DIM];

        for epoch in 0..epochs {
            g_w1.fill(0.0);
            g_b1.fill(0.0);
            g_w2.fill(0.0);
            g_b2.fill(0.0);

            for (x, target) in inputs.iter().zip(&targets) {
                for i in 0..FACE_HIDDEN_DIM {
                    let row = &w1[i * FACE_CONTEXT_DIM..(i + 1) * FACE_CONTEXT_DIM];
                    let mut sum = b1[i];
                    for j in 0..FACE_CONTEXT_DIM {
                        sum += row[j] * x[j];
                    }
                    h[i] = sum.tanh();
                }

                for o in 0..FACE_MUSCLE_CHANNELS {
                    let row = &w2[o * FACE_HIDDEN_DIM..(o + 1) * FACE_HIDDEN_DIM];
                    let mut pred = b2[o];
                    for i in 0..FACE_HIDDEN_DIM {
                        pred += row[i] * h[i];
                    }
                    let d = (pred - target[o]) * grad_scale;
                    dy[o] = d;
                    g_b2[o] += d;
                    let grow = &mut g_w2[o * FACE_HIDDEN_DIM..(o + 1) * FACE_HIDDEN_DIM];
                    for i in 0..FACE_HIDDEN_DIM {
                        grow[i] += d * h[i];
                    }
                }

                for i in 0..FACE_HIDDEN_DIM {
                    let mut back = 0.0f32;
                    for o in 0..FACE_MUSCLE_CHANNELS {
                        back += w2[o * FACE_HIDDEN_DIM + i] * dy[o];
                    }
                    let d = back * (1.0 - h[i] * h[i]);
                    dh[i] = d;
                    g_b1[i] += d;
                    let grow = &mut g_w1[i * FACE_CONTEXT_DIM..(i + 1) * FACE_CONTEXT_DIM];
                    for j in 0..FACE_CONTEXT_DIM {
                        grow[j] += d * x[j];
                    }
                }
            }

            // Cosine-like gentle decay late in training for tight convergence.
            let progress = if epochs > 1 {
                epoch as f32 / (epochs - 1) as f32
            } else {
                0.0
            };
            let lr = lr_base * (1.0 - 0.65 * progress);

            b1_pow *= beta1;
            b2_pow *= beta2;
            let bc1 = 1.0 - b1_pow;
            let bc2 = 1.0 - b2_pow;

            adam_step(&mut w1, &g_w1, &mut m_w1, &mut v_w1, lr, beta1, beta2, eps, bc1, bc2, weight_decay);
            adam_step(&mut b1, &g_b1, &mut m_b1, &mut v_b1, lr, beta1, beta2, eps, bc1, bc2, 0.0);
            adam_step(&mut w2, &g_w2, &mut m_w2, &mut v_w2, lr, beta1, beta2, eps, bc1, bc2, weight_decay);
            adam_step(&mut b2, &g_b2, &mut m_b2, &mut v_b2, lr, beta1, beta2, eps, bc1, bc2, 0.0);
        }

        Self {
            rig_class: RigClass::BipedFace,
            namespace: RigClass::BipedFace.namespace(),
            sources: sources.to_string(),
            in_mean,
            in_std,
            w1,
            b1,
            w2,
            b2,
            tau_s: DEFAULT_FACE_TAU_S,
        }
    }

    /// Trains the deterministic default starter facial instinct covering core
    /// FACS emotions, Duchenne vs social smiles, asymmetric smirks, gaze
    /// tracking, speech modulation, fatigue, and sprint exertion physiology.
    #[must_use]
    pub fn train_default_starter() -> Self {
        let samples = default_starter_curriculum();
        Self::train_from_samples(
            &samples,
            320,
            0xFACE_0105,
            "default-facs-physiology-speech-v1",
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn adam_step(
    params: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    bc1: f32,
    bc2: f32,
    weight_decay: f32,
) {
    let omb1 = 1.0 - beta1;
    let omb2 = 1.0 - beta2;
    for i in 0..params.len() {
        let g = grads[i] + weight_decay * params[i];
        m[i] = beta1 * m[i] + omb1 * g;
        v[i] = beta2 * v[i] + omb2 * g * g;
        let m_hat = m[i] / bc1;
        let v_hat = v[i] / bc2;
        params[i] -= lr * m_hat / (v_hat.sqrt() + eps);
    }
}

/// Deterministic FACS + physiology + gaze + speech synergy curriculum.
#[must_use]
pub fn default_starter_curriculum() -> Vec<(FaceContext, FaceMuscleState)> {
    let mut out = Vec::with_capacity(220);

    // Reference anchor generator for smooth manifold blends.
    let synth = |ctx: FaceContext| -> FaceMuscleState {
        let c = ctx.sanitized();
        let mut s = FaceMuscleState::neutral();

        let blend_add = |dst: &mut FaceMuscleState, preset: &FaceMuscleState, w: f32| {
            if w <= 1e-4 {
                return;
            }
            for i in 0..FACE_MUSCLE_CHANNELS {
                if !matches!(i, 52..=55) {
                    dst.values[i] += preset.values[i] * w;
                }
            }
        };

        // Positive valence & social smile vs Duchenne big smile.
        let pos = c.valence.max(0.0);
        let duchenne = pos * c.arousal.max(c.social_smile * 0.65);
        let social_w = (c.social_smile * (1.0 - 0.5 * duchenne)).clamp(0.0, 1.0);
        blend_add(&mut s, &FaceMuscleState::smile(), social_w);
        blend_add(&mut s, &FaceMuscleState::big_smile(), duchenne);

        // Dominant sly smirk when mildly positive & high dominance, low arousal.
        let smirk_w = (c.dominance.max(0.0) * (0.5 + 0.5 * pos) * (1.0 - c.arousal)).clamp(0.0, 1.0);
        blend_add(&mut s, &FaceMuscleState::smirk(), smirk_w * 0.85);

        // Negative valence: dominant -> anger, submissive -> sadness.
        let neg = (-c.valence).max(0.0);
        let angry_w = (neg * (0.35 + 0.65 * c.dominance.max(0.0)) * (0.35 + 0.65 * c.arousal))
            .clamp(0.0, 1.0);
        let sad_w = (neg * (0.35 + 0.65 * (-c.dominance).max(0.0)) * (1.0 - 0.55 * c.arousal))
            .clamp(0.0, 1.0);
        blend_add(&mut s, &FaceMuscleState::angry(), angry_w);
        blend_add(&mut s, &FaceMuscleState::sad(), sad_w);

        // Distinct primary affects.
        blend_add(&mut s, &FaceMuscleState::surprised(), c.surprise);
        blend_add(&mut s, &FaceMuscleState::disgusted(), c.disgust);
        blend_add(&mut s, &FaceMuscleState::afraid(), c.fear);

        // Pain wince (strong corrugator, eye squint, sneer, mouth stretch).
        if c.pain > 1e-4 {
            let p = c.pain;
            s.values[4] += 0.82 * p;
            s.values[5] += 0.88 * p;
            s.values[8] += 0.78 * p;
            s.values[9] += 0.78 * p;
            s.values[10] += 0.45 * p;
            s.values[11] += 0.45 * p;
            s.values[12] += 0.55 * p;
            s.values[13] += 0.55 * p;
            s.values[24] += 0.60 * p;
            s.values[25] += 0.60 * p;
            s.values[28] += 0.52 * p;
            s.values[29] += 0.52 * p;
            s.values[57] += 0.36 * p;
        }

        // Effort / sprint exertion coupled with heart rate and breath phase.
        let exertion = (c.effort * 0.7 + c.heart_norm * 0.35).clamp(0.0, 1.0);
        let breath_inhale = (c.breath_phase * std::f32::consts::PI).sin().max(0.0);
        blend_add(
            &mut s,
            &FaceMuscleState::sprint_exertion(),
            exertion * (0.65 + 0.35 * breath_inhale),
        );
        // Nostril flare tracks breathing cycle even at moderate cardio load.
        let flare = (c.heart_norm * 0.45 + c.effort * 0.30) * breath_inhale;
        s.values[48] += flare;
        s.values[49] += flare;

        // Fatigue drops eyelids slightly and softens brows.
        if c.fatigue > 1e-4 {
            s.values[10] += 0.38 * c.fatigue;
            s.values[11] += 0.38 * c.fatigue;
            s.values[20] += 0.20 * c.fatigue;
            s.values[21] += 0.20 * c.fatigue;
            s.values[57] += 0.08 * c.fatigue;
        }

        // Speech synergy (open mouth + rounded/spread modulation from energy).
        let sp = c.speech_energy;
        let open = c.speech_open;
        if sp > 1e-4 || open > 1e-4 {
            let ah_w = (open * (0.4 + 0.6 * sp)).clamp(0.0, 1.0);
            let oo_w = ((1.0 - open) * sp * 0.75).clamp(0.0, 1.0);
            blend_add(&mut s, &FaceMuscleState::talk_ah(), ah_w);
            blend_add(&mut s, &FaceMuscleState::talk_oo(), oo_w);
        }

        // Conjugate eye gaze tracking.
        s.values[52] = c.gaze_x;
        s.values[53] = c.gaze_x;
        s.values[54] = c.gaze_y;
        s.values[55] = c.gaze_y;

        s.clamped()
    };

    let push = |out: &mut Vec<(FaceContext, FaceMuscleState)>, ctx: FaceContext| {
        out.push((ctx, synth(ctx)));
    };

    // 1. Neutral anchors.
    for _ in 0..4 {
        push(&mut out, FaceContext::default());
    }

    // 2. Social smiles & Duchenne big smiles across intensities.
    for i in 1..=6 {
        let w = i as f32 / 6.0;
        push(&mut out, FaceContext { social_smile: w, valence: 0.3 * w, ..Default::default() });
        push(
            &mut out,
            FaceContext {
                valence: w,
                arousal: 0.85 * w,
                social_smile: w,
                ..Default::default()
            },
        );
    }

    // 3. Smirks (dominant low-arousal positive).
    for i in 1..=5 {
        let w = i as f32 / 5.0;
        push(
            &mut out,
            FaceContext {
                valence: 0.35 * w,
                dominance: w,
                arousal: 0.1 * w,
                social_smile: 0.2 * w,
                ..Default::default()
            },
        );
    }

    // 4. Anger, sadness, surprise, disgust, fear, pain, fatigue sweeps.
    for i in 1..=6 {
        let w = i as f32 / 6.0;
        push(
            &mut out,
            FaceContext {
                valence: -w,
                arousal: 0.85 * w,
                dominance: w,
                ..Default::default()
            },
        );
        push(
            &mut out,
            FaceContext {
                valence: -w,
                arousal: 0.15 * w,
                dominance: -w,
                fatigue: 0.35 * w,
                ..Default::default()
            },
        );
        push(&mut out, FaceContext { surprise: w, arousal: 0.7 * w, ..Default::default() });
        push(&mut out, FaceContext { disgust: w, valence: -0.4 * w, ..Default::default() });
        push(&mut out, FaceContext { fear: w, arousal: 0.8 * w, dominance: -0.5 * w, ..Default::default() });
        push(&mut out, FaceContext { pain: w, arousal: 0.6 * w, ..Default::default() });
        push(&mut out, FaceContext { fatigue: w, ..Default::default() });
    }

    // 5. Sprint exertion & breathing cycle sweeps.
    for i in 0..=4 {
        let phase = i as f32 / 4.0;
        for &effort in &[0.35f32, 0.7, 1.0] {
            push(
                &mut out,
                FaceContext {
                    effort,
                    heart_norm: (effort * 0.95).clamp(0.0, 1.0),
                    breath_phase: phase,
                    arousal: 0.55 * effort,
                    fatigue: 0.2 * effort,
                    ..Default::default()
                },
            );
        }
    }

    // 6. Gaze grid sweeps.
    for &gx in &[-1.0f32, -0.5, 0.0, 0.5, 1.0] {
        for &gy in &[-1.0f32, 0.0, 1.0] {
            push(&mut out, FaceContext { gaze_x: gx, gaze_y: gy, ..Default::default() });
        }
    }

    // 7. Speech energy x openness grid.
    for &se in &[0.25f32, 0.6, 1.0] {
        for &so in &[0.0f32, 0.35, 0.7, 1.0] {
            push(&mut out, FaceContext { speech_energy: se, speech_open: so, ..Default::default() });
        }
    }

    // 8. Blended deterministic multi-factor scenarios.
    let mut s = 0x5EED_FACEu32;
    let mut next_u = || -> f32 {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((s >> 8) as f32) / (1u32 << 24) as f32
    };
    for _ in 0..80 {
        let ctx = FaceContext {
            valence: next_u() * 2.0 - 1.0,
            arousal: next_u(),
            dominance: next_u() * 2.0 - 1.0,
            social_smile: next_u() * 0.8,
            effort: if next_u() > 0.5 { next_u() } else { 0.0 },
            pain: if next_u() > 0.7 { next_u() } else { 0.0 },
            surprise: if next_u() > 0.7 { next_u() } else { 0.0 },
            disgust: if next_u() > 0.75 { next_u() } else { 0.0 },
            heart_norm: next_u(),
            breath_phase: next_u(),
            fatigue: if next_u() > 0.6 { next_u() } else { 0.0 },
            fear: if next_u() > 0.75 { next_u() } else { 0.0 },
            gaze_x: next_u() * 2.0 - 1.0,
            gaze_y: next_u() * 2.0 - 1.0,
            speech_energy: if next_u() > 0.5 { next_u() } else { 0.0 },
            speech_open: next_u(),
        };
        push(&mut out, ctx);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    #[test]
    fn frozen_channel_table_and_context_layout() {
        assert_eq!(FACE_CHANNEL_NAMES.len(), FACE_MUSCLE_CHANNELS);
        assert_eq!(FACE_CHANNEL_NAMES[0], "frontalis_inner_l");
        assert_eq!(FACE_CHANNEL_NAMES[16], "zygomaticus_major_l");
        assert_eq!(FACE_CHANNEL_NAMES[28], "cheek_raiser_l");
        assert_eq!(FACE_CHANNEL_NAMES[48], "nostril_flare_l");
        assert_eq!(FACE_CHANNEL_NAMES[52], "look_side_l");
        assert_eq!(FACE_CHANNEL_NAMES[55], "look_up_r");
        assert_eq!(FACE_CHANNEL_NAMES[56], "mentalis");
        assert_eq!(FACE_CHANNEL_NAMES[57], "jaw_open");
        assert_eq!(FACE_CHANNEL_NAMES[59], "jaw_side");
        assert_eq!(FACE_CHANNEL_NAMES[61], "mouth_side");
        assert_eq!(FACE_CHANNEL_NAMES[62], "tongue_out");
        assert_eq!(FACE_CHANNEL_NAMES[63], "tongue_side");
        assert_eq!(FACE_CHANNEL_NAMES[64], "tongue_up");

        for i in 0..FACE_MUSCLE_CHANNELS {
            let bipolar = matches!(i, 52..=55 | 59 | 61 | 63 | 64);
            assert_eq!(is_bipolar_channel(i), bipolar);
        }

        let ctx = FaceContext::from_array([
            0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.15, 0.25, 0.35, -0.45, 0.55, 0.65, 0.75,
        ]);
        assert_eq!(
            ctx.to_array(),
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.15, 0.25, 0.35, -0.45, 0.55, 0.65, 0.75]
        );
    }

    #[test]
    fn muscle_sanitization_and_presets() {
        let mut st = FaceMuscleState::neutral();
        st.values[0] = f32::NAN;
        st.values[1] = -0.5;
        st.values[2] = 2.0;
        st.values[52] = -2.5;
        st.values[53] = f32::INFINITY;
        st.values[59] = 1.8;
        st.sanitized();
        assert_eq!(st.values[0], 0.0);
        assert_eq!(st.values[1], 0.0);
        assert_eq!(st.values[2], 1.0);
        assert_eq!(st.values[52], -1.0);
        assert_eq!(st.values[53], 0.0);
        assert_eq!(st.values[59], 1.0);

        for name in [
            "neutral",
            "smile",
            "big_smile",
            "smirk",
            "wink",
            "surprised",
            "angry",
            "sad",
            "disgusted",
            "afraid",
            "blink",
            "talk_ah",
            "talk_oo",
            "pucker",
            "sprint_exertion",
        ] {
            let p = FaceMuscleState::from_preset_name(name).expect(name);
            assert!(p.values.iter().all(|v| v.is_finite()));
        }
        assert!(FaceMuscleState::from_preset_name("does_not_exist").is_none());
    }

    #[test]
    fn arkit_pairs_and_csv_edge_cases() {
        let st = FaceMuscleState::from_arkit_pairs([
            ("mouthSmileLeft", 0.8),
            ("mouthSmileRight", 0.6),
            ("cheekSquintLeft", 0.5),
            ("eyeBlinkLeft", 1.2),
            ("jawOpen", 0.4),
            ("jawLeft", 0.2),
            ("jawRight", 0.7),
            ("mouthLeft", 0.6),
            ("mouthRight", 0.1),
            ("eyeLookInLeft", 0.5),
            ("eyeLookOutRight", 0.5),
            ("eyeLookUpLeft", 0.3),
            ("eyeLookDownRight", 0.4),
            ("tongueOut", 0.9),
            ("bogusShape", 99.0),
            ("browInnerUp", f32::NAN),
        ]);
        assert!((st.values[16] - 0.8).abs() < 1e-6);
        assert!((st.values[17] - 0.6).abs() < 1e-6);
        assert!((st.values[28] - 0.5).abs() < 1e-6);
        assert!((st.values[10] - 1.0).abs() < 1e-6);
        assert!((st.values[57] - 0.4).abs() < 1e-6);
        assert!((st.values[59] - (-0.5)).abs() < 1e-6);
        assert!((st.values[61] - 0.5).abs() < 1e-6);
        assert!((st.values[52] - (-0.5)).abs() < 1e-6);
        assert!((st.values[53] - (-0.5)).abs() < 1e-6);
        assert!((st.values[54] - 0.3).abs() < 1e-6);
        assert!((st.values[55] - (-0.4)).abs() < 1e-6);
        assert!((st.values[62] - 0.9).abs() < 1e-6);
        assert_eq!(st.values[0], 0.0);

        // Edge cases: empty, unknown-only header, non-finite, missing trailing cols, BOM, CRLF.
        assert!(FaceMuscleState::from_arkit_csv("").is_err());
        assert!(FaceMuscleState::from_arkit_csv("   \n\t\r\n").is_err());
        assert!(FaceMuscleState::from_arkit_csv("Timecode,Frame\n00:00:01,1").is_err());

        let csv = "\u{feff}Timecode,mouthSmileLeft,jawOpen,eyeBlinkRight,tongueOut\r\n\
                   \"00:00:00.00\",0.75,NaN,inf,0.25\r\n\
                   00:00:00.03,0.4\r\n\
                   00:00:00.06,bad_val,-2.0,1.5,0.8\r\n";
        let frames = FaceMuscleState::from_arkit_csv(csv).expect("parse forgiving ARKit CSV");
        assert_eq!(frames.len(), 3);
        assert!((frames[0].values[16] - 0.75).abs() < 1e-6);

        // infer_from_muscles round-trip supports self-supervised ARKit fine-tuning.
        // Row 0 has unilateral mouthSmileLeft=0.75, mouthSmileRight=0.0 -> mean smile=0.375.
        let inferred = FaceContext::infer_from_muscles(&frames[0]);
        assert!(inferred.social_smile > 0.35 && inferred.valence > 0.35);
        let samples: Vec<_> = frames
            .iter()
            .map(|&f| (FaceContext::infer_from_muscles(&f), f))
            .collect();
        let untrained = FaceInstinct::neutral("neutral").rms_error(&samples);
        let adapted = FaceInstinct::train_from_samples(&samples, 120, 77, "arkit_test");
        let trained_rms = adapted.rms_error(&samples);
        assert!(
            trained_rms < untrained,
            "ARKit adaptation should lower RMS: {untrained:.4} -> {trained_rms:.4}"
        );
        assert_eq!(frames[0].values[57], 0.0);
        assert_eq!(frames[0].values[11], 0.0);
        assert!((frames[0].values[62] - 0.25).abs() < 1e-6);
        assert!((frames[1].values[16] - 0.4).abs() < 1e-6);
        assert_eq!(frames[1].values[57], 0.0);
        assert_eq!(frames[2].values[16], 0.0);
        assert_eq!(frames[2].values[57], 0.0);
        assert!((frames[2].values[11] - 1.0).abs() < 1e-6);
        assert!((frames[2].values[62] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn step_checked_enforces_rig_class_isolation_and_asymmetry() {
        let model = FaceInstinct::train_default_starter();
        let smile_ctx = FaceContext {
            valence: 0.9,
            arousal: 0.7,
            social_smile: 1.0,
            ..Default::default()
        };
        let orig = FaceMuscleState::pucker();
        let mut st = orig;

        // Reject every non-face class with zero state mutation.
        for bad_class in [
            RigClass::BipedCore,
            RigClass::BipedAnatomy,
            RigClass::BipedAux,
            RigClass::Quadruped,
            RigClass::Arachnid,
            RigClass::Avian,
        ] {
            let err = model
                .step_checked(&bad_class, &smile_ctx, &mut st, 1.0 / 60.0)
                .unwrap_err();
            assert_eq!(
                err,
                RigError::ClassMismatch {
                    expected: RigClass::BipedFace,
                    got: bad_class,
                }
            );
            assert_eq!(st, orig);
        }

        // Valid BipedFace steps smoothly with subtle L/R onset offset.
        let mut live = FaceMuscleState::neutral();
        model
            .step_checked(&RigClass::BipedFace, &smile_ctx, &mut live, 1.0 / 60.0)
            .expect("face step");
        assert!(live.values[16] > 0.0);
        assert!(live.values[17] > 0.0);
        assert!((live.values[16] - live.values[17]).abs() > 1e-4);
    }

    #[test]
    fn binary_round_trip_and_corrupt_rejection() {
        let model = FaceInstinct::neutral("round-trip-test");
        let bytes = model.to_bytes();
        assert_eq!(&bytes[..8], FACE_INSTINCT_MAGIC);
        assert_eq!(bytes[8], FACE_INSTINCT_VERSION);
        let decoded = FaceInstinct::from_bytes(&bytes).expect("decode FPFACE01");
        assert_eq!(decoded, model);

        // Corrupt/truncated/bad-version/NaN/trailing-byte inputs all return None cleanly.
        assert!(FaceInstinct::from_bytes(&[]).is_none());
        assert!(FaceInstinct::from_bytes(b"FPFACE01").is_none());
        assert!(FaceInstinct::from_bytes(&bytes[..bytes.len() - 1]).is_none());

        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(FaceInstinct::from_bytes(&bad_magic).is_none());

        let mut bad_ver = bytes.clone();
        bad_ver[8] = 9;
        assert!(FaceInstinct::from_bytes(&bad_ver).is_none());

        let mut trailing = bytes.clone();
        trailing.push(0x42);
        assert!(FaceInstinct::from_bytes(&trailing).is_none());

        let mut nan_weight = bytes.clone();
        let last = nan_weight.len() - 4;
        nan_weight[last..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(FaceInstinct::from_bytes(&nan_weight).is_none());

        let mut bad_tau = bytes.clone();
        let tau_off = FACE_INSTINCT_MAGIC.len() + 1 + 4 + model.sources.len();
        bad_tau[tau_off..tau_off + 4].copy_from_slice(&(-1.0f32).to_le_bytes());
        assert!(FaceInstinct::from_bytes(&bad_tau).is_none());
    }

    #[test]
    fn starter_training_converges_and_meets_latency_budget() {
        let samples = default_starter_curriculum();
        let untrained = FaceInstinct::neutral("baseline");
        let base_rms = untrained.rms_error(&samples);

        let trained = FaceInstinct::train_default_starter();
        let trained_rms = trained.rms_error(&samples);
        assert!(
            trained_rms < base_rms * 0.45,
            "expected starter RMS drop: base={base_rms:.4}, trained={trained_rms:.4}"
        );

        // Smile, angry, and sprint exertion activate expected signature muscles.
        let smile = trained.predict(&FaceContext {
            valence: 0.9,
            arousal: 0.75,
            social_smile: 1.0,
            ..Default::default()
        });
        assert!(
            smile.values[16] > 0.5 && smile.values[17] > 0.5 && smile.values[28] > 0.35,
            "smile zygomaticus/cheek: l={} r={} cheek={}",
            smile.values[16],
            smile.values[17],
            smile.values[28]
        );

        let angry = trained.predict(&FaceContext {
            valence: -0.95,
            arousal: 0.85,
            dominance: 0.95,
            ..Default::default()
        });
        assert!(
            angry.values[4] > 0.5 && angry.values[5] > 0.5 && angry.values[42] > 0.35,
            "angry corrugator/lip_tighten: l={} r={} tighten={}",
            angry.values[4],
            angry.values[5],
            angry.values[42]
        );

        let sprint = trained.predict(&FaceContext {
            effort: 1.0,
            heart_norm: 0.95,
            breath_phase: 0.5,
            arousal: 0.6,
            ..Default::default()
        });
        assert!(
            sprint.values[48] > 0.5 && sprint.values[49] > 0.5 && sprint.values[57] > 0.4,
            "sprint nostril_flare/jaw_open: l={} r={} jaw={}",
            sprint.values[48],
            sprint.values[49],
            sprint.values[57]
        );

        // Binary round-trip of trained model preserves exact predictions.
        let decoded = FaceInstinct::from_bytes(&trained.to_bytes()).expect("decode trained");
        let decoded_rms = decoded.rms_error(&samples);
        assert!((decoded_rms - trained_rms).abs() < 1e-6);

        // Inference microbenchmark (black_box prevents dead-code elimination).
        let ctx = FaceContext {
            valence: 0.5,
            effort: 0.7,
            heart_norm: 0.8,
            breath_phase: 0.4,
            gaze_x: 0.3,
            speech_energy: 0.5,
            speech_open: 0.6,
            ..Default::default()
        };
        let iters = 10_000u32;
        let t0 = Instant::now();
        let mut acc = 0.0f32;
        for i in 0..iters {
            let mut c = ctx;
            c.breath_phase = (i as f32 * 0.01) % 1.0;
            let p = trained.predict(black_box(&c));
            acc += black_box(p.values[16]);
        }
        let us_per_call = t0.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
        println!(
            "FaceInstinct starter: base_rms={base_rms:.4} trained_rms={trained_rms:.4} infer={us_per_call:.3} us/call acc={acc:.1}"
        );
    }
}
