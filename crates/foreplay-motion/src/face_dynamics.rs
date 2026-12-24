// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Autonomic facial micro-life and co-articulated speech viseme drivers.
//!
//! Operates directly on the frozen 65-channel [`FaceMuscleState`] layout
//! (`+X` = character left; bipolar channels `{52..=55, 59, 61, 63, 64}`).
//! Pure Rust with zero external crates, zero global mutable state, and strict
//! NaN/Inf sanitization on all inputs and outputs.

use std::f32::consts::PI;

use crate::face_instinct::{FACE_MUSCLE_CHANNELS, FaceMuscleState};

/// Maximum number of concurrent transient micro-expression bursts tracked by [`FaceMicroLife`].
const MAX_ACTIVE_MICROS: usize = 8;

/// Minimum and maximum stochastic blink intervals in seconds.
const BLINK_INTERVAL_MIN_S: f32 = 2.5;
const BLINK_INTERVAL_MAX_S: f32 = 5.5;

/// Minimum and maximum blink lid-closure durations in seconds.
const BLINK_DURATION_MIN_S: f32 = 0.14;
const BLINK_DURATION_MAX_S: f32 = 0.22;

/// Gaze jump magnitude that triggers a coupled blink reflex.
const SACCADE_BLINK_THRESHOLD: f32 = 0.35;

/// Co-articulation lookahead window bounds in seconds (`-80 ms` lag to `+80 ms` lookahead)
/// paired with a `50 ms` muscular settle matching jaw inertia (`DEFAULT_FACE_TAU_S * 0.78`).
const COARTIC_LOOKBEHIND_S: f32 = 0.080;
const COARTIC_LOOKAHEAD_S: f32 = 0.080;
const COARTIC_SETTLE_TAU_S: f32 = 0.050;

/// Transient asymmetric facial micro-expression categories (`150–350 ms` bursts).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MicroExpressionKind {
    FlashSmile,
    FlashFrown,
    FlashSurprise,
    FlashDisgust,
    FlashContempt,
    BrowPunctuation,
}

#[derive(Clone, Copy, Debug)]
struct ActiveMicro {
    kind: MicroExpressionKind,
    intensity: f32,
    elapsed_s: f32,
    duration_s: f32,
    left_dominant: bool,
    asymmetry: f32,
}

#[derive(Clone, Copy, Debug)]
struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        // Ensure non-zero state via a fixed odd constant.
        let s = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed ^ 0xD1B5_4A32_D192_ED03
        };
        Self(if s == 0 { 1 } else { s })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / (1u32 << 24) as f32
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + self.next_unit() * (hi - lo)
    }
}

#[inline]
fn clean_finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn clean_unit(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

#[inline]
fn clean_bipolar(v: f32) -> f32 {
    if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-6 {
        return 0.0;
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Deterministic autonomic facial life layer (seeded xorshift RNG, zero global state).
///
/// Synthesizes:
/// - Natural stochastic blinking (`2.5–5.5 s` interval, `140–220 ms` bell-shaped closure,
///   plus reflex blinks coupled to large gaze saccades).
/// - Eyelid-follows-gaze coupling (`look_up > 0` lifts `levator_palpebrae`, `look_up < 0`
///   drapes `blink` lids gently).
/// - Subtle saccadic eye darts (micro-fixations biased by target gaze).
/// - Breathing nostril flare and jaw relax pulse synced to `breath_phase`.
/// - Transient asymmetric micro-expression bursts (`150–350 ms`).
#[derive(Clone, Debug)]
pub struct FaceMicroLife {
    rng: XorShift64,
    blink_cooldown_s: f32,
    blink_elapsed_s: f32,
    blink_duration_s: f32,
    blinking: bool,
    last_gaze: [f32; 2],
    has_gaze: bool,
    saccade_cooldown_s: f32,
    saccade_target: [f32; 2],
    saccade_current: [f32; 2],
    micros: Vec<ActiveMicro>,
}

impl Default for FaceMicroLife {
    fn default() -> Self {
        Self::new(0xF4CE_11FE_2026_0001)
    }
}

impl FaceMicroLife {
    /// Creates a new deterministic autonomic facial life controller seeded with `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let mut rng = XorShift64::new(seed);
        let blink_cooldown_s = rng.range(BLINK_INTERVAL_MIN_S, BLINK_INTERVAL_MAX_S);
        let saccade_cooldown_s = rng.range(0.35, 1.25);
        Self {
            rng,
            blink_cooldown_s,
            blink_elapsed_s: 0.0,
            blink_duration_s: BLINK_DURATION_MIN_S,
            blinking: false,
            last_gaze: [0.0, 0.0],
            has_gaze: false,
            saccade_cooldown_s,
            saccade_target: [0.0, 0.0],
            saccade_current: [0.0, 0.0],
            micros: Vec::with_capacity(MAX_ACTIVE_MICROS),
        }
    }

    /// Returns `true` if a blink closure is currently active.
    #[must_use]
    pub fn is_blinking(&self) -> bool {
        self.blinking
    }

    /// Triggers a transient asymmetric micro-expression burst (`150–350 ms`).
    ///
    /// Non-finite or out-of-range inputs are sanitized safely.
    pub fn trigger_micro(&mut self, kind: MicroExpressionKind, intensity: f32, duration_s: f32) {
        let intensity = clean_unit(intensity);
        if intensity <= 1e-4 {
            return;
        }
        let duration_s = clean_finite(duration_s, 0.22).clamp(0.15, 0.35);
        let left_dominant = (self.rng.next_u64() & 1) == 0;
        let asymmetry = self.rng.range(0.55, 0.85);

        if self.micros.len() >= MAX_ACTIVE_MICROS {
            // Evict the oldest active burst to stay strictly bounded.
            self.micros.remove(0);
        }
        self.micros.push(ActiveMicro {
            kind,
            intensity,
            elapsed_s: 0.0,
            duration_s,
            left_dominant,
            asymmetry,
        });
    }

    fn start_blink(&mut self) {
        self.blinking = true;
        self.blink_elapsed_s = 0.0;
        self.blink_duration_s = self.rng.range(BLINK_DURATION_MIN_S, BLINK_DURATION_MAX_S);
        self.blink_cooldown_s = self.rng.range(BLINK_INTERVAL_MIN_S, BLINK_INTERVAL_MAX_S);
    }

    /// Advances autonomic life timers by `dt` seconds and overlays blinks, gaze-lid
    /// coupling, saccades, breathing motion, and active micro-expressions onto `state`.
    pub fn apply(
        &mut self,
        dt: f32,
        breath_phase: f32,
        arousal: f32,
        gaze: [f32; 2],
        state: &mut FaceMuscleState,
    ) {
        let dt_safe = if dt.is_finite() && dt > 0.0 {
            dt.min(10.0)
        } else {
            0.0
        };
        let arousal = clean_unit(arousal);
        let phase = if breath_phase.is_finite() {
            breath_phase.rem_euclid(1.0)
        } else {
            0.0
        };
        let gx = clean_bipolar(gaze[0]);
        let gy = clean_bipolar(gaze[1]);

        // Sanitize incoming state before overlaying autonomic layers.
        state.sanitized();

        // 1. Saccadic gaze jump detection -> reflex blink coupling.
        if self.has_gaze {
            let dx = gx - self.last_gaze[0];
            let dy = gy - self.last_gaze[1];
            let jump = (dx * dx + dy * dy).sqrt();
            if jump >= SACCADE_BLINK_THRESHOLD && !self.blinking {
                self.start_blink();
            }
        }
        self.last_gaze = [gx, gy];
        self.has_gaze = true;

        // 2. Stochastic blink scheduler (2.5–5.5 s interval, 140–220 ms bell curve).
        let blink_weight = if self.blinking {
            self.blink_elapsed_s += dt_safe;
            let p = (self.blink_elapsed_s / self.blink_duration_s.max(1e-3)).clamp(0.0, 1.0);
            if p >= 1.0 {
                self.blinking = false;
                0.0
            } else {
                // Slightly asymmetric natural blink: fast close, softer reopen.
                (PI * p.powf(0.75)).sin().clamp(0.0, 1.0)
            }
        } else {
            self.blink_cooldown_s -= dt_safe;
            if self.blink_cooldown_s <= 0.0 {
                self.start_blink();
                let p = (self.blink_elapsed_s / self.blink_duration_s.max(1e-3)).clamp(0.0, 1.0);
                (PI * p.powf(0.75)).sin().clamp(0.0, 1.0)
            } else {
                0.0
            }
        };

        if blink_weight > 0.0 {
            state.values[10] = state.values[10].max(blink_weight);
            state.values[11] = state.values[11].max(blink_weight);
        }

        // 3. Subtle saccadic eye darts biased around target gaze.
        self.saccade_cooldown_s -= dt_safe;
        if self.saccade_cooldown_s <= 0.0 {
            let max_x = 0.06 + 0.03 * arousal;
            let max_y = 0.035 + 0.02 * arousal;
            let bias_x = gx * 0.025;
            let bias_y = gy * 0.015;
            self.saccade_target[0] = (self.rng.range(-max_x, max_x) + bias_x).clamp(-0.12, 0.12);
            self.saccade_target[1] = (self.rng.range(-max_y, max_y) + bias_y).clamp(-0.08, 0.08);
            let min_cd = 0.28 + (1.0 - arousal) * 0.20;
            let max_cd = 0.90 + (1.0 - arousal) * 0.70;
            self.saccade_cooldown_s = self.rng.range(min_cd, max_cd);
        }

        let saccade_alpha = if dt_safe > 0.0 {
            (1.0 - (-dt_safe / 0.025).exp()).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.saccade_current[0] += (self.saccade_target[0] - self.saccade_current[0]) * saccade_alpha;
        self.saccade_current[1] += (self.saccade_target[1] - self.saccade_current[1]) * saccade_alpha;

        state.values[52] += self.saccade_current[0];
        state.values[53] += self.saccade_current[0];
        state.values[54] += self.saccade_current[1];
        state.values[55] += self.saccade_current[1];

        // 4. Eyelid-follows-gaze coupling using effective vertical gaze (blink-gated).
        let effective_look_up = clean_bipolar(gy + self.saccade_current[1]);
        if effective_look_up > 0.0 {
            let lift = effective_look_up * 0.45;
            state.values[6] = state.values[6].max(lift * (1.0 - state.values[10].clamp(0.0, 1.0))); // levator_palpebrae_l
            state.values[7] = state.values[7].max(lift * (1.0 - state.values[11].clamp(0.0, 1.0))); // levator_palpebrae_r
        } else if effective_look_up < 0.0 {
            let drape = (-effective_look_up) * 0.32;
            state.values[10] = state.values[10].max(drape); // blink_l
            state.values[11] = state.values[11].max(drape); // blink_r
        }

        // 5. Breathing nostril flare and subtle jaw relax pulse.
        let breath_inhale = (phase * PI).sin().max(0.0);
        let nostril_pulse = (0.04 + 0.14 * arousal) * breath_inhale;
        let jaw_pulse = (0.015 + 0.045 * arousal) * breath_inhale;
        state.values[48] += nostril_pulse;
        state.values[49] += nostril_pulse;
        state.values[57] += jaw_pulse;

        // 6. Active transient asymmetric micro-expressions.
        let mut i = 0;
        while i < self.micros.len() {
            let m = &mut self.micros[i];
            m.elapsed_s += dt_safe;
            let t = m.elapsed_s / m.duration_s.max(1e-3);
            if t >= 1.0 {
                self.micros.remove(i);
                continue;
            }
            let env = if t < 0.20 {
                // Fast organic onset.
                (t / 0.20 * PI * 0.5).sin()
            } else if t < 0.45 {
                1.0
            } else {
                // Smooth cosine release.
                let r = ((t - 0.45) / 0.55).clamp(0.0, 1.0);
                0.5 * (1.0 + (r * PI).cos())
            };
            let w = m.intensity * env;
            let (wl, wr) = if m.left_dominant {
                (w, w * m.asymmetry)
            } else {
                (w * m.asymmetry, w)
            };
            overlay_micro(m.kind, w, wl, wr, m.left_dominant, state);
            i += 1;
        }

        state.sanitized();
    }
}

#[inline]
fn overlay_micro(
    kind: MicroExpressionKind,
    w: f32,
    wl: f32,
    wr: f32,
    left_dominant: bool,
    state: &mut FaceMuscleState,
) {
    match kind {
        MicroExpressionKind::FlashSmile => {
            state.values[16] += 0.65 * wl; // zygomaticus_major_l
            state.values[17] += 0.65 * wr; // zygomaticus_major_r
            state.values[28] += 0.30 * wl; // cheek_raiser_l
            state.values[29] += 0.30 * wr; // cheek_raiser_r
            state.values[8] += 0.16 * wl; // orbicularis_oculi_l
            state.values[9] += 0.16 * wr; // orbicularis_oculi_r
        }
        MicroExpressionKind::FlashFrown => {
            state.values[4] += 0.72 * wl; // corrugator_l
            state.values[5] += 0.72 * wr; // corrugator_r
            state.values[20] += 0.48 * wl; // depressor_anguli_oris_l
            state.values[21] += 0.48 * wr; // depressor_anguli_oris_r
            state.values[40] += 0.28 * wl; // lip_press_l
            state.values[41] += 0.28 * wr; // lip_press_r
        }
        MicroExpressionKind::FlashSurprise => {
            state.values[0] += 0.78 * wl; // frontalis_inner_l
            state.values[1] += 0.78 * wr; // frontalis_inner_r
            state.values[2] += 0.72 * wl; // frontalis_outer_l
            state.values[3] += 0.72 * wr; // frontalis_outer_r
            state.values[6] += 0.65 * wl; // levator_palpebrae_l
            state.values[7] += 0.65 * wr; // levator_palpebrae_r
            state.values[57] += 0.22 * w; // jaw_open
        }
        MicroExpressionKind::FlashDisgust => {
            state.values[12] += 0.75 * wl; // levator_labii_alaeque_nasi_l
            state.values[13] += 0.75 * wr; // levator_labii_alaeque_nasi_r
            state.values[14] += 0.55 * wl; // levator_labii_l
            state.values[15] += 0.55 * wr; // levator_labii_r
            state.values[50] += 0.42 * wl; // nostril_press_l
            state.values[51] += 0.42 * wr; // nostril_press_r
            state.values[58] += 0.45 * w; // upper_lip_shrug
        }
        MicroExpressionKind::FlashContempt => {
            // Classic unilateral lip-corner pull (+X = character left).
            if left_dominant {
                state.values[16] += 0.72 * w;
                state.values[18] += 0.48 * w;
                state.values[42] += 0.36 * w;
                state.values[61] += 0.28 * w;
            } else {
                state.values[17] += 0.72 * w;
                state.values[19] += 0.48 * w;
                state.values[43] += 0.36 * w;
                state.values[61] -= 0.28 * w;
            }
        }
        MicroExpressionKind::BrowPunctuation => {
            state.values[0] += 0.55 * wl; // frontalis_inner_l
            state.values[1] += 0.55 * wr; // frontalis_inner_r
            state.values[2] += 0.48 * wl; // frontalis_outer_l
            state.values[3] += 0.48 * wr; // frontalis_outer_r
            state.values[8] += 0.14 * wl; // orbicularis_oculi_l
            state.values[9] += 0.14 * wr; // orbicularis_oculi_r
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct VisemeSlot {
    pose: FaceMuscleState,
    weight: f32,
}

fn viseme_neutral() -> FaceMuscleState {
    FaceMuscleState::neutral()
}

fn viseme_bilabial() -> FaceMuscleState {
    let mut s = FaceMuscleState::neutral();
    s.values[44] = 0.95; // lips_together_l
    s.values[45] = 0.95; // lips_together_r
    s.values[40] = 0.52; // lip_press_l
    s.values[41] = 0.52; // lip_press_r
    s.values[26] = 0.24; // orbicularis_oris_l
    s.values[27] = 0.24; // orbicularis_oris_r
    s
}

fn viseme_labiodental() -> FaceMuscleState {
    let mut s = FaceMuscleState::neutral();
    s.values[38] = 0.72; // roll_lower_lip_l
    s.values[39] = 0.72; // roll_lower_lip_r
    s.values[42] = 0.40; // lip_tighten_l
    s.values[43] = 0.40; // lip_tighten_r
    s.values[14] = 0.28; // levator_labii_l
    s.values[15] = 0.28; // levator_labii_r
    s.values[57] = 0.10; // jaw_open
    s
}

fn viseme_open_ah() -> FaceMuscleState {
    let mut s = FaceMuscleState::neutral();
    s.values[57] = 0.76; // jaw_open
    s.values[22] = 0.38; // depressor_labii_l
    s.values[23] = 0.38; // depressor_labii_r
    s.values[14] = 0.24; // levator_labii_l
    s.values[15] = 0.24; // levator_labii_r
    s.values[24] = 0.20; // risorius_l
    s.values[25] = 0.20; // risorius_r
    s
}

fn viseme_spread_ee() -> FaceMuscleState {
    let mut s = FaceMuscleState::neutral();
    s.values[24] = 0.58; // risorius_l
    s.values[25] = 0.58; // risorius_r
    s.values[16] = 0.26; // zygomaticus_major_l
    s.values[17] = 0.26; // zygomaticus_major_r
    s.values[22] = 0.22; // depressor_labii_l
    s.values[23] = 0.22; // depressor_labii_r
    s.values[57] = 0.24; // jaw_open
    s
}

fn viseme_mid_eh() -> FaceMuscleState {
    let mut s = FaceMuscleState::neutral();
    s.values[24] = 0.40; // risorius_l
    s.values[25] = 0.40; // risorius_r
    s.values[22] = 0.24; // depressor_labii_l
    s.values[23] = 0.24; // depressor_labii_r
    s.values[57] = 0.38; // jaw_open
    s
}

fn viseme_rounded_oo() -> FaceMuscleState {
    let mut s = FaceMuscleState::neutral();
    s.values[26] = 0.68; // orbicularis_oris_l
    s.values[27] = 0.68; // orbicularis_oris_r
    s.values[34] = 0.88; // funnel_l
    s.values[35] = 0.88; // funnel_r
    s.values[57] = 0.24; // jaw_open
    s.values[60] = 0.16; // jaw_forward
    s
}

fn viseme_sibilant() -> FaceMuscleState {
    let mut s = FaceMuscleState::neutral();
    s.values[42] = 0.48; // lip_tighten_l
    s.values[43] = 0.48; // lip_tighten_r
    s.values[24] = 0.34; // risorius_l
    s.values[25] = 0.34; // risorius_r
    s.values[22] = 0.16; // depressor_labii_l
    s.values[23] = 0.16; // depressor_labii_r
    s.values[57] = 0.09; // jaw_open
    s
}

fn viseme_postalveolar() -> FaceMuscleState {
    let mut s = FaceMuscleState::neutral();
    s.values[34] = 0.62; // funnel_l
    s.values[35] = 0.62; // funnel_r
    s.values[26] = 0.36; // orbicularis_oris_l
    s.values[27] = 0.36; // orbicularis_oris_r
    s.values[42] = 0.28; // lip_tighten_l
    s.values[43] = 0.28; // lip_tighten_r
    s.values[57] = 0.14; // jaw_open
    s
}

fn viseme_alveolar() -> FaceMuscleState {
    let mut s = FaceMuscleState::neutral();
    s.values[57] = 0.22; // jaw_open
    s.values[64] = 0.35; // tongue_up
    s.values[42] = 0.14; // lip_tighten_l
    s.values[43] = 0.14; // lip_tighten_r
    s
}

fn viseme_dental_th() -> FaceMuscleState {
    let mut s = FaceMuscleState::neutral();
    s.values[57] = 0.20; // jaw_open
    s.values[62] = 0.32; // tongue_out
    s.values[64] = 0.24; // tongue_up
    s
}

fn viseme_velar() -> FaceMuscleState {
    let mut s = FaceMuscleState::neutral();
    s.values[57] = 0.30; // jaw_open
    s.values[22] = 0.16; // depressor_labii_l
    s.values[23] = 0.16; // depressor_labii_r
    s
}

fn tokenize_text_to_visemes(text: &str) -> Vec<VisemeSlot> {
    let chars: Vec<char> = text.chars().map(|c| c.to_ascii_lowercase()).collect();
    let mut slots = Vec::with_capacity(chars.len());
    let mut i = 0;

    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();

        if let Some(n) = next {
            let digraph = match (c, n) {
                ('s', 'h') | ('c', 'h') => Some((viseme_postalveolar(), 1.15)),
                ('t', 'h') => Some((viseme_dental_th(), 1.05)),
                ('p', 'h') => Some((viseme_labiodental(), 1.0)),
                ('o', 'o') | ('o', 'u') => Some((viseme_rounded_oo(), 1.45)),
                ('e', 'e') | ('e', 'a') => Some((viseme_spread_ee(), 1.40)),
                ('n', 'g') => Some((viseme_velar(), 1.05)),
                _ => None,
            };
            if let Some((pose, weight)) = digraph {
                slots.push(VisemeSlot { pose, weight });
                i += 2;
                continue;
            }
        }

        let slot = match c {
            'b' | 'm' | 'p' => Some((viseme_bilabial(), 1.05)),
            'f' | 'v' => Some((viseme_labiodental(), 0.95)),
            'a' => Some((viseme_open_ah(), 1.35)),
            'e' => Some((viseme_mid_eh(), 1.20)),
            'i' | 'y' => Some((viseme_spread_ee(), 1.15)),
            'o' | 'u' | 'w' => Some((viseme_rounded_oo(), 1.25)),
            's' | 'z' | 'c' | 'x' => Some((viseme_sibilant(), 0.95)),
            'j' => Some((viseme_postalveolar(), 1.0)),
            't' | 'd' | 'n' | 'l' | 'r' => Some((viseme_alveolar(), 0.85)),
            'k' | 'g' | 'h' | 'q' => Some((viseme_velar(), 0.85)),
            ' ' | '\t' | '\n' | '\r' => Some((viseme_neutral(), 0.55)),
            ',' | ';' | ':' => Some((viseme_neutral(), 1.50)),
            '.' | '!' | '?' => Some((viseme_neutral(), 2.40)),
            _ => None,
        };
        if let Some((pose, weight)) = slot {
            slots.push(VisemeSlot { pose, weight });
        }
        i += 1;
    }

    slots
}

/// Co-articulated speech viseme engine producing smooth 65-channel [`FaceMuscleState`] timelines.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpeechVisemeDriver;

impl SpeechVisemeDriver {
    /// Generates a co-articulated speech viseme timeline from `text`.
    ///
    /// Maps characters and common English digraphs (`b/m/p`, `f/v/ph`, `a/e/i/o/u/oo/ee`,
    /// `s/z/sh/ch`, `t/d/n/l/th`, punctuation pauses) and applies an `80 ms`
    /// lookahead smoothing kernel so lips anticipate upcoming articulations smoothly.
    #[must_use]
    pub fn from_text(text: &str, duration_s: f32, fps: f32) -> Vec<FaceMuscleState> {
        if !duration_s.is_finite() || duration_s <= 0.0 || !fps.is_finite() || fps <= 0.0 {
            return Vec::new();
        }
        let frame_count = (duration_s * fps).round().clamp(1.0, 100_000.0) as usize;
        let slots = tokenize_text_to_visemes(text);
        if slots.is_empty() {
            return vec![FaceMuscleState::neutral(); frame_count];
        }

        let total_weight: f32 = slots.iter().map(|s| s.weight).sum();
        if !total_weight.is_finite() || total_weight <= 0.0 {
            return vec![FaceMuscleState::neutral(); frame_count];
        }

        // Build cumulative slot end times across `duration_s`.
        let mut slot_ends = Vec::with_capacity(slots.len());
        let mut acc = 0.0f32;
        for s in &slots {
            acc += (s.weight / total_weight) * duration_s;
            slot_ends.push(acc);
        }
        if let Some(last) = slot_ends.last_mut() {
            *last = duration_s;
        }

        // Sample raw viseme target pose at each frame.
        let mut raw = Vec::with_capacity(frame_count);
        let mut slot_idx = 0usize;
        for f in 0..frame_count {
            let t = (f as f32 + 0.5) / fps;
            while slot_idx + 1 < slot_ends.len() && t > slot_ends[slot_idx] {
                slot_idx += 1;
            }
            raw.push(slots[slot_idx].pose);
        }

        // Apply 80 ms Hann co-articulation lookahead kernel followed by a
        // 50 ms muscular inertia settle for C1-smooth lip/jaw transitions.
        let back_frames = (COARTIC_LOOKBEHIND_S * fps).ceil() as isize;
        let fwd_frames = (COARTIC_LOOKAHEAD_S * fps).ceil() as isize;
        let center_shift = 0.5 * (COARTIC_LOOKAHEAD_S - COARTIC_LOOKBEHIND_S);
        let half_span = (0.5 * (COARTIC_LOOKAHEAD_S + COARTIC_LOOKBEHIND_S)).max(1e-4);

        let mut lookahead = Vec::with_capacity(frame_count);
        for f in 0..frame_count {
            let mut sum = [0.0f32; FACE_MUSCLE_CHANNELS];
            let mut wsum = 0.0f32;
            let lo = (f as isize - back_frames).max(0) as usize;
            let hi = (f as isize + fwd_frames).min(frame_count as isize - 1) as usize;
            for k in lo..=hi {
                let dt = (k as f32 - f as f32) / fps;
                let u = (dt - center_shift) / half_span;
                if u.abs() >= 1.0 {
                    continue;
                }
                let w = 0.5 * (1.0 + (PI * u).cos());
                wsum += w;
                let src = &raw[k].values;
                for c in 0..FACE_MUSCLE_CHANNELS {
                    sum[c] += src[c] * w;
                }
            }
            let inv_w = if wsum > 1e-6 { 1.0 / wsum } else { 0.0 };
            let mut st = FaceMuscleState::neutral();
            for c in 0..FACE_MUSCLE_CHANNELS {
                st.values[c] = sum[c] * inv_w;
            }
            st.sanitized();
            lookahead.push(st);
        }

        let alpha = (1.0 - (-1.0 / (fps * COARTIC_SETTLE_TAU_S).max(1e-4)).exp()).clamp(0.0, 1.0);
        let mut smoothed = Vec::with_capacity(frame_count);
        let mut cur = lookahead.first().copied().unwrap_or_else(FaceMuscleState::neutral);
        for target in lookahead {
            for c in 0..FACE_MUSCLE_CHANNELS {
                cur.values[c] += (target.values[c] - cur.values[c]) * alpha;
            }
            cur.sanitized();
            smoothed.push(cur);
        }

        smoothed
    }

    /// Generates a smooth 65-channel viseme timeline directly from mono PCM samples.
    ///
    /// Uses per-frame RMS energy, zero-crossing rate (voiced vowels vs unvoiced
    /// sibilants/fricatives), and two-band low-pass/high-pass spectral energy ratios
    /// (rounded `oo` vs open `ah` vs spread `ee`). Strictly NaN-safe with zero panics
    /// on empty/short slices or `sample_rate == 0`.
    #[must_use]
    pub fn from_pcm_frames(samples: &[f32], sample_rate: u32, fps: f32) -> Vec<FaceMuscleState> {
        if samples.is_empty() || sample_rate == 0 || !fps.is_finite() || fps <= 0.0 {
            return Vec::new();
        }
        let sr = sample_rate as f32;
        let hop = (sr / fps).max(1.0);
        let frame_count = ((samples.len() as f32 / hop).ceil() as usize).clamp(1, 200_000);
        let win = ((sr * 0.040).max(hop) as usize)
            .clamp(1, samples.len())
            .min(sample_rate as usize);

        let alpha_low = (2.0 * PI * 500.0 / sr).clamp(0.005, 0.99);
        let alpha_mid = (2.0 * PI * 1500.0 / sr).clamp(0.01, 0.995);

        let pose_ah = viseme_open_ah();
        let pose_oo = viseme_rounded_oo();
        let pose_ee = viseme_spread_ee();
        let pose_sib = viseme_sibilant();

        let mut raw = Vec::with_capacity(frame_count);
        for f in 0..frame_count {
            let start = ((f as f32 * hop).round() as usize).min(samples.len() - 1);
            let end = start.saturating_add(win).min(samples.len());
            let slice = &samples[start..end];
            if slice.is_empty() {
                raw.push(FaceMuscleState::neutral());
                continue;
            }

            let mut sum_sq = 0.0f32;
            let mut crossings = 0usize;
            let mut prev = clean_bipolar(slice[0]);
            let mut lp_low = 0.0f32;
            let mut lp_mid = 0.0f32;
            let mut e_low = 0.0f32;
            let mut e_mid = 0.0f32;
            let mut e_high = 0.0f32;

            for &raw_s in slice {
                let x = clean_bipolar(raw_s);
                sum_sq += x * x;
                if (x >= 0.0 && prev < 0.0) || (x < 0.0 && prev >= 0.0) {
                    crossings += 1;
                }
                prev = x;

                lp_low += alpha_low * (x - lp_low);
                lp_mid += alpha_mid * (x - lp_mid);
                let mid = lp_mid - lp_low;
                let high = x - lp_mid;

                e_low += lp_low * lp_low;
                e_mid += mid * mid;
                e_high += high * high;
            }

            let n = slice.len() as f32;
            let rms = (sum_sq / n).sqrt();
            let energy = ((rms - 0.015) / 0.25).clamp(0.0, 1.0);
            if energy <= 1e-4 {
                raw.push(FaceMuscleState::neutral());
                continue;
            }

            let zcr = if slice.len() > 1 {
                crossings as f32 / (slice.len() - 1) as f32
            } else {
                0.0
            };
            let zcr_hz = zcr * sr * 0.5;

            let e_total = e_low + e_mid + e_high + 1e-12;
            let f_low = e_low / e_total;
            let f_mid = e_mid / e_total;
            let f_high = e_high / e_total;

            // High ZCR + high-band dominance indicates unvoiced sibilant/fricative.
            let sib_from_zcr = smoothstep(1800.0, 3400.0, zcr_hz);
            let sib_from_spec = smoothstep(0.35, 0.70, f_high);
            let sib_w = (0.65 * sib_from_zcr + 0.35 * sib_from_spec).clamp(0.0, 1.0);
            let voiced_w = 1.0 - sib_w;

            // Voiced vowel balance: low band -> rounded `oo`, mid band -> open `ah`, upper -> spread `ee`.
            let oo_raw = smoothstep(0.45, 0.85, f_low);
            let ah_raw = smoothstep(0.22, 0.62, f_mid) + (1.0 - oo_raw) * (1.0 - sib_from_spec) * 0.35;
            let ee_raw = smoothstep(0.20, 0.55, f_high) * (1.0 - sib_from_zcr);
            let vowel_sum = (oo_raw + ah_raw + ee_raw).max(1e-4);

            let oo_w = voiced_w * (oo_raw / vowel_sum);
            let ah_w = voiced_w * (ah_raw / vowel_sum);
            let ee_w = voiced_w * (ee_raw / vowel_sum);

            let mut st = FaceMuscleState::neutral();
            for c in 0..FACE_MUSCLE_CHANNELS {
                st.values[c] = energy
                    * (ah_w * pose_ah.values[c]
                        + oo_w * pose_oo.values[c]
                        + ee_w * pose_ee.values[c]
                        + sib_w * pose_sib.values[c]);
            }
            st.sanitized();
            raw.push(st);
        }

        // Light forward-biased temporal smoothing (~25 ms) for clean animation playback.
        let alpha = (1.0 - (-1.0 / (fps * 0.025).max(1.0)).exp()).clamp(0.15, 1.0);
        let mut out = Vec::with_capacity(raw.len());
        let mut cur = FaceMuscleState::neutral();
        for target in raw {
            for c in 0..FACE_MUSCLE_CHANNELS {
                cur.values[c] += (target.values[c] - cur.values[c]) * alpha;
            }
            cur.sanitized();
            out.push(cur);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn micro_life_blinks_gaze_lid_coupling_and_nan_dt() {
        let mut life = FaceMicroLife::new(42);
        let mut saw_blink = false;
        let mut max_blink = 0.0f32;
        let mut max_nostril = 0.0f32;

        // Run 6.5 s at 60 Hz: stochastic blink (2.5–5.5 s interval) must occur.
        for i in 0..390 {
            let phase = (i as f32 / 180.0) % 1.0;
            let mut st = FaceMuscleState::neutral();
            life.apply(1.0 / 60.0, phase, 0.5, [0.0, 0.0], &mut st);
            assert!(st.values.iter().all(|v| v.is_finite()));
            if st.values[10] > 0.5 && st.values[11] > 0.5 {
                saw_blink = true;
            }
            max_blink = max_blink.max(st.values[10]);
            max_nostril = max_nostril.max(st.values[48]);
        }
        assert!(saw_blink, "expected at least one stochastic blink in 6.5 s");
        assert!(max_blink > 0.8);
        assert!(max_nostril > 0.05, "expected breathing nostril flare pulse");

        // Large gaze jump couples with a reflex blink.
        let mut saccade_life = FaceMicroLife::new(99);
        let mut st0 = FaceMuscleState::neutral();
        saccade_life.apply(1.0 / 60.0, 0.0, 0.2, [0.0, 0.0], &mut st0);
        let mut st1 = FaceMuscleState::neutral();
        saccade_life.apply(1.0 / 60.0, 0.0, 0.2, [0.8, 0.0], &mut st1);
        assert!(
            saccade_life.is_blinking(),
            "large gaze saccade should trigger coupled blink"
        );

        // Eyelid-follows-gaze coupling: up lifts levator, down drapes blink.
        let mut gaze_life = FaceMicroLife::new(7);
        let mut up_st = FaceMuscleState::neutral();
        gaze_life.apply(0.016, 0.0, 0.0, [0.0, 0.8], &mut up_st);
        let mut dn_st = FaceMuscleState::neutral();
        gaze_life.apply(0.016, 0.0, 0.0, [0.0, -0.8], &mut dn_st);
        assert!(up_st.values[6] > 0.25 && up_st.values[7] > 0.25);
        assert!(dn_st.values[10] > 0.15 && dn_st.values[11] > 0.15);

        // Micro-expression burst rises then fully decays.
        let mut micro_life = FaceMicroLife::new(123);
        micro_life.trigger_micro(MicroExpressionKind::FlashContempt, 0.9, 0.20);
        let mut peak = 0.0f32;
        for _ in 0..8 {
            let mut st = FaceMuscleState::neutral();
            micro_life.apply(0.02, 0.0, 0.0, [0.0, 0.0], &mut st);
            peak = peak.max(st.values[16].max(st.values[17]));
        }
        assert!(peak > 0.4, "micro-expression burst should peak visibly: {peak}");
        let mut after = FaceMuscleState::neutral();
        micro_life.apply(0.5, 0.0, 0.0, [0.0, 0.0], &mut after);
        assert!(
            after.values[16] < 1e-4 && after.values[17] < 1e-4,
            "micro-expression should decay completely after duration"
        );

        // NaN / Inf / negative dt and inputs stay finite and panic-free.
        let mut wild = FaceMuscleState::neutral();
        wild.values[57] = f32::NAN;
        micro_life.trigger_micro(MicroExpressionKind::FlashSmile, f32::NAN, f32::INFINITY);
        micro_life.apply(f32::NAN, f32::INFINITY, -2.0, [f32::NAN, f32::NEG_INFINITY], &mut wild);
        micro_life.apply(-1.0, f32::NEG_INFINITY, f32::INFINITY, [5.0, -5.0], &mut wild);
        assert!(wild.values.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn micro_life_saccades_and_breathing_sync() {
        let mut life = FaceMicroLife::new(2026);
        let mut min_gx = 1.0f32;
        let mut max_gx = -1.0f32;
        for _ in 0..180 {
            let mut st = FaceMuscleState::neutral();
            life.apply(1.0 / 60.0, 0.0, 0.8, [0.1, 0.0], &mut st);
            min_gx = min_gx.min(st.values[52]);
            max_gx = max_gx.max(st.values[52]);
        }
        assert!(
            (max_gx - min_gx) > 0.01,
            "expected subtle saccadic eye darts around fixation: [{min_gx}, {max_gx}]"
        );

        let mut breath_life = FaceMicroLife::new(55);
        let mut at_zero = FaceMuscleState::neutral();
        breath_life.apply(0.016, 0.0, 0.9, [0.0, 0.0], &mut at_zero);
        let mut at_peak = FaceMuscleState::neutral();
        breath_life.apply(0.016, 0.5, 0.9, [0.0, 0.0], &mut at_peak);
        assert!(at_peak.values[48] > at_zero.values[48] + 0.08);
        assert!(at_peak.values[57] > at_zero.values[57] + 0.02);
    }

    #[test]
    fn speech_viseme_from_text_contrast_and_smoothness() {
        let frames = SpeechVisemeDriver::from_text("mama papa", 1.8, 60.0);
        assert_eq!(frames.len(), 108);
        assert!(frames.iter().all(|f| f.values.iter().all(|v| v.is_finite())));

        let max_lips_together = frames.iter().map(|f| f.values[44]).fold(0.0f32, f32::max);
        let max_jaw_open = frames.iter().map(|f| f.values[57]).fold(0.0f32, f32::max);
        assert!(
            max_lips_together > 0.35,
            "bilabials should close lips: {max_lips_together}"
        );
        assert!(
            max_jaw_open > 0.35,
            "open vowels should open jaw: {max_jaw_open}"
        );

        // Co-articulation guarantees smooth inter-frame steps without popping.
        let max_step = frames
            .windows(2)
            .map(|w| (w[1].values[57] - w[0].values[57]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_step < 0.12, "expected smooth co-articulated jaw step: {max_step}");

        // Edge cases.
        assert!(SpeechVisemeDriver::from_text("hi", 0.0, 60.0).is_empty());
        assert!(SpeechVisemeDriver::from_text("hi", f32::NAN, 60.0).is_empty());
        assert!(SpeechVisemeDriver::from_text("hi", 1.0, 0.0).is_empty());
        let empty_text = SpeechVisemeDriver::from_text("   ", 0.5, 30.0);
        assert_eq!(empty_text.len(), 15);
        assert_eq!(empty_text[0], FaceMuscleState::neutral());
    }

    #[test]
    fn speech_viseme_from_pcm_vowel_vs_sibilant_vs_silence() {
        let sr = 16_000u32;
        let fps = 60.0f32;
        let n = (sr as usize) / 2;

        // 1. Silence -> strictly neutral.
        let silence = vec![0.0f32; n];
        let sil_frames = SpeechVisemeDriver::from_pcm_frames(&silence, sr, fps);
        assert!(!sil_frames.is_empty());
        assert!(sil_frames.iter().all(|f| f.values.iter().all(|&v| v == 0.0)));

        // 2. Voiced open-vowel proxy (~800 Hz sine).
        let vowel: Vec<f32> = (0..n)
            .map(|i| 0.5 * (2.0 * PI * 800.0 * i as f32 / sr as f32).sin())
            .collect();
        let vowel_frames = SpeechVisemeDriver::from_pcm_frames(&vowel, sr, fps);
        let vowel_jaw = vowel_frames.last().unwrap().values[57];
        let vowel_tight = vowel_frames.last().unwrap().values[42];

        // 3. Unvoiced sibilant proxy (~4200 Hz sine).
        let sib: Vec<f32> = (0..n)
            .map(|i| 0.5 * (2.0 * PI * 4200.0 * i as f32 / sr as f32).sin())
            .collect();
        let sib_frames = SpeechVisemeDriver::from_pcm_frames(&sib, sr, fps);
        let sib_jaw = sib_frames.last().unwrap().values[57];
        let sib_tight = sib_frames.last().unwrap().values[42];

        assert!(
            vowel_jaw > sib_jaw + 0.15,
            "voiced vowel should open jaw more than sibilant: vowel={vowel_jaw}, sib={sib_jaw}"
        );
        assert!(
            sib_tight > vowel_tight + 0.15,
            "sibilant should tighten lips more than vowel: sib={sib_tight}, vowel={vowel_tight}"
        );

        // Edge cases: empty, sample_rate == 0, non-finite PCM samples.
        assert!(SpeechVisemeDriver::from_pcm_frames(&[], sr, fps).is_empty());
        assert!(SpeechVisemeDriver::from_pcm_frames(&vowel, 0, fps).is_empty());
        assert!(SpeechVisemeDriver::from_pcm_frames(&vowel, sr, f32::NAN).is_empty());

        let dirty = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.2, -0.2];
        let dirty_frames = SpeechVisemeDriver::from_pcm_frames(&dirty, sr, fps);
        assert!(!dirty_frames.is_empty());
        assert!(dirty_frames.iter().all(|f| f.values.iter().all(|v| v.is_finite())));
    }
}
