// SPDX-License-Identifier: GPL-3.0-only

//! Living human physiology wrapper coupling `foreplay-skin` (17 regions) and
//! optional `foreplay-physiology` pelvic tissue drive into `genny-v5`.

#![forbid(unsafe_code)]

use foreplay_physiology::plugin::PelvicTissueDrive;
use foreplay_skin::vitals::DRIP_G_M2;
use foreplay_skin::{Drive, Physique, REGIONS, SkinRegion, Surroundings, Vitals};
use crate::{GrownHuman, SkinChartRegion};

const REST_VO2: f32 = 3.5;
const MAX_SUBSTEP_S: f32 = 0.25;

#[inline]
fn clean_range(value: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.clamp(lo, hi)
    } else {
        0.0
    }
}

#[inline]
fn clean_nonneg(value: f32) -> f32 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_drive(drive: &Drive) -> Drive {
    Drive {
        oxygen: clean_nonneg(drive.oxygen),
        airflow_ms: clean_nonneg(drive.airflow_ms),
        fear: clean_range(drive.fear, 0.0, 1.0),
        embarrassment: clean_range(drive.embarrassment, 0.0, 1.0),
    }
}

#[inline]
fn ease(x: &mut f32, target: f32, dt: f32, up_s: f32, down_s: f32) {
    let tau = if target > *x { up_s } else { down_s };
    *x += (target - *x) * (1.0 - (-dt / tau).exp());
}

/// 16-float facial expression & physiological context drive.
///
/// Field ordering matches the frozen `FaceContext` array contract exactly:
/// `[valence, arousal, dominance, social_smile, effort, pain, surprise, disgust,
///   heart_norm, breath_phase, fatigue, fear, gaze_x, gaze_y, speech_energy, speech_open]`.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct LivingFaceDrive {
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

impl LivingFaceDrive {
    /// Packs the drive into the frozen 16-element `FaceContext` float array order.
    #[must_use]
    pub fn to_array(&self) -> [f32; 16] {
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
}

/// Live 17-region `foreplay-skin` physiology state with optional pelvic coupling.
#[derive(Clone, Debug)]
pub struct LivingHuman {
    pub vitals: Vitals,
    pub physique: Physique,
    pub surroundings: Surroundings,
    pub drive: Drive,
    pelvic_drive: PelvicTissueDrive,
    breath_phase: f32,
    fatigue: f32,
    fear: f32,
    last_face_drive: LivingFaceDrive,
}

impl LivingHuman {
    /// Creates a rested living human in the given `surroundings`.
    #[must_use]
    pub fn new(physique: Physique, surroundings: Surroundings) -> Self {
        let vitals = Vitals::new(physique);
        let heart_norm = clean_range((vitals.heart_bpm - 60.0) / 130.0, 0.0, 1.0);
        let last_face_drive = LivingFaceDrive {
            heart_norm,
            ..LivingFaceDrive::default()
        };
        Self {
            vitals,
            physique,
            surroundings,
            drive: Drive::REST,
            pelvic_drive: PelvicTissueDrive::default(),
            breath_phase: 0.0,
            fatigue: 0.0,
            fear: 0.0,
            last_face_drive,
        }
    }

    /// Advances 17-region vitals, panting breath phase, fatigue, fear, and returns
    /// the updated [`LivingFaceDrive`].
    ///
    /// - `emotion`: `[valence, arousal, dominance, social_smile, effort_bias, pain, surprise, disgust]`
    /// - `gaze`: `[gaze_x, gaze_y]`
    /// - `speech`: `[energy, open]`
    ///
    /// Non-finite or non-positive `dt` values safely leave vitals unchanged without panicking.
    pub fn step(
        &mut self,
        dt: f32,
        drive: &Drive,
        emotion: [f32; 8],
        gaze: [f32; 2],
        speech: [f32; 2],
    ) -> LivingFaceDrive {
        let clean_drive = sanitize_drive(drive);
        self.drive = clean_drive;

        const MAX_SUBSTEPS: u32 = 10_000;
        let vo2_max = self.physique.vo2_max().max(REST_VO2 + 1.0);
        if dt.is_finite() && dt > 0.0 {
            let dt_clamped = dt.min(MAX_SUBSTEPS as f32 * MAX_SUBSTEP_S);
            let steps = ((dt_clamped / MAX_SUBSTEP_S).ceil().max(1.0) as u32).min(MAX_SUBSTEPS);
            let h = dt_clamped / steps as f32;
            for _ in 0..steps {
                self.vitals.step(h, &clean_drive, &self.surroundings);
                let bpm = clean_range(self.vitals.breaths_per_min(), 8.0, 62.0);
                self.breath_phase = (self.breath_phase + h * bpm / 60.0).rem_euclid(1.0);
                ease(&mut self.fear, clean_drive.fear, h, 0.6, 12.0);
                let phys_effort = clean_range((self.vitals.vo2 - REST_VO2) / (vo2_max - REST_VO2), 0.0, 1.0);
                let debt_norm = clean_range(self.vitals.debt / 45.0, 0.0, 1.0);
                let fatigue_target = (0.65 * debt_norm + 0.35 * phys_effort).clamp(0.0, 1.0);
                ease(&mut self.fatigue, fatigue_target, h, 35.0, 120.0);
            }
        }

        let heart_norm = clean_range((self.vitals.heart_bpm - 60.0) / 130.0, 0.0, 1.0);
        let phys_effort = clean_range((self.vitals.vo2 - REST_VO2) / (vo2_max - REST_VO2), 0.0, 1.0);
        let effort_bias = clean_range(emotion[4], 0.0, 1.0);

        let face = LivingFaceDrive {
            valence: clean_range(emotion[0], -1.0, 1.0),
            arousal: clean_range(emotion[1], 0.0, 1.0),
            dominance: clean_range(emotion[2], -1.0, 1.0),
            social_smile: clean_range(emotion[3], 0.0, 1.0),
            effort: clean_range(phys_effort + effort_bias, 0.0, 1.0),
            pain: clean_range(emotion[5], 0.0, 1.0),
            surprise: clean_range(emotion[6], 0.0, 1.0),
            disgust: clean_range(emotion[7], 0.0, 1.0),
            heart_norm,
            breath_phase: clean_range(self.breath_phase, 0.0, 1.0),
            fatigue: clean_range(self.fatigue, 0.0, 1.0),
            fear: clean_range(self.fear, 0.0, 1.0),
            gaze_x: clean_range(gaze[0], -1.0, 1.0),
            gaze_y: clean_range(gaze[1], -1.0, 1.0),
            speech_energy: clean_range(speech[0], 0.0, 1.0),
            speech_open: clean_range(speech[1], 0.0, 1.0),
        };
        self.last_face_drive = face;
        face
    }

    /// Applies live 17-region `vitals.skin.flush` and sweat `vitals.skin.water`
    /// onto `human.skin_masks` without allocating.
    ///
    /// Intended to be applied against baseline (rest) skin masks; all output
    /// channels remain finite and clamped to `[0.0, 1.0]` (with roughness in
    /// `[0.12, 0.95]`).
    pub fn modulate_skin_masks(&self, human: &mut GrownHuman) {
        let mut flush_lut = [0.0f32; REGIONS];
        let mut sweat_lut = [0.0f32; REGIONS];
        for r in SkinRegion::ALL {
            let idx = r as usize;
            flush_lut[idx] = clean_range(self.vitals.skin.flush[r], -1.0, 1.0);
            sweat_lut[idx] = clean_range(self.vitals.skin.water[r] / DRIP_G_M2, 0.0, 1.0);
        }
        let pd = self.pelvic_drive.sanitized();

        for m in &mut human.skin_masks {
            let ri = m.living_region as usize;
            let mut flush_d = flush_lut[ri];
            let mut sweat_n = sweat_lut[ri];

            match m.chart {
                SkinChartRegion::Nails => {
                    flush_d *= 0.15;
                    sweat_n *= 0.15;
                }
                SkinChartRegion::PelvicMucosa => {
                    flush_d = (flush_d + 0.35 * pd.perfusion.max(pd.color_shift)).clamp(-1.0, 1.0);
                    sweat_n = sweat_n.max(0.55 * pd.moisture).clamp(0.0, 1.0);
                }
                _ => {}
            }

            let base_flush = clean_range(m.flush, 0.0, 1.0);
            m.flush = if flush_d >= 0.0 {
                (base_flush + (1.0 - base_flush) * flush_d * 0.72).clamp(0.0, 1.0)
            } else {
                (base_flush * (1.0 + flush_d * 0.65)).clamp(0.0, 1.0)
            };

            let base_moisture = clean_range(m.moisture, 0.0, 1.0);
            m.moisture = (base_moisture + (1.0 - base_moisture) * sweat_n * 0.85).clamp(0.0, 1.0);

            let base_rough = if m.roughness.is_finite() {
                m.roughness.clamp(0.12, 0.95)
            } else {
                0.54
            };
            m.roughness = (base_rough * (1.0 - 0.58 * sweat_n)).clamp(0.12, 0.95);
        }
    }

    /// Current heart rate in beats per minute.
    #[must_use]
    pub fn heart_bpm(&self) -> f32 {
        self.vitals.heart_bpm
    }

    /// Area-weighted mean sweat water film across all 17 regions (`g/m^2`).
    #[must_use]
    pub fn mean_sweat_g_m2(&self) -> f32 {
        self.vitals.skin.water.mean()
    }

    /// Current facial skin flush (`-1.0` drained pale .. `1.0` deep flush).
    #[must_use]
    pub fn face_flush(&self) -> f32 {
        self.vitals.skin.flush[SkinRegion::Face]
    }

    /// Most recently computed 16-float facial expression & physiology drive.
    #[must_use]
    pub fn face_drive(&self) -> LivingFaceDrive {
        self.last_face_drive
    }

    /// Current optional pelvic tissue drive bundle (defaults to resting neutral).
    #[must_use]
    pub fn pelvic_drive(&self) -> PelvicTissueDrive {
        self.pelvic_drive
    }

    /// Sets the optional pelvic tissue drive bundle, sanitized to safe finite bounds.
    pub fn set_pelvic_drive(&mut self, drive: PelvicTissueDrive) {
        self.pelvic_drive = drive.sanitized();
    }
}
