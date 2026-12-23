// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Compact character DNA for the procedural anatomy generator.
//!
//! The DNA is a single `#[repr(C)]`, `Pod`, `Zeroable` 64-byte record so it is
//! also the payload of the [`crate::soa::ArrayRole::Dna`] blob array. Every
//! number is an absolute, dimensionless ratio or a metre value; there are no
//! implicit unit conversions. Presets are *sex-neutral morphological starting
//! points* (balanced / slender / robust / athletic / soft) — they deliberately
//! carry no gendered meaning and every field remains directly editable.

use bytemuck::{Pod, Zeroable};

use crate::AnatomyError;

/// Hard limits accepted by [`AnatomyDna::validate`]. Outside these limits the
/// procedural proportions stop being coherent, so generation refuses to run.
pub mod limits {
    pub const STATURE_M: (f32, f32) = (1.40, 2.15);
    pub const LEG_RATIO: (f32, f32) = (0.45, 0.57);
    pub const ARM_SPAN_RATIO: (f32, f32) = (0.88, 1.12);
    pub const SHOULDER_WIDTH_RATIO: (f32, f32) = (0.19, 0.29);
    pub const PELVIS_WIDTH_RATIO: (f32, f32) = (0.14, 0.24);
    pub const MUSCLE_MASS: (f32, f32) = (0.55, 1.80);
    pub const BODY_FAT: (f32, f32) = (0.05, 0.50);
    pub const HEAD_SCALE: (f32, f32) = (0.85, 1.15);
    pub const LIMB_GIRTH: (f32, f32) = (0.80, 1.30);
}

/// Sex-neutral morphological starting points. The preset only seeds the DNA
/// fields; generation always reads the explicit numbers in [`AnatomyDna`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MorphPreset {
    /// Baseline adult proportions (1.75 m, medium build).
    Balanced = 0,
    /// Narrower frame, lower muscle mass and fat.
    Slender = 1,
    /// Wider frame, heavier build and thicker limbs.
    Robust = 2,
    /// Wider shoulders, higher muscle mass, low fat.
    Athletic = 3,
    /// Softer build with higher body fat and thicker limb girth.
    Soft = 4,
}

impl MorphPreset {
    pub const ALL: [MorphPreset; 5] = [
        MorphPreset::Balanced,
        MorphPreset::Slender,
        MorphPreset::Robust,
        MorphPreset::Athletic,
        MorphPreset::Soft,
    ];

    pub fn name(self) -> &'static str {
        match self {
            MorphPreset::Balanced => "balanced",
            MorphPreset::Slender => "slender",
            MorphPreset::Robust => "robust",
            MorphPreset::Athletic => "athletic",
            MorphPreset::Soft => "soft",
        }
    }

    pub fn from_u32(value: u32) -> Option<Self> {
        Self::ALL.iter().copied().find(|p| *p as u32 == value)
    }

    /// Returns a deterministic DNA record seeded by this preset.
    pub fn dna(self) -> AnatomyDna {
        let mut dna = AnatomyDna {
            seed: 0,
            preset: self as u32,
            ..AnatomyDna::zeroed()
        };
        match self {
            MorphPreset::Balanced => {
                dna.stature_m = 1.75;
                dna.leg_ratio = 0.522;
                dna.arm_span_ratio = 1.00;
                dna.shoulder_width_ratio = 0.236;
                dna.pelvis_width_ratio = 0.176;
                dna.muscle_mass = 1.00;
                dna.body_fat = 0.18;
                dna.head_scale = 1.00;
                dna.limb_girth = 1.00;
            }
            MorphPreset::Slender => {
                dna.stature_m = 1.72;
                dna.leg_ratio = 0.532;
                dna.arm_span_ratio = 1.01;
                dna.shoulder_width_ratio = 0.222;
                dna.pelvis_width_ratio = 0.168;
                dna.muscle_mass = 0.82;
                dna.body_fat = 0.12;
                dna.head_scale = 1.00;
                dna.limb_girth = 0.95;
            }
            MorphPreset::Robust => {
                dna.stature_m = 1.78;
                dna.leg_ratio = 0.515;
                dna.arm_span_ratio = 0.99;
                dna.shoulder_width_ratio = 0.255;
                dna.pelvis_width_ratio = 0.190;
                dna.muscle_mass = 1.18;
                dna.body_fat = 0.24;
                dna.head_scale = 1.02;
                dna.limb_girth = 1.08;
            }
            MorphPreset::Athletic => {
                dna.stature_m = 1.80;
                dna.leg_ratio = 0.528;
                dna.arm_span_ratio = 1.02;
                dna.shoulder_width_ratio = 0.252;
                dna.pelvis_width_ratio = 0.176;
                dna.muscle_mass = 1.35;
                dna.body_fat = 0.12;
                dna.head_scale = 1.00;
                dna.limb_girth = 1.03;
            }
            MorphPreset::Soft => {
                dna.stature_m = 1.70;
                dna.leg_ratio = 0.518;
                dna.arm_span_ratio = 0.99;
                dna.shoulder_width_ratio = 0.232;
                dna.pelvis_width_ratio = 0.188;
                dna.muscle_mass = 0.90;
                dna.body_fat = 0.32;
                dna.head_scale = 1.00;
                dna.limb_girth = 1.12;
            }
        }
        dna
    }
}

/// Compact character DNA, exactly 64 bytes.
///
/// Field meanings and default ("balanced") values:
///
/// | field | default | meaning |
/// |---|---|---|
/// | `seed` | 0 | splitmix64 seed for small, symmetric, deterministic proxy variation |
/// | `stature_m` | 1.75 | standing height (m), floor to vertex |
/// | `leg_ratio` | 0.522 | hip joint centre height / stature |
/// | `arm_span_ratio` | 1.00 | fingertip-to-fingertip span / stature |
/// | `shoulder_width_ratio` | 0.236 | biacromial breadth / stature |
/// | `pelvis_width_ratio` | 0.176 | biiliac breadth / stature |
/// | `muscle_mass` | 1.00 | muscle girth / stress multiplier (1 = neutral) |
/// | `body_fat` | 0.18 | dimensionless body-fat fraction (0.05..0.50) |
/// | `head_scale` | 1.00 | cranial scale multiplier |
/// | `limb_girth` | 1.00 | limb skin/tissue radius multiplier |
/// | `preset` | 0 | informational [`MorphPreset`] id (fields are authoritative) |
/// | `flags` | 0 | reserved; must be zero |
/// | `reserved` | 0 | reserved; must be zero |
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct AnatomyDna {
    pub seed: u64,
    pub stature_m: f32,
    pub leg_ratio: f32,
    pub arm_span_ratio: f32,
    pub shoulder_width_ratio: f32,
    pub pelvis_width_ratio: f32,
    pub muscle_mass: f32,
    pub body_fat: f32,
    pub head_scale: f32,
    pub limb_girth: f32,
    pub preset: u32,
    pub flags: u32,
    pub reserved: [u32; 3],
}

const _: () = assert!(core::mem::size_of::<AnatomyDna>() == 64);
const _: () = assert!(core::mem::align_of::<AnatomyDna>() == 8);

impl Default for AnatomyDna {
    /// The `Balanced` preset: a 1.75 m, 1.00 muscle-mass, 18 % fat neutral adult.
    fn default() -> Self {
        MorphPreset::Balanced.dna()
    }
}

impl AnatomyDna {
    /// DNA for one of the five sex-neutral starting presets.
    pub fn from_preset(preset: MorphPreset) -> Self {
        preset.dna()
    }

    /// Change the deterministic seed and return the record (builder style).
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Canonical little-endian bytes of this record (same layout on every
    /// target because all fields are fixed-width `u32`/`f32`/`u64` and the
    /// struct has no implicit padding).
    pub fn canonical_bytes(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        out.copy_from_slice(bytemuck::bytes_of(self));
        out
    }

    /// FNV-1a 32-bit digest over [`Self::canonical_bytes`]. Stored in the blob
    /// header so consumers can detect a DNA/asset mismatch cheaply.
    pub fn fingerprint(&self) -> u32 {
        let mut hash = 2_166_136_261u32;
        for byte in self.canonical_bytes() {
            hash ^= u32::from(byte);
            hash = hash.wrapping_mul(16_777_619);
        }
        hash
    }

    /// Validates finiteness, ranges, reserved fields and the preset id.
    pub fn validate(&self) -> Result<(), AnatomyError> {
        fn range(
            field: &'static str,
            value: f32,
            (min, max): (f32, f32),
        ) -> Result<(), AnatomyError> {
            if !value.is_finite() {
                return Err(AnatomyError::DnaInvalid {
                    field,
                    reason: "not finite",
                });
            }
            if value < min || value > max {
                return Err(AnatomyError::DnaOutOfRange {
                    field,
                    value,
                    min,
                    max,
                });
            }
            Ok(())
        }

        range("stature_m", self.stature_m, limits::STATURE_M)?;
        range("leg_ratio", self.leg_ratio, limits::LEG_RATIO)?;
        range("arm_span_ratio", self.arm_span_ratio, limits::ARM_SPAN_RATIO)?;
        range(
            "shoulder_width_ratio",
            self.shoulder_width_ratio,
            limits::SHOULDER_WIDTH_RATIO,
        )?;
        range(
            "pelvis_width_ratio",
            self.pelvis_width_ratio,
            limits::PELVIS_WIDTH_RATIO,
        )?;
        range("muscle_mass", self.muscle_mass, limits::MUSCLE_MASS)?;
        range("body_fat", self.body_fat, limits::BODY_FAT)?;
        range("head_scale", self.head_scale, limits::HEAD_SCALE)?;
        range("limb_girth", self.limb_girth, limits::LIMB_GIRTH)?;
        if self.preset > 4 {
            return Err(AnatomyError::DnaInvalid {
                field: "preset",
                reason: "not a MorphPreset id in 0..=4",
            });
        }
        if self.flags != 0 {
            return Err(AnatomyError::DnaInvalid {
                field: "flags",
                reason: "reserved; must be zero",
            });
        }
        if self.reserved != [0u32; 3] {
            return Err(AnatomyError::DnaInvalid {
                field: "reserved",
                reason: "reserved; must be zero",
            });
        }
        Ok(())
    }

    /// Small deterministic scalar in `[-1, 1]` derived from the seed and an
    /// integer key. Used only for small, bilateral-symmetric proxy variation.
    pub(crate) fn jitter(&self, key: u32) -> f32 {
        let mut z = self.seed
            .wrapping_add(0x9e37_79b9_7f4a_7c15u64.wrapping_mul(u64::from(key) + 1));
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let unit = ((z >> 40) as u32) as f32 / ((1u32 << 24) - 1) as f32;
        unit * 2.0 - 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dna_is_64_bytes_without_padding() {
        assert_eq!(core::mem::size_of::<AnatomyDna>(), 64);
        assert_eq!(core::mem::align_of::<AnatomyDna>(), 8);
    }

    #[test]
    fn default_is_balanced_preset_and_validates() {
        let dna = AnatomyDna::default();
        assert_eq!(dna.preset, MorphPreset::Balanced as u32);
        assert_eq!(dna.stature_m, 1.75);
        dna.validate().unwrap();
        for preset in MorphPreset::ALL {
            preset.dna().validate().unwrap();
        }
    }

    #[test]
    fn dna_validation_rejects_out_of_range_and_reserved() {
        let mut dna = AnatomyDna::default();
        dna.body_fat = f32::NAN;
        assert!(dna.validate().is_err());
        dna.body_fat = 0.9;
        assert!(matches!(
            dna.validate(),
            Err(AnatomyError::DnaOutOfRange { field: "body_fat", .. })
        ));
        let mut dna = AnatomyDna::default();
        dna.flags = 1;
        assert!(dna.validate().is_err());
        dna.flags = 0;
        dna.preset = 99;
        assert!(dna.validate().is_err());
    }

    #[test]
    fn seed_changes_jitter_but_is_deterministic() {
        let a = AnatomyDna::default().with_seed(7);
        let b = AnatomyDna::default().with_seed(7);
        let c = AnatomyDna::default().with_seed(8);
        assert_eq!(a.jitter(42), b.jitter(42));
        assert_ne!(a.jitter(42), c.jitter(42));
        for key in 0..64 {
            let j = a.jitter(key);
            assert!(j.is_finite() && (-1.0..=1.0).contains(&j));
        }
    }

    #[test]
    fn fingerprint_is_stable_and_field_sensitive() {
        let a = AnatomyDna::default();
        assert_eq!(a.fingerprint(), AnatomyDna::default().fingerprint());
        let b = AnatomyDna::default().with_seed(1);
        assert_ne!(a.fingerprint(), b.fingerprint());
    }
}
