// SPDX-License-Identifier: GPL-3.0-only

//! Neutral pure-math archetype basis (`FPB5`) conformed onto the CC0 all-quad
//! [`BaseCage`] (`genny_v5_base.fpv5`).
//!
//! Stores ONLY compact quantized `i16` (`0.1 mm`) rest-pose vertex deltas
//! relative to our CC0 base cage — zero proprietary `.fpm`/`.blend`/`.obj`
//! files, textures, or trademarks.

use std::path::Path;
use std::sync::OnceLock;

use bevy_math::{Vec3, vec3};
use foreplay_physiology::plugin::PelvicTissueDrive;

use crate::cage::{BaseCage, BuildOptions, GrownHuman, PelvicAnatomyKind};

pub static BASIS_FPB5: &[u8] = include_bytes!("../data/genny_v5_basis.fpb5");

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Archetype {
    SlimAthleticFemale,
    CurvyFemale,
    HourglassFemale,
    MuscularMale,
    LeanMale,
}

impl Archetype {
    pub const ALL: [Self; 5] = [
        Self::SlimAthleticFemale,
        Self::CurvyFemale,
        Self::HourglassFemale,
        Self::MuscularMale,
        Self::LeanMale,
    ];

    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SlimAthleticFemale => "slim_athletic_female",
            Self::CurvyFemale => "curvy_female",
            Self::HourglassFemale => "hourglass_female",
            Self::MuscularMale => "muscular_male",
            Self::LeanMale => "lean_male",
        }
    }

    #[must_use]
    pub const fn default_pelvic_kind(self) -> PelvicAnatomyKind {
        match self {
            Self::SlimAthleticFemale | Self::CurvyFemale | Self::HourglassFemale => {
                PelvicAnatomyKind::Female
            }
            Self::MuscularMale | Self::LeanMale => PelvicAnatomyKind::Male,
        }
    }
}

/// One conformed archetype record inside `FPB5`.
#[derive(Clone, Debug)]
pub struct ArchetypeBasisEntry {
    pub scale: f32,
    pub skin_rgb: [f32; 3],
    pub pelvic_kind: PelvicAnatomyKind,
    pub deltas: Vec<Vec3>,
}

/// Complete loaded `FPB5` morph basis.
#[derive(Clone, Debug)]
pub struct GennyV5Basis {
    pub nv: usize,
    pub entries: Vec<ArchetypeBasisEntry>,
}

impl GennyV5Basis {
    pub fn write_fpb5(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let mut buf = Vec::with_capacity(12 + self.entries.len() * (20 + self.nv * 6));
        buf.extend_from_slice(b"FPB5");
        buf.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(self.nv as u32).to_le_bytes());
        for e in &self.entries {
            buf.extend_from_slice(&e.scale.to_le_bytes());
            for c in e.skin_rgb {
                buf.extend_from_slice(&c.to_le_bytes());
            }
            let pk: u32 = match e.pelvic_kind {
                PelvicAnatomyKind::Neutral => 0,
                PelvicAnatomyKind::Female => 1,
                PelvicAnatomyKind::Male => 2,
            };
            buf.extend_from_slice(&pk.to_le_bytes());
            for d in &e.deltas {
                for comp in [d.x, d.y, d.z] {
                    let q = (comp * 10000.0).round().clamp(-32767.0, 32767.0) as i16;
                    buf.extend_from_slice(&q.to_le_bytes());
                }
            }
        }
        std::fs::write(path.as_ref(), &buf)
            .map_err(|e| format!("failed to write {}: {e}", path.as_ref().display()))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 12 || &bytes[0..4] != b"FPB5" {
            return Err("invalid FPB5 magic".to_string());
        }
        let count = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let nv = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let mut o = 12usize;
        let mut entries = Vec::with_capacity(count);
        for _ in 0..count {
            if o + 20 + nv * 6 > bytes.len() {
                return Err("truncated FPB5 payload".to_string());
            }
            let scale = f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
            let skin_rgb = [
                f32::from_le_bytes(bytes[o + 4..o + 8].try_into().unwrap()),
                f32::from_le_bytes(bytes[o + 8..o + 12].try_into().unwrap()),
                f32::from_le_bytes(bytes[o + 12..o + 16].try_into().unwrap()),
            ];
            let pk = match u32::from_le_bytes(bytes[o + 16..o + 20].try_into().unwrap()) {
                1 => PelvicAnatomyKind::Female,
                2 => PelvicAnatomyKind::Male,
                _ => PelvicAnatomyKind::Neutral,
            };
            o += 20;
            let mut deltas = Vec::with_capacity(nv);
            for _ in 0..nv {
                let x = i16::from_le_bytes(bytes[o..o + 2].try_into().unwrap()) as f32 * 0.0001;
                let y = i16::from_le_bytes(bytes[o + 2..o + 4].try_into().unwrap()) as f32 * 0.0001;
                let z = i16::from_le_bytes(bytes[o + 4..o + 6].try_into().unwrap()) as f32 * 0.0001;
                o += 6;
                deltas.push(vec3(x, y, z));
            }
            entries.push(ArchetypeBasisEntry {
                scale,
                skin_rgb,
                pelvic_kind: pk,
                deltas,
            });
        }
        Ok(Self { nv, entries })
    }

    /// Returns a cached `'static` reference to the embedded `FPB5` morph basis.
    #[must_use]
    pub fn builtin_ref() -> &'static Self {
        static CACHE: OnceLock<GennyV5Basis> = OnceLock::new();
        CACHE.get_or_init(|| {
            Self::from_bytes(BASIS_FPB5).expect("embedded genny_v5_basis.fpb5 must be valid")
        })
    }

    #[must_use]
    pub fn builtin() -> Self {
        Self::builtin_ref().clone()
    }

    /// Builds a watertight, Catmull-Clark subdivided [`GrownHuman`] for `archetype`.
    #[must_use]
    pub fn build_archetype(
        &self,
        cage: &BaseCage,
        archetype: Archetype,
        include_pelvic_anatomy: bool,
        drive: &PelvicTissueDrive,
        opts: &BuildOptions,
    ) -> GrownHuman {
        self.build_blend(cage, &[(archetype, 1.0)], include_pelvic_anatomy, drive, opts)
    }

    /// Smoothly blends any combination of the 5 archetypes in canonical rest space!
    #[must_use]
    pub fn build_blend(
        &self,
        cage: &BaseCage,
        weights: &[(Archetype, f32)],
        include_pelvic_anatomy: bool,
        drive: &PelvicTissueDrive,
        opts: &BuildOptions,
    ) -> GrownHuman {
        let total: f32 = weights.iter().map(|&(_, w)| w.max(0.0)).sum();
        let nv = cage.rest_positions.len();
        if total <= 1e-6 || self.entries.is_empty() || self.nv != nv {
            let pk = if include_pelvic_anatomy {
                PelvicAnatomyKind::Female
            } else {
                PelvicAnatomyKind::Neutral
            };
            return cage.build_human(&cage.rest_positions, 1.0, [0.65, 0.46, 0.36], pk, drive, opts);
        }

        let mut scale = 0.0f32;
        let mut skin = [0.0f32; 3];
        let mut deltas = vec![Vec3::ZERO; nv];
        let mut dom = weights[0].0;
        let mut dom_w = -1.0f32;

        for &(arch, raw_w) in weights {
            let w = raw_w.max(0.0) / total;
            if w <= 1e-6 {
                continue;
            }
            let Some(e) = self.entries.get(arch.index()) else {
                continue;
            };
            if w > dom_w {
                dom_w = w;
                dom = arch;
            }
            scale += e.scale * w;
            for k in 0..3 {
                skin[k] += e.skin_rgb[k] * w;
            }
            for i in 0..nv {
                deltas[i] += e.deltas[i] * w;
            }
        }
        let rest: Vec<Vec3> = cage
            .rest_positions
            .iter()
            .zip(&deltas)
            .map(|(&p, &d)| p * scale + d)
            .collect();
        let pk = if include_pelvic_anatomy {
            dom.default_pelvic_kind()
        } else {
            PelvicAnatomyKind::Neutral
        };
        cage.build_human(&rest, scale, skin, pk, drive, opts)
    }
}
