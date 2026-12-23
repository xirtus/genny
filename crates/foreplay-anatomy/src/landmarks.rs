// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Original landmark vocabulary for this generator.
//!
//! This is **not** copied from Z-Anatomy, BodyParts3D or any mesh atlas: it is
//! a small hand-written naming table of anatomical *concepts* (palpable bony
//! landmarks such as the acromion, radial tuberosity, AIIS or calcaneal
//! tuberosity) used to anchor our own procedural muscle origins/insertions.
//! Per-asset positions live in the blob's `landmarks` array; its
//! `landmark_id` indexes [`LANDMARK_DEFS`] and `side` uses
//! `soa::SIDE_LEFT / SIDE_RIGHT / SIDE_CENTER`.

use crate::soa::{SIDE_CENTER, SIDE_LEFT, SIDE_RIGHT};

/// One landmark kind. `as u32` indexes [`LANDMARK_DEFS`].
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LandmarkId {
    MastoidProcess,
    NuchalLine,
    MandibleAngle,
    ZygomaticArch,
    TemporalLine,
    ManubriumTop,
    SternumBody,
    XiphoidProcess,
    ClavicleMedial,
    ClavicleMid,
    ClavicleLateralThird,
    Acromion,
    ScapulaSuperiorAngle,
    ScapulaSpine,
    ScapulaMedialBorder,
    ScapulaInferiorAngle,
    Glenohumeral,
    CoracoidProcess,
    RibsAnteriorUpper,
    RibsLateral,
    RibsLowerLateral,
    CostalMargin,
    ThoracicSpineUpper,
    ThoracicSpineLower,
    LumbarSpine,
    IliacCrest,
    AnteriorSuperiorIliacSpine,
    PosteriorSuperiorIliacSpine,
    SacrumDorsum,
    Coccyx,
    PubicCrest,
    IschialTuberosity,
    HumerusAnteriorShaft,
    HumerusPosteriorShaft,
    HumerusPectoralCrest,
    HumerusMedialLip,
    GreaterTubercleHumerus,
    DeltoidTuberosity,
    LateralEpicondyle,
    MedialEpicondyle,
    Olecranon,
    RadialTuberosity,
    UlnarTuberosity,
    RadiusMidShaft,
    RadialStyloid,
    WristDorsal,
    HandDorsalMid,
    Metacarpal2Base,
    Metacarpal3DorsalBase,
    AnteriorInferiorIliacSpine,
    GreaterTrochanter,
    GlutealSurfaceIlium,
    LineaAspera,
    FemurAnteriorShaft,
    FemurLateralShaft,
    FemurMedialShaft,
    FemurGlutealTuberosity,
    ProximalPosteriorFemur,
    FemurMedialCondyle,
    FemurLateralCondyle,
    PatellaBase,
    PatellaApex,
    TibialTuberosity,
    PesAnserinus,
    MedialTibialCondyle,
    LateralTibialCondyle,
    TibiaLateralShaft,
    TibiaPosteriorProximal,
    FibularHead,
    FibulaLateralShaft,
    FibulaDistalShaft,
    MedialMalleolus,
    LateralMalleolus,
    CalcanealTuberosity,
    MedialCuneiform,
    FirstMetatarsalBase,
    FifthMetatarsalBase,
    ToesDistalDorsal,
    FootDorsalMid,
}

/// Static description of one landmark kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LandmarkDef {
    pub id: LandmarkId,
    pub name: &'static str,
    /// True if this generator stores left and right samples (side 0 / 1);
    /// false for midline samples (side 2).
    pub bilateral: bool,
}

macro_rules! landmark_table {
    ( $( $variant:ident, $bilateral:literal, $name:literal );+ $(;)? ) => {
        impl LandmarkId {
            /// All landmark kinds in id order.
            pub const ALL: &'static [LandmarkId] = &[$(LandmarkId::$variant),+];
            /// Human-readable snake_case name.
            pub const fn name(self) -> &'static str {
                match self { $(LandmarkId::$variant => $name),+ }
            }
            /// Whether this kind is sampled bilaterally.
            pub const fn bilateral(self) -> bool {
                match self { $(LandmarkId::$variant => $bilateral),+ }
            }
        }

        /// The generator's original landmark table (79 kinds, 153 per-asset
        /// samples for a balanced skeleton: 74 bilateral × 2 + 5 midline).
        pub const LANDMARK_DEFS: &[LandmarkDef] = &[
            $(LandmarkDef { id: LandmarkId::$variant, name: $name, bilateral: $bilateral }),+
        ];
    };
}

landmark_table! {
    MastoidProcess, true, "mastoid_process";
    NuchalLine, true, "nuchal_line";
    MandibleAngle, true, "mandible_angle";
    ZygomaticArch, true, "zygomatic_arch";
    TemporalLine, true, "temporal_line";
    ManubriumTop, false, "manubrium_top";
    SternumBody, false, "sternum_body";
    XiphoidProcess, false, "xiphoid_process";
    ClavicleMedial, true, "clavicle_medial";
    ClavicleMid, true, "clavicle_mid";
    ClavicleLateralThird, true, "clavicle_lateral_third";
    Acromion, true, "acromion";
    ScapulaSuperiorAngle, true, "scapula_superior_angle";
    ScapulaSpine, true, "scapula_spine";
    ScapulaMedialBorder, true, "scapula_medial_border";
    ScapulaInferiorAngle, true, "scapula_inferior_angle";
    Glenohumeral, true, "glenohumeral";
    CoracoidProcess, true, "coracoid_process";
    RibsAnteriorUpper, true, "ribs_anterior_upper";
    RibsLateral, true, "ribs_lateral";
    RibsLowerLateral, true, "ribs_lower_lateral";
    CostalMargin, true, "costal_margin";
    ThoracicSpineUpper, true, "thoracic_spine_upper";
    ThoracicSpineLower, true, "thoracic_spine_lower";
    LumbarSpine, true, "lumbar_spine";
    IliacCrest, true, "iliac_crest";
    AnteriorSuperiorIliacSpine, true, "anterior_superior_iliac_spine";
    PosteriorSuperiorIliacSpine, true, "posterior_superior_iliac_spine";
    SacrumDorsum, false, "sacrum_dorsum";
    Coccyx, false, "coccyx";
    PubicCrest, true, "pubic_crest";
    IschialTuberosity, true, "ischial_tuberosity";
    HumerusAnteriorShaft, true, "humerus_anterior_shaft";
    HumerusPosteriorShaft, true, "humerus_posterior_shaft";
    HumerusPectoralCrest, true, "humerus_pectoral_crest";
    HumerusMedialLip, true, "humerus_medial_lip";
    GreaterTubercleHumerus, true, "greater_tubercle_humerus";
    DeltoidTuberosity, true, "deltoid_tuberosity";
    LateralEpicondyle, true, "lateral_epicondyle";
    MedialEpicondyle, true, "medial_epicondyle";
    Olecranon, true, "olecranon";
    RadialTuberosity, true, "radial_tuberosity";
    UlnarTuberosity, true, "ulnar_tuberosity";
    RadiusMidShaft, true, "radius_mid_shaft";
    RadialStyloid, true, "radial_styloid";
    WristDorsal, true, "wrist_dorsal";
    HandDorsalMid, true, "hand_dorsal_mid";
    Metacarpal2Base, true, "metacarpal_2_base";
    Metacarpal3DorsalBase, true, "metacarpal_3_dorsal_base";
    AnteriorInferiorIliacSpine, true, "anterior_inferior_iliac_spine";
    GreaterTrochanter, true, "greater_trochanter";
    GlutealSurfaceIlium, true, "gluteal_surface_ilium";
    LineaAspera, true, "linea_aspera";
    FemurAnteriorShaft, true, "femur_anterior_shaft";
    FemurLateralShaft, true, "femur_lateral_shaft";
    FemurMedialShaft, true, "femur_medial_shaft";
    FemurGlutealTuberosity, true, "femur_gluteal_tuberosity";
    ProximalPosteriorFemur, true, "proximal_posterior_femur";
    FemurMedialCondyle, true, "femur_medial_condyle";
    FemurLateralCondyle, true, "femur_lateral_condyle";
    PatellaBase, true, "patella_base";
    PatellaApex, true, "patella_apex";
    TibialTuberosity, true, "tibial_tuberosity";
    PesAnserinus, true, "pes_anserinus";
    MedialTibialCondyle, true, "medial_tibial_condyle";
    LateralTibialCondyle, true, "lateral_tibial_condyle";
    TibiaLateralShaft, true, "tibia_lateral_shaft";
    TibiaPosteriorProximal, true, "tibia_posterior_proximal";
    FibularHead, true, "fibular_head";
    FibulaLateralShaft, true, "fibula_lateral_shaft";
    FibulaDistalShaft, true, "fibula_distal_shaft";
    MedialMalleolus, true, "medial_malleolus";
    LateralMalleolus, true, "lateral_malleolus";
    CalcanealTuberosity, true, "calcaneal_tuberosity";
    MedialCuneiform, true, "medial_cuneiform";
    FirstMetatarsalBase, true, "first_metatarsal_base";
    FifthMetatarsalBase, true, "fifth_metatarsal_base";
    ToesDistalDorsal, true, "toes_distal_dorsal";
    FootDorsalMid, true, "foot_dorsal_mid";
}

/// Number of distinct landmark kinds (79).
pub const LANDMARK_KIND_COUNT: usize = 79;

/// Name for a raw landmark id (as stored in `LandmarkPoint::landmark_id`).
pub fn landmark_name(id: u32) -> Option<&'static str> {
    LANDMARK_DEFS.get(id as usize).map(|def| def.name)
}

/// Side code used for lookup in the per-asset landmark table.
pub fn side_code(side: u32) -> u32 {
    match side {
        SIDE_LEFT => SIDE_LEFT,
        SIDE_RIGHT => SIDE_RIGHT,
        _ => SIDE_CENTER,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_indexed_by_enum_order_and_has_unique_names() {
        assert_eq!(LANDMARK_DEFS.len(), LANDMARK_KIND_COUNT);
        assert_eq!(LandmarkId::ALL.len(), LANDMARK_KIND_COUNT);
        for (i, def) in LANDMARK_DEFS.iter().enumerate() {
            assert_eq!(def.id as usize, i, "landmark {} out of order", def.name);
            assert_eq!(def.id.name(), def.name);
        }
        let mut names: Vec<&str> = LANDMARK_DEFS.iter().map(|d| d.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), LANDMARK_KIND_COUNT);
        let bilateral = LANDMARK_DEFS.iter().filter(|d| d.bilateral).count();
        assert_eq!(bilateral, 74);
        assert_eq!(LANDMARK_DEFS.len() - bilateral, 5);
        assert_eq!(bilateral * 2 + 5, 153);
    }
}
