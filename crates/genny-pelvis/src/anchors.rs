// SPDX-License-Identifier: GPL-3.0-only

//! Pelvic bone transform and landmark resolver for [`foreplay_anatomy::AnatomyAsset`].
//!
//! Coordinate convention matches `foreplay-anatomy`: right-handed metres,
//! `+Y` up, `+Z` anterior, `+X` character's left. Bone rest matrices in
//! `foreplay-anatomy` are stored row-major with column-vector convention
//! (`world = M * [local, 1]`); [`BoneAnchor::rest_matrix`] converts them to
//! column-major [`bevy_math::Mat4`] so `rest_matrix.transform_point3(local)`
//! evaluates directly in world space.

use core::fmt;

use bevy_math::{Mat4, Vec3};
use foreplay_anatomy::soa::{SIDE_CENTER, SIDE_LEFT, SIDE_RIGHT, fixed_name_str};
use foreplay_anatomy::{AnatomyAsset, LandmarkId};

/// Exact pelvic and proximal-femur bone names resolved by [`PelvicAnchorFrame`].
pub const PELVIC_BONE_NAMES: [&str; 10] = [
    "sacrum",
    "coccyx",
    "ilium.L",
    "ilium.R",
    "ischium.L",
    "ischium.R",
    "pubis.L",
    "pubis.R",
    "femur.L",
    "femur.R",
];

/// Exact pelvic landmark kinds resolved by [`PelvicAnchorFrame`].
pub const PELVIC_LANDMARK_IDS: [LandmarkId; 10] = [
    LandmarkId::SacrumDorsum,
    LandmarkId::Coccyx,
    LandmarkId::IliacCrest,
    LandmarkId::AnteriorSuperiorIliacSpine,
    LandmarkId::PosteriorSuperiorIliacSpine,
    LandmarkId::AnteriorInferiorIliacSpine,
    LandmarkId::GlutealSurfaceIlium,
    LandmarkId::PubicCrest,
    LandmarkId::IschialTuberosity,
    LandmarkId::GreaterTrochanter,
];

/// Bilateral left/right pair (`+X` left, `-X` right).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bilateral<T> {
    pub left: T,
    pub right: T,
}

impl<T> Bilateral<T> {
    /// Returns references to `[left, right]`.
    #[must_use]
    pub fn as_pair(&self) -> [&T; 2] {
        [&self.left, &self.right]
    }
}

impl Bilateral<LandmarkAnchor> {
    /// Midpoint between left and right landmark world positions.
    #[must_use]
    pub fn midpoint(&self) -> Vec3 {
        0.5 * (self.left.position + self.right.position)
    }

    /// Distance in metres between left and right landmark world positions.
    #[must_use]
    pub fn span_m(&self) -> f32 {
        self.left.position.distance(self.right.position)
    }
}

/// Resolved rest-pose bone record from an [`AnatomyAsset`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoneAnchor {
    pub bone_index: u32,
    pub name: &'static str,
    pub head: Vec3,
    pub tail: Vec3,
    pub radius_m: f32,
    pub length_m: f32,
    pub rest_matrix: Mat4,
}

/// Resolved rest-pose landmark sample from an [`AnatomyAsset`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandmarkAnchor {
    pub id: LandmarkId,
    pub side: u32,
    pub bone_index: u32,
    pub position: Vec3,
}

/// Error returned when an [`AnatomyAsset`] is missing required pelvic bones,
/// landmarks, or contains non-finite coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PelvicAnchorError {
    MissingBone(&'static str),
    MissingLandmark { id: LandmarkId, side: u32 },
    NonFinite { label: &'static str },
}

impl fmt::Display for PelvicAnchorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingBone(name) => write!(f, "missing required pelvic bone '{name}'"),
            Self::MissingLandmark { id, side } => {
                write!(f, "missing required pelvic landmark {id:?} (side={side})")
            }
            Self::NonFinite { label } => write!(f, "non-finite pelvic anchor value for '{label}'"),
        }
    }
}

impl std::error::Error for PelvicAnchorError {}

/// Complete resolved pelvic frame anchored directly to a
/// [`foreplay_anatomy::AnatomyAsset`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PelvicAnchorFrame {
    // Bones.
    pub sacrum: BoneAnchor,
    pub coccyx: BoneAnchor,
    pub ilium: Bilateral<BoneAnchor>,
    pub ischium: Bilateral<BoneAnchor>,
    pub pubis: Bilateral<BoneAnchor>,
    pub femur: Bilateral<BoneAnchor>,

    // Landmarks.
    pub sacrum_dorsum: LandmarkAnchor,
    pub coccyx_tip: LandmarkAnchor,
    pub iliac_crest: Bilateral<LandmarkAnchor>,
    pub anterior_superior_iliac_spine: Bilateral<LandmarkAnchor>,
    pub posterior_superior_iliac_spine: Bilateral<LandmarkAnchor>,
    pub anterior_inferior_iliac_spine: Bilateral<LandmarkAnchor>,
    pub gluteal_surface_ilium: Bilateral<LandmarkAnchor>,
    pub pubic_crest: Bilateral<LandmarkAnchor>,
    pub ischial_tuberosity: Bilateral<LandmarkAnchor>,
    pub greater_trochanter: Bilateral<LandmarkAnchor>,
}

impl PelvicAnchorFrame {
    /// Resolves all required pelvic bones and landmarks from `asset`.
    pub fn from_asset(asset: &AnatomyAsset) -> Result<Self, PelvicAnchorError> {
        let sacrum = resolve_bone(asset, "sacrum")?;
        let coccyx = resolve_bone(asset, "coccyx")?;
        let ilium = Bilateral {
            left: resolve_bone(asset, "ilium.L")?,
            right: resolve_bone(asset, "ilium.R")?,
        };
        let ischium = Bilateral {
            left: resolve_bone(asset, "ischium.L")?,
            right: resolve_bone(asset, "ischium.R")?,
        };
        let pubis = Bilateral {
            left: resolve_bone(asset, "pubis.L")?,
            right: resolve_bone(asset, "pubis.R")?,
        };
        let femur = Bilateral {
            left: resolve_bone(asset, "femur.L")?,
            right: resolve_bone(asset, "femur.R")?,
        };

        let sacrum_dorsum = resolve_landmark(asset, LandmarkId::SacrumDorsum, SIDE_CENTER)?;
        let coccyx_tip = resolve_landmark(asset, LandmarkId::Coccyx, SIDE_CENTER)?;
        let iliac_crest = resolve_bilateral_landmark(asset, LandmarkId::IliacCrest)?;
        let anterior_superior_iliac_spine =
            resolve_bilateral_landmark(asset, LandmarkId::AnteriorSuperiorIliacSpine)?;
        let posterior_superior_iliac_spine =
            resolve_bilateral_landmark(asset, LandmarkId::PosteriorSuperiorIliacSpine)?;
        let anterior_inferior_iliac_spine =
            resolve_bilateral_landmark(asset, LandmarkId::AnteriorInferiorIliacSpine)?;
        let gluteal_surface_ilium =
            resolve_bilateral_landmark(asset, LandmarkId::GlutealSurfaceIlium)?;
        let pubic_crest = resolve_bilateral_landmark(asset, LandmarkId::PubicCrest)?;
        let ischial_tuberosity = resolve_bilateral_landmark(asset, LandmarkId::IschialTuberosity)?;
        let greater_trochanter = resolve_bilateral_landmark(asset, LandmarkId::GreaterTrochanter)?;

        Ok(Self {
            sacrum,
            coccyx,
            ilium,
            ischium,
            pubis,
            femur,
            sacrum_dorsum,
            coccyx_tip,
            iliac_crest,
            anterior_superior_iliac_spine,
            posterior_superior_iliac_spine,
            anterior_inferior_iliac_spine,
            gluteal_surface_ilium,
            pubic_crest,
            ischial_tuberosity,
            greater_trochanter,
        })
    }

    /// Midpoint between the left and right pubic bone tails (anterior midline
    /// symphysis proxy).
    #[must_use]
    pub fn pubic_symphysis_center(&self) -> Vec3 {
        0.5 * (self.pubis.left.tail + self.pubis.right.tail)
    }

    /// Midpoint of the left and right pubic crest landmarks.
    #[must_use]
    pub fn pubic_crest_center(&self) -> Vec3 {
        self.pubic_crest.midpoint()
    }

    /// Centroid proxy of the pelvic floor outlet (pubic symphysis, coccyx tip,
    /// and bilateral ischial tuberosities).
    #[must_use]
    pub fn pelvic_floor_center(&self) -> Vec3 {
        0.25 * (self.pubic_symphysis_center()
            + self.coccyx_tip.position
            + self.ischial_tuberosity.left.position
            + self.ischial_tuberosity.right.position)
    }

    /// Distance in metres between the left and right ischial tuberosities.
    #[must_use]
    pub fn ischial_span_m(&self) -> f32 {
        self.ischial_tuberosity.span_m()
    }

    /// Distance in metres between the left and right iliac crests.
    #[must_use]
    pub fn iliac_span_m(&self) -> f32 {
        self.iliac_crest.span_m()
    }

    /// Unit vector pointing anteriorly along the perineal axis from the coccyx
    /// tip toward the pubic symphysis.
    #[must_use]
    pub fn perineal_axis(&self) -> Vec3 {
        let delta = self.pubic_symphysis_center() - self.coccyx_tip.position;
        delta.try_normalize().unwrap_or(Vec3::Z)
    }

    /// Right-handed orthonormal pelvic basis located at
    /// [`Self::pelvic_floor_center`] (`+X` character left, `+Z` anterior along
    /// the perineal outlet, `+Y` superior).
    #[must_use]
    pub fn pelvic_basis(&self) -> Mat4 {
        let origin = self.pelvic_floor_center();
        let left_raw = self.ischial_tuberosity.left.position - self.ischial_tuberosity.right.position;
        let x_axis = left_raw.try_normalize().unwrap_or(Vec3::X);
        let z_raw = self.perineal_axis();
        let y_axis = z_raw.cross(x_axis).try_normalize().unwrap_or(Vec3::Y);
        let z_axis = x_axis.cross(y_axis).try_normalize().unwrap_or(Vec3::Z);
        Mat4::from_cols(
            x_axis.extend(0.0),
            y_axis.extend(0.0),
            z_axis.extend(0.0),
            origin.extend(1.0),
        )
    }

    /// Returns all 10 resolved bone anchors in canonical [`PELVIC_BONE_NAMES`] order.
    #[must_use]
    pub fn bones(&self) -> [BoneAnchor; 10] {
        [
            self.sacrum,
            self.coccyx,
            self.ilium.left,
            self.ilium.right,
            self.ischium.left,
            self.ischium.right,
            self.pubis.left,
            self.pubis.right,
            self.femur.left,
            self.femur.right,
        ]
    }

    /// Returns all 18 resolved landmark samples (2 midline + 8 bilateral pairs).
    #[must_use]
    pub fn landmarks(&self) -> [LandmarkAnchor; 18] {
        [
            self.sacrum_dorsum,
            self.coccyx_tip,
            self.iliac_crest.left,
            self.iliac_crest.right,
            self.anterior_superior_iliac_spine.left,
            self.anterior_superior_iliac_spine.right,
            self.posterior_superior_iliac_spine.left,
            self.posterior_superior_iliac_spine.right,
            self.anterior_inferior_iliac_spine.left,
            self.anterior_inferior_iliac_spine.right,
            self.gluteal_surface_ilium.left,
            self.gluteal_surface_ilium.right,
            self.pubic_crest.left,
            self.pubic_crest.right,
            self.ischial_tuberosity.left,
            self.ischial_tuberosity.right,
            self.greater_trochanter.left,
            self.greater_trochanter.right,
        ]
    }
}

fn vec3_checked(v: [f32; 4], label: &'static str) -> Result<Vec3, PelvicAnchorError> {
    let out = Vec3::new(v[0], v[1], v[2]);
    if out.is_finite() {
        Ok(out)
    } else {
        Err(PelvicAnchorError::NonFinite { label })
    }
}

fn row_major_to_mat4(m: &[f32; 16], label: &'static str) -> Result<Mat4, PelvicAnchorError> {
    if m.iter().any(|x| !x.is_finite()) {
        return Err(PelvicAnchorError::NonFinite { label });
    }
    // `foreplay-anatomy` stores row-major 4x4 with column-vector convention.
    Ok(Mat4::from_cols_array(m).transpose())
}

fn resolve_bone(asset: &AnatomyAsset, name: &'static str) -> Result<BoneAnchor, PelvicAnchorError> {
    let idx = asset
        .bone_names()
        .iter()
        .position(|raw| fixed_name_str(raw) == Some(name))
        .ok_or(PelvicAnchorError::MissingBone(name))?;
    let bone = &asset.bones()[idx];
    let head = vec3_checked(bone.head, name)?;
    let tail = vec3_checked(bone.tail, name)?;
    if !bone.radius_m.is_finite() || !bone.length_m.is_finite() {
        return Err(PelvicAnchorError::NonFinite { label: name });
    }
    let rest_matrix = row_major_to_mat4(&asset.bone_rest_matrices()[idx], name)?;
    Ok(BoneAnchor {
        bone_index: idx as u32,
        name,
        head,
        tail,
        radius_m: bone.radius_m,
        length_m: bone.length_m,
        rest_matrix,
    })
}

fn resolve_landmark(
    asset: &AnatomyAsset,
    id: LandmarkId,
    side: u32,
) -> Result<LandmarkAnchor, PelvicAnchorError> {
    let raw_id = id as u32;
    let point = asset
        .landmarks()
        .iter()
        .find(|p| p.landmark_id == raw_id && p.side == side)
        .ok_or(PelvicAnchorError::MissingLandmark { id, side })?;
    let position = vec3_checked(point.position, id.name())?;
    Ok(LandmarkAnchor {
        id,
        side,
        bone_index: point.bone,
        position,
    })
}

fn resolve_bilateral_landmark(
    asset: &AnatomyAsset,
    id: LandmarkId,
) -> Result<Bilateral<LandmarkAnchor>, PelvicAnchorError> {
    Ok(Bilateral {
        left: resolve_landmark(asset, id, SIDE_LEFT)?,
        right: resolve_landmark(asset, id, SIDE_RIGHT)?,
    })
}
