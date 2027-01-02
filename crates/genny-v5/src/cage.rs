// SPDX-License-Identifier: GPL-3.0-only

//! CC0 all-quad human control cage (`genny_v5_base.fpv5`), Catmull-Clark
//! subdivision, watertight Red-Green local pelvic subdivision, native
//! whole-mesh pelvic sculpting (ZERO patching!), and smooth 21-bone LBS
//! skinning & animation.
//!
//! Base cage topology: Blender Studio Human Base Meshes v1.4.1
//! (`GEO-body_female_realistic`, **CC0 Public Domain**, `10,582` vertices,
//! `10,570` quads + `20` tris, `0` boundary edges, `0` non-manifold edges).

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use bevy_math::{Mat3, Quat, Vec3, Vec4, vec3};
use foreplay_physiology::plugin::PelvicTissueDrive;
use foreplay_skin::SkinRegion;

pub const BONE_COUNT: usize = 21;
pub static BASE_FPV5: &[u8] = include_bytes!("../data/genny_v5_base.fpv5");

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HumanBone {
    Pelvis = 0,
    Lumbar = 1,
    Thoracic = 2,
    Neck = 3,
    Head = 4,
    ClavicleL = 5,
    UpperArmL = 6,
    ForearmL = 7,
    HandL = 8,
    ClavicleR = 9,
    UpperArmR = 10,
    ForearmR = 11,
    HandR = 12,
    ThighL = 13,
    ShinL = 14,
    FootL = 15,
    ThighR = 16,
    ShinR = 17,
    FootR = 18,
    BreastL = 19,
    BreastR = 20,
}

impl HumanBone {
    #[inline]
    #[must_use]
    pub const fn side(id: u8) -> i8 {
        match id {
            5..=8 | 13..=15 | 19 => 1,
            9..=12 | 16..=18 | 20 => -1,
            _ => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoneDef {
    pub parent: Option<u8>,
    pub head: Vec3,
    pub tail: Vec3,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HumanSkeleton {
    pub bones: [BoneDef; BONE_COUNT],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PelvicAnatomyKind {
    #[default]
    Neutral,
    Female,
    Male,
}

#[derive(Clone, Debug)]
pub struct HumanPose {
    pub local_rot: [Quat; BONE_COUNT],
    pub root_offset: Vec3,
}

impl Default for HumanPose {
    fn default() -> Self {
        Self {
            local_rot: [Quat::IDENTITY; BONE_COUNT],
            root_offset: Vec3::ZERO,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotionKind {
    Idle,
    Walk,
    Run,
}

#[must_use]
pub fn pose_for_motion(kind: MotionKind, phase: f32) -> HumanPose {
    let mut pose = HumanPose::default();
    let t = phase * core::f32::consts::TAU;
    let s = t.sin();
    let c = (2.0 * t).cos();
    match kind {
        MotionKind::Idle => {
            pose.local_rot[HumanBone::Thoracic as usize] = Quat::from_rotation_x(s * 0.014);
            pose.local_rot[HumanBone::UpperArmL as usize] = Quat::from_rotation_z(-0.18);
            pose.local_rot[HumanBone::UpperArmR as usize] = Quat::from_rotation_z(0.18);
            pose.local_rot[HumanBone::ForearmL as usize] = Quat::from_rotation_x(-0.16);
            pose.local_rot[HumanBone::ForearmR as usize] = Quat::from_rotation_x(-0.16);
        }
        MotionKind::Walk => {
            pose.root_offset = vec3(0.0, -0.016 * (1.0 - c) * 0.5, 0.0);
            pose.local_rot[HumanBone::Pelvis as usize] = Quat::from_rotation_y(s * 0.06);
            pose.local_rot[HumanBone::Thoracic as usize] = Quat::from_rotation_y(-s * 0.08);
            pose.local_rot[HumanBone::UpperArmL as usize] =
                Quat::from_rotation_x(-s * 0.34) * Quat::from_rotation_z(-0.36);
            pose.local_rot[HumanBone::UpperArmR as usize] =
                Quat::from_rotation_x(s * 0.34) * Quat::from_rotation_z(0.36);
            pose.local_rot[HumanBone::ForearmL as usize] =
                Quat::from_rotation_x(-0.24 - s.max(0.0) * 0.22);
            pose.local_rot[HumanBone::ForearmR as usize] =
                Quat::from_rotation_x(-0.24 - (-s).max(0.0) * 0.22);
            pose.local_rot[HumanBone::ThighL as usize] = Quat::from_rotation_x(s * 0.40);
            pose.local_rot[HumanBone::ThighR as usize] = Quat::from_rotation_x(-s * 0.40);
            pose.local_rot[HumanBone::ShinL as usize] =
                Quat::from_rotation_x((-s + 0.30).max(0.0) * 0.50);
            pose.local_rot[HumanBone::ShinR as usize] =
                Quat::from_rotation_x((s + 0.30).max(0.0) * 0.50);
            pose.local_rot[HumanBone::FootL as usize] = Quat::from_rotation_x(s * 0.14);
            pose.local_rot[HumanBone::FootR as usize] = Quat::from_rotation_x(-s * 0.14);
        }
        MotionKind::Run => {
            pose.root_offset = vec3(0.0, 0.028 * c, 0.0);
            pose.local_rot[HumanBone::Pelvis as usize] =
                Quat::from_rotation_x(0.08) * Quat::from_rotation_y(s * 0.09);
            pose.local_rot[HumanBone::Thoracic as usize] =
                Quat::from_rotation_x(0.08) * Quat::from_rotation_y(-s * 0.12);
            pose.local_rot[HumanBone::UpperArmL as usize] =
                Quat::from_rotation_x(-s * 0.72) * Quat::from_rotation_z(-0.42);
            pose.local_rot[HumanBone::UpperArmR as usize] =
                Quat::from_rotation_x(s * 0.72) * Quat::from_rotation_z(0.42);
            pose.local_rot[HumanBone::ForearmL as usize] = Quat::from_rotation_x(-1.10);
            pose.local_rot[HumanBone::ForearmR as usize] = Quat::from_rotation_x(-1.10);
            pose.local_rot[HumanBone::ThighL as usize] = Quat::from_rotation_x(s * 0.72 - 0.10);
            pose.local_rot[HumanBone::ThighR as usize] = Quat::from_rotation_x(-s * 0.72 - 0.10);
            pose.local_rot[HumanBone::ShinL as usize] =
                Quat::from_rotation_x((-s + 0.55).max(0.0) * 0.88);
            pose.local_rot[HumanBone::ShinR as usize] =
                Quat::from_rotation_x((s + 0.55).max(0.0) * 0.88);
        }
    }
    pose
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshTopologyStats {
    pub vertices: usize,
    pub triangles: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
}

impl MeshTopologyStats {
    #[must_use]
    pub const fn is_watertight(&self) -> bool {
        self.triangles > 0 && self.boundary_edges == 0 && self.non_manifold_edges == 0
    }
}

/// Anatomical skin material chart class for MatSynth texture routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum SkinChartRegion {
    #[default]
    Body,
    Face,
    Lips,
    Areola,
    PelvicMucosa,
    Nails,
}

impl SkinChartRegion {
    /// Stable lower-snake label used in MatSynth manifests and file names.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Body => "body",
            Self::Face => "face",
            Self::Lips => "lips",
            Self::Areola => "areola",
            Self::PelvicMucosa => "pelvic_mucosa",
            Self::Nails => "nails",
        }
    }
}

/// Per-vertex skin material routing and physiological surface weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinSurfaceMask {
    pub chart: SkinChartRegion,
    pub living_region: SkinRegion,
    pub melanin: f32,
    pub flush: f32,
    pub roughness: f32,
    pub moisture: f32,
    pub microcavity: f32,
}

impl Default for SkinSurfaceMask {
    fn default() -> Self {
        Self {
            chart: SkinChartRegion::Body,
            living_region: SkinRegion::Chest,
            melanin: 0.14,
            flush: 0.08,
            roughness: 0.54,
            moisture: 0.05,
            microcavity: 0.0,
        }
    }
}

/// Complete, unified, watertight all-quad-derived grown human mesh.
#[derive(Clone, Debug, Default)]
pub struct GrownHuman {
    pub positions: Vec<Vec3>,
    /// Un-posed rest positions (post-subdivision) for `foreplay-skin` and triplanar PBR.
    pub rest_positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// Deterministic anatomical chart UVs strictly inside `[0.0, 1.0]^2`.
    pub uvs: Vec<[f32; 2]>,
    pub colors: Vec<[f32; 3]>,
    /// Per-vertex MatSynth chart routing + 17-region `foreplay-skin` mapping (live/modulated).
    pub skin_masks: Vec<SkinSurfaceMask>,
    /// Immutable baseline rest skin masks used for idempotent physiological modulation.
    pub rest_skin_masks: Vec<SkinSurfaceMask>,
    pub bones: Vec<[u8; 4]>,
    pub weights: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
    pub rest_heads: [Vec3; BONE_COUNT],
    pub parents: [Option<u8>; BONE_COUNT],
}

/// User-tunable procedural pelvic anatomy proportion sliders.
///
/// Defaults (`1.0`) represent balanced, Catmull-Clark-compensated adult
/// proportions independent of character archetype or skin tone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PelvicAnatomyParams {
    pub length_scale: f32,
    pub girth_scale: f32,
    pub scrotum_scale: f32,
    pub hang_drop: f32,
    /// Continuous prepuce/foreskin coverage (`0.0` = circumcised / exposed glans,
    /// `1.0` = intact prepuce hood that naturally retracts with engorgement).
    pub foreskin: f32,
}

impl Default for PelvicAnatomyParams {
    fn default() -> Self {
        Self {
            length_scale: 1.0,
            girth_scale: 1.0,
            scrotum_scale: 1.0,
            hang_drop: 1.0,
            foreskin: 0.0,
        }
    }
}

impl PelvicAnatomyParams {
    /// Replaces non-finite values with defaults and clamps scales to safe ranges.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let clean = |v: f32, def: f32, lo: f32, hi: f32| {
            if v.is_finite() { v.clamp(lo, hi) } else { def }
        };
        Self {
            length_scale: clean(self.length_scale, 1.0, 0.55, 1.85),
            girth_scale: clean(self.girth_scale, 1.0, 0.60, 2.00),
            scrotum_scale: clean(self.scrotum_scale, 1.0, 0.55, 1.80),
            hang_drop: clean(self.hang_drop, 1.0, 0.60, 1.40),
            foreskin: clean(self.foreskin, 0.0, 0.0, 1.0),
        }
    }
}

/// Options controlling subdivision & native whole-mesh pelvic refinement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BuildOptions {
    /// Catmull-Clark subdivision levels (`0` = 10.6k base, `1` = 42.3k silky smooth).
    pub subd_levels: u8,
    /// Additional watertight Red-Green local refinement passes inside the pelvis (`0..=2`).
    pub pelvis_refine_levels: u8,
    /// Procedural anatomy proportion parameters (used only when anatomy is enabled).
    pub anatomy_params: PelvicAnatomyParams,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            subd_levels: 1,
            pelvis_refine_levels: 1,
            anatomy_params: PelvicAnatomyParams::default(),
        }
    }
}

impl BuildOptions {
    /// Clean mannequin-only build options (no local pelvic refinement, zero explicit anatomy
    /// when paired with `include_pelvis = false` or `PelvicAnatomyKind::Neutral`).
    #[must_use]
    pub fn mannequin_only() -> Self {
        Self {
            subd_levels: 1,
            pelvis_refine_levels: 0,
            anatomy_params: PelvicAnatomyParams::default(),
        }
    }
}

#[inline]
fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn seg_dist(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let ab = b - a;
    let l2 = ab.length_squared();
    if l2 < 1e-10 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / l2).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

#[must_use]
pub fn compute_smooth_normals(positions: &[Vec3], indices: &[u32]) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let fn_ = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
        normals[a] += fn_;
        normals[b] += fn_;
        normals[c] += fn_;
    }
    for n in &mut normals {
        *n = n.try_normalize().unwrap_or(Vec3::Y);
    }
    normals
}

#[must_use]
pub fn compute_poly_normals(positions: &[Vec3], polys: &[Vec<u32>]) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for poly in polys {
        if poly.len() < 3 {
            continue;
        }
        let a = poly[0] as usize;
        for i in 1..(poly.len() - 1) {
            let b = poly[i] as usize;
            let c = poly[i + 1] as usize;
            let fn_ = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
            normals[a] += fn_;
            normals[b] += fn_;
            normals[c] += fn_;
        }
    }
    for n in &mut normals {
        *n = n.try_normalize().unwrap_or(Vec3::Y);
    }
    normals
}

#[must_use]
pub fn triangulate_polys(polys: &[Vec<u32>]) -> Vec<u32> {
    let mut indices = Vec::with_capacity(polys.len() * 6);
    for poly in polys {
        if poly.len() == 4 {
            indices.extend_from_slice(&[poly[0], poly[1], poly[2], poly[0], poly[2], poly[3]]);
        } else if poly.len() >= 3 {
            for i in 1..(poly.len() - 1) {
                indices.extend_from_slice(&[poly[0], poly[i], poly[i + 1]]);
            }
        }
    }
    indices
}

/// Canonical CC0 all-quad control cage loaded from `genny_v5_base.fpv5`.
#[derive(Clone, Debug)]
pub struct BaseCage {
    pub rest_positions: Vec<Vec3>,
    pub polys: Vec<Vec<u32>>,
    pub mirror: Vec<u32>,
    pub neighbors: Vec<Vec<u32>>,
    pub skeleton: HumanSkeleton,
    pub bones: Vec<[u8; 4]>,
    pub weights: Vec<[f32; 4]>,
    pub height: f32,
    pub crotch_y: f32,
}

/// Measures maximum finite Y height across `pts` without fallback bias.
#[must_use]
pub fn measure_height(pts: &[Vec3]) -> Option<f32> {
    pts.iter()
        .map(|p| p.y)
        .filter(|y| y.is_finite())
        .reduce(f32::max)
}

/// Measures the midline crotch nadir (`|x| < 0.010`, `0.35*h..0.56*h`) without fallback bias.
#[must_use]
pub fn measure_crotch_y(pts: &[Vec3], height: f32) -> Option<f32> {
    if !height.is_finite() || height <= 0.0 {
        return None;
    }
    pts.iter()
        .filter(|p| {
            p.x.is_finite()
                && p.y.is_finite()
                && p.x.abs() < 0.010
                && p.y > 0.35 * height
                && p.y < 0.56 * height
        })
        .map(|p| p.y)
        .reduce(f32::min)
}

/// Locates the midline nose tip (`max z` in `0.87*h..0.96*h`) without fallback bias.
#[must_use]
pub fn measure_nose_tip(pts: &[Vec3], height: f32, scale: f32) -> Option<Vec3> {
    if !height.is_finite() || height <= 0.0 || !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    pts.iter()
        .copied()
        .filter(|p| {
            p.x.is_finite()
                && p.y.is_finite()
                && p.z.is_finite()
                && p.x.abs() < 0.014 * scale
                && p.y > 0.87 * height
                && p.y < 0.96 * height
        })
        .max_by(|a, b| a.z.total_cmp(&b.z))
}

/// Locates the midline chin bottom (`min y` in front of `nose.z - 0.042*scale`) without fallback bias.
#[must_use]
pub fn measure_chin_y(pts: &[Vec3], nose: Vec3, height: f32, scale: f32) -> Option<f32> {
    if !height.is_finite() || height <= 0.0 || !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    pts.iter()
        .filter(|p| {
            p.x.is_finite()
                && p.y.is_finite()
                && p.z.is_finite()
                && p.x.abs() < 0.016 * scale
                && p.z > nose.z - 0.042 * scale
                && p.y > 0.84 * height
                && p.y < nose.y - 0.025 * scale
        })
        .map(|p| p.y)
        .reduce(f32::min)
}

/// Measures the vertical mouth parting seam from inward-facing lining vertices
/// (`n.z < -0.35`) so lip masks and facial rig landmarks share one authoritative owner.
#[must_use]
pub fn measure_mouth_seam_y(
    pos: &[Vec3],
    normals: &[Vec3],
    nose: Vec3,
    chin_y: f32,
    sc: f32,
) -> Option<f32> {
    if !nose.is_finite() || !chin_y.is_finite() || !sc.is_finite() || sc <= 0.0 {
        return None;
    }
    let min_y = chin_y + 0.020 * sc;
    let max_y = nose.y - 0.011 * sc;
    let max_ax = 0.036 * sc;
    let min_z = nose.z - 0.042 * sc;
    let mut ys: Vec<f32> = pos
        .iter()
        .zip(normals.iter())
        .filter(|(p, n)| {
            p.is_finite()
                && n.is_finite()
                && p.x.abs() <= max_ax
                && p.y >= min_y
                && p.y <= max_y
                && p.z >= min_z
                && n.z < -0.35
        })
        .map(|(p, _)| p.y)
        .collect();
    if ys.is_empty() {
        return None;
    }
    ys.sort_unstable_by(f32::total_cmp);
    Some(ys[ys.len() / 2])
}

impl BaseCage {
    /// Returns a cached `'static` reference to the built-in CC0 `genny_v5_base.fpv5` base cage.
    #[must_use]
    pub fn builtin_ref() -> &'static Self {
        static CACHE: OnceLock<BaseCage> = OnceLock::new();
        CACHE.get_or_init(Self::parse_builtin)
    }

    /// Loads and caches the built-in CC0 `genny_v5_base.fpv5` base cage.
    #[must_use]
    pub fn builtin() -> Self {
        Self::builtin_ref().clone()
    }

    fn parse_builtin() -> Self {
        assert!(BASE_FPV5.len() >= 12 && &BASE_FPV5[0..4] == b"FPV5");
        let nv = u32::from_le_bytes(BASE_FPV5[4..8].try_into().unwrap()) as usize;
        let npoly = u32::from_le_bytes(BASE_FPV5[8..12].try_into().unwrap()) as usize;
        let mut o = 12usize;

        let mut rest_positions = Vec::with_capacity(nv);
        let mut h = 0.0f32;
        for _ in 0..nv {
            let x = f32::from_le_bytes(BASE_FPV5[o..o + 4].try_into().unwrap());
            let y = f32::from_le_bytes(BASE_FPV5[o + 4..o + 8].try_into().unwrap());
            let z = f32::from_le_bytes(BASE_FPV5[o + 8..o + 12].try_into().unwrap());
            o += 12;
            h = h.max(y);
            rest_positions.push(vec3(x, y, z));
        }

        let mut polys = Vec::with_capacity(npoly);
        for _ in 0..npoly {
            let cnt = BASE_FPV5[o] as usize;
            o += 1;
            let mut poly = Vec::with_capacity(cnt);
            for _ in 0..cnt {
                let idx = u32::from_le_bytes(BASE_FPV5[o..o + 4].try_into().unwrap());
                o += 4;
                poly.push(idx);
            }
            polys.push(poly);
        }

        // Adjacency list.
        let mut neighbors: Vec<Vec<u32>> = vec![Vec::new(); nv];
        for poly in &polys {
            let m = poly.len();
            for i in 0..m {
                let a = poly[i];
                let b = poly[(i + 1) % m];
                neighbors[a as usize].push(b);
                neighbors[b as usize].push(a);
            }
        }
        for list in &mut neighbors {
            list.sort_unstable();
            list.dedup();
        }

        // Bilateral mirror lookup via spatial grid bucket.
        let cell = 0.025f32;
        let mut buckets: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(nv);
        for (i, &p) in rest_positions.iter().enumerate() {
            let k = (
                (p.x / cell).floor() as i32,
                (p.y / cell).floor() as i32,
                (p.z / cell).floor() as i32,
            );
            buckets.entry(k).or_default().push(i);
        }
        let mut mirror = vec![0u32; nv];
        for (i, &p) in rest_positions.iter().enumerate() {
            let q = vec3(-p.x, p.y, p.z);
            let bk = (
                (q.x / cell).floor() as i32,
                (q.y / cell).floor() as i32,
                (q.z / cell).floor() as i32,
            );
            let mut best = i;
            let mut best_d2 = f32::MAX;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(list) = buckets.get(&(bk.0 + dx, bk.1 + dy, bk.2 + dz)) {
                            for &j in list {
                                let d2 = rest_positions[j].distance_squared(q);
                                if d2 < best_d2 {
                                    best_d2 = d2;
                                    best = j;
                                }
                            }
                        }
                    }
                }
            }
            mirror[i] = best as u32;
        }

        let crotch_y = measure_crotch_y(&rest_positions, h).unwrap_or(0.46 * h);

        let skeleton = build_cage_skeleton(&rest_positions, h, crotch_y);
        let (bones, weights) = compute_cage_weights(&rest_positions, &neighbors, &skeleton, crotch_y);

        Self {
            rest_positions,
            polys,
            mirror,
            neighbors,
            skeleton,
            bones,
            weights,
            height: h,
            crotch_y,
        }
    }

    /// Computes forward bone `(mat3, trans)` transforms for `pose` relative
    /// to an arbitrary scaled/conformed skeleton `rest_heads`.
    #[must_use]
    pub fn bone_xforms(&self, rest_heads: &[Vec3; BONE_COUNT], pose: &HumanPose) -> [(Mat3, Vec3); BONE_COUNT] {
        let mut world_q = [Quat::IDENTITY; BONE_COUNT];
        let mut world_p = [Vec3::ZERO; BONE_COUNT];
        for i in 0..BONE_COUNT {
            if let Some(par) = self.skeleton.bones[i].parent {
                let p = par as usize;
                world_q[i] = (world_q[p] * pose.local_rot[i]).normalize();
                world_p[i] = world_p[p] + world_q[p] * (rest_heads[i] - rest_heads[p]);
            } else {
                world_q[i] = pose.local_rot[i].normalize();
                world_p[i] = rest_heads[i] + pose.root_offset;
            }
        }
        let mut out = [(Mat3::IDENTITY, Vec3::ZERO); BONE_COUNT];
        for i in 0..BONE_COUNT {
            let m = Mat3::from_quat(world_q[i]);
            out[i] = (m, world_p[i] - m * rest_heads[i]);
        }
        out
    }

    /// Poses vertex array `rest` by `pose` using zero-alloc Dual-Quaternion Skinning
    /// and analytical inguinal/gluteal hip-flexion PSD.
    #[must_use]
    pub fn pose_positions(
        &self,
        rest: &[Vec3],
        rest_heads: &[Vec3; BONE_COUNT],
        pose: &HumanPose,
    ) -> Vec<Vec3> {
        let mut parents = [None; BONE_COUNT];
        for i in 0..BONE_COUNT {
            parents[i] = self.skeleton.bones[i].parent;
        }
        let (dqs, mats) = compute_bone_dqs(rest_heads, &parents, pose);
        let hip_psd = HipPsdState::from_pose(rest_heads, pose);
        rest.iter()
            .enumerate()
            .map(|(i, &p0)| {
                let (p, _) = skin_vertex_dqs_psd(
                    p0,
                    Vec3::Y,
                    self.bones[i],
                    self.weights[i],
                    &dqs,
                    &mats,
                    &hip_psd,
                );
                p
            })
            .collect()
    }

    /// Computes scaled skeleton rest joint heads for uniform scale `s`.
    #[must_use]
    pub fn scaled_heads(&self, s: f32) -> [Vec3; BONE_COUNT] {
        let mut out = [Vec3::ZERO; BONE_COUNT];
        for i in 0..BONE_COUNT {
            out[i] = self.skeleton.bones[i].head * s;
        }
        out
    }

    /// Computes scaled skeleton rest joint heads with a piecewise vertical
    /// leg-to-torso proportion warp matching `target_crotch_y` while anchoring
    /// soles at `0.0` and shoulders/head at `0.84 * height`.
    #[must_use]
    pub fn warped_heads(&self, scale: f32, target_crotch_y: f32, height: f32) -> [Vec3; BONE_COUNT] {
        let mut out = self.scaled_heads(scale);
        let c_src = self.crotch_y * scale;
        let anchor_top = 0.84 * height;
        if (target_crotch_y - c_src).abs() > 0.004
            && c_src > 0.3
            && anchor_top > c_src + 0.15
            && anchor_top > target_crotch_y + 0.15
        {
            let leg_s = (target_crotch_y / c_src).clamp(0.82, 1.22);
            let torso_s = (anchor_top - target_crotch_y) / (anchor_top - c_src);
            for rh in &mut out {
                if rh.y <= c_src {
                    rh.y *= leg_s;
                } else if rh.y < anchor_top {
                    rh.y = target_crotch_y + (rh.y - c_src) * torso_s;
                }
            }
        }
        out
    }

    /// Builds a complete, **100% watertight**, Catmull-Clark subdivided
    /// [`GrownHuman`] with optional native whole-mesh pelvic anatomy!
    #[must_use]
    pub fn build_human(
        &self,
        rest_positions: &[Vec3],
        scale: f32,
        skin_rgb: [f32; 3],
        pelvic_kind: PelvicAnatomyKind,
        drive: &PelvicTissueDrive,
        opts: &BuildOptions,
    ) -> GrownHuman {
        let mut base_pos = rest_positions.to_vec();
        let mut base_polys = self.polys.clone();
        let mut base_bones = self.bones.clone();
        let mut base_weights = self.weights.clone();

        // Compute body stature & midline crotch nadir directly on conformed base.
        let h_base = measure_height(&base_pos).unwrap_or(1.72).max(1.2);
        let sc_base = h_base / 1.72;
        let crotch_base = measure_crotch_y(&base_pos, h_base).unwrap_or(self.crotch_y * scale);
        let mut base_uvs = compute_base_uvs(&base_pos, h_base, crotch_base, sc_base);
        let pel_z_base = {
            let mut zmin = f32::MAX;
            let mut zmax = f32::MIN;
            for p in &base_pos {
                if p.x.abs() < 0.015 && (p.y - crotch_base).abs() < 0.025 {
                    zmin = zmin.min(p.z);
                    zmax = zmax.max(p.z);
                }
            }
            if zmax > zmin { 0.5 * (zmin + zmax) } else { 0.0 }
        };

        // Topologically refine & sculpt native whole-mesh pelvic anatomy directly on
        // the all-quad control cage BEFORE Catmull-Clark!
        let pelvic_meta = match pelvic_kind {
            PelvicAnatomyKind::Male => crate::pelvic_sculpt::extrude_male_genitalia(
                &mut base_pos,
                &mut base_polys,
                &mut base_bones,
                &mut base_weights,
                &mut base_uvs,
                crotch_base,
                pel_z_base,
                sc_base,
                drive,
                opts.anatomy_params,
            ),
            PelvicAnatomyKind::Female => crate::pelvic_sculpt::sculpt_female_cage_topology(
                &mut base_pos,
                &mut base_polys,
                &mut base_bones,
                &mut base_weights,
                &mut base_uvs,
                crotch_base,
                pel_z_base,
                sc_base,
                drive,
                opts.anatomy_params,
            ),
            PelvicAnatomyKind::Neutral => crate::pelvic_sculpt::PelvicTopologyMeta::default(),
        };

        let (mut pos, mut indices, mut bones, mut weights, mut uvs) = if opts.subd_levels == 1
            && core::ptr::eq(self, BaseCage::builtin_ref())
        {
            let stencil = match pelvic_kind {
                PelvicAnatomyKind::Male => crate::fast_subd::FastSubdStencil::builtin_male(),
                PelvicAnatomyKind::Female => crate::fast_subd::FastSubdStencil::builtin_female(),
                PelvicAnatomyKind::Neutral => crate::fast_subd::FastSubdStencil::builtin(),
            };
            if stencil.in_verts == base_pos.len() && stencil.in_faces() == base_polys.len() {
                let mut p = Vec::with_capacity(stencil.out_verts);
                let mut uv = Vec::with_capacity(stencil.out_verts);
                stencil.apply_positions(&base_pos, &mut p);
                stencil.apply_uvs(&base_uvs, &mut uv);
                (
                    p,
                    stencil.triangles.clone(),
                    stencil.bones.clone(),
                    stencil.skin_weights.clone(),
                    uv,
                )
            } else {
                let (p, polys, b, w, uv) = subdivide_catmull_clark(
                    &base_pos,
                    &base_polys,
                    &base_bones,
                    &base_weights,
                    &base_uvs,
                    opts.subd_levels,
                );
                let idx = triangulate_polys(&polys);
                (p, idx, b, w, uv)
            }
        } else {
            let (p, polys, b, w, uv) = subdivide_catmull_clark(
                &base_pos,
                &base_polys,
                &base_bones,
                &base_weights,
                &base_uvs,
                opts.subd_levels,
            );
            let idx = triangulate_polys(&polys);
            (p, idx, b, w, uv)
        };

        let h = measure_height(&pos).unwrap_or(h_base).max(1.2);
        let sc = h / 1.72;
        let crotch_y = crotch_base;
        let pelvis_z = pel_z_base;
        let pf = vec3(0.0, crotch_y, pelvis_z + 0.012 * sc);

        // Fallback Red-Green local subdivision ONLY for non-canonical cages that did not
        // undergo native 1-to-3 all-quad patch refinement before Catmull-Clark!
        if !pelvic_meta.refined_all_quad {
            let pel_lo = pf - vec3(0.068 * sc, 0.095 * sc, 0.075 * sc);
            let pel_hi = pf + vec3(0.068 * sc, 0.105 * sc, 0.095 * sc);
            if pelvic_kind == PelvicAnatomyKind::Female {
                let passes = opts.pelvis_refine_levels.max(2).min(2);
                for _ in 0..passes {
                    refine_red_green_skinned(
                        &mut pos,
                        &mut indices,
                        &mut bones,
                        &mut weights,
                        &mut uvs,
                        pel_lo,
                        pel_hi,
                    );
                }
            } else if pelvic_kind == PelvicAnatomyKind::Male && opts.pelvis_refine_levels > 0 {
                refine_red_green_skinned(
                    &mut pos,
                    &mut indices,
                    &mut bones,
                    &mut weights,
                    &mut uvs,
                    pel_lo,
                    pel_hi,
                );
            }
        }

        // Clamp UVs strictly into `[0.0, 1.0]^2` after interpolation.
        for uv in &mut uvs {
            uv[0] = if uv[0].is_finite() { uv[0].clamp(0.0, 1.0) } else { 0.5 };
            uv[1] = if uv[1].is_finite() { uv[1].clamp(0.0, 1.0) } else { 0.5 };
        }

        // Pre-sculpt smooth normals so native anatomy displaces cleanly outward.
        let base_normals = compute_smooth_normals(&pos, &indices);
        let mut colors = vec![skin_rgb; pos.len()];

        // Finish post-CC micro-definition, mucosa flush & cavity shading DIRECTLY on the body mesh!
        let mucosa_weights = crate::pelvic_sculpt::sculpt_native_pelvis(
            &mut pos,
            &indices,
            &base_normals,
            &mut colors,
            pf,
            sc,
            pelvic_kind,
            drive,
            skin_rgb,
            &pelvic_meta,
        );

        let normals = compute_smooth_normals(&pos, &indices);
        let cavity_ao = crate::pelvic_shading::compute_cavity_ao(&pos, &normals, &indices);
        let skin_masks = classify_skin_masks(
            &pos,
            &normals,
            &mucosa_weights,
            &cavity_ao,
            h,
            crotch_y,
            sc,
            pelvic_kind,
            drive,
        );
        let rest_skin_masks = skin_masks.clone();
        let rest_positions_out = pos.clone();
        let rest_heads = self.warped_heads(scale, crotch_base, h);
        let mut parents = [None; BONE_COUNT];
        for i in 0..BONE_COUNT {
            parents[i] = self.skeleton.bones[i].parent;
        }

        GrownHuman {
            positions: pos,
            rest_positions: rest_positions_out,
            normals,
            uvs,
            colors,
            skin_masks,
            rest_skin_masks,
            bones,
            weights,
            indices,
            rest_heads,
            parents,
        }
    }
}

fn centroid_where(pts: &[Vec3], pred: impl Fn(Vec3) -> bool) -> Option<Vec3> {
    let mut sum = Vec3::ZERO;
    let mut n = 0usize;
    for &p in pts {
        if pred(p) {
            sum += p;
            n += 1;
        }
    }
    if n > 0 { Some(sum / n as f32) } else { None }
}

fn build_cage_skeleton(pts: &[Vec3], h: f32, crotch_y: f32) -> HumanSkeleton {
    let sc = h / 1.64;
    let m = |v: Vec3| vec3(-v.x, v.y, v.z);
    let hip_y = crotch_y + 0.095 * sc;
    let waist_y = 0.625 * h;
    let chest_y = 0.74 * h;
    let sh_y = 0.825 * h;
    let neck_y = 0.865 * h;
    let head_y = 0.94 * h;

    let sh_l = centroid_where(pts, |p| p.x > 0.12 * sc && p.x < 0.19 * sc && p.y > sh_y - 0.04 * sc && p.y < sh_y + 0.03 * sc)
        .unwrap_or(vec3(0.155 * sc, sh_y - 0.015 * sc, 0.00));
    let el_l = centroid_where(pts, |p| p.x > 0.24 * sc && p.x < 0.29 * sc && p.y > waist_y && p.y < chest_y)
        .unwrap_or(vec3(0.26 * sc, 1.13 * sc, -0.01 * sc));
    let wr_l = centroid_where(pts, |p| p.x > 0.34 * sc && p.x < 0.39 * sc && p.y > 0.84 * sc && p.y < 0.98 * sc)
        .unwrap_or(vec3(0.36 * sc, 0.92 * sc, 0.02 * sc));
    let hd_l = centroid_where(pts, |p| p.x > 0.39 * sc && p.y > 0.72 * sc && p.y < 0.88 * sc)
        .unwrap_or(vec3(0.41 * sc, 0.82 * sc, 0.04 * sc));

    let hip_l = centroid_where(pts, |p| p.x > 0.06 * sc && p.x < 0.13 * sc && (p.y - hip_y).abs() < 0.02 * sc)
        .unwrap_or(vec3(0.095 * sc, hip_y, 0.00));
    let kn_l = centroid_where(pts, |p| p.x > 0.04 * sc && (p.y - crotch_y * 0.56).abs() < 0.02 * sc)
        .unwrap_or(vec3(0.095 * sc, 0.43 * sc, 0.01 * sc));
    let an_l = centroid_where(pts, |p| p.x > 0.04 * sc && p.y > 0.055 * sc && p.y < 0.09 * sc)
        .unwrap_or(vec3(0.095 * sc, 0.072 * sc, -0.02 * sc));
    let ft_l = centroid_where(pts, |p| p.x > 0.04 * sc && p.y < 0.03 * sc && p.z > 0.05 * sc)
        .unwrap_or(vec3(0.10 * sc, 0.015 * sc, 0.10 * sc));

    let pelvis_c = vec3(0.0, hip_y, 0.0);
    let lumbar_c = vec3(0.0, waist_y - 0.05 * sc, 0.0);
    let chest_c = vec3(0.0, chest_y, 0.0);
    let neck_bot = vec3(0.0, neck_y - 0.02 * sc, 0.0);
    let neck_top = vec3(0.0, head_y - 0.06 * sc, 0.01 * sc);
    let head_top = vec3(0.0, h, 0.01 * sc);
    let br_l = vec3(0.08 * sc, chest_y - 0.04 * sc, 0.10 * sc);

    HumanSkeleton {
        bones: [
            BoneDef { parent: None, head: pelvis_c, tail: lumbar_c },
            BoneDef { parent: Some(0), head: lumbar_c, tail: chest_c },
            BoneDef { parent: Some(1), head: chest_c, tail: neck_bot },
            BoneDef { parent: Some(2), head: neck_bot, tail: neck_top },
            BoneDef { parent: Some(3), head: neck_top, tail: head_top },
            BoneDef { parent: Some(2), head: vec3(0.03 * sc, sh_y, 0.0), tail: sh_l },
            BoneDef { parent: Some(5), head: sh_l, tail: el_l },
            BoneDef { parent: Some(6), head: el_l, tail: wr_l },
            BoneDef { parent: Some(7), head: wr_l, tail: hd_l },
            BoneDef { parent: Some(2), head: vec3(-0.03 * sc, sh_y, 0.0), tail: m(sh_l) },
            BoneDef { parent: Some(9), head: m(sh_l), tail: m(el_l) },
            BoneDef { parent: Some(10), head: m(el_l), tail: m(wr_l) },
            BoneDef { parent: Some(11), head: m(wr_l), tail: m(hd_l) },
            BoneDef { parent: Some(0), head: hip_l, tail: kn_l },
            BoneDef { parent: Some(13), head: kn_l, tail: an_l },
            BoneDef { parent: Some(14), head: an_l, tail: ft_l },
            BoneDef { parent: Some(0), head: m(hip_l), tail: m(kn_l) },
            BoneDef { parent: Some(16), head: m(kn_l), tail: m(an_l) },
            BoneDef { parent: Some(17), head: m(an_l), tail: m(ft_l) },
            BoneDef { parent: Some(2), head: br_l - vec3(0.0, 0.0, 0.04 * sc), tail: br_l },
            BoneDef { parent: Some(2), head: m(br_l) - vec3(0.0, 0.0, 0.04 * sc), tail: m(br_l) },
        ],
    }
}

#[inline]
const fn is_arm_bone(id: usize) -> bool {
    id == HumanBone::ClavicleL as usize
        || id == HumanBone::UpperArmL as usize
        || id == HumanBone::ForearmL as usize
        || id == HumanBone::HandL as usize
        || id == HumanBone::ClavicleR as usize
        || id == HumanBone::UpperArmR as usize
        || id == HumanBone::ForearmR as usize
        || id == HumanBone::HandR as usize
}

/// Find points that belong to the forearm or hand even when an A-pose
/// puts them beside the pelvis or thigh. The distance margin keeps the
/// correction away from the shoulder and trunk blend.
fn distal_arm(p: Vec3, skel: &HumanSkeleton) -> Option<[usize; 2]> {
    let ids = if p.x >= 0.0 {
        [HumanBone::ForearmL as usize, HumanBone::HandL as usize]
    } else {
        [HumanBone::ForearmR as usize, HumanBone::HandR as usize]
    };
    let fore = skel.bones[ids[0]];
    let hand = skel.bones[ids[1]];
    let axis = fore.tail - fore.head;
    let along = (p - fore.head).dot(axis) / axis.length_squared().max(1.0e-6);
    let arm_distance = seg_dist(p, fore.head, fore.tail).min(seg_dist(p, hand.head, hand.tail));
    let other = skel
        .bones
        .iter()
        .enumerate()
        .filter(|(i, _)| !is_arm_bone(*i))
        .map(|(_, bone)| seg_dist(p, bone.head, bone.tail))
        .fold(f32::INFINITY, f32::min);
    (along > 0.28 && arm_distance + 0.035 < other).then_some(ids)
}

fn compute_cage_weights(
    pts: &[Vec3],
    neighbors: &[Vec<u32>],
    skel: &HumanSkeleton,
    crotch_y: f32,
) -> (Vec<[u8; 4]>, Vec<[f32; 4]>) {
    let nv = pts.len();
    let mut full: Vec<[f32; BONE_COUNT]> = vec![[0.0f32; BONE_COUNT]; nv];
    let hip_y = skel.bones[HumanBone::ThighL as usize].head.y;
    let distal: Vec<_> = pts.iter().map(|&p| distal_arm(p, skel)).collect();

    for (vi, &p) in pts.iter().enumerate() {
        let strip_arm = p.y < crotch_y + 0.16 && p.x.abs() < 0.22;
        let mut dists = [f32::MAX; BONE_COUNT];
        let mut least = f32::MAX;
        let mut nearest = 0usize;
        for (i, b) in skel.bones.iter().enumerate() {
            if distal[vi].is_some_and(|ids| !ids.contains(&i)) {
                continue;
            }
            // Strip A-pose arm/hand bone proximity leakage from torso/pelvis/thigh vertices
            // so arm swings during Idle/Walk/Run never tug groin/hip vertices.
            if strip_arm && distal[vi].is_none() && is_arm_bone(i) {
                continue;
            }
            let bs = HumanBone::side(i as u8);
            // Strict side separation for limbs (no discontinuous step at |x|=0.012:
            // midline attenuation handles the smooth transition across x=0).
            if bs == 1 && p.x < -0.002 {
                continue;
            }
            if bs == -1 && p.x > 0.002 {
                continue;
            }
            if (i == HumanBone::BreastL as usize || i == HumanBone::BreastR as usize) && p.z < 0.01 {
                continue;
            }
            let d = seg_dist(p, b.head, b.tail);
            dists[i] = d;
            if d < least {
                least = d;
                nearest = i;
            }
        }

        // Anatomical diagonal inguinal crease (anterior) & gluteal fold (posterior):
        // Above the crease -> Pelvis; below the crease -> ThighL/ThighR.
        // Never pin inner-thigh vertices below `crotch_y - 0.015` to Pelvis!
        let ax = p.x.abs();
        let ant_t = smoothstep(-0.02, 0.04, p.z);
        let y_inguinal = crotch_y + 0.006 + 0.88 * (ax - 0.020).max(0.0);
        let y_gluteal = crotch_y - 0.006 + 0.36 * (ax - 0.020).max(0.0);
        let y_crease = y_gluteal + (y_inguinal - y_gluteal) * ant_t;
        // 0.0 well below crease (pure thigh), 1.0 well above crease (pelvis).
        let above_crease = smoothstep(y_crease - 0.056, y_crease + 0.060, p.y);
        // Smooth midline pelvic-floor lock (STRICTLY above crotch_y - 0.018!).
        let midline_lock = (1.0 - smoothstep(0.006, 0.032, ax))
            * smoothstep(crotch_y - 0.022, crotch_y + 0.004, p.y)
            * (1.0 - smoothstep(hip_y + 0.04, hip_y + 0.12, p.y));

        let give = 0.046;
        let mut row = [0.0f32; BONE_COUNT];
        let mut sum = 0.0f32;
        for (i, &d) in dists.iter().enumerate() {
            if d >= f32::MAX * 0.5 {
                continue;
            }
            let mut w = (-(d - least) / give).exp();
            if i == HumanBone::ThighL as usize || i == HumanBone::ThighR as usize {
                // Smoothly taper thigh weight to 0 across the midline & above the inguinal crease.
                let side_t = smoothstep(0.002, 0.024, ax);
                let below_pelvis = 1.0 - above_crease * 0.92;
                w *= side_t * below_pelvis * (1.0 - midline_lock);
                // Below the crotch, inner thigh belongs clearly to its thigh bone.
                if p.y < crotch_y - 0.018 {
                    let leg_boost = smoothstep(crotch_y - 0.012, crotch_y - 0.060, p.y);
                    // Fade the crease correction through the knee. A permanent
                    // thigh floor would pull the skinned calf and foot with it.
                    let knee_y = skel.bones[i].tail.y;
                    let thigh_zone = smoothstep(knee_y - 0.04, knee_y + 0.12, p.y);
                    w = w.max(leg_boost * thigh_zone * side_t * 2.5);
                }
            } else if i == HumanBone::Pelvis as usize {
                if p.y < crotch_y - 0.045 {
                    w *= 1.0 - smoothstep(crotch_y - 0.030, crotch_y - 0.085, p.y);
                }
                w = w.max(midline_lock * 2.5);
            }
            if w > 1e-4 {
                row[i] = w;
                sum += w;
            }
        }
        if sum <= 1e-6 {
            row[nearest] = 1.0;
        } else {
            let inv = 1.0 / sum;
            for v in &mut row {
                *v *= inv;
            }
        }
        full[vi] = row;
    }

    // Topological mesh Laplacian diffusion over the cage graph:
    // 14 passes body-wide and 18 passes across the widened hip/groin/inguinal-crease band
    // guarantees C1-smooth, manifold-aligned weights with zero sharp diagonal crease folds
    // while strictly preserving left/right limb isolation and arm-bone stripping.
    let mut next = full.clone();
    for pass in 0..18 {
        for vi in 0..nv {
            let p = pts[vi];
            let in_hip_band = p.y > crotch_y - 0.18 && p.y < hip_y + 0.18;
            if pass >= 14 && !in_hip_band {
                next[vi] = full[vi];
                continue;
            }
            let nbrs = &neighbors[vi];
            if nbrs.is_empty() {
                next[vi] = full[vi];
                continue;
            }
            // Extra-smooth diffusion across the diagonal inguinal crease (|x| 1.5..4.5 cm).
            let ax = p.x.abs();
            let in_inguinal = in_hip_band && ax >= 0.014 && ax <= 0.052;
            let alpha = if in_inguinal {
                0.65f32
            } else if in_hip_band {
                0.58f32
            } else {
                0.35f32
            };
            let inv_deg = 1.0 / nbrs.len() as f32;
            let mut row = [0.0f32; BONE_COUNT];
            for b in 0..BONE_COUNT {
                let mut avg = 0.0f32;
                for &ni in nbrs {
                    avg += full[ni as usize][b];
                }
                row[b] = full[vi][b] * (1.0 - alpha) + (avg * inv_deg) * alpha;
            }
            // Keep lower-torso/pelvis/thigh vertices strictly free of arm-bone leakage.
            if p.y < crotch_y + 0.16 && ax < 0.22 {
                for b in 0..BONE_COUNT {
                    if is_arm_bone(b) {
                        row[b] = 0.0;
                    }
                }
            }
            // Enforce strict left/right limb barrier so ThighL never leaks onto right leg & vice versa.
            if p.x > 0.004 {
                for b in 0..BONE_COUNT {
                    if HumanBone::side(b as u8) == -1 {
                        row[b] = 0.0;
                    }
                }
            } else if p.x < -0.004 {
                for b in 0..BONE_COUNT {
                    if HumanBone::side(b as u8) == 1 {
                        row[b] = 0.0;
                    }
                }
            }
            // Reinforce narrow midline perineal saddle (`ax < 0.046` strictly!) during the first
            // 17 passes (leaving pass 17 to C2-feather smoothly into untouched thighs at `ax >= 0.046`
            // — ZERO flood into the `6..12.85 cm` lateral thigh wing zone!).
            // Keeps `c = 0, 6` (`|x| = 1.3..1.6 cm`) at ~0.97 Pelvis and `p1, p2` (`|x| = 2.6 cm`)
            // at ~0.85 Pelvis so the vertical scrotal/vulvar rim NEVER bends > 68 deg in DeepSquat!
            let y_ing_p = crotch_y + 0.006 + 0.88 * (ax - 0.020).max(0.0);
            let perineal_margin = 0.012 + 0.028 * (1.0 - smoothstep(0.018, 0.038, ax));
            if pass < 17
                && ax < 0.046
                && p.y >= y_ing_p - perineal_margin
                && p.y <= crotch_y + 0.105
                && p.z > -0.085
            {
                let lock = (1.0 - smoothstep(0.022, 0.046, ax))
                    * smoothstep(y_ing_p - perineal_margin, y_ing_p - perineal_margin + 0.014, p.y)
                    * (1.0 - smoothstep(crotch_y + 0.072, crotch_y + 0.105, p.y))
                    * 0.96;
                row[HumanBone::Pelvis as usize] += lock;
                row[HumanBone::ThighL as usize] *= 1.0 - lock;
                row[HumanBone::ThighR as usize] *= 1.0 - lock;
            }
            if let Some(ids) = distal[vi] {
                for (bone, weight) in row.iter_mut().enumerate() {
                    if !ids.contains(&bone) {
                        *weight = 0.0;
                    }
                }
            }
            let sum: f32 = row.iter().sum();
            if sum > 1e-6 {
                let inv = 1.0 / sum;
                for v in &mut row {
                    *v *= inv;
                }
            } else {
                row = full[vi];
            }
            next[vi] = row;
        }
        core::mem::swap(&mut full, &mut next);
    }

    let mut bones = Vec::with_capacity(nv);
    let mut weights = Vec::with_capacity(nv);
    for row in &full {
        let mut ranked: [(u8, f32); BONE_COUNT] = core::array::from_fn(|i| (i as u8, row[i]));
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut ids = [ranked[0].0; 4];
        let mut ws = [0.0f32; 4];
        let mut sum = 0.0f32;
        for k in 0..4 {
            if ranked[k].1 > 1e-4 {
                ids[k] = ranked[k].0;
                ws[k] = ranked[k].1;
                sum += ranked[k].1;
            }
        }
        if sum <= 1e-6 {
            bones.push([0, 0, 0, 0]);
            weights.push([1.0, 0.0, 0.0, 0.0]);
        } else {
            let inv = 1.0 / sum;
            for w in &mut ws {
                *w *= inv;
            }
            bones.push(ids);
            weights.push(ws);
        }
    }
    (bones, weights)
}

pub(crate) fn avg_skin(list: &[([u8; 4], [f32; 4])]) -> ([u8; 4], [f32; 4]) {
    let mut acc = [0.0f32; BONE_COUNT];
    for &(ids, ws) in list {
        for k in 0..4 {
            let bi = ids[k] as usize;
            if ws[k] > 0.0 && bi < BONE_COUNT {
                acc[bi] += ws[k];
            }
        }
    }
    let mut ranked: Vec<(u8, f32)> = acc
        .iter()
        .enumerate()
        .filter_map(|(bi, &w)| (w > 0.0).then_some((bi as u8, w)))
        .collect();
    // Deterministic tie-breaker on bone index eliminates HashMap nondeterminism.
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(4);
    if ranked.is_empty() {
        return ([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    }
    let sum: f32 = ranked.iter().map(|r| r.1).sum::<f32>().max(1e-6);
    let mut ids = [ranked[0].0; 4];
    let mut ws = [0.0f32; 4];
    for (k, &(bi, w)) in ranked.iter().enumerate() {
        ids[k] = bi;
        ws[k] = w / sum;
    }
    (ids, ws)
}

/// Generates deterministic anatomical chart UVs strictly inside `[0.0, 1.0]^2`
/// (Head/Face upper-left, Torso/Pelvis upper-right, Arms lower-left, Legs lower-right).
fn compute_base_uvs(pts: &[Vec3], h: f32, crotch_y: f32, sc: f32) -> Vec<[f32; 2]> {
    let tau = core::f32::consts::TAU;
    let head_center = vec3(0.0, 0.92 * h, 0.02 * sc);
    let mut uvs = Vec::with_capacity(pts.len());
    for &p in pts {
        let (u, v) = if p.y > 0.855 * h {
            // Head & Face: upper-left quadrant [0.02..0.48] x [0.54..0.98] (high texel density).
            let d = p - head_center;
            let ang = d.x.atan2(-d.z) / tau + 0.5;
            let y_n = ((p.y - 0.855 * h) / (0.145 * h)).clamp(0.0, 1.0);
            (0.02 + 0.46 * ang, 0.54 + 0.44 * y_n)
        } else if p.x.abs() >= 0.21 * sc && p.y > 0.42 * h {
            // Arms: lower-left quadrant [0.02..0.48] x [0.02..0.48], left/right side-by-side.
            let side_u = if p.x >= 0.0 { 0.02 } else { 0.26 };
            let ang = (p.y - 0.72 * h).atan2(p.z) / tau + 0.5;
            let t = ((p.x.abs() - 0.21 * sc) / (0.48 * sc)).clamp(0.0, 1.0);
            (side_u + 0.22 * ang, 0.02 + 0.46 * t)
        } else if p.y <= crotch_y - 0.03 * sc {
            // Legs & Feet: lower-right quadrant [0.52..0.98] x [0.02..0.48], left/right side-by-side.
            let side_u = if p.x >= 0.0 { 0.52 } else { 0.76 };
            let lx = p.x - if p.x >= 0.0 { 0.095 * sc } else { -0.095 * sc };
            let ang = lx.atan2(-p.z) / tau + 0.5;
            let y_n = (p.y / (crotch_y - 0.03 * sc).max(0.2)).clamp(0.0, 1.0);
            (side_u + 0.22 * ang, 0.02 + 0.46 * y_n)
        } else {
            // Torso & Pelvis: upper-right quadrant [0.52..0.98] x [0.52..0.98].
            let ang = p.x.atan2(-p.z) / tau + 0.5;
            let y_n = ((p.y - (crotch_y - 0.03 * sc))
                / (0.855 * h - (crotch_y - 0.03 * sc)).max(0.2))
            .clamp(0.0, 1.0);
            (0.52 + 0.46 * ang, 0.52 + 0.46 * y_n)
        };
        uvs.push([u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)]);
    }
    uvs
}

/// Pure-Rust Catmull-Clark subdivision preserving watertightness, skinning weights, and UVs.
pub(crate) fn subdivide_catmull_clark(
    verts_in: &[Vec3],
    polys_in: &[Vec<u32>],
    bones_in: &[[u8; 4]],
    weights_in: &[[f32; 4]],
    uvs_in: &[[f32; 2]],
    levels: u8,
) -> (Vec<Vec3>, Vec<Vec<u32>>, Vec<[u8; 4]>, Vec<[f32; 4]>, Vec<[f32; 2]>) {
    let mut verts = verts_in.to_vec();
    let mut polys = polys_in.to_vec();
    let mut bones = bones_in.to_vec();
    let mut weights = weights_in.to_vec();
    let mut uvs = uvs_in.to_vec();

    for _ in 0..levels.min(2) {
        let nv = verts.len();
        let nf = polys.len();
        let mut face_pts = Vec::with_capacity(nf);
        let mut face_skin = Vec::with_capacity(nf);
        let mut face_uvs = Vec::with_capacity(nf);
        let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::with_capacity(nf * 2);
        let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); nv];

        for (fi, f) in polys.iter().enumerate() {
            let m = f.len();
            let mut sp = Vec3::ZERO;
            let mut su = 0.0f32;
            let mut sv = 0.0f32;
            let mut sk = Vec::with_capacity(m);
            for i in 0..m {
                let v = f[i];
                sp += verts[v as usize];
                su += uvs[v as usize][0];
                sv += uvs[v as usize][1];
                sk.push((bones[v as usize], weights[v as usize]));
                vert_faces[v as usize].push(fi);
                edge_faces.entry(edge_key(v, f[(i + 1) % m])).or_default().push(fi);
            }
            let inv_m = 1.0 / m as f32;
            face_pts.push(sp * inv_m);
            face_uvs.push([su * inv_m, sv * inv_m]);
            face_skin.push(avg_skin(&sk));
        }

        let mut next_v = vec![Vec3::ZERO; nv];
        let mut next_b = bones.clone();
        let mut next_w = weights.clone();
        let mut next_uv = uvs.clone();
        let fp_base = nv as u32;
        next_v.extend_from_slice(&face_pts);
        next_uv.extend_from_slice(&face_uvs);
        for &(b, w) in &face_skin {
            next_b.push(b);
            next_w.push(w);
        }

        let mut vert_edges: Vec<Vec<(u32, u32)>> = vec![Vec::new(); nv];
        let mut edge_idx: HashMap<(u32, u32), u32> = HashMap::with_capacity(edge_faces.len());
        let mut edges: Vec<(u32, u32)> = edge_faces.keys().copied().collect();
        edges.sort_unstable();
        for e in edges {
            let (a, b) = e;
            vert_edges[a as usize].push(e);
            vert_edges[b as usize].push(e);
            let inc = &edge_faces[&e];
            let ep = if inc.len() == 2 {
                0.25 * (verts[a as usize] + verts[b as usize] + face_pts[inc[0]] + face_pts[inc[1]])
            } else {
                0.5 * (verts[a as usize] + verts[b as usize])
            };
            let euv = [
                0.5 * (uvs[a as usize][0] + uvs[b as usize][0]),
                0.5 * (uvs[a as usize][1] + uvs[b as usize][1]),
            ];
            let (eb, ew) = avg_skin(&[
                (bones[a as usize], weights[a as usize]),
                (bones[b as usize], weights[b as usize]),
            ]);
            let id = next_v.len() as u32;
            next_v.push(ep);
            next_uv.push(euv);
            next_b.push(eb);
            next_w.push(ew);
            edge_idx.insert(e, id);
        }

        for v in 0..nv {
            let p = verts[v];
            let inc_f = &vert_faces[v];
            let inc_e = &vert_edges[v];
            let n = inc_f.len();
            let bnd_nbrs: Vec<u32> = inc_e
                .iter()
                .filter(|e| edge_faces[e].len() == 1)
                .map(|&(a, b)| if a as usize == v { b } else { a })
                .collect();
            next_v[v] = if !bnd_nbrs.is_empty() {
                if bnd_nbrs.len() == 2 {
                    (verts[bnd_nbrs[0] as usize] + 6.0 * p + verts[bnd_nbrs[1] as usize]) / 8.0
                } else {
                    p
                }
            } else if n >= 3 && inc_e.len() == n {
                let f_avg = inc_f.iter().map(|&fi| face_pts[fi]).sum::<Vec3>() / n as f32;
                let r_avg = inc_e
                    .iter()
                    .map(|&(a, b)| 0.5 * (verts[a as usize] + verts[b as usize]))
                    .sum::<Vec3>()
                    / n as f32;
                let nf_f = n as f32;
                (f_avg + 2.0 * r_avg + (nf_f - 3.0) * p) / nf_f
            } else {
                p
            };
        }

        let mut next_polys = Vec::with_capacity(nf * 4);
        for (fi, f) in polys.iter().enumerate() {
            let m = f.len();
            let fp = fp_base + fi as u32;
            for i in 0..m {
                let v = f[i];
                let e_next = edge_idx[&edge_key(v, f[(i + 1) % m])];
                let e_prev = edge_idx[&edge_key(f[(i + m - 1) % m], v)];
                next_polys.push(vec![v, e_next, fp, e_prev]);
            }
        }
        verts = next_v;
        polys = next_polys;
        bones = next_b;
        weights = next_w;
        uvs = next_uv;
    }
    (verts, polys, bones, weights, uvs)
}

/// Watertight Red-Green local subdivision inside `(lo, hi)` keeping skinning weights and UVs intact.
fn refine_red_green_skinned(
    positions: &mut Vec<Vec3>,
    indices: &mut Vec<u32>,
    bones: &mut Vec<[u8; 4]>,
    weights: &mut Vec<[f32; 4]>,
    uvs: &mut Vec<[f32; 2]>,
    lo: Vec3,
    hi: Vec3,
) {
    let n_tri = indices.len() / 3;
    let in_box = |p: Vec3| p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y && p.z >= lo.z && p.z <= hi.z;
    let mut is_red = vec![false; n_tri];
    let mut marked: HashSet<(u32, u32)> = HashSet::new();
    for t in 0..n_tri {
        let a = positions[indices[t * 3] as usize];
        let b = positions[indices[t * 3 + 1] as usize];
        let c = positions[indices[t * 3 + 2] as usize];
        if in_box((a + b + c) / 3.0) {
            is_red[t] = true;
            marked.insert(edge_key(indices[t * 3], indices[t * 3 + 1]));
            marked.insert(edge_key(indices[t * 3 + 1], indices[t * 3 + 2]));
            marked.insert(edge_key(indices[t * 3 + 2], indices[t * 3]));
        }
    }
    if marked.is_empty() {
        return;
    }
    loop {
        let mut changed = false;
        for t in 0..n_tri {
            if is_red[t] {
                continue;
            }
            let e = [
                edge_key(indices[t * 3], indices[t * 3 + 1]),
                edge_key(indices[t * 3 + 1], indices[t * 3 + 2]),
                edge_key(indices[t * 3 + 2], indices[t * 3]),
            ];
            if e.iter().filter(|k| marked.contains(k)).count() >= 2 {
                is_red[t] = true;
                for k in e {
                    marked.insert(k);
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut marked_sorted: Vec<(u32, u32)> = marked.into_iter().collect();
    marked_sorted.sort_unstable();
    let mut mid_idx: HashMap<(u32, u32), u32> = HashMap::with_capacity(marked_sorted.len());
    for ek in marked_sorted {
        let vid = positions.len() as u32;
        positions.push(0.5 * (positions[ek.0 as usize] + positions[ek.1 as usize]));
        uvs.push([
            0.5 * (uvs[ek.0 as usize][0] + uvs[ek.1 as usize][0]),
            0.5 * (uvs[ek.0 as usize][1] + uvs[ek.1 as usize][1]),
        ]);
        let (eb, ew) = avg_skin(&[
            (bones[ek.0 as usize], weights[ek.0 as usize]),
            (bones[ek.1 as usize], weights[ek.1 as usize]),
        ]);
        bones.push(eb);
        weights.push(ew);
        mid_idx.insert(ek, vid);
    }
    let mut next_idx = Vec::with_capacity(indices.len() * 2);
    for t in 0..n_tri {
        let (i0, i1, i2) = (indices[t * 3], indices[t * 3 + 1], indices[t * 3 + 2]);
        if is_red[t] {
            let m01 = mid_idx[&edge_key(i0, i1)];
            let m12 = mid_idx[&edge_key(i1, i2)];
            let m20 = mid_idx[&edge_key(i2, i0)];
            next_idx.extend_from_slice(&[i0, m01, m20, i1, m12, m01, i2, m20, m12, m01, m12, m20]);
        } else {
            let e01 = mid_idx.get(&edge_key(i0, i1)).copied();
            let e12 = mid_idx.get(&edge_key(i1, i2)).copied();
            let e20 = mid_idx.get(&edge_key(i2, i0)).copied();
            match (e01, e12, e20) {
                (Some(m), None, None) => next_idx.extend_from_slice(&[i0, m, i2, m, i1, i2]),
                (None, Some(m), None) => next_idx.extend_from_slice(&[i1, m, i0, m, i2, i0]),
                (None, None, Some(m)) => next_idx.extend_from_slice(&[i2, m, i1, m, i0, i1]),
                _ => next_idx.extend_from_slice(&[i0, i1, i2]),
            }
        }
    }
    *indices = next_idx;
}

/// Classifies every vertex into a 17-region `foreplay-skin` zone plus a
/// MatSynth [`SkinChartRegion`] and continuous physiological weights (lips,
/// auto-located bilateral chest-apex areolae, nails, pelvic mucosa, body).
#[allow(clippy::too_many_arguments)]
fn classify_skin_masks(
    pos: &[Vec3],
    normals: &[Vec3],
    mucosa_weights: &[f32],
    cavity_ao: &[f32],
    h: f32,
    crotch_y: f32,
    sc: f32,
    pelvic_kind: PelvicAnatomyKind,
    drive: &PelvicTissueDrive,
) -> Vec<SkinSurfaceMask> {
    let d = drive.sanitized();
    let g2 = |u: f32, s: f32| (-(u * u) / (2.0 * s * s).max(1e-6)).exp();

    // Auto-detect nose tip, chin, mouth seam, and bilateral breast/pec apices directly from mesh geometry.
    let nose = measure_nose_tip(pos, h, sc).unwrap_or(vec3(0.0, 0.915 * h, 0.11 * sc));
    let chin_y = measure_chin_y(pos, nose, h, sc).unwrap_or(nose.y - 0.072 * sc);
    let mouth_y =
        measure_mouth_seam_y(pos, normals, nose, chin_y, sc).unwrap_or(chin_y + 0.57 * (nose.y - chin_y));

    let find_apex = |sign: f32| -> Option<Vec3> {
        let lo_y = 0.68 * h;
        let hi_y = 0.78 * h;
        pos.iter()
            .copied()
            .filter(|p| {
                p.y > lo_y
                    && p.y < hi_y
                    && p.x * sign > 0.045 * sc
                    && p.x * sign < 0.165 * sc
                    && p.z > 0.02 * sc
            })
            .max_by(|a, b| a.z.total_cmp(&b.z))
    };
    let apex_l = find_apex(1.0);
    let apex_r = find_apex(-1.0);
    let is_male = pelvic_kind == PelvicAnatomyKind::Male;
    let areola_r = if is_male { 0.013 * sc } else { 0.019 * sc };

    let mut out = Vec::with_capacity(pos.len());
    for i in 0..pos.len() {
        let p = pos[i];
        let n = normals[i];
        let ax = p.x.abs();

        // 17-region `foreplay-skin` anatomical mapping.
        let living_region = if p.y > 0.945 * h {
            if p.z > nose.z - 0.07 * sc {
                SkinRegion::Forehead
            } else {
                SkinRegion::Scalp
            }
        } else if p.y > 0.880 * h {
            if p.z > nose.z - 0.095 * sc {
                SkinRegion::Face
            } else {
                SkinRegion::Scalp
            }
        } else if p.y > 0.840 * h {
            SkinRegion::Neck
        } else if ax > 0.36 * sc && p.y > 0.68 * h {
            SkinRegion::Hands
        } else if ax > 0.27 * sc && p.y > 0.68 * h {
            SkinRegion::Forearms
        } else if ax > 0.19 * sc && p.y > 0.68 * h {
            SkinRegion::UpperArms
        } else if p.y > 0.785 * h {
            SkinRegion::Shoulders
        } else if p.y > 0.665 * h {
            if p.z >= 0.0 {
                SkinRegion::Chest
            } else {
                SkinRegion::UpperBack
            }
        } else if p.y > 0.560 * h {
            if p.z >= 0.0 {
                SkinRegion::Belly
            } else {
                SkinRegion::LowerBack
            }
        } else if p.y > crotch_y - 0.015 * sc {
            SkinRegion::Hips
        } else if p.y > 0.56 * crotch_y + 0.035 * sc {
            SkinRegion::Thighs
        } else if p.y > 0.56 * crotch_y - 0.045 * sc {
            SkinRegion::Knees
        } else if p.y > 0.068 * h {
            SkinRegion::Calves
        } else {
            SkinRegion::Feet
        };

        let mut chart = SkinChartRegion::Body;
        let mut melanin = 0.14f32;
        let mut flush = 0.08f32;
        let mut roughness = 0.54f32;
        let mut moisture = 0.05f32;
        let microcavity = cavity_ao
            .get(i)
            .copied()
            .unwrap_or(0.0)
            .clamp(0.0, crate::pelvic_shading::MAX_CAVITY_AO);

        if living_region == SkinRegion::Face || living_region == SkinRegion::Forehead {
            chart = SkinChartRegion::Face;
            melanin = 0.10;
            flush = 0.18 + 0.10 * g2(ax - 0.035 * sc, 0.024 * sc) * g2(p.y - nose.y, 0.028 * sc);
            roughness = 0.44 - 0.06 * g2(ax, 0.018 * sc);
            let lip_w = g2(ax, 0.019 * sc) * g2(p.y - mouth_y, 0.0068 * sc);
            if lip_w > 0.45 && p.z > nose.z - 0.036 * sc && n.z > 0.25 {
                chart = SkinChartRegion::Lips;
                melanin = 0.04;
                flush = 0.56;
                roughness = 0.30;
                moisture = 0.34;
            }
        }

        // Bilateral chest/breast apex areola mask (forward-facing only).
        if n.z > 0.45 && p.y > 0.67 * h && p.y < 0.79 * h {
            let mut ar = 0.0f32;
            if let Some(a) = apex_l {
                let d_a = ((p.x - a.x).powi(2) + (p.y - a.y).powi(2)).sqrt();
                ar = ar.max(1.0 - smoothstep(areola_r * 0.55, areola_r * 1.15, d_a));
            }
            if let Some(a) = apex_r {
                let d_a = ((p.x - a.x).powi(2) + (p.y - a.y).powi(2)).sqrt();
                ar = ar.max(1.0 - smoothstep(areola_r * 0.55, areola_r * 1.15, d_a));
            }
            if ar > 0.05 {
                if ar > 0.35 {
                    chart = SkinChartRegion::Areola;
                }
                melanin = melanin.max(0.14 + 0.34 * ar);
                flush = flush.max(0.08 + 0.32 * ar);
                roughness = roughness * (1.0 - ar) + 0.46 * ar;
            }
        }

        // Distal finger/toe keratin nail sheen.
        if (living_region == SkinRegion::Hands && ax > 0.41 * sc && n.y > 0.40)
            || (living_region == SkinRegion::Feet && p.y < 0.024 * h && p.z > 0.14 * sc && n.y > 0.45)
        {
            chart = SkinChartRegion::Nails;
            roughness = 0.24;
            moisture = 0.10;
        }

        // Pelvic mucosa routing driven by `sculpt_native_pelvis` weights + live physiology drive.
        // Tighten the C1 transition cleanly inside the vestibule/glans so outer pubic,
        // thigh, labia-majora, and shaft margins never receive raw red-orange mucosa blotches,
        // while preserving true resting glans/vestibule mucosa classification (`mw > 0.18`).
        let mw = mucosa_weights[i];
        if mw > 0.08 {
            let ramp = smoothstep(0.14, 0.72, mw);
            if mw > 0.18 {
                chart = SkinChartRegion::PelvicMucosa;
            }
            let target_flush = 0.36 + 0.34 * d.perfusion;
            let target_rough = 0.36 - 0.10 * d.moisture;
            let target_moist = 0.18 + 0.72 * d.moisture;
            flush = flush * (1.0 - ramp) + target_flush.max(flush) * ramp;
            roughness = (roughness * (1.0 - ramp) + target_rough * ramp).clamp(0.18, 0.90);
            moisture = moisture * (1.0 - ramp) + target_moist.max(moisture) * ramp;
        }

        out.push(SkinSurfaceMask {
            chart,
            living_region,
            melanin: melanin.clamp(0.0, 1.0),
            flush: flush.clamp(0.0, 1.0),
            roughness: roughness.clamp(0.12, 0.95),
            moisture: moisture.clamp(0.0, 1.0),
            microcavity,
        });
    }
    out
}

/// Canonical male control-cage topology (positions, polys, bones, weights, uvs)
/// generated once from `BaseCage::builtin_ref()` for `FastSubdStencil::builtin_male()`.
pub(crate) fn canonical_male_cage_topology() -> (
    usize,
    Vec<Vec<u32>>,
    Vec<[u8; 4]>,
    Vec<[f32; 4]>,
) {
    let cage = BaseCage::builtin_ref();
    let mut base_pos = cage.rest_positions.clone();
    let mut base_polys = cage.polys.clone();
    let mut base_bones = cage.bones.clone();
    let mut base_weights = cage.weights.clone();
    let h_base = cage.height;
    let crotch_base = cage.crotch_y;
    let sc_base = h_base / 1.72;
    let mut base_uvs = compute_base_uvs(&base_pos, h_base, crotch_base, sc_base);
    let pel_z_base = {
        let (mut zmin, mut zmax) = (f32::MAX, f32::MIN);
        for p in &base_pos {
            if p.x.abs() < 0.015 && (p.y - crotch_base).abs() < 0.025 {
                zmin = zmin.min(p.z);
                zmax = zmax.max(p.z);
            }
        }
        if zmax > zmin { 0.5 * (zmin + zmax) } else { 0.0 }
    };
    let _ = crate::pelvic_sculpt::extrude_male_genitalia(
        &mut base_pos,
        &mut base_polys,
        &mut base_bones,
        &mut base_weights,
        &mut base_uvs,
        crotch_base,
        pel_z_base,
        sc_base,
        &PelvicTissueDrive::default(),
        PelvicAnatomyParams::default(),
    );
    (base_pos.len(), base_polys, base_bones, base_weights)
}

/// Canonical female all-quad vulvar control-cage topology generated once from
/// `BaseCage::builtin_ref()` for `FastSubdStencil::builtin_female()`.
pub(crate) fn canonical_female_cage_topology() -> (
    usize,
    Vec<Vec<u32>>,
    Vec<[u8; 4]>,
    Vec<[f32; 4]>,
) {
    let cage = BaseCage::builtin_ref();
    let mut base_pos = cage.rest_positions.clone();
    let mut base_polys = cage.polys.clone();
    let mut base_bones = cage.bones.clone();
    let mut base_weights = cage.weights.clone();
    let h_base = cage.height;
    let crotch_base = cage.crotch_y;
    let sc_base = h_base / 1.72;
    let mut base_uvs = compute_base_uvs(&base_pos, h_base, crotch_base, sc_base);
    let pel_z_base = {
        let (mut zmin, mut zmax) = (f32::MAX, f32::MIN);
        for p in &base_pos {
            if p.x.abs() < 0.015 && (p.y - crotch_base).abs() < 0.025 {
                zmin = zmin.min(p.z);
                zmax = zmax.max(p.z);
            }
        }
        if zmax > zmin { 0.5 * (zmin + zmax) } else { 0.0 }
    };
    let _ = crate::pelvic_sculpt::sculpt_female_cage_topology(
        &mut base_pos,
        &mut base_polys,
        &mut base_bones,
        &mut base_weights,
        &mut base_uvs,
        crotch_base,
        pel_z_base,
        sc_base,
        &PelvicTissueDrive::default(),
        PelvicAnatomyParams::default(),
    );
    (base_pos.len(), base_polys, base_bones, base_weights)
}

#[derive(Clone, Copy, Debug)]
struct DualQuat {
    qr: Vec4,
    qd: Vec4,
    t: Vec3,
}

impl DualQuat {
    const IDENTITY: Self = Self {
        qr: Vec4::W,
        qd: Vec4::ZERO,
        t: Vec3::ZERO,
    };

    #[inline]
    fn from_rot_trans(qr: Quat, t: Vec3) -> Self {
        let qd = Vec4::new(
            0.5 * (t.x * qr.w + t.y * qr.z - t.z * qr.y),
            0.5 * (-t.x * qr.z + t.y * qr.w + t.z * qr.x),
            0.5 * (t.x * qr.y - t.y * qr.x + t.z * qr.w),
            0.5 * (-t.x * qr.x - t.y * qr.y - t.z * qr.z),
        );
        Self {
            qr: Vec4::from(qr),
            qd,
            t,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct HipPsdState {
    flex_l: f32,
    flex_r: f32,
    abduct_l: f32,
    abduct_r: f32,
    pelvis_q: Quat,
    hip_y: f32,
    sc: f32,
}

impl HipPsdState {
    #[inline]
    fn from_pose(rest_heads: &[Vec3; BONE_COUNT], pose: &HumanPose) -> Self {
        let dir_l = pose.local_rot[HumanBone::ThighL as usize] * Vec3::NEG_Y;
        let dir_r = pose.local_rot[HumanBone::ThighR as usize] * Vec3::NEG_Y;
        let flex_l = dir_l.z.max(0.0);
        let flex_r = dir_r.z.max(0.0);
        let abduct_l = dir_l.x.max(0.0);
        let abduct_r = (-dir_r.x).max(0.0);
        let hip_y = rest_heads[HumanBone::Pelvis as usize].y;
        let sc = (hip_y / 0.88).clamp(0.65, 1.35);
        Self {
            flex_l,
            flex_r,
            abduct_l,
            abduct_r,
            pelvis_q: pose.local_rot[HumanBone::Pelvis as usize].normalize(),
            hip_y,
            sc,
        }
    }
}

#[inline]
fn compute_bone_dqs(
    rest_heads: &[Vec3; BONE_COUNT],
    parents: &[Option<u8>; BONE_COUNT],
    pose: &HumanPose,
) -> ([DualQuat; BONE_COUNT], [Mat3; BONE_COUNT]) {
    let mut world_q = [Quat::IDENTITY; BONE_COUNT];
    let mut world_p = [Vec3::ZERO; BONE_COUNT];
    let mut dqs = [DualQuat::IDENTITY; BONE_COUNT];
    let mut mats = [Mat3::IDENTITY; BONE_COUNT];
    for i in 0..BONE_COUNT {
        if let Some(par) = parents[i] {
            let p = par as usize;
            world_q[i] = (world_q[p] * pose.local_rot[i]).normalize();
            world_p[i] = world_p[p] + world_q[p] * (rest_heads[i] - rest_heads[p]);
        } else {
            world_q[i] = pose.local_rot[i].normalize();
            world_p[i] = rest_heads[i] + pose.root_offset;
        }
        let m = Mat3::from_quat(world_q[i]);
        let t = world_p[i] - m * rest_heads[i];
        dqs[i] = DualQuat::from_rot_trans(world_q[i], t);
        mats[i] = m;
    }
    (dqs, mats)
}

#[inline(always)]
fn apply_hanging_pelvic_clearance_psd(
    p0: Vec3,
    w_pel: f32,
    hip_psd: &HipPsdState,
    p: &mut Vec3,
) {
    let max_flex = hip_psd.flex_l.max(hip_psd.flex_r);
    if max_flex <= 1e-4 || w_pel <= 0.65 {
        return;
    }
    let sc = hip_psd.sc;
    // Strictly below Female vulvar floor (`p0.y < hip_y - 0.096 * sc`, since Female
    // vulvar cushions stay above `crotch_y - 0.002 ≈ hip_y - 0.097`) so Female has
    // 0.000000 mm effect while Male hanging scrotum & flaccid shaft smoothly clear
    // advancing inner thighs in Walk/Run/DeepSquat/HighLegLift with ZERO lateral crush:
    // - Single-leg flexion (`Walk`/`Run`/`HighLegLift`, `sym_flex == 0`): gentle lateral
    //   cradle away from the raised thigh + forward glide (`tuck_x <= 8%`).
    // - Bilateral deep flexion (`DeepSquat`, `sym_flex > 0`): gentle inferior-anterior
    //   cradle hang (`-Y` below the horizontal flexed thighs -> `∂y'/∂y >= 1.0`, ZERO
    //   vertical compression, ZERO blue strain tip, ZERO thigh intersection!).
    if p0.y >= hip_psd.hip_y - 0.097 * sc || p0.z <= -0.014 * sc || p0.x.abs() >= 0.064 * sc {
        return;
    }
    // Widen & soften the anterior/lateral clearance ramps across the scrotal neck
    // while keeping Female vulvar floor at 0.000000 mm effect.
    // WB2: ZERO negative `tuck_x` inward crush so the Male penoscrotal plinth is NEVER
    // pinched laterally during Walk, Run, DeepSquat, or HighLegLift; pure volume-preserving
    // lateral cradle (`asym_x`) + anterior glide (`fwd_z`) clears swinging thighs cleanly!
    let below = smoothstep(hip_psd.hip_y - 0.097 * sc, hip_psd.hip_y - 0.156 * sc, p0.y);
    let ant_w = smoothstep(-0.016 * sc, 0.040 * sc, p0.z);
    let mid_w = 1.0 - smoothstep(0.036 * sc, 0.072 * sc, p0.x.abs());
    let pel_w = smoothstep(0.55, 0.96, w_pel);
    let gate = below * ant_w * mid_w * pel_w;
    if gate > 1e-4 {
        let sym_flex = hip_psd.flex_l.min(hip_psd.flex_r);
        let asym_flex = (max_flex - sym_flex).max(0.0);
        let diff_flex = hip_psd.flex_r - hip_psd.flex_l;
        // Strictly volume-preserving lateral cradle & anterior glide with ZERO inward pinch.
        let asym_x = diff_flex.signum() * smoothstep(0.0, 0.35, diff_flex.abs()) * 0.0110 * sc;
        let shift_y = (0.0012 * asym_flex - 0.0095 * sym_flex) * sc;
        let fwd_z = (0.0185 * asym_flex + 0.0120 * sym_flex) * sc;
        let local_shift = vec3(asym_x, shift_y, fwd_z) * gate;
        *p += hip_psd.pelvis_q * local_shift;
    }
}

#[inline(always)]
fn skin_vertex_dqs_psd(
    p0: Vec3,
    n0: Vec3,
    ids: [u8; 4],
    ws: [f32; 4],
    dqs: &[DualQuat; BONE_COUNT],
    mats: &[Mat3; BONE_COUNT],
    hip_psd: &HipPsdState,
) -> (Vec3, Vec3) {
    // Physics-floor fast path: single-bone vertices (~65% of mesh) execute direct
    // precomputed Mat3 FMA (`m * p0 + t`, `m * n0`) — skipping dual-quat blending,
    // sqrt, and quaternion cross-products.
    let bi0 = ids[0] as usize;
    if ws[1] == 0.0 {
        let m = mats[bi0];
        let t = dqs[bi0].t;
        let mut p = m * p0 + t;
        if bi0 == HumanBone::Pelvis as usize {
            apply_hanging_pelvic_clearance_psd(p0, 1.0, hip_psd, &mut p);
        }
        return (p, m * n0);
    }

    let dq0 = dqs[bi0];
    let ref_q = dq0.qr;
    let w0 = ws[0];
    let mut qr = ref_q * w0;
    let mut qd = dq0.qd * w0;
    let mut w_pel = if ids[0] == HumanBone::Pelvis as u8 { w0 } else { 0.0 };
    let mut w_tl = if ids[0] == HumanBone::ThighL as u8 { w0 } else { 0.0 };
    let mut w_tr = if ids[0] == HumanBone::ThighR as u8 { w0 } else { 0.0 };

    for k in 1..4 {
        let w = ws[k];
        if w <= 0.0 {
            break;
        }
        let bi = ids[k] as usize;
        if bi == HumanBone::Pelvis as usize {
            w_pel = w;
        } else if bi == HumanBone::ThighL as usize {
            w_tl = w;
        } else if bi == HumanBone::ThighR as usize {
            w_tr = w;
        }
        let dq = dqs[bi];
        let s = if ref_q.dot(dq.qr) < 0.0 { -w } else { w };
        qr += dq.qr * s;
        qd += dq.qd * s;
    }

    let len_sq = qr.length_squared();
    let (mut p, n) = if len_sq > 1e-12 {
        let inv_len = len_sq.sqrt().recip();
        qr *= inv_len;
        qd *= inv_len;
        // Kavan (2008) orthogonal projection: ensures exact unit dual-quaternion (`qr · qd = 0`).
        qd -= qr * qr.dot(qd);
        let qv = qr.truncate();
        let qdv = qd.truncate();
        let t = (qdv * qr.w - qv * qd.w + qv.cross(qdv)) * 2.0;
        let q_rot = Quat::from_vec4(qr);
        (q_rot * p0 + t, q_rot * n0)
    } else {
        (p0, n0)
    };

    // Analytical volume-preserving inguinal & gluteal PSD corrective:
    // prevents deep hip flexion (>60 deg) and abduction from pinching the groin crease,
    // while keeping the anterior inguinal fold cleanly concave (NO pointed lateral wings
    // in DeepSquat!).
    if w_pel > 0.04 && (w_tl > 0.04 || w_tr > 0.04) {
        let blend_l = 4.0 * w_pel * w_tl;
        let blend_r = 4.0 * w_pel * w_tr;
        let flex_drive = blend_l * hip_psd.flex_l * hip_psd.flex_l
            + blend_r * hip_psd.flex_r * hip_psd.flex_r;
        let abd_drive = blend_l * hip_psd.abduct_l + blend_r * hip_psd.abduct_r;
        let lat_gate = smoothstep(0.048 * hip_psd.sc, 0.098 * hip_psd.sc, p0.x.abs());
        if lat_gate > 1e-4 && flex_drive > 1e-4 && p0.y < hip_psd.hip_y + 0.05 * hip_psd.sc {
            let ant = smoothstep(0.005 * hip_psd.sc, 0.055 * hip_psd.sc, p0.z);
            let post = smoothstep(0.015 * hip_psd.sc, -0.055 * hip_psd.sc, p0.z);
            let side_x = if p0.x >= 0.0 { 1.0 } else { -1.0 };
            let local_push = vec3(
                side_x * 0.0015 * ant * flex_drive,
                0.0032 * ant * flex_drive - 0.0045 * post * flex_drive,
                0.0028 * ant * flex_drive - 0.0075 * post * flex_drive,
            ) * (hip_psd.sc * lat_gate);
            p += hip_psd.pelvis_q * local_push;
        }
        // Soft-tissue medial-thigh lateral compliance during hip flexion (`Run`/`DeepSquat`):
        // gently yields the medial thigh-pelvis blend skirt outward around the midline so
        // the scrotum clears cleanly on both MuscularMale and LeanMale without `-44%` crush!
        let sym_flex = hip_psd.flex_l.min(hip_psd.flex_r);
        let any_flex = hip_psd.flex_l.max(hip_psd.flex_r);
        if any_flex > 0.20 && p0.y < hip_psd.hip_y - 0.080 * hip_psd.sc && p0.z > -0.075 * hip_psd.sc {
            let ax = p0.x.abs();
            let med_x = smoothstep(0.008 * hip_psd.sc, 0.019 * hip_psd.sc, ax)
                * (1.0 - smoothstep(0.048 * hip_psd.sc, 0.082 * hip_psd.sc, ax));
            let med_y = smoothstep(hip_psd.hip_y - 0.080 * hip_psd.sc, hip_psd.hip_y - 0.118 * hip_psd.sc, p0.y);
            let med_z = smoothstep(-0.075 * hip_psd.sc, -0.012 * hip_psd.sc, p0.z);
            let flex_side = if p0.x >= 0.0 { hip_psd.flex_l } else { hip_psd.flex_r };
            let yield_amp = 0.004 * smoothstep(0.20, 0.85, flex_side)
                + 0.013 * smoothstep(0.20, 0.85, sym_flex);
            let med_drive = (blend_l + blend_r).min(1.0);
            let w_med = med_x * med_y * med_z * med_drive;
            if w_med > 1e-4 && yield_amp > 1e-5 {
                let side_x = if p0.x >= 0.0 { 1.0 } else { -1.0 };
                let local_yield = vec3(side_x * yield_amp * hip_psd.sc, 0.0, 0.0) * w_med;
                p += hip_psd.pelvis_q * local_yield;
            }
        }
        if lat_gate > 1e-4 && abd_drive > 1e-4 {
            let side_x = if p0.x >= 0.0 { 1.0 } else { -1.0 };
            let local_abd =
                vec3(side_x * 0.003 * abd_drive, 0.003 * abd_drive, 0.0) * (hip_psd.sc * lat_gate);
            p += hip_psd.pelvis_q * local_abd;
        }
    }

    // Apply identical smooth hanging-pelvic clearance PSD on multi-bone vertices too
    // so there is ZERO discontinuity across the `ws[1] == 0.0` boundary!
    if w_pel > 0.65 {
        apply_hanging_pelvic_clearance_psd(p0, w_pel, hip_psd, &mut p);
    }

    (p, n)
}

impl GrownHuman {
    #[must_use]
    pub fn topology_stats(&self) -> MeshTopologyStats {
        let mut ec: HashMap<(u32, u32), u32> = HashMap::with_capacity(self.indices.len());
        for tri in self.indices.chunks_exact(3) {
            for k in 0..3 {
                *ec.entry(edge_key(tri[k], tri[(k + 1) % 3])).or_insert(0) += 1;
            }
        }
        let mut boundary_edges = 0usize;
        let mut non_manifold_edges = 0usize;
        for &c in ec.values() {
            if c == 1 {
                boundary_edges += 1;
            } else if c > 2 {
                non_manifold_edges += 1;
            }
        }
        MeshTopologyStats {
            vertices: self.positions.len(),
            triangles: self.indices.len() / 3,
            boundary_edges,
            non_manifold_edges,
        }
    }

    /// Zero-allocation Dual-Quaternion Skinning + analytical hip/groin PSD into
    /// caller-owned buffers `out_pos` and `out_nrm`.
    ///
    /// Performs **0 heap allocations** once `out_pos` and `out_nrm` have capacity
    /// `>= self.positions.len()`.
    pub fn pose_into(
        &self,
        pose: &HumanPose,
        out_pos: &mut Vec<Vec3>,
        out_nrm: &mut Vec<Vec3>,
    ) {
        let (dqs, mats) = compute_bone_dqs(&self.rest_heads, &self.parents, pose);
        let hip_psd = HipPsdState::from_pose(&self.rest_heads, pose);
        let n = self
            .positions
            .len()
            .min(self.normals.len())
            .min(self.bones.len())
            .min(self.weights.len());
        out_pos.resize(n, Vec3::ZERO);
        out_nrm.resize(n, Vec3::Y);

        let positions = &self.positions[..n];
        let normals = &self.normals[..n];
        let bones = &self.bones[..n];
        let weights = &self.weights[..n];
        let out_p = &mut out_pos[..n];
        let out_n = &mut out_nrm[..n];

        for i in 0..n {
            let (p, nr) = skin_vertex_dqs_psd(
                positions[i],
                normals[i],
                bones[i],
                weights[i],
                &dqs,
                &mats,
                &hip_psd,
            );
            out_p[i] = p;
            out_n[i] = nr;
        }
    }

    #[must_use]
    pub fn posed(&self, pose: &HumanPose) -> (Vec<Vec3>, Vec<Vec3>) {
        let mut pos = Vec::with_capacity(self.positions.len());
        let mut nrm = Vec::with_capacity(self.normals.len());
        self.pose_into(pose, &mut pos, &mut nrm);
        (pos, nrm)
    }

    #[must_use]
    pub fn to_obj(&self, posed_positions: Option<&[Vec3]>) -> String {
        let pts = posed_positions.unwrap_or(&self.positions);
        let mut s = String::with_capacity(pts.len() * 28 + self.indices.len() * 12);
        s.push_str("# genny-v5 all-quad watertight grown human\n");
        for p in pts {
            s.push_str(&format!("v {:.5} {:.5} {:.5}\n", p.x, p.y, p.z));
        }
        for tri in self.indices.chunks_exact(3) {
            s.push_str(&format!("f {} {} {}\n", tri[0] + 1, tri[1] + 1, tri[2] + 1));
        }
        s
    }

    /// Exports Wavefront OBJ including `v`, `vt`, `vn`, and `f v/vt/vn`.
    #[must_use]
    pub fn to_obj_with_uv(&self, posed_positions: Option<&[Vec3]>) -> String {
        let pts = posed_positions.unwrap_or(&self.positions);
        let mut s = String::with_capacity(pts.len() * 72 + self.indices.len() * 22);
        s.push_str("# genny-v5 all-quad watertight grown human (with UVs and normals)\n");
        for p in pts {
            s.push_str(&format!("v {:.5} {:.5} {:.5}\n", p.x, p.y, p.z));
        }
        for uv in &self.uvs {
            s.push_str(&format!("vt {:.5} {:.5}\n", uv[0], uv[1]));
        }
        for n in &self.normals {
            s.push_str(&format!("vn {:.5} {:.5} {:.5}\n", n.x, n.y, n.z));
        }
        for tri in self.indices.chunks_exact(3) {
            let (a, b, c) = (tri[0] + 1, tri[1] + 1, tri[2] + 1);
            s.push_str(&format!("f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n"));
        }
        s
    }

    /// Returns per-vertex 17-region `foreplay-skin` assignments for living-skin simulation.
    #[must_use]
    pub fn living_skin_regions(&self) -> Vec<SkinRegion> {
        self.skin_masks.iter().map(|m| m.living_region).collect()
    }
}
