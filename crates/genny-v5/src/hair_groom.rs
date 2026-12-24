// SPDX-License-Identifier: GPL-3.0-only

//! Wave 2 (`living-face-physics-2036`) procedural hair, eyebrow, and eyelash
//! groom bound directly to facial/scalp triangles via exact barycentric roots.
//!
//! Every strand stores `(tri_idx, u, v, normal_offset)` against the actual
//! [`GrownHuman`] triangle mesh so eyebrows and eyelashes follow facial muscle
//! deformation (`FRONTALIS`, `CORRUGATOR`, `BLINK`, `LEVATOR_PALPEBRAE`, etc.)
//! with sub-`0.1 mm` root drift and zero heap allocations per frame.

#![forbid(unsafe_code)]

use core::f32::consts::{PI, TAU};

use bevy_math::{Mat3, Quat, Vec3, vec3};

use crate::cage::GrownHuman;
use crate::face_muscles::FacialLandmarks;
use crate::glb_export::ExtraSubmesh;

/// Maximum scalp/brow/lash strand rib counts.
const BROW_RINGS: usize = 4;
const LASH_RINGS: usize = 4;
const BROW_STRANDS_PER_SIDE: usize = 72;
const UPPER_LASH_STRANDS_PER_SIDE: usize = 30;
const LOWER_LASH_STRANDS_PER_SIDE: usize = 18;

/// Natural melanin hair color presets (linear-light RGB root→tip gradients).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum HairColorPreset {
    Auburn,
    Espresso,
    HoneyBlonde,
    RavenBlack,
    Platinum,
    SilverFox,
    #[default]
    Chestnut,
}

impl HairColorPreset {
    /// All 7 built-in presets in stable order.
    pub const ALL: [Self; 7] = [
        Self::Auburn,
        Self::Espresso,
        Self::HoneyBlonde,
        Self::RavenBlack,
        Self::Platinum,
        Self::SilverFox,
        Self::Chestnut,
    ];

    /// Darker melanin-rich root color (linear-light RGB in `0..=1`).
    #[must_use]
    pub const fn root_rgb(self) -> [f32; 3] {
        match self {
            Self::Auburn => [0.16, 0.045, 0.022],
            Self::Espresso => [0.042, 0.026, 0.018],
            Self::HoneyBlonde => [0.34, 0.23, 0.105],
            Self::RavenBlack => [0.015, 0.015, 0.020],
            Self::Platinum => [0.62, 0.56, 0.44],
            Self::SilverFox => [0.28, 0.29, 0.31],
            Self::Chestnut => [0.115, 0.058, 0.030],
        }
    }

    /// Subtle sun-kissed tip color (linear-light RGB in `0..=1`).
    #[must_use]
    pub const fn tip_rgb(self) -> [f32; 3] {
        match self {
            Self::Auburn => [0.40, 0.125, 0.052],
            Self::Espresso => [0.115, 0.068, 0.042],
            Self::HoneyBlonde => [0.70, 0.50, 0.22],
            Self::RavenBlack => [0.042, 0.045, 0.062],
            Self::Platinum => [0.88, 0.84, 0.72],
            Self::SilverFox => [0.72, 0.74, 0.77],
            Self::Chestnut => [0.26, 0.135, 0.068],
        }
    }

    /// Stable lower-snake preset name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Auburn => "auburn",
            Self::Espresso => "espresso",
            Self::HoneyBlonde => "honey_blonde",
            Self::RavenBlack => "raven_black",
            Self::Platinum => "platinum",
            Self::SilverFox => "silver_fox",
            Self::Chestnut => "chestnut",
        }
    }
}

/// Procedural scalp hairstyle presets (brows & lashes are always generated).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum HairStylePreset {
    #[default]
    None,
    ShortCrop,
    BobWaves,
    LongWaves,
    SlickBack,
}

impl HairStylePreset {
    /// All 5 built-in styles in stable order.
    pub const ALL: [Self; 5] = [
        Self::None,
        Self::ShortCrop,
        Self::BobWaves,
        Self::LongWaves,
        Self::SlickBack,
    ];

    /// Stable lower-snake style name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ShortCrop => "short_crop",
            Self::BobWaves => "bob_waves",
            Self::LongWaves => "long_waves",
            Self::SlickBack => "slick_back",
        }
    }

    /// Parses a CLI hairstyle token case-insensitively.
    #[must_use]
    pub fn from_cli_name(s: &str) -> Option<Self> {
        let trimmed = s.trim();
        if trimmed.eq_ignore_ascii_case("none") {
            Some(Self::None)
        } else if trimmed.eq_ignore_ascii_case("short_crop") {
            Some(Self::ShortCrop)
        } else if trimmed.eq_ignore_ascii_case("bob_waves") {
            Some(Self::BobWaves)
        } else if trimmed.eq_ignore_ascii_case("long_waves") {
            Some(Self::LongWaves)
        } else if trimmed.eq_ignore_ascii_case("slick_back") {
            Some(Self::SlickBack)
        } else {
            None
        }
    }
}

/// Reusable posed groom mesh buffer (double-sided tapered quad-strip ribbons).
#[derive(Clone, Debug, Default)]
pub struct HairMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub colors: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

impl HairMesh {
    /// Borrows this mesh buffer as a glTF-exportable [`ExtraSubmesh`].
    #[must_use]
    pub fn to_extra_submesh<'a>(&'a self, name: &'a str, roughness: f32) -> ExtraSubmesh<'a> {
        let clean_rough = if roughness.is_finite() {
            roughness.clamp(0.04, 1.0)
        } else {
            0.46
        };
        ExtraSubmesh {
            name,
            positions: &self.positions,
            normals: &self.normals,
            colors: &self.colors,
            indices: &self.indices,
            metallic: 0.0,
            roughness: clean_rough,
        }
    }
}

/// Exact barycentric surface binding to one [`GrownHuman`] triangle.
#[derive(Clone, Copy, Debug)]
struct RootAnchor {
    #[allow(dead_code)]
    tri_idx: u32,
    u: f32,
    v: f32,
    normal_offset: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StrandKind {
    Brow,
    Lash,
    Scalp,
}

#[derive(Clone, Copy, Debug)]
struct StrandRecord {
    anchor: RootAnchor,
    corners: [u32; 3],
    rest_root: Vec3,
    rest_frame_t: Mat3,
    ring_start: u32,
    ring_count: u16,
    vert_start: u32,
    gravity_flex: f32,
    #[allow(dead_code)]
    kind: StrandKind,
}

/// Precomputed anatomical eyebrow, eyelash, and scalp hair groom bound to the
/// actual surface triangles of a [`GrownHuman`].
#[derive(Clone, Debug)]
pub struct FaceAndScalpGroom {
    style: HairStylePreset,
    color: HairColorPreset,
    scale: f32,
    brow_count: usize,
    lash_count: usize,
    scalp_count: usize,
    strands: Vec<StrandRecord>,
    /// Per-ring offset relative to `rest_root` in rest world coordinates.
    ring_offsets: Vec<Vec3>,
    /// Per-ring half-width side vector in rest world coordinates.
    ring_half_sides: Vec<Vec3>,
    /// Per-ring outward unit ribbon normal in rest world coordinates.
    ring_normals: Vec<Vec3>,
    /// Per-ring normalized arc fraction `[0..=1]` for gravity swing.
    ring_t: Vec<f32>,
    /// Static vertex colors matching vertex layout.
    colors: Vec<[f32; 3]>,
    /// Static triangle indices (double-sided front+back quads).
    indices: Vec<u32>,
    vertex_count: usize,
}

impl FaceAndScalpGroom {
    /// Builds a complete groom (eyebrows + eyelashes + optional scalp hair)
    /// bound to the actual head/face triangles of `human`.
    #[must_use]
    pub fn build(
        human: &GrownHuman,
        lm: &FacialLandmarks,
        style: HairStylePreset,
        color: HairColorPreset,
    ) -> Self {
        let rest_pos = if human.rest_positions.len() == human.positions.len()
            && !human.rest_positions.is_empty()
        {
            &human.rest_positions
        } else {
            &human.positions
        };

        let sc = if lm.scale.is_finite() && lm.scale > 0.2 {
            lm.scale
        } else {
            1.0
        };

        let head = HeadSurface::from_human(rest_pos, &human.indices, lm, sc);
        let mut builder = GroomBuilder::new(sc, color);

        // 1. Eyebrows (always generated).
        let brow_count = build_eyebrows(&head, lm, sc, color, &mut builder);

        // 2. Eyelashes (always generated).
        let lash_count = build_eyelashes(&head, lm, sc, color, &mut builder);

        // 3. Scalp hair (optional by preset).
        let scalp_count = build_scalp_hair(&head, lm, sc, style, color, &mut builder);

        Self {
            style,
            color,
            scale: sc,
            brow_count,
            lash_count,
            scalp_count,
            strands: builder.strands,
            ring_offsets: builder.ring_offsets,
            ring_half_sides: builder.ring_half_sides,
            ring_normals: builder.ring_normals,
            ring_t: builder.ring_t,
            colors: builder.colors,
            indices: builder.indices,
            vertex_count: builder.vertex_count,
        }
    }

    #[inline]
    #[must_use]
    pub fn style(&self) -> HairStylePreset {
        self.style
    }

    #[inline]
    #[must_use]
    pub fn color(&self) -> HairColorPreset {
        self.color
    }

    #[inline]
    #[must_use]
    pub fn brow_strand_count(&self) -> usize {
        self.brow_count
    }

    #[inline]
    #[must_use]
    pub fn lash_strand_count(&self) -> usize {
        self.lash_count
    }

    #[inline]
    #[must_use]
    pub fn scalp_strand_count(&self) -> usize {
        self.scalp_count
    }

    #[inline]
    #[must_use]
    pub fn total_strand_count(&self) -> usize {
        self.brow_count + self.lash_count + self.scalp_count
    }

    /// Allocates a reusable [`HairMesh`] sized exactly for this groom so
    /// subsequent [`Self::pose_into`] calls perform zero heap allocations.
    #[must_use]
    pub fn empty_mesh(&self) -> HairMesh {
        HairMesh {
            positions: vec![Vec3::ZERO; self.vertex_count],
            normals: vec![Vec3::Y; self.vertex_count],
            colors: self.colors.clone(),
            indices: self.indices.clone(),
        }
    }

    /// Poses every brow, lash, and scalp strand into `out` using exact
    /// barycentric triangle-frame transport (`zero` heap allocations when
    /// `out` comes from [`Self::empty_mesh`]).
    pub fn pose_into(
        &self,
        posed_positions: &[Vec3],
        _posed_normals: &[Vec3],
        head_rotation: Quat,
        out: &mut HairMesh,
    ) {
        let nv = self.vertex_count;
        if out.positions.len() != nv {
            out.positions.resize(nv, Vec3::ZERO);
        }
        if out.normals.len() != nv {
            out.normals.resize(nv, Vec3::Y);
        }
        if out.colors.len() != self.colors.len() {
            out.colors.clear();
            out.colors.extend_from_slice(&self.colors);
        }
        if out.indices.len() != self.indices.len() {
            out.indices.clear();
            out.indices.extend_from_slice(&self.indices);
        }

        // Subtle gravity swing on scalp tips when head tilts/nods.
        let clean_q = if head_rotation.is_finite() && head_rotation.length_squared() > 1e-6 {
            head_rotation.normalize()
        } else {
            Quat::IDENTITY
        };
        let grav_local = clean_q.inverse() * Vec3::NEG_Y;
        let grav_delta = grav_local - Vec3::NEG_Y;
        let swing_amp = 0.022 * self.scale;
        let has_swing = grav_delta.length_squared() > 1e-8;
        let swing_vec = grav_delta * swing_amp;

        for s in &self.strands {
            let (posed_root, posed_frame) =
                match eval_triangle_frame(posed_positions, s.corners, s.anchor) {
                    Some(v) => v,
                    None => continue,
                };
            let rot = posed_frame * s.rest_frame_t;
            let r0 = s.ring_start as usize;
            let rc = s.ring_count as usize;
            let v0 = s.vert_start as usize;
            let flex = if has_swing { s.gravity_flex } else { 0.0 };

            // Vertex layout per strand:
            //   front: v0 .. v0 + 2*rc          (pairs: left_r, right_r)
            //   back:  v0 + 2*rc .. v0 + 4*rc   (pairs: left_r, right_r)
            let back_base = v0 + 2 * rc;
            for r in 0..rc {
                let ri = r0 + r;
                let mut center = posed_root + rot * self.ring_offsets[ri];
                if flex > 0.0 {
                    let t = self.ring_t[ri];
                    center += swing_vec * (flex * t * t);
                }
                let side = rot * self.ring_half_sides[ri];
                let norm = (rot * self.ring_normals[ri]).try_normalize().unwrap_or(Vec3::Z);
                let left = center + side;
                let right = center - side;

                let f_idx = v0 + 2 * r;
                let b_idx = back_base + 2 * r;
                if b_idx + 1 < nv {
                    out.positions[f_idx] = left;
                    out.positions[f_idx + 1] = right;
                    out.normals[f_idx] = norm;
                    out.normals[f_idx + 1] = norm;

                    out.positions[b_idx] = left;
                    out.positions[b_idx + 1] = right;
                    out.normals[b_idx] = -norm;
                    out.normals[b_idx + 1] = -norm;
                }
            }
        }
    }

    /// Returns the maximum distance (in meters) between any posed strand's
    /// actual mesh root midpoint and its exact barycentric surface anchor.
    #[must_use]
    pub fn max_root_drift_m(&self, posed_positions: &[Vec3], posed_mesh: &HairMesh) -> f32 {
        let mut max_drift = 0.0f32;
        for s in &self.strands {
            let Some((expected_root, _)) =
                eval_triangle_frame(posed_positions, s.corners, s.anchor)
            else {
                continue;
            };
            let v0 = s.vert_start as usize;
            let Some(&pl) = posed_mesh.positions.get(v0) else {
                continue;
            };
            let Some(&pr) = posed_mesh.positions.get(v0 + 1) else {
                continue;
            };
            let actual_root = 0.5 * (pl + pr);
            let d = actual_root.distance(expected_root);
            if d.is_finite() && d > max_drift {
                max_drift = d;
            }
        }
        max_drift
    }

    /// Returns the average Y coordinate of all eyebrow root vertices in `posed_mesh`.
    /// Useful for diagnostics and animation verification.
    #[must_use]
    pub fn mean_brow_root_y(&self, posed_mesh: &HairMesh) -> f32 {
        let mut sum = 0.0f32;
        let mut n = 0usize;
        for s in &self.strands {
            if s.kind != StrandKind::Brow {
                continue;
            }
            let v0 = s.vert_start as usize;
            if let (Some(&pl), Some(&pr)) = (posed_mesh.positions.get(v0), posed_mesh.positions.get(v0 + 1)) {
                sum += 0.5 * (pl.y + pr.y);
                n += 1;
            }
        }
        if n > 0 { sum / n as f32 } else { 0.0 }
    }

    /// Returns the average Y coordinate of upper eyelash root vertices in `posed_mesh`.
    /// `side_sign`: `> 0.0` for left eye (`+X`), `< 0.0` for right eye (`-X`).
    #[must_use]
    pub fn mean_upper_lash_root_y(&self, posed_mesh: &HairMesh, side_sign: f32) -> f32 {
        let mut sum = 0.0f32;
        let mut n = 0usize;
        for s in &self.strands {
            if s.kind != StrandKind::Lash || s.rest_root.x * side_sign <= 0.0 {
                continue;
            }
            let v0 = s.vert_start as usize;
            if let (Some(&pl), Some(&pr)) = (posed_mesh.positions.get(v0), posed_mesh.positions.get(v0 + 1)) {
                let root = 0.5 * (pl + pr);
                // Upper lashes sit above the eye centerline compared to lower lashes.
                let is_upper = self
                    .ring_normals
                    .get(s.ring_start as usize)
                    .map(|rn| {
                        let tip_dy = self
                            .ring_offsets
                            .get(s.ring_start as usize + s.ring_count as usize - 1)
                            .map_or(0.0, |o| o.y);
                        tip_dy >= 0.0 || rn.y >= 0.0
                    })
                    .unwrap_or(false);
                if is_upper {
                    sum += root.y;
                    n += 1;
                }
            }
        }
        if n > 0 { sum / n as f32 } else { 0.0 }
    }
}

// ============================================================================
// Head Surface ROI, Skull Ellipsoid & Exact Barycentric Projection
// ============================================================================

#[derive(Clone, Copy)]
struct HeadTri {
    tri_idx: u32,
    corners: [u32; 3],
    a: Vec3,
    b: Vec3,
    c: Vec3,
    normal: Vec3,
    min: Vec3,
    max: Vec3,
}

struct HeadSurface {
    tris: Vec<HeadTri>,
    skull_center: Vec3,
    skull_radii: Vec3,
    head_top_y: f32,
    head_back_z: f32,
    head_front_z: f32,
    head_half_w: f32,
}

impl HeadSurface {
    fn from_human(pos: &[Vec3], indices: &[u32], lm: &FacialLandmarks, sc: f32) -> Self {
        let roi_y_min = lm.mouth_center.y - 0.04 * sc;
        let eye_y = 0.5 * (lm.eye_center_l.y + lm.eye_center_r.y);

        let mut tris = Vec::with_capacity(6000);
        let mut cr_min = Vec3::splat(f32::INFINITY);
        let mut cr_max = Vec3::splat(f32::NEG_INFINITY);
        let mut cranial_y_min = eye_y - 0.015 * sc;

        for (ti, tri) in indices.chunks_exact(3).enumerate() {
            let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let (Some(&a), Some(&b), Some(&c)) = (pos.get(ia), pos.get(ib), pos.get(ic)) else {
                continue;
            };
            if !(a.is_finite() && b.is_finite() && c.is_finite()) {
                continue;
            }
            if a.y < roi_y_min && b.y < roi_y_min && c.y < roi_y_min {
                continue;
            }
            let Some(normal) = (b - a).cross(c - a).try_normalize() else {
                continue;
            };
            let tmin = a.min(b).min(c);
            let tmax = a.max(b).max(c);
            tris.push(HeadTri {
                tri_idx: ti as u32,
                corners: [tri[0], tri[1], tri[2]],
                a,
                b,
                c,
                normal,
                min: tmin,
                max: tmax,
            });
            for p in [a, b, c] {
                if p.y >= cranial_y_min && p.x.abs() < 0.14 * sc {
                    cr_min = cr_min.min(p);
                    cr_max = cr_max.max(p);
                }
            }
        }

        if !cr_min.is_finite() || !cr_max.is_finite() {
            cranial_y_min = eye_y;
            cr_min = vec3(-0.075 * sc, cranial_y_min, lm.jaw_hinge.z - 0.105 * sc);
            cr_max = vec3(0.075 * sc, eye_y + 0.125 * sc, lm.nose_tip.z);
        }

        let head_half_w = (0.5 * (cr_max.x - cr_min.x)).clamp(0.064 * sc, 0.102 * sc);
        let head_top_y = cr_max.y.max(lm.brow_y + 0.085 * sc);
        let head_back_z = cr_min.z.min(lm.jaw_hinge.z - 0.080 * sc);
        let head_front_z = cr_max.z.max(lm.nose_tip.z - 0.01 * sc);
        let skull_cx = 0.5 * (cr_min.x + cr_max.x);
        let skull_ry = (0.5 * (head_top_y - (eye_y - 0.030 * sc))).clamp(0.072 * sc, 0.120 * sc);
        let skull_cy = head_top_y - skull_ry;
        let skull_rz = (0.5 * (head_front_z - head_back_z) * 0.94).clamp(0.082 * sc, 0.125 * sc);
        let skull_cz = head_back_z + skull_rz * 1.02;

        Self {
            tris,
            skull_center: vec3(skull_cx, skull_cy, skull_cz),
            skull_radii: vec3(head_half_w * 0.96, skull_ry, skull_rz),
            head_top_y,
            head_back_z,
            head_front_z,
            head_half_w,
        }
    }

    /// Casts a ray from `origin` along `dir` (unit) and returns the closest hit
    /// triangle whose outward normal opposes the ray (`n.dot(-dir) > min_facing`).
    fn raycast_outer(
        &self,
        origin: Vec3,
        dir: Vec3,
        min_facing: f32,
        max_dist: f32,
    ) -> Option<(HeadTri, f32, f32, Vec3, f32)> {
        let inv_dir = vec3(
            if dir.x.abs() > 1e-8 { 1.0 / dir.x } else { f32::INFINITY },
            if dir.y.abs() > 1e-8 { 1.0 / dir.y } else { f32::INFINITY },
            if dir.z.abs() > 1e-8 { 1.0 / dir.z } else { f32::INFINITY },
        );
        let mut best_t = max_dist;
        let mut best: Option<(HeadTri, f32, f32, Vec3, f32)> = None;
        for &ht in &self.tris {
            if ht.normal.dot(-dir) < min_facing {
                continue;
            }
            if !ray_aabb_hit(origin, inv_dir, ht.min, ht.max, best_t) {
                continue;
            }
            if let Some((t, u, v)) = ray_triangle_intersect(origin, dir, ht.a, ht.b, ht.c)
                && t >= 0.0
                && t < best_t
            {
                let (cu, cv) = clamp_bary_uv(u, v);
                let cw = 1.0 - cu - cv;
                let hit = ht.a * cw + ht.b * cu + ht.c * cv;
                best_t = t;
                best = Some((ht, cu, cv, hit, t));
            }
        }
        best
    }

    /// Projects `target` along `-out_dir` via raycast first, falling back to
    /// nearest front-facing surface triangle.
    fn project_surface(
        &self,
        target: Vec3,
        out_dir: Vec3,
        ray_pad: f32,
        min_facing: f32,
        normal_offset: f32,
    ) -> Option<(RootAnchor, HeadTri, Vec3)> {
        let dir_n = out_dir.try_normalize().unwrap_or(Vec3::Z);
        if let Some((ht, u, v, hit, _)) =
            self.raycast_outer(target + dir_n * ray_pad, -dir_n, min_facing, ray_pad * 3.0)
        {
            let anchor = RootAnchor {
                tri_idx: ht.tri_idx,
                u,
                v,
                normal_offset,
            };
            let rest_root = hit + ht.normal * normal_offset;
            return Some((anchor, ht, rest_root));
        }

        // Fallback: closest front-facing triangle with slight facing preference.
        let mut best_score = f32::INFINITY;
        let mut best: Option<(HeadTri, f32, f32, Vec3)> = None;
        for &ht in &self.tris {
            let facing = ht.normal.dot(dir_n);
            if facing < 0.05 {
                continue;
            }
            // Fast AABB rejection.
            let dx = if target.x < ht.min.x {
                ht.min.x - target.x
            } else if target.x > ht.max.x {
                target.x - ht.max.x
            } else {
                0.0
            };
            let dy = if target.y < ht.min.y {
                ht.min.y - target.y
            } else if target.y > ht.max.y {
                target.y - ht.max.y
            } else {
                0.0
            };
            let dz = if target.z < ht.min.z {
                ht.min.z - target.z
            } else if target.z > ht.max.z {
                target.z - ht.max.z
            } else {
                0.0
            };
            let box_d2 = dx * dx + dy * dy + dz * dz;
            if box_d2 > best_score {
                continue;
            }
            let (cp, u, v) = closest_point_on_triangle(target, ht.a, ht.b, ht.c);
            let d2 = cp.distance_squared(target);
            let score = d2 + (1.0 - facing.clamp(0.0, 1.0)) * 2.5e-5;
            if score < best_score {
                best_score = score;
                best = Some((ht, u, v, cp));
            }
        }
        best.map(|(ht, u, v, cp)| {
            let anchor = RootAnchor {
                tri_idx: ht.tri_idx,
                u,
                v,
                normal_offset,
            };
            (anchor, ht, cp + ht.normal * normal_offset)
        })
    }

    /// Ensures a scalp control point stays outside the cranial ellipsoid and
    /// clear of the anterior face/cheek volume with a style-aware smooth ramp.
    fn push_outside_skull_and_face(
        &self,
        mut p: Vec3,
        lm: &FacialLandmarks,
        sc: f32,
        clearance: f32,
        style: HairStylePreset,
    ) -> Vec3 {
        let r = self.skull_radii + Vec3::splat(clearance);
        let rel = (p - self.skull_center) / r.max(Vec3::splat(1e-4));
        let d2 = rel.length_squared();
        if d2 < 1.0 && d2 > 1e-8 {
            let inv_d = 1.0 / d2.sqrt();
            p = self.skull_center + rel * inv_d * r;
        }

        // Style-aware keepout corridor:
        // - LongWaves/BobWaves start smoothly above the brows with a vertical ramp
        //   so zero strands clip eyes/brows and there is no sharp temple kink.
        // - ShortCrop/SlickBack keep the keepout just above the brows so short
        //   forehead fringe hugs the upper forehead cleanly (no horizontal visor bar!).
        let face_top = match style {
            HairStylePreset::BobWaves | HairStylePreset::LongWaves => lm.brow_y + 0.036 * sc,
            HairStylePreset::ShortCrop | HairStylePreset::SlickBack | HairStylePreset::None => {
                lm.brow_y + 0.015 * sc
            }
        };
        let face_bot = lm.chin_y - 0.025 * sc;
        if p.y < face_top && p.y > face_bot && p.z > lm.jaw_hinge.z + 0.008 * sc {
            let min_side_x = (self.head_half_w * 0.96).max(0.072 * sc) + clearance;
            if p.x.abs() < min_side_x {
                let sign = if p.x >= 0.0 { 1.0 } else { -1.0 };
                let z_depth = smoothstep(lm.jaw_hinge.z + 0.008 * sc, lm.nose_tip.z - 0.032 * sc, p.z);
                let y_blend = match style {
                    HairStylePreset::BobWaves | HairStylePreset::LongWaves => {
                        1.0 - smoothstep(face_top - 0.012 * sc, face_top, p.y)
                    }
                    HairStylePreset::ShortCrop | HairStylePreset::SlickBack | HairStylePreset::None => 1.0,
                };
                p.x = sign * lerp(p.x.abs(), min_side_x, z_depth * y_blend);
            }
        }

        // Gentle shoulder/neck cylinder clearance for LongWaves / BobWaves.
        if p.y < lm.chin_y - 0.015 * sc {
            let neck_cz = lm.jaw_hinge.z - 0.028 * sc;
            let drop = (lm.chin_y - 0.015 * sc - p.y).max(0.0);
            let neck_r = (0.056 * sc + drop * 0.28).min(0.115 * sc) + clearance;
            let dx = p.x - self.skull_center.x;
            let dz = p.z - neck_cz;
            let hr2 = dx * dx + dz * dz;
            if hr2 < neck_r * neck_r && hr2 > 1e-8 {
                let hr = hr2.sqrt();
                let k = neck_r / hr;
                p.x = self.skull_center.x + dx * k;
                p.z = neck_cz + dz * k;
            }
        }
        p
    }
}

// ============================================================================
// Strand Builder
// ============================================================================

struct GroomBuilder {
    scale: f32,
    color: HairColorPreset,
    strands: Vec<StrandRecord>,
    ring_offsets: Vec<Vec3>,
    ring_half_sides: Vec<Vec3>,
    ring_normals: Vec<Vec3>,
    ring_t: Vec<f32>,
    colors: Vec<[f32; 3]>,
    indices: Vec<u32>,
    vertex_count: usize,
}

impl GroomBuilder {
    fn new(scale: f32, color: HairColorPreset) -> Self {
        Self {
            scale,
            color,
            strands: Vec::with_capacity(768),
            ring_offsets: Vec::with_capacity(4400),
            ring_half_sides: Vec::with_capacity(4400),
            ring_normals: Vec::with_capacity(4400),
            ring_t: Vec::with_capacity(4400),
            colors: Vec::with_capacity(18_000),
            indices: Vec::with_capacity(46_000),
            vertex_count: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_ribbon(
        &mut self,
        anchor: RootAnchor,
        ht: HeadTri,
        rest_root: Vec3,
        pts: &[Vec3],
        half_widths: &[f32],
        ribbon_normals: &[Vec3],
        ring_colors: &[[f32; 3]],
        gravity_flex: f32,
        kind: StrandKind,
    ) {
        let rc = pts.len();
        if rc < 2
            || half_widths.len() != rc
            || ribbon_normals.len() != rc
            || ring_colors.len() != rc
        {
            return;
        }
        let Some(rest_frame) = triangle_orthonormal_frame(ht.a, ht.b, ht.c) else {
            return;
        };

        let ring_start = self.ring_offsets.len() as u32;
        let vert_start = self.vertex_count as u32;
        let inv_last = 1.0 / (rc - 1) as f32;

        for r in 0..rc {
            let tang = if r == 0 {
                (pts[1] - pts[0]).try_normalize().unwrap_or(Vec3::Y)
            } else if r + 1 == rc {
                (pts[r] - pts[r - 1]).try_normalize().unwrap_or(Vec3::Y)
            } else {
                (pts[r + 1] - pts[r - 1]).try_normalize().unwrap_or(Vec3::Y)
            };
            let n = ribbon_normals[r].try_normalize().unwrap_or(ht.normal);
            let side_dir = n
                .cross(tang)
                .try_normalize()
                .or_else(|| tang.any_orthonormal_vector().try_normalize())
                .unwrap_or(Vec3::X);
            let clean_n = tang.cross(side_dir).try_normalize().unwrap_or(n);
            let offset = if r == 0 { Vec3::ZERO } else { pts[r] - rest_root };

            self.ring_offsets.push(offset);
            self.ring_half_sides.push(side_dir * half_widths[r]);
            self.ring_normals.push(clean_n);
            self.ring_t.push(r as f32 * inv_last);
        }

        // Front vertices (rc pairs) followed by back vertices (rc pairs).
        for &c in ring_colors {
            self.colors.push(c);
            self.colors.push(c);
        }
        for &c in ring_colors {
            let back_c = [c[0] * 0.86, c[1] * 0.86, c[2] * 0.86];
            self.colors.push(back_c);
            self.colors.push(back_c);
        }

        // Double-sided quad indices with outward CCW front & flipped back winding.
        let back_base = vert_start + (2 * rc) as u32;
        for r in 0..(rc - 1) {
            let a = vert_start + (2 * r) as u32;
            let b = a + 1;
            let c = a + 2;
            let d = a + 3;
            self.indices.extend_from_slice(&[a, b, d, a, d, c]);

            let ba = back_base + (2 * r) as u32;
            let bb = ba + 1;
            let bc = ba + 2;
            let bd = ba + 3;
            self.indices.extend_from_slice(&[ba, bd, bb, ba, bc, bd]);
        }

        self.vertex_count += 4 * rc;
        self.strands.push(StrandRecord {
            anchor,
            corners: ht.corners,
            rest_root,
            rest_frame_t: rest_frame.transpose(),
            ring_start,
            ring_count: rc as u16,
            vert_start,
            gravity_flex,
            kind,
        });
        let _ = (self.scale, self.color);
    }
}

// ============================================================================
// 1. Eyebrows (~144 arched feathered tapered ribbons)
// ============================================================================

fn build_eyebrows(
    head: &HeadSurface,
    lm: &FacialLandmarks,
    sc: f32,
    color: HairColorPreset,
    builder: &mut GroomBuilder,
) -> usize {
    let root_c = color.root_rgb();
    let tip_c = color.tip_rgb();
    // Darken eyebrows slightly relative to scalp hair for crisp facial framing.
    let brow_base_root = scale_rgb(root_c, 0.72);
    let brow_base_tip = lerp_rgb(root_c, tip_c, 0.25);

    let mut count = 0usize;
    let mut rng = 0xB807_1001_u64;

    for side_sign in [1.0f32, -1.0f32] {
        let eye_c = if side_sign > 0.0 {
            lm.eye_center_l
        } else {
            lm.eye_center_r
        };
        let x_inner = (eye_c.x.abs() - 0.020 * sc).max(0.0085 * sc);
        let x_outer = eye_c.x.abs() + 0.0245 * sc;

        for i in 0..BROW_STRANDS_PER_SIDE {
            let u_lin = (i as f32 + 0.5) / BROW_STRANDS_PER_SIDE as f32;
            let j_u = (rand_01(&mut rng) - 0.5) * 0.022;
            let t = (u_lin + j_u).clamp(0.0, 1.0);

            // Smooth anatomical arch: gentle rise to peak around t ≈ 0.64, fine tail drop.
            let arch_y = lm.brow_y
                - 0.0012 * sc
                + 0.0068 * sc * (t * 1.15).clamp(0.0, 1.0).sin()
                - 0.0046 * sc * smoothstep(0.58, 1.0, t);

            // Vertical thickness profile: fuller medially, fine sleek tail laterally.
            let band_half_h = lerp(0.0040 * sc, 0.0011 * sc, t.powf(0.85));
            let v_norm = rand_01(&mut rng) * 2.0 - 1.0; // [-1, 1] inside brow band
            let x = side_sign * lerp(x_inner, x_outer, t);
            let y = arch_y + v_norm * band_half_h;
            let z_probe = eye_c.z + 0.015 * sc;

            // Nearly horizontal outward ray so brow roots land directly on the
            // supraorbital brow ridge at exact height `y` (never drifting onto eyelids!).
            let out_dir = vec3(side_sign * (0.10 + 0.28 * t), 0.0, 0.96).normalize();
            let Some((anchor, ht, root)) =
                head.project_surface(vec3(x, y, z_probe), out_dir, 0.032 * sc, 0.18, 0.0007 * sc)
            else {
                continue;
            };

            // Feather direction: upward medially, interlocking outward arch across body/tail.
            let arch_slope = 0.0068 * 1.15 * (t * 1.15).clamp(0.0, 1.0).cos()
                - 0.0046 * 1.6 * smoothstep(0.58, 1.0, t);
            let upward_bias = lerp(0.88, 0.10, smoothstep(0.0, 0.42, t))
                - v_norm * lerp(0.05, 0.32, smoothstep(0.18, 0.85, t));
            let tang_raw = vec3(
                side_sign * (0.35 + 0.85 * t),
                upward_bias + arch_slope * 1.2,
                -0.18 * t,
            );
            let tang_surf = (tang_raw - ht.normal * tang_raw.dot(ht.normal))
                .try_normalize()
                .unwrap_or(vec3(side_sign, 0.0, 0.0));

            let len = lerp(0.0078 * sc, 0.0098 * sc, (t * PI).sin())
                * lerp(0.82, 1.16, rand_01(&mut rng));
            let hw_root = lerp(0.00105 * sc, 0.00070 * sc, t) * lerp(0.88, 1.14, rand_01(&mut rng));
            let lift_mid = 0.00055 * sc;
            let shade = lerp(0.86, 1.12, rand_01(&mut rng));

            let mut pts = [Vec3::ZERO; BROW_RINGS];
            let mut hws = [0.0f32; BROW_RINGS];
            let mut norms = [ht.normal; BROW_RINGS];
            let mut cols = [[0.0f32; 3]; BROW_RINGS];

            for r in 0..BROW_RINGS {
                let s = r as f32 / (BROW_RINGS - 1) as f32;
                let lift = lift_mid * (s * PI).sin();
                // Gently curl slightly along brow ridge so tips hug skin cleanly.
                let curl_down = -0.0008 * sc * s * s * t;
                pts[r] = root + tang_surf * (len * s) + ht.normal * lift + vec3(0.0, curl_down, 0.0);
                // Softly taper to a crisp feather tip.
                hws[r] = hw_root * lerp(1.0, 0.14, s.powf(1.2));
                norms[r] = ht.normal;
                cols[r] = scale_rgb(lerp_rgb(brow_base_root, brow_base_tip, s * 0.72), shade);
            }

            builder.push_ribbon(
                anchor,
                ht,
                root,
                &pts,
                &hws,
                &norms,
                &cols,
                0.0,
                StrandKind::Brow,
            );
            count += 1;
        }
    }

    count
}

// ============================================================================
// 2. Eyelashes (~96 curled upper & lower lid ribbons)
// ============================================================================

fn build_eyelashes(
    head: &HeadSurface,
    lm: &FacialLandmarks,
    sc: f32,
    color: HairColorPreset,
    builder: &mut GroomBuilder,
) -> usize {
    // Rich dark lash tint (blends toward deep charcoal so even Platinum/SilverFox define eyes).
    let charcoal = [0.032, 0.024, 0.022];
    let lash_root = lerp_rgb(scale_rgb(color.root_rgb(), 0.55), charcoal, 0.68);
    let lash_tip = lerp_rgb(scale_rgb(color.tip_rgb(), 0.45), charcoal, 0.52);

    let mut count = 0usize;
    let mut rng = 0xE1E1_4540_u64;

    for side_sign in [1.0f32, -1.0f32] {
        let ec = if side_sign > 0.0 {
            lm.eye_center_l
        } else {
            lm.eye_center_r
        };

        // Upper lid rim (~30 lush curled lashes per eye).
        let half_span = 0.0112 * sc;
        for i in 0..UPPER_LASH_STRANDS_PER_SIDE {
            let t = (i as f32 + 0.5) / UPPER_LASH_STRANDS_PER_SIDE as f32;
            let u = lerp(0.06, 0.96, t); // 0 = inner canthus, 1 = outer canthus
            let x_off = side_sign * lerp(-half_span * 0.92, half_span, u);
            let arc = (u * PI).sin().max(0.0);
            let y_est = ec.y + 0.0020 * sc + 0.0046 * sc * arc;

            let Some((anchor, ht, root)) =
                find_eyelid_rim_anchor(head, ec, x_off, y_est, true, sc)
            else {
                continue;
            };

            let len = lerp(0.0046 * sc, 0.0082 * sc, (0.35 + 0.65 * u) * arc.powf(0.45))
                * lerp(0.86, 1.14, rand_01(&mut rng));
            let hw_root = 0.00050 * sc * lerp(0.85, 1.15, rand_01(&mut rng));
            let flare_x = side_sign * lerp(-0.18, 0.42, u);
            let fwd_dir = vec3(flare_x, 0.14, 0.97).normalize();
            let curl_up = vec3(flare_x * 0.32, 1.0, 0.12).normalize();

            let mut pts = [Vec3::ZERO; LASH_RINGS];
            let mut hws = [0.0f32; LASH_RINGS];
            let mut norms = [Vec3::Z; LASH_RINGS];
            let mut cols = [[0.0f32; 3]; LASH_RINGS];

            for r in 0..LASH_RINGS {
                let s = r as f32 / (LASH_RINGS - 1) as f32;
                // Graceful J/C curl sweeping forward and upward, crisp below brow ridge.
                let forward = fwd_dir * (len * s * 0.82);
                let up = curl_up * (len * s * s * 0.50);
                pts[r] = root + forward + up;
                hws[r] = hw_root * lerp(1.0, 0.12, s.powf(1.15));
                norms[r] = vec3(flare_x * 0.2, 0.65, 0.76).normalize();
                cols[r] = lerp_rgb(lash_root, lash_tip, s);
            }

            builder.push_ribbon(
                anchor,
                ht,
                root,
                &pts,
                &hws,
                &norms,
                &cols,
                0.0,
                StrandKind::Lash,
            );
            count += 1;
        }

        // Lower lid rim (~18 delicate shorter lashes per eye).
        for i in 0..LOWER_LASH_STRANDS_PER_SIDE {
            let t = (i as f32 + 0.5) / LOWER_LASH_STRANDS_PER_SIDE as f32;
            let u = lerp(0.14, 0.94, t);
            let x_off = side_sign * lerp(-half_span * 0.85, half_span * 0.95, u);
            let arc = (u * PI).sin().max(0.0);
            let y_est = ec.y - 0.0020 * sc - 0.0038 * sc * arc;

            let Some((anchor, ht, root)) =
                find_eyelid_rim_anchor(head, ec, x_off, y_est, false, sc)
            else {
                continue;
            };

            let len = lerp(0.0030 * sc, 0.0046 * sc, (0.3 + 0.7 * u) * arc.powf(0.5))
                * lerp(0.84, 1.12, rand_01(&mut rng));
            let hw_root = 0.00038 * sc;
            let flare_x = side_sign * lerp(-0.10, 0.30, u);
            let fwd_dir = vec3(flare_x, -0.22, 0.95).normalize();
            let curl_dn = vec3(flare_x * 0.25, -1.0, 0.08).normalize();

            let mut pts = [Vec3::ZERO; LASH_RINGS];
            let mut hws = [0.0f32; LASH_RINGS];
            let mut norms = [Vec3::Z; LASH_RINGS];
            let mut cols = [[0.0f32; 3]; LASH_RINGS];

            for r in 0..LASH_RINGS {
                let s = r as f32 / (LASH_RINGS - 1) as f32;
                pts[r] = root + fwd_dir * (len * s * 0.80) + curl_dn * (len * s * s * 0.48);
                hws[r] = hw_root * lerp(1.0, 0.14, s);
                norms[r] = vec3(flare_x * 0.2, -0.58, 0.81).normalize();
                cols[r] = lerp_rgb(lash_root, lash_tip, s);
            }

            builder.push_ribbon(
                anchor,
                ht,
                root,
                &pts,
                &hws,
                &norms,
                &cols,
                0.0,
                StrandKind::Lash,
            );
            count += 1;
        }
    }

    count
}

/// Finds the outer eyelid rim triangle at `(ec.x + x_off, y_est)` so upper lashes
/// bind cleanly to `BLINK`-animated upper lid triangles and lower lashes to lower lid.
fn find_eyelid_rim_anchor(
    head: &HeadSurface,
    ec: Vec3,
    x_off: f32,
    y_est: f32,
    is_upper: bool,
    sc: f32,
) -> Option<(RootAnchor, HeadTri, Vec3)> {
    let target_x = ec.x + x_off;
    let y_min = if is_upper { ec.y + 0.0012 * sc } else { ec.y - 0.0095 * sc };
    let y_max = if is_upper { ec.y + 0.0095 * sc } else { ec.y - 0.0012 * sc };
    let x_tol = 0.0042 * sc;

    // Prefer triangles right on the front-facing eyelid fold close to the blink peak.
    let mut best_score = f32::INFINITY;
    let mut best: Option<(HeadTri, f32, f32, Vec3)> = None;

    for &ht in &head.tris {
        if ht.normal.z < 0.18 {
            continue;
        }
        let cx = (ht.a.x + ht.b.x + ht.c.x) * (1.0 / 3.0);
        let cy = (ht.a.y + ht.b.y + ht.c.y) * (1.0 / 3.0);
        let cz = (ht.a.z + ht.b.z + ht.c.z) * (1.0 / 3.0);
        if (cx - target_x).abs() > x_tol || cy < y_min || cy > y_max || cz < ec.z - 0.001 * sc {
            continue;
        }
        // Upper lid rim sits at the lowest outward-facing band above the eye center;
        // lower lid rim sits at the highest outward-facing band below it.
        let fold_bonus = if is_upper {
            (-ht.normal.y).max(0.0) * 0.0020 * sc
        } else {
            ht.normal.y.max(0.0) * 0.0020 * sc
        };
        let target = vec3(target_x, y_est, cz.max(ec.z + 0.006 * sc));
        let (cp, u, v) = closest_point_on_triangle(target, ht.a, ht.b, ht.c);
        let dx = cp.x - target_x;
        let dy = cp.y - y_est;
        let score = dx * dx + dy * dy * 1.4 - fold_bonus * 0.003;
        if score < best_score {
            best_score = score;
            best = Some((ht, u, v, cp));
        }
    }

    if let Some((ht, u, v, cp)) = best {
        let normal_offset = 0.00025 * sc;
        return Some((
            RootAnchor {
                tri_idx: ht.tri_idx,
                u,
                v,
                normal_offset,
            },
            ht,
            cp + ht.normal * normal_offset,
        ));
    }

    // Fallback ray projection directly toward the eyelid surface.
    let probe = vec3(target_x, y_est, ec.z + 0.036 * sc);
    head.project_surface(probe, Vec3::Z, 0.015 * sc, 0.25, 0.00025 * sc)
}

// ============================================================================
// 3. Scalp Hair (4 layered styles + golden-angle cranial distribution)
// ============================================================================

fn build_scalp_hair(
    head: &HeadSurface,
    lm: &FacialLandmarks,
    sc: f32,
    style: HairStylePreset,
    color: HairColorPreset,
    builder: &mut GroomBuilder,
) -> usize {
    let (target_strands, rings, hw_scale, base_lift, swing_max) = match style {
        HairStylePreset::None => return 0,
        HairStylePreset::ShortCrop => (420usize, 5usize, 0.0084 * sc, 0.0012 * sc, 0.16),
        HairStylePreset::BobWaves => (460usize, 6usize, 0.0098 * sc, 0.0016 * sc, 0.65),
        HairStylePreset::LongWaves => (480usize, 7usize, 0.0106 * sc, 0.0019 * sc, 1.00),
        HairStylePreset::SlickBack => (400usize, 5usize, 0.0090 * sc, 0.0011 * sc, 0.22),
    };

    let root_rgb = color.root_rgb();
    let tip_rgb = color.tip_rgb();
    let scalp_root_dark = scale_rgb(root_rgb, 0.58);

    // Subtle off-center natural part for BobWaves/LongWaves/ShortCrop.
    let part_x = match style {
        HairStylePreset::ShortCrop => 0.022 * sc,
        HairStylePreset::BobWaves => 0.014 * sc,
        HairStylePreset::LongWaves => 0.009 * sc,
        HairStylePreset::SlickBack | HairStylePreset::None => 0.0,
    };

    let mut count = 0usize;
    let mut rng = 0x5CA1_9F00_u64 ^ (style as u64 * 0x9E37_79B9);

    // Golden-angle Fibonacci sphere sampling over cranial dome until target count hit.
    let golden_angle = PI * (3.0 - 5.0f32.sqrt());
    let max_candidates = target_strands * 4;

    let mut pts = Vec::with_capacity(rings);
    let mut hws = Vec::with_capacity(rings);
    let mut norms = Vec::with_capacity(rings);
    let mut cols = Vec::with_capacity(rings);

    for k in 0..max_candidates {
        if count >= target_strands {
            break;
        }
        // Sample hemisphere bias slightly favoring upper crown & occipital back.
        let z_u = 1.0 - 2.0 * ((k as f32 + 0.5) / max_candidates as f32);
        let theta = golden_angle * k as f32;
        let r_xy = (1.0 - z_u * z_u).max(0.0).sqrt();
        // Map Fibonacci coordinate into cranial unit direction (y up, z front).
        let dir = vec3(
            r_xy * theta.cos(),
            z_u,
            r_xy * theta.sin(),
        )
        .normalize();

        // Reject face, lower jaw, eyes, eyebrows, ears front opening, and throat.
        if !inside_scalp_cap(dir, style) {
            continue;
        }

        let probe_dist = head.skull_radii * 1.48;
        let probe = head.skull_center + dir * probe_dist;
        let Some((anchor, ht, root)) =
            head.project_surface(probe, dir, 0.025 * sc, 0.12, 0.0022 * sc)
        else {
            continue;
        };

        // Hard anatomical hairline guard directly in head-space coordinates:
        // keep forehead above brows, eyes, cheeks, and chin completely clear!
        if !passes_hairline_guard(root, lm, sc, style) {
            continue;
        }

        // Reject accidental inward-folded or neck-front triangles.
        if ht.normal.dot(dir) < 0.08 {
            continue;
        }

        let top_frac = smoothstep(lm.brow_y + 0.03 * sc, head.head_top_y, root.y);
        let back_frac = smoothstep(head.head_front_z - 0.04 * sc, head.head_back_z, root.z);
        let side_sign = if root.x >= part_x { 1.0f32 } else { -1.0f32 };
        let strand_phase = rand_01(&mut rng) * TAU;
        let shade = lerp(0.84, 1.14, rand_01(&mut rng));
        let hw_root = hw_scale * lerp(0.86, 1.24, rand_01(&mut rng));
        let lift = base_lift * (0.55 + 0.65 * top_frac) * lerp(0.80, 1.25, rand_01(&mut rng));

        pts.clear();
        hws.clear();
        norms.clear();
        cols.clear();

        let (len, flow_dir, wave_amp, wave_freq, flex) = match style {
            HairStylePreset::ShortCrop => {
                // Hug forehead/temples cleanly with subtle side sweep (no cap brim!).
                let crown_l = lerp(0.024 * sc, 0.046 * sc, top_frac);
                let l = crown_l * lerp(0.86, 1.12, rand_01(&mut rng));
                let flow = vec3(
                    side_sign * (0.18 + 0.14 * top_frac),
                    lerp(-0.96, -0.68, top_frac),
                    lerp(-0.28, 0.10, top_frac * (1.0 - back_frac * 0.90)),
                );
                (l, flow, 0.0014 * sc, 2.0, swing_max * (0.4 + 0.6 * top_frac))
            }
            HairStylePreset::BobWaves => {
                let target_y = lm.chin_y - 0.016 * sc - 0.010 * sc * back_frac;
                let natural_drop = (root.y - target_y).max(0.052 * sc);
                let l = (natural_drop * 1.06 + 0.014 * sc) * lerp(0.92, 1.08, rand_01(&mut rng));
                let flow = vec3(
                    side_sign * lerp(0.14, 0.34, top_frac),
                    -0.96,
                    lerp(-0.28, -0.10, 1.0 - back_frac),
                );
                (l, flow, 0.0056 * sc, 5.2, swing_max * (0.45 + 0.55 * top_frac))
            }
            HairStylePreset::LongWaves => {
                let target_y = lm.chin_y - 0.145 * sc - 0.026 * sc * back_frac;
                let natural_drop = (root.y - target_y).max(0.120 * sc);
                let l = (natural_drop * 1.04 + 0.020 * sc) * lerp(0.93, 1.07, rand_01(&mut rng));
                let flow = vec3(
                    side_sign * lerp(0.12, 0.30, top_frac),
                    -0.97,
                    lerp(-0.30, -0.12, 1.0 - back_frac),
                );
                (l, flow, 0.0080 * sc, 7.2, swing_max * (0.35 + 0.65 * top_frac))
            }
            HairStylePreset::SlickBack => {
                let l = lerp(0.055 * sc, 0.108 * sc, (1.0 - back_frac) * 0.62 + top_frac * 0.38)
                    * lerp(0.90, 1.10, rand_01(&mut rng));
                let flow = vec3(
                    side_sign * 0.06 * (1.0 - back_frac),
                    lerp(-0.92, -0.22, 1.0 - back_frac),
                    lerp(-0.96, -0.45, back_frac),
                );
                (l, flow, 0.0018 * sc, 2.0, swing_max * (0.4 + 0.6 * top_frac))
            }
            HairStylePreset::None => unreachable!(),
        };

        let mut prev = root;
        let seg_len = len / (rings - 1) as f32;
        let tang0 = (flow_dir - ht.normal * flow_dir.dot(ht.normal))
            .try_normalize()
            .unwrap_or(vec3(0.0, -1.0, 0.0));
        let mut last_out_n = ht.normal;

        for r in 0..rings {
            let s = r as f32 / (rings - 1) as f32;
            let p = if r == 0 {
                root
            } else {
                // Tight transition from scalp-tangent crown sweep straight into gravity drape.
                let drape = match style {
                    HairStylePreset::ShortCrop => vec3(flow_dir.x * 0.22, -0.96, -0.08),
                    HairStylePreset::SlickBack => vec3(0.0, -0.58, -0.82),
                    HairStylePreset::BobWaves | HairStylePreset::LongWaves => {
                        vec3(side_sign * 0.02 * (1.0 - s), -0.995, -0.08)
                    }
                    HairStylePreset::None => Vec3::NEG_Y,
                }
                .normalize();
                let blend = match style {
                    HairStylePreset::BobWaves | HairStylePreset::LongWaves => s.powf(0.45),
                    _ => s.powf(0.65),
                };
                let step_dir = tang0.lerp(drape, blend).normalize();
                let mut next = prev + step_dir * seg_len;

                // Subtle natural root lift hugging the skull closely (no balloon flare!).
                let out_n = (next - head.skull_center).try_normalize().unwrap_or(ht.normal);
                next += out_n * (lift * (s * PI * 0.85).sin());

                // Tuck LongWaves / BobWaves smoothly inward past the crown toward the cheeks/shoulders
                // so the silhouette follows the skull rather than flaring out like a tent.
                if matches!(style, HairStylePreset::BobWaves | HairStylePreset::LongWaves) {
                    let target_lat_max = head.skull_radii.x + 0.020 * sc + 0.012 * sc * s;
                    if next.x.abs() > target_lat_max {
                        let excess = next.x.abs() - target_lat_max;
                        next.x -= next.x.signum() * excess * 0.72;
                    }
                }

                // Organic S-wave modulation.
                let wave_env = s * smoothstep(0.08, 0.40, s);
                let wave = (s * wave_freq + strand_phase).sin() * wave_amp * wave_env;
                let wave_axis = out_n.cross(step_dir).try_normalize().unwrap_or(Vec3::X);
                next += wave_axis * wave;

                // Hard clearance outside skull, face keepout corridor, and neck/shoulders.
                let clearance = 0.0012 * sc + 0.0016 * sc * s;
                next = head.push_outside_skull_and_face(next, lm, sc, clearance, style);
                last_out_n = (next - head.skull_center).try_normalize().unwrap_or(out_n);
                prev = next;
                next
            };

            pts.push(p);
            hws.push(hw_root * lerp(1.18, 0.14, s.powf(1.25)));
            norms.push(last_out_n);
            let grad = lerp_rgb(scalp_root_dark, tip_rgb, s.powf(0.95));
            let base_mix = lerp_rgb(grad, root_rgb, 0.25 * (1.0 - s));
            cols.push(scale_rgb(base_mix, shade));
        }

        builder.push_ribbon(
            anchor,
            ht,
            root,
            &pts,
            &hws,
            &norms,
            &cols,
            flex,
            StrandKind::Scalp,
        );
        count += 1;
    }

    count
}

fn inside_scalp_cap(dir: Vec3, style: HairStylePreset) -> bool {
    // Reject lower neck/throat.
    if dir.y < -0.58 {
        return false;
    }
    // Reject front face cone so eyebrows, eyes, nose, cheeks, and mouth stay open.
    let min_forehead_y = match style {
        HairStylePreset::SlickBack => 0.56,
        HairStylePreset::ShortCrop => 0.48,
        HairStylePreset::BobWaves | HairStylePreset::LongWaves => 0.44,
        HairStylePreset::None => 1.0,
    };
    if dir.z > 0.20 && dir.y < min_forehead_y {
        return false;
    }
    // Smooth temple recess around ears/side cheeks (drop slightly closer to ear tops).
    if dir.z > 0.06 && dir.y < 0.02 && dir.x.abs() > 0.62 {
        return false;
    }
    true
}

fn passes_hairline_guard(root: Vec3, lm: &FacialLandmarks, sc: f32, style: HairStylePreset) -> bool {
    let front_mid_y = match style {
        HairStylePreset::SlickBack => lm.brow_y + 0.044 * sc,
        HairStylePreset::ShortCrop => lm.brow_y + 0.039 * sc,
        HairStylePreset::BobWaves | HairStylePreset::LongWaves => lm.brow_y + 0.036 * sc,
        HairStylePreset::None => return false,
    };

    // Never place scalp roots on the face (in front of jaw hinge below hairline).
    let temple_drop = smoothstep(0.025 * sc, 0.070 * sc, root.x.abs()) * 0.024 * sc;
    if root.z > lm.jaw_hinge.z + 0.015 * sc && root.y < front_mid_y - temple_drop {
        return false;
    }
    // Never place roots below occipital nape.
    if root.y < lm.chin_y - 0.005 * sc {
        return false;
    }
    true
}

// ============================================================================
// Pure Math Helpers (zero unsafe, zero unwrap/panic)
// ============================================================================

#[inline]
fn eval_triangle_frame(
    positions: &[Vec3],
    corners: [u32; 3],
    anchor: RootAnchor,
) -> Option<(Vec3, Mat3)> {
    let a = *positions.get(corners[0] as usize)?;
    let b = *positions.get(corners[1] as usize)?;
    let c = *positions.get(corners[2] as usize)?;
    let frame = triangle_orthonormal_frame(a, b, c)?;
    let n = frame.z_axis;
    let w = 1.0 - anchor.u - anchor.v;
    let root = a * w + b * anchor.u + c * anchor.v + n * anchor.normal_offset;
    if root.is_finite() {
        Some((root, frame))
    } else {
        None
    }
}

#[inline]
fn triangle_orthonormal_frame(a: Vec3, b: Vec3, c: Vec3) -> Option<Mat3> {
    let tangent = (b - a).try_normalize()?;
    let normal = tangent.cross(c - a).try_normalize()?;
    let bitangent = normal.cross(tangent);
    Some(Mat3::from_cols(tangent, bitangent, normal))
}

#[inline]
fn clamp_bary_uv(mut u: f32, mut v: f32) -> (f32, f32) {
    if !u.is_finite() {
        u = 0.0;
    }
    if !v.is_finite() {
        v = 0.0;
    }
    u = u.max(0.0);
    v = v.max(0.0);
    let s = u + v;
    if s > 1.0 {
        let inv = 1.0 / s;
        u *= inv;
        v *= inv;
    }
    (u, v)
}

/// Fast ray-AABB slab test against `[0, max_t]`.
#[inline]
fn ray_aabb_hit(orig: Vec3, inv_dir: Vec3, bmin: Vec3, bmax: Vec3, max_t: f32) -> bool {
    let mut tmin = 0.0f32;
    let mut tmax = max_t;
    for k in 0..3 {
        let inv = inv_dir[k];
        if inv.is_finite() {
            let mut t0 = (bmin[k] - orig[k]) * inv;
            let mut t1 = (bmax[k] - orig[k]) * inv;
            if t0 > t1 {
                core::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmin > tmax {
                return false;
            }
        } else if orig[k] < bmin[k] || orig[k] > bmax[k] {
            return false;
        }
    }
    true
}

/// Moller-Trumbore ray-triangle intersection returning `(t, u, v)`.
#[inline]
fn ray_triangle_intersect(orig: Vec3, dir: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<(f32, f32, f32)> {
    let e1 = b - a;
    let e2 = c - a;
    let h = dir.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-8 {
        return None;
    }
    let inv_det = 1.0 / det;
    let s = orig - a;
    let u = inv_det * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = inv_det * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = inv_det * e2.dot(q);
    if t.is_finite() {
        Some((t, u, v))
    } else {
        None
    }
}

/// Exact closest point on triangle `(a, b, c)` returning `(point, u, v)`
/// where `point = (1 - u - v) * a + u * b + v * c` with `u >= 0, v >= 0, u + v <= 1`.
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, f32, f32) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, 0.0, 0.0);
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, 1.0, 0.0);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let u = if denom.abs() > 1e-12 {
            (d1 / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        return (a + ab * u, u, 0.0);
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, 0.0, 1.0);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let v = if denom.abs() > 1e-12 {
            (d2 / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        return (a + ac * v, 0.0, v);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom.abs() > 1e-12 {
            ((d4 - d3) / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let u = 1.0 - w;
        let v = w;
        return (b + (c - b) * w, u, v);
    }

    let denom_sum = va + vb + vc;
    let inv = if denom_sum.abs() > 1e-12 {
        1.0 / denom_sum
    } else {
        return (a, 0.0, 0.0);
    };
    let (u, v) = clamp_bary_uv(vb * inv, vc * inv);
    let w = 1.0 - u - v;
    (a * w + b * u + c * v, u, v)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-8 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let k = t.clamp(0.0, 1.0);
    [
        lerp(a[0], b[0], k).clamp(0.0, 1.0),
        lerp(a[1], b[1], k).clamp(0.0, 1.0),
        lerp(a[2], b[2], k).clamp(0.0, 1.0),
    ]
}

#[inline]
fn scale_rgb(c: [f32; 3], k: f32) -> [f32; 3] {
    [
        (c[0] * k).clamp(0.0, 1.0),
        (c[1] * k).clamp(0.0, 1.0),
        (c[2] * k).clamp(0.0, 1.0),
    ]
}

/// Deterministic SplitMix64 PRNG returning `[0.0, 1.0)`.
#[inline]
fn rand_01(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32) * (1.0 / ((1u64 << 24) as f32))
}
