// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! Adapter from the canonical `foreplay-anatomy` ABI v1 blob to the
//! `foreplay-render::anatomy` compute records.
//!
//! The generator owns the file format.  The renderer owns packed GPU state.
//! This module is the **only** place that translates between them, so a field
//! rename or a units mistake cannot silently spread through the solver.
//!
//! # What is mapped
//!
//! * tissue-cage `tet_positions`, `tetrahedra`, `tet_groups`, `tet_inv_rest`;
//! * per-tet fiber direction taken from the nearest generated muscle fiber
//!   point, with a deterministic anatomical-axis fallback;
//! * lumped vertex mass from the canonical positive tet volumes (1000 kg/m³
//!   placeholder density — **not** a subject-specific body-composition model);
//! * 17 tissue material groups, with near-incompressible soft-tissue defaults;
//! * the canonical muscle-origin/insertion pins, snapped to their nearest
//!   tissue-cage vertex and deduplicated to the solver's one-pin-per-vertex
//!   contract;
//! * crowd capsules derived from the canonical capsule primitives.
//!
//! # Important boundary
//!
//! The generator's canonical `Pins` target **muscle loft** end-cap vertices;
//! the hero VBD mesh is the tetrahedral **tissue cage**.  The two index spaces
//! are deliberately different.  This adapter therefore builds a derived
//! `tet_pins` table by snapping muscle anchors to the nearest cage vertex;
//! it never pretends the source indices are identical.  The source pins stay
//! untouched in the asset blob and the derived count/distance gates are
//! reported in [`AnatomyBridgeSummary`].
//!
//! The generator's default tissue cage is a union of 17 closed limb/torso
//! cells, not one watertight manifold.  The material numbers below are
//! art-directable proxy defaults for an interactive character, not measured
//! tissue constants or medical advice.

use foreplay_anatomy::AnatomyAsset;

use super::color::AnatomySchedule;
use super::contract::{
    AnatomyMesh, BoneAffine, CrowdCapsule, GroupState, PinRecord, TetInvRest, Vec4f, Vec4u, group_flags,
};
use super::math::{lumped_vertex_mass, rest_inverse_shape};
use super::AnatomyError;

/// Placeholder bulk density used to lump tet mass to vertices (kg/m³).
pub const BRIDGE_DEFAULT_DENSITY_KG_M3: f32 = 1_000.0;
/// Default tissue shear modulus (Pa) — a soft interactive proxy, not a
/// calibrated constitutive measurement.
pub const BRIDGE_DEFAULT_MU_PA: f32 = 1_200.0;
/// Default first Lamé parameter (Pa).  The 150:1 ratio to `mu` is chosen for
/// near-incompressibility/radial bulge in this explicit-scale proxy.
pub const BRIDGE_DEFAULT_LAMBDA_PA: f32 = 180_000.0;
/// Default peak isometric active stress (Pa), before per-tet and per-group
/// activation gains.  With the soft skeletal tether below this produces a
/// ~14% mean fiber shortening in the default upper-arm tissue cell while
/// keeping total volume within 0.1% of rest in the GPU probe.
pub const BRIDGE_DEFAULT_SIGMA_MAX_PA: f32 = 32_000.0;
/// Default tension-only passive fiber stiffness (Pa).
pub const BRIDGE_DEFAULT_PASSIVE_FIBER_PA: f32 = 3_000.0;
/// Maximum muscle-pin → tissue-cage-vertex snap distance in metres.  Pins
/// farther away than this are left unmapped and counted in the summary.
pub const BRIDGE_DEFAULT_PIN_SNAP_M: f32 = 0.075;
/// Minimum number of hard anchors desired in each tissue cell.  Source
/// muscle-end pins may leave an entire cell (for example the head) unheld;
/// the bridge fills the gap with nearest-bone coverage anchors when a group
/// has fewer than this many pinned cage vertices.
pub const BRIDGE_DEFAULT_MIN_GROUP_ANCHORS: u32 = 4;
/// Stiffness weight of the derived skeletal tether on otherwise unpinned cage
/// vertices (`pin_stiffness * weight`).  Zero disables the tether.  This is a
/// gentle pull toward the nearest animated bone, not a hard second skin: it
/// prevents unsupported cells from free-falling while leaving the tissue free
/// to contract and bulge around the hard anchors.
pub const BRIDGE_DEFAULT_BONE_TETHER_WEIGHT: f32 = 0.001;

/// Tunables for the one-way asset → compute-record bridge.
///
/// They are deliberately small and copyable.  The solver's numerical
/// integration settings live separately in `AnatomySolverConfig`; the
/// schedule (substeps/sweeps) lives in `AnatomySchedule`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnatomyBridgeConfig {
    pub density_kg_m3: f32,
    pub mu_pa: f32,
    pub lambda_pa: f32,
    pub sigma_max_pa: f32,
    pub passive_fiber_pa: f32,
    pub pin_snap_m: f32,
    pub min_group_anchors: u32,
    pub soft_bone_tether_weight: f32,
    pub enable_active_fibers: bool,
}

impl Default for AnatomyBridgeConfig {
    fn default() -> Self {
        Self {
            density_kg_m3: BRIDGE_DEFAULT_DENSITY_KG_M3,
            mu_pa: BRIDGE_DEFAULT_MU_PA,
            lambda_pa: BRIDGE_DEFAULT_LAMBDA_PA,
            sigma_max_pa: BRIDGE_DEFAULT_SIGMA_MAX_PA,
            passive_fiber_pa: BRIDGE_DEFAULT_PASSIVE_FIBER_PA,
            pin_snap_m: BRIDGE_DEFAULT_PIN_SNAP_M,
            min_group_anchors: BRIDGE_DEFAULT_MIN_GROUP_ANCHORS,
            soft_bone_tether_weight: BRIDGE_DEFAULT_BONE_TETHER_WEIGHT,
            enable_active_fibers: true,
        }
    }
}

impl AnatomyBridgeConfig {
    /// Reject values that would make the solver's material model singular or
    /// ambiguous before any allocation happens.
    pub fn validate(&self) -> Result<(), AnatomyError> {
        if !self.density_kg_m3.is_finite() || self.density_kg_m3 <= 0.0 {
            return Err(AnatomyError::Invalid("bridge density must be finite and > 0".into()));
        }
        if !self.mu_pa.is_finite() || self.mu_pa <= 0.0 {
            return Err(AnatomyError::Invalid("bridge mu must be finite and > 0".into()));
        }
        if !self.lambda_pa.is_finite() || self.lambda_pa <= 0.0 {
            return Err(AnatomyError::Invalid("bridge lambda must be finite and > 0".into()));
        }
        if !self.sigma_max_pa.is_finite() || self.sigma_max_pa < 0.0 {
            return Err(AnatomyError::Invalid("bridge sigma_max must be finite and >= 0".into()));
        }
        if !self.passive_fiber_pa.is_finite() || self.passive_fiber_pa < 0.0 {
            return Err(AnatomyError::Invalid("bridge passive fiber stiffness must be >= 0".into()));
        }
        if !self.pin_snap_m.is_finite() || self.pin_snap_m <= 0.0 {
            return Err(AnatomyError::Invalid("bridge pin snap distance must be finite and > 0".into()));
        }
        if !self.soft_bone_tether_weight.is_finite()
            || !(0.0..=1.0).contains(&self.soft_bone_tether_weight)
        {
            return Err(AnatomyError::Invalid(
                "bridge soft bone tether weight must be finite and in [0, 1]".into(),
            ));
        }
        Ok(())
    }
}

/// Derived counts/diagnostics from one bridge conversion.  These are cheap to
/// log and are the contract checked by the integration tests.
#[derive(Clone, Debug, PartialEq)]
pub struct AnatomyBridgeSummary {
    pub vertex_count: usize,
    pub tet_count: usize,
    pub tissue_group_count: usize,
    pub muscle_fiber_count: usize,
    pub mapped_muscle_pins: usize,
    pub unmapped_muscle_pins: usize,
    pub pinned_tet_vertices: usize,
    pub coverage_anchors_added: usize,
    pub soft_bone_tethers_added: usize,
    pub groups_needing_coverage_anchors: usize,
    pub groups_with_min_anchors: usize,
    pub max_pin_snap_distance_m: f32,
    pub capsule_count: usize,
    pub total_tet_volume_m3: f32,
    pub total_lumped_mass_kg: f32,
    pub schedule: AnatomySchedule,
}

/// Complete output of [`build_anatomy_bridge`].
#[derive(Clone, Debug)]
pub struct AnatomyBridge {
    /// Hero VBD input mesh (tissue-cage tets).
    pub mesh: AnatomyMesh,
    /// Crowd LOD capsule inputs, in canonical capsule order.
    pub crowd_capsules: Vec<CrowdCapsule>,
    /// Counts and coverage diagnostics.
    pub summary: AnatomyBridgeSummary,
}

impl AnatomyBridge {
    /// Convert a canonical AnatomyAsset with default bridge settings.
    pub fn from_asset(asset: &AnatomyAsset) -> Result<Self, AnatomyError> {
        build_anatomy_bridge(asset, &AnatomyBridgeConfig::default())
    }
}

#[inline]
fn v3(v: &[f32; 4]) -> [f32; 3] {
    [v[0], v[1], v[2]]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn len_sq3(a: [f32; 3]) -> f32 {
    dot3(a, a)
}

#[inline]
fn dist_sq3(a: [f32; 3], b: [f32; 3]) -> f32 {
    len_sq3(sub3(a, b))
}

/// Squared distance from `p` to the closest point on segment `a..b`.
fn point_segment_distance_sq(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> f32 {
    let ab = sub3(b, a);
    let ap = sub3(p, a);
    let denom = len_sq3(ab);
    if denom <= f32::EPSILON {
        return dist_sq3(p, a);
    }
    let t = (dot3(ap, ab) / denom).clamp(0.0, 1.0);
    let q = [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t];
    dist_sq3(p, q)
}

fn nearest_bone(asset: &AnatomyAsset, p: [f32; 3]) -> Option<u32> {
    let bones = asset.bones();
    if bones.is_empty() {
        return None;
    }
    let mut best = (f32::INFINITY, 0u32);
    for (i, b) in bones.iter().enumerate() {
        let d = point_segment_distance_sq(p, v3(&b.head), v3(&b.tail));
        if d < best.0 {
            best = (d, i as u32);
        }
    }
    Some(best.1)
}

/// Deterministic fallback when no generated muscle fiber point is available.
fn fallback_fiber_direction(group: usize) -> [f32; 3] {
    match group {
        // head, neck
        0 | 1 => [0.0, 1.0, 0.0],
        // thorax, abdomen, pelvis
        2..=4 => [0.0, 1.0, 0.0],
        // upper arm / forearm / hand, left/right
        5 | 6 => [1.0, 0.0, 0.0],
        7 | 8 => [1.0, 0.0, 0.0],
        9 | 10 => [1.0, 0.0, 0.0],
        // thigh / shin, left/right
        11 | 12 | 13 | 14 => [0.0, -1.0, 0.0],
        // foot, left/right
        15 | 16 => [0.0, 0.0, 1.0],
        _ => [0.0, 1.0, 0.0],
    }
}

fn normalized_fiber(d: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let l = len_sq3(d).sqrt();
    if l.is_finite() && l > 1e-6 {
        [d[0] / l, d[1] / l, d[2] / l]
    } else {
        fallback
    }
}

/// Convert the canonical blob into hero and crowd compute records.
pub fn build_anatomy_bridge(
    asset: &AnatomyAsset,
    config: &AnatomyBridgeConfig,
) -> Result<AnatomyBridge, AnatomyError> {
    config.validate()?;
    asset
        .validate()
        .map_err(|e| AnatomyError::Invalid(format!("canonical anatomy asset rejected: {e}")))?;

    let tets_asset = asset.tetrahedra();
    let tet_positions_asset = asset.tet_positions();
    let tet_groups_asset = asset.tet_groups();
    let tet_inv_rest_asset = asset.tet_inv_rest();
    if tets_asset.is_empty() || tet_positions_asset.is_empty() {
        return Err(AnatomyError::Invalid("canonical asset has no tetrahedral tissue cage".into()));
    }

    let vertex_count = tet_positions_asset.len();
    let tet_count = tets_asset.len();
    let rest_positions: Vec<Vec4f> = tet_positions_asset.to_vec();
    let rest_xyz: Vec<[f32; 3]> = rest_positions.iter().map(v3).collect();
    let tets: Vec<Vec4u> = tets_asset.to_vec();

    // The generator validates its own affine.  Recompute the shape inverse
    // here and reject any drift, because a silently transposed matrix would
    // still look structurally valid to a layout-only test.
    let mut tet_inv_rest = Vec::with_capacity(tet_count);
    let mut tet_volume = Vec::with_capacity(tet_count);
    for (i, tet) in tets.iter().enumerate() {
        let (inv, vol) = rest_inverse_shape(&rest_xyz, *tet)
            .ok_or_else(|| AnatomyError::Invalid(format!("bridge: degenerate tet {i}")))?;
        let src = tet_inv_rest_asset[i];
        // Canonical asset: three row-major affine rows (l1, l2, l3) mapping an
        // absolute rest point to barycentric coordinates.  WGSL/solver:
        // column-major Dm^-1 (columns are the padded vectors).  The linear
        // part therefore needs an explicit transpose here: dst[col][row] =
        // asset_row[row*4 + col].
        let dst: TetInvRest = [
            [src[0], src[4], src[8], 0.0],
            [src[1], src[5], src[9], 0.0],
            [src[2], src[6], src[10], 0.0],
        ];
        let mut max_diff = 0.0f32;
        for c in 0..3 {
            for r in 0..3 {
                max_diff = max_diff.max((dst[c][r] - inv[c][r]).abs());
            }
        }
        let scale = inv.iter().flatten().fold(1.0f32, |m, v| m.max(v.abs()));
        if !max_diff.is_finite() || max_diff > 2.0e-3 * scale {
            return Err(AnatomyError::Invalid(format!(
                "bridge: tet {i} inverse-rest mismatch (max diff {max_diff})"
            )));
        }
        tet_inv_rest.push(inv);
        tet_volume.push(vol);
    }
    let total_tet_volume_m3: f32 = tet_volume.iter().sum();

    let tet_density = vec![config.density_kg_m3; tet_count];
    let vertex_mass = lumped_vertex_mass(vertex_count, &tets, &tet_volume, &tet_density)
        .map_err(AnatomyError::Invalid)?;
    let total_lumped_mass_kg: f32 = vertex_mass.iter().sum();
    if !total_lumped_mass_kg.is_finite() || total_lumped_mass_kg <= 0.0 {
        return Err(AnatomyError::Invalid("bridge: non-positive total lumped mass".into()));
    }

    let tissue_group_count = asset.tissue_group_names().len();
    if tissue_group_count == 0 {
        return Err(AnatomyError::Invalid("bridge: asset has no tissue groups".into()));
    }
    if tet_groups_asset.iter().any(|&g| g as usize >= tissue_group_count) {
        return Err(AnatomyError::Invalid("bridge: tet group out of range".into()));
    }
    let group_flags = if config.enable_active_fibers {
        group_flags::ACTIVATION_DRIVEN | group_flags::ACTIVE_FIBER | group_flags::PASSIVE_FIBER
    } else {
        group_flags::ACTIVATION_DRIVEN
    };
    let groups: Vec<GroupState> = (0..tissue_group_count)
        .map(|_| GroupState {
            mu: config.mu_pa,
            lambda: config.lambda_pa,
            sigma_max: config.sigma_max_pa,
            v_max: 3.0,
            f_l_width: 0.45,
            vmax_ratio: 0.25,
            eccentric: 1.5,
            passive_fiber_k: config.passive_fiber_pa,
            tau_act: 0.04,
            tau_deact: 0.12,
            activation_gain: 1.0,
            flags: group_flags,
            active_strain: 0.0,
            activation_target: 0.0,
            pad0: 0,
            pad1: 0,
        })
        .collect();

    // Sample the nearest generated muscle fiber point for each tissue tet.
    // This is deliberately O(T * F) (1096 * 1806 for the default asset), done
    // once at cook time; there is no per-frame search and no string map.
    let fiber_points = asset.fiber_points();
    let fiber_dirs = asset.fiber_directions();
    let need_fallbacks = fiber_points.is_empty() || fiber_dirs.len() != fiber_points.len();
    let mut fibers: Vec<Vec4f> = Vec::with_capacity(tet_count);
    for (ti, tet) in tets.iter().enumerate() {
        let mut centroid = [0.0f32; 3];
        for &vi in tet {
            let p = rest_xyz[vi as usize];
            centroid[0] += p[0] * 0.25;
            centroid[1] += p[1] * 0.25;
            centroid[2] += p[2] * 0.25;
        }
        let fallback = fallback_fiber_direction(tet_groups_asset[ti] as usize);
        let mut dir = fallback;
        if !need_fallbacks {
            let mut best_d = f32::INFINITY;
            for (fi, fp) in fiber_points.iter().enumerate() {
                let d = dist_sq3(centroid, v3(fp));
                if d < best_d {
                    best_d = d;
                    let fd = fiber_dirs[fi];
                    dir = normalized_fiber([fd[0], fd[1], fd[2]], fallback);
                }
            }
        }
        fibers.push([
            dir[0],
            dir[1],
            dir[2],
            if config.enable_active_fibers { 1.0 } else { 0.0 },
        ]);
    }

    // The asset's pins index muscle-loft vertices.  Snap each to its nearest
    // tissue-cage vertex.  Keep the closest source pin if several map to one
    // cage vertex, which enforces the solver's one-pin-per-vertex contract.
    let mut best_pin: Vec<Option<(f32, u32 /* bone */, usize /* asset pin idx */)>> =
        vec![None; vertex_count];
    let mut mapped_pins = 0usize;
    let mut unmapped_pins = 0usize;
    let mut max_pin_snap_distance_m = 0.0f32;
    let asset_pins = asset.pins();
    let attachments = asset.attachments();
    let muscle_vertices = asset.muscle_vertices();
    for (pi, pin) in asset_pins.iter().enumerate() {
        let Some(mv) = muscle_vertices.get(pin.vertex as usize) else {
            unmapped_pins += 1;
            continue;
        };
        let p = v3(&mv.position);
        let mut nearest = (f32::INFINITY, u32::MAX);
        for (vi, rp) in rest_xyz.iter().enumerate() {
            let d = dist_sq3(p, *rp);
            if d < nearest.0 {
                nearest = (d, vi as u32);
            }
        }
        let dist = nearest.0.sqrt();
        if !dist.is_finite() || dist > config.pin_snap_m {
            unmapped_pins += 1;
            continue;
        }
        mapped_pins += 1;
        max_pin_snap_distance_m = max_pin_snap_distance_m.max(dist);
        let bone = attachments
            .get(pin.attachment as usize)
            .map(|a| a.bone)
            .unwrap_or(0);
        let slot = &mut best_pin[nearest.1 as usize];
        if slot.map_or(true, |(d, _, _)| dist < d) {
            *slot = Some((dist, bone, pi));
        }
    }
    let mut pins: Vec<PinRecord> = Vec::new();
    for (vi, slot) in best_pin.iter().enumerate() {
        if let Some((_, bone, _)) = *slot {
            pins.push(PinRecord {
                vertex: vi as u32,
                bone,
                weight: 1.0,
                pad: 0,
            });
        }
    }
    // Coverage pass.  The canonical Pins are sparse muscle anchors; they do
    // not guarantee that each closed tissue cell is held.  Without this pass
    // an entire unpinned cell (e.g. the head) free-falls under gravity because
    // the tissue cage is a union of separate closed cells, not one body.
    // For each under-anchored tissue cell, add the nearest-bone cage vertices
    // until the configured minimum is met.  This is derived bridge state and
    // is reported separately from the canonical muscle pins.
    let mut vertex_group = vec![u32::MAX; vertex_count];
    for (ti, tet) in tets_asset.iter().enumerate() {
        let g = tet_groups_asset[ti];
        for &vi in tet {
            vertex_group[vi as usize] = g;
        }
    }
    let mut group_pin_count = vec![0usize; tissue_group_count];
    for pin in &pins {
        if let Some(&g) = vertex_group.get(pin.vertex as usize) {
            if (g as usize) < tissue_group_count {
                group_pin_count[g as usize] += 1;
            }
        }
    }
    let groups_needing_coverage_anchors = group_pin_count
        .iter()
        .filter(|&&count| count < config.min_group_anchors as usize)
        .count();
    let mut coverage_anchors_added = 0usize;
    let mut already_pinned = vec![false; vertex_count];
    for pin in &pins {
        if let Some(flag) = already_pinned.get_mut(pin.vertex as usize) {
            *flag = true;
        }
    }
    for g in 0..tissue_group_count {
        let need = config.min_group_anchors as usize;
        if group_pin_count[g] >= need {
            continue;
        }
        // Rank this cell's vertices by distance to their closest bone.  The
        // first few become deep anchors, so the cell can still deform around
        // them without a free rigid-body mode.
        let mut candidates: Vec<(f32, u32, u32)> = Vec::new();
        for (vi, &vg) in vertex_group.iter().enumerate() {
            if vg != g as u32 || already_pinned[vi] {
                continue;
            }
            let p = rest_xyz[vi];
            let mut best = (f32::INFINITY, 0u32);
            for (bi, bone) in asset.bones().iter().enumerate() {
                let d = point_segment_distance_sq(p, v3(&bone.head), v3(&bone.tail));
                if d < best.0 {
                    best = (d, bi as u32);
                }
            }
            if best.0.is_finite() && (best.1 as usize) < asset.bones().len() {
                candidates.push((best.0, best.1, vi as u32));
            }
        }
        candidates.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        for (_, bone, vertex) in candidates {
            if group_pin_count[g] >= need {
                break;
            }
            if already_pinned[vertex as usize] {
                continue;
            }
            pins.push(PinRecord { vertex, bone, weight: 1.0, pad: 0 });
            already_pinned[vertex as usize] = true;
            group_pin_count[g] += 1;
            coverage_anchors_added += 1;
        }
    }
    pins.sort_unstable_by_key(|p| p.vertex);
    let mut soft_bone_tethers_added = 0usize;
    if config.soft_bone_tether_weight > 0.0 {
        for vi in 0..vertex_count {
            if already_pinned[vi] {
                continue;
            }
            let p = rest_xyz[vi];
            let mut best = (f32::INFINITY, 0u32);
            for (bi, bone) in asset.bones().iter().enumerate() {
                let d = point_segment_distance_sq(p, v3(&bone.head), v3(&bone.tail));
                if d < best.0 {
                    best = (d, bi as u32);
                }
            }
            if best.0.is_finite() && (best.1 as usize) < asset.bones().len() {
                pins.push(PinRecord {
                    vertex: vi as u32,
                    bone: best.1,
                    weight: config.soft_bone_tether_weight,
                    pad: 0,
                });
                already_pinned[vi] = true;
                soft_bone_tethers_added += 1;
            }
        }
        pins.sort_unstable_by_key(|p| p.vertex);
    }
    let pinned_tet_vertices = pins.len();
    let groups_with_min_anchors = group_pin_count
        .iter()
        .filter(|&&count| count >= config.min_group_anchors as usize)
        .count();

    let bones: Vec<BoneAffine> = vec![BoneAffine::IDENTITY; asset.bones().len()];
    if pins.iter().any(|p| p.bone as usize >= bones.len()) {
        return Err(AnatomyError::Invalid("bridge: generated pin references a missing bone".into()));
    }

    let anatomy_mesh = AnatomyMesh {
        rest_positions,
        tets,
        tet_inv_rest,
        tet_group: tet_groups_asset.to_vec(),
        tet_volume,
        fibers,
        vertex_mass,
        groups,
        pins,
        bones,
    };
    anatomy_mesh.validate().map_err(AnatomyError::Invalid)?;

    // Crowd LOD: each canonical capsule's endpoints follow the nearest bone
    // (falling back to the explicit main-bone index).  Group id stays the
    // canonical tissue id.  We do not enable the optional distal-shortening
    // flag: endpoints follow the skeleton and the radius carries the bulging.
    let mut crowd_capsules = Vec::with_capacity(asset.capsules().len());
    for cap in asset.capsules() {
        let group = cap.group;
        if group as usize >= tissue_group_count {
            return Err(AnatomyError::Invalid("bridge: capsule group out of range".into()));
        }
        let b0 = nearest_bone(asset, v3(&cap.a)).unwrap_or(cap.name_id);
        let b1 = nearest_bone(asset, v3(&cap.b)).unwrap_or(cap.name_id);
        let b0 = if (b0 as usize) < asset.bones().len() { b0 } else { cap.name_id };
        let b1 = if (b1 as usize) < asset.bones().len() { b1 } else { cap.name_id };
        crowd_capsules.push(CrowdCapsule::new(
            v3(&cap.a),
            cap.radius,
            v3(&cap.b),
            1.0,
            b0,
            b1,
            group,
        ));
    }

    let summary = AnatomyBridgeSummary {
        vertex_count,
        tet_count,
        tissue_group_count,
        muscle_fiber_count: asset.muscle_fibers().len(),
        mapped_muscle_pins: mapped_pins,
        unmapped_muscle_pins: unmapped_pins,
        pinned_tet_vertices,
        coverage_anchors_added,
        soft_bone_tethers_added,
        groups_needing_coverage_anchors,
        groups_with_min_anchors,
        max_pin_snap_distance_m,
        capsule_count: crowd_capsules.len(),
        total_tet_volume_m3,
        total_lumped_mass_kg,
        schedule: AnatomySchedule::HERO,
    };

    Ok(AnatomyBridge { mesh: anatomy_mesh, crowd_capsules, summary })
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_anatomy::{AnatomyDna, generate_anatomy};

    fn default_asset() -> AnatomyAsset {
        generate_anatomy(&AnatomyDna::default()).expect("default anatomy")
    }

    #[test]
    fn bridges_default_asset_and_validates_solver_mesh() {
        let asset = default_asset();
        let bridge = AnatomyBridge::from_asset(&asset).expect("bridge");
        assert_eq!(bridge.mesh.vertex_count(), asset.tet_positions().len());
        assert_eq!(bridge.mesh.tet_count(), asset.tetrahedra().len());
        assert_eq!(bridge.mesh.group_count(), asset.tissue_group_names().len());
        assert_eq!(bridge.crowd_capsules.len(), asset.capsules().len());
        assert!(bridge.summary.pinned_tet_vertices > 0);
        assert!(bridge.summary.mapped_muscle_pins > 0);
        assert!(bridge.summary.total_lumped_mass_kg > 0.0);
        assert!(bridge.summary.max_pin_snap_distance_m <= BRIDGE_DEFAULT_PIN_SNAP_M);
        assert_eq!(bridge.summary.groups_with_min_anchors, bridge.summary.tissue_group_count);
        assert!(bridge.summary.coverage_anchors_added > 0);
        assert!(bridge.summary.soft_bone_tethers_added > 0);
        assert_eq!(bridge.mesh.pins.len(), bridge.mesh.vertex_count());
        let soft = bridge.mesh.pins.iter().filter(|p| p.weight < 1.0).count();
        assert_eq!(soft, bridge.summary.soft_bone_tethers_added);
        assert!(bridge.mesh.pins.iter().any(|p| p.weight == 1.0));
        assert!(bridge.mesh.pins.iter().all(|p| p.weight > 0.0 && p.weight <= 1.0));
        // Dedup: one pin per tissue-cage vertex.
        let mut vertices: Vec<u32> = bridge.mesh.pins.iter().map(|p| p.vertex).collect();
        vertices.sort_unstable();
        let before = vertices.len();
        vertices.dedup();
        assert_eq!(before, vertices.len());
        // The generated cage pins must stay within available bone indices.
        assert!(bridge.mesh.pins.iter().all(|p| (p.bone as usize) < asset.bones().len()));
    }

    #[test]
    fn bridge_is_bit_deterministic() {
        let asset = default_asset();
        let a = AnatomyBridge::from_asset(&asset).unwrap();
        let b = AnatomyBridge::from_asset(&asset).unwrap();
        assert_eq!(a.summary, b.summary);
        assert_eq!(a.mesh.rest_positions, b.mesh.rest_positions);
        assert_eq!(a.mesh.tet_inv_rest, b.mesh.tet_inv_rest);
        assert_eq!(a.mesh.fibers, b.mesh.fibers);
        assert_eq!(a.mesh.pins, b.mesh.pins);
        assert_eq!(a.crowd_capsules, b.crowd_capsules);
    }

    #[test]
    fn inverse_rest_mapping_roundtrips_asset_affine() {
        let asset = default_asset();
        let bridge = AnatomyBridge::from_asset(&asset).unwrap();
        for (i, row) in asset.tet_inv_rest().iter().enumerate() {
            let m = bridge.mesh.tet_inv_rest[i];
            // Asset affine rows become columns of the solver's Dm^-1.
            // The generator inverts in f64 and stores f32; the bridge
            // recomputes in the solver's f32 math, so compare with a tight
            // scale-aware tolerance rather than requiring bit equality.
            for c in 0..3 {
                for r in 0..3 {
                    let src = row[r * 4 + c];
                    let got = m[c][r];
                    let tol = 2.0e-3 * (1.0 + src.abs().max(got.abs()));
                    assert!(
                        (src - got).abs() <= tol,
                        "tet {i} col {c} row {r}: asset {src} solver {got} tol {tol}"
                    );
                }
            }
            assert_eq!(m[0][3], 0.0);
            assert_eq!(m[1][3], 0.0);
            assert_eq!(m[2][3], 0.0);
        }
    }

    #[test]
    fn invalid_bridge_config_is_rejected() {
        let asset = default_asset();
        let mut cfg = AnatomyBridgeConfig::default();
        cfg.mu_pa = 0.0;
        assert!(build_anatomy_bridge(&asset, &cfg).is_err());
        cfg = AnatomyBridgeConfig::default();
        cfg.pin_snap_m = f32::NAN;
        assert!(build_anatomy_bridge(&asset, &cfg).is_err());
    }
}
