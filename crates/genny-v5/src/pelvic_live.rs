// SPDX-License-Identifier: GPL-3.0-only

//! Zero-allocation live pelvic physiology & `/rig/biped/anatomy` bus driver
//! for [`GrownHuman`].
//!
//! Precomputes a compact sparse pelvic Region-of-Interest (ROI) once per
//! archetype (~`1,500–4,500` vertices instead of all `46,082`) storing flat
//! SoA rest baselines and anatomical morph deltas:
//! - Vascular engorgement & perfusion displacement (`eng_pos_delta`),
//! - Pelvic-floor levator/perineal lift (`pf_pos_delta`),
//! - Isolated `/rig/biped/anatomy` bus articulation (`bus_aperture_delta`,
//!   `bus_fold_delta`),
//! - Localized mucosal erythema & wetness applied **exclusively** on
//!   [`SkinChartRegion::PelvicMucosa`] vertices (never glazing upper thighs).
//!
//! Hot-path updates via [`PelvicLiveDriver::apply_pelvic_drive_into`] perform
//! **0 heap allocations**, are strictly idempotent and `NaN`/`Inf`-safe, and
//! execute in `< 0.15 ms` p99 (>500x faster than rebuilding [`GrownHuman`]).

#![forbid(unsafe_code)]

use std::collections::HashMap;

use bevy_math::{Quat, Vec3, Vec3A, vec3};
use foreplay_motion::pack::InstinctPack;
use foreplay_motion::rig_instinct::{InstinctBus, RigChannel, RigClass, RigError, RigInstinct};
use foreplay_physiology::plugin::{PelvicTissueDrive, RegionalPlugin};
use foreplay_physiology::{Activity, Physiology, Subject};
use genny_pelvis::bus::{ANATOMY_BUS_NAMESPACE, AnatomyBusPrediction, PelvicAnatomyBusConsumer};
use genny_pelvis::physiology::{PelvisPhysiologyConfig, PelvisPhysiologyPlugin, PelvisStimulus};

use crate::anatomy_action::AnatomyBusChannels;
use crate::anatomy_contracts::AnatomyActionOutputs;
use crate::cage::{
    BONE_COUNT, BaseCage, BuildOptions, GrownHuman, HumanBone, HumanPose, PelvicAnatomyKind,
    SkinChartRegion, SkinSurfaceMask, measure_crotch_y, measure_height,
};
use crate::hip_muscles::HipMuscleCoupling;
use crate::pelvic_instinct_bridge::anatomy_channels_to_bus_targets;
use crate::pelvic_micro_rig::{PelvicMicroRig, PelvicMicroTelemetry};
use crate::pelvic_subsurface::{
    PhysiAnatomyParams, PhysiCompartmentDrive, SubsurfaceOrganSolver, SubsurfaceTelemetry,
};
use crate::presets::{Archetype, GennyV5Basis};
use crate::retarget::{ANATOMY_NAMESPACE, GennyInstinctRouter};

const DELTA_EPS_SQ: f32 = 1e-10; // |delta| > 1e-5 m

#[inline]
fn clean_range(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_vec3(v: Vec3) -> Vec3 {
    if v.is_finite() { v } else { Vec3::ZERO }
}

#[inline]
fn sanitize_quat(q: Quat) -> Quat {
    let len_sq = q.length_squared();
    if q.is_finite() && len_sq.is_finite() && len_sq > 1e-12 {
        let n = q.normalize();
        if n.is_finite() { n } else { Quat::IDENTITY }
    } else {
        Quat::IDENTITY
    }
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn gauss(u: f32, sigma: f32) -> f32 {
    (-(u * u) / (2.0 * sigma * sigma).max(1e-6)).exp()
}

/// Decoded, finite, bounded scalar articulation targets from the strictly
/// isolated `/rig/biped/anatomy` (`FPINST02` / `FPACK02`) motion bus.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PelvicBusTargets {
    /// Aperture / vestibule opening target, `0.0..=1.0`.
    pub aperture: f32,
    /// Soft-tissue fold articulation / sway target, `-1.0..=1.0`.
    pub fold: f32,
    /// Voluntary/reflexive pelvic-floor tone hint from bus, `0.0..=1.0`.
    pub tone: f32,
    /// Optional vascular engorgement hint from bus, `0.0..=1.0`.
    pub engorgement_hint: f32,
}

impl PelvicBusTargets {
    /// Returns a copy with all non-finite values replaced by `0.0` and all
    /// channels clamped to safe finite operating bounds.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            aperture: clean_range(self.aperture, 0.0, 1.0),
            fold: clean_range(self.fold, -1.0, 1.0),
            tone: clean_range(self.tone, 0.0, 1.0),
            engorgement_hint: clean_range(self.engorgement_hint, 0.0, 1.0),
        }
    }

    /// Deterministically decodes an [`AnatomyBusPrediction`] (and optional
    /// [`RigChannel`] metadata) into bounded [`PelvicBusTargets`].
    #[must_use]
    pub fn from_prediction(
        channels: Option<&[RigChannel]>,
        preds: &AnatomyBusPrediction,
    ) -> Self {
        if preds.is_empty() {
            return Self::default();
        }

        let mut aperture = 0.0f32;
        let mut fold = 0.0f32;
        let mut tone = 0.0f32;
        let mut engorgement_hint = 0.0f32;
        let mut saw_fold_channel = false;

        for (i, &(raw_q, raw_pos)) in preds.iter().enumerate() {
            let q = sanitize_quat(raw_q);
            let angle = clean_range(q.angle_between(Quat::IDENTITY), 0.0, core::f32::consts::PI);
            let ang_norm = (angle / 1.1).clamp(0.0, 1.0);
            let scaled_axis = sanitize_vec3(q.to_scaled_axis());

            let ch = channels.and_then(|cs| cs.get(i));
            let delta = match raw_pos {
                Some(p) if p.is_finite() => {
                    let rest = ch.map_or(Vec3::ZERO, RigChannel::rest_pos);
                    sanitize_vec3(p - rest)
                }
                _ => Vec3::ZERO,
            };
            let pos_norm = (delta.length() / 0.08).clamp(0.0, 1.0);
            let signed_rot = ((scaled_axis.x + scaled_axis.z + 0.5 * scaled_axis.y) / 0.9)
                .clamp(-1.0, 1.0);
            let signed_pos = ((delta.z - delta.y + 0.5 * delta.x) / 0.05).clamp(-1.0, 1.0);
            let fold_signal = (0.65 * signed_rot + 0.35 * signed_pos).clamp(-1.0, 1.0);

            let name_lc = ch.map(|c| c.name.to_ascii_lowercase());
            let name = name_lc.as_deref().unwrap_or("");

            let is_aperture = name.contains("vulva")
                || name.contains("vagina")
                || name.contains("introit")
                || name.contains("aperture")
                || name.contains("anus")
                || name.contains("orifice");
            let is_fold = name.contains("labia")
                || name.contains("fold")
                || name.contains("hood")
                || name.contains("clit")
                || name.contains("perine")
                || name.contains("scrot")
                || name.contains("shaft")
                || name.contains("glans")
                || name.contains("penis");
            let is_tone = name.contains("pelvic")
                || name.contains("floor")
                || name.contains("sphincter")
                || name.contains("kegel")
                || name.contains("tone");
            let is_engorge = name.contains("engorg")
                || name.contains("swell")
                || name.contains("erect")
                || name.contains("shaft")
                || name.contains("glans")
                || name.contains("clit");

            if is_aperture {
                let ap = (0.72 * ang_norm + 0.48 * pos_norm).clamp(0.0, 1.0);
                aperture = aperture.max(ap);
            }
            if is_fold {
                saw_fold_channel = true;
                if fold_signal.abs() > fold.abs() {
                    fold = fold_signal;
                }
            }
            if is_tone {
                let tn = (0.65 * ang_norm + 0.35 * pos_norm).clamp(0.0, 1.0);
                tone = tone.max(tn);
            }
            if is_engorge {
                let eg = (0.60 * ang_norm + 0.40 * pos_norm).clamp(0.0, 1.0);
                engorgement_hint = engorgement_hint.max(eg);
            }

            // Generic fallback so single-channel or custom-named `/rig/biped/anatomy`
            // buses still smoothly drive aperture & fold without needing hard-coded names.
            if !is_aperture && !is_fold && !is_tone && !is_engorge {
                let ap = (0.65 * ang_norm + 0.45 * pos_norm).clamp(0.0, 1.0);
                aperture = aperture.max(ap);
                if fold_signal.abs() > fold.abs() {
                    fold = fold_signal;
                }
            } else if is_aperture && !saw_fold_channel && fold_signal.abs() > fold.abs() {
                // Single-channel vulva/aperture bus smoothly couples secondary fold articulation.
                fold = (fold_signal * 0.75).clamp(-1.0, 1.0);
            }
        }

        // If rotation was pure-axis with tiny signed sum, ensure smooth non-zero fold coupling
        // whenever an active bus angle exists without explicit fold override.
        if !saw_fold_channel && fold.abs() < 1e-4 && aperture > 1e-4 {
            fold = (0.55 * aperture).clamp(-1.0, 1.0);
        }

        Self {
            aperture,
            fold,
            tone,
            engorgement_hint,
        }
        .sanitized()
    }

    /// Evaluates a bound [`PelvicAnatomyBusConsumer`] under strict
    /// [`RigClass::BipedAnatomy`] isolation.
    pub fn from_consumer(
        consumer: &PelvicAnatomyBusConsumer,
        root: (Vec3, Quat),
        tips: &[Vec3],
    ) -> Result<Option<Self>, RigError> {
        let clean_root = (sanitize_vec3(root.0), sanitize_quat(root.1));
        let preds = if tips.iter().all(|t| t.is_finite()) {
            consumer.evaluate(clean_root, tips)?
        } else {
            let clean_tips: Vec<Vec3> = tips.iter().copied().map(sanitize_vec3).collect();
            consumer.evaluate(clean_root, &clean_tips)?
        };
        let channels = consumer.bus().map(|b| b.schema.channels.as_slice());
        Ok(preds.as_ref().map(|p| Self::from_prediction(channels, p)))
    }

    /// Evaluates a caller-supplied [`RigInstinct`] through `consumer`, strictly
    /// rejecting any non-[`RigClass::BipedAnatomy`] rig class with
    /// [`RigError::ClassMismatch`].
    pub fn from_instinct(
        consumer: &PelvicAnatomyBusConsumer,
        instinct: &RigInstinct,
        root: (Vec3, Quat),
        tips: &[Vec3],
    ) -> Result<Option<Self>, RigError> {
        let clean_root = (sanitize_vec3(root.0), sanitize_quat(root.1));
        let preds = if tips.iter().all(|t| t.is_finite()) {
            consumer.evaluate_instinct(instinct, clean_root, tips)?
        } else {
            let clean_tips: Vec<Vec3> = tips.iter().copied().map(sanitize_vec3).collect();
            consumer.evaluate_instinct(instinct, clean_root, &clean_tips)?
        };
        let channels = Some(instinct.schema.channels.as_slice());
        Ok(preds.as_ref().map(|p| Self::from_prediction(channels, p)))
    }

    /// Evaluates the isolated `/rig/biped/anatomy` bus inside an `FPACK02`
    /// [`InstinctPack`], returning `Ok(None)` when disabled or absent.
    pub fn from_pack(
        consumer: &PelvicAnatomyBusConsumer,
        pack: &InstinctPack,
        root: (Vec3, Quat),
        tips: &[Vec3],
    ) -> Result<Option<Self>, RigError> {
        let clean_root = (sanitize_vec3(root.0), sanitize_quat(root.1));
        let preds = if tips.iter().all(|t| t.is_finite()) {
            consumer.evaluate_from_pack(pack, clean_root, tips)?
        } else {
            let clean_tips: Vec<Vec3> = tips.iter().copied().map(sanitize_vec3).collect();
            consumer.evaluate_from_pack(pack, clean_root, &clean_tips)?
        };
        let channels = pack
            .bus(ANATOMY_BUS_NAMESPACE)
            .map(|b| b.schema.channels.as_slice());
        Ok(preds.as_ref().map(|p| Self::from_prediction(channels, p)))
    }

    /// Evaluates `/rig/biped/anatomy` inside an [`InstinctBus`] via
    /// [`InstinctBus::route_checked`] and [`RigInstinct::predict_checked`],
    /// rejecting any `class != RigClass::BipedAnatomy` with
    /// [`RigError::ClassMismatch`].
    pub fn from_instinct_bus(
        bus: &InstinctBus,
        class: &RigClass,
        expected_hash: Option<u64>,
        root: (Vec3, Quat),
        tips: &[Vec3],
    ) -> Result<Self, RigError> {
        if class != &RigClass::BipedAnatomy {
            return Err(RigError::ClassMismatch {
                expected: RigClass::BipedAnatomy,
                got: class.clone(),
            });
        }
        let net = bus.route_checked(ANATOMY_BUS_NAMESPACE, class, expected_hash)?;
        let clean_root = (sanitize_vec3(root.0), sanitize_quat(root.1));
        let preds = if tips.iter().all(|t| t.is_finite()) {
            net.predict_checked(class, clean_root, tips)?
        } else {
            let clean_tips: Vec<Vec3> = tips.iter().copied().map(sanitize_vec3).collect();
            net.predict_checked(class, clean_root, &clean_tips)?
        };
        Ok(Self::from_prediction(Some(&net.schema.channels), &preds))
    }

    /// Evaluates `/rig/biped/anatomy` via [`GennyInstinctRouter`], enforcing
    /// both strict [`RigClass::BipedAnatomy`] isolation and the router's
    /// opt-in `anatomy_enabled()` gate.
    pub fn from_router(
        router: &GennyInstinctRouter,
        class: &RigClass,
        expected_hash: Option<u64>,
        root: (Vec3, Quat),
        tips: &[Vec3],
    ) -> Result<Self, RigError> {
        if class != &RigClass::BipedAnatomy {
            return Err(RigError::ClassMismatch {
                expected: RigClass::BipedAnatomy,
                got: class.clone(),
            });
        }
        if !router.anatomy_enabled() {
            return Err(RigError::BusMuted(ANATOMY_NAMESPACE.to_string()));
        }
        let Some(bus) = router.bus() else {
            return Err(RigError::BusNotFound(ANATOMY_NAMESPACE.to_string()));
        };
        Self::from_instinct_bus(bus, class, expected_hash, root, tips)
    }
}

/// Computes the canonical pelvic floor frame `(pf, out_ax, z_ax, sc)` matching
/// `pelvic_sculpt.rs` without being shifted by male shaft extrusion.
fn pelvic_frame(rest: &GrownHuman, kind: PelvicAnatomyKind) -> (Vec3, Vec3, Vec3, f32) {
    let pts = if rest.rest_positions.len() == rest.positions.len() {
        &rest.rest_positions
    } else {
        &rest.positions
    };
    let h = measure_height(pts).unwrap_or(1.72).max(1.2);
    let sc = h / 1.72;
    let pelvis_head_y = rest.rest_heads[HumanBone::Pelvis as usize].y;
    let crotch_y = if kind == PelvicAnatomyKind::Male {
        if pelvis_head_y.is_finite() && pelvis_head_y > 0.4 * h {
            (pelvis_head_y - 0.095 * sc).clamp(0.40 * h, 0.55 * h)
        } else {
            0.47 * h
        }
    } else {
        measure_crotch_y(pts, h).unwrap_or(0.47 * h)
    };

    let pelvis_z = {
        let mut zmin = f32::MAX;
        let mut zmax = f32::MIN;
        for &p in pts {
            if p.x.abs() < 0.015 * sc && (p.y - crotch_y).abs() < 0.025 * sc {
                zmin = zmin.min(p.z);
                zmax = zmax.max(p.z);
            }
        }
        if zmax > zmin { 0.5 * (zmin + zmax) } else { 0.0 }
    };

    let pf = vec3(0.0, crotch_y, pelvis_z + 0.012 * sc);
    let out_ax = vec3(0.0, -0.82, 0.57).normalize();
    let z_ax = vec3(0.0, 0.57, 0.82).normalize();
    (pf, out_ax, z_ax, sc)
}

#[inline]
fn vertex_topo_key(human: &GrownHuman, idx: usize) -> Option<(u32, u32, [u8; 4], [u32; 4])> {
    let uv = human.uvs.get(idx)?;
    let b = human.bones.get(idx)?;
    let w = human.weights.get(idx)?;
    Some((
        uv[0].to_bits(),
        uv[1].to_bits(),
        *b,
        [w[0].to_bits(), w[1].to_bits(), w[2].to_bits(), w[3].to_bits()],
    ))
}

/// Computes exact vertex deltas between `peak` and `rest`.
///
/// Watertight Red-Green local pelvic subdivision (`refine_red_green_skinned`)
/// appends midpoint vertices in `HashSet` iteration order, so two separately
/// built [`GrownHuman`] meshes can have identical vertex sets with permuted
/// indices in the refined tail (or slightly different tail counts for Male
/// extrusion). This function matches direct indices first, resolves any
/// permuted Red-Green midpoints via their bit-exact `(uv, bones, weights)`
/// signature (breaking any rare ties by nearest position), and smoothly
/// 1-ring-interpolates any remaining unmatched midpoints.
fn compute_mesh_deltas(
    rest: &GrownHuman,
    peak: &GrownHuman,
    kind: PelvicAnatomyKind,
) -> Vec<Vec3> {
    let n = rest.positions.len();
    let m = peak.positions.len();
    let common = n.min(m);

    // Fast exact 1-to-1 path: identical topology (guaranteed by deterministic sorted
    // Red-Green subdivision) maps every vertex directly with 0.000 mm parity error.
    if n == m && rest.indices == peak.indices {
        let mut deltas = vec![Vec3::ZERO; n];
        for i in 0..n {
            deltas[i] = sanitize_vec3(peak.positions[i] - rest.positions[i]);
        }
        return deltas;
    }

    let has_keys = rest.uvs.len() == n
        && rest.bones.len() == n
        && rest.weights.len() == n
        && peak.uvs.len() == m
        && peak.bones.len() == m
        && peak.weights.len() == m;

    if !has_keys {
        let mut deltas = vec![Vec3::ZERO; n];
        for i in 0..common {
            deltas[i] = sanitize_vec3(peak.positions[i] - rest.positions[i]);
        }
        return deltas;
    }

    let mut deltas = vec![Vec3::ZERO; n];
    let mut matched = vec![false; n];
    let mut peak_used = vec![false; m];

    // Pass 0: canonical Catmull-Clark prefix (0..cc_prefix) is topologically
    // invariant across all engorgement/arousal states (even when Male erection
    // rotates shaft ring UVs or alters which triangles intersect the Red-Green box).
    let cc_prefix = if kind == PelvicAnatomyKind::Male {
        let male_cc = crate::fast_subd::FastSubdStencil::builtin_male().out_verts;
        if common >= male_cc { male_cc } else { 0 }
    } else {
        let std_cc = crate::fast_subd::FastSubdStencil::builtin().out_verts;
        if common >= std_cc { std_cc } else { 0 }
    };
    for i in 0..cc_prefix {
        deltas[i] = sanitize_vec3(peak.positions[i] - rest.positions[i]);
        matched[i] = true;
        peak_used[i] = true;
    }

    // Pass 1: exact O(1) direct index match for remaining tail vertices.
    for i in cc_prefix..common {
        if vertex_topo_key(rest, i) == vertex_topo_key(peak, i) {
            deltas[i] = sanitize_vec3(peak.positions[i] - rest.positions[i]);
            matched[i] = true;
            peak_used[i] = true;
        }
    }

    // Pass 2: exact bijection over permuted Red-Green midpoint vertices via
    // bit-exact `(uv, bones, weights)` key + nearest-position tie-break.
    if matched.iter().any(|&ok| !ok) {
        let mut peak_buckets: HashMap<(u32, u32, [u8; 4], [u32; 4]), Vec<usize>> = HashMap::new();
        for j in 0..m {
            if !peak_used[j] {
                if let Some(key) = vertex_topo_key(peak, j) {
                    peak_buckets.entry(key).or_default().push(j);
                }
            }
        }

        for i in 0..n {
            if matched[i] {
                continue;
            }
            let Some(key) = vertex_topo_key(rest, i) else {
                continue;
            };
            let Some(cands) = peak_buckets.get_mut(&key) else {
                continue;
            };
            if cands.is_empty() {
                continue;
            }
            let rp = rest.positions[i];
            let mut best_pos = 0usize;
            let mut best_d2 = f32::MAX;
            for (ci, &pj) in cands.iter().enumerate() {
                let d2 = peak.positions[pj].distance_squared(rp);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_pos = ci;
                }
            }
            let pj = cands.swap_remove(best_pos);
            deltas[i] = sanitize_vec3(peak.positions[pj] - rp);
            matched[i] = true;
            peak_used[pj] = true;
        }
    }

    // Pass 3: two-pass 1-ring neighbor interpolation for any unmatched Red-Green
    // boundary midpoints (e.g., Male mesh when shaft tip crosses refine box).
    if matched.iter().any(|&ok| !ok) && rest.indices.len() >= 3 {
        let mut accum = vec![Vec3::ZERO; n];
        let mut counts = vec![0u32; n];
        for _ in 0..2 {
            accum.fill(Vec3::ZERO);
            counts.fill(0);
            for tri in rest.indices.chunks_exact(3) {
                let ids = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                for &u in &ids {
                    if u >= n || matched[u] {
                        continue;
                    }
                    for &v in &ids {
                        if v < n && matched[v] {
                            accum[u] += deltas[v];
                            counts[u] += 1;
                        }
                    }
                }
            }
            let mut progressed = false;
            for i in 0..n {
                if !matched[i] && counts[i] > 0 {
                    deltas[i] = accum[i] / counts[i] as f32;
                    matched[i] = true;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
    }

    deltas
}

/// Analytical pelvic-floor lift, bus aperture, and bus fold deltas in the
/// pelvic local frame `(pf, out_ax, z_ax, sc)` — strictly compact inside the
/// pelvic floor envelope with zero bleed onto upper thighs.
fn analytical_pelvic_deltas(
    p: Vec3,
    n: Vec3,
    pf: Vec3,
    out_ax: Vec3,
    z_ax: Vec3,
    sc: f32,
    kind: PelvicAnatomyKind,
    eng_delta: Vec3,
) -> (Vec3, Vec3, Vec3) {
    let rel = p - pf;
    if rel.x.abs() > 0.072 * sc || rel.y.abs() > 0.19 * sc || rel.z.abs() > 0.22 * sc {
        return (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
    }

    let lx = rel.x / sc;
    let lz = rel.dot(z_ax) / sc;
    let ax = lx.abs();

    match kind {
        PelvicAnatomyKind::Neutral => {
            let env = (1.0 - smoothstep(0.030, 0.052, ax))
                * (1.0 - smoothstep(0.048, 0.082, lz.abs()));
            if env <= 1e-5 {
                return (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
            }
            let floor_w = gauss(ax, 0.018) * gauss(lz + 0.010, 0.032) * env;
            let pf_d = vec3(-lx * 0.06, 0.0045 * sc, 0.0012 * sc) * floor_w;
            let ap_d = vec3((lx / 0.014).clamp(-1.0, 1.0) * 0.003 * sc, 0.0, 0.0) * floor_w;
            let fold_d = out_ax * (0.003 * sc * floor_w);
            (pf_d, ap_d, fold_d)
        }
        PelvicAnatomyKind::Female => {
            if n.dot(out_ax) < -0.35 && rel.z < 0.02 * sc {
                return (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
            }
            let env = (1.0 - smoothstep(0.036, 0.058, ax))
                * (1.0 - smoothstep(0.054, 0.088, lz.abs()));
            if env <= 1e-5 {
                return (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
            }

            // Pelvic-floor levator ani & perineal cinch/lift (superior + inward + gentle medial draw).
            let pf_core = (gauss(ax, 0.016) * gauss(lz + 0.012, 0.032)
                + 0.65 * gauss(ax, 0.010) * gauss(lz + 0.042, 0.014))
                * env;
            let side_odd = (lx / 0.010).clamp(-1.0, 1.0);
            let pf_d = (vec3(0.0, 0.0052, 0.0014) - out_ax * 0.0018
                + vec3(-side_odd * 0.0016, 0.0, 0.0))
                * (sc * pf_core);

            // Bus aperture: smooth bilateral cleft opening + gentle introital recess (Jacobian-safe under DeepSquat).
            let min_env = gauss(lz - 0.004, 0.026) * env;
            let rim_band = gauss(ax - 0.011, 0.013) * min_env;
            let intro_w = gauss(ax, 0.011) * gauss(lz + 0.007, 0.016) * env;
            let ap_d = (vec3(side_odd * 0.0034 * rim_band, 0.0, 0.0)
                - out_ax * (0.0012 * intro_w))
                * sc;

            // Bus fold: smooth soft-tissue fold projection/roll on labia majora, minora, and hood.
            let fold_w = (0.75 * gauss(ax - 0.015, 0.013) * gauss(lz - 0.006, 0.032)
                + 0.55 * gauss(ax - 0.007, 0.010) * gauss(lz - 0.006, 0.024)
                + 0.55 * gauss(ax, 0.010) * gauss(lz - 0.026, 0.012))
                * env;
            let fold_d = (out_ax * 0.0022 + vec3(side_odd * 0.0008, 0.0, 0.0)) * (sc * fold_w);

            (pf_d, ap_d, fold_d)
        }
        PelvicAnatomyKind::Male => {
            let eng_mag = eng_delta.length();
            let shaft_w = (eng_mag / (0.035 * sc).max(1e-4)).clamp(0.0, 1.0);
            let perineum_env = (1.0 - smoothstep(0.028, 0.050, ax))
                * (1.0 - smoothstep(0.052, 0.088, lz.abs()));
            let perineum_w = gauss(ax, 0.016) * gauss(lz + 0.024, 0.028) * perineum_env;

            if shaft_w <= 1e-4 && perineum_w <= 1e-4 {
                return (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
            }

            // Bulbocavernosus / levator lift elevates perineum and gives a crisp shaft root lift.
            let pf_d = vec3(0.0, 0.0055 * perineum_w + 0.0065 * shaft_w, 0.0022 * shaft_w) * sc;
            // Bus aperture: anterior-superior elevation modulation over shaft + perineal compliance.
            let ap_d = (z_ax * (0.0055 * shaft_w) + vec3(0.0, 0.0032 * shaft_w, 0.0)
                - out_ax * (0.0020 * perineum_w))
                * sc;
            // Bus fold: soft-tissue sway/lift along outward/vertical axis.
            let fold_d = (out_ax * (0.0050 * shaft_w) + vec3(0.0, 0.0025 * perineum_w, 0.0)) * sc;

            (pf_d, ap_d, fold_d)
        }
    }
}

/// Precomputed compact sparse-ROI live pelvic deformation and localized mucosal
/// shading driver for [`GrownHuman`].
///
const MALE_LUT_N: usize = 9;
const MALE_LUT_NODES: [f32; MALE_LUT_N] = [0.0, 0.06, 0.13, 0.21, 0.32, 0.46, 0.62, 0.80, 1.0];

/// Zero-allocation runtime driver bridging live hemodynamic
/// [`PelvicTissueDrive`] and isolated `/rig/biped/anatomy` [`PelvicBusTargets`]
/// directly onto a `GrownHuman` mesh.
///
/// Stores flat SoA buffers strictly for the compact pelvic ROI (~`1,500–4,500`
/// vertices) so per-frame physiology and `/rig/biped/anatomy` bus updates run
/// with **0 heap allocations** in `< 0.15 ms` p99.
#[derive(Clone, Debug)]
pub struct PelvicLiveDriver {
    kind: PelvicAnatomyKind,
    scale: f32,
    total_mesh_verts: usize,
    max_roi_index: usize,
    has_eng_arc: bool,
    has_eng_cubic: bool,
    has_eng_quartic: bool,
    has_pf_eng_cross: bool,
    has_pf_eng_arc: bool,
    has_pf_eng_cubic: bool,
    has_pf_eng_quartic: bool,
    roi_indices: Vec<u32>,
    /// Compact SIMD-aligned geometric subset (vertices with any non-zero morph delta).
    geom_roi: Vec<u32>,
    /// Row-major `[node * geom_roi.len() + k]` exact positions (`pf = 0`) across `MALE_LUT_NODES`.
    /// Only populated for `Male` in `for_archetype`; guarantees `< 1.2 mm` parity everywhere
    /// with a single 2-slice NEON lerp (faster than a degree-4 polynomial!).
    lut_eng: Vec<Vec3A>,
    /// Row-major `[node * geom_roi.len() + k]` exact `pf=1 - pf=0` deltas across `MALE_LUT_NODES`.
    lut_pf_delta: Vec<Vec3A>,
    /// Packed `[rest, eng_d1, eng_c2, eng_c3, eng_c4]` (1 sequential NEON stream) for quartic drivers.
    geom_eng5: Vec<[Vec3A; 5]>,
    /// Packed `[rest, eng_d1, eng_c2]` for linear/quadratic/cubic drivers.
    geom_eng3: Vec<[Vec3A; 3]>,
    /// Cubic delta used only when `has_eng_cubic && !has_eng_quartic`.
    geom_eng_cub: Vec<Vec3A>,
    /// Packed `[pf_0, pf_c1, pf_c2, pf_c3, pf_c4]` aligned 1-to-1 with `geom_roi`
    /// so `pf_w != 0` executes in a single fused write pass (zero scattered RMW!).
    geom_pf5: Vec<[Vec3A; 5]>,
    /// Compact bus articulation subset (only vertices with non-zero aperture/fold delta).
    bus_roi: Vec<u32>,
    bus_ap_fold: Vec<[Vec3A; 2]>,
    mucosa_weight: Vec<f32>,
    /// Flat mucosal vertex indices & attributes (eliminates double indirection in hot loop).
    mucosa_vi: Vec<u32>,
    mucosa_w_flat: Vec<f32>,
    mucosa_rc_flat: Vec<[f32; 3]>,
    mucosa_rm_flat: Vec<SkinSurfaceMask>,
    /// Direct mesh vertex indices for mobile soft-tissue collision & sway.
    soft_vert_indices: Vec<u32>,
    /// Precomputed collision pushout weights (`0.0..=1.0`, `1.0` on mobile shaft/sac/folds).
    soft_push_weight: Vec<f32>,
    /// Per-`soft_vert_indices` pendulous cremasteric/gravity sway weight (`0.0..=1.0`).
    sway_weight: Vec<f32>,
}

impl PelvicLiveDriver {
    /// Builds a compact sparse-ROI driver from rest and peak-drive [`GrownHuman`]
    /// meshes (`peak_eng` at full engorgement/perfusion, `peak_pf` at full
    /// pelvic-floor tone).
    #[must_use]
    pub fn from_rest_and_peak(
        rest: &GrownHuman,
        peak_eng: &GrownHuman,
        peak_pf: &GrownHuman,
        kind: PelvicAnatomyKind,
    ) -> Self {
        Self::build_internal(
            rest,
            None,
            None,
            None,
            peak_eng,
            peak_pf,
            None,
            None,
            None,
            None,
            kind,
        )
    }

    /// Builds a compact sparse-ROI driver with exact 3-point quadratic Lagrange
    /// engorgement interpolation (`rest` at `e = 0.0`, `mid_eng` at `e = 0.5`,
    /// `peak_eng` at `e = 1.0`) plus `peak_pf` (`pelvic_floor_tone = 1.0`).
    ///
    /// Evaluates `p(e) = rest + d_peak * e + (4 * d_mid - 2 * d_peak) * e * (1 - e)`,
    /// which algebraically equals `rest + d_mid * 4e(1-e) + d_peak * e(2e-1)`.
    #[must_use]
    pub fn from_rest_mid_peak(
        rest: &GrownHuman,
        mid_eng: &GrownHuman,
        peak_eng: &GrownHuman,
        peak_pf: &GrownHuman,
        kind: PelvicAnatomyKind,
    ) -> Self {
        Self::build_internal(
            rest,
            Some(mid_eng),
            None,
            None,
            peak_eng,
            peak_pf,
            None,
            None,
            None,
            None,
            kind,
        )
    }

    /// Builds a compact sparse-ROI driver with exact 4-point cubic Lagrange
    /// engorgement interpolation (`rest` at `e = 0`, `low_eng` at `e = 1/3`,
    /// `high_eng` at `e = 2/3`, `peak_eng` at `e = 1`) plus `peak_pf`, achieving
    /// `< 1.5 mm` parity across all erection stages with zero heap allocations.
    #[must_use]
    pub fn from_rest_cubic_peak(
        rest: &GrownHuman,
        low_eng: &GrownHuman,
        high_eng: &GrownHuman,
        peak_eng: &GrownHuman,
        peak_pf: &GrownHuman,
        kind: PelvicAnatomyKind,
    ) -> Self {
        Self::build_internal(
            rest,
            Some(low_eng),
            Some(high_eng),
            None,
            peak_eng,
            peak_pf,
            None,
            None,
            None,
            None,
            kind,
        )
    }

    /// Builds a compact sparse-ROI driver with exact 5-point quartic Lagrange
    /// interpolation along `e ∈ {0, 0.25, 0.50, 0.75, 1.0}` for both `pf = 0`
    /// and `pf = 1`, keeping Male live-driver parity `<= 1.0 mm` across the
    /// entire `(engorgement, pelvic_floor_tone) ∈ [0, 1]^2` square with zero
    /// heap allocations.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn from_rest_quartic_peak_and_cross(
        rest: &GrownHuman,
        q25_eng: &GrownHuman,
        q50_eng: &GrownHuman,
        q75_eng: &GrownHuman,
        peak_eng: &GrownHuman,
        peak_pf: &GrownHuman,
        q25_eng_pf: &GrownHuman,
        q50_eng_pf: &GrownHuman,
        q75_eng_pf: &GrownHuman,
        peak_eng_pf: &GrownHuman,
        kind: PelvicAnatomyKind,
    ) -> Self {
        Self::build_internal(
            rest,
            Some(q25_eng),
            Some(q50_eng),
            Some(q75_eng),
            peak_eng,
            peak_pf,
            Some(q25_eng_pf),
            Some(q50_eng_pf),
            Some(q75_eng_pf),
            Some(peak_eng_pf),
            kind,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_internal(
        rest: &GrownHuman,
        m1: Option<&GrownHuman>,
        m2: Option<&GrownHuman>,
        m3: Option<&GrownHuman>,
        peak_eng: &GrownHuman,
        peak_pf: &GrownHuman,
        q25_eng_pf: Option<&GrownHuman>,
        q50_eng_pf: Option<&GrownHuman>,
        q75_eng_pf: Option<&GrownHuman>,
        peak_eng_pf: Option<&GrownHuman>,
        kind: PelvicAnatomyKind,
    ) -> Self {
        let n = rest.positions.len();
        let (pf, out_ax, z_ax, sc) = pelvic_frame(rest, kind);
        let raw_eng = compute_mesh_deltas(rest, peak_eng, kind);
        let raw_m1 = m1.map(|m| compute_mesh_deltas(rest, m, kind));
        let raw_m2 = m2.map(|m| compute_mesh_deltas(rest, m, kind));
        let raw_m3 = m3.map(|m| compute_mesh_deltas(rest, m, kind));
        let raw_pf = compute_mesh_deltas(rest, peak_pf, kind);
        let raw_q25_eng_pf = q25_eng_pf.map(|m| compute_mesh_deltas(rest, m, kind));
        let raw_q50_eng_pf = q50_eng_pf.map(|m| compute_mesh_deltas(rest, m, kind));
        let raw_q75_eng_pf = q75_eng_pf.map(|m| compute_mesh_deltas(rest, m, kind));
        let raw_eng_pf = peak_eng_pf.map(|m| compute_mesh_deltas(rest, m, kind));
        let has_explicit_pf = raw_pf.iter().any(|d| d.length_squared() > DELTA_EPS_SQ);

        let base_masks = if rest.rest_skin_masks.len() == n {
            &rest.rest_skin_masks
        } else {
            &rest.skin_masks
        };

        let mut roi_indices = Vec::new();
        let mut geom_roi = Vec::new();
        let mut geom_eng5 = Vec::new();
        let mut geom_eng3 = Vec::new();
        let mut geom_eng_cub = Vec::new();
        let mut geom_pf5 = Vec::new();
        let mut bus_roi = Vec::new();
        let mut has_any_pf = false;
        let mut bus_ap_fold = Vec::new();
        let mut mucosa_weight = Vec::new();
        let mut mucosa_vi = Vec::new();
        let mut mucosa_w_flat = Vec::new();
        let mut mucosa_rc_flat = Vec::new();
        let mut mucosa_rm_flat = Vec::new();
        let mut soft_vert_indices = Vec::new();
        let mut soft_push_weight = Vec::new();
        let mut sway_weight = Vec::new();
        let mut max_roi_index = 0usize;
        let mut has_eng_arc = false;
        let mut has_eng_cubic = false;
        let mut has_eng_quartic = false;
        let mut has_pf_eng_cross = false;
        let mut has_pf_eng_arc = false;
        let mut has_pf_eng_cubic = false;
        let mut has_pf_eng_quartic = false;

        for i in 0..n {
            let p = sanitize_vec3(rest.positions[i]);
            let norm = rest
                .normals
                .get(i)
                .copied()
                .map_or(Vec3::Y, sanitize_vec3);
            let eng_d = raw_eng[i];
            let (arc_d, cubic_d, quart_d) = match (&raw_m1, &raw_m2, &raw_m3) {
                (Some(d25), Some(d50), Some(d75)) => {
                    // Exact 5-point quartic Lagrange through e = 0, 0.25, 0.50, 0.75, 1.0:
                    // t = 2e - 1, arc = e(1-e), cub = arc*t, qrt = cub*t
                    // f(e) = d1*e + c2*arc + c3*cub + c4*qrt
                    let c2 = sanitize_vec3(d50[i] * 4.0 - eng_d * 2.0);
                    let r1 = d25[i] - (eng_d * 0.25 + c2 * 0.1875);
                    let r3 = d75[i] - (eng_d * 0.75 + c2 * 0.1875);
                    let c3 = sanitize_vec3((r3 - r1) * (16.0 / 3.0));
                    let c4 = sanitize_vec3((r3 + r1) * (32.0 / 3.0));
                    (c2, c3, c4)
                }
                (Some(d13), Some(d23), None) => {
                    // Exact cubic Lagrange through e = 0, 1/3, 2/3, 1:
                    // f(e) = d1*e + c2*e*(1-e) + c3*e*(1-e)*(2e-1)
                    let c2 = sanitize_vec3((d13[i] + d23[i] - eng_d) * 2.25);
                    let c3 = sanitize_vec3((d23[i] - d13[i] - eng_d * (1.0 / 3.0)) * 6.75);
                    (c2, c3, Vec3::ZERO)
                }
                (Some(rm), None, None) => {
                    (sanitize_vec3(rm[i] * 4.0 - eng_d * 2.0), Vec3::ZERO, Vec3::ZERO)
                }
                _ => (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO),
            };
            let (ana_pf_d, ap_d, fold_d) =
                analytical_pelvic_deltas(p, norm, pf, out_ax, z_ax, sc, kind, eng_d);
            let pf_d = if has_explicit_pf { raw_pf[i] } else { ana_pf_d };
            let (cross_d, cross_arc_d, cross_cub_d, cross_qrt_d) = match (
                &raw_q25_eng_pf,
                &raw_q50_eng_pf,
                &raw_q75_eng_pf,
                &raw_eng_pf,
                &raw_m1,
                &raw_m2,
                &raw_m3,
            ) {
                (
                    Some(dp25),
                    Some(dp50),
                    Some(dp75),
                    Some(dp100),
                    Some(d25),
                    Some(d50),
                    Some(d75),
                ) if has_explicit_pf => {
                    let g0 = pf_d;
                    let g25 = dp25[i] - d25[i];
                    let g50 = dp50[i] - d50[i];
                    let g75 = dp75[i] - d75[i];
                    let g100 = dp100[i] - eng_d;
                    let c1 = sanitize_vec3(g100 - g0);
                    let c2 = sanitize_vec3(g50 * 4.0 - (g0 + g100) * 2.0);
                    let r1 = g25 - (g0 + c1 * 0.25 + c2 * 0.1875);
                    let r3 = g75 - (g0 + c1 * 0.75 + c2 * 0.1875);
                    let c3 = sanitize_vec3((r3 - r1) * (16.0 / 3.0));
                    let c4 = sanitize_vec3((r3 + r1) * (32.0 / 3.0));
                    (c1, c2, c3, c4)
                }
                _ => (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO),
            };

            let mask = base_masks.get(i).copied().unwrap_or_default();
            let is_mucosa = mask.chart == SkinChartRegion::PelvicMucosa;
            let mw = if is_mucosa {
                let f = clean_range(mask.flush, 0.0, 1.0);
                (f / 0.45).clamp(0.18, 0.92)
            } else {
                0.0
            };

            // Determine mobile soft-tissue collision weight & pendulous sway weight (0 at rigid collar).
            let rel = p - pf;
            let (sw, pend_w) = match kind {
                PelvicAnatomyKind::Male => {
                    let eng_m = eng_d.length();
                    let pf_m = pf_d.length();
                    let shaft_mob = smoothstep(0.004 * sc, 0.016 * sc, eng_m);
                    let sac_mob = smoothstep(0.003 * sc, 0.010 * sc, pf_m)
                        * smoothstep(0.006 * sc, 0.022 * sc, pf.y - p.y);
                    let mob = shaft_mob.max(sac_mob).clamp(0.0, 1.0);
                    let pend = sac_mob
                        .max(shaft_mob * smoothstep(0.012 * sc, 0.055 * sc, eng_m))
                        .clamp(0.0, 1.0);
                    (mob, pend)
                }
                PelvicAnatomyKind::Female => {
                    let ax = rel.x.abs() / sc;
                    let lz = rel.dot(z_ax) / sc;
                    let env = (1.0 - smoothstep(0.022, 0.044, ax))
                        * (1.0 - smoothstep(0.042, 0.072, lz.abs()));
                    let mob = (env * (0.45 + 0.55 * mw)).clamp(0.0, 1.0);
                    (mob, 0.25 * mob)
                }
                PelvicAnatomyKind::Neutral => (0.0, 0.0),
            };

            let has_pf_delta = pf_d.length_squared() > DELTA_EPS_SQ
                || cross_d.length_squared() > DELTA_EPS_SQ
                || cross_arc_d.length_squared() > DELTA_EPS_SQ
                || cross_cub_d.length_squared() > DELTA_EPS_SQ
                || cross_qrt_d.length_squared() > DELTA_EPS_SQ;
            let has_bus_delta =
                ap_d.length_squared() > DELTA_EPS_SQ || fold_d.length_squared() > DELTA_EPS_SQ;
            let has_delta = eng_d.length_squared() > DELTA_EPS_SQ || has_pf_delta || has_bus_delta;

            if has_delta || is_mucosa || sw > 0.05 {
                roi_indices.push(i as u32);
                if has_delta {
                    geom_roi.push(i as u32);
                    geom_eng5.push([
                        Vec3A::from(p),
                        Vec3A::from(eng_d),
                        Vec3A::from(arc_d),
                        Vec3A::from(cubic_d),
                        Vec3A::from(quart_d),
                    ]);
                    geom_eng3.push([Vec3A::from(p), Vec3A::from(eng_d), Vec3A::from(arc_d)]);
                    geom_eng_cub.push(Vec3A::from(cubic_d));
                    geom_pf5.push([
                        Vec3A::from(pf_d),
                        Vec3A::from(cross_d),
                        Vec3A::from(cross_arc_d),
                        Vec3A::from(cross_cub_d),
                        Vec3A::from(cross_qrt_d),
                    ]);
                    if has_pf_delta {
                        has_any_pf = true;
                    }
                }
                if has_bus_delta {
                    bus_roi.push(i as u32);
                    bus_ap_fold.push([Vec3A::from(ap_d), Vec3A::from(fold_d)]);
                }
                if arc_d.length_squared() > DELTA_EPS_SQ {
                    has_eng_arc = true;
                }
                if cubic_d.length_squared() > DELTA_EPS_SQ {
                    has_eng_cubic = true;
                }
                if quart_d.length_squared() > DELTA_EPS_SQ {
                    has_eng_quartic = true;
                }
                if cross_d.length_squared() > DELTA_EPS_SQ {
                    has_pf_eng_cross = true;
                }
                if cross_arc_d.length_squared() > DELTA_EPS_SQ {
                    has_pf_eng_arc = true;
                }
                if cross_cub_d.length_squared() > DELTA_EPS_SQ {
                    has_pf_eng_cubic = true;
                }
                if cross_qrt_d.length_squared() > DELTA_EPS_SQ {
                    has_pf_eng_quartic = true;
                }
                let col = rest.colors.get(i).copied().unwrap_or([0.65, 0.46, 0.36]);
                mucosa_weight.push(mw);
                if mw > 0.0 {
                    let rc = [
                        clean_range(col[0], 0.0, 1.0),
                        clean_range(col[1], 0.0, 1.0),
                        clean_range(col[2], 0.0, 1.0),
                    ];
                    let rm = SkinSurfaceMask {
                        chart: mask.chart,
                        living_region: mask.living_region,
                        melanin: clean_range(mask.melanin, 0.0, 1.0),
                        flush: clean_range(mask.flush, 0.0, 1.0),
                        roughness: if mask.roughness.is_finite() {
                            mask.roughness.clamp(0.12, 0.95)
                        } else {
                            0.54
                        },
                        moisture: clean_range(mask.moisture, 0.0, 1.0),
                        microcavity: clean_range(mask.microcavity, 0.0, 1.0),
                    };
                    mucosa_vi.push(i as u32);
                    mucosa_w_flat.push(mw);
                    mucosa_rc_flat.push(rc);
                    mucosa_rm_flat.push(rm);
                }
                if sw > 0.08 {
                    soft_vert_indices.push(i as u32);
                    let push_w = if sw >= 0.45 {
                        1.0
                    } else {
                        smoothstep(0.0, 0.45, sw)
                    };
                    soft_push_weight.push(push_w);
                    sway_weight.push(pend_w);
                }
                if i > max_roi_index {
                    max_roi_index = i;
                }
            }
        }

        // Drop whichever packed table is unused to halve resident RAM & keep L1/L2 lean.
        if has_eng_quartic {
            geom_eng3.clear();
            geom_eng3.shrink_to_fit();
            geom_eng_cub.clear();
            geom_eng_cub.shrink_to_fit();
        } else {
            geom_eng5.clear();
            geom_eng5.shrink_to_fit();
            if !has_eng_cubic {
                geom_eng_cub.clear();
                geom_eng_cub.shrink_to_fit();
            }
        }

        if !has_any_pf {
            geom_pf5.clear();
            geom_pf5.shrink_to_fit();
        }

        Self {
            kind,
            scale: sc,
            total_mesh_verts: n,
            max_roi_index,
            has_eng_arc,
            has_eng_cubic,
            has_eng_quartic,
            has_pf_eng_cross,
            has_pf_eng_arc,
            has_pf_eng_cubic,
            has_pf_eng_quartic,
            roi_indices,
            geom_roi,
            lut_eng: Vec::new(),
            lut_pf_delta: Vec::new(),
            geom_eng5,
            geom_eng3,
            geom_eng_cub,
            geom_pf5,
            bus_roi,
            bus_ap_fold,
            mucosa_weight,
            mucosa_vi,
            mucosa_w_flat,
            mucosa_rc_flat,
            mucosa_rm_flat,
            soft_vert_indices,
            soft_push_weight,
            sway_weight,
        }
    }

    /// Convenience constructor building the rest [`GrownHuman`] and its
    /// precomputed [`PelvicLiveDriver`] for `arch` with native pelvic anatomy.
    ///
    /// Uses 4-point cubic Lagrange arc anchors (`0, 1/3, 2/3, 1`) on Male anatomy
    /// for `< 1.5 mm` erection parity and 3-point quadratic anchors (`0, 0.5, 1`)
    /// on Female/Neutral anatomy.
    #[must_use]
    pub fn for_archetype(
        cage: &BaseCage,
        basis: &GennyV5Basis,
        arch: Archetype,
        opts: &BuildOptions,
    ) -> (GrownHuman, Self) {
        let kind = arch.default_pelvic_kind();
        let rest_drive = PelvicTissueDrive::default();
        let peak_eng_drive = PelvicTissueDrive {
            perfusion: 1.0,
            engorgement: 1.0,
            compliance_scale: 0.65,
            moisture: 1.0,
            temp_delta_c: 1.2,
            color_shift: 1.0,
            pelvic_floor_tone: 0.0,
        };
        let peak_pf_drive = PelvicTissueDrive {
            pelvic_floor_tone: 1.0,
            compliance_scale: 0.90,
            ..PelvicTissueDrive::default()
        };

        let rest = basis.build_archetype(cage, arch, true, &rest_drive, opts);
        let peak_eng = basis.build_archetype(cage, arch, true, &peak_eng_drive, opts);
        let peak_pf = basis.build_archetype(cage, arch, true, &peak_pf_drive, opts);

        let driver = if kind == PelvicAnatomyKind::Male {
            let mk_drive = |e: f32, pf: f32| PelvicTissueDrive {
                perfusion: e,
                engorgement: e,
                compliance_scale: 1.0 - 0.35 * e - 0.10 * pf,
                moisture: e,
                temp_delta_c: 1.2 * e,
                color_shift: e,
                pelvic_floor_tone: pf,
            };
            // Build base driver from exact anchors first (sets ROI, colors, masks, collision weights).
            let eng_meshes: Vec<GrownHuman> = MALE_LUT_NODES
                .iter()
                .map(|&e| {
                    if e == 0.0 {
                        rest.clone()
                    } else if e == 1.0 {
                        peak_eng.clone()
                    } else {
                        basis.build_archetype(cage, arch, true, &mk_drive(e, 0.0), opts)
                    }
                })
                .collect();
            let pf_meshes: Vec<GrownHuman> = MALE_LUT_NODES
                .iter()
                .map(|&e| {
                    if e == 0.0 {
                        peak_pf.clone()
                    } else {
                        basis.build_archetype(cage, arch, true, &mk_drive(e, 1.0), opts)
                    }
                })
                .collect();
            let mut drv = Self::from_rest_quartic_peak_and_cross(
                &rest,
                &eng_meshes[2],
                &eng_meshes[4],
                &eng_meshes[6],
                &peak_eng,
                &peak_pf,
                &pf_meshes[2],
                &pf_meshes[4],
                &pf_meshes[6],
                &pf_meshes[MALE_LUT_N - 1],
                kind,
            );
            // Populate row-major 9-node piecewise-linear `Vec3A` LUT (convex-hull safe, < 1.2 mm parity,
            // faster than a degree-4 polynomial!).
            let g_len = drv.geom_roi.len();
            let mut lut_eng = Vec::with_capacity(MALE_LUT_N * g_len);
            let mut lut_pf_delta = Vec::with_capacity(MALE_LUT_N * g_len);
            for node in 0..MALE_LUT_N {
                let d_e = compute_mesh_deltas(&rest, &eng_meshes[node], kind);
                let d_pf = compute_mesh_deltas(&rest, &pf_meshes[node], kind);
                for &gidx in &drv.geom_roi {
                    let vi = gidx as usize;
                    let rp = sanitize_vec3(rest.positions[vi]);
                    let p0 = rp + d_e[vi];
                    let p1 = rp + d_pf[vi];
                    lut_eng.push(Vec3A::from(p0));
                    lut_pf_delta.push(Vec3A::from(p1 - p0));
                }
            }
            drv.lut_eng = lut_eng;
            drv.lut_pf_delta = lut_pf_delta;
            drv.geom_eng5.clear();
            drv.geom_eng5.shrink_to_fit();
            drv.geom_pf5.clear();
            drv.geom_pf5.shrink_to_fit();
            drv
        } else {
            let mid_eng_drive = PelvicTissueDrive {
                perfusion: 0.5,
                engorgement: 0.5,
                compliance_scale: 0.825,
                moisture: 0.5,
                temp_delta_c: 0.6,
                color_shift: 0.5,
                pelvic_floor_tone: 0.0,
            };
            let mid_eng = basis.build_archetype(cage, arch, true, &mid_eng_drive, opts);
            Self::from_rest_mid_peak(&rest, &mid_eng, &peak_eng, &peak_pf, kind)
        };
        (rest, driver)
    }

    /// Applies live [`PelvicTissueDrive`] and optional `/rig/biped/anatomy`
    /// [`PelvicBusTargets`] directly into caller-owned vertex slices with
    /// **0 heap allocations** and strict `NaN`/`Inf` sanitization.
    ///
    /// - Updates positions strictly across the compact pelvic ROI using pure
    ///   `engorgement` (no perfusion position overshoot) with quadratic arc
    ///   interpolation (`w_mid = 4*e*(1-e), w_peak = e*(2*e-1)`).
    /// - Applies localized mucosal erythema (`perfusion` + `color_shift`) and
    ///   wetness (`moisture`) **exclusively** on [`SkinChartRegion::PelvicMucosa`]
    ///   vertices — never globally glazing upper thighs or surrounding skin.
    /// - Strictly idempotent: repeated calls with identical inputs produce
    ///   bit-identical outputs.
    pub fn apply_pelvic_drive_into(
        &self,
        drive: &PelvicTissueDrive,
        bus: Option<&PelvicBusTargets>,
        positions: &mut [Vec3],
        colors: &mut [[f32; 3]],
        skin_masks: &mut [SkinSurfaceMask],
    ) {
        let n = self.roi_indices.len();
        if n == 0 {
            return;
        }

        let d = drive.sanitized();
        let b = bus.copied().map(PelvicBusTargets::sanitized);

        // Male erection uses pure `engorgement` (0 perfusion position overshoot -> < 2 mm parity).
        // Female mucosal turgor in `pelvic_sculpt.rs` includes ~15% perfusion contribution, so
        // a strict convex combination `0.85*eng + 0.15*perf` stays <= 1.0 with zero overshoot.
        let base_eng = if self.kind == PelvicAnatomyKind::Female {
            (0.85 * d.engorgement + 0.15 * d.perfusion).clamp(0.0, 1.0)
        } else {
            d.engorgement.clamp(0.0, 1.0)
        };
        let (eng_raw, pf_w, ap_w, fold_w) = if let Some(bt) = b {
            (
                (base_eng + 0.20 * bt.engorgement_hint).clamp(0.0, 1.0),
                (d.pelvic_floor_tone + 0.35 * bt.tone).clamp(0.0, 1.0),
                bt.aperture,
                bt.fold,
            )
        } else {
            (base_eng, d.pelvic_floor_tone, 0.0, 0.0)
        };
        let eng_w = eng_raw;
        let t_sym = 2.0 * eng_w - 1.0;
        let arc_w = if self.has_eng_arc {
            eng_w * (1.0 - eng_w)
        } else {
            0.0
        };
        let cubic_w = if self.has_eng_cubic {
            arc_w * t_sym
        } else {
            0.0
        };
        let quart_w = if self.has_eng_quartic {
            cubic_w * t_sym
        } else {
            0.0
        };
        let cross_w = if self.has_pf_eng_cross {
            eng_w * pf_w
        } else {
            0.0
        };
        let cross_arc_w = if self.has_pf_eng_arc {
            arc_w * pf_w
        } else {
            0.0
        };
        let cross_cub_w = if self.has_pf_eng_cubic {
            cubic_w * pf_w
        } else {
            0.0
        };
        let cross_qrt_w = if self.has_pf_eng_quartic {
            quart_w * pf_w
        } else {
            0.0
        };

        let g_roi = &self.geom_roi;
        let g_len = g_roi.len();
        let pos_in_bounds = positions.len() > self.max_roi_index;
        let has_bus_geom = ap_w != 0.0 || fold_w != 0.0;

        // Single fused NEON Vec3A pass (eliminates scattered RMW on `positions[]`!).
        let has_lut = !self.lut_eng.is_empty();
        let has_pf = pf_w != 0.0 && !self.geom_pf5.is_empty();
        if pos_in_bounds {
            if has_lut {
                let mut seg = 0usize;
                while seg + 2 < MALE_LUT_N && MALE_LUT_NODES[seg + 1] < eng_w {
                    seg += 1;
                }
                let e0 = MALE_LUT_NODES[seg];
                let e1 = MALE_LUT_NODES[seg + 1];
                let t = ((eng_w - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
                let lo = &self.lut_eng[seg * g_len..(seg + 1) * g_len];
                let hi = &self.lut_eng[(seg + 1) * g_len..(seg + 2) * g_len];
                if pf_w != 0.0 && !self.lut_pf_delta.is_empty() {
                    let plo = &self.lut_pf_delta[seg * g_len..(seg + 1) * g_len];
                    let phi = &self.lut_pf_delta[(seg + 1) * g_len..(seg + 2) * g_len];
                    for k in 0..g_len {
                        let p0 = lo[k] + (hi[k] - lo[k]) * t;
                        let dp = plo[k] + (phi[k] - plo[k]) * t;
                        positions[g_roi[k] as usize] = Vec3::from(p0 + dp * pf_w);
                    }
                } else {
                    for k in 0..g_len {
                        positions[g_roi[k] as usize] = Vec3::from(lo[k] + (hi[k] - lo[k]) * t);
                    }
                }
            } else if self.has_eng_quartic {
                let eng5 = &self.geom_eng5[..g_len];
                if has_pf {
                    let pf5 = &self.geom_pf5[..g_len];
                    let pw0 = pf_w;
                    let pw1 = cross_w;
                    let pw2 = cross_arc_w;
                    let pw3 = cross_cub_w;
                    let pw4 = cross_qrt_w;
                    for k in 0..g_len {
                        let e = eng5[k];
                        let q = pf5[k];
                        let p = e[0]
                            + e[1] * eng_w
                            + e[2] * arc_w
                            + e[3] * cubic_w
                            + e[4] * quart_w
                            + q[0] * pw0
                            + q[1] * pw1
                            + q[2] * pw2
                            + q[3] * pw3
                            + q[4] * pw4;
                        positions[g_roi[k] as usize] = Vec3::from(p);
                    }
                } else {
                    for k in 0..g_len {
                        let b = eng5[k];
                        let p = b[0]
                            + b[1] * eng_w
                            + b[2] * arc_w
                            + b[3] * cubic_w
                            + b[4] * quart_w;
                        positions[g_roi[k] as usize] = Vec3::from(p);
                    }
                }
            } else if self.has_eng_cubic {
                let eng3 = &self.geom_eng3[..g_len];
                let ecub = &self.geom_eng_cub[..g_len];
                if has_pf {
                    let pf5 = &self.geom_pf5[..g_len];
                    for k in 0..g_len {
                        let b = eng3[k];
                        let p = b[0]
                            + b[1] * eng_w
                            + b[2] * arc_w
                            + ecub[k] * cubic_w
                            + pf5[k][0] * pf_w;
                        positions[g_roi[k] as usize] = Vec3::from(p);
                    }
                } else {
                    for k in 0..g_len {
                        let b = eng3[k];
                        let p = b[0] + b[1] * eng_w + b[2] * arc_w + ecub[k] * cubic_w;
                        positions[g_roi[k] as usize] = Vec3::from(p);
                    }
                }
            } else if has_pf {
                let eng3 = &self.geom_eng3[..g_len];
                let pf5 = &self.geom_pf5[..g_len];
                for k in 0..g_len {
                    let b = eng3[k];
                    let p = b[0] + b[1] * eng_w + b[2] * arc_w + pf5[k][0] * pf_w;
                    positions[g_roi[k] as usize] = Vec3::from(p);
                }
            } else if arc_w != 0.0 {
                let eng3 = &self.geom_eng3[..g_len];
                for k in 0..g_len {
                    let b = eng3[k];
                    let p = b[0] + b[1] * eng_w + b[2] * arc_w;
                    positions[g_roi[k] as usize] = Vec3::from(p);
                }
            } else {
                let eng3 = &self.geom_eng3[..g_len];
                for k in 0..g_len {
                    let b = eng3[k];
                    positions[g_roi[k] as usize] = Vec3::from(b[0] + b[1] * eng_w);
                }
            }

            // Compact bus articulation pass (only when active bus aperture/fold != 0).
            if has_bus_geom && !self.bus_roi.is_empty() {
                let b_roi = &self.bus_roi;
                let b_len = b_roi.len();
                let b_dat = &self.bus_ap_fold[..b_len];
                for k in 0..b_len {
                    let bf = b_dat[k];
                    positions[b_roi[k] as usize] += Vec3::from(bf[0] * ap_w + bf[1] * fold_w);
                }
            }
        } else {
            for k in 0..g_len {
                let vi = g_roi[k] as usize;
                if let Some(slot) = positions.get_mut(vi) {
                    let mut p = if self.has_eng_quartic {
                        let b = self.geom_eng5[k];
                        b[0] + b[1] * eng_w + b[2] * arc_w + b[3] * cubic_w + b[4] * quart_w
                    } else if self.has_eng_cubic {
                        let b = self.geom_eng3[k];
                        b[0] + b[1] * eng_w + b[2] * arc_w + self.geom_eng_cub[k] * cubic_w
                    } else {
                        let b = self.geom_eng3[k];
                        b[0] + b[1] * eng_w + b[2] * arc_w
                    };
                    if has_pf {
                        let q = self.geom_pf5[k];
                        p += q[0] * pf_w
                            + q[1] * cross_w
                            + q[2] * cross_arc_w
                            + q[3] * cross_cub_w
                            + q[4] * cross_qrt_w;
                    }
                    *slot = Vec3::from(p);
                }
            }
            if has_bus_geom {
                for k in 0..self.bus_roi.len() {
                    let vi = self.bus_roi[k] as usize;
                    if let Some(slot) = positions.get_mut(vi) {
                        let bf = self.bus_ap_fold[k];
                        *slot += Vec3::from(bf[0] * ap_w + bf[1] * fold_w);
                    }
                }
            }
        }

        // Localized mucosal erythema & wetness: strictly confined to PelvicMucosa vertices.
        let erythema_base = (0.55 * d.perfusion + 0.45 * d.color_shift).clamp(0.0, 1.0);
        let moist_base = d.moisture;
        let col_in_bounds = colors.len() > self.max_roi_index;
        let mask_in_bounds = skin_masks.len() > self.max_roi_index;

        let m_len = self.mucosa_vi.len();
        if m_len > 0 && col_in_bounds && mask_in_bounds {
            let m_vi = &self.mucosa_vi[..m_len];
            let m_w = &self.mucosa_w_flat[..m_len];
            let m_rc = &self.mucosa_rc_flat[..m_len];
            let m_rm = &self.mucosa_rm_flat[..m_len];
            for idx in 0..m_len {
                let vi = m_vi[idx] as usize;
                let mw = m_w[idx];
                let ery = erythema_base * mw;
                let wet = moist_base * mw;

                let rc = m_rc[idx];
                colors[vi] = [
                    (rc[0] + (1.0 - rc[0]) * 0.16 * ery).clamp(0.0, 1.0),
                    (rc[1] * (1.0 - 0.30 * ery)).clamp(0.0, 1.0),
                    (rc[2] * (1.0 - 0.22 * ery)).clamp(0.0, 1.0),
                ];

                let rm = m_rm[idx];
                skin_masks[vi] = SkinSurfaceMask {
                    chart: rm.chart,
                    living_region: rm.living_region,
                    melanin: rm.melanin,
                    flush: (rm.flush + (1.0 - rm.flush) * 0.75 * ery).clamp(0.0, 1.0),
                    roughness: (rm.roughness * (1.0 - 0.56 * wet)).clamp(0.12, 0.95),
                    moisture: (rm.moisture + (1.0 - rm.moisture) * 0.85 * wet).clamp(0.0, 1.0),
                    microcavity: rm.microcavity,
                };
            }
        } else if m_len > 0 {
            let m_vi = &self.mucosa_vi[..m_len];
            let m_w = &self.mucosa_w_flat[..m_len];
            let m_rc = &self.mucosa_rc_flat[..m_len];
            let m_rm = &self.mucosa_rm_flat[..m_len];
            for idx in 0..m_len {
                let vi = m_vi[idx] as usize;
                let mw = m_w[idx];
                let ery = erythema_base * mw;
                let wet = moist_base * mw;

                if let Some(c_slot) = colors.get_mut(vi) {
                    let rc = m_rc[idx];
                    *c_slot = [
                        (rc[0] + (1.0 - rc[0]) * 0.16 * ery).clamp(0.0, 1.0),
                        (rc[1] * (1.0 - 0.30 * ery)).clamp(0.0, 1.0),
                        (rc[2] * (1.0 - 0.22 * ery)).clamp(0.0, 1.0),
                    ];
                }
                if let Some(m_slot) = skin_masks.get_mut(vi) {
                    let rm = m_rm[idx];
                    *m_slot = SkinSurfaceMask {
                        chart: rm.chart,
                        living_region: rm.living_region,
                        melanin: rm.melanin,
                        flush: (rm.flush + (1.0 - rm.flush) * 0.75 * ery).clamp(0.0, 1.0),
                        roughness: (rm.roughness * (1.0 - 0.56 * wet)).clamp(0.12, 0.95),
                        moisture: (rm.moisture + (1.0 - rm.moisture) * 0.85 * wet).clamp(0.0, 1.0),
                        microcavity: rm.microcavity,
                    };
                }
            }
        }
    }

    /// Convenience wrapper applying drive & optional bus targets directly onto `human`.
    #[inline]
    pub fn apply_to_human(
        &self,
        drive: &PelvicTissueDrive,
        bus: Option<&PelvicBusTargets>,
        human: &mut GrownHuman,
    ) {
        self.apply_pelvic_drive_into(
            drive,
            bus,
            &mut human.positions,
            &mut human.colors,
            &mut human.skin_masks,
        );
    }

    /// Computes posed world-space analytical collision capsules `[left_thigh, right_thigh, lower_belly]`
    /// as `(seg_a, seg_b, radius_a, radius_b)` with **0 heap allocations** and strict `NaN`/`Inf` safety.
    #[must_use]
    pub fn collision_capsules(
        &self,
        pose: &HumanPose,
        rest_heads: &[Vec3; BONE_COUNT],
        parents: &[Option<u8>; BONE_COUNT],
    ) -> [(Vec3, Vec3, f32, f32); 3] {
        let mut world_q = [Quat::IDENTITY; BONE_COUNT];
        let mut world_p = [Vec3::ZERO; BONE_COUNT];
        let root_off = sanitize_vec3(pose.root_offset);
        for i in 0..BONE_COUNT {
            let local_q = sanitize_quat(pose.local_rot[i]);
            let rh_i = sanitize_vec3(rest_heads[i]);
            if let Some(par) = parents[i] {
                let p = par as usize;
                if p < i {
                    world_q[i] = sanitize_quat(world_q[p] * local_q);
                    let rh_p = sanitize_vec3(rest_heads[p]);
                    world_p[i] = world_p[p] + world_q[p] * (rh_i - rh_p);
                } else {
                    world_q[i] = local_q;
                    world_p[i] = rh_i + root_off;
                }
            } else {
                world_q[i] = local_q;
                world_p[i] = rh_i + root_off;
            }
        }

        let sc = if self.scale.is_finite() && self.scale > 0.2 {
            self.scale
        } else {
            1.0
        };
        let hip_l = world_p[HumanBone::ThighL as usize];
        let knee_l = world_p[HumanBone::ShinL as usize];
        let hip_r = world_p[HumanBone::ThighR as usize];
        let knee_r = world_p[HumanBone::ShinR as usize];

        let rest_hip_l = sanitize_vec3(rest_heads[HumanBone::ThighL as usize]);
        let rest_hip_r = sanitize_vec3(rest_heads[HumanBone::ThighR as usize]);
        let half_hip = (rest_hip_l.distance(rest_hip_r) * 0.5).clamp(0.065 * sc, 0.135 * sc);
        let thigh_r0 = (half_hip - 0.028 * sc).clamp(0.048 * sc, 0.072 * sc);
        let thigh_r1 = thigh_r0 * 0.76;

        let cap_l = (
            hip_l.lerp(knee_l, 0.12),
            hip_l.lerp(knee_l, 0.85),
            thigh_r0,
            thigh_r1,
        );
        let cap_r = (
            hip_r.lerp(knee_r, 0.12),
            hip_r.lerp(knee_r, 0.85),
            thigh_r0,
            thigh_r1,
        );

        let pel_p = world_p[HumanBone::Pelvis as usize];
        let pel_q = world_q[HumanBone::Pelvis as usize];
        let lum_p = world_p[HumanBone::Lumbar as usize];
        let lum_q = world_q[HumanBone::Lumbar as usize];
        let tho_p = world_p[HumanBone::Thoracic as usize];

        let belly_a = pel_p.lerp(lum_p, 0.40) + pel_q * vec3(0.0, 0.020 * sc, 0.032 * sc);
        let belly_b = lum_p.lerp(tho_p, 0.45) + lum_q * vec3(0.0, 0.0, 0.036 * sc);
        let cap_belly = (belly_a, belly_b, 0.072 * sc, 0.076 * sc);

        [cap_l, cap_r, cap_belly]
    }

    /// Zero-allocation analytical soft-tissue thigh-cylinder & lower-belly capsule
    /// collision pushout plus pose-aware cremasteric/gravity sway.
    ///
    /// Runs strictly over compact mobile soft-tissue ROI vertices (`< 0.02 ms`,
    /// `0` heap allocations, `NaN`/`Inf`-safe), preventing erect or flaccid
    /// anatomy from clipping into flexed thighs or the lower abdomen during
    /// `DeepSquat`, `HighLegLift`, or extreme locomotion poses.
    pub fn apply_soft_tissue_collision_into(
        &self,
        pose: &HumanPose,
        rest_heads: &[Vec3; BONE_COUNT],
        parents: &[Option<u8>; BONE_COUNT],
        drive: &PelvicTissueDrive,
        posed_pos: &mut [Vec3],
    ) {
        let m = self.soft_vert_indices.len();
        if m == 0 || posed_pos.is_empty() {
            return;
        }

        let sc = if self.scale.is_finite() && self.scale > 0.2 {
            self.scale
        } else {
            1.0
        };
        let d = drive.sanitized();
        let capsules = self.collision_capsules(pose, rest_heads, parents);

        // Compute pelvis world frame on the stack for cremasteric/gravity sway & safe fallback normal.
        let pel_q = sanitize_quat(pose.local_rot[HumanBone::Pelvis as usize]);
        let pel_p = sanitize_vec3(rest_heads[HumanBone::Pelvis as usize])
            + sanitize_vec3(pose.root_offset);
        let pel_up = pel_q * Vec3::Y;
        let pel_fwd = pel_q * Vec3::Z;

        // Pose-aware gravity hang & cremasteric lift (suppressed by engorgement stiffness).
        let stiffness = (1.0 - 0.68 * d.engorgement).clamp(0.20, 1.0)
            * (1.0 - 0.58 * d.pelvic_floor_tone).clamp(0.25, 1.0);
        let tilt_forward = (-pel_up.z).clamp(-1.0, 1.0);
        let gravity_sway = Vec3::NEG_Y * (0.0075 * sc * stiffness * tilt_forward.abs())
            + pel_fwd * (0.0045 * sc * stiffness * tilt_forward);
        let cremasteric_lift = if self.kind == PelvicAnatomyKind::Male {
            pel_up * (0.0080 * sc * d.pelvic_floor_tone)
        } else {
            pel_up * (0.0030 * sc * d.pelvic_floor_tone)
        };
        let total_sway = gravity_sway + cremasteric_lift;
        let has_sway = total_sway.length_squared() > 1e-12;
        let margin = 0.0025 * sc;
        let fallback_p = pel_p + pel_fwd * (0.12 * sc);

        // Precompute invariant SIMD capsule vectors + tight AABBs once outside the vertex loop.
        // `(a, ab, ab_inv, r0_m, dr, bb_min, bb_max)`
        let pre_caps: [(Vec3A, Vec3A, Vec3A, f32, f32, Vec3A, Vec3A); 3] =
            core::array::from_fn(|ci| {
                let (a, b, r0, r1) = capsules[ci];
                let aa = Vec3A::from(a);
                let bb = Vec3A::from(b);
                let ab = bb - aa;
                let len_sq = ab.length_squared();
                let inv_len_sq = if len_sq > 1e-10 { 1.0 / len_sq } else { 0.0 };
                let ab_inv = ab * inv_len_sq;
                let r0_m = r0 + margin;
                let r1_m = r1 + margin;
                let r_pad = Vec3A::splat(r0_m.max(r1_m));
                let bb_min = aa.min(bb) - r_pad;
                let bb_max = aa.max(bb) + r_pad;
                (aa, ab, ab_inv, r0_m, r1 - r0, bb_min, bb_max)
            });

        let verts = &self.soft_vert_indices[..m];
        let pushes = &self.soft_push_weight[..m];
        let sways = &self.sway_weight[..m];
        let in_bounds = posed_pos.len() > self.max_roi_index;
        let total_sway_a = Vec3A::from(total_sway);
        let fallback_a = Vec3A::from(fallback_p);
        let pel_fwd_a = Vec3A::from(pel_fwd);

        #[inline(always)]
        fn push_capsule(
            p: &mut Vec3A,
            cap: &(Vec3A, Vec3A, Vec3A, f32, f32, Vec3A, Vec3A),
            push_w: f32,
            pel_fwd_a: Vec3A,
            changed: &mut bool,
        ) {
            if (p.cmpge(cap.5) & p.cmple(cap.6)).all() {
                let pa = *p - cap.0;
                let t = pa.dot(cap.2).clamp(0.0, 1.0);
                let diff = pa - cap.1 * t;
                let radius = cap.3 + cap.4 * t;
                let dist_sq = diff.length_squared();
                if dist_sq < radius * radius {
                    let dist = dist_sq.sqrt();
                    let dir = if dist > 1e-6 { diff / dist } else { pel_fwd_a };
                    *p += dir * ((radius - dist) * push_w);
                    *changed = true;
                }
            }
        }

        if in_bounds {
            let u_min = pre_caps[0].5.min(pre_caps[1].5).min(pre_caps[2].5);
            let u_max = pre_caps[0].6.max(pre_caps[1].6).max(pre_caps[2].6);
            let c0 = pre_caps[0];
            let c1 = pre_caps[1];
            let c2 = pre_caps[2];
            for idx in 0..m {
                let vi = verts[idx] as usize;
                let raw_p = posed_pos[vi];
                let finite = raw_p.is_finite();
                let mut changed = !finite;
                let mut p = if finite {
                    Vec3A::from(raw_p)
                } else {
                    fallback_a
                };

                if has_sway {
                    let sw = sways[idx];
                    if sw != 0.0 {
                        p += total_sway_a * sw;
                        changed = true;
                    }
                }

                if (p.cmpge(u_min) & p.cmple(u_max)).all() {
                    let push_w = pushes[idx];
                    push_capsule(&mut p, &c0, push_w, pel_fwd_a, &mut changed);
                    push_capsule(&mut p, &c1, push_w, pel_fwd_a, &mut changed);
                    push_capsule(&mut p, &c2, push_w, pel_fwd_a, &mut changed);
                }

                if changed {
                    posed_pos[vi] = Vec3::from(p);
                }
            }
        } else {
            for idx in 0..m {
                let vi = verts[idx] as usize;
                if vi >= posed_pos.len() {
                    continue;
                }
                let raw_p = posed_pos[vi];
                let finite = raw_p.is_finite();
                let mut changed = !finite;
                let mut p = if finite {
                    Vec3A::from(raw_p)
                } else {
                    fallback_a
                };
                if has_sway {
                    let sw = sways[idx];
                    if sw != 0.0 {
                        p += total_sway_a * sw;
                        changed = true;
                    }
                }
                let push_w = pushes[idx];
                push_capsule(&mut p, &pre_caps[0], push_w, pel_fwd_a, &mut changed);
                push_capsule(&mut p, &pre_caps[1], push_w, pel_fwd_a, &mut changed);
                push_capsule(&mut p, &pre_caps[2], push_w, pel_fwd_a, &mut changed);
                if changed {
                    posed_pos[vi] = if p.is_finite() { Vec3::from(p) } else { fallback_p };
                }
            }
        }
    }

    /// Number of compact mobile soft-tissue vertices checked by [`Self::apply_soft_tissue_collision_into`].
    #[inline]
    #[must_use]
    pub fn soft_tissue_vertex_count(&self) -> usize {
        self.soft_vert_indices.len()
    }

    /// Pelvic anatomy variant this driver was precomputed for.
    #[inline]
    #[must_use]
    pub const fn kind(&self) -> PelvicAnatomyKind {
        self.kind
    }

    /// Number of compact ROI vertices updated per frame.
    #[inline]
    #[must_use]
    pub fn roi_len(&self) -> usize {
        self.roi_indices.len()
    }

    /// Compact mesh vertex indices belonging to the pelvic ROI.
    #[inline]
    #[must_use]
    pub fn roi_indices(&self) -> &[u32] {
        &self.roi_indices
    }

    /// Mucosal weights per ROI slot (`0.0` outside [`SkinChartRegion::PelvicMucosa`]).
    #[inline]
    #[must_use]
    pub fn mucosa_weights(&self) -> &[f32] {
        &self.mucosa_weight
    }

    /// Number of mucosal vertices inside the ROI.
    #[inline]
    #[must_use]
    pub fn mucosa_vertex_count(&self) -> usize {
        self.mucosa_vi.len()
    }

    /// Total vertex count of the source [`GrownHuman`] mesh.
    #[inline]
    #[must_use]
    pub const fn total_mesh_verts(&self) -> usize {
        self.total_mesh_verts
    }
}

/// High-level live pelvic rig coupling the closed-loop hemodynamic
/// [`Physiology`] ODE, [`PelvisPhysiologyPlugin`], zero-alloc
/// [`PelvicLiveDriver`], optional 10-joint articulated [`PelvicMicroRig`],
/// active soft-tissue thigh/belly capsule collision pushout, and optional
/// isolated [`PelvicAnatomyBusConsumer`].
#[derive(Clone, Debug)]
pub struct LivingPelvisRig {
    pub physiology: Physiology,
    pub plugin: PelvisPhysiologyPlugin,
    pub driver: PelvicLiveDriver,
    pub micro_rig: Option<PelvicMicroRig>,
    pub subsurface_solver: Option<SubsurfaceOrganSolver>,
    pub bus_consumer: Option<PelvicAnatomyBusConsumer>,
    last_drive: PelvicTissueDrive,
    last_compartment_drive: PhysiCompartmentDrive,
    last_subsurface_telemetry: Option<SubsurfaceTelemetry>,
    last_bus_targets: Option<PelvicBusTargets>,
    last_micro_telemetry: Option<PelvicMicroTelemetry>,
    driver_apply_count: u64,
}

#[inline]
fn compute_effective_action_drive(
    action: &AnatomyActionOutputs,
    drive: &PelvicTissueDrive,
) -> PelvicTissueDrive {
    let base_d = drive.sanitized();
    let p_cav_mean = if action.pressures.p_cavernosa_kpa.is_finite()
        && action.pressures.pulse_delta_kpa.is_finite()
    {
        (action.pressures.p_cavernosa_kpa - action.pressures.pulse_delta_kpa).max(1.2)
    } else {
        1.35
    };
    let eng_from_action = ((p_cav_mean - 1.35) / 12.8).clamp(0.0, 1.0);
    let pf_from_action = clean_range(action.bulbospongiosus, 0.0, 1.0)
        .max(clean_range(action.levator_ani, 0.0, 1.0))
        .max(clean_range(action.ischiocavernosus, 0.0, 1.0));
    let moist_from_action = clean_range(action.moisture, 0.0, 1.0);
    let perf_from_action = clean_range(action.pressures.tunica_tension, 0.0, 1.0);

    PelvicTissueDrive {
        engorgement: base_d.engorgement.max(eng_from_action),
        perfusion: base_d.perfusion.max(perf_from_action),
        moisture: base_d.moisture.max(moist_from_action),
        pelvic_floor_tone: base_d.pelvic_floor_tone.max(pf_from_action),
        ..base_d
    }
    .sanitized()
}

impl LivingPelvisRig {
    /// Creates a resting [`LivingPelvisRig`] around `subject` and `driver`.
    #[must_use]
    pub fn new(subject: Subject, driver: PelvicLiveDriver) -> Self {
        Self {
            physiology: Physiology::new(subject),
            plugin: PelvisPhysiologyPlugin::new(),
            driver,
            micro_rig: None,
            subsurface_solver: None,
            bus_consumer: None,
            last_drive: PelvicTissueDrive::default(),
            last_compartment_drive: PhysiCompartmentDrive::default(),
            last_subsurface_telemetry: None,
            last_bus_targets: None,
            last_micro_telemetry: None,
            driver_apply_count: 0,
        }
    }

    /// Builds a rest [`GrownHuman`] and matching [`LivingPelvisRig`] (with
    /// prebuilt 10-joint [`PelvicMicroRig`] attached for Male/Female anatomy).
    #[must_use]
    pub fn for_archetype(
        cage: &BaseCage,
        basis: &GennyV5Basis,
        arch: Archetype,
        opts: &BuildOptions,
    ) -> (GrownHuman, Self) {
        let (human, driver) = PelvicLiveDriver::for_archetype(cage, basis, arch, opts);
        let kind = arch.default_pelvic_kind();
        let sex = match kind {
            PelvicAnatomyKind::Female => 0.0,
            PelvicAnatomyKind::Male => 1.0,
            PelvicAnatomyKind::Neutral => 0.5,
        };
        let subject = Subject {
            sex,
            ..Subject::default()
        };
        let mut rig = Self::new(subject, driver);
        if kind != PelvicAnatomyKind::Neutral {
            rig.micro_rig = Some(PelvicMicroRig::build(&human, kind));
            rig.subsurface_solver = Some(SubsurfaceOrganSolver::build(
                &human,
                kind,
                PhysiAnatomyParams::default(),
            ));
        }
        (human, rig)
    }

    /// Attaches an articulated 10-joint [`PelvicMicroRig`] to this rig.
    #[must_use]
    pub fn with_micro_rig(mut self, micro_rig: PelvicMicroRig) -> Self {
        self.micro_rig = Some(micro_rig);
        self
    }

    /// Replaces the pelvic physiology plugin with a custom sanitized config.
    #[must_use]
    pub fn with_plugin_config(mut self, config: PelvisPhysiologyConfig) -> Self {
        self.plugin = PelvisPhysiologyPlugin::with_config(config);
        self
    }

    /// Attaches an optional strictly isolated `/rig/biped/anatomy` bus consumer.
    #[must_use]
    pub fn with_bus_consumer(mut self, consumer: PelvicAnatomyBusConsumer) -> Self {
        self.bus_consumer = Some(consumer);
        self
    }

    /// Sets the regional pelvic stimulus (sanitized immediately).
    #[inline]
    pub fn set_stimulus(&mut self, stimulus: PelvisStimulus) {
        self.plugin.set_stimulus(stimulus);
    }

    /// Advances the closed-loop hemodynamic ODE + [`PelvisPhysiologyPlugin`]
    /// with **0 heap allocations**, returning the sanitized [`PelvicTissueDrive`].
    pub fn step_physiology(&mut self, dt_s: f32, activity: &Activity) -> PelvicTissueDrive {
        let safe_dt = if dt_s.is_finite() && dt_s > 0.0 {
            dt_s.min(3600.0)
        } else {
            0.0
        };
        let mut plugins: [&mut dyn RegionalPlugin; 1] = [&mut self.plugin];
        let drive = self
            .physiology
            .advance_with_plugins(safe_dt, activity, &mut plugins)
            .unwrap_or_default()
            .sanitized();
        self.last_drive = drive;
        drive
    }

    /// Advances hemodynamics and applies the updated drive (plus optional
    /// pre-decoded `bus` targets) directly onto `human` with **0 heap allocations**.
    pub fn step_and_apply(
        &mut self,
        dt_s: f32,
        activity: &Activity,
        bus: Option<&PelvicBusTargets>,
        human: &mut GrownHuman,
    ) -> PelvicTissueDrive {
        let drive = self.step_physiology(dt_s, activity);
        self.last_bus_targets = bus.copied().map(PelvicBusTargets::sanitized);
        self.driver.apply_to_human(&drive, bus, human);
        self.apply_live_subsurface_bloodflow(&drive, drive.pelvic_floor_tone, human);
        self.driver_apply_count = self.driver_apply_count.saturating_add(1);
        drive
    }

    /// Evaluates the attached `/rig/biped/anatomy` bus consumer (if any),
    /// advances hemodynamics, and applies both onto `human` in one checked step.
    pub fn step_with_bus_and_apply(
        &mut self,
        dt_s: f32,
        activity: &Activity,
        root: (Vec3, Quat),
        tips: &[Vec3],
        human: &mut GrownHuman,
    ) -> Result<PelvicTissueDrive, RigError> {
        let bus_targets = match &self.bus_consumer {
            Some(consumer) => PelvicBusTargets::from_consumer(consumer, root, tips)?,
            None => None,
        };
        Ok(self.step_and_apply(dt_s, activity, bus_targets.as_ref(), human))
    }

    /// Applies the optional articulated [`PelvicMicroRig`] AND active
    /// analytical thigh/belly soft-tissue collision pushout onto a posed frame
    /// `(posed_pos, posed_nrm)` with **0 heap allocations**.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_posed_frame_into(
        &mut self,
        dt_s: f32,
        pose: &HumanPose,
        rest_heads: &[Vec3; BONE_COUNT],
        parents: &[Option<u8>; BONE_COUNT],
        bus: Option<&PelvicBusTargets>,
        hip_coupling: Option<&HipMuscleCoupling>,
        foreskin_retract: f32,
        cold_factor: f32,
        posed_pos: &mut [Vec3],
        posed_nrm: &mut [Vec3],
    ) -> Option<PelvicMicroTelemetry> {
        let drive = self.last_drive;
        let active_bus = bus.or(self.last_bus_targets.as_ref());
        let telemetry = self.micro_rig.as_mut().map(|micro| {
            micro.step_and_apply_into(
                dt_s,
                pose,
                rest_heads,
                parents,
                &drive,
                active_bus,
                hip_coupling,
                foreskin_retract,
                cold_factor,
                posed_pos,
                posed_nrm,
            )
        });
        self.driver.apply_soft_tissue_collision_into(
            pose,
            rest_heads,
            parents,
            &drive,
            posed_pos,
        );
        self.last_micro_telemetry = telemetry;
        telemetry
    }

    /// Advances physiology, updates rest/mucosa shading on `human`, and applies
    /// both [`PelvicMicroRig`] and active soft-tissue collision onto the posed
    /// frame `(posed_pos, posed_nrm)` with **0 heap allocations**.
    #[allow(clippy::too_many_arguments)]
    pub fn step_and_apply_posed_into(
        &mut self,
        dt_s: f32,
        activity: &Activity,
        pose: &HumanPose,
        bus: Option<&PelvicBusTargets>,
        hip_coupling: Option<&HipMuscleCoupling>,
        foreskin_retract: f32,
        cold_factor: f32,
        human: &mut GrownHuman,
        posed_pos: &mut [Vec3],
        posed_nrm: &mut [Vec3],
    ) -> (PelvicTissueDrive, Option<PelvicMicroTelemetry>) {
        let drive = self.step_and_apply(dt_s, activity, bus, human);
        let tel = self.apply_posed_frame_into(
            dt_s,
            pose,
            &human.rest_heads,
            &human.parents,
            bus,
            hip_coupling,
            foreskin_retract,
            cold_factor,
            posed_pos,
            posed_nrm,
        );
        (drive, tel)
    }

    /// Applies only the rest-space [`PelvicLiveDriver`] morphs and mucosal
    /// shading onto `human` from [`AnatomyActionOutputs`], [`PelvicTissueDrive`],
    /// and explicit (sex-aware) [`PelvicBusTargets`] with **0 heap allocations**.
    ///
    /// Call this once before [`GrownHuman::pose_into`] and follow with
    /// [`Self::apply_action_posed_only_into`] so `apply_pelvic_drive_into` runs
    /// **exactly once** per frame while keeping whole-body skinning watertight.
    pub fn apply_action_drive_to_human(
        &mut self,
        action: &AnatomyActionOutputs,
        drive: &PelvicTissueDrive,
        bus_targets: Option<&PelvicBusTargets>,
        human: &mut GrownHuman,
    ) -> PelvicTissueDrive {
        let effective_drive = compute_effective_action_drive(action, drive);
        let clean_targets = bus_targets.copied().map(PelvicBusTargets::sanitized);
        self.last_drive = effective_drive;
        self.last_bus_targets = clean_targets;
        self.driver
            .apply_to_human(&effective_drive, clean_targets.as_ref(), human);
        let pf_eff = action
            .bulbospongiosus
            .max(action.levator_ani)
            .max(effective_drive.pelvic_floor_tone)
            .clamp(0.0, 1.0);
        self.apply_live_subsurface_bloodflow(&effective_drive, pf_eff, human);
        self.driver_apply_count = self.driver_apply_count.saturating_add(1);
        effective_drive
    }

    #[inline]
    fn apply_live_subsurface_bloodflow(
        &mut self,
        drive: &PelvicTissueDrive,
        pf_pulse: f32,
        human: &mut GrownHuman,
    ) {
        let comp = PhysiCompartmentDrive::from_pelvic_drive(drive, pf_pulse, 0.0);
        self.last_compartment_drive = comp;
        self.last_subsurface_telemetry = self
            .subsurface_solver
            .as_ref()
            .map(|s| s.apply_live_bloodflow_masks_into(&comp, &mut human.skin_masks));
    }

    /// Most recent anatomical compartment blood-flow & glandular drive
    /// (vestibular bulbs, clitoral crura/glans, Skene's, Bartholin's, male corpora).
    #[inline]
    #[must_use]
    pub const fn last_compartment_drive(&self) -> PhysiCompartmentDrive {
        self.last_compartment_drive
    }

    /// Most recent live subsurface blood-flow & glandular telemetry.
    #[inline]
    #[must_use]
    pub const fn last_subsurface_telemetry(&self) -> Option<SubsurfaceTelemetry> {
        self.last_subsurface_telemetry
    }

    /// Applies only the posed-space [`PelvicMicroRig`] delta pass and active
    /// analytical thigh/belly soft-tissue collision pushout onto already-posed
    /// `(posed_pos, posed_nrm)` with **0 heap allocations** (without re-running
    /// [`PelvicLiveDriver::apply_to_human`]).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_action_posed_only_into(
        &mut self,
        dt_s: f32,
        action: &AnatomyActionOutputs,
        pose: &HumanPose,
        effective_drive: &PelvicTissueDrive,
        bus_channels: Option<&AnatomyBusChannels>,
        hip_coupling: Option<&HipMuscleCoupling>,
        foreskin_retract: f32,
        human: &GrownHuman,
        posed_pos: &mut [Vec3],
        posed_nrm: &mut [Vec3],
    ) -> Option<PelvicMicroTelemetry> {
        // Single-owner erection: `PelvicLiveDriver` owns macroscopic erection length, girth,
        // and elevation angle; `PelvicMicroRig::apply_action_delta_into` layers only dynamic
        // delta motion (distributed Kegel pulse, sway, prepuce slide, thigh torque, folds).
        let telemetry = self.micro_rig.as_mut().map(|micro| {
            micro.apply_action_delta_into(
                dt_s,
                pose,
                &human.rest_heads,
                &human.parents,
                effective_drive,
                action,
                bus_channels,
                hip_coupling,
                foreskin_retract,
                posed_pos,
                posed_nrm,
            )
        });
        self.driver.apply_soft_tissue_collision_into(
            pose,
            &human.rest_heads,
            &human.parents,
            effective_drive,
            posed_pos,
        );
        self.last_micro_telemetry = telemetry;
        telemetry
    }

    /// Single-pass action step driving [`PelvicLiveDriver`] (on `human`, **once**)
    /// with explicit [`PelvicBusTargets`] followed by [`PelvicMicroRig`] + active
    /// thigh/belly soft-tissue collision (on already-posed `(posed_pos, posed_nrm)`)
    /// with **0 heap allocations**.
    #[allow(clippy::too_many_arguments)]
    pub fn step_action_with_targets_into(
        &mut self,
        dt_s: f32,
        action: &AnatomyActionOutputs,
        pose: &HumanPose,
        drive: &PelvicTissueDrive,
        bus_channels: Option<&AnatomyBusChannels>,
        bus_targets: Option<&PelvicBusTargets>,
        hip_coupling: Option<&HipMuscleCoupling>,
        foreskin_retract: f32,
        human: &mut GrownHuman,
        posed_pos: &mut [Vec3],
        posed_nrm: &mut [Vec3],
    ) -> Option<PelvicMicroTelemetry> {
        let effective_drive = self.apply_action_drive_to_human(action, drive, bus_targets, human);
        self.apply_action_posed_only_into(
            dt_s,
            action,
            pose,
            &effective_drive,
            bus_channels,
            hip_coupling,
            foreskin_retract,
            human,
            posed_pos,
            posed_nrm,
        )
    }

    /// Drives both [`PelvicLiveDriver`] (on `human`) and [`PelvicMicroRig`] +
    /// active thigh/belly soft-tissue collision (on already-posed `(posed_pos, posed_nrm)`)
    /// directly from [`AnatomyActionOutputs`], [`HumanPose`], and [`PelvicTissueDrive`]
    /// with **0 heap allocations**, preserving sex-aware [`PelvicBusTargets`].
    #[allow(clippy::too_many_arguments)]
    pub fn step_action_and_apply_into(
        &mut self,
        dt_s: f32,
        action: &AnatomyActionOutputs,
        pose: &HumanPose,
        drive: &PelvicTissueDrive,
        bus_channels: Option<&AnatomyBusChannels>,
        hip_coupling: Option<&HipMuscleCoupling>,
        foreskin_retract: f32,
        human: &mut GrownHuman,
        posed_pos: &mut [Vec3],
        posed_nrm: &mut [Vec3],
    ) -> Option<PelvicMicroTelemetry> {
        let kind = self.driver.kind();
        let bus_targets = bus_channels.map(|ch| anatomy_channels_to_bus_targets(ch, kind));
        self.step_action_with_targets_into(
            dt_s,
            action,
            pose,
            drive,
            bus_channels,
            bus_targets.as_ref(),
            hip_coupling,
            foreskin_retract,
            human,
            posed_pos,
            posed_nrm,
        )
    }

    /// Re-applies the latest drive and optional bus targets onto `human` with 0 allocations.
    #[inline]
    pub fn apply_into(&self, bus: Option<&PelvicBusTargets>, human: &mut GrownHuman) {
        self.driver.apply_to_human(&self.last_drive, bus, human);
    }

    /// Total number of [`PelvicLiveDriver::apply_to_human`] calls performed via
    /// live stepping methods on this rig.
    #[inline]
    #[must_use]
    pub const fn driver_apply_count(&self) -> u64 {
        self.driver_apply_count
    }

    /// Most recently computed sanitized [`PelvicTissueDrive`].
    #[inline]
    #[must_use]
    pub const fn last_drive(&self) -> PelvicTissueDrive {
        self.last_drive
    }

    /// Most recently applied [`PelvicBusTargets`], if any.
    #[inline]
    #[must_use]
    pub const fn last_bus_targets(&self) -> Option<PelvicBusTargets> {
        self.last_bus_targets
    }

    /// Most recently recorded [`PelvicMicroTelemetry`], if a [`PelvicMicroRig`] ran.
    #[inline]
    #[must_use]
    pub const fn last_micro_telemetry(&self) -> Option<PelvicMicroTelemetry> {
        self.last_micro_telemetry
    }

    /// Cumulative irreversible blood loss in litres (must stay `0.0` under healthy pooling).
    #[inline]
    #[must_use]
    pub const fn blood_lost_l(&self) -> f32 {
        self.physiology.blood.lost_l
    }

    /// Currently sequestered reversible regional venous blood volume in litres.
    #[inline]
    #[must_use]
    pub fn pooled_blood_l(&self) -> f32 {
        self.physiology.pooled_blood_l()
    }
}
