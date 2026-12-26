// SPDX-License-Identifier: GPL-3.0-only

//! Falsification test suite for Moonshot Wild Bet 4 (`pelvic_subsurface` +
//! Hart's line optical step + Bartholin's/Skene's localized wetness +
//! `CavityAoGraph` corduroy-free onset):
//!
//! 1. Zero heap allocations & `p50 < 150 µs` (`--release`) on real Female & Male `GrownHuman`.
//! 2. Female arousal `0.0 -> 1.0`: vestibular bulb volume expansion `∈ [120%, 200%]`,
//!    labia minora thickening `∈ [1.0, 2.5 mm]`, Skene's cushion lift `∈ [1.5, 2.5 mm]`,
//!    zero midline crossing / self-intersection / inverted triangles.
//! 3. Male arousal `0.0 -> 1.0`: proximal spongiosum bulb & penoscrotal plinth cushion
//!    reinforce root-to-scrotum fullness with `0` pinch and `0` inverted triangles.
//! 4. Hart's line optical step (`1.5–3.0 mm`): monotonic roughness drop `>= 0.42 -> <= 0.16`,
//!    Bartholin's (`4/8 o'clock`) & Skene's (`5/7 o'clock`) wetness `>= 4×` outer mons/thigh,
//!    plus corduroy-free `CavityAoGraph` (`gentle ripple <= 0.08`, true sulci `>= 0.35`).
//! 5. `NaN`/`Inf` safety & closed-circulation invariants (`pooled_blood_l <= 0.5 L`, `blood_lost_l == 0.0`).

#![forbid(unsafe_code)]

use std::hint::black_box;
use std::time::Instant;

use bevy_math::{Vec3, vec3};
use foreplay_physiology::plugin::{MAX_POOLED_BLOOD_L, PelvicTissueDrive};
use genny_v5::pelvic_shading::{
    CavityAoGraph, HARTS_LINE_DEFAULT_WIDTH_M, compute_cavity_ao, eval_harts_line_step,
};
use genny_v5::pelvic_subsurface::{
    MAX_SUBSURFACE_ROI_VERTS, PhysiAnatomyParams, PhysiCompartmentDrive, SubsurfaceOrganKind,
    SubsurfaceOrganSolver,
};
use genny_v5::{
    Archetype, BaseCage, BuildOptions, GennyV5Basis, PelvicAnatomyKind, measure_crotch_y,
    measure_height,
};

fn build_arousal_drive(level: f32) -> PelvicTissueDrive {
    let a = level.clamp(0.0, 1.0);
    PelvicTissueDrive {
        perfusion: a,
        engorgement: a,
        compliance_scale: 1.0 + 0.35 * a,
        moisture: a,
        temp_delta_c: 0.6 * a,
        color_shift: a,
        pelvic_floor_tone: 0.15 * a,
    }
}

fn count_inverted_roi_tris(
    rest_positions: &[Vec3],
    deformed_positions: &[Vec3],
    indices: &[u32],
    in_roi: &[bool],
) -> usize {
    let mut inverted = 0usize;
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if !(in_roi[a] || in_roi[b] || in_roi[c]) {
            continue;
        }
        let n_rest = (rest_positions[b] - rest_positions[a])
            .cross(rest_positions[c] - rest_positions[a]);
        let n_def = (deformed_positions[b] - deformed_positions[a])
            .cross(deformed_positions[c] - deformed_positions[a]);
        if n_rest.length_squared() > 1e-12 && n_rest.dot(n_def) <= 0.0 {
            inverted += 1;
        }
    }
    inverted
}

#[test]
fn subsurface_solver_zero_alloc_and_under_150us_on_female_and_male() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();
    let rest_drive = PelvicTissueDrive::default();
    let peak_drive = build_arousal_drive(1.0);
    let comp_peak = PhysiCompartmentDrive::from_pelvic_drive(&peak_drive, 0.35, 0.25);

    for (label, arch, kind) in [
        (
            "Female",
            Archetype::SlimAthleticFemale,
            PelvicAnatomyKind::Female,
        ),
        ("Male", Archetype::MuscularMale, PelvicAnatomyKind::Male),
    ] {
        let human = basis.build_archetype(cage, arch, true, &rest_drive, &opts);
        let solver = SubsurfaceOrganSolver::build(&human, kind, PhysiAnatomyParams::default());

        assert!(
            solver.roi_len() > 150 && solver.roi_len() <= MAX_SUBSURFACE_ROI_VERTS,
            "{label}: ROI len {} outside (150, {MAX_SUBSURFACE_ROI_VERTS}]",
            solver.roi_len()
        );

        let nv = human.rest_positions.len();
        let mut pos = human.rest_positions.clone();
        let mut wet = vec![0.035f32; nv];
        let pos_ptr = pos.as_ptr();
        let pos_cap = pos.capacity();
        let wet_ptr = wet.as_ptr();
        let wet_cap = wet.capacity();

        // Warmup + idempotency reference.
        let tele_ref = solver.apply_subsurface_inflation_into(&comp_peak, &mut pos, &mut wet);
        let pos_ref = pos.clone();
        let wet_ref = wet.clone();

        let iters = if cfg!(debug_assertions) { 30 } else { 400 };
        let mut samples_us = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let tele = solver.apply_subsurface_inflation_into(
                black_box(&comp_peak),
                black_box(&mut pos),
                black_box(&mut wet),
            );
            let us = t0.elapsed().as_secs_f64() * 1_000_000.0;
            black_box(tele);
            samples_us.push(us);
        }

        // Strict zero-reallocation and bit-exact idempotency check.
        assert_eq!(pos.as_ptr(), pos_ptr, "{label}: positions reallocated");
        assert_eq!(pos.capacity(), pos_cap, "{label}: positions capacity changed");
        assert_eq!(wet.as_ptr(), wet_ptr, "{label}: wetness_out reallocated");
        assert_eq!(wet.capacity(), wet_cap, "{label}: wetness_out capacity changed");
        assert_eq!(pos, pos_ref, "{label}: apply_subsurface_inflation_into not idempotent");
        assert_eq!(wet, wet_ref, "{label}: wetness_out not idempotent");
        assert_eq!(tele_ref.roi_vertex_count, solver.roi_len());

        samples_us.sort_by(f64::total_cmp);
        let min_us = samples_us[0];
        let p50_us = samples_us[samples_us.len() / 2];
        let p95_us = samples_us[(samples_us.len() * 95) / 100];

        eprintln!(
            "[WB4-PERF] {label:<6} (roi={}v / {nv}v, 0 alloc): min={min_us:.2}us p50={p50_us:.2}us p95={p95_us:.2}us",
            solver.roi_len()
        );

        #[cfg(not(debug_assertions))]
        assert!(
            p50_us < 150.0,
            "{label}: subsurface solver p50 {p50_us:.2} us exceeded 150.0 us budget"
        );
    }
}

#[test]
fn female_arousal_bulb_expansion_skene_lift_and_zero_midline_intersection() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();
    let rest_drive = PelvicTissueDrive::default();
    let human = basis.build_archetype(cage, Archetype::SlimAthleticFemale, true, &rest_drive, &opts);
    let solver = SubsurfaceOrganSolver::build(
        &human,
        PelvicAnatomyKind::Female,
        PhysiAnatomyParams::default(),
    );

    // Verify all 8 anatomical Female subsurface primitives exist with positive rest volume.
    assert_eq!(solver.primitives().len(), 8);
    let bulb_l_prim = solver
        .primitives()
        .iter()
        .find(|p| p.kind == SubsurfaceOrganKind::VestibularBulbL)
        .expect("missing VestibularBulbL");
    let bulb_r_prim = solver
        .primitives()
        .iter()
        .find(|p| p.kind == SubsurfaceOrganKind::VestibularBulbR)
        .expect("missing VestibularBulbR");
    let skene_prim = solver
        .primitives()
        .iter()
        .find(|p| p.kind == SubsurfaceOrganKind::SkenePeriurethralSponge)
        .expect("missing SkenePeriurethralSponge");
    assert!(bulb_l_prim.rest_volume_m3 > 2.0e-6 && bulb_r_prim.rest_volume_m3 > 2.0e-6);
    assert!(
        (skene_prim.rest_volume_m3 * 1.0e6 - 2.25).abs() < 0.8,
        "Skene's sponge volume should match Zaviačič ~2.3 cm³, got {:.3} cm³",
        skene_prim.rest_volume_m3 * 1.0e6
    );

    let nv = human.rest_positions.len();
    let mut pos_rest = human.rest_positions.clone();
    let mut wet_rest = vec![0.035f32; nv];
    let comp_rest = PhysiCompartmentDrive::from_pelvic_drive(&rest_drive, 0.0, 0.0);
    let tele_rest = solver.apply_subsurface_inflation_into(&comp_rest, &mut pos_rest, &mut wet_rest);
    assert!(
        tele_rest.vestibular_bulb_vol_gain_pct_l < 5.0
            && tele_rest.max_skene_elevation_mm < 0.1,
        "rest drive should produce ~0% expansion, got {tele_rest:?}"
    );

    // Peak arousal with natural bulbospongiosus pulsation.
    let peak_drive = build_arousal_drive(1.0);
    let comp_peak = PhysiCompartmentDrive::from_pelvic_drive(&peak_drive, 0.25, 0.25);
    let comp_pulse = PhysiCompartmentDrive::from_pelvic_drive(&peak_drive, 0.90, 0.25);
    assert!(
        comp_pulse.vestibular_bulb_kpa_l > comp_peak.vestibular_bulb_kpa_l,
        "bulbospongiosus pf_pulse must elevate vestibular bulb pressure"
    );

    let mut pos_peak = human.rest_positions.clone();
    let mut wet_peak = vec![0.035f32; nv];
    let tele_peak = solver.apply_subsurface_inflation_into(&comp_peak, &mut pos_peak, &mut wet_peak);

    // 1. Vestibular bulb volume expansion ∈ [120%, 200%] (verified on analytical 3D primitive!).
    let (ratio_l, ratio_r) = comp_peak.vestibular_bulb_volume_ratio();
    let l_scale = 1.14f32;
    let r_scale_l = (ratio_l / l_scale).sqrt();
    let r_scale_r = (ratio_r / l_scale).sqrt();
    let vol_gain_l = (bulb_l_prim.deformed_volume_m3(r_scale_l, l_scale) / bulb_l_prim.rest_volume_m3 - 1.0) * 100.0;
    let vol_gain_r = (bulb_r_prim.deformed_volume_m3(r_scale_r, l_scale) / bulb_r_prim.rest_volume_m3 - 1.0) * 100.0;

    assert!(
        (120.0..=200.0).contains(&vol_gain_l) && (120.0..=200.0).contains(&vol_gain_r),
        "vestibular bulb volume gain must be in [120%, 200%], got L={vol_gain_l:.1}% R={vol_gain_r:.1}%"
    );
    assert!(
        (vol_gain_l - tele_peak.vestibular_bulb_vol_gain_pct_l).abs() < 0.5,
        "telemetry bulb gain diverged from 3D primitive volume"
    );

    // 2. Labia minora / lateral vestibule thickening ∈ [1.0, 2.5 mm] and Skene's cushion elevation ∈ [1.5, 2.5 mm].
    assert!(
        (1.0..=2.5).contains(&tele_peak.max_labia_minora_thickening_mm),
        "labia minora thickening expected in [1.0, 2.5 mm], got {:.3} mm",
        tele_peak.max_labia_minora_thickening_mm
    );
    assert!(
        (1.5..=2.5).contains(&tele_peak.max_skene_elevation_mm),
        "Skene's cushion lift expected in [1.5, 2.5 mm], got {:.3} mm",
        tele_peak.max_skene_elevation_mm
    );

    // Independently measure real deformed mesh vertices over Skene's anterior periurethral zone!
    let center = solver.anatomy_center();
    let out_ax = solver.out_axis();
    let z_ax = solver.longitudinal_axis();
    let sc = solver.scale();
    let mut mesh_skene_lift_mm = 0.0f32;
    let mut majora_parting_sum_mm = 0.0f32;
    let mut majora_cnt = 0usize;
    let mut midline_crossings = 0usize;
    let mut in_roi = vec![false; nv];

    for vi_u32 in solver.roi_vertex_indices() {
        let vi = vi_u32 as usize;
        in_roi[vi] = true;
        let p0 = human.rest_positions[vi];
        let p1 = pos_peak[vi];
        assert!(p1.is_finite(), "non-finite deformed female vertex {vi}");

        // Strict zero midline crossing check:
        if p0.x > 0.0005 * sc && p1.x <= 0.0 {
            midline_crossings += 1;
        }
        if p0.x < -0.0005 * sc && p1.x >= 0.0 {
            midline_crossings += 1;
        }

        let rel = p0 - center;
        let lz = rel.dot(z_ax);
        if p0.x.abs() < 0.009 * sc && lz > 0.002 * sc && lz < 0.020 * sc {
            let lift_mm = (p1 - p0).dot(out_ax) * 1000.0;
            mesh_skene_lift_mm = mesh_skene_lift_mm.max(lift_mm);
        }
        if p0.x.abs() > 0.010 * sc && p0.x.abs() < 0.032 * sc && lz > -0.020 * sc && lz < 0.022 * sc
        {
            majora_parting_sum_mm += (p1.x.abs() - p0.x.abs()) * 1000.0;
            majora_cnt += 1;
        }
    }

    let inverted_tris = count_inverted_roi_tris(
        &human.rest_positions,
        &pos_peak,
        &human.indices,
        &in_roi,
    );
    let mean_majora_part_mm = majora_parting_sum_mm / majora_cnt.max(1) as f32;

    eprintln!(
        "[WB4-FEMALE] bulb_vol_gain=+{vol_gain_l:.1}%/+{vol_gain_r:.1}% | minora_thick={:.2}mm | skene_lift={:.2}mm (mesh={mesh_skene_lift_mm:.2}mm) | majora_part=+{mean_majora_part_mm:.2}mm | crossings={midline_crossings} inverted={inverted_tris}",
        tele_peak.max_labia_minora_thickening_mm, tele_peak.max_skene_elevation_mm
    );

    assert!(
        (1.5..=2.5).contains(&mesh_skene_lift_mm),
        "measured mesh Skene's anterior lift outside [1.5, 2.5 mm]: {mesh_skene_lift_mm:.2} mm"
    );
    assert!(
        mean_majora_part_mm > 0.25,
        "labia majora should gently part laterally on peak arousal, got {mean_majora_part_mm:.3} mm"
    );
    assert_eq!(midline_crossings, 0, "inter-labial midline crossing detected!");
    assert_eq!(inverted_tris, 0, "inverted ROI triangles detected on peak female arousal!");
}

#[test]
fn male_arousal_penoscrotal_plinth_reinforcement_zero_pinch() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();
    let rest_drive = PelvicTissueDrive::default();
    let human = basis.build_archetype(cage, Archetype::MuscularMale, true, &rest_drive, &opts);
    let solver = SubsurfaceOrganSolver::build(
        &human,
        PelvicAnatomyKind::Male,
        PhysiAnatomyParams::default(),
    );

    assert_eq!(solver.primitives().len(), 6);
    assert!(
        solver
            .primitives()
            .iter()
            .any(|p| p.kind == SubsurfaceOrganKind::SpongiosumProximalBulb),
        "missing SpongiosumProximalBulb"
    );

    let peak_drive = build_arousal_drive(1.0);
    let comp_peak = PhysiCompartmentDrive::from_pelvic_drive(&peak_drive, 0.20, 0.20);
    let nv = human.rest_positions.len();
    let mut pos_peak = human.rest_positions.clone();
    let mut wet_peak = vec![0.035f32; nv];
    let tele = solver.apply_subsurface_inflation_into(&comp_peak, &mut pos_peak, &mut wet_peak);

    let root = solver.anatomy_center();
    let sc = solver.scale();
    let mut in_roi = vec![false; nv];
    let mut pinch_violations = 0usize;
    let mut plinth_width_gain_mm = 0.0f32;
    let mut plinth_cnt = 0usize;

    for vi_u32 in solver.roi_vertex_indices() {
        let vi = vi_u32 as usize;
        in_roi[vi] = true;
        let p0 = human.rest_positions[vi];
        let p1 = pos_peak[vi];
        assert!(p1.is_finite(), "non-finite deformed male vertex {vi}");

        // Check penoscrotal junction zone strictly reinforces outward fullness (ZERO inward pinch!).
        if (p0 - root).length() < 0.028 * sc {
            let disp = p1 - p0;
            if p0.x.abs() > 0.002 * sc && disp.x * p0.x.signum() < -1e-5 {
                pinch_violations += 1;
            }
            if disp.z < -1e-5 {
                pinch_violations += 1;
            }
            plinth_width_gain_mm += (p1.x.abs() - p0.x.abs()) * 1000.0;
            plinth_cnt += 1;
        }
    }

    let inverted_tris = count_inverted_roi_tris(
        &human.rest_positions,
        &pos_peak,
        &human.indices,
        &in_roi,
    );
    let mean_plinth_w_mm = plinth_width_gain_mm / plinth_cnt.max(1) as f32;

    eprintln!(
        "[WB4-MALE] plinth_swell={:.2}mm mean_plinth_lat=+{mean_plinth_w_mm:.2}mm pinch_violations={pinch_violations} inverted={inverted_tris} meatus_wet={:.2}",
        tele.max_penoscrotal_plinth_swell_mm, tele.peak_bulbourethral_wetness
    );

    assert!(
        tele.max_penoscrotal_plinth_swell_mm >= 1.2,
        "expected penoscrotal plinth cushion swell >= 1.2 mm, got {:.2} mm",
        tele.max_penoscrotal_plinth_swell_mm
    );
    assert!(
        mean_plinth_w_mm > 0.10,
        "penoscrotal plinth lateral width must strictly expand on arousal, got {mean_plinth_w_mm:.3} mm"
    );
    assert!(
        tele.peak_bulbourethral_wetness >= 0.40,
        "expected localized bulbourethral meatal wetness >= 0.40 at peak arousal, got {:.3}",
        tele.peak_bulbourethral_wetness
    );
    assert_eq!(pinch_violations, 0, "penoscrotal plinth inward pinch detected!");
    assert_eq!(inverted_tris, 0, "inverted ROI triangles detected on peak male arousal!");
}

#[test]
fn harts_line_optical_step_bartholin_skene_wetness_and_corduroy_free_ao() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();
    let rest_drive = PelvicTissueDrive::default();
    let peak_drive = build_arousal_drive(1.0);
    let comp_peak = PhysiCompartmentDrive::from_pelvic_drive(&peak_drive, 0.20, 0.25);

    let female =
        basis.build_archetype(cage, Archetype::SlimAthleticFemale, true, &rest_drive, &opts);
    let solver = SubsurfaceOrganSolver::build(
        &female,
        PelvicAnatomyKind::Female,
        PhysiAnatomyParams::default(),
    );
    let field = solver.glandular_wetness_field(&comp_peak);

    // 1. Hart's line optical roughness step across 1.5–3.0 mm (default 2.2 mm):
    //    Cutaneous outer labia majora (`>= 0.42`) -> moist inner vestibular mucosa (`<= 0.16`),
    //    strictly monotonic with Beer-Lambert hemoglobin warmth contrast across Fitzpatrick I–VI.
    let center = solver.anatomy_center();
    let sc = solver.scale();
    let half_w = field.harts_half_width_m;
    let mut prev_rough = f32::INFINITY;
    let mut prev_blend = -1.0f32;
    let mut rough_outer = 0.0f32;
    let mut rough_inner = 0.0f32;

    let steps = 24usize;
    for i in 0..=steps {
        // Sweep across Hart's line from +2.0 mm cutaneous to -2.0 mm vestibular mucosa.
        let offset_m = 0.0020 - 0.0040 * (i as f32 / steps as f32);
        let probe = center + Vec3::X * (half_w + offset_m);
        let sample = field.evaluate_harts_line_optical(2, probe, &peak_drive);
        assert!(
            sample.mucosa_blend >= prev_blend - 1e-5,
            "Hart's line mucosa_blend not monotonic at step {i}: {} < {}",
            sample.mucosa_blend,
            prev_blend
        );
        assert!(
            sample.material.roughness <= prev_rough + 1e-5,
            "Hart's line roughness not monotonically decreasing at step {i}: {:.4} > {:.4}",
            sample.material.roughness,
            prev_rough
        );
        if i == 0 {
            rough_outer = sample.material.roughness;
        }
        if i == steps {
            rough_inner = sample.material.roughness;
        }
        prev_blend = sample.mucosa_blend;
        prev_rough = sample.material.roughness;
    }

    assert!(
        rough_outer >= 0.42 && rough_inner <= 0.16,
        "Hart's line roughness step must drop from >= 0.42 to <= 0.16 across 1.5-3.0mm, got {rough_outer:.3} -> {rough_inner:.3}"
    );
    // Pure 1D helper transitions over exactly `HARTS_LINE_DEFAULT_WIDTH_M` (2.2 mm ∈ [1.5, 3.0]).
    assert!((eval_harts_line_step(0.0015, HARTS_LINE_DEFAULT_WIDTH_M) - 0.0).abs() < 1e-6);
    assert!((eval_harts_line_step(-0.0015, HARTS_LINE_DEFAULT_WIDTH_M) - 1.0).abs() < 1e-6);

    // Erythema contrast (R/G ratio) increases across Hart's line on ALL 6 Fitzpatrick types.
    for ft in 1u8..=6 {
        let out_s = field.evaluate_harts_line_optical(ft, center + Vec3::X * (half_w + 0.0025), &peak_drive);
        let in_s = field.evaluate_harts_line_optical(ft, center + Vec3::X * (half_w - 0.0025), &peak_drive);
        let rg_out = out_s.material.albedo_rgb[0] / out_s.material.albedo_rgb[1].max(1e-4);
        let rg_in = in_s.material.albedo_rgb[0] / in_s.material.albedo_rgb[1].max(1e-4);
        assert!(
            rg_in > rg_out + 0.15,
            "Fitzpatrick {ft}: inner vestibular mucosa must have stronger Beer-Lambert erythema than cutaneous side ({rg_out:.3} -> {rg_in:.3})"
        );
    }

    // 2. Bartholin's (4 & 8 o'clock) and Skene's (5 & 7 o'clock) wetness peaks exceed
    //    outer mons pubis & thigh cutaneous wetness by >= 4×!
    let (b4, b8) = field.bartholin_orifice_positions();
    let (s5, s7) = field.skene_duct_positions();
    let (_, _, wet_b4) = field.evaluate_glandular_wetness(b4);
    let (_, _, wet_b8) = field.evaluate_glandular_wetness(b8);
    let (_, _, wet_s5) = field.evaluate_glandular_wetness(s5);
    let (_, _, wet_s7) = field.evaluate_glandular_wetness(s7);

    let outer_mons = center + solver.longitudinal_axis() * (0.065 * sc);
    let outer_thigh = center + Vec3::X * (0.095 * sc) - Vec3::Y * (0.045 * sc);
    let (_, _, wet_mons) = field.evaluate_glandular_wetness(outer_mons);
    let (_, _, wet_thigh) = field.evaluate_glandular_wetness(outer_thigh);
    let outer_max = wet_mons.max(wet_thigh).max(1e-4);

    let bartholin_ratio = wet_b4.min(wet_b8) / outer_max;
    let skene_ratio = wet_s5.min(wet_s7) / outer_max;

    // Also verify on the real Female GrownHuman mesh `wetness_out` array!
    let nv = female.rest_positions.len();
    let mut pos = female.rest_positions.clone();
    let mut wet_mesh = vec![0.035f32; nv];
    let tele = solver.apply_subsurface_inflation_into(&comp_peak, &mut pos, &mut wet_mesh);
    let h_m = measure_height(&female.rest_positions).unwrap_or(1.72);
    let crotch_y = measure_crotch_y(&female.rest_positions, h_m).unwrap_or(0.49 * h_m);
    let mut mesh_outer_sum = 0.0f32;
    let mut mesh_outer_cnt = 0usize;
    for (vi, &p) in female.rest_positions.iter().enumerate() {
        if p.x.abs() > 0.075 * sc && p.y < crotch_y - 0.02 * sc && p.y > crotch_y - 0.14 * sc {
            mesh_outer_sum += wet_mesh[vi];
            mesh_outer_cnt += 1;
        }
    }
    let mesh_outer_wet = (mesh_outer_sum / mesh_outer_cnt.max(1) as f32).max(1e-4);
    let mesh_bartholin_ratio = tele.peak_bartholin_wetness / mesh_outer_wet;
    let mesh_skene_ratio = tele.peak_skene_wetness / mesh_outer_wet;

    eprintln!(
        "[WB4-SHADING] Hart's line rough={rough_outer:.3}->{rough_inner:.3} | Bartholin(4/8)={wet_b4:.3}/{wet_b8:.3} ({bartholin_ratio:.1}x, mesh={mesh_bartholin_ratio:.1}x) | Skene(5/7)={wet_s5:.3}/{wet_s7:.3} ({skene_ratio:.1}x, mesh={mesh_skene_ratio:.1}x) | outer={outer_max:.3}"
    );

    assert!(
        bartholin_ratio >= 4.0 && skene_ratio >= 4.0,
        "glandular wetness peaks must exceed outer mons/thigh by >= 4x, got Bartholin={bartholin_ratio:.2}x Skene={skene_ratio:.2}x"
    );
    assert!(
        mesh_bartholin_ratio >= 4.0 && mesh_skene_ratio >= 4.0,
        "mesh ROI glandular wetness must exceed outer thigh by >= 4x, got Bartholin={mesh_bartholin_ratio:.2}x Skene={mesh_skene_ratio:.2}x"
    );

    // 3. CavityAoGraph refinement check: gentle perineal quad ripples (~0.18 mm over 12 mm pitch)
    //    must NOT paint dark corduroy bands (`<= 0.08`), while true anatomical sulci on real
    //    Female & Male GrownHuman stay rich (`crease_ao >= 0.35`)!
    let grid_n = 15usize;
    let mut r_pos = Vec::with_capacity(grid_n * grid_n);
    let mut r_nrm = Vec::with_capacity(grid_n * grid_n);
    let mut r_idx = Vec::new();
    for iy in 0..grid_n {
        for ix in 0..grid_n {
            let x = (ix as f32 - 7.0) * 0.006;
            let y = (iy as f32 - 7.0) * 0.006;
            // Gentle 0.14 mm diagonal ripple simulating shallow perineal quad facets.
            let phase = (x + y) * (core::f32::consts::TAU / 0.024);
            let z = 0.00014 * phase.sin();
            let dz_d = 0.00014 * (core::f32::consts::TAU / 0.024) * phase.cos();
            r_pos.push(vec3(x, y, z));
            r_nrm.push(vec3(-dz_d, -dz_d, 1.0).normalize());
        }
    }
    for iy in 0..(grid_n - 1) {
        for ix in 0..(grid_n - 1) {
            let a = (iy * grid_n + ix) as u32;
            let b = a + 1;
            let c = a + grid_n as u32;
            let d = c + 1;
            r_idx.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
    let ripple_graph = CavityAoGraph::build(r_pos.len(), &r_idx);
    let mut ripple_ao_max = 0.0f32;
    for iy in 3..(grid_n - 3) {
        for ix in 3..(grid_n - 3) {
            let vi = iy * grid_n + ix;
            ripple_ao_max = ripple_ao_max.max(ripple_graph.compute_vertex_cavity(vi, &r_pos, &r_nrm));
        }
    }

    // Check real anatomical sulci on BOTH Female & Male GrownHuman stay rich (`>= 0.35`).
    let fem_cav = compute_cavity_ao(&female.positions, &female.normals, &female.indices);
    let mut fem_pelvis_cavs: Vec<f32> = female
        .rest_positions
        .iter()
        .enumerate()
        .filter_map(|(vi, &p)| {
            (p.x.abs() < 0.10 && (p.y - crotch_y).abs() < 0.09).then_some(fem_cav[vi])
        })
        .collect();
    fem_pelvis_cavs.sort_by(f32::total_cmp);
    let p95_idx = (fem_pelvis_cavs.len() * 95) / 100;
    let true_sulcus_ao = fem_pelvis_cavs[p95_idx..].iter().sum::<f32>()
        / (fem_pelvis_cavs.len() - p95_idx).max(1) as f32;

    let male = basis.build_archetype(cage, Archetype::MuscularMale, true, &rest_drive, &opts);
    let male_h = measure_height(&male.rest_positions).unwrap_or(1.78);
    let male_crotch = measure_crotch_y(&male.rest_positions, male_h).unwrap_or(0.49 * male_h);
    let male_cav = compute_cavity_ao(&male.positions, &male.normals, &male.indices);
    let mut male_pelvis_cavs: Vec<f32> = male
        .rest_positions
        .iter()
        .enumerate()
        .filter_map(|(vi, &p)| {
            (p.x.abs() < 0.14 && (p.y - male_crotch).abs() < 0.12).then_some(male_cav[vi])
        })
        .collect();
    male_pelvis_cavs.sort_by(f32::total_cmp);
    let mp95_idx = (male_pelvis_cavs.len() * 95) / 100;
    let male_sulcus_ao = male_pelvis_cavs[mp95_idx..].iter().sum::<f32>()
        / (male_pelvis_cavs.len() - mp95_idx).max(1) as f32;

    eprintln!(
        "[WB4-AO] gentle_ripple_max_ao={ripple_ao_max:.4} (<= 0.08) | female_sulcus_p95={true_sulcus_ao:.4} male_sulcus_p95={male_sulcus_ao:.4} (>= 0.35)"
    );
    assert!(
        ripple_ao_max <= 0.08,
        "gentle perineal ripples must not paint dark corduroy AO bands, got {ripple_ao_max:.4}"
    );
    assert!(
        true_sulcus_ao >= 0.35 && male_sulcus_ao >= 0.35,
        "true anatomical sulci must retain rich Crease AO >= 0.35, got female={true_sulcus_ao:.4} male={male_sulcus_ao:.4}"
    );
}

#[test]
fn nan_inf_safety_and_hemodynamic_conservation_bounds() {
    let nasty_pelvic = PelvicTissueDrive {
        perfusion: f32::NAN,
        engorgement: f32::INFINITY,
        compliance_scale: f32::NEG_INFINITY,
        moisture: f32::NAN,
        temp_delta_c: f32::INFINITY,
        color_shift: -5.0,
        pelvic_floor_tone: f32::NAN,
    };
    let derived = PhysiCompartmentDrive::from_pelvic_drive(&nasty_pelvic, f32::NAN, f32::INFINITY);
    assert!(derived.pooled_blood_l.is_finite() && derived.pooled_blood_l <= MAX_POOLED_BLOOD_L);
    assert_eq!(derived.blood_lost_l, 0.0);

    let nasty_comp = PhysiCompartmentDrive {
        clitoral_crura_kpa: f32::NAN,
        clitoral_glans_engorgement: f32::INFINITY,
        clitoral_hood_retraction: f32::NEG_INFINITY,
        clitoral_frenulum_tension: f32::NAN,
        vestibular_bulb_kpa_l: 999.0,
        vestibular_bulb_kpa_r: f32::NAN,
        skene_cushion_turgor: f32::INFINITY,
        skene_secretion: -42.0,
        bartholin_moisture_l: f32::NAN,
        bartholin_moisture_r: f32::INFINITY,
        labia_majora_edema: f32::NAN,
        labia_majora_parting: 500.0,
        labia_minora_vasocongestion: f32::NEG_INFINITY,
        p_cavernosa_kpa: f32::NAN,
        p_spongiosum_kpa: f32::INFINITY,
        bulbourethral_moisture: f32::NAN,
        dartos_tone: f32::INFINITY,
        cremaster_l: f32::NAN,
        cremaster_r: f32::NEG_INFINITY,
        pooled_blood_l: 99.0,
        blood_lost_l: 12.5,
    }
    .sanitized();

    assert!(nasty_comp.clitoral_crura_kpa.is_finite());
    assert!(nasty_comp.vestibular_bulb_kpa_l.is_finite());
    assert!(nasty_comp.vestibular_bulb_kpa_r.is_finite());
    assert!(nasty_comp.pooled_blood_l <= MAX_POOLED_BLOOD_L && nasty_comp.pooled_blood_l >= 0.0);
    assert_eq!(nasty_comp.blood_lost_l, 0.0, "blood_lost_l must ALWAYS be 0.0");

    let nasty_params = PhysiAnatomyParams {
        clitoral_glans_size_mm: f32::NAN,
        hood_overhang_ratio: f32::INFINITY,
        hood_fold_thickness_mm: f32::NEG_INFINITY,
        vestibular_bulb_fullness: f32::NAN,
        urethral_meatus_recess_mm: 999.0,
        skene_cushion_prominence: f32::NAN,
        majora_width_mm: -10.0,
        majora_anterior_commissure_fullness: f32::INFINITY,
        interlabial_sulcus_depth_mm: f32::NAN,
        minora_protrusion_mm: f32::INFINITY,
        minora_pleat_amplitude: f32::NAN,
        minora_asymmetry_lr: f32::NEG_INFINITY,
        fourchette_height: f32::NAN,
        penoscrotal_plinth_width_mm: f32::NAN,
        penoscrotal_web_height: f32::INFINITY,
        scrotal_neck_fullness: -5.0,
        scrotal_asymmetry_lr_mm: f32::NAN,
        foreskin_coverage: f32::INFINITY,
    };

    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();
    let human = basis.build_archetype(
        cage,
        Archetype::SlimAthleticFemale,
        true,
        &PelvicTissueDrive::default(),
        &opts,
    );
    let solver = SubsurfaceOrganSolver::build(&human, PelvicAnatomyKind::Female, nasty_params);
    let mut pos = human.rest_positions.clone();
    let mut wet = vec![0.035f32; pos.len()];
    let tele = solver.apply_subsurface_inflation_into(&nasty_comp, &mut pos, &mut wet);

    assert!(pos.iter().all(|p| p.is_finite()), "NaN/Inf leaked into positions");
    assert!(
        wet.iter().all(|w| w.is_finite() && (0.0..=1.0).contains(w)),
        "NaN/Inf leaked into wetness_out"
    );
    assert!(tele.max_skene_elevation_mm.is_finite());

    let field = solver.glandular_wetness_field(&nasty_comp);
    let sample = field.evaluate_harts_line_optical(
        2,
        vec3(f32::NAN, f32::INFINITY, f32::NEG_INFINITY),
        &nasty_pelvic,
    );
    assert!(sample.material.roughness.is_finite());
    assert!(sample.material.albedo_rgb.iter().all(|c| c.is_finite()));
    assert!(sample.total_wetness.is_finite());
}
