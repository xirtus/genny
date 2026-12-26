// SPDX-License-Identifier: GPL-3.0-only

//! Wave 1 verification suite for `genny-v5::pelvic_shading` (Moonshot Bet M4):
//! 1. Geometric Crease AO on real Female & Male `GrownHuman` meshes (contrast + runtime + zero-alloc ROI).
//! 2. Burley Dual-Lobe GGX energy conservation, warm multi-bounce AO, wet clearcoat vs dry matte thigh.
//! 3. Fitzpatrick I-VI 8-band Beer-Lambert chromophore monotonicity, mucosal vascularity, and dartos rugae response.

#![forbid(unsafe_code)]

use core::f32::consts::{FRAC_PI_2, PI, TAU};
use std::hint::black_box;
use std::time::Instant;

use bevy_math::{Vec3, vec3};
use foreplay_physiology::plugin::PelvicTissueDrive;
use genny_v5::anatomy_contracts::HydrostaticPressures;
use genny_v5::pelvic_shading::{
    CavityAoGraph, DEFAULT_MATSYNTH_PELVIC_ATLAS_SIZE, GLANS_SSS_SCALE_M, MAX_CAVITY_AO,
    MAX_CLEARCOAT_WEIGHT, MatsynthPelvicAtlas, MatsynthPelvicSample, PELVIC_SSS_RADIUS_RATIO,
    PelvicFragmentInput, PelvicLightRig, PelvicMicroNormalParams, PelvicMicroZone,
    SHAFT_SSS_SCALE_M, aces_filmic_tonemap_exposed, aces_filmic_tonemap_rgb,
    blend_collar_host_normals, blend_pelvic_zonal_material, classify_pelvic_micro_zone,
    compute_cavity_ao, eval_dual_lobe_ggx, grade_pelvic_chromophores, modulate_cavity_live_into,
    multi_bounce_crease_ao_rgb, perturb_dorsal_vein_normal, perturb_pelvic_micro_normal,
    perturb_pelvic_micro_normal_filtered, shade_pelvic_barycentric, shade_pelvic_fragment,
    shade_pelvic_fragment_detailed,
};
use genny_v5::{
    Archetype, BaseCage, BiophysicalChromophores, BuildOptions, BurleyDiffusionProfile,
    GennyV5Basis, MatsynthSkinSpec, MatsynthSkinTextures, PelvicAnatomyKind, SkinChartRegion,
    SkinSwatch, measure_crotch_y, measure_height,
};

fn rel_luminance(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[test]
fn cavity_ao_separates_crevices_from_ridges_on_real_grown_human() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();
    let drive = PelvicTissueDrive::default();

    for (label, arch, kind) in [
        ("Female", Archetype::SlimAthleticFemale, PelvicAnatomyKind::Female),
        ("Male", Archetype::MuscularMale, PelvicAnatomyKind::Male),
    ] {
        let human = basis.build_archetype(cage, arch, true, &drive, &opts);
        let nv = human.positions.len();

        // Warmup + timed release build of full-mesh geometric Crease AO.
        let _warm = compute_cavity_ao(&human.positions, &human.normals, &human.indices);
        let mut best_ms = f64::INFINITY;
        let mut cavity = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            cavity = compute_cavity_ao(
                black_box(&human.positions),
                black_box(&human.normals),
                black_box(&human.indices),
            );
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            if ms < best_ms {
                best_ms = ms;
            }
        }
        let tg0 = Instant::now();
        let graph = CavityAoGraph::build(nv, &human.indices);
        let csr_ms = tg0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(cavity.len(), nv);
        assert!(
            cavity
                .iter()
                .all(|&c| c.is_finite() && (0.0..=MAX_CAVITY_AO).contains(&c)),
            "{label}: non-finite or out-of-range cavity value"
        );

        let h_m = measure_height(&human.rest_positions).unwrap_or(1.72);
        let crotch_y = measure_crotch_y(&human.rest_positions, h_m).unwrap_or(0.49 * h_m);

        // Collect pelvic ROI cavities and compare recessed sulci/creases (top decile)
        // against exposed convex ridges (bottom decile) & exposed upper thighs.
        let mut pelvis_cavs: Vec<f32> = Vec::new();
        let mut ridge_thigh_cavs: Vec<f32> = Vec::new();
        let mut roi_indices: Vec<u32> = Vec::new();

        for (vi, &p) in human.rest_positions.iter().enumerate() {
            if p.x.abs() < 0.14 && p.y > crotch_y - 0.12 && p.y < crotch_y + 0.12 {
                pelvis_cavs.push(cavity[vi]);
                roi_indices.push(vi as u32);
            }
            // Exposed anterior upper-thigh ridge (strictly outside creases).
            if p.x.abs() > 0.07 && p.x.abs() < 0.16 && p.y > crotch_y - 0.18 && p.y < crotch_y - 0.03 && p.z > 0.03
            {
                ridge_thigh_cavs.push(cavity[vi]);
            }
        }

        assert!(
            pelvis_cavs.len() > 500,
            "{label}: expected >500 pelvic ROI vertices, got {}",
            pelvis_cavs.len()
        );
        assert!(
            ridge_thigh_cavs.len() > 50,
            "{label}: expected >50 exposed thigh ridge vertices, got {}",
            ridge_thigh_cavs.len()
        );

        pelvis_cavs.sort_by(|a, b| a.total_cmp(b));
        let p05_idx = pelvis_cavs.len() / 20;
        let p95_idx = (pelvis_cavs.len() * 95) / 100;
        let ridge_mean = pelvis_cavs[..p05_idx.max(1)].iter().sum::<f32>() / p05_idx.max(1) as f32;
        let crevice_mean = pelvis_cavs[p95_idx..].iter().sum::<f32>()
            / (pelvis_cavs.len() - p95_idx).max(1) as f32;
        let thigh_mean = ridge_thigh_cavs.iter().sum::<f32>() / ridge_thigh_cavs.len() as f32;
        let crease_ao_contrast = crevice_mean - ridge_mean;

        eprintln!(
            "[M4-AO] {label:<6} ({nv}v): total={best_ms:.2} ms (csr={csr_ms:.2} ms) | ridge_p05={ridge_mean:.3} thigh={thigh_mean:.3} crevice_p95={crevice_mean:.3} contrast={crease_ao_contrast:.3}"
        );

        assert!(
            crease_ao_contrast >= 0.25,
            "{label}: expected crease_ao_contrast >= 0.25, got {crease_ao_contrast:.4} (crevice={crevice_mean:.4}, ridge={ridge_mean:.4})"
        );
        assert!(
            crevice_mean > thigh_mean + 0.25,
            "{label}: crevices ({crevice_mean:.3}) must exceed exposed thigh ridges ({thigh_mean:.3}) by >= 0.25"
        );
        if !cfg!(debug_assertions) {
            assert!(
                best_ms < 25.0,
                "{label}: compute_cavity_ao took {best_ms:.2} ms, exceeding 25 ms budget"
            );
        }

        // Verify zero-alloc live ROI update matches full recompute bit-for-bit.
        let mut live_cav = vec![0.0f32; nv];
        let live_cap = live_cav.capacity();
        let t_roi = Instant::now();
        modulate_cavity_live_into(
            &graph,
            &roi_indices,
            &human.positions,
            &human.normals,
            &mut live_cav,
        );
        let roi_ms = t_roi.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(live_cav.capacity(), live_cap, "{label}: ROI update reallocated");
        for &vi in &roi_indices {
            assert!(
                (live_cav[vi as usize] - cavity[vi as usize]).abs() < 1e-6,
                "{label}: live ROI cavity diverged at vertex {vi}"
            );
        }
        eprintln!(
            "[M4-AO] {label:<6} live ROI ({}v, 0 alloc): {roi_ms:.3} ms",
            roi_indices.len()
        );

        // Sanity-check anatomical micro-zone classifier covers expected zones on real mesh.
        let mut saw_mucosa = false;
        let mut saw_dry = false;
        for (vi, &p) in human.rest_positions.iter().enumerate() {
            let z = classify_pelvic_micro_zone(p, &human.skin_masks[vi], kind, h_m, crotch_y);
            match z {
                PelvicMicroZone::LabiaMinoraMucosa | PelvicMicroZone::GlansCorona => {
                    saw_mucosa = true;
                }
                PelvicMicroZone::DrySkin => saw_dry = true,
                _ => {}
            }
        }
        assert!(saw_mucosa && saw_dry, "{label}: expected both mucosa and dry skin zones");
    }
}

#[test]
fn dual_lobe_ggx_energy_conservation_and_dry_thigh_matte() {
    let burley = BurleyDiffusionProfile::from_chromophores(&BiophysicalChromophores::fitzpatrick(2));
    let lights = PelvicLightRig::studio_for_camera(Vec3::X, Vec3::Y, Vec3::Z);

    // 1. Numerical hemisphere integration proves strict physical energy conservation (<= 1.0)
    //    across roughnesses, moistures, and view elevation angles.
    let n = Vec3::Z;
    for &theta_v_deg in &[5.0f32, 30.0, 60.0, 80.0] {
        let tv = theta_v_deg.to_radians();
        let v = vec3(tv.sin(), 0.0, tv.cos()).normalize();
        for &(rough, moist) in &[
            (0.62f32, 0.05f32),
            (0.45, 0.25),
            (0.28, 0.70),
            (0.20, 0.95),
        ] {
            let n_theta = 48usize;
            let n_phi = 72usize;
            let d_theta = FRAC_PI_2 / n_theta as f32;
            let d_phi = TAU / n_phi as f32;
            let mut spec_refl = 0.0f32;
            let mut diff_refl = 0.0f32;
            for it in 0..n_theta {
                let theta = (it as f32 + 0.5) * d_theta;
                let sin_t = theta.sin();
                let cos_t = theta.cos();
                let dw = sin_t * d_theta * d_phi;
                for ip in 0..n_phi {
                    let phi = (ip as f32 + 0.5) * d_phi;
                    let l = vec3(sin_t * phi.cos(), sin_t * phi.sin(), cos_t);
                    let s = eval_dual_lobe_ggx(n, v, l, rough, moist);
                    assert!(
                        s.spec_total.is_finite() && s.k_diffuse.is_finite(),
                        "non-finite GGX sample at rough={rough} moist={moist}"
                    );
                    spec_refl += s.spec_total * dw;
                    diff_refl += (s.k_diffuse / PI) * cos_t * dw;
                }
            }
            let total_albedo = spec_refl + diff_refl;
            assert!(
                total_albedo <= 1.02 && total_albedo > 0.0,
                "energy conservation violated at tv={theta_v_deg}deg rough={rough} moist={moist}: spec={spec_refl:.4} diff={diff_refl:.4} sum={total_albedo:.4}"
            );
        }
    }

    // 2. Dry upper thigh stays soft matte (`spec <= 0.04`), while wet mucosa produces a
    //    crisp, bright clearcoat highlight (`spec_lobe2 >> spec_dry`).
    let half_key = (lights.key_dir + Vec3::Z).normalize();
    let dry_thigh = PelvicFragmentInput {
        normal: Vec3::Z,
        view_dir: Vec3::Z,
        albedo_rgb: BiophysicalChromophores::fitzpatrick(2).evaluate_skin_rgb(),
        roughness: 0.60,
        moisture: 0.05,
        cavity: 0.02,
        thickness_norm: 0.85,
        flush: 0.08,
    };
    let dry_at_mirror = PelvicFragmentInput {
        normal: half_key,
        ..dry_thigh
    };
    let wet_mucosa = PelvicFragmentInput {
        normal: half_key,
        view_dir: Vec3::Z,
        albedo_rgb: [0.52, 0.22, 0.20],
        roughness: 0.24,
        moisture: 0.90,
        cavity: 0.05,
        thickness_norm: 0.22,
        flush: 0.72,
    };

    let b_dry = shade_pelvic_fragment_detailed(&dry_thigh, &lights, &burley);
    let b_dry_mirror = shade_pelvic_fragment_detailed(&dry_at_mirror, &lights, &burley);
    let b_wet = shade_pelvic_fragment_detailed(&wet_mucosa, &lights, &burley);

    let dry_spec_max = (b_dry.spec_lobe1_rgb[0] + b_dry.spec_lobe2_rgb[0])
        .max(b_dry.spec_lobe1_rgb[1] + b_dry.spec_lobe2_rgb[1]);
    let dry_mirror_spec = (b_dry_mirror.spec_lobe1_rgb[0] + b_dry_mirror.spec_lobe2_rgb[0])
        .max(b_dry_mirror.spec_lobe1_rgb[1] + b_dry_mirror.spec_lobe2_rgb[1]);
    let wet_clearcoat = b_wet.spec_lobe2_rgb[0];
    let wet_total_spec = b_wet.spec_lobe1_rgb[0] + b_wet.spec_lobe2_rgb[0];

    eprintln!(
        "[M4-GGX] dry_spec={dry_spec_max:.4} dry_mirror_spec={dry_mirror_spec:.4} wet_clearcoat={wet_clearcoat:.4} wet_total_spec={wet_total_spec:.4}"
    );
    assert_eq!(b_dry.spec_lobe2_rgb, [0.0, 0.0, 0.0], "dry thigh must have zero clearcoat");
    assert!(
        dry_spec_max <= 0.04 && dry_mirror_spec <= 0.04,
        "dry upper thigh specular must stay soft matte <= 0.04, got face={dry_spec_max:.4} mirror={dry_mirror_spec:.4}"
    );
    assert!(
        wet_clearcoat > 0.03 && wet_clearcoat <= 0.10 && wet_total_spec > dry_mirror_spec * 8.0,
        "wet mucosa must exhibit broad capped velvety clearcoat (no white plastic dot), got wet={wet_clearcoat:.4} vs dry={dry_mirror_spec:.4}"
    );

    // 3. Warm blood-tinted multi-bounce Crease AO (red > green > blue in deep recesses, never flat grey).
    let ao_ridge = multi_bounce_crease_ao_rgb(0.0, &burley);
    let ao_deep = multi_bounce_crease_ao_rgb(0.85, &burley);
    assert!((ao_ridge[0] - 1.0).abs() < 1e-5 && (ao_ridge[2] - 1.0).abs() < 1e-5);
    assert!(
        ao_deep[0] > ao_deep[1] && ao_deep[1] > ao_deep[2],
        "deep crevice AO must be warm hemoglobin-tinted (R > G > B), got {ao_deep:?}"
    );

    // 4. NaN / Inf resilience check.
    let nasty = PelvicFragmentInput {
        normal: vec3(f32::NAN, f32::INFINITY, 0.0),
        view_dir: vec3(0.0, f32::NEG_INFINITY, f32::NAN),
        albedo_rgb: [f32::NAN, -5.0, f32::INFINITY],
        roughness: f32::NAN,
        moisture: f32::INFINITY,
        cavity: f32::NAN,
        thickness_norm: -1.0,
        flush: f32::NAN,
    };
    let out = shade_pelvic_fragment(&nasty, &lights, &burley);
    assert!(out.iter().all(|c| c.is_finite() && *c >= 0.0), "NaN/Inf leaked: {out:?}");
}

#[test]
fn chromophore_grading_fitzpatrick_monotonic_and_dartos_rugae_response() {
    let rest = PelvicTissueDrive::default();
    let aroused = PelvicTissueDrive {
        perfusion: 0.85,
        engorgement: 0.85,
        moisture: 0.85,
        color_shift: 0.88,
        pelvic_floor_tone: 0.65,
        ..PelvicTissueDrive::default()
    };

    // 1. Fitzpatrick I..VI luminance strictly decreases across every zone, while
    //    mucosal vascularity (higher R/G ratio than dry skin) stays visible on ALL 6 phototypes,
    //    and hyperpigmented outer zones remain darker than adjacent dry thigh skin.
    for zone in [
        PelvicMicroZone::DrySkin,
        PelvicMicroZone::LabiaMajora,
        PelvicMicroZone::LabiaMinoraMucosa,
        PelvicMicroZone::GlansCorona,
        PelvicMicroZone::ScrotalRugae,
        PelvicMicroZone::AnalRosette,
    ] {
        let mut prev_lum = f32::INFINITY;
        for ft in 1u8..=6 {
            let mat = grade_pelvic_chromophores(ft, zone, &aroused);
            assert!(mat.albedo_rgb.iter().all(|c| c.is_finite() && (0.01..=0.98).contains(c)));
            let lum = rel_luminance(mat.albedo_rgb);
            assert!(
                lum < prev_lum,
                "zone {zone:?} Fitzpatrick {ft} luminance {lum:.4} not strictly below {prev_lum:.4}"
            );
            prev_lum = lum;
        }
    }

    for ft in 1u8..=6 {
        let dry = grade_pelvic_chromophores(ft, PelvicMicroZone::DrySkin, &aroused);
        let majora = grade_pelvic_chromophores(ft, PelvicMicroZone::LabiaMajora, &aroused);
        let scrotum = grade_pelvic_chromophores(ft, PelvicMicroZone::ScrotalRugae, &aroused);
        let minora_rest = grade_pelvic_chromophores(ft, PelvicMicroZone::LabiaMinoraMucosa, &rest);
        let minora_peak =
            grade_pelvic_chromophores(ft, PelvicMicroZone::LabiaMinoraMucosa, &aroused);
        let glans_peak = grade_pelvic_chromophores(ft, PelvicMicroZone::GlansCorona, &aroused);

        assert!(
            rel_luminance(majora.albedo_rgb) < rel_luminance(dry.albedo_rgb),
            "Fitzpatrick {ft}: LabiaMajora must show physiological hyperpigmentation vs DrySkin"
        );
        assert!(
            rel_luminance(scrotum.albedo_rgb) < rel_luminance(dry.albedo_rgb),
            "Fitzpatrick {ft}: ScrotalRugae must show physiological hyperpigmentation vs DrySkin"
        );

        let dry_rg = dry.albedo_rgb[0] / dry.albedo_rgb[1].max(1e-4);
        let minora_rg = minora_peak.albedo_rgb[0] / minora_peak.albedo_rgb[1].max(1e-4);
        let glans_rg = glans_peak.albedo_rgb[0] / glans_peak.albedo_rgb[1].max(1e-4);
        let minora_rest_rg = minora_rest.albedo_rgb[0] / minora_rest.albedo_rgb[1].max(1e-4);

        assert!(
            minora_rg > dry_rg + 0.20,
            "Fitzpatrick {ft}: LabiaMinoraMucosa vascular R/G ({minora_rg:.3}) must exceed DrySkin ({dry_rg:.3})"
        );
        assert!(
            glans_rg > dry_rg + 0.18,
            "Fitzpatrick {ft}: GlansCorona vascular R/G ({glans_rg:.3}) must exceed DrySkin ({dry_rg:.3})"
        );
        assert!(
            minora_rg > minora_rest_rg + 0.08,
            "Fitzpatrick {ft}: live perfusion/color_shift must intensify mucosal R/G ({minora_rest_rg:.3} -> {minora_rg:.3})"
        );
    }

    // 2. Dartos tone = 1.0 strictly increases scrotal rugae normal deflection vs dartos_tone = 0.0.
    let p_relaxed = PelvicMicroNormalParams {
        dartos_tone: 0.0,
        pf_tone: 0.0,
        strength: 1.0,
        anatomy_center: Vec3::ZERO,
    };
    let p_contracted = PelvicMicroNormalParams {
        dartos_tone: 1.0,
        pf_tone: 1.0,
        strength: 1.0,
        anatomy_center: Vec3::ZERO,
    };
    let base_n = Vec3::Z;
    let mut max_deg_relaxed = 0.0f32;
    let mut max_deg_contracted = 0.0f32;
    let mut rms_relaxed = 0.0f32;
    let mut rms_contracted = 0.0f32;
    let samples = 240usize;
    for i in 0..samples {
        let y = -0.03 + 0.06 * (i as f32 / samples as f32);
        let pos = vec3(0.008, y, 0.012);
        let n0 = perturb_pelvic_micro_normal(pos, base_n, PelvicMicroZone::ScrotalRugae, &p_relaxed);
        let n1 =
            perturb_pelvic_micro_normal(pos, base_n, PelvicMicroZone::ScrotalRugae, &p_contracted);
        assert!((n0.length() - 1.0).abs() < 1e-4 && n0.dot(base_n) > 0.0);
        assert!((n1.length() - 1.0).abs() < 1e-4 && n1.dot(base_n) > 0.0);
        let a0 = n0.dot(base_n).clamp(-1.0, 1.0).acos().to_degrees();
        let a1 = n1.dot(base_n).clamp(-1.0, 1.0).acos().to_degrees();
        max_deg_relaxed = max_deg_relaxed.max(a0);
        max_deg_contracted = max_deg_contracted.max(a1);
        rms_relaxed += a0 * a0;
        rms_contracted += a1 * a1;
    }
    rms_relaxed = (rms_relaxed / samples as f32).sqrt();
    rms_contracted = (rms_contracted / samples as f32).sqrt();
    eprintln!(
        "[M4-RUGAE] dartos=0.0: max={max_deg_relaxed:.2}deg rms={rms_relaxed:.2}deg | dartos=1.0: max={max_deg_contracted:.2}deg rms={rms_contracted:.2}deg"
    );
    assert!(
        max_deg_contracted <= 18.0
            && max_deg_contracted > max_deg_relaxed + 6.0
            && rms_contracted > rms_relaxed + 3.0,
        "dartos_tone=1.0 must deepen smooth soft rugae (<= 18 deg), got {max_deg_relaxed:.2} -> {max_deg_contracted:.2} deg (rms {rms_relaxed:.2} -> {rms_contracted:.2})"
    );

    // 3. AnalRosette radial pleats deepen with pf_tone, and all other zones stay finite unit normals.
    let mut rosette_0 = 0.0f32;
    let mut rosette_1 = 0.0f32;
    for k in 0..72 {
        let ang = (k as f32 / 72.0) * TAU;
        let pos = vec3(0.009 * ang.cos(), 0.009 * ang.sin(), 0.0);
        let n0 = perturb_pelvic_micro_normal(pos, base_n, PelvicMicroZone::AnalRosette, &p_relaxed);
        let n1 =
            perturb_pelvic_micro_normal(pos, base_n, PelvicMicroZone::AnalRosette, &p_contracted);
        rosette_0 = rosette_0.max(n0.dot(base_n).clamp(-1.0, 1.0).acos().to_degrees());
        rosette_1 = rosette_1.max(n1.dot(base_n).clamp(-1.0, 1.0).acos().to_degrees());
    }
    assert!(
        rosette_1 > rosette_0 + 5.0,
        "pf_tone=1.0 must deepen AnalRosette pleats ({rosette_0:.2} -> {rosette_1:.2} deg)"
    );

    // 4. Verify MatSynth PelvicMucosa & Body synthesis preserves roughness hierarchy and contrast.
    let swatch = SkinSwatch::from_linear_rgb([0.64, 0.45, 0.35]);
    let mucosa_tex = MatsynthSkinTextures::synthesize(MatsynthSkinSpec {
        size: 64,
        physical_size_m: 0.045,
        region: SkinChartRegion::PelvicMucosa,
        seed: 42,
        swatch,
    });
    let body_tex = MatsynthSkinTextures::synthesize(MatsynthSkinSpec {
        size: 64,
        physical_size_m: 0.08,
        region: SkinChartRegion::Body,
        seed: 42,
        swatch,
    });
    let r_span_muc = mucosa_tex.roughness.iter().copied().fold(0.0f32, f32::max)
        - mucosa_tex.roughness.iter().copied().fold(1.0f32, f32::min);
    let r_mean_muc = mucosa_tex.roughness.iter().sum::<f32>() / mucosa_tex.roughness.len() as f32;
    let r_mean_body = body_tex.roughness.iter().sum::<f32>() / body_tex.roughness.len() as f32;
    assert!(
        r_span_muc > 0.05 && r_mean_muc < r_mean_body - 0.15,
        "expected localized mucosa roughness contrast & lower mean than body: span={r_span_muc:.3} muc={r_mean_muc:.3} body={r_mean_body:.3}"
    );
}

#[test]
fn velvety_glans_non_plastic_and_aces_tonemap_rolloff() {
    let lights = PelvicLightRig::studio_for_camera(Vec3::X, Vec3::Y, Vec3::Z);
    let half_key = (lights.key_dir + Vec3::Z).normalize();

    let dry_drive = PelvicTissueDrive {
        moisture: 0.0,
        perfusion: 0.0,
        color_shift: 0.0,
        ..PelvicTissueDrive::default()
    };
    let dry_skin = grade_pelvic_chromophores(2, PelvicMicroZone::DrySkin, &dry_drive);
    let dry_glans = grade_pelvic_chromophores(2, PelvicMicroZone::GlansCorona, &dry_drive);

    assert_eq!(dry_glans.clearcoat_weight, 0.0, "dry glans clearcoat_weight must be 0.0");
    assert!(
        dry_glans.roughness >= 0.44 && dry_glans.roughness <= 0.52,
        "dry glans roughness must be velvety soft (~0.46-0.50), got {:.3}",
        dry_glans.roughness
    );
    assert!(
        (dry_glans.clearcoat_roughness - 0.18).abs() < 1e-4,
        "dry glans clearcoat_roughness expected ~0.18, got {:.3}",
        dry_glans.clearcoat_roughness
    );
    assert!(
        dry_glans.albedo_rgb[0] <= dry_skin.albedo_rgb[0]
            && dry_glans.albedo_rgb[1] >= dry_glans.albedo_rgb[2],
        "dry glans must avoid neon salmon/pink helmet color: glans={:?} dry={:?}",
        dry_glans.albedo_rgb,
        dry_skin.albedo_rgb
    );

    // Verify SSS radius calibration: [1.0, 0.20, 0.10] scaled to 6 mm glans / 15 mm shaft.
    for ch in 0..3 {
        assert!((dry_glans.sss_radius_m[ch] - GLANS_SSS_SCALE_M * PELVIC_SSS_RADIUS_RATIO[ch]).abs() < 1e-6);
        assert!((dry_skin.sss_radius_m[ch] - SHAFT_SSS_SCALE_M * PELVIC_SSS_RADIUS_RATIO[ch]).abs() < 1e-6);
    }

    let dry_glans_in = PelvicFragmentInput {
        normal: half_key,
        view_dir: Vec3::Z,
        albedo_rgb: dry_glans.albedo_rgb,
        roughness: dry_glans.roughness,
        moisture: dry_glans.moisture,
        cavity: 0.0,
        thickness_norm: dry_glans.thickness_norm,
        flush: dry_glans.flush,
    };
    let dry_br = shade_pelvic_fragment_detailed(&dry_glans_in, &lights, &dry_glans.to_burley_profile());
    assert_eq!(dry_br.spec_lobe2_rgb, [0.0, 0.0, 0.0]);

    // Moisture ramp 0.0 -> 1.0 ramps clearcoat smoothly up to 0.52 (never higher) and ACES stays < 0.96.
    let mut prev_cc = -1.0f32;
    let mut peak_aces = 0.0f32;
    for step in 0..=10 {
        let m = step as f32 / 10.0;
        let drive = PelvicTissueDrive {
            moisture: m,
            perfusion: 0.85,
            color_shift: 0.85,
            ..PelvicTissueDrive::default()
        };
        let mat = grade_pelvic_chromophores(2, PelvicMicroZone::GlansCorona, &drive);
        assert!(
            mat.clearcoat_weight >= prev_cc - 1e-6 && mat.clearcoat_weight <= MAX_CLEARCOAT_WEIGHT + 1e-6,
            "clearcoat_weight non-monotonic or above cap at m={m}: {}",
            mat.clearcoat_weight
        );
        prev_cc = mat.clearcoat_weight;

        let ggx = eval_dual_lobe_ggx(half_key, Vec3::Z, lights.key_dir, mat.roughness, mat.moisture);
        assert!(ggx.wet <= MAX_CLEARCOAT_WEIGHT + 1e-6);

        let br = shade_pelvic_fragment_detailed(
            &PelvicFragmentInput {
                normal: half_key,
                view_dir: Vec3::Z,
                albedo_rgb: mat.albedo_rgb,
                roughness: mat.roughness,
                moisture: mat.moisture,
                cavity: 0.0,
                thickness_norm: mat.thickness_norm,
                flush: mat.flush,
            },
            &lights,
            &mat.to_burley_profile(),
        );
        let mapped = aces_filmic_tonemap_rgb(br.rgb);
        for c in mapped {
            assert!(c.is_finite() && c >= 0.0 && c < 0.84, "ACES wet glans peak too bright/plastic at m={m}: {mapped:?}");
            peak_aces = peak_aces.max(c);
        }
        // Direct-view sanity check (normal aligned with view) must also stay velvety < 0.84.
        let direct_br = shade_pelvic_fragment_detailed(
            &PelvicFragmentInput {
                normal: Vec3::Z,
                view_dir: Vec3::Z,
                albedo_rgb: mat.albedo_rgb,
                roughness: mat.roughness,
                moisture: mat.moisture,
                cavity: 0.0,
                thickness_norm: mat.thickness_norm,
                flush: mat.flush,
            },
            &lights,
            &mat.to_burley_profile(),
        );
        let direct_aces = aces_filmic_tonemap_rgb(direct_br.rgb);
        assert!(
            rel_luminance(direct_aces) < 0.84 && direct_aces.iter().all(|&c| c < 0.86),
            "direct-view wet glans ACES luminance not velvety at m={m}: {direct_aces:?}"
        );
    }
    eprintln!(
        "[W1-C-GLANS] dry_rough={:.3} dry_cc={:.3} wet_cc_max={:.3} peak_aces_wet={:.4}",
        dry_glans.roughness, dry_glans.clearcoat_weight, prev_cc, peak_aces
    );
    assert!((prev_cc - MAX_CLEARCOAT_WEIGHT).abs() < 1e-5);
    assert!(MAX_CLEARCOAT_WEIGHT <= 0.22 + 1e-6 && peak_aces < 0.84);

    // ACES edge safety & exposure knob.
    let bad = aces_filmic_tonemap_rgb([f32::NAN, -2.0, f32::INFINITY]);
    assert_eq!(bad, [0.0, 0.0, 1.0]);
    let low_exp = aces_filmic_tonemap_exposed([1.5, 1.0, 0.5], 0.5);
    let hi_exp = aces_filmic_tonemap_exposed([1.5, 1.0, 0.5], 2.0);
    assert!(low_exp[0] < hi_exp[0] && hi_exp[0] < 0.98);
}

#[test]
fn barycentric_material_blending_and_shading_are_c0_continuous() {
    let drive = PelvicTissueDrive {
        moisture: 0.75,
        perfusion: 0.70,
        color_shift: 0.65,
        ..PelvicTissueDrive::default()
    };
    let burley = BurleyDiffusionProfile::from_chromophores(&BiophysicalChromophores::fitzpatrick(2));
    let lights = PelvicLightRig::studio_for_camera(Vec3::X, Vec3::Y, Vec3::Z);
    let mp = PelvicMicroNormalParams::default();

    for (z0, z1) in [
        (PelvicMicroZone::DrySkin, PelvicMicroZone::GlansCorona),
        (PelvicMicroZone::LabiaMajora, PelvicMicroZone::LabiaMinoraMucosa),
    ] {
        let m0 = grade_pelvic_chromophores(2, z0, &drive);
        let m1 = grade_pelvic_chromophores(2, z1, &drive);
        let mats = [m0, m1, m1];
        let normals = [Vec3::Z, vec3(0.08, 0.04, 1.0).normalize(), vec3(-0.04, 0.06, 1.0).normalize()];
        let cavities = [0.04, 0.22, 0.18];
        let zones = [z0, z1, z1];

        let steps = 64usize;
        let mut prev_mat = blend_pelvic_zonal_material(&mats, [1.0, 0.0, 0.0]);
        let mut prev_rgb = aces_filmic_tonemap_rgb(
            shade_pelvic_barycentric(
                &mats,
                &normals,
                &cavities,
                &zones,
                vec3(0.002, 0.004, 0.01),
                Vec3::Z,
                [1.0, 0.0, 0.0],
                &mp,
                &lights,
                &burley,
            )
            .rgb,
        );
        let mut max_mat_step = 0.0f32;
        let mut max_rgb_step = 0.0f32;
        for s in 1..=steps {
            let t = s as f32 / steps as f32;
            let bary = [1.0 - t, t, 0.0];
            let mat = blend_pelvic_zonal_material(&mats, bary);
            let rgb = aces_filmic_tonemap_rgb(
                shade_pelvic_barycentric(
                    &mats,
                    &normals,
                    &cavities,
                    &zones,
                    vec3(0.002, 0.004, 0.01),
                    Vec3::Z,
                    bary,
                    &mp,
                    &lights,
                    &burley,
                )
                .rgb,
            );
            max_mat_step = max_mat_step
                .max((mat.roughness - prev_mat.roughness).abs())
                .max((mat.moisture - prev_mat.moisture).abs())
                .max((mat.clearcoat_weight - prev_mat.clearcoat_weight).abs())
                .max((mat.albedo_rgb[0] - prev_mat.albedo_rgb[0]).abs());
            for ch in 0..3 {
                assert!(rgb[ch].is_finite());
                max_rgb_step = max_rgb_step.max((rgb[ch] - prev_rgb[ch]).abs());
            }
            prev_mat = mat;
            prev_rgb = rgb;
        }
        eprintln!(
            "[W1-C-BARY] {z0:?}->{z1:?}: max_mat_step={max_mat_step:.5} max_rgb_step={max_rgb_step:.5}"
        );
        assert!(max_mat_step < 0.02, "material jump across {z0:?}->{z1:?}: {max_mat_step:.5}");
        assert!(max_rgb_step < 0.025, "shading jump across {z0:?}->{z1:?}: {max_rgb_step:.5}");
    }
}

#[test]
fn anal_rosette_domain_warped_kills_12_spoke_periodicity() {
    let base_n = Vec3::Z;
    let params_peak = PelvicMicroNormalParams {
        dartos_tone: 0.25,
        pf_tone: 1.0,
        strength: 1.0,
        anatomy_center: Vec3::ZERO,
    };

    let dft_spoke_ratios = |vals: &[f32]| -> (f32, f32) {
        let n = vals.len();
        let mut p_total = 0.0f32;
        let mut p12 = 0.0f32;
        let mut p24 = 0.0f32;
        for k in 1..(n / 2) {
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for (idx, &v) in vals.iter().enumerate() {
                let ang = TAU * (k * idx) as f32 / n as f32;
                re += v * ang.cos();
                im -= v * ang.sin();
            }
            let p = re * re + im * im;
            p_total += p;
            if k == 12 {
                p12 = p;
            } else if k == 24 {
                p24 = p;
            }
        }
        (p12 / p_total.max(1e-8), (p12 + p24) / p_total.max(1e-8))
    };

    let n_ang = 256usize;
    let ref_spokes: Vec<f32> = (0..n_ang)
        .map(|i| {
            let th = TAU * i as f32 / n_ang as f32;
            ((12.0 * th).cos() + 0.38 * (24.0 * th + 0.7).cos()) / 1.38
        })
        .collect();
    let (ref_p12, ref_p12_24) = dft_spoke_ratios(&ref_spokes);

    let mut max_deg_all = 0.0f32;
    for &r in &[0.0055f32, 0.009, 0.012] {
        let mut circ_tilt = Vec::with_capacity(n_ang);
        for i in 0..n_ang {
            let th = TAU * i as f32 / n_ang as f32;
            let r_dir = vec3(th.cos(), th.sin(), 0.0);
            let t_dir = base_n.cross(r_dir);
            let n_p = perturb_pelvic_micro_normal(r_dir * r, base_n, PelvicMicroZone::AnalRosette, &params_peak);
            let deg = n_p.dot(base_n).clamp(-1.0, 1.0).acos().to_degrees();
            max_deg_all = max_deg_all.max(deg);
            circ_tilt.push(n_p.dot(t_dir));
        }
        let (p12, p12_24) = dft_spoke_ratios(&circ_tilt);
        eprintln!(
            "[W1-C-ROSETTE] r={r:.4}m: p12={p12:.4} (ref={ref_p12:.4}) p12+24={p12_24:.4} (ref={ref_p12_24:.4})"
        );
        assert!(
            p12 < ref_p12 * 0.12 && p12_24 < ref_p12_24 * 0.12,
            "12-spoke periodicity not sufficiently suppressed at r={r}: p12={p12:.4} vs ref={ref_p12:.4}"
        );
    }

    assert!(
        max_deg_all <= 9.0,
        "AnalRosette peak tilt must stay <= 9.0 deg, got {max_deg_all:.3} deg"
    );
    // Smooth attenuation toward center and outer halo.
    let inner = perturb_pelvic_micro_normal(vec3(0.0005, 0.0, 0.0), base_n, PelvicMicroZone::AnalRosette, &params_peak);
    let outer = perturb_pelvic_micro_normal(vec3(0.028, 0.0, 0.0), base_n, PelvicMicroZone::AnalRosette, &params_peak);
    assert!(inner.dot(base_n) > 0.99999 && outer.dot(base_n) > 0.99999);
}

#[test]
fn collar_host_normal_transfer_and_dorsal_vein_relief() {
    // 1. Collar host-normal transfer reduces 45 deg discontinuity to <= 4 deg (0 deg at w=1.0).
    let host_n = Vec3::Y;
    let src_45 = vec3(0.0, 1.0, 1.0).normalize();
    let mut normals = [src_45, src_45, src_45, -host_n];
    let hosts = [host_n; 4];
    let weights = [1.0f32, 0.94, 0.0, 0.5];
    blend_collar_host_normals(&mut normals, &hosts, &weights);

    let deg_seam = normals[0].dot(host_n).clamp(-1.0, 1.0).acos().to_degrees();
    let deg_ring = normals[1].dot(host_n).clamp(-1.0, 1.0).acos().to_degrees();
    let deg_far = normals[2].dot(host_n).clamp(-1.0, 1.0).acos().to_degrees();
    assert!(deg_seam < 0.01, "expected 0 deg at weight=1.0, got {deg_seam:.3}");
    assert!(deg_ring <= 4.0, "expected <= 4 deg at weight=0.94, got {deg_ring:.3}");
    assert!((deg_far - 45.0).abs() < 0.05, "weight=0.0 must preserve original normal");
    assert!(normals.iter().all(|n| n.is_finite() && (n.length() - 1.0).abs() < 1e-4));

    // 2. Hydrostatic dorsal-vein micro-normal bump driven by HydrostaticPressures::dorsal_vein_relief.
    let shaft_origin = Vec3::ZERO;
    let shaft_axis = Vec3::Z;
    let dorsal_up = Vec3::Y;
    let hp_peak = HydrostaticPressures::from_engorgement(1.0, 0.5, 0.25);

    let mut max_dorsal_deg = 0.0f32;
    let mut max_ventral_deg = 0.0f32;
    for i in 0..40 {
        let u = -0.006 + 0.012 * (i as f32 / 39.0);
        let p_d = vec3(u, 0.015, 0.055);
        let n_zero = perturb_dorsal_vein_normal(p_d, dorsal_up, shaft_origin, shaft_axis, dorsal_up, 0.0);
        assert!(n_zero.dot(dorsal_up) > 0.999999, "relief=0.0 must leave normal unchanged");

        let n_vein = perturb_dorsal_vein_normal(
            p_d,
            dorsal_up,
            shaft_origin,
            shaft_axis,
            dorsal_up,
            hp_peak.dorsal_vein_relief,
        );
        assert!(n_vein.is_finite() && (n_vein.length() - 1.0).abs() < 1e-4 && n_vein.dot(dorsal_up) > 0.5);
        max_dorsal_deg = max_dorsal_deg.max(n_vein.dot(dorsal_up).clamp(-1.0, 1.0).acos().to_degrees());

        let n_ventral = perturb_dorsal_vein_normal(
            vec3(u, -0.015, 0.055),
            -dorsal_up,
            shaft_origin,
            shaft_axis,
            dorsal_up,
            hp_peak.dorsal_vein_relief,
        );
        max_ventral_deg = max_ventral_deg.max(n_ventral.dot(-dorsal_up).clamp(-1.0, 1.0).acos().to_degrees());
    }
    eprintln!(
        "[W1-C-SEAM+VEIN] seam={deg_seam:.3}deg ring94={deg_ring:.3}deg vein_dorsal_max={max_dorsal_deg:.2}deg ventral={max_ventral_deg:.2}deg"
    );
    assert!(
        max_dorsal_deg > 4.0 && max_dorsal_deg <= 22.0,
        "expected subtle dorsal vein tilt in (4, 22] deg, got {max_dorsal_deg:.2}"
    );
    assert!(max_ventral_deg < 0.01, "ventral surface must remain free of dorsal vein bump");
}

#[test]
fn nyquist_band_limiting_suppresses_subpixel_moire_and_preserves_macro_folds() {
    let base_n = Vec3::Z;
    let params = PelvicMicroNormalParams {
        dartos_tone: 0.25,
        pf_tone: 0.5,
        strength: 1.0,
        anatomy_center: Vec3::ZERO,
    };

    let sample_variance = |zone: PelvicMicroZone, p: &PelvicMicroNormalParams, fw: f32| -> f32 {
        let mut sum = 0.0f32;
        let mut count = 0usize;
        for iy in 0..16 {
            for ix in 0..16 {
                let x = -0.02 + 0.04 * (ix as f32 / 15.0);
                let y = -0.02 + 0.04 * (iy as f32 / 15.0);
                let pos = vec3(x, y, 0.012);
                let n = perturb_pelvic_micro_normal_filtered(pos, base_n, zone, p, fw);
                assert!(n.is_finite() && (n.length() - 1.0).abs() < 1e-4 && n.dot(base_n) > 0.0);
                if fw == 0.0 {
                    let n_unfiltered = perturb_pelvic_micro_normal(pos, base_n, zone, p);
                    assert!(
                        (n - n_unfiltered).length() < 1e-6,
                        "unfiltered wrapper diverged from filtered(0.0) for {zone:?}"
                    );
                }
                let nd = n.dot(base_n).clamp(-1.0, 1.0);
                sum += (1.0 - nd * nd).max(0.0);
                count += 1;
            }
        }
        sum / count as f32
    };

    for zone in [
        PelvicMicroZone::DrySkin,
        PelvicMicroZone::MonsFollicle,
        PelvicMicroZone::LabiaMajora,
        PelvicMicroZone::LabiaMinoraMucosa,
        PelvicMicroZone::GlansCorona,
    ] {
        let v0 = sample_variance(zone, &params, 0.0);
        let v_06 = sample_variance(zone, &params, 0.0006);
        let v_12 = sample_variance(zone, &params, 0.0012);
        let v_24 = sample_variance(zone, &params, 0.0024);
        assert!(v0 > 1e-6, "{zone:?}: expected non-zero close-up micro-normal variance");
        let drop_pct = (1.0 - v_12 / v0) * 100.0;
        eprintln!(
            "[W2-NYQUIST] {zone:?}: v0={v0:.6} v0.6mm={v_06:.6} v1.2mm={v_12:.6} v2.4mm={v_24:.6} drop@1.2mm={drop_pct:.1}%"
        );
        assert!(
            drop_pct >= 85.0,
            "{zone:?}: expected >= 85% variance drop at filter_width_m=1.2mm, got {drop_pct:.2}%"
        );
        assert!(
            v_12 <= v_06 + 1e-7 && v_24 <= v_12 + 1e-7,
            "{zone:?}: Nyquist attenuation must decrease monotonically with filter_width_m"
        );
    }

    // Low-frequency scrotal rugae folds (lambda ~3.53 mm at dartos=0.25) stay intact at 1.2 mm
    // and fade smoothly to zero past Nyquist.
    let rv0 = sample_variance(PelvicMicroZone::ScrotalRugae, &params, 0.0);
    let rv_12 = sample_variance(PelvicMicroZone::ScrotalRugae, &params, 0.0012);
    let rv_24 = sample_variance(PelvicMicroZone::ScrotalRugae, &params, 0.0024);
    let rv_40 = sample_variance(PelvicMicroZone::ScrotalRugae, &params, 0.0040);
    eprintln!(
        "[W2-NYQUIST] ScrotalRugae(d=0.25): v0={rv0:.6} v1.2mm={rv_12:.6} v2.4mm={rv_24:.6} v4.0mm={rv_40:.6}"
    );
    assert!(
        rv_12 > rv0 * 0.50 && rv_24 < rv_12 && rv_40 < 1e-7,
        "macro rugae folds must remain visible at 1.2mm and fade cleanly to 0 by 4.0mm"
    );

    // Contracted rugae (dartos=1.0, lambda ~2.31 mm) attenuate significantly at 1.2 mm.
    let p_tight = PelvicMicroNormalParams {
        dartos_tone: 1.0,
        ..params
    };
    let tv0 = sample_variance(PelvicMicroZone::ScrotalRugae, &p_tight, 0.0);
    let tv_12 = sample_variance(PelvicMicroZone::ScrotalRugae, &p_tight, 0.0012);
    let tv_20 = sample_variance(PelvicMicroZone::ScrotalRugae, &p_tight, 0.0020);
    assert!(tv_12 < tv0 * 0.45 && tv_20 < 1e-7);

    // PerinealRaphe grain clears out while smooth macro seam ridge remains intact at 1.2 mm.
    let seam_pos = vec3(0.0025, 0.003, 0.0);
    let seam_n = perturb_pelvic_micro_normal_filtered(
        seam_pos,
        base_n,
        PelvicMicroZone::PerinealRaphe,
        &params,
        0.0012,
    );
    assert!(seam_n.dot(base_n) < 0.99999, "macro perineal raphe ridge must persist at 1.2mm");
}

#[test]
fn grazing_angle_silhouette_and_terminator_have_zero_salmon_jump() {
    let drive = PelvicTissueDrive {
        perfusion: 0.75,
        engorgement: 0.75,
        moisture: 0.55,
        color_shift: 0.75,
        ..PelvicTissueDrive::default()
    };
    let lights = PelvicLightRig::studio_for_camera(Vec3::X, Vec3::Y, Vec3::Z);
    let view_dir = Vec3::Z;

    // 1. Sweep `n · v` smoothly across `[-0.15, +0.15]` along a grazing silhouette edge
    //    facing away from the key light (inner thigh / groin fold / shaft silhouette).
    //    Old `if n.dot(v) < 0.0 { n = -n; }` flips `n · l` from negative to bright positive,
    //    producing a razor-sharp salmon-orange stripe (`max_step >> 0.035`).
    let steps = 120usize;
    let mut worst_lum_step = 0.0f32;
    let mut worst_chroma_step = 0.0f32;

    for zone in [
        PelvicMicroZone::DrySkin,
        PelvicMicroZone::ScrotalRugae,
        PelvicMicroZone::GlansCorona,
    ] {
        let mat = grade_pelvic_chromophores(2, zone, &drive);
        let burley = mat.to_burley_profile();
        // Silhouette tangent direction pointing away from `lights.key_dir` in XY.
        let away_xy = vec3(-lights.key_dir.x, -lights.key_dir.y, 0.0).normalize();

        let mut prev_mapped: Option<[f32; 3]> = None;
        for s in 0..=steps {
            let ndv = -0.15 + 0.30 * (s as f32 / steps as f32);
            let sin_t = (1.0 - ndv * ndv).max(0.0).sqrt();
            let n = (away_xy * sin_t + view_dir * ndv).normalize();
            let br = shade_pelvic_fragment_detailed(
                &PelvicFragmentInput {
                    normal: n,
                    view_dir,
                    albedo_rgb: mat.albedo_rgb,
                    roughness: mat.roughness,
                    moisture: mat.moisture,
                    cavity: 0.08,
                    thickness_norm: mat.thickness_norm,
                    flush: mat.flush,
                },
                &lights,
                &burley,
            );
            let mapped = aces_filmic_tonemap_rgb(br.rgb);
            assert!(mapped.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
            if let Some(prev) = prev_mapped {
                let d_lum = (rel_luminance(mapped) - rel_luminance(prev)).abs();
                let d_ch = (mapped[0] - prev[0])
                    .abs()
                    .max((mapped[1] - prev[1]).abs())
                    .max((mapped[2] - prev[2]).abs());
                worst_lum_step = worst_lum_step.max(d_lum);
                worst_chroma_step = worst_chroma_step.max(d_ch);
            }
            prev_mapped = Some(mapped);
        }
    }

    // 2. Also sweep `n · l_key` smoothly across `[-0.15, +0.15]` at the light terminator
    //    while `n · v > 0.25` to verify zero discontinuous `k_diffuse` / SSS wrap jump.
    let key_l = lights.key_dir.normalize();
    let ortho_l = (view_dir - key_l * view_dir.dot(key_l)).normalize();
    let mut worst_term_step = 0.0f32;
    for zone in [PelvicMicroZone::DrySkin, PelvicMicroZone::GlansCorona] {
        let mat = grade_pelvic_chromophores(2, zone, &drive);
        let burley = mat.to_burley_profile();
        let mut prev_mapped: Option<[f32; 3]> = None;
        for s in 0..=steps {
            let ndl = -0.15 + 0.30 * (s as f32 / steps as f32);
            let sin_t = (1.0 - ndl * ndl).max(0.0).sqrt();
            let n = (ortho_l * sin_t + key_l * ndl).normalize();
            let br = shade_pelvic_fragment_detailed(
                &PelvicFragmentInput {
                    normal: n,
                    view_dir,
                    albedo_rgb: mat.albedo_rgb,
                    roughness: mat.roughness,
                    moisture: mat.moisture,
                    cavity: 0.04,
                    thickness_norm: mat.thickness_norm,
                    flush: mat.flush,
                },
                &lights,
                &burley,
            );
            let mapped = aces_filmic_tonemap_rgb(br.rgb);
            if let Some(prev) = prev_mapped {
                let d_ch = (mapped[0] - prev[0])
                    .abs()
                    .max((mapped[1] - prev[1]).abs())
                    .max((mapped[2] - prev[2]).abs());
                worst_term_step = worst_term_step.max(d_ch);
            }
            prev_mapped = Some(mapped);
        }
    }

    eprintln!(
        "[S1-GRAZING] silhouette max_lum_step={worst_lum_step:.5} max_ch_step={worst_chroma_step:.5} | terminator max_ch_step={worst_term_step:.5}"
    );
    assert!(
        worst_lum_step < 0.035 && worst_chroma_step < 0.035,
        "grazing silhouette luminance/chromaticity jump detected: lum={worst_lum_step:.5} ch={worst_chroma_step:.5}"
    );
    assert!(
        worst_term_step < 0.035,
        "light terminator subsurface jump detected: term_ch={worst_term_step:.5}"
    );

    // 3. Verify pixel-scale back-facing silhouette (`ndv = -0.10`) never flips 180 deg into
    //    bright direct key illumination compared to adjacent front-facing grazing (`ndv = +0.10`).
    let mat_skin = grade_pelvic_chromophores(2, PelvicMicroZone::DrySkin, &drive);
    let burley_skin = mat_skin.to_burley_profile();
    let away_xy = vec3(-lights.key_dir.x, -lights.key_dir.y, 0.0).normalize();
    let n_front = (away_xy * (1.0f32 - 0.01).sqrt() + view_dir * 0.10).normalize();
    let n_back = (away_xy * (1.0f32 - 0.01).sqrt() - view_dir * 0.10).normalize();
    let rgb_front = aces_filmic_tonemap_rgb(
        shade_pelvic_fragment(
            &PelvicFragmentInput {
                normal: n_front,
                view_dir,
                albedo_rgb: mat_skin.albedo_rgb,
                roughness: mat_skin.roughness,
                moisture: mat_skin.moisture,
                cavity: 0.04,
                thickness_norm: mat_skin.thickness_norm,
                flush: mat_skin.flush,
            },
            &lights,
            &burley_skin,
        ),
    );
    let rgb_back = aces_filmic_tonemap_rgb(
        shade_pelvic_fragment(
            &PelvicFragmentInput {
                normal: n_back,
                view_dir,
                albedo_rgb: mat_skin.albedo_rgb,
                roughness: mat_skin.roughness,
                moisture: mat_skin.moisture,
                cavity: 0.04,
                thickness_norm: mat_skin.thickness_norm,
                flush: mat_skin.flush,
            },
            &lights,
            &burley_skin,
        ),
    );
    let lum_front = rel_luminance(rgb_front);
    let lum_back = rel_luminance(rgb_back);
    assert!(
        (lum_back - lum_front).abs() < 0.06 && lum_back <= lum_front + 0.02,
        "back-facing grazing silhouette flipped bright: front={lum_front:.4} back={lum_back:.4}"
    );
}

#[test]
fn matsynth_pelvic_atlas_deterministic_nyquist_filtered_and_energy_safe() {
    let atlas_a = MatsynthPelvicAtlas::default();
    let atlas_b = MatsynthPelvicAtlas::default();
    assert_eq!(atlas_a.body.size, DEFAULT_MATSYNTH_PELVIC_ATLAS_SIZE);
    assert_eq!(atlas_a.mucosa.size, DEFAULT_MATSYNTH_PELVIC_ATLAS_SIZE);

    let custom = MatsynthPelvicAtlas::new(64, 0x1234_5678);
    assert_eq!(custom.body.size, 64);
    assert_eq!(custom.mucosa.size, 64);

    // Non-power-of-two requests round up to the next power of two for bitmask wrapping.
    let rounded = MatsynthPelvicAtlas::new(100, 0x1234_5678);
    assert_eq!(rounded.body.size, 128);
    assert_eq!(rounded.mucosa.size, 128);

    // Verify C0 continuity across the 0.08 triplanar 1-axis / 2-axis / 3-axis deadzone.
    let probe_pos = vec3(0.017, -0.023, 0.031);
    let mut prev_s = atlas_a.sample_pelvic_matsynth_modulation(
        probe_pos,
        vec3(0.0, 0.0, 1.0),
        PelvicMicroZone::DrySkin,
        0.0,
    );
    let mut max_triplanar_step = 0.0f32;
    for k in 1..=90 {
        let ang = (k as f32 / 90.0) * FRAC_PI_2;
        let n = vec3(ang.sin() * 0.707, ang.sin() * 0.707, ang.cos()).normalize();
        let s = atlas_a.sample_pelvic_matsynth_modulation(
            probe_pos,
            n,
            PelvicMicroZone::DrySkin,
            0.0,
        );
        max_triplanar_step = max_triplanar_step
            .max((s.albedo_mul[0] - prev_s.albedo_mul[0]).abs())
            .max((s.rough_delta - prev_s.rough_delta).abs())
            .max((s.normal_tangent_xy[0] - prev_s.normal_tangent_xy[0]).abs())
            .max((s.ao_mul - prev_s.ao_mul).abs());
        prev_s = s;
    }
    assert!(
        max_triplanar_step < 0.015,
        "triplanar axis-drop transition jump too large: {max_triplanar_step:.5}"
    );

    let lights = PelvicLightRig::studio_for_camera(Vec3::X, Vec3::Y, Vec3::Z);
    let half_key = (lights.key_dir + Vec3::Z).normalize();
    let peak_drive = PelvicTissueDrive {
        perfusion: 0.85,
        engorgement: 0.85,
        moisture: 1.0,
        color_shift: 0.85,
        ..PelvicTissueDrive::default()
    };

    for zone in [
        PelvicMicroZone::DrySkin,
        PelvicMicroZone::ScrotalRugae,
        PelvicMicroZone::LabiaMinoraMucosa,
        PelvicMicroZone::GlansCorona,
    ] {
        let mut alb_r_min = f32::INFINITY;
        let mut alb_r_max = f32::NEG_INFINITY;
        let mut rough_min = f32::INFINITY;
        let mut rough_max = f32::NEG_INFINITY;
        let mut dev_close = 0.0f32;
        let mut dev_mid = 0.0f32;
        let mut dev_far = 0.0f32;
        let mut count = 0usize;

        let mat = grade_pelvic_chromophores(2, zone, &peak_drive);
        let burley = mat.to_burley_profile();

        for iy in 0..12 {
            for ix in 0..12 {
                let pos = vec3(
                    -0.03 + 0.06 * (ix as f32 / 11.0),
                    -0.03 + 0.06 * (iy as f32 / 11.0),
                    0.015 + 0.02 * ((ix + iy) as f32 / 22.0),
                );
                let n = vec3(
                    (ix as f32 - 5.5) * 0.08,
                    (iy as f32 - 5.5) * 0.08,
                    1.0,
                )
                .normalize();

                let s_a = atlas_a.sample_pelvic_matsynth_modulation(pos, n, zone, 0.0);
                let s_b = atlas_b.sample_pelvic_matsynth_modulation(pos, n, zone, 0.0);
                assert_eq!(s_a, s_b, "{zone:?}: atlas sampling must be bit-deterministic");

                let s_mid = atlas_a.sample_pelvic_matsynth_modulation(pos, n, zone, 0.0022);
                let s_far = atlas_a.sample_pelvic_matsynth_modulation(pos, n, zone, 0.030);

                // Strictly finite, bounded, subtle realistic micro-variation (no blown highlights or dark mud).
                for ch in 0..3 {
                    assert!(s_a.albedo_mul[ch].is_finite());
                    assert!(
                        (0.88..=1.12).contains(&s_a.albedo_mul[ch]),
                        "{zone:?}: albedo_mul out of subtle range: {:?}",
                        s_a.albedo_mul
                    );
                }
                assert!(s_a.rough_delta.is_finite() && (-0.06..=0.06).contains(&s_a.rough_delta));
                assert!(
                    s_a.normal_tangent_xy[0].is_finite()
                        && s_a.normal_tangent_xy[1].is_finite()
                        && (s_a.normal_tangent_xy[0].hypot(s_a.normal_tangent_xy[1]) <= 0.141)
                );
                assert!(s_a.ao_mul.is_finite() && (0.90..=1.0).contains(&s_a.ao_mul));

                alb_r_min = alb_r_min.min(s_a.albedo_mul[0]);
                alb_r_max = alb_r_max.max(s_a.albedo_mul[0]);
                rough_min = rough_min.min(s_a.rough_delta);
                rough_max = rough_max.max(s_a.rough_delta);

                let deviation = |s: MatsynthPelvicSample| {
                    (s.albedo_mul[0] - 1.0).abs()
                        + s.rough_delta.abs()
                        + s.normal_tangent_xy[0].abs()
                        + s.normal_tangent_xy[1].abs()
                        + (1.0 - s.ao_mul)
                };
                dev_close += deviation(s_a);
                dev_mid += deviation(s_mid);
                dev_far += deviation(s_far);
                count += 1;

                // Applying modulation to wet GlansCorona preserves velvety non-plastic ACES ceiling (< 0.84).
                if zone == PelvicMicroZone::GlansCorona {
                    let base_in = PelvicFragmentInput {
                        normal: half_key,
                        view_dir: Vec3::Z,
                        albedo_rgb: mat.albedo_rgb,
                        roughness: mat.roughness,
                        moisture: mat.moisture,
                        cavity: 0.0,
                        thickness_norm: mat.thickness_norm,
                        flush: mat.flush,
                    };
                    let mod_in = s_a.apply_to_fragment(&base_in);
                    let mapped = aces_filmic_tonemap_rgb(shade_pelvic_fragment(&mod_in, &lights, &burley));
                    assert!(
                        mapped.iter().all(|&c| c.is_finite() && c < 0.84),
                        "MatSynth-modulated wet glans blew out ACES velvety cap: {mapped:?}"
                    );
                }
            }
        }

        let d_close = dev_close / count as f32;
        let d_mid = dev_mid / count as f32;
        let d_far = dev_far / count as f32;
        eprintln!(
            "[S1-MATSYNTH] {zone:?}: alb_r=[{alb_r_min:.3}, {alb_r_max:.3}] rough_d=[{rough_min:.4}, {rough_max:.4}] dev_close={d_close:.4} dev_mid={d_mid:.4} dev_far={d_far:.5}"
        );
        assert!(
            alb_r_max - alb_r_min > 0.008 && rough_max - rough_min > 0.004,
            "{zone:?}: expected subtle non-flat micro-variation"
        );
        assert!(
            d_close > d_mid && d_mid > d_far && d_far < 1e-4,
            "{zone:?}: expected monotonic Nyquist attenuation toward neutral: close={d_close:.4} mid={d_mid:.4} far={d_far:.5}"
        );
    }

    // NaN / Inf safety check.
    let bad = atlas_a.sample_pelvic_matsynth_modulation(
        vec3(f32::NAN, f32::INFINITY, 0.0),
        vec3(f32::NAN, 0.0, f32::NEG_INFINITY),
        PelvicMicroZone::DrySkin,
        f32::NAN,
    );
    assert_eq!(bad, MatsynthPelvicSample::NEUTRAL);
}

#[test]
fn matsynth_pelvic_atlas_triplanar_perf_under_35ns() {
    let atlas = MatsynthPelvicAtlas::default();
    let zones = [
        PelvicMicroZone::DrySkin,
        PelvicMicroZone::LabiaMajora,
        PelvicMicroZone::LabiaMinoraMucosa,
        PelvicMicroZone::GlansCorona,
        PelvicMicroZone::ScrotalRugae,
        PelvicMicroZone::PerinealRaphe,
        PelvicMicroZone::AnalRosette,
        PelvicMicroZone::MonsFollicle,
    ];
    let filter_widths = [0.0f32, 0.0003, 0.0008, 0.0018];

    // Pre-generate 1,024 varied world positions and unit normals (1-axis, 2-axis, and 3-axis blends).
    const LUT_N: usize = 1024;
    let mut positions = Vec::with_capacity(LUT_N);
    let mut normals = Vec::with_capacity(LUT_N);
    for i in 0..LUT_N {
        let fi = i as f32;
        let theta = fi * 0.618_034 * TAU;
        let phi = ((i % 64) as f32 / 63.0 - 0.5) * PI;
        let cp = phi.cos();
        normals.push(vec3(cp * theta.cos(), phi.sin(), cp * theta.sin()).normalize());
        positions.push(vec3(
            -0.08 + 0.16 * ((i * 37) % 997) as f32 / 997.0,
            -0.12 + 0.24 * ((i * 53) % 991) as f32 / 991.0,
            -0.06 + 0.18 * ((i * 71) % 983) as f32 / 983.0,
        ));
    }

    let samples_per_burst = if cfg!(debug_assertions) { 2_000 } else { 100_000 };
    let bursts = if cfg!(debug_assertions) { 1 } else { 5 };

    // Warmup cache & branch predictors.
    let mut warm_acc = 0.0f32;
    for i in 0..4096 {
        let idx = i & (LUT_N - 1);
        let s = atlas.sample_pelvic_matsynth_modulation(
            positions[idx],
            normals[idx],
            zones[i & 7],
            filter_widths[i & 3],
        );
        warm_acc += s.albedo_mul[0] + s.rough_delta + s.normal_tangent_xy[0] + s.ao_mul;
    }
    black_box(warm_acc);

    let mut burst_ns_per_sample = Vec::with_capacity(bursts);
    for _ in 0..bursts {
        let mut acc = 0.0f32;
        let t0 = Instant::now();
        for i in 0..samples_per_burst {
            let idx = i & (LUT_N - 1);
            let s = atlas.sample_pelvic_matsynth_modulation(
                black_box(positions[idx]),
                black_box(normals[idx]),
                zones[i & 7],
                filter_widths[i & 3],
            );
            acc += s.albedo_mul[0] + s.rough_delta + s.normal_tangent_xy[0] + s.ao_mul;
        }
        let elapsed_ns = t0.elapsed().as_nanos() as f64;
        black_box(acc);
        burst_ns_per_sample.push(elapsed_ns / samples_per_burst as f64);
    }
    burst_ns_per_sample.sort_by(f64::total_cmp);
    let p50_ns = burst_ns_per_sample[burst_ns_per_sample.len() / 2];
    let min_ns = burst_ns_per_sample[0];
    eprintln!(
        "[G7-MATSYNTH] triplanar ({samples_per_burst}x{bursts} samples, mixed zones & angles): min={min_ns:.2} ns/sample p50={p50_ns:.2} ns/sample"
    );

    #[cfg(not(debug_assertions))]
    assert!(
        p50_ns < 35.0,
        "MatsynthPelvicAtlas triplanar p50 {p50_ns:.2} ns/sample exceeded 35.0 ns budget"
    );
}
