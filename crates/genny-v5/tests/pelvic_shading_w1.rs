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
use genny_v5::pelvic_shading::{
    CavityAoGraph, MAX_CAVITY_AO, PelvicFragmentInput, PelvicLightRig, PelvicMicroNormalParams,
    PelvicMicroZone, classify_pelvic_micro_zone, compute_cavity_ao, eval_dual_lobe_ggx,
    grade_pelvic_chromophores, modulate_cavity_live_into, multi_bounce_crease_ao_rgb,
    perturb_pelvic_micro_normal, shade_pelvic_fragment, shade_pelvic_fragment_detailed,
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
        assert!(
            best_ms < 25.0,
            "{label}: compute_cavity_ao took {best_ms:.2} ms, exceeding 25 ms budget"
        );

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
        wet_clearcoat > 0.30 && wet_total_spec > dry_mirror_spec * 8.0,
        "wet mucosa must exhibit crisp clearcoat highlight, got wet={wet_clearcoat:.4} vs dry={dry_mirror_spec:.4}"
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
        max_deg_contracted > max_deg_relaxed + 6.0 && rms_contracted > rms_relaxed + 3.0,
        "dartos_tone=1.0 must strongly deepen rugae deflection ({max_deg_relaxed:.2} -> {max_deg_contracted:.2} deg)"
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
