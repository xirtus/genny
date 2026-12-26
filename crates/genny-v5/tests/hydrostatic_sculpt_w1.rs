// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use bevy_math::{Vec3, vec3};
use foreplay_physiology::plugin::PelvicTissueDrive;
use genny_v5::anatomy_contracts::HydrostaticPressures;
use genny_v5::hydrostatic_tissue::{
    HydrostaticCrossSection, HydrostaticTube, MAX_DORSAL_VEIN_RELIEF_M,
    apply_hydrostatic_shaft_profile,
};
use genny_v5::pelvis_qa::{evaluate_pelvis_qa, standard_pelvis_stress_poses};
use genny_v5::{
    Archetype, BaseCage, BuildOptions, FastSubdStencil, GennyV5Basis, GrownHuman, HumanBone,
    PelvicAnatomyParams, SkinChartRegion, measure_crotch_y, measure_height,
};

fn drive_for(eng: f32, pf: f32) -> PelvicTissueDrive {
    PelvicTissueDrive {
        engorgement: eng,
        perfusion: eng * 0.92,
        moisture: eng * 0.85,
        color_shift: eng * 0.90,
        pelvic_floor_tone: pf,
        compliance_scale: 1.0 + 0.35 * eng,
        ..PelvicTissueDrive::default()
    }
}

/// Helper: computes the pelvis-weighted shaft vertex ring clusters by exact
/// shaft UV band `v_ri = 0.46 + 0.055 * ((ri + 1) / 13.0)`.
fn extract_shaft_ring_widths_and_radii(
    h: &GrownHuman,
    crotch_y: f32,
    sc: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<Vec3>) {
    let mut widths = Vec::with_capacity(12);
    let mut mean_radii = Vec::with_capacity(12);
    let mut p85_radii = Vec::with_capacity(12);
    let mut centers = Vec::with_capacity(12);

    for ri in 0..12 {
        let target_v = 0.46 + 0.055 * ((ri as f32 + 1.0) / 13.0);
        let mut pts: Vec<Vec3> = h
            .positions
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| {
                let uv = h.uvs[i];
                let pel = h.bones[i][0] == HumanBone::Pelvis as u8 && h.weights[i][0] > 0.70;
                // Exclude any non-shaft body vertices sharing UV band (e.g. pubis/gluteal skin):
                // shaft rings sit cleanly anterior to `z = 0.045 * sc` and within `40 mm` of midline.
                if pel
                    && p.x.abs() < 0.040 * sc
                    && p.y > crotch_y - 0.16 * sc
                    && p.y < crotch_y + 0.30 * sc
                    && p.z > 0.040 * sc
                    && uv[0] >= 0.50
                    && (uv[1] - target_v).abs() < 0.0014
                {
                    Some(p)
                } else {
                    None
                }
            })
            .collect();
        // Exclude stray torso/skin vertices sharing shaft UV bands (`ri >= 1`).
        if let Some(&prev_c) = centers.last() {
            pts.retain(|p| p.distance(prev_c) < 0.048 * sc);
        }
        assert!(
            pts.len() >= 12,
            "ring {ri} (target_v={target_v:.4}) matched only {} verts",
            pts.len()
        );
        let c = pts.iter().copied().sum::<Vec3>() / pts.len() as f32;
        let min_x = pts.iter().map(|p| p.x).fold(f32::INFINITY, f32::min);
        let max_x = pts.iter().map(|p| p.x).fold(f32::NEG_INFINITY, f32::max);
        let mut rads: Vec<f32> = pts.iter().map(|p| (*p - c).length()).collect();
        rads.sort_by(f32::total_cmp);
        let mean_r = rads.iter().sum::<f32>() / rads.len() as f32;
        let p85_r = rads[((rads.len() * 85) / 100).min(rads.len() - 1)];

        widths.push(max_x - min_x);
        mean_radii.push(mean_r);
        p85_radii.push(p85_r);
        centers.push(c);
    }

    (widths, mean_radii, p85_radii, centers)
}

/// Extracts scrotal ring vertex positions via exact scrotal UV band
/// `v_ri = 0.525 + 0.036 * ((ri + 1) / 7.0)` restricted strictly below crotch.
fn extract_scrotum_ring(h: &GrownHuman, ri: usize, crotch_y: f32, sc: f32) -> Vec<Vec3> {
    let target_v = 0.525 + 0.036 * ((ri as f32 + 1.0) / 7.0);
    let mut pts: Vec<Vec3> = h
        .positions
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| {
            let uv = h.uvs[i];
            let pel = h.bones[i][0] == HumanBone::Pelvis as u8 && h.weights[i][0] > 0.70;
            let not_mucosa = h.skin_masks[i].chart != SkinChartRegion::PelvicMucosa;
            if pel
                && not_mucosa
                && p.x.abs() < 0.045 * sc
                && p.y < crotch_y + 0.068 * sc
                && p.y > crotch_y - 0.12 * sc
                && p.z > -0.025 * sc
                && p.z < 0.105 * sc
                && uv[0] >= 0.50
                && (uv[1] - target_v).abs() < 0.0014
            {
                Some(p)
            } else {
                None
            }
        })
        .collect();
    // Filter out any stray perineal/gluteal vertices outside the scrotal ring cluster.
    if pts.len() > 32 {
        // Compute tight median in Z and keep the anterior scrotal ring (up to 32 closest).
        let mut ys: Vec<f32> = pts.iter().map(|p| p.y).collect();
        ys.sort_by(f32::total_cmp);
        let y_med = ys[ys.len() / 2];
        let mut zs: Vec<f32> = pts.iter().map(|p| p.z).collect();
        zs.sort_by(f32::total_cmp);
        let z_med = zs[(zs.len() * 65) / 100];
        let center = vec3(0.0, y_med, z_med);
        pts.sort_by(|a, b| a.distance_squared(center).total_cmp(&b.distance_squared(center)));
        pts.truncate(32);
    }
    pts
}

#[test]
fn m1_hydrostatic_bishop_tube_preserves_area_aspect_and_volume_across_90deg_bend() {
    let angles_deg = [0.0f32, 22.5, 45.0, 67.5, 90.0];
    let eng_states = [0.0f32, 0.35, 1.0];

    let mut worst_wx_lo = f32::INFINITY;
    let mut worst_wx_hi = f32::NEG_INFINITY;
    let mut worst_a_lo = f32::INFINITY;
    let mut worst_a_hi = f32::NEG_INFINITY;
    let mut worst_vol_err = 0.0f32;

    for &eng in &eng_states {
        let pressures = HydrostaticPressures::from_engorgement(eng, 0.0, 0.25);
        for &deg in &angles_deg {
            let tube = HydrostaticTube::from_bend_angle(
                deg.to_radians(),
                0.130 + 0.055 * eng,
                0.0168 + 0.0040 * eng,
                16,
                pressures,
            );
            let (wx_lo, wx_hi) = tube.wx_hz_bounds();
            let (a_lo, a_hi) = tube.area_ratio_bounds();
            let vol_err = tube.volume_error_pct();

            worst_wx_lo = worst_wx_lo.min(wx_lo);
            worst_wx_hi = worst_wx_hi.max(wx_hi);
            worst_a_lo = worst_a_lo.min(a_lo);
            worst_a_hi = worst_a_hi.max(a_hi);
            worst_vol_err = worst_vol_err.max(vol_err);

            assert!(
                wx_lo >= 1.03 && wx_hi <= 1.18,
                "eng={eng} bend={deg}deg: Wx/Hz bounds [{wx_lo:.4}, {wx_hi:.4}] out of [1.03, 1.18]"
            );
            assert!(
                a_lo >= 0.96 && a_hi <= 1.05,
                "eng={eng} bend={deg}deg: A/A_rest bounds [{a_lo:.4}, {a_hi:.4}] out of [0.96, 1.05]"
            );
            assert!(
                vol_err <= 1.5,
                "eng={eng} bend={deg}deg: volume error {vol_err:.4}% > 1.5%"
            );
        }
    }

    // Flexural pressure stiffening: higher cavernosal pressure reduces gravity bend angle.
    let p_rest = HydrostaticPressures::from_engorgement(0.0, 0.0, 0.0);
    let p_mid = HydrostaticPressures::from_engorgement(0.35, 0.0, 0.0);
    let p_peak = HydrostaticPressures::from_engorgement(1.0, 0.0, 0.0);
    let b_rest = HydrostaticTube::pressure_stiffened_bend_angle(0.95, &p_rest);
    let b_mid = HydrostaticTube::pressure_stiffened_bend_angle(0.95, &p_mid);
    let b_peak = HydrostaticTube::pressure_stiffened_bend_angle(0.95, &p_peak);
    assert!(
        b_rest > b_mid && b_mid > b_peak && b_peak > 0.0,
        "expected pressure-stiffened bend angles rest({b_rest:.3}) > mid({b_mid:.3}) > peak({b_peak:.3})"
    );

    // Sinusoidal superficial dorsal vein stays within [0, 0.85 mm], zero at root/tip.
    let sec = HydrostaticCrossSection::build(
        0.42,
        Vec3::ZERO,
        Vec3::Z,
        Vec3::X,
        Vec3::Y,
        0.019,
        0.019,
        0.0,
        1.0,
        &p_peak,
        1.0,
        16,
    );
    let mut max_vein_m = 0.0f32;
    for i in 0..64 {
        let phi = (i as f32 / 64.0) * core::f32::consts::TAU;
        let v = sec.dorsal_vein_relief_m(phi, 0.42, &p_peak);
        assert!(v >= 0.0 && v <= MAX_DORSAL_VEIN_RELIEF_M + 1e-7);
        max_vein_m = max_vein_m.max(v);
    }
    assert!(
        max_vein_m > 0.00025 && max_vein_m <= 0.000851,
        "expected measurable peak dorsal vein relief in (0.25..0.85 mm), got {:.4} mm",
        max_vein_m * 1000.0
    );
    assert_eq!(sec.dorsal_vein_relief_m(core::f32::consts::FRAC_PI_2, 0.02, &p_peak), 0.0);
    assert_eq!(sec.dorsal_vein_relief_m(core::f32::consts::FRAC_PI_2, 0.90, &p_peak), 0.0);

    // Ring profile writer is finite and matches section coordinates.
    let phis: Vec<f32> = (0..16)
        .map(|i| -0.75 * core::f32::consts::PI + i as f32 * (core::f32::consts::TAU / 16.0))
        .collect();
    let mut ring = vec![Vec3::ZERO; 16];
    apply_hydrostatic_shaft_profile(&sec, &p_peak, &phis, 1.0, 0.0, |_| 1.0, &mut ring);
    assert!(ring.iter().all(|p| p.is_finite()));

    eprintln!(
        "[M1-HYDROSTATIC] Wx/Hz=[{worst_wx_lo:.4}, {worst_wx_hi:.4}] A/A0=[{worst_a_lo:.4}, {worst_a_hi:.4}] vol_err_max={worst_vol_err:.4}% vein_max={:.3}mm bend=[{:.1}, {:.1}, {:.1}]deg",
        max_vein_m * 1000.0,
        b_rest.to_degrees(),
        b_mid.to_degrees(),
        b_peak.to_degrees()
    );
}

#[test]
fn m2_male_kintsugi_base_flare_scrotum_convexity_and_smooth_corona() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();

    let d_rest = drive_for(0.0, 0.0);
    let d_mid = drive_for(0.35, 0.0);
    let d_peak = drive_for(1.0, 0.10);

    for arch in [Archetype::MuscularMale, Archetype::LeanMale] {
        let h_rest = basis.build_archetype(cage, arch, true, &d_rest, &opts);
        let h_mid = basis.build_archetype(cage, arch, true, &d_mid, &opts);
        let h_peak = basis.build_archetype(cage, arch, true, &d_peak, &opts);

        for (label, h) in [("Rest", &h_rest), ("Mid", &h_mid), ("Peak", &h_peak)] {
            let st = h.topology_stats();
            assert_eq!(st.boundary_edges, 0, "{arch:?} {label}: boundary_edges != 0");
            assert_eq!(st.non_manifold_edges, 0, "{arch:?} {label}: non_manifold_edges != 0");
        }

        let hm = measure_height(&h_peak.rest_positions).unwrap_or(1.72);
        let sc = hm / 1.72;
        let cy = measure_crotch_y(&h_peak.rest_positions, hm).unwrap_or(0.49 * hm);

        // G2: Proximal crural/pubic base flare (`ri=0` width / `ri=3` mid-shaft width >= 1.18).
        let (rest_w, _rest_r, _rest_p85, rest_c) = extract_shaft_ring_widths_and_radii(&h_rest, cy, sc);
        let (_mid_w, _mid_r, _mid_p85, mid_c) = extract_shaft_ring_widths_and_radii(&h_mid, cy, sc);
        let (peak_w, peak_r, peak_p85, peak_c) = extract_shaft_ring_widths_and_radii(&h_peak, cy, sc);

        let base_flare_rest = rest_w[0] / rest_w[3];
        let base_flare_peak = peak_w[0] / peak_w[3];
        assert!(
            base_flare_rest >= 1.18,
            "{arch:?} Rest base flare ratio too narrow: {base_flare_rest:.3} (w0={:.1}mm, w3={:.1}mm)",
            rest_w[0] * 1000.0,
            rest_w[3] * 1000.0
        );
        assert!(
            base_flare_peak >= 1.18,
            "{arch:?} Peak base flare ratio too narrow: {base_flare_peak:.3} (w0={:.1}mm, w3={:.1}mm)",
            peak_w[0] * 1000.0,
            peak_w[3] * 1000.0
        );

        // G2: Smooth elevation progression Rest -> Mid -> Peak (no deflated rest hang kink).
        let tip_y = |cs: &[Vec3]| cs[11].y - cs[0].y;
        assert!(
            tip_y(&rest_c) < tip_y(&mid_c) && tip_y(&mid_c) < tip_y(&peak_c),
            "{arch:?}: expected smooth shaft lift Rest({:.1}mm) < Mid({:.1}mm) < Peak({:.1}mm)",
            tip_y(&rest_c) * 1000.0,
            tip_y(&mid_c) * 1000.0,
            tip_y(&peak_c) * 1000.0
        );

        // G3: Smooth coronal transition (max single-ring jump across sulcus/corona/glans <= 18%).
        let mut max_corona_step_pct = 0.0f32;
        for ri in 6..10 {
            let step = ((peak_p85[ri + 1] - peak_p85[ri]).abs() / peak_p85[ri].max(1e-5)) * 100.0;
            max_corona_step_pct = max_corona_step_pct.max(step);
        }
        assert!(
            max_corona_step_pct <= 18.0,
            "{arch:?}: corona single-ring step {max_corona_step_pct:.2}% > 18% (peak_p85={:?})",
            peak_p85.iter().map(|r| (r * 1000.0 * 10.0).round() / 10.0).collect::<Vec<_>>()
        );
        let corona_ratio = peak_r[9] / peak_r[8].max(1e-5);
        assert!(
            corona_ratio > 1.02,
            "{arch:?}: corona should still roll gently proud of sulcus, got {corona_ratio:.3}"
        );

        // G1: Scrotum neck width ratio >= 0.72, posterior convexity >= 0.86, fundus inversion <= 0.35 mm.
        let scro_r0 = extract_scrotum_ring(&h_rest, 0, cy, sc);
        let scro_r2 = extract_scrotum_ring(&h_rest, 2, cy, sc);
        let scro_r3 = extract_scrotum_ring(&h_rest, 3, cy, sc);
        assert!(scro_r0.len() >= 10 && scro_r2.len() >= 10 && scro_r3.len() >= 10);

        let width_x = |pts: &[Vec3]| {
            pts.iter().map(|p| p.x).fold(f32::NEG_INFINITY, f32::max)
                - pts.iter().map(|p| p.x).fold(f32::INFINITY, f32::min)
        };
        let neck_w = width_x(&scro_r0);
        let max_sac_w = (0..6)
            .map(|ri| width_x(&extract_scrotum_ring(&h_rest, ri, cy, sc)))
            .fold(0.0f32, f32::max);
        let neck_ratio = neck_w / max_sac_w.max(1e-5);
        assert!(
            neck_ratio >= 0.72,
            "{arch:?}: scrotum neck ratio {neck_ratio:.3} < 0.72 (neck={:.1}mm, max_sac={:.1}mm)",
            neck_w * 1000.0,
            max_sac_w * 1000.0
        );

        // Posterior convexity on widest sac ring (`ri = 2`) relative to lateral midline `z_lat`.
        let max_ax = scro_r2.iter().map(|p| p.x.abs()).fold(0.0f32, f32::max);
        let lat_pts: Vec<f32> = scro_r2
            .iter()
            .filter(|p| p.x.abs() >= 0.72 * max_ax)
            .map(|p| p.z)
            .collect();
        let z_lat = lat_pts.iter().sum::<f32>() / lat_pts.len().max(1) as f32;
        let ant_z = scro_r2.iter().map(|p| p.z - z_lat).fold(0.0f32, f32::max);
        let post_z = scro_r2.iter().map(|p| z_lat - p.z).fold(0.0f32, f32::max);
        let post_ratio = post_z / ant_z.max(1e-5);
        assert!(
            post_ratio >= 0.86,
            "{arch:?}: scrotum posterior crush detected (post/ant={post_ratio:.3} < 0.86)"
        );

        // Fundus bottom convexity: compare midline `|x| < 5 mm` to flanking lobes `|x| ∈ [7, 17] mm`.
        let scro_fundus_pts: Vec<Vec3> = h_rest
            .positions
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| {
                let pel = h_rest.bones[i][0] == HumanBone::Pelvis as u8 && h_rest.weights[i][0] > 0.70;
                let uv = h_rest.uvs[i];
                if pel
                    && uv[0] >= 0.59
                    && uv[0] <= 0.86
                    && uv[1] >= 0.548
                    && uv[1] <= 0.585
                    && p.y < cy + 0.035 * sc
                    && p.z > 0.005 * sc
                {
                    Some(p)
                } else {
                    None
                }
            })
            .collect();
        let mid_pts: Vec<f32> = scro_fundus_pts
            .iter()
            .filter(|p| p.x.abs() < 0.005 * sc)
            .map(|p| p.y)
            .collect();
        let lobe_l_min = scro_fundus_pts
            .iter()
            .filter(|p| p.x >= 0.006 * sc && p.x <= 0.018 * sc)
            .map(|p| p.y)
            .fold(f32::INFINITY, f32::min);
        let lobe_r_min = scro_fundus_pts
            .iter()
            .filter(|p| p.x <= -0.006 * sc && p.x >= -0.018 * sc)
            .map(|p| p.y)
            .fold(f32::INFINITY, f32::min);
        let mid_min = mid_pts.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(mid_min.is_finite() && lobe_l_min.is_finite() && lobe_r_min.is_finite());
        let lobe_avg_y = 0.5 * (lobe_l_min + lobe_r_min);
        let fundus_inversion_mm = ((mid_min - lobe_avg_y) * 1000.0).max(0.0);
        assert!(
            fundus_inversion_mm <= 0.35,
            "{arch:?}: scrotum fundus inversion {fundus_inversion_mm:.3} mm > 0.35 mm (mid={:.4}, L={:.4}, R={:.4})",
            mid_min,
            lobe_l_min,
            lobe_r_min
        );

        eprintln!(
            "[M2-MALE] {arch:?}: base_flare_rest={base_flare_rest:.3}x peak={base_flare_peak:.3}x | corona_step={max_corona_step_pct:.2}% (ratio={corona_ratio:.3}) | scro_neck={neck_ratio:.3} post/ant={post_ratio:.3} fundus_inv={fundus_inversion_mm:.3}mm sac_w={:.1}mm shaft_mid_w={:.1}mm",
            max_sac_w * 1000.0,
            rest_w[3] * 1000.0
        );
    }
}

#[test]
fn m2_female_kintsugi_teardrop_majora_and_smooth_concentric_anus() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();

    let d_rest = drive_for(0.0, 0.0);
    let d_peak = drive_for(1.0, 0.10);
    let f_rest = basis.build_archetype(cage, Archetype::SlimAthleticFemale, true, &d_rest, &opts);
    let f_peak = basis.build_archetype(cage, Archetype::SlimAthleticFemale, true, &d_peak, &opts);

    for (label, h) in [("Rest", &f_rest), ("Peak", &f_peak)] {
        let st = h.topology_stats();
        assert_eq!(st.boundary_edges, 0, "Female {label}: boundary_edges != 0");
        assert_eq!(st.non_manifold_edges, 0, "Female {label}: non_manifold_edges != 0");
    }

    let hm = measure_height(&f_peak.rest_positions).unwrap_or(1.72);
    let sc = hm / 1.72;
    let cy = measure_crotch_y(&f_peak.rest_positions, hm).unwrap_or(0.49 * hm);
    let z_ax = vec3(0.0, 0.57, 0.82).normalize();
    let pf = vec3(0.0, cy, 0.012 * sc);

    // G4a: Labia majora lateral teardrop bow >= 2.2 mm relative to end-to-end chord.
    // Measure directly along the raised labia majora cushion CREST (`argmax p.dot(out_ax)`)
    // in sagittal slices from anterior commissure to posterior fourchette — isolating
    // the actual majora fold from the flanking inguinal/thigh wall!
    let out_ax = vec3(0.0, -0.82, 0.57).normalize();
    let band_crest_x = |h: &GrownHuman, z_lo: f32, z_hi: f32| -> f32 {
        let mut best_out = f32::NEG_INFINITY;
        let mut best_x = 0.0f32;
        for (i, &p) in h.positions.iter().enumerate() {
            let uv = h.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
            // Scope strictly to the anterior vulvar UV patch (matching `pelvis_qa.rs`),
            // excluding flanking upper-thigh and lower-abdomen vertices.
            let in_vulvar_uv = (0.515..=0.600).contains(&uv[1]) && (uv[0] <= 0.62 || uv[0] >= 0.88);
            let pel = h.bones[i][0] == HumanBone::Pelvis as u8 && h.weights[i][0] > 0.65;
            let lz = (p - pf).dot(z_ax) / sc;
            let ax = p.x.abs();
            if pel && in_vulvar_uv && lz >= z_lo && lz <= z_hi && ax >= 0.006 * sc && ax <= 0.028 * sc {
                let d_out = (p - pf).dot(out_ax);
                if d_out > best_out {
                    best_out = d_out;
                    best_x = ax;
                }
            }
        }
        best_x
    };
    let ant_x = band_crest_x(&f_rest, 0.006, 0.018);
    let mid_x = band_crest_x(&f_rest, -0.012, 0.000);
    let post_x = band_crest_x(&f_rest, -0.032, -0.020);
    let bow_mm = (mid_x - 0.5 * (ant_x + post_x)) * 1000.0;

    // Filter to strictly concentric anal cavity rings (exclude 1 stray perineal vertex).
    let anus_in_dir = vec3(0.0, 0.84, 0.54).normalize();
    let anus_u = Vec3::X;
    let anus_v = anus_in_dir.cross(anus_u).normalize();
    let mut max_spoke_amp_mm = 0.0f32;
    for ri in 0..3 {
        let target_v = 0.550 + 0.008 * (ri as f32 + 1.0);
        let mut pts: Vec<Vec3> = f_rest
            .positions
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| {
                let uv = f_rest.uvs[i];
                let pel = f_rest.bones[i][0] == HumanBone::Pelvis as u8 && f_rest.weights[i][0] > 0.70;
                if pel
                    && p.x.abs() < 0.010 * sc
                    && p.z > -0.068 * sc
                    && uv[0] >= 0.73
                    && uv[0] <= 0.81
                    && (uv[1] - target_v).abs() < 0.0014
                {
                    Some(p)
                } else {
                    None
                }
            })
            .collect();
        // Exclude any stray non-ring vertex farther than 1.5x the median radius.
        if pts.len() > 16 {
            let c0 = pts.iter().copied().sum::<Vec3>() / pts.len() as f32;
            let mut ds: Vec<f32> = pts.iter().map(|p| p.distance(c0)).collect();
            ds.sort_by(f32::total_cmp);
            let med = ds[ds.len() / 2];
            pts.retain(|p| p.distance(c0) <= med * 1.45);
        }
        assert!(
            pts.len() >= 12,
            "Female anal ring {ri} (target_v={target_v:.4}) matched only {} verts",
            pts.len()
        );
        let c = pts.iter().copied().sum::<Vec3>() / pts.len() as f32;
        let mut ring_samples: Vec<(f32, f32, f32)> = pts
            .iter()
            .map(|&p| {
                let d = p - c;
                let u = d.dot(anus_u);
                let v = d.dot(anus_v);
                let dn = d.dot(anus_in_dir);
                (v.atan2(u), (u * u + v * v).sqrt(), dn)
            })
            .collect();
        ring_samples.sort_by(|a, b| a.0.total_cmp(&b.0));

        // High-pass alternating-parity axial/radial variance: sawtooth `(-1)^i` maximizes this.
        let mut alt_sum = 0.0f32;
        let mut r_alt_sum = 0.0f32;
        for (idx, &(_ang, rad, dn)) in ring_samples.iter().enumerate() {
            let s = if idx % 2 == 0 { 1.0 } else { -1.0 };
            alt_sum += s * dn;
            r_alt_sum += s * rad;
        }
        let z_spoke_mm = (alt_sum / ring_samples.len() as f32).abs() * 1000.0;
        let r_spoke_mm = (r_alt_sum / ring_samples.len() as f32).abs() * 1000.0;
        max_spoke_amp_mm = max_spoke_amp_mm.max(z_spoke_mm).max(r_spoke_mm);
    }

    eprintln!(
        "[M2-FEMALE] majora ant={:.2}mm mid={:.2}mm post={:.2}mm bow={bow_mm:.2}mm | anal_spoke_amp={max_spoke_amp_mm:.4}mm",
        ant_x * 1000.0,
        mid_x * 1000.0,
        post_x * 1000.0
    );
    assert!(
        bow_mm >= 2.2,
        "expected Female labia majora teardrop bow >= 2.2 mm, got {bow_mm:.2} mm"
    );
    assert!(
        max_spoke_amp_mm <= 0.06,
        "expected smooth concentric Female anus (spoke amp <= 0.06 mm), got {max_spoke_amp_mm:.4} mm"
    );
}

#[test]
fn fast_subd_stencils_watertight_and_zero_stress_pose_inversions() {
    let male_s = FastSubdStencil::builtin_male();
    let fem_s = FastSubdStencil::builtin_female();
    assert!(male_s.polys.iter().all(|p| p.len() == 4));
    assert!(fem_s.polys.iter().all(|p| p.len() == 4));

    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions {
        anatomy_params: PelvicAnatomyParams::default(),
        ..BuildOptions::default()
    };
    let poses = standard_pelvis_stress_poses();
    let d_peak = drive_for(1.0, 0.10);

    for arch in [Archetype::MuscularMale, Archetype::LeanMale, Archetype::SlimAthleticFemale] {
        let h = basis.build_archetype(cage, arch, true, &d_peak, &opts);
        for (pname, pose) in &poses {
            let qa = evaluate_pelvis_qa(&h, Some(pose));
            assert_eq!(qa.boundary_edges, 0, "{arch:?} {pname}: wt boundary");
            assert_eq!(qa.non_manifold_edges, 0, "{arch:?} {pname}: wt non-manifold");
            assert_eq!(qa.inverted_triangles, 0, "{arch:?} {pname}: inv={}", qa.inverted_triangles);
            assert_eq!(qa.self_intersections, 0, "{arch:?} {pname}: self_ix={}", qa.self_intersections);
        }
    }
}
