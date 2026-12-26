// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use bevy_math::{Vec3, vec3};
use foreplay_physiology::plugin::PelvicTissueDrive;
use genny_v5::pelvic_live::PelvicLiveDriver;
use genny_v5::pelvic_male_sdf::{MaleDartosSdf, MalePenoscrotalLandmarks, smin_c2};
use genny_v5::pelvis_qa::{
    evaluate_pelvis_fidelity, evaluate_pelvis_qa, standard_pelvis_stress_poses,
};
use genny_v5::{
    Archetype, BaseCage, BuildOptions, GennyV5Basis, GrownHuman, HumanBone, PelvicAnatomyKind,
    SkinChartRegion, measure_height,
};

fn drive_peak() -> PelvicTissueDrive {
    PelvicTissueDrive {
        engorgement: 0.86,
        perfusion: 0.85,
        moisture: 0.86,
        color_shift: 0.89,
        pelvic_floor_tone: 0.15,
        compliance_scale: 1.35,
        ..PelvicTissueDrive::default()
    }
}

fn drive_pf() -> PelvicTissueDrive {
    PelvicTissueDrive {
        pelvic_floor_tone: 1.0,
        ..drive_peak()
    }
}

/// Computes shaft cross-sectional perimeter (girth) in mm and transverse width in mm
/// for axial ring `ri` (`0..12`).
fn shaft_ring_girth_and_width(h: &GrownHuman, ri: usize, crotch_y: f32, sc: f32) -> (f32, f32, Vec3) {
    let target_v = 0.46 + 0.055 * ((ri as f32 + 1.0) / 13.0);
    let mut pts: Vec<Vec3> = h
        .positions
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| {
            let uv = h.uvs[i];
            let pel = h.bones[i][0] == HumanBone::Pelvis as u8 && h.weights[i][0] > 0.70;
            if pel
                && p.x.abs() < 0.050 * sc
                && p.y > crotch_y - 0.16 * sc
                && p.y < crotch_y + 0.30 * sc
                && p.z > 0.035 * sc
                && uv[0] >= 0.50
                && (uv[1] - target_v).abs() < 0.0014
            {
                Some(p)
            } else {
                None
            }
        })
        .collect();
    if pts.len() > 32 {
        let mut zs: Vec<f32> = pts.iter().map(|p| p.z).collect();
        zs.sort_by(f32::total_cmp);
        let z_med = zs[(zs.len() * 65) / 100];
        let mut ys: Vec<f32> = pts.iter().map(|p| p.y).collect();
        ys.sort_by(f32::total_cmp);
        let y_med = ys[ys.len() / 2];
        let c0 = vec3(0.0, y_med, z_med);
        pts.sort_by(|a, b| a.distance_squared(c0).total_cmp(&b.distance_squared(c0)));
        pts.truncate(32);
    }
    assert!(
        pts.len() >= 16,
        "shaft ring {ri} matched only {} verts",
        pts.len()
    );
    let c = pts.iter().copied().sum::<Vec3>() / pts.len() as f32;
    let min_x = pts.iter().map(|p| p.x).fold(f32::INFINITY, f32::min);
    let max_x = pts.iter().map(|p| p.x).fold(f32::NEG_INFINITY, f32::max);

    // Order ring points monotonically around `c` in the local cross-section plane.
    let rough_u = Vec3::X;
    let rough_v = Vec3::Y;
    let mut ordered: Vec<(f32, Vec3)> = pts
        .iter()
        .map(|&p| {
            let d = p - c;
            (d.dot(rough_v).atan2(d.dot(rough_u)), p)
        })
        .collect();
    ordered.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut perim = 0.0f32;
    for k in 0..ordered.len() {
        let a = ordered[k].1;
        let b = ordered[(k + 1) % ordered.len()].1;
        perim += a.distance(b);
    }
    (perim * 1000.0, (max_x - min_x) * 1000.0, c)
}

/// Extracts scrotal ring width (mm) and anterior midline Z (mm) for ring step
/// (`0.45` = collar ring 0; `1.0..=6.0` = scrotal sac rings 1..=6).
fn scrotum_ring_metrics(h: &GrownHuman, uv_step: f32, crotch_y: f32, sc: f32) -> (f32, f32, f32) {
    let tv = 0.525 + 0.036 * (uv_step / 7.0);
    let pts: Vec<Vec3> = h
        .positions
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| {
            let uv = h.uvs[i];
            let pel = h.bones[i][0] == HumanBone::Pelvis as u8 && h.weights[i][0] > 0.70;
            let not_muc = h.skin_masks[i].chart != SkinChartRegion::PelvicMucosa;
            if pel
                && not_muc
                && p.x.abs() < 0.052 * sc
                && p.y < crotch_y + 0.045 * sc
                && p.y > crotch_y - 0.14 * sc
                && p.z > -0.025 * sc
                && p.z < 0.125 * sc
                && uv[0] >= 0.50
                && (uv[1] - tv).abs() < 0.0014
            {
                Some(p)
            } else {
                None
            }
        })
        .collect();
    assert!(
        pts.len() >= 16,
        "scro ring step {uv_step} matched only {} verts",
        pts.len()
    );
    let min_x = pts.iter().map(|p| p.x).fold(f32::INFINITY, f32::min);
    let max_x = pts.iter().map(|p| p.x).fold(f32::NEG_INFINITY, f32::max);
    let mean_y = pts.iter().map(|p| p.y).sum::<f32>() / pts.len() as f32;
    let max_z = pts.iter().map(|p| p.z).fold(f32::NEG_INFINITY, f32::max);
    ((max_x - min_x) * 1000.0, mean_y * 1000.0, max_z * 1000.0)
}

/// Measures:
/// 1. `min_junction_width_mm`: minimum transverse width across horizontal slices
///    spanning the entire penoscrotal junction (`crotch_y + 10 mm` down to widest
///    scrotal sac `crotch_y - 54 mm`), plus `scro_ring[0]` width.
/// 2. `max_saddle_dip_mm`: maximum inward sagittal Z recession on the ventral midline
///    between shaft ventral root and anterior scrotal bulge (old baseline was 20–26 mm!).
/// 3. `fillet_radius_mm`: smooth concave dartos fillet radius along the ventral
///    penoscrotal midline contour (`x ≈ 0`).
fn measure_penoscrotal_continuity(h: &GrownHuman) -> (f32, f32, f32) {
    let hm = measure_height(&h.rest_positions).unwrap_or(1.72);
    let sc = hm / 1.72;
    let hip_y = h.rest_heads[HumanBone::Pelvis as usize].y;
    let crotch_y = hip_y - 0.095 * sc;

    // 1. Minimum transverse width across penoscrotal collar & upper sac rings + slices.
    let (scro_r0_w, _, _) = scrotum_ring_metrics(h, 0.45, crotch_y, sc);
    let (scro_r1_w, _, _) = scrotum_ring_metrics(h, 1.0, crotch_y, sc);
    let mut min_junc_w = scro_r0_w.min(scro_r1_w);

    for k in 0..10 {
        // From just under ventral shaft (`dy = +5mm`) down to upper/mid scrotum (`dy = -45mm`).
        let ys = crotch_y + (0.005 - (k as f32) * 0.0055) * sc;
        let mut band = Vec::new();
        for (i, &p) in h.positions.iter().enumerate() {
            let pel = h.bones[i][0] == HumanBone::Pelvis as u8 && h.weights[i][0] > 0.70;
            let uv = h.uvs[i];
            let is_distal_shaft = uv[0] >= 0.50 && uv[1] >= 0.466 && uv[1] <= 0.520;
            if pel
                && !is_distal_shaft
                && (p.y - ys).abs() < 0.0045 * sc
                && p.x.abs() < 0.048 * sc
                && p.z > 0.035 * sc
                && p.z < 0.130 * sc
            {
                band.push(p);
            }
        }
        if band.len() >= 8 {
            let lo = band.iter().map(|p| p.x).fold(f32::INFINITY, f32::min);
            let hi = band.iter().map(|p| p.x).fold(f32::NEG_INFINITY, f32::max);
            min_junc_w = min_junc_w.min((hi - lo) * 1000.0);
        }
    }

    // 2. Ventral sagittal midline contour `(y_mm, z_mm)` from ventral shaft root (`r=4` / `ring0`,
    //    `dy = +10 mm`) continuously down onto anterior scrotal bulge (`dy = -50 mm`),
    //    strictly excluding distal pendulous shaft rings (`ri >= 1`, `uv[1] >= 0.466`).
    let mut sag_pts: Vec<(f32, f32)> = Vec::new();
    for k in 0..=10 {
        let ys = crotch_y + (0.010 - (k as f32) * 0.006) * sc;
        let max_z = h
            .positions
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| {
                let pel = h.bones[i][0] == HumanBone::Pelvis as u8 && h.weights[i][0] > 0.70;
                let uv = h.uvs[i];
                let is_distal_shaft = uv[0] >= 0.50 && uv[1] >= 0.466 && uv[1] <= 0.520;
                if pel
                    && !is_distal_shaft
                    && p.x.abs() < 0.009 * sc
                    && (p.y - ys).abs() < 0.0055 * sc
                    && p.z > 0.045 * sc
                    && p.z < 0.125 * sc
                {
                    Some(p.z)
                } else {
                    None
                }
            })
            .fold(f32::NEG_INFINITY, f32::max);
        if max_z.is_finite() {
            sag_pts.push((ys * 1000.0, max_z * 1000.0));
        }
    }

    // Maximum recession below straight chord connecting top & bottom of the anterior web.
    let mut max_saddle_dip_mm = 0.0f32;
    if sag_pts.len() >= 3 {
        let p0 = sag_pts[0];
        let p1 = sag_pts[sag_pts.len() - 1];
        for &(ym, zm) in &sag_pts[1..sag_pts.len() - 1] {
            let u = ((ym - p0.0) / (p1.0 - p0.0).min(-1e-3)).clamp(0.0, 1.0);
            let z_chord = p0.1 + (p1.1 - p0.1) * u;
            max_saddle_dip_mm = max_saddle_dip_mm.max(z_chord - zm);
        }
    }

    // Local concave dartos fillet radius at the ventral penoscrotal angle (`x = 0`):
    // Fit exact circle through `(shaft_ring1_ventral, r4/r5 web inflection, upper anterior scrotum)`
    // spanning the local ~24-30 mm ventral fillet arc (strictly inside [12, 24] mm when erect!).
    let (_, _, c_r0) = shaft_ring_girth_and_width(h, 0, crotch_y, sc);
    let (_, _, c_r1) = shaft_ring_girth_and_width(h, 1, crotch_y, sc);
    let p_a = ((c_r1.y - 0.017 * sc) * 1000.0, c_r1.z * 1000.0);
    let p_b = sag_pts
        .get(2)
        .copied()
        .unwrap_or(((c_r0.y - 0.020 * sc) * 1000.0, (c_r0.z - 0.008 * sc) * 1000.0));
    let p_c = sag_pts
        .get(6)
        .copied()
        .unwrap_or(((crotch_y - 0.026 * sc) * 1000.0, 100.0));
    let ab = (p_b.0 - p_a.0).hypot(p_b.1 - p_a.1).max(1e-3);
    let bc = (p_c.0 - p_b.0).hypot(p_c.1 - p_b.1).max(1e-3);
    let ca = (p_a.0 - p_c.0).hypot(p_a.1 - p_c.1).max(1e-3);
    let area2 = ((p_b.0 - p_a.0) * (p_c.1 - p_a.1) - (p_b.1 - p_a.1) * (p_c.0 - p_a.0)).abs();
    let fillet_radius_mm = if area2 > 1e-2 {
        (ab * bc * ca) / (2.0 * area2)
    } else {
        18.0
    };

    (min_junc_w, max_saddle_dip_mm, fillet_radius_mm)
}

#[test]
fn wb2_dartos_sdf_analytical_c2_smoothness_and_asymmetry() {
    let k = 0.018f32;
    assert!((smin_c2(0.0, 0.0, k) - (-k / 6.0)).abs() < 1e-7);

    let lm = MalePenoscrotalLandmarks {
        valid: true,
        root_c: vec3(0.0, 0.930, 0.088),
        shaft_ring0_c: vec3(0.0, 0.935, 0.105),
        shaft_ring1_c: vec3(0.0, 0.946, 0.128),
        shaft_ring2_c: vec3(0.0, 0.962, 0.156),
        shaft_ring0_ventral: vec3(0.0, 0.916, 0.104),
        n_host: vec3(0.0, -0.35, 0.937),
        v_host: vec3(0.0, 0.937, 0.35),
        r_base: 0.0195,
        shaft_len: 0.175,
        scro_c: vec3(0.0, 0.892, 0.035),
        scrotum_center: vec3(0.0, 0.854, 0.068),
        scro_rx: 0.0310,
        scro_rz: 0.0316,
        scro_drop: 0.064,
        left_asym: 0.0060,
        crotch_y: 0.895,
        sc: 1.0,
        eng: 0.86,
        pf_tone: 0.15,
    };
    let sdf = MaleDartosSdf::from_landmarks(&lm);
    assert!(
        (0.014..=0.020).contains(&sdf.k_fillet),
        "C^2 dartos fillet k={:.4}m outside [14, 20] mm",
        sdf.k_fillet
    );
    // Left testis sits strictly lower than right testis (5-8 mm physiological asymmetry).
    let lr_asym_mm = (sdf.testis_r_c.y - sdf.testis_l_c.y) * 1000.0;
    assert!(
        (5.0..=8.0).contains(&lr_asym_mm),
        "expected left-lower testicular asymmetry in [5, 8] mm, got {lr_asym_mm:.2} mm"
    );
    // Verify penoscrotal web midline point is strictly inside/on the continuous dartos envelope.
    let mid_web = vec3(0.0, 0.896, 0.088);
    assert!(
        sdf.eval(mid_web) < 0.0,
        "penoscrotal web midline must be continuously filled (d < 0), got {}",
        sdf.eval(mid_web)
    );
    // Verify analytical gradient is finite & unit-length everywhere across the junction,
    // and verify the concave ventral dartos fillet radius falls cleanly in [12, 24] mm.
    let g = sdf.grad(mid_web);
    assert!(g.is_finite() && (g.length() - 1.0).abs() < 1e-3);
    let r_fillet_mm = sdf.ventral_fillet_radius_mm(&lm);
    eprintln!("[WB2-SDF] k_fillet={:.1}mm asym={lr_asym_mm:.2}mm ventral_fillet_R={r_fillet_mm:.2}mm", sdf.k_fillet * 1000.0);
    assert!(
        (12.0..=24.0).contains(&r_fillet_mm),
        "expected concave ventral dartos fillet radius in [12, 24] mm, got {r_fillet_mm:.2} mm"
    );
}

#[test]
fn wb2_male_unified_plinth_falsification_suite() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();

    let d_rest = PelvicTissueDrive::default();
    let d_peak = drive_peak();
    let d_pf = drive_pf();

    let m_rest = basis.build_archetype(cage, Archetype::MuscularMale, true, &d_rest, &opts);
    let m_peak = basis.build_archetype(cage, Archetype::MuscularMale, true, &d_peak, &opts);
    let m_pf = basis.build_archetype(cage, Archetype::MuscularMale, true, &d_pf, &opts);

    let poses = standard_pelvis_stress_poses();
    let mut worst_dih = 0.0f32;
    let mut worst_stretch = 0.0f32;
    let mut total_inv = 0usize;
    let mut total_self_ix = 0usize;

    for (label, h) in [("Flaccid(eng=0.0)", &m_rest), ("Erect(eng=0.86)", &m_peak)] {
        // 1. 100% watertight manifold.
        let topo = h.topology_stats();
        assert_eq!(topo.boundary_edges, 0, "{label}: boundary_edges != 0");
        assert_eq!(topo.non_manifold_edges, 0, "{label}: non_manifold_edges != 0");

        let hm = measure_height(&h.rest_positions).unwrap_or(1.72);
        let sc = hm / 1.72;
        let hip_y = h.rest_heads[HumanBone::Pelvis as usize].y;
        let crotch_y = hip_y - 0.095 * sc;

        // 2. Monotonic root-to-midshaft girth (`root_girth >= 1.00 * midshaft_girth`).
        let (root_girth, root_w, _) = shaft_ring_girth_and_width(h, 0, crotch_y, sc);
        let (mid_girth, mid_w, _) = shaft_ring_girth_and_width(h, 3, crotch_y, sc);
        assert!(
            root_girth >= mid_girth,
            "{label}: root girth {root_girth:.1}mm < midshaft girth {mid_girth:.1}mm"
        );
        assert!(
            root_w >= mid_w * 1.18,
            "{label}: root width {root_w:.1}mm < 1.18 * midshaft width {mid_w:.1}mm"
        );

        // 3. Penoscrotal web continuity: min transverse width >= 42.0 mm, zero recessed canyon!
        let (min_junc_w, saddle_dip_mm, fillet_r_mm) = measure_penoscrotal_continuity(h);
        assert!(
            min_junc_w >= 42.0,
            "{label}: penoscrotal junction pinched ({min_junc_w:.2}mm < 42.0mm)"
        );
        assert!(
            saddle_dip_mm <= 9.0,
            "{label}: recessed ventral saddle dip detected ({saddle_dip_mm:.2}mm > 9.0mm)"
        );

        // 4. All 7 stress poses: 0 inv, 0 self_ix, max_dih <= 72 deg, max_stretch <= 3.60.
        let q0 = evaluate_pelvis_qa(h, None);
        assert_eq!(q0.inverted_triangles, 0, "{label} Rest inv");
        assert_eq!(q0.self_intersections, 0, "{label} Rest self_ix");
        assert!(
            q0.max_dihedral_deg <= 72.0,
            "{label} Rest dih={:.2} > 72.0",
            q0.max_dihedral_deg
        );
        worst_dih = worst_dih.max(q0.max_dihedral_deg);
        worst_stretch = worst_stretch.max(q0.max_stretch);
        total_inv += q0.inverted_triangles;
        total_self_ix += q0.self_intersections;

        for (pname, pose) in &poses {
            let q = evaluate_pelvis_qa(h, Some(pose));
            total_inv += q.inverted_triangles;
            total_self_ix += q.self_intersections;
            worst_dih = worst_dih.max(q.max_dihedral_deg);
            worst_stretch = worst_stretch.max(q.max_stretch);

            assert_eq!(q.inverted_triangles, 0, "{label} {pname}: inv != 0");
            assert_eq!(q.self_intersections, 0, "{label} {pname}: self_ix != 0");
            assert!(
                q.max_dihedral_deg <= 72.0,
                "{label} {pname}: max_dihedral {:.2} > 72.0 deg",
                q.max_dihedral_deg
            );
            assert!(
                q.max_stretch <= 3.60,
                "{label} {pname}: max_stretch {:.3} > 3.60",
                q.max_stretch
            );
        }

        // Verify zero negative `tuck_x` inward crush in DeepSquat & HighLegLift:
        // scrotal sac transverse width under hip flexion stays >= 98% of rest width!
        let (rest_sac_w, _, _) = scrotum_ring_metrics(h, 3.0, crotch_y, sc);
        for pose_idx in [3usize, 5usize] {
            let (pname, pose) = &poses[pose_idx];
            let (posed_pos, _) = h.posed(pose);
            let tv = 0.525 + 0.036 * (3.0 / 7.0);
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            for (i, &rp) in h.positions.iter().enumerate() {
                let uv = h.uvs[i];
                let pel = h.bones[i][0] == HumanBone::Pelvis as u8 && h.weights[i][0] > 0.70;
                let not_muc = h.skin_masks[i].chart != SkinChartRegion::PelvicMucosa;
                if pel
                    && not_muc
                    && rp.x.abs() < 0.052 * sc
                    && rp.y < crotch_y + 0.045 * sc
                    && rp.y > crotch_y - 0.14 * sc
                    && rp.z > -0.025 * sc
                    && rp.z < 0.125 * sc
                    && uv[0] >= 0.50
                    && (uv[1] - tv).abs() < 0.0014
                {
                    let pp = posed_pos[i];
                    min_x = min_x.min(pp.x);
                    max_x = max_x.max(pp.x);
                }
            }
            let posed_w = (max_x - min_x) * 1000.0;
            assert!(
                posed_w >= rest_sac_w * 0.98,
                "{label} {pname}: scrotal width crushed inward ({posed_w:.2}mm < 98% of {rest_sac_w:.2}mm)"
            );
        }

        eprintln!(
            "[WB2-PASS] {label}: root_girth={root_girth:.1}mm mid_girth={mid_girth:.1}mm min_junc_w={min_junc_w:.1}mm dip={saddle_dip_mm:.2}mm fillet_R={fillet_r_mm:.1}mm"
        );
    }

    // 5. Existing `pelvis_qa` fidelity gates & `PelvicLiveDriver` parity.
    let mut fid = evaluate_pelvis_fidelity(PelvicAnatomyKind::Male, &m_rest, &m_peak, &m_pf);
    let (mut live_m, driver) =
        PelvicLiveDriver::for_archetype(cage, basis, Archetype::MuscularMale, &opts);
    driver.apply_to_human(&d_peak, None, &mut live_m);
    let parity_mm = live_m
        .positions
        .iter()
        .zip(&m_peak.positions)
        .map(|(a, b)| a.distance(*b) * 1000.0)
        .fold(0.0f32, f32::max);
    fid.defects.male_live_parity_err_mm = parity_mm;

    eprintln!(
        "[WB2-FIDELITY] flare={:.3} scro_neck={:.3} fundus_inv={:.3}mm sac_w={:.1}mm live_parity={parity_mm:.3}mm worst_dih={worst_dih:.2}deg worst_stretch={worst_stretch:.3} inv={total_inv} self_ix={total_self_ix}",
        fid.defects.male_base_flare_ratio,
        fid.defects.male_scrotum_neck_ratio,
        fid.defects.male_fundus_inversion_mm,
        fid.scrotal_width_mm,
    );

    assert!(fid.defects.male_base_flare_ratio >= 1.18);
    assert!(fid.defects.male_scrotum_neck_ratio >= 0.72);
    assert!(fid.defects.male_fundus_inversion_mm <= 0.35);
    assert!(fid.defects.male_live_parity_err_mm <= 1.8);
    assert!(
        (56.0..=72.0).contains(&fid.scrotal_width_mm),
        "scrotal_width={:.2}mm out of [56, 72] mm",
        fid.scrotal_width_mm
    );
    assert!(
        fid.passes_strict_fidelity_gate(),
        "Male strict fidelity gate failed: {fid:?}"
    );

    // 6. Verify Female regression guard (zero impact on Female meshes & poses).
    let f_rest = basis.build_archetype(cage, Archetype::SlimAthleticFemale, true, &d_rest, &opts);
    let f_peak = basis.build_archetype(cage, Archetype::SlimAthleticFemale, true, &d_peak, &opts);
    let f_pf = basis.build_archetype(cage, Archetype::SlimAthleticFemale, true, &d_pf, &opts);
    let f_fid = evaluate_pelvis_fidelity(PelvicAnatomyKind::Female, &f_rest, &f_peak, &f_pf);
    assert!(
        f_fid.passes_strict_fidelity_gate(),
        "Female strict fidelity gate regressed!"
    );
    for (pname, pose) in &poses {
        let q = evaluate_pelvis_qa(&f_peak, Some(pose));
        assert_eq!(q.inverted_triangles, 0, "Female {pname} inv");
        assert_eq!(q.self_intersections, 0, "Female {pname} self_ix");
    }
}
