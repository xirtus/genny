// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use std::collections::HashMap;

use bevy_math::{Vec3, vec3};
use foreplay_physiology::plugin::PelvicTissueDrive;
use genny_v5::pelvis_qa::{
    evaluate_pelvis_fidelity, evaluate_pelvis_qa, standard_pelvis_stress_poses,
};
use genny_v5::{
    Archetype, BaseCage, BuildOptions, FastSubdStencil, GennyV5Basis, GrownHuman,
    PelvicAnatomyKind, SkinChartRegion, measure_crotch_y, measure_height,
};

fn female_drive(eng: f32, pf: f32) -> PelvicTissueDrive {
    PelvicTissueDrive {
        engorgement: eng,
        perfusion: eng * 0.95,
        moisture: eng * 0.92,
        color_shift: eng * 0.95,
        pelvic_floor_tone: pf,
        compliance_scale: 1.0 + 0.35 * eng,
        ..PelvicTissueDrive::default()
    }
}

fn female_frame(h: &GrownHuman) -> (Vec3, Vec3, Vec3, f32) {
    let hm = measure_height(&h.rest_positions).unwrap_or(1.72).max(1.2);
    let sc = hm / 1.72;
    let cy = measure_crotch_y(&h.rest_positions, hm).unwrap_or(0.47 * hm);
    let pel_z = {
        let (mut zmin, mut zmax) = (f32::MAX, f32::MIN);
        for &p in &h.rest_positions {
            if p.x.abs() < 0.015 * sc && (p.y - cy).abs() < 0.025 * sc {
                zmin = zmin.min(p.z);
                zmax = zmax.max(p.z);
            }
        }
        if zmax > zmin { 0.5 * (zmin + zmax) } else { 0.0 }
    };
    let pf = vec3(0.0, cy, pel_z + 0.012 * sc);
    let out_ax = vec3(0.0, -0.82, 0.57).normalize();
    let z_ax = vec3(0.0, 0.57, 0.82).normalize();
    (pf, out_ax, z_ax, sc)
}

/// Exact Möller–Trumbore ray-triangle intersection returning `(t, hit_pos, unit_normal)`.
fn ray_tri_hit(orig: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> Option<(f32, Vec3, Vec3)> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-10 {
        return None;
    }
    let f = 1.0 / a;
    let s = orig - v0;
    let u = f * s.dot(h);
    if !(-1e-5..=1.0 + 1e-5).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < -1e-5 || u + v > 1.0 + 1e-5 {
        return None;
    }
    let t = f * e2.dot(q);
    if t.is_finite() {
        let n = e1.cross(e2).normalize_or_zero();
        Some((t, orig + dir * t, n))
    } else {
        None
    }
}

/// Measures lateral-flank high-frequency normal oscillation (corduroy ripple) in a
/// posed or rest mesh.
///
/// Reconstructs exact all-quad face normals across the lateral genitocrural flank
/// (`|x| ∈ [23, 42 mm]`, `lz ∈ [-30, +30 mm]`), then measures each interior flank
/// quad's **normal oscillation** `angle(n_q, normalize(mean(n_adj_quads)))`!
/// - On a smooth macro curved thigh roll (even a `R = 20 mm` cylinder), the average
///   of adjacent quad normals equals the center normal (`~0–2°` oscillation!).
/// - On diagonal valence-6 / valence-3 corduroy ridges, alternating facets tilt away
///   from their neighbor mean, spiking to `12–25°`!
/// Returns `(ripple_p95_deg, ripple_max_deg, flank_quad_count)`.
fn measure_lateral_flank_corduroy_dihedral(
    human: &GrownHuman,
    posed_pos: &[Vec3],
    pf: Vec3,
    out_ax: Vec3,
    z_ax: Vec3,
    sc: f32,
) -> (f32, f32, usize) {
    let in_flank = |p: Vec3| -> bool {
        let rel = p - pf;
        let ax = rel.x.abs() / sc;
        let lz = rel.dot(z_ax) / sc;
        let dy = (p.y - pf.y) / sc;
        (0.023..=0.042).contains(&ax)
            && (-0.030..=0.030).contains(&lz)
            && dy > -0.024
            && dy < 0.040
    };

    // Reconstruct every post-CC quad (`[v0, v1, v2, v3]`) in the pelvic ROI so flank
    // boundary quads have ALL 4 true edge-adjacent neighbors for unbiased oscillation checks!
    let mut roi_quads: Vec<[u32; 4]> = Vec::new();
    let mut quad_nrms: Vec<Vec3> = Vec::new();
    let mut is_flank_quad: Vec<bool> = Vec::new();
    for pair in human.indices.chunks_exact(6) {
        let (v0, v1, v2, v3) = (pair[0], pair[1], pair[2], pair[5]);
        let r0 = human.rest_positions[v0 as usize];
        let r1 = human.rest_positions[v1 as usize];
        let r2 = human.rest_positions[v2 as usize];
        let r3 = human.rest_positions[v3 as usize];
        let r_mid = 0.25 * (r0 + r1 + r2 + r3);
        let rel = r_mid - pf;
        if rel.x.abs() > 0.060 * sc || rel.dot(z_ax).abs() > 0.055 * sc {
            continue;
        }
        let rn = ((r1 - r0).cross(r2 - r0) + (r2 - r0).cross(r3 - r0)).normalize_or_zero();
        if rn.dot(out_ax) < -0.15 {
            continue;
        }
        let p0 = posed_pos[v0 as usize];
        let p1 = posed_pos[v1 as usize];
        let p2 = posed_pos[v2 as usize];
        let p3 = posed_pos[v3 as usize];
        let n = ((p1 - p0).cross(p2 - p0) + (p2 - p0).cross(p3 - p0)).normalize_or_zero();
        if n.length_squared() < 0.5 {
            continue;
        }
        roi_quads.push([v0, v1, v2, v3]);
        quad_nrms.push(n);
        is_flank_quad.push(in_flank(r_mid) && rn.dot(out_ax) >= 0.15);
    }

    let mut edge_map: HashMap<(u32, u32), usize> = HashMap::with_capacity(roi_quads.len() * 2);
    let mut quad_adj: Vec<Vec<usize>> = vec![Vec::new(); roi_quads.len()];
    for (qi, &[a, b, c, d]) in roi_quads.iter().enumerate() {
        for (u, v) in [(a, b), (b, c), (c, d), (d, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            if let Some(&other) = edge_map.get(&key) {
                quad_adj[qi].push(other);
                quad_adj[other].push(qi);
            } else {
                edge_map.insert(key, qi);
            }
        }
    }

    let mut ripples = Vec::new();
    for qi in 0..roi_quads.len() {
        if !is_flank_quad[qi] || quad_adj[qi].len() < 3 {
            continue;
        }
        let mut avg_n = Vec3::ZERO;
        for &nb in &quad_adj[qi] {
            avg_n += quad_nrms[nb];
        }
        let avg_u = avg_n.normalize_or_zero();
        if avg_u.length_squared() < 0.5 {
            continue;
        }
        let osc = quad_nrms[qi]
            .dot(avg_u)
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();
        if osc.is_finite() {
            ripples.push(osc);
        }
    }
    if ripples.is_empty() {
        return (0.0, 0.0, 0);
    }
    ripples.sort_by(f32::total_cmp);
    let p95 = ripples[((ripples.len() * 95) / 100).min(ripples.len() - 1)];
    let max = *ripples.last().unwrap_or(&0.0);
    (p95, max, ripples.len())
}

#[test]
fn wb1_wb3_female_watertight_pitch_and_zero_corduroy_flank() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();

    let fem_stencil = FastSubdStencil::builtin_female();
    assert!(
        fem_stencil.polys.iter().all(|p| p.len() == 4),
        "FastSubdStencil::builtin_female() must remain 100% all-quad"
    );

    let d_rest = female_drive(0.0, 0.0);
    let d_peak = female_drive(0.86, 0.12);
    let f_rest = basis.build_archetype(cage, Archetype::SlimAthleticFemale, true, &d_rest, &opts);
    let f_peak = basis.build_archetype(cage, Archetype::SlimAthleticFemale, true, &d_peak, &opts);

    // 1. 100% watertight manifold check at both Rest and Peak.
    for (label, h) in [("Rest", &f_rest), ("Peak", &f_peak)] {
        let st = h.topology_stats();
        assert_eq!(st.boundary_edges, 0, "Female {label}: boundary_edges != 0");
        assert_eq!(st.non_manifold_edges, 0, "Female {label}: non_manifold_edges != 0");
    }
    assert_eq!(
        f_rest.positions.len(),
        f_peak.positions.len(),
        "Rest & Peak must share exact vertex topology"
    );

    // 2. Local Level-2 vulvar edge pitch measurement (`~1.0–1.6 mm` post-CC across
    //    clitoral hood, glans, frenulum, labia minora, urethral meatus/Skene, introitus rim).
    let (pf, out_ax, z_ax, sc) = female_frame(&f_rest);
    let mut core_edges_mm = Vec::new();
    for tri in f_rest.indices.chunks_exact(3) {
        let pts = [
            f_rest.positions[tri[0] as usize],
            f_rest.positions[tri[1] as usize],
            f_rest.positions[tri[2] as usize],
        ];
        let mid = (pts[0] + pts[1] + pts[2]) / 3.0;
        let rel = mid - pf;
        let ax = rel.x.abs() / sc;
        let lz = rel.dot(z_ax) / sc;
        let h = rel.dot(out_ax) / sc;
        // Measure core vulvar micro-anatomy pitch (clitoral hood/glans/frenulum, labia minora,
        // urethral meatus/Skene's cushion, introitus rim: `|x| < 8.5 mm, lz ∈ [-14, +42 mm]`).
        if ax < 0.0085 && (-0.014..=0.042).contains(&lz) && h > -0.004 && h < 0.036 {
            let mut lens = [
                pts[0].distance(pts[1]) * 1000.0,
                pts[1].distance(pts[2]) * 1000.0,
                pts[2].distance(pts[0]) * 1000.0,
            ];
            lens.sort_by(f32::total_cmp);
            core_edges_mm.push(lens[0]);
            core_edges_mm.push(lens[1]);
        }
    }
    assert!(
        core_edges_mm.len() >= 400,
        "expected dense Level-2 vulvar mesh (>= 400 core edges), got {}",
        core_edges_mm.len()
    );
    core_edges_mm.sort_by(f32::total_cmp);
    let vulva_pitch_mm = core_edges_mm[core_edges_mm.len() / 2];

    // 3. Zero-Corduroy lateral flank curvature gate in BOTH Rest and DeepSquat!
    let poses = standard_pelvis_stress_poses();
    let deep_squat = poses
        .iter()
        .find(|(n, _)| *n == "DeepSquat")
        .map(|(_, p)| p)
        .expect("DeepSquat stress pose present");
    let (squat_pos, _) = f_rest.posed(deep_squat);
    let (rest_p95, rest_max, rest_cnt) =
        measure_lateral_flank_corduroy_dihedral(&f_rest, &f_rest.positions, pf, out_ax, z_ax, sc);
    let (squat_p95, squat_max, squat_cnt) =
        measure_lateral_flank_corduroy_dihedral(&f_rest, &squat_pos, pf, out_ax, z_ax, sc);

    eprintln!(
        "[WB1-CORDUROY] vulva_pitch={vulva_pitch_mm:.2}mm (n={}) | Rest flank normal osc p95={rest_p95:.2}deg max={rest_max:.2}deg (q={rest_cnt}) | DeepSquat flank normal osc p95={squat_p95:.2}deg max={squat_max:.2}deg (q={squat_cnt})",
        core_edges_mm.len()
    );
    assert!(
        vulva_pitch_mm <= 1.85,
        "expected local Level-2 vulvar edge pitch <= 1.85 mm, got {vulva_pitch_mm:.2} mm"
    );
    assert!(rest_cnt >= 20 && squat_cnt >= 20, "flank edge sample too small");
    assert!(
        rest_max < 8.0,
        "Rest lateral flank corduroy ripple max diagonal dihedral {rest_max:.2} deg >= 8.0 deg"
    );
    assert!(
        squat_max < 8.0,
        "DeepSquat lateral flank corduroy ripple max diagonal dihedral {squat_max:.2} deg >= 8.0 deg"
    );
}

#[test]
fn wb3_female_overhanging_clitoral_hood_glans_and_substructure_separation() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();

    let f_rest = basis.build_archetype(
        cage,
        Archetype::SlimAthleticFemale,
        true,
        &female_drive(0.0, 0.0),
        &opts,
    );
    let f_peak = basis.build_archetype(
        cage,
        Archetype::SlimAthleticFemale,
        true,
        &female_drive(0.86, 0.12),
        &opts,
    );

    let (pf, out_ax, z_ax, sc) = female_frame(&f_rest);

    // -------------------------------------------------------------------------
    // 1. TRUE 3D OVERHANGING CLITORAL HOOD RAYCAST GATE (`pocket_recess >= 2.5 mm`)
    //    Cast rays along `+out_ax` across the midline clitoral complex (`lz ∈ [10, 52 mm]`):
    //    an overhanging hood produces >= 3 surface crossings (pocket floor -> hood underside
    //    with `n · out_ax < 0` -> hood outer crown with `n · out_ax > 0`)!
    // -------------------------------------------------------------------------
    let mut clit_tris: Vec<[Vec3; 3]> = Vec::new();
    for tri in f_rest.indices.chunks_exact(3) {
        let a = f_rest.positions[tri[0] as usize];
        let b = f_rest.positions[tri[1] as usize];
        let c = f_rest.positions[tri[2] as usize];
        let mid = (a + b + c) / 3.0;
        let rel = mid - pf;
        let lz = rel.dot(z_ax) / sc;
        let h = rel.dot(out_ax) / sc;
        if rel.x.abs() <= 0.012 * sc && lz >= 0.010 && lz <= 0.062 && h > -0.020 && h < 0.050 {
            clit_tris.push([a, b, c]);
        }
    }

    // Debug: print sagittal midline profile (`|x| < 0.8 mm`, front/vulvar surface `h > -25 mm`)
    let mut overhang_zs_mm = Vec::new();
    let mut max_pocket_gap_mm = 0.0f32;
    for step in 0..=200 {
        let lz = (0.014 + 0.044 * (step as f32 / 200.0)) * sc;
        let orig = pf + z_ax * lz - out_ax * (0.025 * sc);
        let mut hits: Vec<(f32, Vec3)> = Vec::new();
        for &[v0, v1, v2] in &clit_tris {
            if let Some((t, _p, n)) = ray_tri_hit(orig, out_ax, v0, v1, v2) {
                if t > 0.0 && t < 0.08 * sc && !hits.iter().any(|(ht, _)| (ht - t).abs() < 5e-5) {
                    hits.push((t, n));
                }
            }
        }
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        if hits.len() >= 3 {
            let has_underside = hits.iter().any(|(_, n)| n.dot(out_ax) < -0.10);
            let has_top = hits.last().is_some_and(|(_, n)| n.dot(out_ax) > 0.10);
            if has_underside && has_top {
                overhang_zs_mm.push(lz / sc * 1000.0);
                max_pocket_gap_mm = max_pocket_gap_mm.max((hits[1].0 - hits[0].0) * 1000.0);
            }
        }
    }
    let hood_overhang_mm = if overhang_zs_mm.len() >= 2 {
        overhang_zs_mm[overhang_zs_mm.len() - 1] - overhang_zs_mm[0]
    } else {
        0.0
    };

    // Measure distinct convex clitoral glans dome width just posterior to the overhanging hood lip.
    let hood_lip_lz_m = overhang_zs_mm
        .first()
        .copied()
        .unwrap_or(28.0)
        / 1000.0;
    let mut glans_pts: Vec<(f32, f32)> = Vec::new();
    for &p in &f_rest.positions {
        let rel = p - pf;
        let lx = rel.x / sc;
        let lz = rel.dot(z_ax) / sc;
        let h = rel.dot(out_ax) / sc;
        if lx.abs() <= 0.006 && (lz - (hood_lip_lz_m - 0.005)).abs() <= 0.006 {
            glans_pts.push((lx, h));
        }
    }
    let glans_peak_h = glans_pts
        .iter()
        .filter(|(lx, _)| lx.abs() <= 0.002)
        .map(|(_, h)| *h)
        .fold(f32::NEG_INFINITY, f32::max);
    let glans_base_h = glans_pts
        .iter()
        .filter(|(lx, _)| lx.abs() >= 0.0032 && lx.abs() <= 0.0055)
        .map(|(_, h)| *h)
        .fold(f32::INFINITY, f32::min);
    let glans_half_thresh = glans_base_h + 0.35 * (glans_peak_h - glans_base_h);
    let mut glans_min_x = f32::INFINITY;
    let mut glans_max_x = f32::NEG_INFINITY;
    for &(lx, h) in &glans_pts {
        if h >= glans_half_thresh && lx.abs() <= 0.0045 {
            glans_min_x = glans_min_x.min(lx);
            glans_max_x = glans_max_x.max(lx);
        }
    }
    let glans_width_mm = if glans_max_x > glans_min_x {
        (glans_max_x - glans_min_x) * 1000.0
    } else {
        0.0
    };

    // -------------------------------------------------------------------------
    // 2. TRANSVERSE ANATOMICAL SUB-STRUCTURE SEPARATION GATE (BOTH L & R!)
    //    Verify: Outer Labia Majora Peak -> Interlabial Sulcus Valley (>= 3.0 mm drop)
    //            -> Labia Minora Fold Peak (>= 3.0 mm rise) -> Vestibular Recess!
    // -------------------------------------------------------------------------
    // Measure outer labia majora width across the full rounded cushion (`n · out_ax > -0.20`,
    // since the outer lateral roll curves smoothly to a horizontal tangent at `±32–35 mm`),
    // and measure upward-facing peaks & sulcus trough (`n · out_ax >= 0.12`).
    let measure_side_profile = |h_mesh: &GrownHuman, sign: f32| -> (f32, f32, f32, f32, f32) {
        // Measure cross-sectional peaks/valleys within a narrow mid-vulvar transverse
        // slice (`lz ∈ [-5, +2 mm]`) so longitudinal slope along `z_ax` does not inflate
        // sulcus drop or minora rise; measure adult outer majora width across `lz ∈ [-12, +8 mm]`.
        let mut majora_h = f32::NEG_INFINITY;
        let mut majora_outer_x = 0.0f32;
        let mut sulcus_h = f32::INFINITY;
        let mut minora_h = f32::NEG_INFINITY;
        let mut vest_h = f32::INFINITY;

        for (vi, &p) in h_mesh.positions.iter().enumerate() {
            let rel = p - pf;
            let sx = (rel.x * sign) / sc;
            let lz = rel.dot(z_ax) / sc;
            let h = rel.dot(out_ax) / sc;
            let dy = (p.y - pf.y) / sc;
            let n_v = h_mesh.normals[vi];
            if !(-0.012..=0.008).contains(&lz) || h < -0.025 || h > 0.045 || dy > 0.045 || dy < -0.026 {
                continue;
            }
            if (0.0155..=0.038).contains(&sx) && n_v.dot(out_ax) > -0.25 && h > -0.012 {
                majora_outer_x = majora_outer_x.max(sx);
            }
            if !(-0.005..=0.002).contains(&lz) || n_v.dot(out_ax) < 0.12 {
                continue;
            }
            if (0.0155..=0.0260).contains(&sx) && h > majora_h {
                majora_h = h;
            }
            if (0.0095..=0.0150).contains(&sx) {
                sulcus_h = sulcus_h.min(h);
            }
            if (0.0045..=0.0095).contains(&sx) {
                minora_h = minora_h.max(h);
            }
            if (-0.001..=0.0042).contains(&sx) {
                vest_h = vest_h.min(h);
            }
        }
        (
            majora_h * 1000.0,
            sulcus_h * 1000.0,
            minora_h * 1000.0,
            vest_h * 1000.0,
            majora_outer_x * 1000.0,
        )
    };

    let (l_maj, l_sul, l_min, l_vest, l_outer_x) = measure_side_profile(&f_peak, 1.0);
    let (r_maj, r_sul, r_min, r_vest, r_outer_x) = measure_side_profile(&f_peak, -1.0);
    let l_sulcus_drop = l_maj - l_sul;
    let r_sulcus_drop = r_maj - r_sul;
    let l_minora_rise = l_min - l_sul;
    let r_minora_rise = r_min - r_sul;
    let majora_width_mm = l_outer_x + r_outer_x;

    // -------------------------------------------------------------------------
    // 3. URETHRAL MEATUS & SKENE'S PARAURETHRAL CUSHION LANDMARK GATE
    //    Between glans and introitus (`lz ∈ [0.004, 0.018]`), midline urethral meatus
    //    dips below bilateral 5 & 7 o'clock Skene's cushions (`|x| ∈ [2.0, 4.5 mm]`).
    // -------------------------------------------------------------------------
    let mut urethra_mid_min = f32::INFINITY;
    let mut skene_lat_max = f32::NEG_INFINITY;
    for &p in &f_peak.positions {
        let rel = p - pf;
        let ax = rel.x.abs() / sc;
        let lz = rel.dot(z_ax) / sc;
        let h = rel.dot(out_ax) / sc;
        let dy = (p.y - pf.y) / sc;
        if (0.004..=0.022).contains(&lz) && h > -0.025 && h < 0.040 && dy > -0.035 && dy < 0.045 {
            if ax <= 0.0015 {
                urethra_mid_min = urethra_mid_min.min(h);
            } else if (0.0020..=0.0048).contains(&ax) {
                skene_lat_max = skene_lat_max.max(h);
            }
        }
    }
    let skene_relief_mm = (skene_lat_max - urethra_mid_min) * 1000.0;

    // -------------------------------------------------------------------------
    // 4. HART'S LINE MUCOSAL MASK SEPARATION GATE
    //    Outer labia majora (`|x| >= 14 mm`) stays 100% cutaneous (`Body`),
    //    while inner vestibule/medial minora (`|x| <= 4.5 mm`) is `PelvicMucosa`!
    // -------------------------------------------------------------------------
    let mut outer_majora_mucosa = 0usize;
    let mut inner_vest_mucosa = 0usize;
    let mut inner_vest_total = 0usize;
    for (i, &p) in f_peak.positions.iter().enumerate() {
        let rel = p - pf;
        let ax = rel.x.abs() / sc;
        let lz = rel.dot(z_ax) / sc;
        if (-0.018..=0.018).contains(&lz) {
            if (0.014..=0.036).contains(&ax)
                && f_peak.skin_masks[i].chart == SkinChartRegion::PelvicMucosa
            {
                outer_majora_mucosa += 1;
            }
            if ax <= 0.0045 {
                inner_vest_total += 1;
                if f_peak.skin_masks[i].chart == SkinChartRegion::PelvicMucosa {
                    inner_vest_mucosa += 1;
                }
            }
        }
    }

    eprintln!(
        "[WB3-ANATOMY] hood_overhang={hood_overhang_mm:.2}mm (gap={max_pocket_gap_mm:.2}mm) | glans_w={glans_width_mm:.2}mm | majora_w={majora_width_mm:.1}mm | L: drop={l_sulcus_drop:.2}mm rise={l_minora_rise:.2}mm vest={l_vest:.2}mm | R: drop={r_sulcus_drop:.2}mm rise={r_minora_rise:.2}mm | skene_relief={skene_relief_mm:.2}mm | harts: outer_muc={outer_majora_mucosa} inner_muc={inner_vest_mucosa}/{inner_vest_total}"
    );

    assert!(
        hood_overhang_mm >= 2.5,
        "expected true 3D overhanging clitoral hood recess >= 2.5 mm, got {hood_overhang_mm:.2} mm"
    );
    assert!(
        (4.0..=7.0).contains(&glans_width_mm),
        "expected clitoral glans dome width in [4.0, 7.0] mm, got {glans_width_mm:.2} mm"
    );
    assert!(
        majora_width_mm >= 55.0,
        "expected adult outer labia majora width >= 55 mm, got {majora_width_mm:.1} mm"
    );
    assert!(
        l_sulcus_drop >= 3.0 && r_sulcus_drop >= 3.0,
        "expected interlabial sulcus drop >= 3.0 mm on both sides, got L={l_sulcus_drop:.2} R={r_sulcus_drop:.2}"
    );
    assert!(
        l_minora_rise >= 3.0 && r_minora_rise >= 3.0,
        "expected distinct 3D labia minora fold peak >= 3.0 mm above sulcus on both sides, got L={l_minora_rise:.2} R={r_minora_rise:.2}"
    );
    assert!(
        l_vest < l_min - 2.0 && r_vest < r_min - 2.0,
        "expected vestibular recess cleanly below labia minora crest"
    );
    assert!(
        skene_relief_mm >= 1.5,
        "expected urethral meatus dimple flanked by Skene's cushion (>= 1.5 mm), got {skene_relief_mm:.2} mm"
    );
    assert_eq!(
        outer_majora_mucosa, 0,
        "Hart's line violation: outer labia majora must stay 100% cutaneous skin"
    );
    assert!(
        inner_vest_total > 20 && inner_vest_mucosa * 100 / inner_vest_total >= 75,
        "Hart's line violation: inner vestibule must be PelvicMucosa ({inner_vest_mucosa}/{inner_vest_total})"
    );
}

#[test]
fn wb1_wb3_female_all_7_poses_stress_and_fidelity_gate() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();

    let f_rest = basis.build_archetype(
        cage,
        Archetype::SlimAthleticFemale,
        true,
        &female_drive(0.0, 0.0),
        &opts,
    );
    let f_peak = basis.build_archetype(
        cage,
        Archetype::SlimAthleticFemale,
        true,
        &female_drive(0.86, 0.12),
        &opts,
    );
    let f_pf = basis.build_archetype(
        cage,
        Archetype::SlimAthleticFemale,
        true,
        &female_drive(0.86, 1.0),
        &opts,
    );

    let poses = standard_pelvis_stress_poses();
    let mut worst_dih = 0.0f32;
    let mut worst_stretch = 0.0f32;

    for (state_lbl, h) in [("Rest", &f_rest), ("Peak", &f_peak)] {
        let q0 = evaluate_pelvis_qa(h, None);
        assert_eq!(q0.boundary_edges, 0, "{state_lbl} Rest boundary");
        assert_eq!(q0.non_manifold_edges, 0, "{state_lbl} Rest non_manifold");
        assert_eq!(q0.inverted_triangles, 0, "{state_lbl} Rest inv");
        assert_eq!(q0.self_intersections, 0, "{state_lbl} Rest self_ix");
        assert!(
            q0.max_dihedral_deg <= 76.0,
            "{state_lbl} Rest max_dih={:.2} > 76.0",
            q0.max_dihedral_deg
        );
        worst_dih = worst_dih.max(q0.max_dihedral_deg);
        worst_stretch = worst_stretch.max(q0.max_stretch);

        for (pname, pose) in &poses {
            let q = evaluate_pelvis_qa(h, Some(pose));
            assert_eq!(q.inverted_triangles, 0, "{state_lbl} {pname} inv={}", q.inverted_triangles);
            assert_eq!(q.self_intersections, 0, "{state_lbl} {pname} self_ix={}", q.self_intersections);
            assert!(
                q.max_dihedral_deg <= 76.0,
                "{state_lbl} {pname} max_dih={:.2} > 76.0",
                q.max_dihedral_deg
            );
            assert!(
                q.max_stretch <= 3.40,
                "{state_lbl} {pname} max_stretch={:.3} > 3.40",
                q.max_stretch
            );
            worst_dih = worst_dih.max(q.max_dihedral_deg);
            worst_stretch = worst_stretch.max(q.max_stretch);
        }
    }

    let fid = evaluate_pelvis_fidelity(PelvicAnatomyKind::Female, &f_rest, &f_peak, &f_pf);
    eprintln!(
        "[WB13-FIDELITY] worst_dih={worst_dih:.2}deg worst_stretch={worst_stretch:.3} | majora_relief={:.2}mm bow={:.2}mm introitus_depth={:.2}mm pf_lift={:.2}mm anal_spoke={:.4}mm strict_fid={}",
        fid.majora_relief_mm,
        fid.defects.female_majora_teardrop_bow_mm,
        fid.introitus_recess_depth_mm,
        fid.pf_lift_displacement_mm,
        fid.defects.female_anal_spoke_amp_mm,
        fid.passes_strict_fidelity_gate()
    );

    assert!(
        fid.majora_relief_mm >= 10.0,
        "majora_relief_mm={:.2} < 10.0",
        fid.majora_relief_mm
    );
    assert!(
        fid.defects.female_majora_teardrop_bow_mm >= 2.0,
        "majora_bow={:.2} < 2.0",
        fid.defects.female_majora_teardrop_bow_mm
    );
    assert!(
        fid.defects.female_anal_spoke_amp_mm <= 0.08,
        "anal_spoke={:.4} > 0.08",
        fid.defects.female_anal_spoke_amp_mm
    );
    assert!(
        fid.defects.worst_max_stretch <= 3.40,
        "fidelity worst_max_stretch={:.3} > 3.40",
        fid.defects.worst_max_stretch
    );
    assert!(fid.passes_strict_fidelity_gate(), "fidelity gate failed: {fid:?}");
}
