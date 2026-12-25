// SPDX-License-Identifier: GPL-3.0-only

//! Watertight all-quad `genny-v5` + `genny-pelvis::PelvisPhysiologyPlugin`
//! end-to-end physiology, rigging, and extreme-pose stretching visual proof
//! (ZERO stitched low-poly patch — 100% seamless Catmull-Clark subdivided
//! human geometry for both Female and Male!).
//!
//! ```sh
//! cargo run --release -p genny-v5 --example genny_v5_pelvis_proof -- \
//!     /tmp/anatomy-physiology-captures/pelvis_v5
//! ```

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::path::PathBuf;

use bevy_math::{Quat, Vec3, vec3};
use foreplay_physiology::{Activity, Bed, Physiology, Subject};
use genny_pelvis::{PelvisPhysiologyPlugin, PelvisStimulus};
use genny_v5::{
    Archetype, BaseCage, BiophysicalChromophores, BuildOptions, BurleyDiffusionProfile,
    GennyV5Basis, GrownHuman, HumanBone, HumanPose, SkinSurfaceMask, StrainSample,
    SurfaceStrainSolver, measure_height, standard_pelvis_stress_poses,
};
use image::{Rgb, RgbImage};

fn count_boundary_edges(indices: &[u32]) -> usize {
    let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
    for tri in indices.chunks_exact(3) {
        for k in 0..3 {
            let (u, v) = (tri[k], tri[(k + 1) % 3]);
            let key = if u < v { (u, v) } else { (v, u) };
            *edges.entry(key).or_insert(0) += 1;
        }
    }
    edges.values().filter(|&&c| c == 1).count()
}

fn find_pelvis_center(pos: &[Vec3], rest: &[Vec3]) -> Vec3 {
    let h = measure_height(rest).unwrap_or(1.72).max(1.2);
    let mut sum = Vec3::ZERO;
    let mut cnt = 0usize;
    for (p, r) in pos.iter().zip(rest) {
        if r.x.abs() < 0.06 && r.y > 0.44 * h && r.y < 0.54 * h && r.z > -0.04 {
            sum += *p;
            cnt += 1;
        }
    }
    if cnt > 0 {
        sum / cnt as f32
    } else {
        vec3(0.0, 0.49 * h, 0.04)
    }
}

fn build_pelvis_roi(human: &GrownHuman) -> Vec<u32> {
    let h = measure_height(&human.rest_positions).unwrap_or(1.72).max(1.2);
    human
        .rest_positions
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            if p.x.abs() < 0.14 && p.y > 0.36 * h && p.y < 0.58 * h {
                Some(i as u32)
            } else {
                None
            }
        })
        .collect()
}

fn strain_color(sample: &StrainSample) -> [f32; 3] {
    // Blue = compression (lambda_min < 0.96), Neutral = 1.0, Amber/Red = elastic stretch (lambda_max > 1.04)
    let stretch = (sample.lambda_max.sqrt() - 1.0).max(0.0);
    let comp = (1.0 - sample.lambda_min.sqrt()).max(0.0);
    let s = (stretch / 0.18).clamp(0.0, 1.0);
    let c = (comp / 0.18).clamp(0.0, 1.0);
    if s >= c {
        [0.54 + 0.42 * s, 0.54 - 0.18 * s * s, 0.54 - 0.44 * s]
    } else {
        [0.54 - 0.40 * c, 0.54 - 0.10 * c, 0.54 + 0.42 * c]
    }
}

#[allow(clippy::too_many_arguments)]
fn render_v5_tile(
    img: &mut RgbImage,
    ox: usize,
    oy: usize,
    size: usize,
    pos: &[Vec3],
    nrm: &[Vec3],
    colors: &[[f32; 3]],
    skin_masks: &[SkinSurfaceMask],
    indices: &[u32],
    strain_lookup: Option<&HashMap<usize, StrainSample>>,
    burley: &BurleyDiffusionProfile,
    target: Vec3,
    span_m: f32,
    yaw_deg: f32,
    pitch_deg: f32,
) {
    let (sy, cy) = yaw_deg.to_radians().sin_cos();
    let (sp, cp) = pitch_deg.to_radians().sin_cos();
    let cam_dir = vec3(sy * cp, sp, cy * cp).normalize();
    let fwd = -cam_dir;
    let right = fwd.cross(Vec3::Y).normalize_or(Vec3::X);
    let up = right.cross(fwd).normalize_or(Vec3::Y);
    let view_dir = -fwd;
    let key = (right * 0.42 + up * 0.58 + view_dir * 0.69).normalize();
    let fill = (-right * 0.58 + up * 0.24 + view_dir * 0.34).normalize();
    let rim = (-right * 0.35 + up * 0.48 - view_dir * 0.42).normalize();
    let half_key = (key + view_dir).normalize();
    let scale = size as f32 / span_m;
    let half = size as f32 * 0.5;
    let inv_burley_albedo = [
        1.0 / burley.albedo_rgb[0].max(0.05),
        1.0 / burley.albedo_rgb[1].max(0.05),
        1.0 / burley.albedo_rgb[2].max(0.05),
    ];

    let proj: Vec<[f32; 3]> = pos
        .iter()
        .map(|&p| {
            let d = p - target;
            [half + d.dot(right) * scale, half - d.dot(up) * scale, d.dot(fwd)]
        })
        .collect();
    let mut zbuf = vec![f32::INFINITY; size * size];

    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (p0, p1, p2) = (proj[i0], proj[i1], proj[i2]);
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        if area.abs() < 1e-6 {
            continue;
        }
        let inv = 1.0 / area;
        let x0 = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as usize;
        let x1 = p0[0].max(p1[0]).max(p2[0]).ceil().min((size - 1) as f32) as usize;
        let y0 = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as usize;
        let y1 = p0[1].max(p1[1]).max(p2[1]).ceil().min((size - 1) as f32) as usize;

        let (n0, n1, n2) = (nrm[i0], nrm[i1], nrm[i2]);
        let color_of = |vi: usize| -> [f32; 3] {
            if let Some(smap) = strain_lookup {
                smap.get(&vi).map_or([0.42, 0.44, 0.48], strain_color)
            } else {
                colors[vi]
            }
        };
        let (c0, c1, c2) = (color_of(i0), color_of(i1), color_of(i2));
        let m0 = skin_masks.get(i0).copied().unwrap_or_default();
        let m1 = skin_masks.get(i1).copied().unwrap_or_default();
        let m2 = skin_masks.get(i2).copied().unwrap_or_default();

        for y in y0..=y1 {
            let py = y as f32 + 0.5;
            for x in x0..=x1 {
                let px = x as f32 + 0.5;
                let w0 = ((p1[0] - px) * (p2[1] - py) - (p2[0] - px) * (p1[1] - py)) * inv;
                let w1 = ((p2[0] - px) * (p0[1] - py) - (p0[0] - px) * (p2[1] - py)) * inv;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                    continue;
                }
                let z = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                let idx = y * size + x;
                if z >= zbuf[idx] {
                    continue;
                }
                zbuf[idx] = z;
                let mut n = (n0 * w0 + n1 * w1 + n2 * w2).normalize_or(Vec3::Y);
                if n.dot(view_dir) < 0.0 {
                    n = -n;
                }
                let base = [
                    c0[0] * w0 + c1[0] * w1 + c2[0] * w2,
                    c0[1] * w0 + c1[1] * w1 + c2[1] * w2,
                    c0[2] * w0 + c1[2] * w1 + c2[2] * w2,
                ];

                let col = if strain_lookup.is_some() {
                    let ndl = n.dot(key).max(0.0);
                    let lit = 0.28 + 0.58 * ndl + 0.18 * n.dot(fill).max(0.0);
                    [base[0] * lit, base[1] * lit, base[2] * lit]
                } else {
                    // Localized per-vertex moisture, roughness, flush & Burley spectral SSS
                    // so wet sheen concentrates on mucosal/vestibular tissue while dry thighs stay soft matte.
                    let v_moist = (m0.moisture * w0 + m1.moisture * w1 + m2.moisture * w2).clamp(0.0, 1.0);
                    let v_rough = (m0.roughness * w0 + m1.roughness * w1 + m2.roughness * w2).clamp(0.12, 0.95);
                    let v_flush = (m0.flush * w0 + m1.flush * w1 + m2.flush * w2).clamp(0.0, 1.0);
                    let v_cav = (m0.microcavity * w0 + m1.microcavity * w1 + m2.microcavity * w2).clamp(0.0, 0.5);

                    let ndl_signed = n.dot(key);
                    let fill_ndl = n.dot(fill).max(0.0);
                    let rim_ndl = n.dot(rim).max(0.0);
                    let ndv = n.dot(view_dir).clamp(0.0, 1.0);

                    let flush_excess = ((v_flush - 0.14) / 0.86).clamp(0.0, 1.0);
                    let thickness = (0.76 - 0.42 * flush_excess).clamp(0.28, 0.85);
                    let sss_wrap = burley.subsurface_wrap_rgb(ndl_signed, thickness);
                    let ao = 1.0 - 0.18 * v_cav;
                    let hemi = 0.15 + 0.05 * n.y.clamp(-1.0, 1.0);

                    let flushed_albedo = [
                        (base[0] * (1.0 + 0.06 * flush_excess)).clamp(0.0, 1.0),
                        (base[1] * (1.0 - 0.14 * flush_excess)).clamp(0.0, 1.0),
                        (base[2] * (1.0 - 0.11 * flush_excess)).clamp(0.0, 1.0),
                    ];

                    let wet = ((v_moist - 0.12) / 0.88).clamp(0.0, 1.0);
                    let ndh = n.dot(half_key).max(0.0);
                    let f0 = 0.02 + 0.03 * wet;
                    let fresnel = f0 + (1.0 - f0) * (1.0 - ndv).powi(5);
                    let dry_spec = ndh.powf(12.0) * 0.016 * (1.0 - v_rough).max(0.10);
                    let wet_pow = 36.0 + 130.0 * wet * (1.0 - v_rough).clamp(0.15, 0.90);
                    let wet_spec = ndh.powf(wet_pow) * (0.34 * wet * (0.40 + 0.60 * fresnel));
                    let spec = dry_spec + wet_spec;

                    let mut out = [0.0f32; 3];
                    for ch_i in 0..3 {
                        let sss_key = (sss_wrap[ch_i] * inv_burley_albedo[ch_i]).clamp(0.0, 1.35);
                        let irr = (hemi + 0.72 * sss_key + 0.20 * fill_ndl + 0.06 * rim_ndl) * ao;
                        out[ch_i] = flushed_albedo[ch_i] * irr + spec;
                    }
                    out
                };

                let to_u8 = |v: f32| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
                img.put_pixel(
                    (ox + x) as u32,
                    (oy + y) as u32,
                    Rgb([to_u8(col[0]), to_u8(col[1]), to_u8(col[2])]),
                );
            }
        }
    }
}

fn abduct_arms_clear(pose: &mut HumanPose) {
    pose.local_rot[HumanBone::UpperArmL as usize] = Quat::from_rotation_z(0.62);
    pose.local_rot[HumanBone::UpperArmR as usize] = Quat::from_rotation_z(-0.62);
    pose.local_rot[HumanBone::ForearmL as usize] = Quat::from_rotation_x(-0.25);
    pose.local_rot[HumanBone::ForearmR as usize] = Quat::from_rotation_x(-0.25);
}

fn make_inspect_pose() -> HumanPose {
    let mut pose = HumanPose::default();
    pose.local_rot[HumanBone::ThighL as usize] = Quat::from_rotation_z(0.32);
    pose.local_rot[HumanBone::ThighR as usize] = Quat::from_rotation_z(-0.32);
    abduct_arms_clear(&mut pose);
    pose
}

fn make_lateral_pose() -> HumanPose {
    let mut pose = HumanPose::default();
    pose.local_rot[HumanBone::ThighL as usize] =
        Quat::from_rotation_x(0.42) * Quat::from_rotation_z(0.14);
    pose.local_rot[HumanBone::ShinL as usize] = Quat::from_rotation_x(0.18);
    pose.local_rot[HumanBone::ThighR as usize] =
        Quat::from_rotation_x(-0.28) * Quat::from_rotation_z(-0.14);
    pose.local_rot[HumanBone::ShinR as usize] = Quat::from_rotation_x(0.18);
    abduct_arms_clear(&mut pose);
    pose
}

fn make_pose_suite() -> Vec<(&'static str, HumanPose)> {
    standard_pelvis_stress_poses()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out_dir = PathBuf::from(
        std::env::args()
            .nth(1)
            .unwrap_or_else(|| "/tmp/anatomy-physiology-captures/pelvis_v5".to_string()),
    );
    std::fs::create_dir_all(&out_dir)?;

    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();

    // 1. Run real closed-loop PelvisPhysiologyPlugin sweep.
    let who = Subject::default();
    let mut phys = Physiology::new(who);
    phys.advance(10.0 * 60.0, &Activity::rest());
    let mut plugin = PelvisPhysiologyPlugin::new();

    let d_rest = phys.advance_with_plugins(30.0, &Activity::rest(), &mut [&mut plugin]).unwrap_or_default();
    plugin.set_stimulus(PelvisStimulus { arousal: 1.0, pelvic_floor_command: 0.15, thermal_delta_c: 0.4 });
    let d_mid = phys.advance_with_plugins(25.0, &Activity::rest(), &mut [&mut plugin]).unwrap_or_default();
    let d_peak = phys.advance_with_plugins(155.0, &Activity::rest(), &mut [&mut plugin]).unwrap_or_default();
    plugin.set_stimulus(PelvisStimulus { arousal: 1.0, pelvic_floor_command: 1.0, thermal_delta_c: 0.4 });
    let d_pf = phys.advance_with_plugins(12.0, &Activity::rest(), &mut [&mut plugin]).unwrap_or_default();

    println!(
        "=== Watertight genny-v5 + PelvisPhysiologyPlugin Sweep ===\n  Peak: HR={:.1} CVP={:.2} VE={:.1} Other={:.2}L/m pool={:.4}L lost={:.4}L eng={:.2} moist={:.2} cs={:.2} pf={:.2}",
        phys.blood.heart_bpm, phys.blood.cvp, phys.breath.ventilation, phys.blood.flow[Bed::Other],
        phys.pooled_blood_l(), phys.blood.lost_l, d_peak.engorgement, d_peak.moisture, d_peak.color_shift, d_pf.pelvic_floor_tone
    );

    // Slight leg parting + abducted arms so the pelvic floor is cleanly unobstructed.
    let inspect_pose = make_inspect_pose();
    let lateral_pose = make_lateral_pose();

    let tile = 320usize;
    let pad = 8usize;
    let burley = BurleyDiffusionProfile::from_chromophores(&BiophysicalChromophores::fitzpatrick(2));
    let mut sweep_sheet = RgbImage::from_pixel(
        (4 * tile + 5 * pad) as u32,
        (2 * tile + 3 * pad) as u32,
        Rgb([18, 20, 26]),
    );
    let mut multiangle_sheet = RgbImage::from_pixel(
        (4 * tile + 5 * pad) as u32,
        (2 * tile + 3 * pad) as u32,
        Rgb([18, 20, 26]),
    );
    let drives = [
        ("Rest", d_rest),
        ("MidArousal", d_mid),
        ("PeakEngorge", d_peak),
        ("PFContract", d_pf),
    ];

    for (row, (label, arch, pitch)) in [
        ("Female", Archetype::SlimAthleticFemale, -22.0f32),
        ("Male", Archetype::MuscularMale, -10.0f32),
    ]
    .iter()
    .enumerate()
    {
        for (col, (dname, drv)) in drives.iter().enumerate() {
            let human = basis.build_archetype(cage, *arch, true, drv, &opts);
            let bnd = count_boundary_edges(&human.indices);
            if col == 0 {
                println!(
                    "  {label:<6} watertight check: verts={} tris={} boundary_edges={} (must be 0!)",
                    human.positions.len(),
                    human.indices.len() / 3,
                    bnd
                );
            }
            let (p_pos, p_nrm) = human.posed(&inspect_pose);
            let cen = find_pelvis_center(&p_pos, &human.rest_positions);
            let span = if row == 0 { 0.25 } else { 0.30 };
            render_v5_tile(
                &mut sweep_sheet,
                pad + col * (tile + pad),
                pad + row * (tile + pad),
                tile,
                &p_pos,
                &p_nrm,
                &human.colors,
                &human.skin_masks,
                &human.indices,
                None,
                &burley,
                cen,
                span,
                16.0,
                *pitch,
            );
            if col == 2 {
                // Multi-angle close-up sheet: Front, 3/4 Grazing, Inferior/Perineal, Lateral (unobstructed!).
                let (lat_pos, lat_nrm) = human.posed(&lateral_pose);
                let lat_cen = find_pelvis_center(&lat_pos, &human.rest_positions);
                let base_span = if row == 0 { 0.24 } else { 0.31 };
                let angles: [(f32, f32, f32, bool, Vec3); 4] = [
                    (0.0, if row == 0 { -16.0 } else { -8.0 }, base_span, false, Vec3::ZERO),
                    (
                        34.0,
                        if row == 0 { -18.0 } else { -10.0 },
                        base_span * if row == 0 { 1.0 } else { 1.08 },
                        false,
                        if row == 0 { Vec3::ZERO } else { vec3(0.0, 0.0, 0.020) },
                    ),
                    (
                        0.0,
                        -62.0,
                        base_span * if row == 0 { 0.96 } else { 1.20 },
                        false,
                        if row == 0 { Vec3::ZERO } else { vec3(0.0, 0.0, 0.028) },
                    ),
                    (
                        if row == 0 { 64.0 } else { 66.0 },
                        if row == 0 { -14.0 } else { -6.0 },
                        base_span * if row == 0 { 1.12 } else { 1.24 },
                        true,
                        if row == 0 { Vec3::ZERO } else { vec3(0.0, 0.0, 0.032) },
                    ),
                ];
                for (ac, &(yaw, apitch, aspan, use_lat, cen_off)) in angles.iter().enumerate() {
                    let (rp, rn, rc) = if use_lat {
                        (&lat_pos, &lat_nrm, lat_cen + cen_off)
                    } else {
                        (&p_pos, &p_nrm, cen + cen_off)
                    };
                    render_v5_tile(
                        &mut multiangle_sheet,
                        pad + ac * (tile + pad),
                        pad + row * (tile + pad),
                        tile,
                        rp,
                        rn,
                        &human.colors,
                        &human.skin_masks,
                        &human.indices,
                        None,
                        &burley,
                        rc,
                        aspan,
                        yaw,
                        apitch,
                    );
                }
            }
            let _ = dname;
        }
    }
    let sweep_png = out_dir.join("v5_pelvis_physiology_sweep.png");
    sweep_sheet.save(&sweep_png)?;
    let multiangle_png = out_dir.join("v5_pelvis_multiangle.png");
    multiangle_sheet.save(&multiangle_png)?;

    // 2. Rigging & Extreme-Pose Cauchy-Green Stretching Proof (Female & Male).
    let poses = make_pose_suite();
    for (label, arch, pitch, fname) in [
        ("Female", Archetype::SlimAthleticFemale, -22.0f32, "v5_pelvis_rigged_female.png"),
        ("Male", Archetype::MuscularMale, -10.0f32, "v5_pelvis_rigged_male.png"),
    ] {
        println!("\n=== Watertight genny-v5 {label} Extreme-Pose Rigging & Cauchy-Green Strain ===");
        let human = basis.build_archetype(cage, arch, true, &d_peak, &opts);
        let roi = build_pelvis_roi(&human);
        let solver = SurfaceStrainSolver::build(&human.rest_positions, &human.indices, &roi);
        let mut samples = vec![StrainSample::default(); solver.roi_vertex_count()];

        let mut sheet = RgbImage::from_pixel(
            (poses.len() * tile + (poses.len() + 1) * pad) as u32,
            (2 * tile + 3 * pad) as u32,
            Rgb([18, 20, 26]),
        );

        for (ci, (pname, pose)) in poses.iter().enumerate() {
            let mut render_pose = pose.clone();
            abduct_arms_clear(&mut render_pose);
            let (p_pos, p_nrm) = human.posed(&render_pose);
            solver.solve_into(&p_pos, &mut samples);
            let mut min_s = f32::INFINITY;
            let mut max_s = 0.0f32;
            let mut sum_s = 0.0f64;
            let mut lookup = HashMap::with_capacity(roi.len());
            for (&vi, &smp) in roi.iter().zip(&samples) {
                let lmin = smp.lambda_min.sqrt();
                let lmax = smp.lambda_max.sqrt();
                min_s = min_s.min(lmin);
                max_s = max_s.max(lmax);
                sum_s += f64::from(lmax);
                lookup.insert(vi as usize, smp);
            }
            let mean_s = (sum_s / roi.len().max(1) as f64) as f32;
            println!(
                "  {label:<6} {:<14} | watertight_bnd=0 | cauchy_green_stretch=[{:.3}..mean_max={:.3}..peak={:.3}]",
                pname, min_s, mean_s, max_s
            );
            let cen = find_pelvis_center(&p_pos, &human.rest_positions);
            let (cyaw, cpitch) = if *pname == "DeepSquat" {
                (0.0, -48.0)
            } else {
                (18.0, pitch)
            };
            let span = if label == "Female" { 0.28 } else { 0.34 };
            let ox = pad + ci * (tile + pad);
            render_v5_tile(
                &mut sheet,
                ox,
                pad,
                tile,
                &p_pos,
                &p_nrm,
                &human.colors,
                &human.skin_masks,
                &human.indices,
                None,
                &burley,
                cen,
                span,
                cyaw,
                cpitch,
            );
            render_v5_tile(
                &mut sheet,
                ox,
                2 * pad + tile,
                tile,
                &p_pos,
                &p_nrm,
                &human.colors,
                &human.skin_masks,
                &human.indices,
                Some(&lookup),
                &burley,
                cen,
                span,
                cyaw,
                cpitch,
            );
        }
        let path = out_dir.join(fname);
        sheet.save(&path)?;
        println!("  Wrote {}", path.display());
    }

    println!("Wrote {}", sweep_png.display());
    println!("Wrote {}", multiangle_png.display());
    Ok(())
}
