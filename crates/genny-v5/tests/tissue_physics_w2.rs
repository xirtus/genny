// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use std::hint::black_box;
use std::time::Instant;

use bevy_math::{Quat, Vec3, vec3};
use foreplay_physiology::plugin::PelvicTissueDrive;
use genny_v5::tissue_physics::{
    CheekJiggleDynamics, KelvinletBrush, KelvinletKind, StrainSample, SurfaceStrainSolver,
    apply_kelvinlets_into, cheek_compression_bulge, eval_kelvinlet,
};
use genny_v5::{
    Archetype, BaseCage, BuildOptions, FacialLandmarks, FacialMuscleRig, GennyV5Basis, GrownHuman,
    MUSCLE_COUNT, SkinChartRegion, face_ch as ch,
};

fn build_female_human() -> GrownHuman {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();
    let drive = PelvicTissueDrive::default();
    basis.build_archetype(cage, Archetype::SlimAthleticFemale, false, &drive, &opts)
}

#[test]
fn kelvinlet_finiteness_decay_linearity_symmetry_and_nan_safety() {
    let center = vec3(0.03, -0.02, 0.08);
    let f1 = vec3(1.2, -0.4, 0.7);
    let f2 = vec3(-0.3, 0.9, 0.2);

    let grab1 = KelvinletBrush {
        center,
        radius: 0.04,
        shear_modulus: 1000.0,
        poisson: 0.45,
        kind: KelvinletKind::Grab { force: f1 },
    };
    let grab2 = KelvinletBrush {
        center,
        radius: 0.04,
        shear_modulus: 1000.0,
        poisson: 0.45,
        kind: KelvinletKind::Grab { force: f2 },
    };
    let grab_sum = KelvinletBrush {
        center,
        radius: 0.04,
        shear_modulus: 1000.0,
        poisson: 0.45,
        kind: KelvinletKind::Grab { force: f1 + f2 },
    };
    let grab_double = KelvinletBrush {
        center,
        radius: 0.04,
        shear_modulus: 1000.0,
        poisson: 0.45,
        kind: KelvinletKind::Grab { force: f1 * 2.0 },
    };

    // Finite at r == 0.
    let u0 = eval_kelvinlet(&grab1, center);
    assert!(u0.is_finite() && u0.length() > 0.0);

    // Exact linearity in force for Grab.
    for offset in [Vec3::ZERO, vec3(0.02, 0.01, -0.03), vec3(-0.1, 0.05, 0.08)] {
        let p = center + offset;
        let a = eval_kelvinlet(&grab1, p);
        let b = eval_kelvinlet(&grab2, p);
        let s = eval_kelvinlet(&grab_sum, p);
        let d = eval_kelvinlet(&grab_double, p);
        assert!((s - (a + b)).length() < 1e-6);
        assert!((d - a * 2.0).length() < 1e-6);
    }

    // Smooth monotonic decay for Grab (1/r), Scale (1/r^2), Pinch (1/r^4) far from center.
    let scale = KelvinletBrush {
        center,
        radius: 0.04,
        shear_modulus: 1000.0,
        poisson: 0.45,
        kind: KelvinletKind::Scale { strength: 1.0 },
    };
    let pinch = KelvinletBrush {
        center,
        radius: 0.04,
        shear_modulus: 1000.0,
        poisson: 0.45,
        kind: KelvinletKind::Pinch { strength: 1.0 },
    };

    // Finite and zero at r == 0 for radial Scale and Pinch.
    assert_eq!(eval_kelvinlet(&scale, center), Vec3::ZERO);
    assert_eq!(eval_kelvinlet(&pinch, center), Vec3::ZERO);

    let g_near = eval_kelvinlet(&grab1, center + vec3(0.5, 0.0, 0.0)).length();
    let g_far = eval_kelvinlet(&grab1, center + vec3(1.0, 0.0, 0.0)).length();
    let g_ratio = g_near / g_far;
    assert!(g_ratio > 1.9 && g_ratio < 2.1, "expected ~1/r Grab decay, got ratio {g_ratio}");

    let s_near = eval_kelvinlet(&scale, center + vec3(0.5, 0.0, 0.0)).length();
    let s_far = eval_kelvinlet(&scale, center + vec3(1.0, 0.0, 0.0)).length();
    let s_ratio = s_near / s_far;
    assert!(s_ratio > 3.8 && s_ratio < 4.2, "expected ~1/r^2 Scale decay, got ratio {s_ratio}");

    let p_near = eval_kelvinlet(&pinch, center + vec3(0.5, 0.0, 0.0)).length();
    let p_far = eval_kelvinlet(&pinch, center + vec3(1.0, 0.0, 0.0)).length();
    let p_ratio = p_near / p_far;
    assert!(p_ratio > 15.0 && p_ratio < 17.0, "expected ~1/r^4 Pinch decay, got ratio {p_ratio}");

    // Radial symmetry and sign check (Scale pushes outward, Pinch pulls inward).
    let dirs = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::Z,
        vec3(1.0, 1.0, 1.0).normalize(),
    ];
    let dist = 0.05;
    let ref_s_mag = eval_kelvinlet(&scale, center + dirs[0] * dist).length();
    let ref_p_mag = eval_kelvinlet(&pinch, center + dirs[0] * dist).length();
    for dir in dirs {
        let ds = eval_kelvinlet(&scale, center + dir * dist);
        let dp = eval_kelvinlet(&pinch, center + dir * dist);
        assert!(ds.dot(dir) > 0.0, "Scale must push outward");
        assert!(dp.dot(dir) < 0.0, "Pinch must pull inward");
        assert!((ds.length() - ref_s_mag).abs() < 1e-6);
        assert!((dp.length() - ref_p_mag).abs() < 1e-6);
    }

    // NaN / inf / zero-radius / negative-mu / out-of-range-poisson safety.
    let bad_brushes = [
        KelvinletBrush {
            center: vec3(f32::NAN, 0.0, 0.0),
            radius: 0.0,
            shear_modulus: -10.0,
            poisson: 0.9,
            kind: KelvinletKind::Grab { force: Vec3::X },
        },
        KelvinletBrush {
            center,
            radius: 0.0,
            shear_modulus: 0.0,
            poisson: -1.0,
            kind: KelvinletKind::Grab {
                force: vec3(f32::INFINITY, 0.0, 0.0),
            },
        },
        KelvinletBrush {
            center,
            radius: f32::NAN,
            shear_modulus: f32::NAN,
            poisson: f32::NAN,
            kind: KelvinletKind::Scale { strength: f32::NAN },
        },
        KelvinletBrush {
            center,
            radius: -0.05,
            shear_modulus: 100.0,
            poisson: 0.49,
            kind: KelvinletKind::Pinch { strength: 1.0 },
        },
    ];
    for b in &bad_brushes {
        assert!(eval_kelvinlet(b, center + vec3(0.01, 0.0, 0.0)).is_finite());
    }
    assert_eq!(eval_kelvinlet(&grab1, vec3(f32::NAN, 0.0, 0.0)), Vec3::ZERO);

    // apply_kelvinlets_into: empty brushes preserves rest verbatim; mismatched lengths are safe.
    let rest = vec![vec3(0.0, 0.0, 0.0), vec3(0.03, -0.02, 0.08), vec3(1.0, 2.0, 3.0)];
    let mut out = vec![vec3(99.0, 99.0, 99.0); 2];
    apply_kelvinlets_into(&[], &rest, &mut out);
    assert_eq!(&out[..], &rest[..2]);

    let mut out_full = vec![Vec3::ZERO; rest.len()];
    apply_kelvinlets_into(&[grab1, scale], &rest, &mut out_full);
    for (i, &p) in rest.iter().enumerate() {
        let expected = p + eval_kelvinlet(&grab1, p) + eval_kelvinlet(&scale, p);
        assert!((out_full[i] - expected).length() < 1e-6);
    }
    let snapshot = out_full.clone();
    for _ in 0..16 {
        apply_kelvinlets_into(&[grab1, scale], &rest, &mut out_full);
    }
    assert_eq!(out_full, snapshot);
}

#[test]
fn surface_strain_analytical_isotropic_uniaxial_and_degenerate() {
    // Unit quad in XY plane, rotated by 30 deg around Z to verify frame invariance.
    let rot = Quat::from_rotation_z(0.523_598_8);
    let rest = vec![
        vec3(0.0, 0.0, 0.0),
        vec3(1.0, 0.0, 0.0),
        vec3(1.0, 1.0, 0.0),
        vec3(0.0, 1.0, 0.0),
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    let roi = vec![0, 1, 2, 3];
    let solver = SurfaceStrainSolver::build(&rest, &indices, &roi);
    assert_eq!(solver.roi_vertex_count(), 4);
    assert_eq!(solver.roi_triangle_count(), 2);
    assert_eq!(solver.incident_triangles(0).len(), 2);
    assert!(solver.roi_triangle_rest_basis(0).is_some());

    let mut samples = vec![StrainSample::default(); 4];

    // Rest pose (and rigid rotation) -> zero strain.
    let posed_rot: Vec<Vec3> = rest.iter().map(|&p| rot * p + vec3(3.0, -2.0, 1.0)).collect();
    solver.solve_into(&posed_rot, &mut samples);
    for s in &samples {
        assert!(s.compression.abs() < 1e-5);
        assert!(s.stretch.abs() < 1e-5);
        assert!((s.lambda_min - 1.0).abs() < 1e-5);
        assert!((s.lambda_max - 1.0).abs() < 1e-5);
    }

    // Uniform isotropic compression (scale = 0.8 -> compression = 0.2, stretch = 0.0).
    let posed_comp: Vec<Vec3> = rest.iter().map(|&p| p * 0.8).collect();
    solver.solve_into(&posed_comp, &mut samples);
    for s in &samples {
        assert!((s.compression - 0.2).abs() < 1e-5, "got {}", s.compression);
        assert!(s.stretch.abs() < 1e-5);
        assert!((s.lambda_min - 0.64).abs() < 1e-5);
        assert!((s.lambda_max - 0.64).abs() < 1e-5);
    }

    // Uniform isotropic stretch (scale = 1.25 -> stretch = 0.25, compression = 0.0).
    let posed_str: Vec<Vec3> = rest.iter().map(|&p| p * 1.25).collect();
    solver.solve_into(&posed_str, &mut samples);
    for s in &samples {
        assert!(s.compression.abs() < 1e-5);
        assert!((s.stretch - 0.25).abs() < 1e-5, "got {}", s.stretch);
        assert!((s.lambda_min - 1.5625).abs() < 1e-4);
        assert!((s.lambda_max - 1.5625).abs() < 1e-4);
    }

    // Pure uniaxial X compression on rotated-orientation triangles:
    // ridge_dir must be strictly perpendicular to X (aligned with Y).
    let rest_diag = vec![
        vec3(0.0, 0.0, 0.0),
        vec3(1.0, 1.0, 0.0),
        vec3(-1.0, 1.0, 0.0),
    ];
    let solver_diag = SurfaceStrainSolver::build(&rest_diag, &[0, 1, 2], &[0, 1, 2]);
    let posed_uni: Vec<Vec3> = rest_diag.iter().map(|&p| vec3(p.x * 0.7, p.y, p.z)).collect();
    let mut s_diag = vec![StrainSample::default(); 3];
    solver_diag.solve_into(&posed_uni, &mut s_diag);
    for s in &s_diag {
        assert!((s.compression - 0.3).abs() < 1e-5, "comp={}", s.compression);
        assert!(s.stretch.abs() < 1e-5, "stretch={}", s.stretch);
        assert!((s.lambda_min - 0.49).abs() < 1e-5);
        assert!((s.lambda_max - 1.0).abs() < 1e-5);
        assert!(
            s.ridge_dir.x.abs() < 1e-4 && s.ridge_dir.y.abs() > 0.9999 && s.ridge_dir.z.abs() < 1e-4,
            "ridge_dir must be aligned with Y, got {:?}",
            s.ridge_dir
        );
    }

    // Micro-buckling emboss operates only along normals and respects threshold.
    let mut buckled = posed_uni.clone();
    let normals = vec![Vec3::Z; 3];
    solver_diag.apply_micro_buckling_into(&s_diag, &mut buckled, &normals, 0.002, 10.0, 0.5);
    assert_eq!(buckled, posed_uni, "compression 0.3 < threshold 0.5 should not buckle");

    solver_diag.apply_micro_buckling_into(&s_diag, &mut buckled, &normals, 0.002, 10.0, 0.1);
    for (p0, p1) in posed_uni.iter().zip(buckled.iter()) {
        assert!((p1.x - p0.x).abs() < 1e-6);
        assert!((p1.y - p0.y).abs() < 1e-6);
    }

    // Degenerate / collinear / NaN rest triangles are ignored cleanly.
    let degen_rest = vec![
        vec3(0.0, 0.0, 0.0),
        vec3(1.0, 0.0, 0.0),
        vec3(2.0, 0.0, 0.0),
        vec3(f32::NAN, 0.0, 0.0),
    ];
    let degen_solver = SurfaceStrainSolver::build(&degen_rest, &[0, 1, 2, 0, 1, 3], &[0, 1, 2, 3]);
    assert_eq!(degen_solver.roi_triangle_count(), 0);
    let mut degen_out = vec![StrainSample::default(); 4];
    degen_solver.solve_into(&degen_rest, &mut degen_out);
    for s in &degen_out {
        assert_eq!(s.compression, 0.0);
        assert_eq!(s.lambda_min, 1.0);
    }
}

#[test]
fn cheek_jiggle_impulse_decay_clamp_symmetry_and_nan_safety() {
    let mut dyn_rig = CheekJiggleDynamics::new(1.0);
    assert_eq!(dyn_rig.offsets(), (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO));

    // Apply brief upward + forward impulse.
    for _ in 0..4 {
        dyn_rig.step(1.0 / 120.0, vec3(0.0, 18.0, 12.0), 3.0, [2.0, 2.0]);
    }
    let (dl0, dr0, dj0) = dyn_rig.offsets();
    assert!(dl0.length() > 1e-4);
    assert!(dj0.length() > 1e-4);
    // Exact bilateral symmetry.
    assert!((dl0.x + dr0.x).abs() < 1e-6);
    assert!((dl0.y - dr0.y).abs() < 1e-6);
    assert!((dl0.z - dr0.z).abs() < 1e-6);

    // Track peak after zeroing external drive, verify viscoelastic decay back near zero.
    let mut peak_after_150ms = 0.0_f32;
    for i in 0..180 {
        dyn_rig.step(1.0 / 120.0, Vec3::ZERO, 0.0, [0.0, 0.0]);
        if i >= 18 && i < 60 {
            peak_after_150ms = peak_after_150ms.max(dyn_rig.offsets().0.length());
        }
    }
    let (dl_end, dr_end, dj_end) = dyn_rig.offsets();
    assert!(peak_after_150ms < dl0.length() * 1.2);
    assert!(dl_end.length() < 1e-4 && dr_end.length() < 1e-4 && dj_end.length() < 1e-4);

    // Extreme head acceleration + huge dt_s must strictly obey max_disp_m.
    for _ in 0..20 {
        dyn_rig.step(0.5, vec3(1e5, -1e5, 1e5), 1e4, [1e4, -1e4]);
        let (dl, dr, dj) = dyn_rig.offsets();
        let lim = dyn_rig.max_disp_m + 1e-6;
        assert!(dl.is_finite() && dl.length() <= lim);
        assert!(dr.is_finite() && dr.length() <= lim);
        assert!(dj.is_finite() && dj.length() <= lim);
    }

    // NaN / negative dt safety.
    dyn_rig.step(f32::NAN, vec3(f32::NAN, 0.0, 0.0), f32::INFINITY, [f32::NAN, -1.0]);
    dyn_rig.step(-0.1, Vec3::X, 1.0, [1.0, 1.0]);
    let (dl, dr, dj) = dyn_rig.offsets();
    assert!(dl.is_finite() && dr.is_finite() && dj.is_finite());

    dyn_rig.reset();
    assert_eq!(dyn_rig.offsets(), (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO));
}

#[test]
fn real_grown_human_face_roi_strain_benchmark_and_landmark_kelvinlets() {
    let human = build_female_human();
    let lm = FacialLandmarks::detect(&human);
    let rig = FacialMuscleRig::build(&human);

    // Expressive anterior facial ROI on subd=0 base cage (realistic ~1.5k–4k tris).
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let base_opts = BuildOptions {
        subd_levels: 0,
        pelvis_refine_levels: 0,
        ..BuildOptions::default()
    };
    let human_base = basis.build_archetype(
        cage,
        Archetype::SlimAthleticFemale,
        false,
        &PelvicTissueDrive::default(),
        &base_opts,
    );
    let lm_base = FacialLandmarks::detect(&human_base);
    let rig_base = FacialMuscleRig::build(&human_base);
    let roi_base: Vec<u32> = human_base
        .skin_masks
        .iter()
        .enumerate()
        .filter(|(i, m)| {
            let p = human_base.rest_positions[*i];
            matches!(m.chart, SkinChartRegion::Face | SkinChartRegion::Lips)
                && p.z >= lm_base.nose_tip.z - 0.055 * lm_base.scale
                && p.y >= lm_base.chin_y - 0.008 * lm_base.scale
                && p.y <= lm_base.brow_y + 0.032 * lm_base.scale
                && p.x.abs() <= 0.064 * lm_base.scale
        })
        .map(|(i, _)| i as u32)
        .collect();
    assert!(roi_base.len() > 200, "expected base facial ROI vertices");
    let solver_base =
        SurfaceStrainSolver::build(&human_base.rest_positions, &human_base.indices, &roi_base);
    let mut muscles = [0.0_f32; MUSCLE_COUNT];
    muscles[ch::ZYGOMATICUS_MAJOR_L] = 1.0;
    muscles[ch::ZYGOMATICUS_MAJOR_R] = 0.8;
    muscles[ch::CHEEK_RAISER_L] = 0.9;
    muscles[ch::CORRUGATOR_L] = 0.6;
    let posed_base = rig_base.apply(&human_base, &muscles);
    let mut samples_base = vec![StrainSample::default(); solver_base.roi_vertex_count()];
    solver_base.solve_into(&posed_base.positions, &mut samples_base);

    let mut base_best_us = f64::INFINITY;
    for _ in 0..7 {
        let iters = 300;
        let start = Instant::now();
        for _ in 0..iters {
            solver_base.solve_into(black_box(&posed_base.positions), black_box(&mut samples_base));
        }
        base_best_us = base_best_us.min(start.elapsed().as_secs_f64() * 1e6 / f64::from(iters));
    }
    println!(
        "W2-A SurfaceStrainSolver subd0 face ROI: {} verts, {} tris, {:.1} us/solve ({:.1} ns/tri)",
        solver_base.roi_vertex_count(),
        solver_base.roi_triangle_count(),
        base_best_us,
        base_best_us * 1e3 / (solver_base.roi_triangle_count() as f64),
    );
    // Isolated Apple Silicon measurement: 173.7 us/solve (42.4 ns/tri).
    // Use a contention-safe upper bound so parallel cargo/CI builds never flake.
    assert!(
        base_best_us < 2000.0,
        "expected < 2000 us/solve on subd0 face ROI ({} tris), got {base_best_us:.1} us",
        solver_base.roi_triangle_count()
    );

    // Also verify strain accuracy & scaling on full subd=1 GrownHuman anterior face ROI.
    let posed = rig.apply(&human, &muscles);
    let roi_verts: Vec<u32> = human
        .skin_masks
        .iter()
        .enumerate()
        .filter(|(i, m)| {
            let p = human.rest_positions[*i];
            matches!(m.chart, SkinChartRegion::Face | SkinChartRegion::Lips)
                && p.z >= lm.nose_tip.z - 0.042 * lm.scale
                && p.y >= lm.chin_y
                && p.y <= lm.brow_y + 0.025 * lm.scale
                && p.x.abs() <= 0.056 * lm.scale
        })
        .map(|(i, _)| i as u32)
        .collect();
    assert!(roi_verts.len() > 200, "expected facial ROI vertices");

    let solver = SurfaceStrainSolver::build(&human.rest_positions, &human.indices, &roi_verts);
    assert!(solver.roi_triangle_count() > 200);

    let mut samples = vec![StrainSample::default(); solver.roi_vertex_count()];
    solver.solve_into(&posed.positions, &mut samples);

    let mut max_comp = 0.0_f32;
    let mut max_stretch = 0.0_f32;
    for s in &samples {
        assert!(s.compression.is_finite() && s.stretch.is_finite());
        assert!(s.lambda_min.is_finite() && s.lambda_max.is_finite());
        assert!(s.ridge_dir.is_finite());
        max_comp = max_comp.max(s.compression);
        max_stretch = max_stretch.max(s.stretch);
    }
    assert!(max_comp > 0.02, "expected smile compression, got {max_comp}");
    assert!(max_stretch > 0.02, "expected smile stretch, got {max_stretch}");

    let mut best_us = f64::INFINITY;
    for _ in 0..5 {
        let iters = 100;
        let start = Instant::now();
        for _ in 0..iters {
            solver.solve_into(black_box(&posed.positions), black_box(&mut samples));
        }
        best_us = best_us.min(start.elapsed().as_secs_f64() * 1e6 / f64::from(iters));
    }
    let ns_per_tri = best_us * 1e3 / (solver.roi_triangle_count() as f64);
    println!(
        "W2-A SurfaceStrainSolver subd1 anterior face ROI: {} verts, {} tris, {:.1} us/solve ({:.1} ns/tri)",
        solver.roi_vertex_count(),
        solver.roi_triangle_count(),
        best_us,
        ns_per_tri,
    );

    // Also measure full head chart (Face + Lips, ~18k tris) for scaling visibility.
    let head_verts: Vec<u32> = human
        .skin_masks
        .iter()
        .enumerate()
        .filter(|(_, m)| matches!(m.chart, SkinChartRegion::Face | SkinChartRegion::Lips))
        .map(|(i, _)| i as u32)
        .collect();
    let head_solver = SurfaceStrainSolver::build(&human.rest_positions, &human.indices, &head_verts);
    let mut head_samples = vec![StrainSample::default(); head_solver.roi_vertex_count()];
    let mut head_best_us = f64::INFINITY;
    for _ in 0..3 {
        let head_iters = 50;
        let head_start = Instant::now();
        for _ in 0..head_iters {
            head_solver.solve_into(black_box(&posed.positions), black_box(&mut head_samples));
        }
        head_best_us =
            head_best_us.min(head_start.elapsed().as_secs_f64() * 1e6 / f64::from(head_iters));
    }
    println!(
        "W2-A SurfaceStrainSolver full head chart: {} verts, {} tris, {:.1} us/solve ({:.1} ns/tri)",
        head_solver.roi_vertex_count(),
        head_solver.roi_triangle_count(),
        head_best_us,
        head_best_us * 1e3 / (head_solver.roi_triangle_count() as f64),
    );

    // cheek_compression_bulge integration.
    let bulges = cheek_compression_bulge(&lm, 1.0, 0.5);
    assert!(bulges[0].center.x > 0.0 && bulges[1].center.x < 0.0);
    let r_peak = bulges[0].radius / 2.0_f32.sqrt();
    let peak_l = eval_kelvinlet(&bulges[0], bulges[0].center + vec3(r_peak, 0.0, 0.0)).length();
    let peak_r = eval_kelvinlet(&bulges[1], bulges[1].center + vec3(r_peak, 0.0, 0.0)).length();
    assert!((peak_l - 0.0032 * lm.scale).abs() < 1e-4, "peak_l={peak_l}");
    assert!((peak_r - 0.5 * peak_l).abs() < 1e-5);

    // CheekJiggleDynamics::to_kelvinlets exact center displacement calibration.
    let mut dyn_rig = CheekJiggleDynamics::new(lm.scale);
    for _ in 0..6 {
        dyn_rig.step(1.0 / 120.0, vec3(8.0, -6.0, 4.0), 2.5, [1.5, -0.5]);
    }
    let (dl, dr, dj) = dyn_rig.offsets();
    let brushes = dyn_rig.to_kelvinlets(&lm);
    assert!((eval_kelvinlet(&brushes[0], brushes[0].center) - dl).length() < 1e-6);
    assert!((eval_kelvinlet(&brushes[1], brushes[1].center) - dr).length() < 1e-6);
    assert!((eval_kelvinlet(&brushes[2], brushes[2].center) - dj).length() < 1e-6);
}
