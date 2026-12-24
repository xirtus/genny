// SPDX-License-Identifier: GPL-3.0-only

//! CLI tool for inverse procedural Catmull-Clark fitting (`inverse-subd-genny`).
//!
//! Subcommands:
//! ```text
//! inverse_fit_tool bench-bets --vicky <csv> --mandy <csv> --nicole <csv> [--iters 80] [--render-dir <dir>]
//! inverse_fit_tool fit-pelvis --target <csv> --out-obj <obj> [--method bet1|bet2|bet3] [--scale-m 0.115] [--iters 80] [--render-dir <dir>]
//! inverse_fit_tool export-pca --vicky <csv> --mandy <csv> --nicole <csv> --out-json <json> [--render-dir <dir>] [--iters 90]
//! inverse_fit_tool fit-body --target <csv> [--sex 0.0]   # requires feature `people`
//! ```

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use foreplay_anatomy::{AnatomyDna, generate_anatomy};
use genny_pelvis::{
    ControlCage, InverseFitConfig, InverseFitResult, PelvicAnchorFrame, PelvicParameters,
    PelvicTissueDrive, PelvisMorphableProvider, PelvisPreset, PelvisShapeSpace, QaThresholds,
    SubdCageSurfaceProvider, build_folded_overhang_cage, build_regular_grid_cage,
    evaluate_fit_metrics, evaluate_full_qa, fit_multires_lspia, fit_nicolet, load_oriented_csv,
};
use image::{Rgb, RgbImage};

fn save_view(path: &Path, view: &genny_pelvis::RenderedView) -> Result<(), String> {
    let mut img = RgbImage::new(view.width as u32, view.height as u32);
    for y in 0..view.height {
        for x in 0..view.width {
            img.put_pixel(x as u32, y as u32, Rgb(view.rgb[y * view.width + x]));
        }
    }
    img.save(path)
        .map_err(|e| format!("failed to write {}: {e}", path.display()))
}

fn save_contact_sheet(path: &Path, views: &[genny_pelvis::RenderedView]) -> Result<(), String> {
    if views.is_empty() {
        return Ok(());
    }
    let vw = views[0].width;
    let vh = views[0].height;
    let cols = 3usize;
    let rows = views.len().div_ceil(cols);
    let pad = 8usize;
    let mut sheet = RgbImage::from_pixel(
        (cols * vw + (cols + 1) * pad) as u32,
        (rows * vh + (rows + 1) * pad) as u32,
        Rgb([18, 20, 24]),
    );
    for (idx, view) in views.iter().enumerate() {
        let cx = idx % cols;
        let cy = idx / cols;
        let ox = pad + cx * (vw + pad);
        let oy = pad + cy * (vh + pad);
        for y in 0..vh.min(view.height) {
            for x in 0..vw.min(view.width) {
                sheet.put_pixel(
                    (ox + x) as u32,
                    (oy + y) as u32,
                    Rgb(view.rgb[y * view.width + x]),
                );
            }
        }
    }
    sheet
        .save(path)
        .map_err(|e| format!("failed to write {}: {e}", path.display()))
}

fn save_qa_renders(dir: &Path, views: &[genny_pelvis::RenderedView]) -> Result<(), String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("failed to create {}: {e}", dir.display()))?;
    for v in views {
        save_view(&dir.join(format!("{}.png", v.name)), v)?;
    }
    save_contact_sheet(&dir.join("contact-sheet.png"), views)
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    let pos = args.iter().position(|a| a == flag)?;
    args.get(pos + 1).cloned()
}

fn default_anchors() -> PelvicAnchorFrame {
    let asset = generate_anatomy(&AnatomyDna::default()).expect("anatomy");
    PelvicAnchorFrame::from_asset(&asset).expect("pelvic anchors")
}

fn subject_scale(name: &str) -> f32 {
    match name {
        "vicky" => 0.11523,
        "mandy" => 0.11551,
        "nicole" => 0.11061,
        _ => 0.115,
    }
}

fn fit_by_method(
    method: &str,
    target: &[genny_pelvis::OrientedPoint],
    cfg: &InverseFitConfig,
) -> InverseFitResult {
    match method {
        "bet1" => {
            let init = build_regular_grid_cage(13, 15, 0.38, 0.56, 0.12);
            fit_nicolet("bet1_nicolet_regular_13x15", &init, target, cfg)
        }
        "bet2" => fit_multires_lspia(target, cfg),
        _ => {
            let init = build_folded_overhang_cage(13, 15, 0.38, 0.56, 0.12);
            let mut b3 = cfg.clone();
            b3.min_normal_dot = 0.20;
            b3.tgt_to_src_weight = 0.75;
            fit_nicolet("bet3_nicolet_overhang_13x15", &init, target, &b3)
        }
    }
}

fn print_result(
    subject: &str,
    res: &InverseFitResult,
    anchors: &PelvicAnchorFrame,
    render_size: usize,
) -> genny_pelvis::QaVerdict {
    let provider = SubdCageSurfaceProvider::new(res.cage.clone(), 2);
    let surface = provider.build_with_anatomy_bus(
        anchors,
        &PelvicParameters::default(),
        &PelvicTissueDrive::default(),
        None,
    );
    let verdict = evaluate_full_qa(&surface, anchors, render_size, &QaThresholds::default());
    let m = &res.metrics;
    let g = &verdict.geometry;
    println!(
        "{:<6} {:<30} rmse={:5.2}mm p95={:5.2}mm s->t={:5.2}/{:5.2} t->s={:5.2}/{:5.2} n_p50={:4.1}° n_p95={:4.1}° ms={:6.1} | qa={} asp={:.2}/{:.2} dih={:.1}/{:.1} sx={} rim={:.3} sym={:.3}",
        subject,
        res.method,
        m.chamfer_rmse_mm,
        m.chamfer_p95_mm,
        m.src_to_tgt_rmse_mm,
        m.src_to_tgt_p95_mm,
        m.tgt_to_src_rmse_mm,
        m.tgt_to_src_p95_mm,
        m.normal_angle_p50_deg,
        m.normal_angle_p95_deg,
        m.solve_ms,
        if verdict.passed { "PASS" } else { "FAIL" },
        g.aspect_ratio_p99,
        g.aspect_ratio_max,
        g.dihedral_p95_deg,
        g.dihedral_max_deg,
        g.self_intersections,
        g.rim_max_offset_mm,
        g.symmetry_max_mm,
    );
    if !verdict.passed {
        for f in &verdict.failures {
            println!("   QA FAIL: {f}");
        }
    }
    verdict
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        eprintln!("usage: inverse_fit_tool <bench-bets|fit-pelvis|export-pca> ...");
        return ExitCode::from(2);
    };
    let anchors = default_anchors();
    let iters: usize = arg_val(&args, "--iters")
        .and_then(|v| v.parse().ok())
        .unwrap_or(80);
    let render_dir = arg_val(&args, "--render-dir").map(PathBuf::from);
    let size: usize = arg_val(&args, "--size")
        .and_then(|v| v.parse().ok())
        .unwrap_or(384);

    match cmd {
        "bench-bets" => {
            let mut subjects = Vec::new();
            for name in ["vicky", "mandy", "nicole"] {
                if let Some(p) = arg_val(&args, &format!("--{name}")) {
                    match load_oriented_csv(&p) {
                        Ok(pts) => subjects.push((name, pts)),
                        Err(e) => {
                            eprintln!("{e}");
                            return ExitCode::from(1);
                        }
                    }
                }
            }
            if subjects.is_empty() {
                eprintln!("pass at least one of --vicky / --mandy / --nicole");
                return ExitCode::from(2);
            }

            // Starter cage baseline.
            let starter = ControlCage::starter_cage().subdivide(2);
            println!("=== UN-FITTED STARTER CAGE BASELINE ===");
            for (name, pts) in &subjects {
                let m = evaluate_fit_metrics(&starter, pts, subject_scale(name), 0.0);
                println!(
                    "{:<6} {:<30} rmse={:5.2}mm p95={:5.2}mm s->t={:5.2}/{:5.2} t->s={:5.2}/{:5.2} n_p50={:4.1}° n_p95={:4.1}°",
                    name,
                    "starter_9x11_unfitted",
                    m.chamfer_rmse_mm,
                    m.chamfer_p95_mm,
                    m.src_to_tgt_rmse_mm,
                    m.src_to_tgt_p95_mm,
                    m.tgt_to_src_rmse_mm,
                    m.tgt_to_src_p95_mm,
                    m.normal_angle_p50_deg,
                    m.normal_angle_p95_deg,
                );
            }

            println!("\n=== COMPETING WILD BETS (Gate 2) ===");
            for method in ["bet1", "bet2", "bet3"] {
                for (name, pts) in &subjects {
                    let cfg = InverseFitConfig {
                        iterations: iters,
                        scale_m: subject_scale(name),
                        ..InverseFitConfig::default()
                    };
                    let res = fit_by_method(method, pts, &cfg);
                    let verdict = print_result(name, &res, &anchors, size);
                    if let Some(ref base_dir) = render_dir {
                        let d = base_dir.join(format!("{method}_{name}"));
                        if let Err(e) = save_qa_renders(&d, &verdict.multi_angle.views) {
                            eprintln!("{e}");
                            return ExitCode::from(1);
                        }
                    }
                }
            }
            ExitCode::SUCCESS
        }
        "fit-pelvis" => {
            let Some(tgt_path) = arg_val(&args, "--target") else {
                eprintln!("missing --target");
                return ExitCode::from(2);
            };
            let Some(out_obj) = arg_val(&args, "--out-obj") else {
                eprintln!("missing --out-obj");
                return ExitCode::from(2);
            };
            let method = arg_val(&args, "--method").unwrap_or_else(|| "bet3".to_string());
            let scale_m = arg_val(&args, "--scale-m")
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.115);
            let target = match load_oriented_csv(&tgt_path) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(1);
                }
            };
            let cfg = InverseFitConfig {
                iterations: iters,
                scale_m,
                ..InverseFitConfig::default()
            };
            let res = fit_by_method(&method, &target, &cfg);
            let verdict = print_result("target", &res, &anchors, size);
            if let Err(e) = std::fs::write(&out_obj, res.cage.to_obj()) {
                eprintln!("write failed: {e}");
                return ExitCode::from(1);
            }
            if let Some(ref dir) = render_dir
                && let Err(e) = save_qa_renders(dir, &verdict.multi_angle.views)
            {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
            if verdict.passed {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        "export-pca" => {
            let (Some(vp), Some(mp), Some(np), Some(out_json)) = (
                arg_val(&args, "--vicky"),
                arg_val(&args, "--mandy"),
                arg_val(&args, "--nicole"),
                arg_val(&args, "--out-json"),
            ) else {
                eprintln!("usage: export-pca --vicky <csv> --mandy <csv> --nicole <csv> --out-json <json> [--method bet3] [--render-dir <dir>]");
                return ExitCode::from(2);
            };
            let method = arg_val(&args, "--method").unwrap_or_else(|| "bet3".to_string());
            let mut fitted: Vec<(&'static str, InverseFitResult)> = Vec::new();
            for (name, path) in [("vicky", vp), ("mandy", mp), ("nicole", np)] {
                let pts = match load_oriented_csv(&path) {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("{e}");
                        return ExitCode::from(1);
                    }
                };
                let cfg = InverseFitConfig {
                    iterations: iters,
                    scale_m: subject_scale(name),
                    ..InverseFitConfig::default()
                };
                let res = fit_by_method(&method, &pts, &cfg);
                let _ = print_result(name, &res, &anchors, size);
                fitted.push((name, res));
            }
            let samples: Vec<(&'static str, &ControlCage)> =
                fitted.iter().map(|(n, r)| (*n, &r.cage)).collect();
            let space = match PelvisShapeSpace::from_cages(&samples, 2) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("PCA error: {e}");
                    return ExitCode::from(1);
                }
            };
            println!("{}", space.summary());
            for (name, res) in &fitted {
                let coords = space.preset_coords(name);
                let err_mm = space.reconstruction_rmse_mm(&res.cage, &coords, subject_scale(name));
                println!("  PCA recon RMSE ({name}): {err_mm:.6} mm");
            }
            if let Err(e) = std::fs::write(&out_json, space.to_json()) {
                eprintln!("failed to write {out_json}: {e}");
                return ExitCode::from(1);
            }
            if let Some(ref base_dir) = render_dir {
                for (label, preset) in [
                    ("pelvis_mean", PelvisPreset::Mean),
                    ("pelvis_vicky", PelvisPreset::VickyCalibrated),
                    ("pelvis_mandy", PelvisPreset::MandyCalibrated),
                    ("pelvis_nicole", PelvisPreset::NicoleCalibrated),
                ] {
                    let prov = PelvisMorphableProvider::from_preset(space.clone(), preset, 2);
                    let surf = prov.build_with_anatomy_bus(
                        &anchors,
                        &PelvicParameters::default(),
                        &PelvicTissueDrive::default(),
                        None,
                    );
                    let verdict = evaluate_full_qa(&surf, &anchors, size, &QaThresholds::default());
                    println!(
                        "  PRESET {:<15} qa={} asp={:.2}/{:.2} dih={:.1}/{:.1} sx={} rim={:.3} sym={:.3}",
                        label,
                        if verdict.passed { "PASS" } else { "FAIL" },
                        verdict.geometry.aspect_ratio_p99,
                        verdict.geometry.aspect_ratio_max,
                        verdict.geometry.dihedral_p95_deg,
                        verdict.geometry.dihedral_max_deg,
                        verdict.geometry.self_intersections,
                        verdict.geometry.rim_max_offset_mm,
                        verdict.geometry.symmetry_max_mm,
                    );
                    if let Err(e) =
                        save_qa_renders(&base_dir.join(label), &verdict.multi_angle.views)
                    {
                        eprintln!("{e}");
                        return ExitCode::from(1);
                    }
                }
            }
            ExitCode::SUCCESS
        }
        "fit-body" => {
            #[cfg(feature = "people")]
            {
                let Some(tgt_path) = arg_val(&args, "--target") else {
                    eprintln!("missing --target");
                    return ExitCode::from(2);
                };
                let sex: f32 = arg_val(&args, "--sex")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0.0);
                let target = match load_oriented_csv(&tgt_path) {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("{e}");
                        return ExitCode::from(1);
                    }
                };
                let cfg = genny_pelvis::WholeBodyFitConfig {
                    sex,
                    ..genny_pelvis::WholeBodyFitConfig::default()
                };
                match genny_pelvis::fit_whole_body_inverse(&target, &cfg) {
                    Ok(res) => {
                        let r = &res.report;
                        println!(
                            "WHOLE_BODY_FIT: H={:.4}m mass={:.1}kg arm_drop={:.1}° | stage1 rmse={:.2}mm p95={:.2}mm t->s={:.2}mm ({:.0}ms) | stage2 rmse={:.2}mm p95={:.2}mm t->s={:.2}mm ({:.0}ms) | torso_disp={:.2}mm crotch_verts={} crotch_mean={:.2}mm crotch_max={:.2}mm",
                            r.height_m,
                            r.mass_kg,
                            r.detected_arm_drop_deg,
                            r.stage1_rmse_mm,
                            r.stage1_p95_mm,
                            r.stage1_tgt_rmse_mm,
                            r.stage1_ms,
                            r.stage2_rmse_mm,
                            r.stage2_p95_mm,
                            r.stage2_tgt_rmse_mm,
                            r.stage2_ms,
                            r.torso_mean_disp_mm,
                            r.crotch_vert_count,
                            r.crotch_mean_disp_mm,
                            r.crotch_max_disp_mm,
                        );
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("whole-body fit error: {e}");
                        ExitCode::from(1)
                    }
                }
            }
            #[cfg(not(feature = "people"))]
            {
                eprintln!("fit-body requires feature `people`");
                ExitCode::from(2)
            }
        }
        other => {
            eprintln!("unknown subcommand: {other}");
            ExitCode::from(2)
        }
    }
}
