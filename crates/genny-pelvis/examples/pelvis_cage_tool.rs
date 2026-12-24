// SPDX-License-Identifier: GPL-3.0-only

//! CLI tool for the `genny-pelvis` Catmull-Clark sculpting lane:
//!
//! ```text
//! pelvis_cage_tool export-starter <out.obj>
//! pelvis_cage_tool qa <cage.obj> [--subd 2] [--render-dir <dir>] [--size 512] [--aperture 0.0] [--engorgement 0.0]
//! ```

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;

use foreplay_anatomy::{AnatomyDna, generate_anatomy};
use genny_pelvis::{
    ControlCage, PelvicAnchorFrame, PelvicParameters, PelvicTissueDrive, QaThresholds,
    SubdCageSurfaceProvider, evaluate_full_qa,
};
use image::{Rgb, RgbImage};

fn save_view(path: &std::path::Path, view: &genny_pelvis::RenderedView) -> Result<(), String> {
    let mut img = RgbImage::new(view.width as u32, view.height as u32);
    for y in 0..view.height {
        for x in 0..view.width {
            img.put_pixel(x as u32, y as u32, Rgb(view.rgb[y * view.width + x]));
        }
    }
    img.save(path).map_err(|e| format!("failed to write {}: {e}", path.display()))
}

fn save_contact_sheet(
    path: &std::path::Path,
    views: &[genny_pelvis::RenderedView],
) -> Result<(), String> {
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
                sheet.put_pixel((ox + x) as u32, (oy + y) as u32, Rgb(view.rgb[y * view.width + x]));
            }
        }
    }
    sheet
        .save(path)
        .map_err(|e| format!("failed to write {}: {e}", path.display()))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        eprintln!("usage:\n  pelvis_cage_tool export-starter <out.obj>\n  pelvis_cage_tool qa <cage.obj> [--subd 2] [--render-dir <dir>] [--size 512] [--aperture 0.0] [--engorgement 0.0]");
        return ExitCode::from(2);
    };

    match cmd {
        "export-starter" => {
            let Some(out) = args.get(1) else {
                eprintln!("missing output path");
                return ExitCode::from(2);
            };
            let path = PathBuf::from(out);
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
                && let Err(e) = std::fs::create_dir_all(parent)
            {
                eprintln!("failed to create {}: {e}", parent.display());
                return ExitCode::from(1);
            }
            let obj = ControlCage::starter_cage().to_obj();
            if let Err(e) = std::fs::write(&path, obj) {
                eprintln!("failed to write {}: {e}", path.display());
                return ExitCode::from(1);
            }
            println!("wrote starter control cage to {}", path.display());
            ExitCode::SUCCESS
        }
        "qa" => {
            let Some(obj_path) = args.get(1) else {
                eprintln!("missing input cage .obj path");
                return ExitCode::from(2);
            };
            let mut subd_levels = 2u8;
            let mut size = 512usize;
            let mut render_dir: Option<PathBuf> = None;
            let mut aperture = 0.0f32;
            let mut engorgement = 0.0f32;
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--subd" => {
                        subd_levels = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(2);
                        i += 2;
                    }
                    "--size" => {
                        size = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(512);
                        i += 2;
                    }
                    "--render-dir" => {
                        render_dir = args.get(i + 1).map(PathBuf::from);
                        i += 2;
                    }
                    "--aperture" => {
                        aperture = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(0.0);
                        i += 2;
                    }
                    "--engorgement" => {
                        engorgement = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(0.0);
                        i += 2;
                    }
                    other => {
                        eprintln!("unknown option: {other}");
                        return ExitCode::from(2);
                    }
                }
            }

            let provider = match SubdCageSurfaceProvider::from_obj_file(obj_path, subd_levels) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("load error: {e}");
                    return ExitCode::from(1);
                }
            };
            let asset = generate_anatomy(&AnatomyDna::default()).expect("anatomy");
            let anchors = PelvicAnchorFrame::from_asset(&asset).expect("pelvic anchors");
            let params = PelvicParameters {
                aperture_width: aperture.clamp(0.0, 1.0),
                ..PelvicParameters::default()
            };
            let drive = PelvicTissueDrive {
                engorgement: engorgement.clamp(0.0, 1.0),
                color_shift: engorgement.clamp(0.0, 1.0),
                ..PelvicTissueDrive::default()
            };
            let surface = provider.build_with_anatomy_bus(&anchors, &params, &drive, None);
            let verdict = evaluate_full_qa(&surface, &anchors, size, &QaThresholds::default());

            let g = &verdict.geometry;
            println!(
                "GEOMETRY: verts={} tris={} unref={} non_manifold={} bad_winding={} degen={} self_x={}",
                g.vertex_count,
                g.triangle_count,
                g.unreferenced_vertices,
                g.non_manifold_edges,
                g.inconsistent_winding_edges,
                g.degenerate_triangles,
                g.self_intersections
            );
            println!(
                "QUALITY:  aspect p95={:.2} p99={:.2} max={:.2} | dihedral p95={:.1}deg p99={:.1}deg max={:.1}deg | rim_max={:.3}mm | sym mean={:.3}mm max={:.3}mm",
                g.aspect_ratio_p95,
                g.aspect_ratio_p99,
                g.aspect_ratio_max,
                g.dihedral_p95_deg,
                g.dihedral_p99_deg,
                g.dihedral_max_deg,
                g.rim_max_offset_mm,
                g.symmetry_mean_mm,
                g.symmetry_max_mm
            );
            for v in &verdict.multi_angle.views {
                let m = &v.metrics;
                println!(
                    "VIEW {:<14} px={:<6} max_dy={:<5.2} max_dx={:<5.2} luma=[{:>3}..{:>3}] mean={:<5.1} fill={:.3}",
                    m.name,
                    m.covered_pixels,
                    m.max_row_dy,
                    m.max_col_dx,
                    m.min_luma,
                    m.max_luma,
                    m.mean_luma,
                    m.silhouette_fill_ratio
                );
            }

            if let Some(dir) = render_dir {
                if let Err(e) = std::fs::create_dir_all(&dir) {
                    eprintln!("failed to create {}: {e}", dir.display());
                    return ExitCode::from(1);
                }
                for view in &verdict.multi_angle.views {
                    let p = dir.join(format!("{}.png", view.name));
                    if let Err(e) = save_view(&p, view) {
                        eprintln!("{e}");
                        return ExitCode::from(1);
                    }
                }
                let sheet = dir.join("contact-sheet.png");
                if let Err(e) = save_contact_sheet(&sheet, &verdict.multi_angle.views) {
                    eprintln!("{e}");
                    return ExitCode::from(1);
                }
                println!("wrote 6 view PNGs + contact-sheet.png to {}", dir.display());
            }

            if verdict.passed {
                println!("VERDICT: PASS");
                ExitCode::SUCCESS
            } else {
                println!("VERDICT: FAIL");
                for f in &verdict.failures {
                    println!("  - {f}");
                }
                ExitCode::from(1)
            }
        }
        other => {
            eprintln!("unknown subcommand: {other}");
            ExitCode::from(2)
        }
    }
}
