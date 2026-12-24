// SPDX-License-Identifier: GPL-3.0-only

//! Fits the CC0 all-quad `BaseCage` onto all 5 local `FPM1` benchmarks, emits
//! compact quantized `genny_v5_basis.fpb5`, and renders side-by-side comparison
//! plates + gallery + animated `Idle`/`Walk`/`Run` sheets.

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::time::Instant;

use bevy_math::{Vec3, vec3};
use foreplay_physiology::plugin::PelvicTissueDrive;
use genny_v5::{
    Archetype, ArchetypeBasisEntry, BaseCage, BuildOptions, FpmMesh, GennyV5Basis, GrownHuman,
    MatsynthSkinSpec, MatsynthSkinTextures, MotionKind, PelvicAnatomyParams, SkinChartRegion,
    SkinSwatch, evaluate_benchmark, fit_cage_to_mesh, pose_for_motion,
};
use image::{GrayImage, Rgb, RgbImage, RgbaImage};

struct BenchSpec {
    local_name: &'static str,
    archetype: Archetype,
    skin_rgb: [f32; 3],
}

const BENCHMARKS: [BenchSpec; 5] = [
    BenchSpec { local_name: "vicky", archetype: Archetype::SlimAthleticFemale, skin_rgb: [0.68, 0.49, 0.39] },
    BenchSpec { local_name: "mandy", archetype: Archetype::CurvyFemale, skin_rgb: [0.64, 0.45, 0.35] },
    BenchSpec { local_name: "nicole", archetype: Archetype::HourglassFemale, skin_rgb: [0.66, 0.47, 0.37] },
    BenchSpec { local_name: "jason", archetype: Archetype::MuscularMale, skin_rgb: [0.62, 0.43, 0.33] },
    BenchSpec { local_name: "james", archetype: Archetype::LeanMale, skin_rgb: [0.60, 0.42, 0.33] },
];

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get_arg = |flag: &str| -> Option<String> {
        args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned()
    };
    let refs_dir = PathBuf::from(get_arg("--refs-dir").unwrap_or_else(|| {
        "/Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/reference-baseline".to_string()
    }));
    let out_dir = PathBuf::from(get_arg("--out-dir").unwrap_or_else(|| "/tmp/genny-v5-proof".to_string()));
    let emit_basis = get_arg("--emit-basis").map(PathBuf::from);
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("mkdir failed: {e}"))?;

    let cage = BaseCage::builtin();
    let opts = BuildOptions {
        subd_levels: 1,
        pelvis_refine_levels: 1,
        ..BuildOptions::default()
    };
    let drive = PelvicTissueDrive::default();

    let mut entries = Vec::with_capacity(5);
    let mut gallery_meshes: Vec<(String, GrownHuman)> = Vec::new();

    for spec in &BENCHMARKS {
        let t0 = Instant::now();
        let target = FpmMesh::load(refs_dir.join(format!("{}-clean.fpm", spec.local_name)))?;
        let fit = fit_cage_to_mesh(&cage, &target);
        let rest_conformed: Vec<Vec3> = cage
            .rest_positions
            .iter()
            .zip(&fit.rest_deltas)
            .map(|(&p, &d)| p * fit.scale + d)
            .collect();
        let grown = cage.build_human(
            &rest_conformed,
            fit.scale,
            spec.skin_rgb,
            spec.archetype.default_pelvic_kind(),
            &drive,
            &opts,
        );
        let (posed_pos, posed_nrm) = grown.posed(&fit.align_pose);
        let metrics = evaluate_benchmark(&grown, &posed_pos, &target);
        let ms = t0.elapsed().as_millis();

        println!(
            "{:<7} ({:<21}) {:>4}ms  v={:<6} t={:<6} wt=({}, {})  chamfer={:.2}mm p95={:.2}mm  IoU(F/S)={:.3}/{:.3}",
            spec.local_name,
            spec.archetype.label(),
            ms,
            metrics.vertices,
            metrics.triangles,
            metrics.boundary_edges,
            metrics.non_manifold_edges,
            metrics.chamfer_mean_mm,
            metrics.chamfer_p95_mm,
            metrics.front_iou,
            metrics.side_iou,
        );

        render_compare_plate(
            &target,
            &posed_pos,
            &posed_nrm,
            &grown,
            target.height(),
            &out_dir.join(format!("{}_compare.png", spec.local_name)),
        )?;
        if spec.local_name == "jason" {
            render_compare_plate(
                &target,
                &posed_pos,
                &posed_nrm,
                &grown,
                target.height(),
                &out_dir.join("jason_compare_v2.png"),
            )?;
        }

        entries.push(ArchetypeBasisEntry {
            scale: fit.scale,
            skin_rgb: spec.skin_rgb,
            pelvic_kind: spec.archetype.default_pelvic_kind(),
            deltas: fit.rest_deltas,
        });
        gallery_meshes.push((spec.local_name.to_string(), grown));
    }

    let basis_built = GennyV5Basis {
        nv: cage.rest_positions.len(),
        entries,
    };
    if let Some(bp) = emit_basis {
        basis_built.write_fpb5(&bp)?;
        println!("EMITTED FPB5 morph basis to {}", bp.display());
    }

    // Synthesize 256x256 MatSynth procedural PBR skin tile sets and export PNGs + manifests.
    let maps_dir = out_dir.join("matsynth_skin_maps");
    std::fs::create_dir_all(&maps_dir).map_err(|e| format!("mkdir maps failed: {e}"))?;
    let base_swatch = SkinSwatch::from_linear_rgb([0.64, 0.45, 0.35]);
    let tile_body = MatsynthSkinTextures::synthesize(MatsynthSkinSpec {
        size: 256,
        physical_size_m: 0.08,
        region: SkinChartRegion::Body,
        seed: 0x51A7_0001,
        swatch: base_swatch,
    });
    let tile_face = MatsynthSkinTextures::synthesize(MatsynthSkinSpec {
        size: 256,
        physical_size_m: 0.055,
        region: SkinChartRegion::Face,
        seed: 0x51A7_0002,
        swatch: base_swatch,
    });
    let tile_mucosa = MatsynthSkinTextures::synthesize(MatsynthSkinSpec {
        size: 256,
        physical_size_m: 0.045,
        region: SkinChartRegion::PelvicMucosa,
        seed: 0x51A7_0003,
        swatch: SkinSwatch {
            base_linear_rgb: [0.68, 0.34, 0.30],
            melanin_tint: [0.42, 0.16, 0.15],
            flush_tint: [0.76, 0.24, 0.24],
            melanin_strength: 0.18,
            flush_strength: 0.36,
        },
    });
    for (prefix, tile) in [
        ("body", &tile_body),
        ("face", &tile_face),
        ("mucosa", &tile_mucosa),
    ] {
        write_matsynth_tile_set(&maps_dir, prefix, tile)?;
    }
    render_matsynth_preview(
        &[&tile_body, &tile_face, &tile_mucosa],
        &out_dir.join("matsynth_tiles_preview.png"),
    )?;
    render_textured_gallery(
        &gallery_meshes,
        &tile_body,
        &tile_face,
        &tile_mucosa,
        &out_dir.join("gallery_textured_v3.png"),
    )?;
    render_textured_faces(
        &gallery_meshes,
        &tile_body,
        &tile_face,
        &tile_mucosa,
        &out_dir.join("faces_textured_v3.png"),
    )?;

    render_gallery(&gallery_meshes, &out_dir.join("gallery_all_5.png"))?;
    render_gallery(&gallery_meshes, &out_dir.join("gallery_all_5_v2.png"))?;
    render_male_options_sheet(&cage, &basis_built, &out_dir.join("male_anatomy_options.png"))?;
    render_animated_sheet(&gallery_meshes[0].1, &out_dir.join("animated_female_sheet.png"))?;
    render_animated_sheet(&gallery_meshes[3].1, &out_dir.join("animated_male_sheet.png"))?;
    render_animated_sheet(&gallery_meshes[4].1, &out_dir.join("animated_male_lean_sheet.png"))?;
    println!("WROTE all comparison, MatSynth PBR & animation sheets to {}", out_dir.display());
    Ok(())
}

fn render_mesh(
    img: &mut RgbImage,
    ox: usize,
    oy: usize,
    w: usize,
    h: usize,
    positions: &[Vec3],
    normals: &[Vec3],
    colors: Option<&[[f32; 3]]>,
    flat_rgb: [f32; 3],
    triangles: &[[u32; 3]],
    center: Vec3,
    span: f32,
    az_deg: f32,
    el_deg: f32,
) {
    let (sa, ca) = az_deg.to_radians().sin_cos();
    let (se, ce) = el_deg.to_radians().sin_cos();
    let eye = vec3(sa * ce, se, ca * ce).normalize();
    let fwd = -eye;
    let right = fwd.cross(Vec3::Y).normalize_or(Vec3::X);
    let up = right.cross(fwd).normalize_or(Vec3::Y);
    let key = (right * 0.45 + up * 0.58 + eye * 0.68).normalize();
    let fill = (right * -0.60 + up * 0.22 + eye * 0.77).normalize();
    let scale = h as f32 / span;
    let hw = w as f32 * 0.5;
    let hh = h as f32 * 0.5;

    let mut zbuf = vec![f32::INFINITY; w * h];
    let proj: Vec<[f32; 3]> = positions
        .iter()
        .map(|&p| {
            let d = p - center;
            [hw + d.dot(right) * scale, hh - d.dot(up) * scale, d.dot(fwd)]
        })
        .collect();

    for &[a, b, c] in triangles {
        let (ia, ib, ic) = (a as usize, b as usize, c as usize);
        let (p0, p1, p2) = (proj[ia], proj[ib], proj[ic]);
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
        if area.abs() < 1e-6 {
            continue;
        }
        let inv = 1.0 / area;
        let x0 = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as isize;
        let x1 = (p0[0].max(p1[0]).max(p2[0]).ceil() as isize).min(w as isize - 1);
        let y0 = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as isize;
        let y1 = (p0[1].max(p1[1]).max(p2[1]).ceil() as isize).min(h as isize - 1);
        if x0 > x1 || y0 > y1 {
            continue;
        }
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let w0 = ((p1[0] - px) * (p2[1] - py) - (p1[1] - py) * (p2[0] - px)) * inv;
                let w1 = ((p2[0] - px) * (p0[1] - py) - (p2[1] - py) * (p0[0] - px)) * inv;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let zv = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                let idx = y as usize * w + x as usize;
                if zv >= zbuf[idx] {
                    continue;
                }
                zbuf[idx] = zv;
                let mut n = (normals[ia] * w0 + normals[ib] * w1 + normals[ic] * w2).normalize_or(eye);
                if n.dot(eye) < 0.0 {
                    n = -n;
                }
                let alb = if let Some(cs) = colors {
                    let (c0, c1, c2) = (cs[ia], cs[ib], cs[ic]);
                    [
                        c0[0] * w0 + c1[0] * w1 + c2[0] * w2,
                        c0[1] * w0 + c1[1] * w1 + c2[1] * w2,
                        c0[2] * w0 + c1[2] * w1 + c2[2] * w2,
                    ]
                } else {
                    flat_rgb
                };
                let k = ((n.dot(key) + 0.30) / 1.30).clamp(0.0, 1.0).powf(1.06);
                let f = n.dot(fill).max(0.0) * 0.28;
                let to_u8 = |v: f32| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
                img.put_pixel(
                    (ox + x as usize) as u32,
                    (oy + y as usize) as u32,
                    Rgb([
                        to_u8(alb[0] * (0.16 + 0.86 * k + f)),
                        to_u8(alb[1] * (0.16 + 0.86 * k * 0.95 + f)),
                        to_u8(alb[2] * (0.16 + 0.86 * k * 0.92 + f)),
                    ]),
                );
            }
        }
    }
}

fn as_tris(indices: &[u32]) -> Vec<[u32; 3]> {
    indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect()
}

fn render_compare_plate(
    target: &FpmMesh,
    posed_pos: &[Vec3],
    posed_nrm: &[Vec3],
    grown: &GrownHuman,
    h: f32,
    path: &PathBuf,
) -> Result<(), String> {
    let tw = 260usize;
    let th = 320usize;
    let pad = 6usize;
    let mut img = RgbImage::from_pixel((4 * tw + 5 * pad) as u32, (2 * th + 3 * pad) as u32, Rgb([22, 24, 30]));
    let g_tris = as_tris(&grown.indices);
    let body_c = vec3(0.0, h * 0.50, 0.0);
    let face_c = vec3(0.0, h * 0.925, 0.05);
    let crotch_y = target
        .positions
        .iter()
        .filter(|p| p.x.abs() < 0.008 && p.y > 0.35 * h && p.y < 0.55 * h)
        .map(|p| p.y)
        .fold(0.45 * h, f32::min);
    let pel_c = vec3(0.0, crotch_y + 0.015, 0.02);
    let gray = [0.58, 0.59, 0.62];
    let cell_xy = |col: usize, row: usize| (pad + col * (tw + pad), pad + row * (th + pad));

    let (x, y) = cell_xy(0, 0);
    render_mesh(&mut img, x, y, tw, th, &target.positions, &target.normals, None, gray, &target.triangles, body_c, h * 1.08, 0.0, 4.0);
    let (x, y) = cell_xy(1, 0);
    render_mesh(&mut img, x, y, tw, th, posed_pos, posed_nrm, Some(&grown.colors), gray, &g_tris, body_c, h * 1.08, 0.0, 4.0);
    let (x, y) = cell_xy(2, 0);
    render_mesh(&mut img, x, y, tw, th, &target.positions, &target.normals, None, gray, &target.triangles, body_c, h * 1.08, 90.0, 2.0);
    let (x, y) = cell_xy(3, 0);
    render_mesh(&mut img, x, y, tw, th, posed_pos, posed_nrm, Some(&grown.colors), gray, &g_tris, body_c, h * 1.08, 90.0, 2.0);

    let (x, y) = cell_xy(0, 1);
    render_mesh(&mut img, x, y, tw, th, &target.positions, &target.normals, None, gray, &target.triangles, face_c, 0.28, 12.0, 4.0);
    let (x, y) = cell_xy(1, 1);
    render_mesh(&mut img, x, y, tw, th, posed_pos, posed_nrm, Some(&grown.colors), gray, &g_tris, face_c, 0.28, 12.0, 4.0);
    let (x, y) = cell_xy(2, 1);
    render_mesh(&mut img, x, y, tw, th, &target.positions, &target.normals, None, gray, &target.triangles, pel_c, 0.28, 18.0, -24.0);
    let (x, y) = cell_xy(3, 1);
    render_mesh(&mut img, x, y, tw, th, posed_pos, posed_nrm, Some(&grown.colors), gray, &g_tris, pel_c, 0.28, 18.0, -24.0);

    img.save(path).map_err(|e| e.to_string())
}

fn write_matsynth_tile_set(
    dir: &std::path::Path,
    prefix: &str,
    tile: &MatsynthSkinTextures,
) -> Result<(), String> {
    let n = tile.size as u32;
    let save_rgba = |suffix: &str, bytes: Vec<u8>| -> Result<(), String> {
        let img = RgbaImage::from_raw(n, n, bytes).ok_or_else(|| "rgba size mismatch".to_string())?;
        img.save(dir.join(format!("{prefix}_{suffix}.png")))
            .map_err(|e| e.to_string())
    };
    let save_gray = |suffix: &str, bytes: Vec<u8>| -> Result<(), String> {
        let img = GrayImage::from_raw(n, n, bytes).ok_or_else(|| "gray size mismatch".to_string())?;
        img.save(dir.join(format!("{prefix}_{suffix}.png")))
            .map_err(|e| e.to_string())
    };
    save_rgba("diffuse", tile.to_rgba_diffuse_bytes())?;
    save_rgba("normal", tile.to_rgba_normal_bytes())?;
    save_gray("roughness", tile.to_gray_roughness_bytes())?;
    save_gray("displacement", tile.to_gray_displacement_bytes())?;
    std::fs::write(dir.join(format!("{prefix}_manifest.json")), tile.manifest_json())
        .map_err(|e| e.to_string())
}

fn render_matsynth_preview(tiles: &[&MatsynthSkinTextures], path: &PathBuf) -> Result<(), String> {
    let cell = 256usize;
    let pad = 8usize;
    let mut img = RgbImage::from_pixel(
        (4 * cell + 5 * pad) as u32,
        (tiles.len() * cell + (tiles.len() + 1) * pad) as u32,
        Rgb([18, 20, 26]),
    );
    for (row, tile) in tiles.iter().enumerate() {
        let diff = tile.to_rgba_diffuse_bytes();
        let nrm = tile.to_rgba_normal_bytes();
        let rough = tile.to_gray_roughness_bytes();
        let disp = tile.to_gray_displacement_bytes();
        let n = tile.size;
        let oy = pad + row * (cell + pad);
        for y in 0..cell.min(n) {
            for x in 0..cell.min(n) {
                let i = y * n + x;
                let o4 = i * 4;
                img.put_pixel((pad + x) as u32, (oy + y) as u32, Rgb([diff[o4], diff[o4 + 1], diff[o4 + 2]]));
                img.put_pixel((pad + (cell + pad) + x) as u32, (oy + y) as u32, Rgb([nrm[o4], nrm[o4 + 1], nrm[o4 + 2]]));
                let r = rough[i];
                img.put_pixel((pad + 2 * (cell + pad) + x) as u32, (oy + y) as u32, Rgb([r, r, r]));
                let d = disp[i];
                img.put_pixel((pad + 3 * (cell + pad) + x) as u32, (oy + y) as u32, Rgb([d, d, d]));
            }
        }
    }
    img.save(path).map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
fn render_mesh_pbr(
    img: &mut RgbImage,
    ox: usize,
    oy: usize,
    w: usize,
    h: usize,
    grown: &GrownHuman,
    base_rgb: [f32; 3],
    tile_body: &MatsynthSkinTextures,
    tile_face: &MatsynthSkinTextures,
    tile_mucosa: &MatsynthSkinTextures,
    center: Vec3,
    span: f32,
    az_deg: f32,
    el_deg: f32,
    bump_strength: f32,
) {
    let (sa, ca) = az_deg.to_radians().sin_cos();
    let (se, ce) = el_deg.to_radians().sin_cos();
    let eye = vec3(sa * ce, se, ca * ce).normalize();
    let fwd = -eye;
    let right = fwd.cross(Vec3::Y).normalize_or(Vec3::X);
    let up = right.cross(fwd).normalize_or(Vec3::Y);
    let key = (right * 0.42 + up * 0.56 + eye * 0.71).normalize();
    let fill = (right * -0.62 + up * 0.24 + eye * 0.75).normalize();
    let rim = (right * -0.35 + up * 0.50 - eye * 0.79).normalize();
    let scale = h as f32 / span;
    let hw = w as f32 * 0.5;
    let hh = h as f32 * 0.5;
    let tris = as_tris(&grown.indices);

    let mut zbuf = vec![f32::INFINITY; w * h];
    let proj: Vec<[f32; 3]> = grown
        .positions
        .iter()
        .map(|&p| {
            let d = p - center;
            [hw + d.dot(right) * scale, hh - d.dot(up) * scale, d.dot(fwd)]
        })
        .collect();

    let sss_tint = [1.0f32, 0.36, 0.20];
    let mel_tint = [
        (base_rgb[0] * 0.42).clamp(0.02, 0.9),
        (base_rgb[1] * 0.30).clamp(0.015, 0.8),
        (base_rgb[2] * 0.25).clamp(0.01, 0.7),
    ];
    let fl_tint = [
        (base_rgb[0] * 1.10 + 0.05).clamp(0.05, 0.98),
        (base_rgb[1] * 0.48).clamp(0.02, 0.8),
        (base_rgb[2] * 0.44).clamp(0.02, 0.8),
    ];
    let tile_mean = [0.64f32, 0.45, 0.35];

    let sample_triplanar = |tile: &MatsynthSkinTextures, rp: Vec3, rn: Vec3| -> ([f32; 3], [f32; 3], f32, f32) {
        let freq = 1.0 / tile.physical_size_m.max(0.01);
        let ax = rn.x.abs().powi(4);
        let ay = rn.y.abs().powi(4);
        let az = rn.z.abs().powi(4);
        let sum = (ax + ay + az).max(1e-5);
        let (wx, wy, wz) = (ax / sum, ay / sum, az / sum);
        let sx = tile.sample(rp.z * freq, rp.y * freq);
        let sy = tile.sample(rp.x * freq, rp.z * freq);
        let sz = tile.sample(rp.x * freq, rp.y * freq);
        let alb = [
            sx.0[0] * wx + sy.0[0] * wy + sz.0[0] * wz,
            sx.0[1] * wx + sy.0[1] * wy + sz.0[1] * wz,
            sx.0[2] * wx + sy.0[2] * wy + sz.0[2] * wz,
        ];
        // Blend tangent micro-normals into world-space perturbation vector.
        let pert = vec3(
            (sy.1[0] * wy + sz.1[0] * wz) * bump_strength,
            (sx.1[1] * wx + sz.1[1] * wz) * bump_strength,
            (sx.1[0] * wx + sy.1[1] * wy) * bump_strength,
        );
        let rough = sx.2 * wx + sy.2 * wy + sz.2 * wz;
        let ao = sx.3 * wx + sy.3 * wy + sz.3 * wz;
        (alb, pert.to_array(), rough, ao)
    };

    for &[a, b, c] in &tris {
        let (ia, ib, ic) = (a as usize, b as usize, c as usize);
        let (p0, p1, p2) = (proj[ia], proj[ib], proj[ic]);
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
        if area.abs() < 1e-6 {
            continue;
        }
        let inv = 1.0 / area;
        let x0 = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as isize;
        let x1 = (p0[0].max(p1[0]).max(p2[0]).ceil() as isize).min(w as isize - 1);
        let y0 = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as isize;
        let y1 = (p0[1].max(p1[1]).max(p2[1]).ceil() as isize).min(h as isize - 1);
        if x0 > x1 || y0 > y1 {
            continue;
        }
        let (ma, mb, mc) = (grown.skin_masks[ia], grown.skin_masks[ib], grown.skin_masks[ic]);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let w0 = ((p1[0] - px) * (p2[1] - py) - (p1[1] - py) * (p2[0] - px)) * inv;
                let w1 = ((p2[0] - px) * (p0[1] - py) - (p2[1] - py) * (p0[0] - px)) * inv;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let zv = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                let idx = y as usize * w + x as usize;
                if zv >= zbuf[idx] {
                    continue;
                }
                zbuf[idx] = zv;
                let rp = grown.rest_positions[ia] * w0 + grown.rest_positions[ib] * w1 + grown.rest_positions[ic] * w2;
                let mut n = (grown.normals[ia] * w0 + grown.normals[ib] * w1 + grown.normals[ic] * w2).normalize_or(eye);
                if n.dot(eye) < 0.0 {
                    n = -n;
                }
                let dom_m = if w0 >= w1 && w0 >= w2 { ma } else if w1 >= w2 { mb } else { mc };
                let tile = match dom_m.chart {
                    SkinChartRegion::Face | SkinChartRegion::Lips => tile_face,
                    SkinChartRegion::PelvicMucosa => tile_mucosa,
                    _ => tile_body,
                };
                let (t_alb, pert, t_rough, t_ao) = sample_triplanar(tile, rp, n);
                let n_bump = (n + vec3(pert[0], pert[1], pert[2])).normalize_or(n);

                let mel = ma.melanin * w0 + mb.melanin * w1 + mc.melanin * w2;
                let fl = ma.flush * w0 + mb.flush * w1 + mc.flush * w2;
                let m_rough = ma.roughness * w0 + mb.roughness * w1 + mc.roughness * w2;
                let moist = ma.moisture * w0 + mb.moisture * w1 + mc.moisture * w2;

                // Blend vertex color with MatSynth micro-variation ratio (preserves character skin tone).
                let vc0 = grown.colors[ia];
                let vc1 = grown.colors[ib];
                let vc2 = grown.colors[ic];
                let mut alb = [
                    (vc0[0] * w0 + vc1[0] * w1 + vc2[0] * w2) * (t_alb[0] / tile_mean[0]).clamp(0.65, 1.30),
                    (vc0[1] * w0 + vc1[1] * w1 + vc2[1] * w2) * (t_alb[1] / tile_mean[1]).clamp(0.65, 1.30),
                    (vc0[2] * w0 + vc1[2] * w1 + vc2[2] * w2) * (t_alb[2] / tile_mean[2]).clamp(0.65, 1.30),
                ];
                let mel_w = ((mel - 0.14).max(0.0) * 0.95).clamp(0.0, 0.58);
                let fl_w = ((fl - 0.08).max(0.0) * 0.72).clamp(0.0, 0.56);
                for ch in 0..3 {
                    alb[ch] = alb[ch] * (1.0 - mel_w) + mel_tint[ch] * mel_w;
                    alb[ch] = alb[ch] * (1.0 - fl_w) + fl_tint[ch] * fl_w;
                }

                // Dual-lobe warm SSS wrap diffuse + Blinn-GGX microfacet specular + soft fill/rim.
                let ndl = n_bump.dot(key);
                let wrap = ((ndl + 0.35) / 1.35).clamp(0.0, 1.0);
                let sss_band = (1.0 - (ndl.abs() * 2.1).clamp(0.0, 1.0)).powf(1.8) * 0.22;
                let fill_l = n_bump.dot(fill).max(0.0) * 0.26;
                let rim_l = (1.0 - n_bump.dot(eye).max(0.0)).powf(3.0) * n_bump.dot(rim).max(0.0) * 0.22;

                let rough = (0.55 * m_rough + 0.45 * t_rough - 0.18 * moist).clamp(0.14, 0.90);
                let hvec = (key + eye).normalize();
                let ndh = n_bump.dot(hvec).max(0.0);
                let shin = (2.0 / (rough * rough + 0.015)).clamp(4.0, 180.0);
                let fres = 0.028 + 0.972 * (1.0 - n_bump.dot(eye).max(0.0)).powf(5.0);
                let spec_gain = (0.16 + 0.42 * moist) * (1.0 - 0.55 * rough);
                let spec = ndh.powf(shin) * (0.25 + 1.8 * fres) * spec_gain;

                let to_u8 = |v: f32| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
                let amb = 0.14 * t_ao;
                let r_lin = alb[0] * (amb + 0.86 * wrap * t_ao + fill_l) + sss_tint[0] * sss_band * alb[0] + spec + rim_l * 0.95;
                let g_lin = alb[1] * (amb + 0.84 * wrap * t_ao + fill_l) + sss_tint[1] * sss_band * alb[1] + spec + rim_l * 0.88;
                let b_lin = alb[2] * (amb + 0.81 * wrap * t_ao + fill_l) + sss_tint[2] * sss_band * alb[2] + spec + rim_l * 0.82;
                img.put_pixel((ox + x as usize) as u32, (oy + y as usize) as u32, Rgb([to_u8(r_lin), to_u8(g_lin), to_u8(b_lin)]));
            }
        }
    }
}

fn render_textured_gallery(
    meshes: &[(String, GrownHuman)],
    tile_body: &MatsynthSkinTextures,
    tile_face: &MatsynthSkinTextures,
    tile_mucosa: &MatsynthSkinTextures,
    path: &PathBuf,
) -> Result<(), String> {
    let tw = 260usize;
    let th = 420usize;
    let pad = 6usize;
    let mut img = RgbImage::from_pixel(
        (meshes.len() * tw + (meshes.len() + 1) * pad) as u32,
        (th + 2 * pad) as u32,
        Rgb([18, 20, 26]),
    );
    for (i, (_, g)) in meshes.iter().enumerate() {
        let h = g.positions.iter().map(|p| p.y).fold(0.0f32, f32::max);
        render_mesh_pbr(
            &mut img,
            pad + i * (tw + pad),
            pad,
            tw,
            th,
            g,
            BENCHMARKS[i].skin_rgb,
            tile_body,
            tile_face,
            tile_mucosa,
            vec3(0.0, h * 0.50, 0.0),
            h * 1.07,
            16.0,
            4.0,
            0.10,
        );
    }
    img.save(path).map_err(|e| e.to_string())
}

fn render_textured_faces(
    meshes: &[(String, GrownHuman)],
    tile_body: &MatsynthSkinTextures,
    tile_face: &MatsynthSkinTextures,
    tile_mucosa: &MatsynthSkinTextures,
    path: &PathBuf,
) -> Result<(), String> {
    let tw = 260usize;
    let th = 300usize;
    let pad = 6usize;
    let mut img = RgbImage::from_pixel(
        (meshes.len() * tw + (meshes.len() + 1) * pad) as u32,
        (th + 2 * pad) as u32,
        Rgb([18, 20, 26]),
    );
    for (i, (_, g)) in meshes.iter().enumerate() {
        let h = g.positions.iter().map(|p| p.y).fold(0.0f32, f32::max);
        render_mesh_pbr(
            &mut img,
            pad + i * (tw + pad),
            pad,
            tw,
            th,
            g,
            BENCHMARKS[i].skin_rgb,
            tile_body,
            tile_face,
            tile_mucosa,
            vec3(0.0, h * 0.922, 0.05),
            0.27,
            16.0,
            4.0,
            0.16,
        );
    }
    img.save(path).map_err(|e| e.to_string())
}

fn render_gallery(meshes: &[(String, GrownHuman)], path: &PathBuf) -> Result<(), String> {
    let tw = 240usize;
    let th = 380usize;
    let pad = 6usize;
    let mut img = RgbImage::from_pixel(
        (meshes.len() * tw + (meshes.len() + 1) * pad) as u32,
        (th + 2 * pad) as u32,
        Rgb([20, 22, 28]),
    );
    for (i, (_, g)) in meshes.iter().enumerate() {
        let tris = as_tris(&g.indices);
        let h = g.positions.iter().map(|p| p.y).fold(1.75f32, f32::max);
        render_mesh(
            &mut img,
            pad + i * (tw + pad),
            pad,
            tw,
            th,
            &g.positions,
            &g.normals,
            Some(&g.colors),
            [0.65, 0.46, 0.36],
            &tris,
            vec3(0.0, h * 0.50, 0.0),
            h * 1.08,
            16.0,
            4.0,
        );
    }
    img.save(path).map_err(|e| e.to_string())
}

fn render_male_options_sheet(
    cage: &BaseCage,
    basis: &GennyV5Basis,
    path: &PathBuf,
) -> Result<(), String> {
    let presets = [
        PelvicAnatomyParams::default(),
        PelvicAnatomyParams {
            foreskin: 1.0,
            ..PelvicAnatomyParams::default()
        },
        PelvicAnatomyParams {
            girth_scale: 1.25,
            length_scale: 1.15,
            ..PelvicAnatomyParams::default()
        },
    ];
    let tw = 260usize;
    let th = 300usize;
    let pad = 6usize;
    let mut img = RgbImage::from_pixel(
        (presets.len() * tw + (presets.len() + 1) * pad) as u32,
        (2 * th + 3 * pad) as u32,
        Rgb([20, 22, 28]),
    );
    let drive = PelvicTissueDrive::default();
    for (i, params) in presets.iter().copied().enumerate() {
        let opts = BuildOptions {
            subd_levels: 1,
            pelvis_refine_levels: 1,
            anatomy_params: params,
        };
        let g = basis.build_archetype(cage, Archetype::MuscularMale, true, &drive, &opts);
        let tris = as_tris(&g.indices);
        let h = g.positions.iter().map(|p| p.y).fold(1.85f32, f32::max);
        let crotch_y = g
            .positions
            .iter()
            .filter(|p| p.x.abs() < 0.008 && p.y > 0.35 * h && p.y < 0.56 * h)
            .map(|p| p.y)
            .fold(0.47 * h, f32::min);
        let pel_c = vec3(0.0, crotch_y + 0.015, 0.04);
        let ox = pad + i * (tw + pad);
        render_mesh(&mut img, ox, pad, tw, th, &g.positions, &g.normals, Some(&g.colors), [0.62, 0.43, 0.33], &tris, pel_c, 0.30, 18.0, -18.0);
        render_mesh(&mut img, ox, pad + th + pad, tw, th, &g.positions, &g.normals, Some(&g.colors), [0.62, 0.43, 0.33], &tris, pel_c, 0.30, 82.0, -6.0);
    }
    img.save(path).map_err(|e| e.to_string())
}

fn render_animated_sheet(grown: &GrownHuman, path: &PathBuf) -> Result<(), String> {
    let tw = 240usize;
    let th = 300usize;
    let pad = 6usize;
    let h = grown.positions.iter().map(|p| p.y).fold(1.75f32, f32::max);
    let crotch_y = grown
        .positions
        .iter()
        .filter(|p| p.x.abs() < 0.008 && p.y > 0.35 * h && p.y < 0.56 * h)
        .map(|p| p.y)
        .fold(0.46 * h, f32::min);
    let frames = [
        (MotionKind::Idle, 0.0f32),
        (MotionKind::Walk, 0.0),
        (MotionKind::Walk, 0.25),
        (MotionKind::Walk, 0.50),
        (MotionKind::Walk, 0.75),
        (MotionKind::Run, 0.35),
    ];
    let mut img = RgbImage::from_pixel((6 * tw + 7 * pad) as u32, (2 * th + 3 * pad) as u32, Rgb([20, 22, 28]));
    let tris = as_tris(&grown.indices);
    for (i, &(kind, phase)) in frames.iter().enumerate() {
        let (pos, nrm) = grown.posed(&pose_for_motion(kind, phase));
        let ox = pad + i * (tw + pad);
        render_mesh(&mut img, ox, pad, tw, th, &pos, &nrm, Some(&grown.colors), [0.65, 0.46, 0.36], &tris, vec3(0.0, h * 0.50, 0.0), h * 1.08, 22.0, 4.0);
        render_mesh(&mut img, ox, pad + th + pad, tw, th, &pos, &nrm, Some(&grown.colors), [0.65, 0.46, 0.36], &tris, vec3(0.0, crotch_y + 0.005, 0.02), 0.28, 18.0, -24.0);
    }
    img.save(path).map_err(|e| e.to_string())
}
