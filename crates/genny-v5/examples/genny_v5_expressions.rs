// SPDX-License-Identifier: GPL-3.0-only

//! Renders high-res MatSynth PBR facial expression proof sheets with procedural
//! eyeballs, warm dual-lobe SSS, dynamic compression wrinkles, and a live
//! `FaceInstinct` + `LivingHuman` timeline.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use bevy_math::{Vec3, vec3};
use foreplay_motion::{FaceContext, FaceInstinct, FaceMuscleState, RigClass};
use foreplay_physiology::plugin::PelvicTissueDrive;
use foreplay_skin::{Drive, Physique, Surroundings};
use genny_v5::{
    Archetype, BaseCage, BuildOptions, DEFAULT_IRIS_RGB, FacialMuscleRig, GennyV5Basis, GrownHuman,
    LivingHuman, MatsynthSkinSpec, MatsynthSkinTextures, PosedFace, SkinChartRegion, SkinSwatch,
    measure_height,
};
use image::{Rgb, RgbImage};

const BENCH_TONES: [(Archetype, [f32; 3], [f32; 3]); 5] = [
    (Archetype::SlimAthleticFemale, [0.68, 0.49, 0.39], [0.22, 0.44, 0.56]),
    (Archetype::CurvyFemale, [0.64, 0.45, 0.35], [0.34, 0.24, 0.16]),
    (Archetype::HourglassFemale, [0.66, 0.47, 0.37], [0.24, 0.18, 0.13]),
    (Archetype::MuscularMale, [0.62, 0.43, 0.33], [0.24, 0.42, 0.54]),
    (Archetype::LeanMale, [0.60, 0.42, 0.33], [0.28, 0.36, 0.26]),
];

fn as_tris(indices: &[u32]) -> Vec<[u32; 3]> {
    indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect()
}

#[allow(clippy::too_many_arguments)]
fn rasterize_face_and_eyes(
    img: &mut RgbImage,
    ox: usize,
    oy: usize,
    w: usize,
    h: usize,
    human: &GrownHuman,
    posed: &PosedFace,
    base_rgb: [f32; 3],
    tile_face: &MatsynthSkinTextures,
    tile_body: &MatsynthSkinTextures,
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
    let key = (right * 0.40 + up * 0.56 + eye * 0.72).normalize();
    let fill = (right * -0.60 + up * 0.22 + eye * 0.77).normalize();
    let rim = (right * -0.35 + up * 0.52 - eye * 0.78).normalize();
    let scale = h as f32 / span;
    let hw = w as f32 * 0.5;
    let hh = h as f32 * 0.5;
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;

    let mut zbuf = vec![f32::INFINITY; w * h];
    let proj_body: Vec<[f32; 3]> = posed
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
        (base_rgb[0] * 1.12 + 0.05).clamp(0.05, 0.98),
        (base_rgb[1] * 0.46).clamp(0.02, 0.8),
        (base_rgb[2] * 0.42).clamp(0.02, 0.8),
    ];
    let tile_mean = [0.64f32, 0.45, 0.35];

    let body_tris = as_tris(&human.indices);
    for &[a, b, c] in &body_tris {
        let (ia, ib, ic) = (a as usize, b as usize, c as usize);
        let (p0, p1, p2) = (proj_body[ia], proj_body[ib], proj_body[ic]);
        // Fast reject triangles far outside tile viewport.
        if p0[2].min(p1[2]).min(p2[2]) > span * 1.2 {
            continue;
        }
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
        let (ma, mb, mc) = (human.skin_masks[ia], human.skin_masks[ib], human.skin_masks[ic]);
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
                let rp = human.rest_positions[ia] * w0 + human.rest_positions[ib] * w1 + human.rest_positions[ic] * w2;
                let mut n = (posed.normals[ia] * w0 + posed.normals[ib] * w1 + posed.normals[ic] * w2).normalize_or(eye);
                let raw_n_dot_eye = n.dot(eye);
                if raw_n_dot_eye < 0.0 {
                    n = -n;
                }
                let dom_m = if w0 >= w1 && w0 >= w2 { ma } else if w1 >= w2 { mb } else { mc };
                let cavity_shade = if raw_n_dot_eye < -0.20
                    && matches!(dom_m.chart, SkinChartRegion::Lips)
                {
                    0.35
                } else {
                    1.0
                };
                let tile = match dom_m.chart {
                    SkinChartRegion::Face | SkinChartRegion::Lips => tile_face,
                    _ => tile_body,
                };
                let freq = 1.0 / tile.physical_size_m.max(0.01);
                let ax = n.x.abs().powi(4);
                let ay = n.y.abs().powi(4);
                let az = n.z.abs().powi(4);
                let sum = (ax + ay + az).max(1e-5);
                let sx = tile.sample(rp.z * freq, rp.y * freq);
                let sy = tile.sample(rp.x * freq, rp.z * freq);
                let sz = tile.sample(rp.x * freq, rp.y * freq);
                let t_alb = [
                    (sx.0[0] * ax + sy.0[0] * ay + sz.0[0] * az) / sum,
                    (sx.0[1] * ax + sy.0[1] * ay + sz.0[1] * az) / sum,
                    (sx.0[2] * ax + sy.0[2] * ay + sz.0[2] * az) / sum,
                ];
                let t_ao = (sx.3 * ax + sy.3 * ay + sz.3 * az) / sum;
                let t_rough = (sx.2 * ax + sy.2 * ay + sz.2 * az) / sum;
                let pert = vec3(
                    (sy.1[0] * ay + sz.1[0] * az) / sum * 0.14,
                    (sx.1[1] * ax + sz.1[1] * az) / sum * 0.14,
                    (sx.1[0] * ax + sy.1[1] * ay) / sum * 0.14,
                );
                let n_b = (n + pert).normalize_or(n);

                let wr = posed.wrinkle_strain[ia] * w0
                    + posed.wrinkle_strain[ib] * w1
                    + posed.wrinkle_strain[ic] * w2;
                let wrinkle_ao = (1.0 - 0.11 * wr.clamp(0.0, 1.0)).clamp(0.87, 1.0);

                let mel = ma.melanin * w0 + mb.melanin * w1 + mc.melanin * w2;
                let fl = ma.flush * w0 + mb.flush * w1 + mc.flush * w2;
                let moist = ma.moisture * w0 + mb.moisture * w1 + mc.moisture * w2;
                let m_rough = ma.roughness * w0 + mb.roughness * w1 + mc.roughness * w2;

                let mut alb = [
                    base_rgb[0] * (t_alb[0] / tile_mean[0]).clamp(0.75, 1.25),
                    base_rgb[1] * (t_alb[1] / tile_mean[1]).clamp(0.75, 1.25),
                    base_rgb[2] * (t_alb[2] / tile_mean[2]).clamp(0.75, 1.25),
                ];
                let mel_w = ((mel - 0.14).max(0.0) * 0.85).clamp(0.0, 0.50);
                let fl_w = ((fl - 0.08).max(0.0) * 0.78).clamp(0.0, 0.62);
                for ch in 0..3 {
                    alb[ch] = alb[ch] * (1.0 - mel_w) + mel_tint[ch] * mel_w;
                    alb[ch] = alb[ch] * (1.0 - fl_w) + fl_tint[ch] * fl_w;
                    alb[ch] *= wrinkle_ao * cavity_shade;
                }

                let ndl = n_b.dot(key);
                let wrap = ((ndl + 0.35) / 1.35).clamp(0.0, 1.0);
                let sss = (1.0 - (ndl.abs() * 2.1).clamp(0.0, 1.0)).powf(1.8) * 0.22;
                let fill_l = n_b.dot(fill).max(0.0) * 0.26;
                let rim_l = (1.0 - n_b.dot(eye).max(0.0)).powf(3.0) * n_b.dot(rim).max(0.0) * 0.20;
                let rough = (0.55 * m_rough + 0.45 * t_rough - 0.20 * moist).clamp(0.14, 0.90);
                let hvec = (key + eye).normalize();
                let shin = (2.0 / (rough * rough + 0.015)).clamp(4.0, 180.0);
                let spec = n_b.dot(hvec).max(0.0).powf(shin) * (0.14 + 0.46 * moist) * (1.0 - 0.55 * rough);

                let amb = 0.15 * t_ao;
                img.put_pixel(
                    (ox + x as usize) as u32,
                    (oy + y as usize) as u32,
                    Rgb([
                        to_u8(alb[0] * (amb + 0.85 * wrap * t_ao + fill_l) + sss_tint[0] * sss * alb[0] + spec + rim_l),
                        to_u8(alb[1] * (amb + 0.83 * wrap * t_ao + fill_l) + sss_tint[1] * sss * alb[1] + spec + rim_l * 0.92),
                        to_u8(alb[2] * (amb + 0.80 * wrap * t_ao + fill_l) + sss_tint[2] * sss * alb[2] + spec + rim_l * 0.85),
                    ]),
                );
            }
        }
    }

    // Draw procedural glossy eyeballs (`EyeL` + `EyeR`) sharing the exact same z-buffer!
    let proj_eye: Vec<[f32; 3]> = posed
        .eye_positions
        .iter()
        .map(|&p| {
            let d = p - center;
            [hw + d.dot(right) * scale, hh - d.dot(up) * scale, d.dot(fwd)]
        })
        .collect();
    for tri in posed.eye_indices.chunks_exact(3) {
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (p0, p1, p2) = (proj_eye[ia], proj_eye[ib], proj_eye[ic]);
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
                let n = (posed.eye_normals[ia] * w0 + posed.eye_normals[ib] * w1 + posed.eye_normals[ic] * w2).normalize_or(eye);
                let c0 = posed.eye_colors[ia];
                let c1 = posed.eye_colors[ib];
                let c2 = posed.eye_colors[ic];
                let alb = [
                    c0[0] * w0 + c1[0] * w1 + c2[0] * w2,
                    c0[1] * w0 + c1[1] * w1 + c2[1] * w2,
                    c0[2] * w0 + c1[2] * w1 + c2[2] * w2,
                ];
                let dif = ((n.dot(key) + 0.35) / 1.35).clamp(0.0, 1.0) * 0.85 + 0.18;
                let hvec = (key + eye).normalize();
                let glint = n.dot(hvec).max(0.0).powf(96.0) * 0.95;
                img.put_pixel(
                    (ox + x as usize) as u32,
                    (oy + y as usize) as u32,
                    Rgb([
                        to_u8(alb[0] * dif + glint),
                        to_u8(alb[1] * dif + glint),
                        to_u8(alb[2] * dif + glint),
                    ]),
                );
            }
        }
    }
}

fn save_to_both(img: &RgbImage, name: &str, out_a: &Path, out_b: &Path) -> Result<(), String> {
    img.save(out_a.join(name)).map_err(|e| e.to_string())?;
    img.save(out_b.join(name)).map_err(|e| e.to_string())
}

fn render_expression_grid(
    human: &GrownHuman,
    rig: &FacialMuscleRig,
    base_rgb: [f32; 3],
    iris_rgb: [f32; 3],
    tile_face: &MatsynthSkinTextures,
    tile_body: &MatsynthSkinTextures,
) -> RgbImage {
    let presets = [
        ("neutral", FaceMuscleState::neutral()),
        ("smile", FaceMuscleState::smile()),
        ("big_smile", FaceMuscleState::big_smile()),
        ("smirk", FaceMuscleState::smirk()),
        ("wink", FaceMuscleState::wink()),
        ("surprised", FaceMuscleState::surprised()),
        ("angry", FaceMuscleState::angry()),
        ("sad", FaceMuscleState::sad()),
    ];
    let tw = 260usize;
    let th = 280usize;
    let pad = 6usize;
    let mut img = RgbImage::from_pixel(
        (4 * tw + 5 * pad) as u32,
        (2 * th + 3 * pad) as u32,
        Rgb([18, 20, 26]),
    );
    let h = measure_height(&human.positions).unwrap_or(1.75);
    let face_c = vec3(0.0, h * 0.922, 0.055);
    for (i, (_, state)) in presets.iter().enumerate() {
        let col = i % 4;
        let row = i / 4;
        let ox = pad + col * (tw + pad);
        let oy = pad + row * (th + pad);
        let posed = rig.apply_into_mesh(human, &state.values, iris_rgb);
        rasterize_face_and_eyes(&mut img, ox, oy, tw, th, human, &posed, base_rgb, tile_face, tile_body, face_c, 0.255, 14.0, 3.0);
    }
    img
}

fn main() -> Result<(), String> {
    let proof_dir = PathBuf::from("/tmp/genny-v5-proof");
    let asset_dir = PathBuf::from("docs/amok/genny-v5-facial-instinct/assets");
    std::fs::create_dir_all(&proof_dir).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&asset_dir).map_err(|e| e.to_string())?;

    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();
    let drive = PelvicTissueDrive::default();
    let face_instinct = FaceInstinct::train_default_starter();

    let swatch = SkinSwatch::from_linear_rgb([0.64, 0.45, 0.35]);
    let tile_body = MatsynthSkinTextures::synthesize(MatsynthSkinSpec {
        size: 256,
        physical_size_m: 0.08,
        region: SkinChartRegion::Body,
        seed: 0x51A7_0001,
        swatch,
    });
    let tile_face = MatsynthSkinTextures::synthesize(MatsynthSkinSpec {
        size: 256,
        physical_size_m: 0.055,
        region: SkinChartRegion::Face,
        seed: 0x51A7_0002,
        swatch,
    });

    // 1. Female 8-expression grid (SlimAthleticFemale)
    let slim_f = basis.build_archetype(cage, Archetype::SlimAthleticFemale, true, &drive, &opts);
    let slim_f_rig = FacialMuscleRig::build(&slim_f);
    let f_img = render_expression_grid(&slim_f, &slim_f_rig, BENCH_TONES[0].1, BENCH_TONES[0].2, &tile_face, &tile_body);
    save_to_both(&f_img, "expressions_female_v1.png", &proof_dir, &asset_dir)?;

    // 2. Male 8-expression grid (MuscularMale)
    let musc_m = basis.build_archetype(cage, Archetype::MuscularMale, true, &drive, &opts);
    let musc_m_rig = FacialMuscleRig::build(&musc_m);
    let m_img = render_expression_grid(&musc_m, &musc_m_rig, BENCH_TONES[3].1, BENCH_TONES[3].2, &tile_face, &tile_body);
    save_to_both(&m_img, "expressions_male_v1.png", &proof_dir, &asset_dir)?;

    // 3. All 5 smiling with procedural eyeballs + MatSynth PBR skin
    let tw = 260usize;
    let th = 280usize;
    let pad = 6usize;
    let mut s5 = RgbImage::from_pixel((5 * tw + 6 * pad) as u32, (th + 2 * pad) as u32, Rgb([18, 20, 26]));
    let smile = FaceMuscleState::smile();
    for (i, &(arch, rgb, iris)) in BENCH_TONES.iter().enumerate() {
        let g = basis.build_archetype(cage, arch, true, &drive, &opts);
        let rig = FacialMuscleRig::build(&g);
        let posed = rig.apply_into_mesh(&g, &smile.values, iris);
        let h = measure_height(&g.positions).unwrap_or(1.75);
        rasterize_face_and_eyes(&mut s5, pad + i * (tw + pad), pad, tw, th, &g, &posed, rgb, &tile_face, &tile_body, vec3(0.0, h * 0.922, 0.055), 0.255, 14.0, 3.0);
    }
    save_to_both(&s5, "all5_smiles_v1.png", &proof_dir, &asset_dir)?;

    // 4. Live FaceInstinct + LivingHuman 6-frame timeline
    let scenarios: [(Drive, [f32; 8], [f32; 2], [f32; 2], f32); 6] = [
        (Drive::REST, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0], [0.0, 0.0], 0.5),
        (Drive::REST, [0.75, 0.35, 0.2, 0.90, 0.0, 0.0, 0.0, 0.0], [0.15, 0.05], [0.0, 0.0], 0.5),
        (Drive::REST, [0.95, 0.80, 0.3, 1.00, 0.0, 0.0, 0.2, 0.0], [-0.1, 0.1], [0.35, 0.40], 0.5),
        (Drive::REST, [0.0, 0.85, 0.0, 0.0, 0.0, 0.0, 0.95, 0.0], [0.65, 0.35], [0.0, 0.25], 0.5),
        (Drive::REST, [-0.85, 0.75, 0.75, 0.0, 0.3, 0.0, 0.0, 0.25], [-0.35, -0.1], [0.0, 0.0], 0.5),
        (Drive::run(3.8), [-0.25, 0.85, 0.2, 0.0, 0.95, 0.15, 0.0, 0.0], [0.0, 0.0], [0.0, 0.55], 75.0),
    ];
    let mut tl = RgbImage::from_pixel((6 * tw + 7 * pad) as u32, (th + 2 * pad) as u32, Rgb([18, 20, 26]));
    let mut living = LivingHuman::new(Physique::default(), Surroundings::at(27.0));
    let mut state = FaceMuscleState::neutral();
    for (i, &(ref drv, emo, gaze, speech, secs)) in scenarios.iter().enumerate() {
        let mut live_slim_f = slim_f.clone();
        let fd = living.step(secs, drv, emo, gaze, speech);
        living.modulate_skin_masks(&mut live_slim_f);
        let ctx = FaceContext::from_array(fd.to_array());
        // Step checked through strict /rig/biped/face isolation!
        for _ in 0..8 {
            face_instinct
                .step_checked(&RigClass::BipedFace, &ctx, &mut state, 0.04)
                .map_err(|e| e.to_string())?;
        }
        let posed = slim_f_rig.apply_into_mesh(&live_slim_f, &state.values, DEFAULT_IRIS_RGB);
        let h = measure_height(&live_slim_f.positions).unwrap_or(1.75);
        rasterize_face_and_eyes(&mut tl, pad + i * (tw + pad), pad, tw, th, &live_slim_f, &posed, BENCH_TONES[0].1, &tile_face, &tile_body, vec3(0.0, h * 0.922, 0.055), 0.255, 14.0, 3.0);
    }
    save_to_both(&tl, "instinct_face_timeline_v1.png", &proof_dir, &asset_dir)?;
    println!("WROTE all 4 facial Instinct PBR proof sheets to {} and {}", proof_dir.display(), asset_dir.display());
    Ok(())
}
