// SPDX-License-Identifier: GPL-3.0-only

//! Wave 2 (`living-face-physics-2036`) v3 facial proof sheet renderer:
//! - Unobstructed watertight `OralCavity` (ivory teeth, dark crimson hood, tongue)
//!   framed by the C¹ inner mouth-slit membrane recess
//! - Exact barycentric eyebrows, eyelashes, and 5-preset scalp hair groom
//! - 2D Cauchy-Green surface strain tensor (`C = F^T F`) wrinkle embossing & AO
//! - Biophysical Beer-Lambert chromophores (Fitzpatrick I–VI) & Burley SSS
//! - Ocular cornea Schlick Fresnel (`IOR = 1.336`) + wet tear meniscus strip
//! - Live `SpeechVisemeDriver` + `FaceMicroLife` + `LivingHuman` 6-frame timeline

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use bevy_math::{Quat, Vec3, vec3};
use foreplay_motion::{FaceMicroLife, FaceMuscleState, MicroExpressionKind, SpeechVisemeDriver};
use foreplay_physiology::plugin::PelvicTissueDrive;
use foreplay_skin::{Drive, Physique, Surroundings};
use genny_v5::{
    Archetype, BaseCage, BiophysicalChromophores, BuildOptions, BurleyDiffusionProfile,
    DEFAULT_IRIS_RGB, FaceAndScalpGroom, FacialMuscleRig, GennyV5Basis, GrownHuman,
    HairColorPreset, HairMesh, HairStylePreset, LivingHuman, MatsynthSkinSpec,
    MatsynthSkinTextures, OralCavity, OralMesh, PosedFace, SkinChartRegion, SkinSwatch,
    StrainSample, SurfaceStrainSolver, cornea_fresnel_schlick, measure_height,
};
use image::{Rgb, RgbImage};

struct ArchetypeLook {
    arch: Archetype,
    fitzpatrick: u8,
    iris_rgb: [f32; 3],
    hair_style: HairStylePreset,
    hair_color: HairColorPreset,
}

const BENCH_LOOKS: [ArchetypeLook; 5] = [
    ArchetypeLook {
        arch: Archetype::SlimAthleticFemale,
        fitzpatrick: 2,
        iris_rgb: [0.22, 0.44, 0.56],
        hair_style: HairStylePreset::LongWaves,
        hair_color: HairColorPreset::Auburn,
    },
    ArchetypeLook {
        arch: Archetype::CurvyFemale,
        fitzpatrick: 4,
        iris_rgb: [0.30, 0.20, 0.12],
        hair_style: HairStylePreset::BobWaves,
        hair_color: HairColorPreset::Espresso,
    },
    ArchetypeLook {
        arch: Archetype::HourglassFemale,
        fitzpatrick: 1,
        iris_rgb: [0.26, 0.46, 0.40],
        hair_style: HairStylePreset::LongWaves,
        hair_color: HairColorPreset::HoneyBlonde,
    },
    ArchetypeLook {
        arch: Archetype::MuscularMale,
        fitzpatrick: 3,
        iris_rgb: [0.24, 0.42, 0.54],
        hair_style: HairStylePreset::ShortCrop,
        hair_color: HairColorPreset::Chestnut,
    },
    ArchetypeLook {
        arch: Archetype::LeanMale,
        fitzpatrick: 5,
        iris_rgb: [0.18, 0.12, 0.08],
        hair_style: HairStylePreset::SlickBack,
        hair_color: HairColorPreset::RavenBlack,
    },
];

fn as_tris(indices: &[u32]) -> Vec<[u32; 3]> {
    indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect()
}

fn build_face_strain_solver(human: &GrownHuman, rig: &FacialMuscleRig) -> SurfaceStrainSolver {
    let sc = rig.landmarks.scale;
    let roi: Vec<u32> = human
        .rest_positions
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            if p.y >= rig.landmarks.chin_y - 0.015 * sc
                && p.y <= rig.landmarks.brow_y + 0.045 * sc
                && p.z >= rig.landmarks.eye_center_l.z - 0.060 * sc
            {
                Some(i as u32)
            } else {
                None
            }
        })
        .collect();
    SurfaceStrainSolver::build(&human.rest_positions, &human.indices, &roi)
}

#[allow(clippy::too_many_arguments)]
fn rasterize_face_v3(
    img: &mut RgbImage,
    ox: usize,
    oy: usize,
    w: usize,
    h: usize,
    human: &GrownHuman,
    posed: &PosedFace,
    oral: &OralMesh,
    hair: &HairMesh,
    strain_solver: &SurfaceStrainSolver,
    strain_samples: &[StrainSample],
    chromo: &BiophysicalChromophores,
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

    let base_rgb = chromo.evaluate_skin_rgb();
    let burley = BurleyDiffusionProfile::from_chromophores(chromo);
    let swatch = chromo.to_skin_swatch();
    let mel_tint = swatch.melanin_tint;
    let fl_tint = swatch.flush_tint;
    let tile_mean = [0.64f32, 0.45, 0.35];

    // Map Cauchy-Green strain samples back to full vertex index for fast O(1) lookup.
    let mut cg_comp = vec![0.0f32; posed.positions.len()];
    for (&vi, s) in strain_solver.roi_vertices().iter().zip(strain_samples.iter()) {
        if let Some(slot) = cg_comp.get_mut(vi as usize) {
            *slot = s.compression;
        }
    }

    let mut zbuf = vec![f32::INFINITY; w * h];
    let proj_body: Vec<[f32; 3]> = posed
        .positions
        .iter()
        .map(|&p| {
            let d = p - center;
            [hw + d.dot(right) * scale, hh - d.dot(up) * scale, d.dot(fwd)]
        })
        .collect();

    let body_tris = as_tris(&human.indices);
    for &[a, b, c] in &body_tris {
        let (ia, ib, ic) = (a as usize, b as usize, c as usize);
        let (p0, p1, p2) = (proj_body[ia], proj_body[ib], proj_body[ic]);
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
                let rp = human.rest_positions[ia] * w0
                    + human.rest_positions[ib] * w1
                    + human.rest_positions[ic] * w2;
                let mut n = (posed.normals[ia] * w0
                    + posed.normals[ib] * w1
                    + posed.normals[ic] * w2)
                    .normalize_or(eye);
                let raw_n_dot_eye = n.dot(eye);
                if raw_n_dot_eye < 0.0 {
                    n = -n;
                }
                let dom_m = if w0 >= w1 && w0 >= w2 {
                    ma
                } else if w1 >= w2 {
                    mb
                } else {
                    mc
                };
                // Darken deeply recessed mouth-slit interior wall cleanly.
                let cavity_shade = if raw_n_dot_eye < -0.18
                    && matches!(dom_m.chart, SkinChartRegion::Lips)
                {
                    0.22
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
                let cg = cg_comp[ia] * w0 + cg_comp[ib] * w1 + cg_comp[ic] * w2;
                let wr_total = (0.55 * wr + 0.75 * cg).clamp(0.0, 1.0);
                let wrinkle_ao = (1.0 - 0.13 * wr_total).clamp(0.85, 1.0);

                let mel = ma.melanin * w0 + mb.melanin * w1 + mc.melanin * w2;
                let fl = ma.flush * w0 + mb.flush * w1 + mc.flush * w2;
                let moist = (ma.moisture * w0 + mb.moisture * w1 + mc.moisture * w2
                    + chromo.water_sheen * 0.25)
                    .clamp(0.0, 1.0);
                let m_rough = ma.roughness * w0 + mb.roughness * w1 + mc.roughness * w2;

                let mut alb = [
                    base_rgb[0] * (t_alb[0] / tile_mean[0]).clamp(0.75, 1.25),
                    base_rgb[1] * (t_alb[1] / tile_mean[1]).clamp(0.75, 1.25),
                    base_rgb[2] * (t_alb[2] / tile_mean[2]).clamp(0.75, 1.25),
                ];
                let mel_w = ((mel - 0.14).max(0.0) * 0.60).clamp(0.0, 0.36);
                let fl_w = ((fl - 0.08).max(0.0) * 0.75).clamp(0.0, 0.58);
                let is_lip = matches!(dom_m.chart, SkinChartRegion::Lips);
                let lip_rose = [
                    (base_rgb[0] * 0.78 + 0.12).clamp(0.08, 0.72),
                    (base_rgb[1] * 0.44 + 0.03).clamp(0.04, 0.42),
                    (base_rgb[2] * 0.46 + 0.04).clamp(0.04, 0.44),
                ];
                for c_idx in 0..3 {
                    alb[c_idx] = alb[c_idx] * (1.0 - mel_w) + mel_tint[c_idx] * mel_w;
                    alb[c_idx] = alb[c_idx] * (1.0 - fl_w) + fl_tint[c_idx] * fl_w;
                    if is_lip {
                        alb[c_idx] = alb[c_idx] * 0.42 + lip_rose[c_idx] * 0.58;
                    }
                    alb[c_idx] *= wrinkle_ao * cavity_shade;
                }

                let ndl = n_b.dot(key);
                let sss_wrap = burley.subsurface_wrap_rgb(ndl, 0.42);
                let fill_l = n_b.dot(fill).max(0.0) * 0.24;
                let rim_l = (1.0 - n_b.dot(eye).max(0.0)).powf(3.0) * n_b.dot(rim).max(0.0) * 0.20;
                let rough = (0.55 * m_rough + 0.45 * t_rough - 0.22 * moist).clamp(0.14, 0.90);
                let hvec = (key + eye).normalize();
                let shin = (2.0 / (rough * rough + 0.015)).clamp(4.0, 180.0);
                let spec = n_b.dot(hvec).max(0.0).powf(shin)
                    * (0.14 + 0.46 * moist)
                    * (1.0 - 0.52 * rough);
                let amb = 0.13 * t_ao;

                img.put_pixel(
                    (ox + x as usize) as u32,
                    (oy + y as usize) as u32,
                    Rgb([
                        to_u8(alb[0] * (amb + fill_l) + (alb[0] * 0.72 + sss_wrap[0] * 0.20) * t_ao + spec + rim_l),
                        to_u8(alb[1] * (amb + fill_l) + (alb[1] * 0.72 + sss_wrap[1] * 0.20) * t_ao + spec + rim_l * 0.92),
                        to_u8(alb[2] * (amb + fill_l) + (alb[2] * 0.72 + sss_wrap[2] * 0.20) * t_ao + spec + rim_l * 0.85),
                    ]),
                );
            }
        }
    }

    // Glossy procedural eyeballs with cornea Schlick Fresnel (`IOR = 1.336`).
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
                let n = (posed.eye_normals[ia] * w0
                    + posed.eye_normals[ib] * w1
                    + posed.eye_normals[ic] * w2)
                    .normalize_or(eye);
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
                let fres = cornea_fresnel_schlick(n.dot(eye).max(0.0));
                let glint = n.dot(hvec).max(0.0).powf(110.0) * 1.15 + fres * 0.42;
                img.put_pixel(
                    (ox + x as usize) as u32,
                    (oy + y as usize) as u32,
                    Rgb([
                        to_u8(alb[0] * dif + glint),
                        to_u8(alb[1] * dif + glint),
                        to_u8(alb[2] * dif + glint * 1.04),
                    ]),
                );
            }
        }
    }

    // Wet glossy tear meniscus strip along lower inner eyelid margin.
    let (tm_pos, tm_nrm, tm_col, tm_idx) = posed.tear_meniscus_mesh();
    let proj_tm: Vec<[f32; 3]> = tm_pos
        .iter()
        .map(|&p| {
            let d = p - center;
            [hw + d.dot(right) * scale, hh - d.dot(up) * scale, d.dot(fwd)]
        })
        .collect();
    for tri in tm_idx.chunks_exact(3) {
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (p0, p1, p2) = (proj_tm[ia], proj_tm[ib], proj_tm[ic]);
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
                let n = (tm_nrm[ia] * w0 + tm_nrm[ib] * w1 + tm_nrm[ic] * w2).normalize_or(eye);
                let alb = [
                    tm_col[ia][0] * w0 + tm_col[ib][0] * w1 + tm_col[ic][0] * w2,
                    tm_col[ia][1] * w0 + tm_col[ib][1] * w1 + tm_col[ic][1] * w2,
                    tm_col[ia][2] * w0 + tm_col[ib][2] * w1 + tm_col[ic][2] * w2,
                ];
                let hvec = (key + eye).normalize();
                let glint = n.dot(hvec).max(0.0).powf(64.0) * 1.1 + 0.18;
                img.put_pixel(
                    (ox + x as usize) as u32,
                    (oy + y as usize) as u32,
                    Rgb([
                        to_u8(alb[0] * 0.65 + glint),
                        to_u8(alb[1] * 0.65 + glint),
                        to_u8(alb[2] * 0.68 + glint * 1.05),
                    ]),
                );
            }
        }
    }

    // Watertight procedural OralCavity (teeth arches + dark crimson palate hood + tongue).
    let proj_oral: Vec<[f32; 3]> = oral
        .positions
        .iter()
        .map(|&p| {
            let d = p - center;
            [hw + d.dot(right) * scale, hh - d.dot(up) * scale, d.dot(fwd)]
        })
        .collect();
    for tri in oral.indices.chunks_exact(3) {
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (p0, p1, p2) = (proj_oral[ia], proj_oral[ib], proj_oral[ic]);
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
                let n = (oral.normals[ia] * w0 + oral.normals[ib] * w1 + oral.normals[ic] * w2)
                    .normalize_or(eye);
                let c0 = oral.colors[ia];
                let c1 = oral.colors[ib];
                let c2 = oral.colors[ic];
                let alb = [
                    c0[0] * w0 + c1[0] * w1 + c2[0] * w2,
                    c0[1] * w0 + c1[1] * w1 + c2[1] * w2,
                    c0[2] * w0 + c1[2] * w1 + c2[2] * w2,
                ];
                let dif = ((n.dot(key) + 0.28) / 1.28).clamp(0.0, 1.0) * 0.80 + 0.16;
                let hvec = (key + eye).normalize();
                let spec = n.dot(hvec).max(0.0).powf(52.0) * if alb[0] > 0.7 { 0.48 } else { 0.20 };
                img.put_pixel(
                    (ox + x as usize) as u32,
                    (oy + y as usize) as u32,
                    Rgb([
                        to_u8(alb[0] * dif + spec),
                        to_u8(alb[1] * dif + spec),
                        to_u8(alb[2] * dif + spec),
                    ]),
                );
            }
        }
    }

    // Exact barycentric eyebrows, eyelashes, and scalp hair ribbons with subtle anisotropic sheen.
    let proj_hair: Vec<[f32; 3]> = hair
        .positions
        .iter()
        .map(|&p| {
            let d = p - center;
            [hw + d.dot(right) * scale, hh - d.dot(up) * scale, d.dot(fwd)]
        })
        .collect();
    for tri in hair.indices.chunks_exact(3) {
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (p0, p1, p2) = (proj_hair[ia], proj_hair[ib], proj_hair[ic]);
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
                let mut n = (hair.normals[ia] * w0 + hair.normals[ib] * w1 + hair.normals[ic] * w2)
                    .normalize_or(eye);
                if n.dot(eye) < 0.0 {
                    n = -n;
                }
                let alb = [
                    hair.colors[ia][0] * w0 + hair.colors[ib][0] * w1 + hair.colors[ic][0] * w2,
                    hair.colors[ia][1] * w0 + hair.colors[ib][1] * w1 + hair.colors[ic][1] * w2,
                    hair.colors[ia][2] * w0 + hair.colors[ib][2] * w1 + hair.colors[ic][2] * w2,
                ];
                let dif = ((n.dot(key) + 0.45) / 1.45).clamp(0.0, 1.0) * 0.72 + 0.24;
                let fill_l = n.dot(fill).max(0.0) * 0.20;
                let hvec = (key + eye).normalize();
                let sheen = n.dot(hvec).max(0.0).powf(24.0) * 0.14;
                let rim_l = (1.0 - n.dot(eye).max(0.0)).powf(2.5) * n.dot(rim).max(0.0) * 0.16;
                img.put_pixel(
                    (ox + x as usize) as u32,
                    (oy + y as usize) as u32,
                    Rgb([
                        to_u8(alb[0] * (dif + fill_l) + sheen * (0.4 + alb[0]) + rim_l),
                        to_u8(alb[1] * (dif + fill_l) + sheen * (0.36 + alb[1]) + rim_l * 0.94),
                        to_u8(alb[2] * (dif + fill_l) + sheen * (0.32 + alb[2]) + rim_l * 0.88),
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

#[allow(clippy::too_many_arguments)]
fn render_expression_grid_v3(
    human: &GrownHuman,
    rig: &FacialMuscleRig,
    oral: &OralCavity,
    groom: &FaceAndScalpGroom,
    strain_solver: &SurfaceStrainSolver,
    chromo: &BiophysicalChromophores,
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
    let face_c = vec3(0.0, h * 0.928, 0.045);
    let mut posed_buf = PosedFace::for_rig(human, rig);
    let mut oral_buf = oral.for_cavity();
    let mut hair_buf = groom.empty_mesh();
    let mut strain_buf = vec![StrainSample::default(); strain_solver.roi_vertex_count()];
    for (i, (_, state)) in presets.iter().enumerate() {
        let col = i % 4;
        let row = i / 4;
        let ox = pad + col * (tw + pad);
        let oy = pad + row * (th + pad);
        rig.apply_into(human, &state.values, iris_rgb, &mut posed_buf);
        oral.pose_into(&state.values, &mut oral_buf);
        strain_solver.solve_into(&posed_buf.positions, &mut strain_buf);
        groom.pose_into(&posed_buf.positions, &posed_buf.normals, Quat::IDENTITY, &mut hair_buf);
        rasterize_face_v3(
            &mut img,
            ox,
            oy,
            tw,
            th,
            human,
            &posed_buf,
            &oral_buf,
            &hair_buf,
            strain_solver,
            &strain_buf,
            chromo,
            tile_face,
            tile_body,
            face_c,
            0.295,
            14.0,
            3.0,
        );
    }
    img
}

fn main() -> Result<(), String> {
    let proof_dir = PathBuf::from("/tmp/genny-v5-proof");
    let asset_dir = PathBuf::from("docs/maxvalue/living-face-physics-2036/assets");
    std::fs::create_dir_all(&proof_dir).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&asset_dir).map_err(|e| e.to_string())?;

    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();
    let drive = PelvicTissueDrive::default();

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

    // 1. Female 8-expression grid (SlimAthleticFemale, Fitzpatrick II, LongWaves/Auburn)
    let look_f = &BENCH_LOOKS[0];
    let slim_f = basis.build_archetype(cage, look_f.arch, true, &drive, &opts);
    let slim_f_rig = FacialMuscleRig::build(&slim_f);
    let slim_f_oral = OralCavity::build(&slim_f_rig.landmarks);
    let slim_f_groom = FaceAndScalpGroom::build(
        &slim_f,
        &slim_f_rig.landmarks,
        look_f.hair_style,
        look_f.hair_color,
    );
    let slim_f_strain = build_face_strain_solver(&slim_f, &slim_f_rig);
    let slim_f_chromo = BiophysicalChromophores::fitzpatrick(look_f.fitzpatrick);
    let f_img = render_expression_grid_v3(
        &slim_f,
        &slim_f_rig,
        &slim_f_oral,
        &slim_f_groom,
        &slim_f_strain,
        &slim_f_chromo,
        look_f.iris_rgb,
        &tile_face,
        &tile_body,
    );
    save_to_both(&f_img, "expressions_female_v3.png", &proof_dir, &asset_dir)?;

    // 2. Male 8-expression grid (MuscularMale, Fitzpatrick III, ShortCrop/Chestnut)
    let look_m = &BENCH_LOOKS[3];
    let musc_m = basis.build_archetype(cage, look_m.arch, true, &drive, &opts);
    let musc_m_rig = FacialMuscleRig::build(&musc_m);
    let musc_m_oral = OralCavity::build(&musc_m_rig.landmarks);
    let musc_m_groom = FaceAndScalpGroom::build(
        &musc_m,
        &musc_m_rig.landmarks,
        look_m.hair_style,
        look_m.hair_color,
    );
    let musc_m_strain = build_face_strain_solver(&musc_m, &musc_m_rig);
    let musc_m_chromo = BiophysicalChromophores::fitzpatrick(look_m.fitzpatrick);
    let m_img = render_expression_grid_v3(
        &musc_m,
        &musc_m_rig,
        &musc_m_oral,
        &musc_m_groom,
        &musc_m_strain,
        &musc_m_chromo,
        look_m.iris_rgb,
        &tile_face,
        &tile_body,
    );
    save_to_both(&m_img, "expressions_male_v3.png", &proof_dir, &asset_dir)?;

    // 3. All 5 archetypes (big_smile so teeth + brows + lashes + distinct hair & Fitzpatrick I-V show!)
    let tw = 260usize;
    let th = 280usize;
    let pad = 6usize;
    let mut s5 = RgbImage::from_pixel(
        (5 * tw + 6 * pad) as u32,
        (th + 2 * pad) as u32,
        Rgb([18, 20, 26]),
    );
    let smile = FaceMuscleState::big_smile();
    for (i, look) in BENCH_LOOKS.iter().enumerate() {
        let g = basis.build_archetype(cage, look.arch, true, &drive, &opts);
        let rig = FacialMuscleRig::build(&g);
        let oral = OralCavity::build(&rig.landmarks);
        let groom = FaceAndScalpGroom::build(&g, &rig.landmarks, look.hair_style, look.hair_color);
        let strain = build_face_strain_solver(&g, &rig);
        let chromo = BiophysicalChromophores::fitzpatrick(look.fitzpatrick);
        let posed = rig.apply_into_mesh(&g, &smile.values, look.iris_rgb);
        let oral_m = oral.pose(&smile.values);
        let mut hair_m = groom.empty_mesh();
        groom.pose_into(&posed.positions, &posed.normals, Quat::IDENTITY, &mut hair_m);
        let mut strain_buf = vec![StrainSample::default(); strain.roi_vertex_count()];
        strain.solve_into(&posed.positions, &mut strain_buf);
        let h = measure_height(&g.positions).unwrap_or(1.75);
        rasterize_face_v3(
            &mut s5,
            pad + i * (tw + pad),
            pad,
            tw,
            th,
            &g,
            &posed,
            &oral_m,
            &hair_m,
            &strain,
            &strain_buf,
            &chromo,
            &tile_face,
            &tile_body,
            vec3(0.0, h * 0.928, 0.045),
            0.295,
            14.0,
            3.0,
        );
    }
    save_to_both(&s5, "all5_smiles_v3.png", &proof_dir, &asset_dir)?;

    // 4. SpeechVisemeDriver + FaceMicroLife + LivingHuman spectral flush 6-frame timeline
    let speech_frames = SpeechVisemeDriver::from_text("Hello world! Amazing!", 2.0, 30.0);
    let mut micro = FaceMicroLife::new(0x5F1E_2036);
    let mut tl = RgbImage::from_pixel(
        (6 * tw + 7 * pad) as u32,
        (th + 2 * pad) as u32,
        Rgb([18, 20, 26]),
    );
    let mut living = LivingHuman::new(Physique::default(), Surroundings::at(27.0));
    let mut posed_buf = PosedFace::for_rig(&slim_f, &slim_f_rig);
    let mut oral_buf = slim_f_oral.for_cavity();
    let mut hair_buf = slim_f_groom.empty_mesh();
    let mut strain_buf = vec![StrainSample::default(); slim_f_strain.roi_vertex_count()];
    let sample_idx = [0usize, 12, 24, 36, 48, 56];
    let mut next_panel = 0usize;
    let total_frames = speech_frames.len().min(60);
    for (fi, base_st) in speech_frames.iter().enumerate().take(total_frames) {
        let mut st = *base_st;
        if fi == 22 {
            micro.trigger_micro(MicroExpressionKind::FlashSmile, 0.75, 0.30);
        }
        let gaze = match fi {
            0..=14 => [0.25, 0.18],
            15..=32 => [0.05, 0.0],
            33..=46 => [-0.25, -0.18],
            _ => [0.05, 0.04],
        };
        let breath = (fi as f32 / 30.0 * 0.28).rem_euclid(1.0);
        micro.apply(1.0 / 30.0, breath, 0.45, gaze, &mut st);
        if next_panel < sample_idx.len() && fi == sample_idx[next_panel] {
            let col = next_panel;
            next_panel += 1;
            let mut live_slim_f = slim_f.clone();
            let drv = if col == 5 { Drive::run(3.2) } else { Drive::REST };
            let _ = living.step(
                if col == 5 { 45.0 } else { 0.35 },
                &drv,
                [0.5, 0.4, 0.1, 0.5, 0.0, 0.0, 0.2, 0.0],
                [0.0, 0.0],
                [0.3, 0.4],
            );
            living.modulate_skin_masks(&mut live_slim_f);
            let live_chromo = if col == 5 {
                slim_f_chromo.modulate_from_living(0.42, 0.94, 0.65)
            } else {
                slim_f_chromo
            };
            slim_f_rig.apply_into(&live_slim_f, &st.values, DEFAULT_IRIS_RGB, &mut posed_buf);
            slim_f_oral.pose_into(&st.values, &mut oral_buf);
            slim_f_strain.solve_into(&posed_buf.positions, &mut strain_buf);
            slim_f_groom.pose_into(
                &posed_buf.positions,
                &posed_buf.normals,
                Quat::IDENTITY,
                &mut hair_buf,
            );
            let h = measure_height(&live_slim_f.positions).unwrap_or(1.75);
            rasterize_face_v3(
                &mut tl,
                pad + col * (tw + pad),
                pad,
                tw,
                th,
                &live_slim_f,
                &posed_buf,
                &oral_buf,
                &hair_buf,
                &slim_f_strain,
                &strain_buf,
                &live_chromo,
                &tile_face,
                &tile_body,
                vec3(0.0, h * 0.928, 0.045),
                0.295,
                14.0,
                3.0,
            );
        }
    }
    save_to_both(&tl, "speech_micro_timeline_v3.png", &proof_dir, &asset_dir)?;
    println!(
        "WROTE all 4 v3 living-face-physics-2036 proof sheets to {} and {}",
        proof_dir.display(),
        asset_dir.display()
    );
    Ok(())
}
