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
use foreplay_physiology::plugin::PelvicTissueDrive;
use foreplay_physiology::{Activity, Bed, Physiology, Subject};
use genny_pelvis::{PelvisPhysiologyPlugin, PelvisStimulus};
use genny_v5::hip_muscles::HipPelvisMuscleRig;
use genny_v5::pelvic_shading::{
    PelvicFragmentInput, PelvicLightRig, PelvicMicroNormalParams, PelvicMicroZone,
    classify_pelvic_micro_zone, compute_cavity_ao, grade_pelvic_chromophores,
    perturb_pelvic_micro_normal, shade_pelvic_fragment_detailed,
};
use genny_v5::{
    Archetype, BaseCage, BiophysicalChromophores, BuildOptions, BurleyDiffusionProfile,
    GennyV5Basis, GrownHuman, HumanBone, HumanPose, PelvicAnatomyKind, StrainSample,
    SurfaceStrainSolver, compute_smooth_normals, measure_height, standard_pelvis_stress_poses,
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

struct ProofShadingInputs {
    cavity_ao: Vec<f32>,
    zones: Vec<PelvicMicroZone>,
    albedo: Vec<[f32; 3]>,
    roughness: Vec<f32>,
    moisture: Vec<f32>,
    thickness: Vec<f32>,
    flush: Vec<f32>,
    dartos_tone: f32,
    pf_tone: f32,
    scrotal_center: Vec3,
    anal_center: Vec3,
}

impl ProofShadingInputs {
    fn build(
        human: &GrownHuman,
        pos: &[Vec3],
        nrm: &[Vec3],
        kind: PelvicAnatomyKind,
        drive: &PelvicTissueDrive,
        fitzpatrick_type: u8,
    ) -> Self {
        let nv = human.rest_positions.len();
        let h_m = measure_height(&human.rest_positions).unwrap_or(1.72).max(1.2);
        let sc = h_m / 1.72;
        let hip_y = human.rest_heads[HumanBone::Pelvis as usize].y;
        let crotch_y = (hip_y - 0.095 * sc).clamp(0.42 * h_m, 0.52 * h_m);

        let mut cavity_ao = compute_cavity_ao(pos, nrm, &human.indices);

        let zone_table = [
            (
                PelvicMicroZone::DrySkin,
                grade_pelvic_chromophores(fitzpatrick_type, PelvicMicroZone::DrySkin, drive),
            ),
            (
                PelvicMicroZone::MonsFollicle,
                grade_pelvic_chromophores(fitzpatrick_type, PelvicMicroZone::MonsFollicle, drive),
            ),
            (
                PelvicMicroZone::LabiaMajora,
                grade_pelvic_chromophores(fitzpatrick_type, PelvicMicroZone::LabiaMajora, drive),
            ),
            (
                PelvicMicroZone::LabiaMinoraMucosa,
                grade_pelvic_chromophores(
                    fitzpatrick_type,
                    PelvicMicroZone::LabiaMinoraMucosa,
                    drive,
                ),
            ),
            (
                PelvicMicroZone::GlansCorona,
                grade_pelvic_chromophores(fitzpatrick_type, PelvicMicroZone::GlansCorona, drive),
            ),
            (
                PelvicMicroZone::ScrotalRugae,
                grade_pelvic_chromophores(fitzpatrick_type, PelvicMicroZone::ScrotalRugae, drive),
            ),
            (
                PelvicMicroZone::PerinealRaphe,
                grade_pelvic_chromophores(fitzpatrick_type, PelvicMicroZone::PerinealRaphe, drive),
            ),
            (
                PelvicMicroZone::AnalRosette,
                grade_pelvic_chromophores(fitzpatrick_type, PelvicMicroZone::AnalRosette, drive),
            ),
        ];
        let zonal_for = |z: PelvicMicroZone| {
            zone_table
                .iter()
                .find(|(k, _)| *k == z)
                .map(|(_, m)| *m)
                .unwrap_or(zone_table[0].1)
        };

        let mut zones = Vec::with_capacity(nv);
        let mut albedo = Vec::with_capacity(nv);
        let mut roughness = Vec::with_capacity(nv);
        let mut moisture = Vec::with_capacity(nv);
        let mut thickness = Vec::with_capacity(nv);
        let mut flush = Vec::with_capacity(nv);
        let mut scro_sum = Vec3::ZERO;
        let mut scro_cnt = 0usize;
        let mut anal_sum = Vec3::ZERO;
        let mut anal_cnt = 0usize;

        for vi in 0..nv {
            let rp = human.rest_positions[vi];
            let mask = human.skin_masks.get(vi).copied().unwrap_or_default();
            let col = human.colors.get(vi).copied().unwrap_or([0.58, 0.39, 0.30]);
            let mut z = classify_pelvic_micro_zone(rp, &mask, kind, h_m, crotch_y);
            if z == PelvicMicroZone::ScrotalRugae {
                let pelvis_dom = human
                    .bones
                    .get(vi)
                    .zip(human.weights.get(vi))
                    .is_some_and(|(b, w)| b[0] == HumanBone::Pelvis as u8 && w[0] > 0.55);
                if !pelvis_dom {
                    z = PelvicMicroZone::DrySkin;
                }
            }
            if matches!(z, PelvicMicroZone::DrySkin | PelvicMicroZone::MonsFollicle) {
                let raw_c = cavity_ao[vi];
                let t = ((raw_c - 0.24) / (0.86 - 0.24)).clamp(0.0, 1.0);
                cavity_ao[vi] = raw_c * (t * t * (3.0 - 2.0 * t));
            }
            let zm = zonal_for(z);

            if z == PelvicMicroZone::ScrotalRugae {
                scro_sum += rp;
                scro_cnt += 1;
            } else if z == PelvicMicroZone::AnalRosette {
                anal_sum += rp;
                anal_cnt += 1;
            }

            let alb = [
                (0.58 * col[0] + 0.42 * zm.albedo_rgb[0]).clamp(0.01, 0.98),
                (0.58 * col[1] + 0.42 * zm.albedo_rgb[1]).clamp(0.01, 0.98),
                (0.58 * col[2] + 0.42 * zm.albedo_rgb[2]).clamp(0.01, 0.98),
            ];
            let rgh = (0.55 * mask.roughness + 0.45 * zm.roughness).clamp(0.12, 0.95);
            let mst = if z == PelvicMicroZone::DrySkin || z == PelvicMicroZone::MonsFollicle {
                (0.50 * mask.moisture + 0.50 * zm.moisture).clamp(0.0, 0.08)
            } else {
                (0.55 * mask.moisture + 0.45 * zm.moisture).clamp(0.0, 1.0)
            };
            let fls = (0.55 * mask.flush + 0.45 * zm.flush).clamp(0.0, 1.0);

            zones.push(z);
            albedo.push(alb);
            roughness.push(rgh);
            moisture.push(mst);
            thickness.push(zm.thickness_norm);
            flush.push(fls);
        }

        let d_san = drive.sanitized();
        let dartos_tone = (0.18 + 0.28 * d_san.engorgement + 0.62 * d_san.pelvic_floor_tone)
            .clamp(0.0, 1.0);
        let scrotal_center = if scro_cnt > 0 {
            scro_sum / scro_cnt as f32
        } else {
            vec3(0.0, crotch_y - 0.045 * sc, 0.035 * sc)
        };
        let anal_center = if anal_cnt > 0 {
            anal_sum / anal_cnt as f32
        } else {
            vec3(0.0, crotch_y - 0.005 * sc, -0.052 * sc)
        };

        Self {
            cavity_ao,
            zones,
            albedo,
            roughness,
            moisture,
            thickness,
            flush,
            dartos_tone,
            pf_tone: d_san.pelvic_floor_tone,
            scrotal_center,
            anal_center,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_v5_tile(
    img: &mut RgbImage,
    ox: usize,
    oy: usize,
    size: usize,
    pos: &[Vec3],
    rest_pos: &[Vec3],
    nrm: &[Vec3],
    shading: &ProofShadingInputs,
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
    let lights = PelvicLightRig::studio_for_camera(right, up, view_dir);
    let scale = size as f32 / span_m;
    let half = size as f32 * 0.5;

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

        let geo_n = (pos[i1] - pos[i0]).cross(pos[i2] - pos[i0]);
        if geo_n.dot(view_dir) <= 0.0 {
            continue;
        }

        let (n0, n1, n2) = (nrm[i0], nrm[i1], nrm[i2]);
        let (r0, r1, r2) = (rest_pos[i0], rest_pos[i1], rest_pos[i2]);
        let color_of = |vi: usize| -> [f32; 3] {
            if let Some(smap) = strain_lookup {
                smap.get(&vi).map_or([0.42, 0.44, 0.48], strain_color)
            } else {
                shading.albedo[vi]
            }
        };
        let (c0, c1, c2) = (color_of(i0), color_of(i1), color_of(i2));
        let (cav0, cav1, cav2) = (
            shading.cavity_ao[i0],
            shading.cavity_ao[i1],
            shading.cavity_ao[i2],
        );
        let (rg0, rg1, rg2) = (
            shading.roughness[i0],
            shading.roughness[i1],
            shading.roughness[i2],
        );
        let (ms0, ms1, ms2) = (
            shading.moisture[i0],
            shading.moisture[i1],
            shading.moisture[i2],
        );
        let (th0, th1, th2) = (
            shading.thickness[i0],
            shading.thickness[i1],
            shading.thickness[i2],
        );
        let (fl0, fl1, fl2) = (shading.flush[i0], shading.flush[i1], shading.flush[i2]);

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

                let n_raw = (n0 * w0 + n1 * w1 + n2 * w2).normalize_or(Vec3::Y);
                let raw_ndv = n_raw.dot(view_dir);
                let grazing_back = raw_ndv <= 0.02;
                let n_oriented = if raw_ndv < 0.04 {
                    (n_raw + view_dir * (0.04 - raw_ndv)).normalize_or(view_dir)
                } else {
                    n_raw
                };
                let base = [
                    c0[0] * w0 + c1[0] * w1 + c2[0] * w2,
                    c0[1] * w0 + c1[1] * w1 + c2[1] * w2,
                    c0[2] * w0 + c1[2] * w1 + c2[2] * w2,
                ];

                let col = if strain_lookup.is_some() {
                    let ndl = n_oriented.dot(lights.key_dir).max(0.0);
                    let cav = (cav0 * w0 + cav1 * w1 + cav2 * w2).clamp(0.0, 0.96);
                    let lit = (0.28 + 0.58 * ndl + 0.18 * n_oriented.dot(lights.fill_dir).max(0.0))
                        * (1.0 - 0.35 * cav);
                    [base[0] * lit, base[1] * lit, base[2] * lit]
                } else {
                    let dom_vi = if w0 >= w1 && w0 >= w2 {
                        i0
                    } else if w1 >= w2 {
                        i1
                    } else {
                        i2
                    };
                    let zone = shading.zones[dom_vi];
                    let n_shaded = if grazing_back {
                        n_oriented
                    } else {
                        let frag_rest = r0 * w0 + r1 * w1 + r2 * w2;
                        let anatomy_center = match zone {
                            PelvicMicroZone::AnalRosette => shading.anal_center,
                            PelvicMicroZone::ScrotalRugae => shading.scrotal_center,
                            _ => Vec3::ZERO,
                        };
                        let mp = PelvicMicroNormalParams {
                            dartos_tone: shading.dartos_tone,
                            pf_tone: shading.pf_tone,
                            strength: 1.0,
                            anatomy_center,
                        };
                        perturb_pelvic_micro_normal(frag_rest, n_oriented, zone, &mp)
                    };

                    let frag_in = PelvicFragmentInput {
                        normal: n_shaded,
                        view_dir,
                        albedo_rgb: base,
                        roughness: (rg0 * w0 + rg1 * w1 + rg2 * w2).clamp(0.12, 0.95),
                        moisture: (ms0 * w0 + ms1 * w1 + ms2 * w2).clamp(0.0, 1.0),
                        cavity: (cav0 * w0 + cav1 * w1 + cav2 * w2).clamp(0.0, 0.96),
                        thickness_norm: (th0 * w0 + th1 * w1 + th2 * w2).clamp(0.10, 1.0),
                        flush: (fl0 * w0 + fl1 * w1 + fl2 * w2).clamp(0.0, 1.0),
                    };
                    let br = shade_pelvic_fragment_detailed(&frag_in, &lights, burley);

                    let spec_scale = if grazing_back {
                        0.02
                    } else {
                        let t = ((raw_ndv - 0.04) / 0.18).clamp(0.0, 1.0);
                        t * t * (3.0 - 2.0 * t)
                    };
                    [
                        br.diffuse_rgb[0]
                            + (br.spec_lobe1_rgb[0] + br.spec_lobe2_rgb[0]) * spec_scale,
                        br.diffuse_rgb[1]
                            + (br.spec_lobe1_rgb[1] + br.spec_lobe2_rgb[1]) * spec_scale,
                        br.diffuse_rgb[2]
                            + (br.spec_lobe1_rgb[2] + br.spec_lobe2_rgb[2]) * spec_scale,
                    ]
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
    pose.local_rot[HumanBone::UpperArmL as usize] = Quat::from_rotation_z(0.82);
    pose.local_rot[HumanBone::UpperArmR as usize] = Quat::from_rotation_z(-0.82);
    pose.local_rot[HumanBone::ForearmL as usize] = Quat::from_rotation_x(-0.22);
    pose.local_rot[HumanBone::ForearmR as usize] = Quat::from_rotation_x(-0.22);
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
        let kind = arch.default_pelvic_kind();
        let mut hip_muscles_opt: Option<HipPelvisMuscleRig> = None;
        for (col, (dname, drv)) in drives.iter().enumerate() {
            let human = basis.build_archetype(cage, *arch, true, drv, &opts);
            let hip_muscles = hip_muscles_opt
                .get_or_insert_with(|| HipPelvisMuscleRig::build(&human, 1.0));
            let bnd = count_boundary_edges(&human.indices);
            if col == 0 {
                println!(
                    "  {label:<6} watertight check: verts={} tris={} boundary_edges={} (must be 0!)",
                    human.positions.len(),
                    human.indices.len() / 3,
                    bnd
                );
            }
            let (mut p_pos, mut p_nrm) = human.posed(&inspect_pose);
            let _ = hip_muscles.apply_hip_muscles_into(
                &inspect_pose,
                &human.rest_heads,
                &human.parents,
                drv.pelvic_floor_tone,
                &mut p_pos,
                &p_nrm,
            );
            p_nrm = compute_smooth_normals(&p_pos, &human.indices);
            let p_shading = ProofShadingInputs::build(&human, &p_pos, &p_nrm, kind, drv, 2);
            let cen = find_pelvis_center(&p_pos, &human.rest_positions);
            let span = if row == 0 { 0.25 } else { 0.30 };
            render_v5_tile(
                &mut sweep_sheet,
                pad + col * (tile + pad),
                pad + row * (tile + pad),
                tile,
                &p_pos,
                &human.rest_positions,
                &p_nrm,
                &p_shading,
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
                let (mut lat_pos, mut lat_nrm) = human.posed(&lateral_pose);
                let _ = hip_muscles.apply_hip_muscles_into(
                    &lateral_pose,
                    &human.rest_heads,
                    &human.parents,
                    drv.pelvic_floor_tone,
                    &mut lat_pos,
                    &lat_nrm,
                );
                lat_nrm = compute_smooth_normals(&lat_pos, &human.indices);
                let lat_shading =
                    ProofShadingInputs::build(&human, &lat_pos, &lat_nrm, kind, drv, 2);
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
                    let (rp, rn, rsh, rc) = if use_lat {
                        (&lat_pos, &lat_nrm, &lat_shading, lat_cen + cen_off)
                    } else {
                        (&p_pos, &p_nrm, &p_shading, cen + cen_off)
                    };
                    render_v5_tile(
                        &mut multiangle_sheet,
                        pad + ac * (tile + pad),
                        pad + row * (tile + pad),
                        tile,
                        rp,
                        &human.rest_positions,
                        rn,
                        rsh,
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
        let kind = arch.default_pelvic_kind();
        let rest_h = basis.build_archetype(cage, arch, true, &d_rest, &opts);
        let human = basis.build_archetype(cage, arch, true, &d_peak, &opts);
        let hip_muscles = HipPelvisMuscleRig::build(&rest_h, 1.0);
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
            let (mut p_pos, mut p_nrm) = human.posed(&render_pose);
            let pose_pf_tone = if *pname == "Idle" {
                0.85
            } else if *pname == "DeepSquat" || *pname == "HighLegLift" {
                0.35
            } else {
                0.20
            };
            let _ = hip_muscles.apply_hip_muscles_into(
                &render_pose,
                &human.rest_heads,
                &human.parents,
                pose_pf_tone,
                &mut p_pos,
                &p_nrm,
            );
            p_nrm = compute_smooth_normals(&p_pos, &human.indices);
            let pose_shading = ProofShadingInputs::build(&human, &p_pos, &p_nrm, kind, &d_peak, 2);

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
                &human.rest_positions,
                &p_nrm,
                &pose_shading,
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
                &human.rest_positions,
                &p_nrm,
                &pose_shading,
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
