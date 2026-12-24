// SPDX-License-Identifier: GPL-3.0-only

//! Animated Genny + opt-in `genny-pelvis` demo (Walk / Idle / Run +
//! `PelvisPhysiologyPlugin` + isolated `/rig/biped/anatomy` `FPACK02` bus).
//!
//! ```text
//! genny_animated_demo --out-dir /tmp/genny-animated-proof [--cage <path.obj>]
//! ```

#![forbid(unsafe_code)]

use std::process::ExitCode;

#[cfg(feature = "people")]
fn run(args: &[String]) -> Result<(), String> {
    use std::path::PathBuf;
    use bevy_math::{Quat, Vec3};
    use foreplay_motion::instinct::axes;
    use foreplay_motion::{InstinctPack, PackMetadata, RigChannel, RigClass, RigInstinct, RigSchema};
    use foreplay_people::{Motion, Person, PersonRecipe};
    use foreplay_physiology::{Activity, Physiology, Subject};
    use genny_pelvis::{
        PelvicAnatomyBusConsumer, PelvicBodyComposer, PelvicParameters, PelvisPhysiologyPlugin,
        PelvisStimulus, SubdCageSurfaceProvider, build_folded_overhang_cage,
    };
    use image::{Rgb, RgbImage};

    let out_dir = args
        .iter()
        .position(|a| a == "--out-dir")
        .and_then(|i| args.get(i + 1))
        .map_or_else(|| PathBuf::from("/tmp/genny-animated-proof"), PathBuf::from);
    let cage_path = args
        .iter()
        .position(|a| a == "--cage")
        .and_then(|i| args.get(i + 1))
        .map(PathBuf::from);
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("mkdir failed: {e}"))?;

    // 1. Build a real rigged female Person (plain skin for clear seam inspection).
    let mut person = Person::new(&PersonRecipe::woman(42, 1.72, 62.0))
        .map_err(|e| format!("Person::new failed: {e}"))?;
    let plain = person.outfit.base_body();
    person.set_outfit(plain);
    let composer = PelvicBodyComposer::from_person(&person)?;

    // 2. Load opt-in Catmull-Clark control cage (or smooth 15x19 folded cage).
    let provider = if let Some(path) = cage_path {
        SubdCageSurfaceProvider::from_obj_file(&path, 2)?
    } else {
        SubdCageSurfaceProvider::new(build_folded_overhang_cage(15, 19, 0.36, 0.50, 0.12), 2)
    };

    // 3. Step PelvisPhysiologyPlugin to plateau.
    let mut body_phys = Physiology::new(Subject::default());
    let mut pelvis_phys = PelvisPhysiologyPlugin::new();
    pelvis_phys.set_stimulus(PelvisStimulus {
        arousal: 0.75,
        pelvic_floor_command: 0.35,
        thermal_delta_c: 0.2,
    });
    let drive = body_phys
        .advance_with_plugins(90.0, &Activity::rest(), &mut [&mut pelvis_phys])
        .unwrap_or_default();

    // 4. Isolated /rig/biped/anatomy FPACK02 bus prediction.
    let ch = RigChannel::new(
        &RigClass::BipedAnatomy,
        "PelvicFold".into(),
        "pelvis".into(),
        true,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    );
    let schema = RigSchema::new(
        RigClass::BipedAnatomy,
        "pelvis".into(),
        0.85,
        vec!["LeftHand".into()],
        vec![ch],
    );
    let mut bias = axes(Quat::from_rotation_x(0.22)).to_vec();
    bias.extend([0.0, 0.008, 0.0]);
    let anat_inst = RigInstinct {
        schema,
        mean: vec![0.0; 11],
        scale: vec![1.0; 11],
        sizes: vec![11, 9],
        layers: vec![(vec![0.0; 99], bias)],
        sources: "genny_animated_demo".into(),
    };
    let pack = InstinctPack::new_multi_bus(PackMetadata::default(), None, vec![anat_inst]);
    let consumer = PelvicAnatomyBusConsumer::from_pack(&pack)
        .map_err(|e| format!("anatomy bus bind failed: {e:?}"))?;
    let bus_pred = consumer
        .evaluate((Vec3::ZERO, Quat::IDENTITY), &[Vec3::new(0.0, 1.0, 0.0)])
        .map_err(|e| format!("anatomy bus eval failed: {e:?}"))?;

    let params = PelvicParameters {
        aperture_width: 0.25,
        hood_coverage: 0.55,
        outer_fold_fullness: 0.65,
        inner_fold_projection: 0.55,
        mons_fullness: 0.45,
        ..PelvicParameters::default()
    };

    // 5. Render 6 animation frames (full body + pelvic closeup).
    let frames = [
        ("Idle", Motion::Idle, 0.0f32),
        ("Walk_00", Motion::Walk, 0.0),
        ("Walk_25", Motion::Walk, 0.25 * Motion::Walk.period()),
        ("Walk_50", Motion::Walk, 0.50 * Motion::Walk.period()),
        ("Walk_75", Motion::Walk, 0.75 * Motion::Walk.period()),
        ("Run_35", Motion::Run, 0.35 * Motion::Run.period()),
    ];

    let tile = 320usize;
    let pad = 6usize;
    let mut full_sheet = RgbImage::from_pixel((3 * tile + 4 * pad) as u32, (2 * tile + 3 * pad) as u32, Rgb([18, 20, 26]));
    let mut close_sheet = RgbImage::from_pixel((3 * tile + 4 * pad) as u32, (2 * tile + 3 * pad) as u32, Rgb([18, 20, 26]));

    for (fi, (label, motion, t)) in frames.iter().enumerate() {
        let skin = person.animate(*motion, *t).map_err(|e| format!("animate failed: {e}"))?;
        let surf = provider.build_with_anatomy_bus(&composer.anchors, &params, &drive, bus_pred.as_ref());
        let composed = composer.compose_with_surface(&person, &skin, &surf);
        if !composed.is_valid() {
            return Err(format!("invalid composed mesh at frame {label}"));
        }
        println!(
            "FRAME {:<8} host_v={} pelvis_v={} masked_tris={} rim_seam_max={:.4}mm engorgement={:.2}",
            label,
            composed.host_vertex_count,
            composed.pelvis_vertex_count,
            composed.masked_host_triangles,
            composed.rim_seam_max_mm,
            drive.engorgement
        );
        if fi == 2 {
            std::fs::write(out_dir.join("genny_walk_frame.obj"), composed.to_obj())
                .map_err(|e| format!("obj write failed: {e}"))?;
        }

        let ox = pad + (fi % 3) * (tile + pad);
        let oy = pad + (fi / 3) * (tile + pad);
        render_tile(&mut full_sheet, ox, oy, tile, &composed, Vec3::new(0.0, 0.88, 0.0), 1.95, 22.0, 4.0);
        // Track posed crotch center for tight closeup view.
        let p_base = composed.host_vertex_count;
        let mut p_cen = Vec3::ZERO;
        let mut p_cnt = 0usize;
        for p in &composed.positions[p_base..] {
            p_cen += Vec3::from_array(*p);
            p_cnt += 1;
        }
        if p_cnt > 0 {
            p_cen /= p_cnt as f32;
        }
        render_tile(&mut close_sheet, ox, oy, tile, &composed, p_cen, 0.24, 18.0, -18.0);
    }

    full_sheet.save(out_dir.join("walk-cycle-sheet.png")).map_err(|e| e.to_string())?;
    close_sheet.save(out_dir.join("pelvis-closeup-sheet.png")).map_err(|e| e.to_string())?;
    println!("WROTE {}/walk-cycle-sheet.png and pelvis-closeup-sheet.png", out_dir.display());
    Ok(())
}

#[cfg(feature = "people")]
fn render_tile(
    sheet: &mut image::RgbImage,
    ox: usize,
    oy: usize,
    size: usize,
    mesh: &genny_pelvis::ComposedBodyMesh,
    center: bevy_math::Vec3,
    span: f32,
    az_deg: f32,
    el_deg: f32,
) {
    use bevy_math::Vec3;
    let (sa, ca) = az_deg.to_radians().sin_cos();
    let (se, ce) = el_deg.to_radians().sin_cos();
    let eye = Vec3::new(sa * ce, se, ca * ce).normalize();
    let fwd = -eye;
    let right = fwd.cross(Vec3::Y).normalize_or(Vec3::X);
    let up = right.cross(fwd).normalize_or(Vec3::Y);
    let key = (right * 0.45 + up * 0.60 + eye * 0.66).normalize();
    let fill = (right * -0.60 + up * 0.20 + eye * 0.77).normalize();
    let scale = size as f32 / span;
    let half = size as f32 * 0.5;

    let mut zbuf = vec![f32::INFINITY; size * size];
    let proj: Vec<[f32; 3]> = mesh
        .positions
        .iter()
        .map(|p| {
            let d = Vec3::from_array(*p) - center;
            [half + d.dot(right) * scale, half - d.dot(up) * scale, d.dot(fwd)]
        })
        .collect();

    for tri in mesh.indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (p0, p1, p2) = (proj[a], proj[b], proj[c]);
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
        if area.abs() < 1e-6 {
            continue;
        }
        let inv = 1.0 / area;
        let x0 = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as isize;
        let x1 = (p0[0].max(p1[0]).max(p2[0]).ceil() as isize).min(size as isize - 1);
        let y0 = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as isize;
        let y1 = (p0[1].max(p1[1]).max(p2[1]).ceil() as isize).min(size as isize - 1);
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
                let idx = y as usize * size + x as usize;
                if zv >= zbuf[idx] {
                    continue;
                }
                zbuf[idx] = zv;
                let mut n = (Vec3::from_array(mesh.normals[a]) * w0
                    + Vec3::from_array(mesh.normals[b]) * w1
                    + Vec3::from_array(mesh.normals[c]) * w2)
                    .normalize_or(eye);
                if n.dot(eye) < 0.0 {
                    n = -n;
                }
                let ca_ = mesh.colors[a];
                let cb_ = mesh.colors[b];
                let cc_ = mesh.colors[c];
                let alb = [
                    ca_[0] * w0 + cb_[0] * w1 + cc_[0] * w2,
                    ca_[1] * w0 + cb_[1] * w1 + cc_[1] * w2,
                    ca_[2] * w0 + cb_[2] * w1 + cc_[2] * w2,
                ];
                let k = ((n.dot(key) + 0.35) / 1.35).clamp(0.0, 1.0).powf(1.08);
                let f = n.dot(fill).max(0.0) * 0.28;
                let to_u8 = |v: f32| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
                sheet.put_pixel(
                    (ox + x as usize) as u32,
                    (oy + y as usize) as u32,
                    image::Rgb([
                        to_u8(alb[0] * (0.16 + 0.85 * k + f)),
                        to_u8(alb[1] * (0.16 + 0.85 * k * 0.94 + f)),
                        to_u8(alb[2] * (0.16 + 0.85 * k * 0.90 + f)),
                    ]),
                );
            }
        }
    }
}

fn main() -> ExitCode {
    #[cfg(feature = "people")]
    {
        let args: Vec<String> = std::env::args().skip(1).collect();
        match run(&args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("demo error: {e}");
                ExitCode::from(1)
            }
        }
    }
    #[cfg(not(feature = "people"))]
    {
        eprintln!("genny_animated_demo requires feature `people`");
        ExitCode::from(2)
    }
}
