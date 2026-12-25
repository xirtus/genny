// SPDX-License-Identifier: GPL-3.0-only

//! Comprehensive `genny-pelvis` physiology, extreme-pose stretching, rigging,
//! and `/rig/biped/anatomy` bus visual proof suite.
//!
//! ```sh
//! cargo run --release -p genny-pelvis --features people --example pelvis_proof_suite -- \
//!     --out-dir /tmp/anatomy-physiology-captures/pelvis
//! ```
//!
//! Writes 4 visual proof sheets + prints complete clinical & geometric telemetry:
//! 1. `pelvis_physiology_sweep.png`: Rest -> Mid-Arousal -> Peak Engorgement -> Pelvic-Floor Contraction
//! 2. `pelvis_extreme_poses_full.png`: 6 rigged full-body poses (Idle, Walk, Sprint, DeepSquat, WideAbduction, HighLegLift)
//! 3. `pelvis_extreme_poses_closeup_and_stretch.png`: Tight pelvic close-ups (top) + Cauchy-Green elastic stretch heatmaps (bottom)
//! 4. `pelvis_bus_animation.png`: 4-frame isolated `/rig/biped/anatomy` FPACK02 bus modulation + cross-class isolation check

#![forbid(unsafe_code)]

use std::process::ExitCode;

#[cfg(feature = "people")]
fn run(args: &[String]) -> Result<(), String> {
    use std::path::PathBuf;

    use bevy_math::{Quat, Vec3};
    use foreplay_anatomy::pose::{PoseSpec, ProtocolPose, Side, protocol_pose};
    use foreplay_motion::instinct::axes;
    use foreplay_motion::{
        InstinctPack, PackMetadata, RigChannel, RigClass, RigError, RigInstinct, RigSchema,
    };
    use foreplay_people::{Motion, Person, PersonRecipe};
    use foreplay_physiology::{Activity, Bed, Physiology, Subject};
    use genny_pelvis::{
        PelvicAnatomyBusConsumer, PelvicBodyComposer, PelvicParameters,
        PelvisPhysiologyPlugin, PelvisStimulus, SubdCageSurfaceProvider,
        build_folded_overhang_cage, check_anatomy_bus,
    };
    use image::{Rgb, RgbImage};

    let out_dir = args
        .iter()
        .position(|a| a == "--out-dir")
        .and_then(|i| args.get(i + 1))
        .map_or_else(
            || PathBuf::from("/tmp/anatomy-physiology-captures/pelvis"),
            PathBuf::from,
        );
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("mkdir failed: {e}"))?;

    // 1. Build a rigged female Person (unclothed base skin for clear groin/collar inspection).
    let mut person = Person::new(&PersonRecipe::woman(42, 1.72, 62.0))
        .map_err(|e| format!("Person::new failed: {e}"))?;
    let plain = person.outfit.base_body();
    person.set_outfit(plain);
    let composer = PelvicBodyComposer::from_person(&person)?;
    let provider =
        SubdCageSurfaceProvider::new(build_folded_overhang_cage(15, 19, 0.36, 0.50, 0.12), 2);
    let params = PelvicParameters {
        aperture_width: 0.28,
        hood_coverage: 0.55,
        outer_fold_fullness: 0.65,
        inner_fold_projection: 0.55,
        mons_fullness: 0.45,
        ..PelvicParameters::default()
    };

    // -----------------------------------------------------------------------
    // PART 1: Closed-Loop Physiology Sweep (Rest -> Ramp -> Peak -> PF -> Stress -> Recovery)
    // -----------------------------------------------------------------------
    println!("=== PART 1: PelvisPhysiologyPlugin Closed-Loop Clinical Sweep ===");
    let who = Subject::default();
    let mut phys = Physiology::new(who);
    phys.advance(10.0 * 60.0, &Activity::rest());
    let mut pelvis_phys = PelvisPhysiologyPlugin::new();

    let drive_rest = phys
        .advance_with_plugins(30.0, &Activity::rest(), &mut [&mut pelvis_phys])
        .unwrap_or_default();
    println!(
        "  Rest       | HR {:5.1} CVP {:4.2} MAP {:5.1} VE {:4.1} Other {:4.2}L/m | pool={:.4}L lost={:.4}L | eng={:.2} perf={:.2} comp={:.2} moist={:.2} dT=+{:.2}C cs={:.2} pf={:.2}",
        phys.blood.heart_bpm, phys.blood.cvp, phys.blood.map, phys.breath.ventilation, phys.blood.flow[Bed::Other],
        phys.pooled_blood_l(), phys.blood.lost_l,
        drive_rest.engorgement, drive_rest.perfusion, drive_rest.compliance_scale,
        drive_rest.moisture, drive_rest.temp_delta_c, drive_rest.color_shift, drive_rest.pelvic_floor_tone
    );

    pelvis_phys.set_stimulus(PelvisStimulus {
        arousal: 1.0,
        pelvic_floor_command: 0.15,
        thermal_delta_c: 0.4,
    });
    let drive_mid = phys
        .advance_with_plugins(25.0, &Activity::rest(), &mut [&mut pelvis_phys])
        .unwrap_or_default();
    println!(
        "  MidArousal | HR {:5.1} CVP {:4.2} MAP {:5.1} VE {:4.1} Other {:4.2}L/m | pool={:.4}L lost={:.4}L | eng={:.2} perf={:.2} comp={:.2} moist={:.2} dT=+{:.2}C cs={:.2} pf={:.2}",
        phys.blood.heart_bpm, phys.blood.cvp, phys.blood.map, phys.breath.ventilation, phys.blood.flow[Bed::Other],
        phys.pooled_blood_l(), phys.blood.lost_l,
        drive_mid.engorgement, drive_mid.perfusion, drive_mid.compliance_scale,
        drive_mid.moisture, drive_mid.temp_delta_c, drive_mid.color_shift, drive_mid.pelvic_floor_tone
    );

    let drive_peak = phys
        .advance_with_plugins(155.0, &Activity::rest(), &mut [&mut pelvis_phys])
        .unwrap_or_default();
    println!(
        "  PeakPlateau| HR {:5.1} CVP {:4.2} MAP {:5.1} VE {:4.1} Other {:4.2}L/m | pool={:.4}L lost={:.4}L | eng={:.2} perf={:.2} comp={:.2} moist={:.2} dT=+{:.2}C cs={:.2} pf={:.2}",
        phys.blood.heart_bpm, phys.blood.cvp, phys.blood.map, phys.breath.ventilation, phys.blood.flow[Bed::Other],
        phys.pooled_blood_l(), phys.blood.lost_l,
        drive_peak.engorgement, drive_peak.perfusion, drive_peak.compliance_scale,
        drive_peak.moisture, drive_peak.temp_delta_c, drive_peak.color_shift, drive_peak.pelvic_floor_tone
    );

    pelvis_phys.set_stimulus(PelvisStimulus {
        arousal: 1.0,
        pelvic_floor_command: 1.0,
        thermal_delta_c: 0.4,
    });
    let drive_pf = phys
        .advance_with_plugins(12.0, &Activity::rest(), &mut [&mut pelvis_phys])
        .unwrap_or_default();
    println!(
        "  PFContract | HR {:5.1} CVP {:4.2} MAP {:5.1} VE {:4.1} Other {:4.2}L/m | pool={:.4}L lost={:.4}L | eng={:.2} perf={:.2} comp={:.2} moist={:.2} dT=+{:.2}C cs={:.2} pf={:.2}",
        phys.blood.heart_bpm, phys.blood.cvp, phys.blood.map, phys.breath.ventilation, phys.blood.flow[Bed::Other],
        phys.pooled_blood_l(), phys.blood.lost_l,
        drive_pf.engorgement, drive_pf.perfusion, drive_pf.compliance_scale,
        drive_pf.moisture, drive_pf.temp_delta_c, drive_pf.color_shift, drive_pf.pelvic_floor_tone
    );

    // Sympathetic stress suppression check (heavy run + fear) then full recovery.
    let stress_act = Activity {
        fear: 0.90,
        ..Activity::at_intensity(&who, 0.85)
    };
    let drive_stress = phys
        .advance_with_plugins(120.0, &stress_act, &mut [&mut pelvis_phys])
        .unwrap_or_default();
    println!(
        "  StressSupp | HR {:5.1} CVP {:4.2} MAP {:5.1} VE {:4.1} Other {:4.2}L/m | pool={:.4}L lost={:.4}L | eng={:.2} perf={:.2} comp={:.2} moist={:.2} dT=+{:.2}C cs={:.2} pf={:.2}",
        phys.blood.heart_bpm, phys.blood.cvp, phys.blood.map, phys.breath.ventilation, phys.blood.flow[Bed::Other],
        phys.pooled_blood_l(), phys.blood.lost_l,
        drive_stress.engorgement, drive_stress.perfusion, drive_stress.compliance_scale,
        drive_stress.moisture, drive_stress.temp_delta_c, drive_stress.color_shift, drive_stress.pelvic_floor_tone
    );

    pelvis_phys.set_stimulus(PelvisStimulus::default());
    let drive_rec = phys
        .advance_with_plugins(15.0 * 60.0, &Activity::rest(), &mut [&mut pelvis_phys])
        .unwrap_or_default();
    println!(
        "  Recovered  | HR {:5.1} CVP {:4.2} MAP {:5.1} VE {:4.1} Other {:4.2}L/m | pool={:.4}L lost={:.4}L | eng={:.2} perf={:.2} comp={:.2} moist={:.2} dT=+{:.2}C cs={:.2} pf={:.2}",
        phys.blood.heart_bpm, phys.blood.cvp, phys.blood.map, phys.breath.ventilation, phys.blood.flow[Bed::Other],
        phys.pooled_blood_l(), phys.blood.lost_l,
        drive_rec.engorgement, drive_rec.perfusion, drive_rec.compliance_scale,
        drive_rec.moisture, drive_rec.temp_delta_c, drive_rec.color_shift, drive_rec.pelvic_floor_tone
    );

    // Render Sheet 1: 4 physiology states on slightly abducted standing pose for clear visibility.
    let mut inspect_pose = PoseSpec::rest();
    inspect_pose.rotate_sym("femur", [0.0, 0.0, 1.0], 22.0);
    let inspect_skin = person
        .pose(&inspect_pose)
        .map_err(|e| format!("inspect pose failed: {e}"))?;
    let tile = 320usize;
    let pad = 8usize;
    let mut phys_sheet = RgbImage::from_pixel(
        (4 * tile + 5 * pad) as u32,
        (tile + 2 * pad) as u32,
        Rgb([18, 20, 26]),
    );
    for (ci, drive) in [drive_rest, drive_mid, drive_peak, drive_pf]
        .iter()
        .enumerate()
    {
        let surf = provider.build_with_anatomy_bus(&composer.anchors, &params, drive, None);
        let composed = composer.compose_with_surface(&person, &inspect_skin, &surf);
        let cen = pelvis_centroid(&composed);
        render_tile(
            &mut phys_sheet,
            pad + ci * (tile + pad),
            pad,
            tile,
            &composed,
            None,
            cen,
            0.22,
            16.0,
            -26.0,
        );
    }
    let phys_png = out_dir.join("pelvis_physiology_sweep.png");
    phys_sheet
        .save(&phys_png)
        .map_err(|e| format!("save phys sheet: {e}"))?;

    // -----------------------------------------------------------------------
    // PART 2: 6 Extreme Rigged Poses (Stretching, Seam Integrity & Strain Heatmap)
    // -----------------------------------------------------------------------
    println!("\n=== PART 2: Extreme Pose Stretching, Rigging & Seam-Integrity Audit ===");
    let surf_active =
        provider.build_with_anatomy_bus(&composer.anchors, &params, &drive_peak, None);
    let rest_skin = person
        .pose(&PoseSpec::rest())
        .map_err(|e| format!("rest pose failed: {e}"))?;
    let rest_composed = composer.compose_with_surface(&person, &rest_skin, &surf_active);

    let squat = protocol_pose(&person.anatomy, ProtocolPose::Squat { frame: 36.0 });
    let mut wide_abduct = PoseSpec::rest();
    wide_abduct.rotate_sym("femur", [0.0, 0.0, 1.0], 45.0);
    wide_abduct.rotate_sym("femur", [1.0, 0.0, 0.0], -12.0);
    let mut high_lift = PoseSpec::rest();
    high_lift.rotate_side("femur", Side::Left, [1.0, 0.0, 0.0], -75.0);
    high_lift.rotate_side("femur", Side::Left, [0.0, 0.0, 1.0], 25.0);
    high_lift.rotate_side("tibia", Side::Left, [1.0, 0.0, 0.0], 45.0);

    let poses: [(&str, Vec<[f32; 3]>); 6] = [
        ("Idle", person.animate(Motion::Idle, 0.0).map_err(|e| format!("{e}"))?),
        (
            "Walk",
            person
                .animate(Motion::Walk, 0.25 * Motion::Walk.period())
                .map_err(|e| format!("{e}"))?,
        ),
        (
            "Sprint",
            person
                .animate(Motion::Run, 0.35 * Motion::Run.period())
                .map_err(|e| format!("{e}"))?,
        ),
        ("DeepSquat", person.pose(&squat).map_err(|e| format!("{e}"))?),
        (
            "WideAbduction",
            person.pose(&wide_abduct).map_err(|e| format!("{e}"))?,
        ),
        (
            "HighLegLift",
            person.pose(&high_lift).map_err(|e| format!("{e}"))?,
        ),
    ];

    let mut full_sheet = RgbImage::from_pixel(
        (3 * tile + 4 * pad) as u32,
        (2 * tile + 3 * pad) as u32,
        Rgb([18, 20, 26]),
    );
    let mut close_stretch_sheet = RgbImage::from_pixel(
        (6 * tile + 7 * pad) as u32,
        (2 * tile + 3 * pad) as u32,
        Rgb([18, 20, 26]),
    );

    for (pi, (name, skin)) in poses.iter().enumerate() {
        let composed = composer.compose_with_surface(&person, skin, &surf_active);
        if !composed.is_valid() {
            return Err(format!("invalid composed mesh on {name}"));
        }
        let metrics = composed.measure_pose_metrics(&rest_composed, &surf_active.indices);
        println!(
            "  {:<14} | true_rim_seam={:.4}mm | groin_stretch_delta={:5.2}mm | edge_stretch=[{:.3}..{:.3}..{:.3}] | inv_tris={} deg_tris={} | move={:6.1}mm",
            name,
            metrics.true_rim_seam_max_mm,
            metrics.collar_stretch_delta_max_mm,
            metrics.min_edge_stretch,
            metrics.mean_edge_stretch,
            metrics.max_edge_stretch,
            metrics.inverted_triangles,
            metrics.degenerate_triangles,
            metrics.pelvis_displacement_mm
        );

        let cen = pelvis_centroid(&composed);
        let full_ox = pad + (pi % 3) * (tile + pad);
        let full_oy = pad + (pi / 3) * (tile + pad);
        render_tile(
            &mut full_sheet,
            full_ox,
            full_oy,
            tile,
            &composed,
            None,
            Vec3::new(cen.x, cen.y.clamp(0.45, 0.92), cen.z),
            1.95,
            24.0,
            6.0,
        );

        // Top row: natural shaded close-up. Bottom row: elastic stretch heatmap.
        let (close_yaw, close_pitch) = if *name == "DeepSquat" {
            (0.0, -58.0)
        } else {
            (18.0, -26.0)
        };
        let cx = pad + pi * (tile + pad);
        render_tile(
            &mut close_stretch_sheet,
            cx,
            pad,
            tile,
            &composed,
            None,
            cen,
            0.24,
            close_yaw,
            close_pitch,
        );
        render_tile(
            &mut close_stretch_sheet,
            cx,
            2 * pad + tile,
            tile,
            &composed,
            Some(&metrics.per_vertex_stretch),
            cen,
            0.24,
            close_yaw,
            close_pitch,
        );
    }

    let full_png = out_dir.join("pelvis_extreme_poses_full.png");
    full_sheet
        .save(&full_png)
        .map_err(|e| format!("save full sheet: {e}"))?;
    let cs_png = out_dir.join("pelvis_extreme_poses_closeup_and_stretch.png");
    close_stretch_sheet
        .save(&cs_png)
        .map_err(|e| format!("save closeup/stretch sheet: {e}"))?;

    // -----------------------------------------------------------------------
    // PART 3: Isolated /rig/biped/anatomy FPACK02 Bus & Cross-Class Rejection
    // -----------------------------------------------------------------------
    println!("\n=== PART 3: Isolated /rig/biped/anatomy FPACK02 Bus & Cross-Class Guard ===");
    for bad in [
        RigClass::BipedCore,
        RigClass::BipedFace,
        RigClass::Quadruped,
        RigClass::Arachnid,
    ] {
        let bad_ch = RigChannel::new(
            &bad,
            "TestJoint".into(),
            "root".into(),
            false,
            [0.0; 3],
            [0.0, 0.0, 0.0, 1.0],
        );
        let bad_inst = RigInstinct {
            schema: RigSchema::new(bad.clone(), "root".into(), 1.0, vec!["Tip".into()], vec![bad_ch]),
            mean: vec![0.0; 11],
            scale: vec![1.0; 11],
            sizes: vec![11, 6],
            layers: vec![(vec![0.0; 66], vec![0.0; 6])],
            sources: "cross_class_probe".into(),
        };
        let res = check_anatomy_bus(&bad_inst);
        assert!(
            matches!(res, Err(RigError::ClassMismatch { .. })),
            "expected ClassMismatch for {bad:?}"
        );
        println!("  Cross-class reject {bad:?}: OK (RigError::ClassMismatch)");
    }

    let mut bus_sheet = RgbImage::from_pixel(
        (4 * tile + 5 * pad) as u32,
        (tile + 2 * pad) as u32,
        Rgb([18, 20, 26]),
    );
    for (bi, phase) in [0.0f32, 0.33, 0.67, 1.0].iter().enumerate() {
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
        let mut bias = axes(Quat::from_rotation_x(0.85 * *phase)).to_vec();
        bias.extend([0.0, 0.010 * *phase, 0.004 * *phase]);
        let inst = RigInstinct {
            schema,
            mean: vec![0.0; 11],
            scale: vec![1.0; 11],
            sizes: vec![11, 9],
            layers: vec![(vec![0.0; 99], bias)],
            sources: "pelvis_proof_suite".into(),
        };
        let pack = InstinctPack::new_multi_bus(PackMetadata::default(), None, vec![inst]);
        let consumer = PelvicAnatomyBusConsumer::from_pack(&pack)
            .map_err(|e| format!("bus bind failed: {e:?}"))?;
        let pred = consumer
            .evaluate((Vec3::ZERO, Quat::IDENTITY), &[Vec3::new(0.0, 1.0, 0.0)])
            .map_err(|e| format!("bus eval failed: {e:?}"))?;
        let surf = provider.build_with_anatomy_bus(
            &composer.anchors,
            &params,
            &drive_peak,
            pred.as_ref(),
        );
        let composed = composer.compose_with_surface(&person, &inspect_skin, &surf);
        println!(
            "  Bus phase={:.2} | valid={} rim_seam={:.4}mm",
            phase,
            composed.is_valid(),
            composed.rim_seam_max_mm
        );
        let cen = pelvis_centroid(&composed);
        render_tile(
            &mut bus_sheet,
            pad + bi * (tile + pad),
            pad,
            tile,
            &composed,
            None,
            cen,
            0.22,
            16.0,
            -26.0,
        );
    }
    let bus_png = out_dir.join("pelvis_bus_animation.png");
    bus_sheet
        .save(&bus_png)
        .map_err(|e| format!("save bus sheet: {e}"))?;

    println!(
        "\nWrote:\n  {}\n  {}\n  {}\n  {}",
        phys_png.display(),
        full_png.display(),
        cs_png.display(),
        bus_png.display()
    );
    Ok(())
}

#[cfg(feature = "people")]
fn pelvis_centroid(mesh: &genny_pelvis::ComposedBodyMesh) -> bevy_math::Vec3 {
    let base = mesh.host_vertex_count;
    let mut sum = bevy_math::Vec3::ZERO;
    let mut cnt = 0usize;
    for p in &mesh.positions[base..] {
        sum += bevy_math::Vec3::from_array(*p);
        cnt += 1;
    }
    if cnt > 0 {
        sum / cnt as f32
    } else {
        bevy_math::Vec3::new(0.0, 0.85, 0.0)
    }
}

#[cfg(feature = "people")]
fn stretch_to_color(ratio: f32) -> [f32; 3] {
    // Blue (<0.92 compression) -> Neutral grey (1.00) -> Amber/Red (>1.08 stretch).
    let d = ((ratio - 1.0) / 0.14).clamp(-1.0, 1.0);
    if d >= 0.0 {
        [
            0.55 + 0.42 * d,
            0.55 - 0.18 * d * d,
            0.55 - 0.45 * d,
        ]
    } else {
        let c = -d;
        [
            0.55 - 0.42 * c,
            0.55 - 0.10 * c,
            0.55 + 0.42 * c,
        ]
    }
}

#[cfg(feature = "people")]
#[allow(clippy::too_many_arguments)]
fn render_tile(
    img: &mut image::RgbImage,
    ox: usize,
    oy: usize,
    size: usize,
    mesh: &genny_pelvis::ComposedBodyMesh,
    stretch_map: Option<&[f32]>,
    target: bevy_math::Vec3,
    span_m: f32,
    yaw_deg: f32,
    pitch_deg: f32,
) {
    use bevy_math::Vec3;
    use image::Rgb;

    let (sy, cy) = yaw_deg.to_radians().sin_cos();
    let (sp, cp) = pitch_deg.to_radians().sin_cos();
    let cam_dir = Vec3::new(sy * cp, sp, cy * cp).normalize();
    let fwd = -cam_dir;
    let right = fwd.cross(Vec3::Y).normalize_or(Vec3::X);
    let up = right.cross(fwd).normalize_or(Vec3::Y);
    let key = (right * 0.45 + up * 0.65 - fwd * 0.65).normalize();
    let fill = (-right * 0.55 + up * 0.25 - fwd * 0.35).normalize();
    let scale = size as f32 / span_m;
    let half = size as f32 * 0.5;
    let host_n = mesh.host_vertex_count;

    let proj: Vec<[f32; 3]> = mesh
        .positions
        .iter()
        .map(|&p| {
            let d = Vec3::from_array(p) - target;
            [half + d.dot(right) * scale, half - d.dot(up) * scale, d.dot(fwd)]
        })
        .collect();
    let mut zbuf = vec![f32::INFINITY; size * size];

    for tri in mesh.indices.chunks_exact(3) {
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

        let n0 = Vec3::from_array(mesh.normals[i0]);
        let n1 = Vec3::from_array(mesh.normals[i1]);
        let n2 = Vec3::from_array(mesh.normals[i2]);
        let color_of = |vi: usize| -> [f32; 3] {
            if let Some(smap) = stretch_map {
                if vi >= host_n {
                    stretch_to_color(smap.get(vi - host_n).copied().unwrap_or(1.0))
                } else {
                    [0.34, 0.36, 0.40]
                }
            } else {
                mesh.colors[vi]
            }
        };
        let (c0, c1, c2) = (color_of(i0), color_of(i1), color_of(i2));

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
                if n.dot(-fwd) < 0.0 {
                    n = -n;
                }
                let lit = 0.24 + 0.64 * n.dot(key).max(0.0) + 0.22 * n.dot(fill).max(0.0);
                let col = [
                    (c0[0] * w0 + c1[0] * w1 + c2[0] * w2) * lit,
                    (c0[1] * w0 + c1[1] * w1 + c2[1] * w2) * lit,
                    (c0[2] * w0 + c1[2] * w1 + c2[2] * w2) * lit,
                ];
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

#[cfg(not(feature = "people"))]
fn run(_args: &[String]) -> Result<(), String> {
    Err("run with `--features people`".into())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
