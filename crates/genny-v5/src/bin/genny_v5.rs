// SPDX-License-Identifier: GPL-3.0-only

//! Factory CLI for `genny-v5`: fast zero-ICP character build, MatSynth PBR
//! texture bake, `/rig/biped/face` `FPACK02` Instinct trainer, and `--release`
//! micro-benchmarks (`M1` FaceInstinct + `M2` FastSubdStencil + `M3` FacialMuscleRig).

#![forbid(unsafe_code)]

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use foreplay_motion::face_instinct::default_starter_curriculum;
use foreplay_motion::{
    FACE_CHANNEL_NAMES, FaceContext, FaceInstinct, FaceMicroLife, FaceMuscleState, InstinctPack,
    MicroExpressionKind, PackMetadata, SpeechVisemeDriver,
};
use foreplay_physiology::plugin::PelvicTissueDrive;
use genny_v5::{
    Archetype, BaseCage, BuildOptions, DEFAULT_IRIS_RGB, ExtraSubmesh, FaceAndScalpGroom,
    FacialMuscleRig, FastSubdStencil, GennyV5Basis, GlbExportOptions, HairColorPreset,
    HairStylePreset, MatsynthSkinSpec, MatsynthSkinTextures, OralCavity, PelvicAnatomyParams,
    PosedFace, SkinChartRegion, SkinSwatch, StrainSample, SurfaceStrainSolver,
    apply_kelvinlets_into, cheek_compression_bulge, export_rigged_glb, validate_glb_bytes,
};

fn parse_hair_color(s: &str) -> Result<HairColorPreset, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "auburn" => Ok(HairColorPreset::Auburn),
        "espresso" => Ok(HairColorPreset::Espresso),
        "honey_blonde" | "blonde" => Ok(HairColorPreset::HoneyBlonde),
        "raven_black" | "black" => Ok(HairColorPreset::RavenBlack),
        "platinum" => Ok(HairColorPreset::Platinum),
        "silver_fox" | "silver" => Ok(HairColorPreset::SilverFox),
        "chestnut" => Ok(HairColorPreset::Chestnut),
        other => Err(format!(
            "unknown hair color `{other}` (expected auburn|espresso|honey_blonde|blonde|raven_black|black|platinum|silver_fox|silver|chestnut)"
        )),
    }
}

fn parse_archetype(s: &str) -> Result<Archetype, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "slim_athletic_female" | "slim" => Ok(Archetype::SlimAthleticFemale),
        "curvy_female" | "curvy" => Ok(Archetype::CurvyFemale),
        "hourglass_female" | "hourglass" => Ok(Archetype::HourglassFemale),
        "muscular_male" | "muscular" => Ok(Archetype::MuscularMale),
        "lean_male" | "lean" => Ok(Archetype::LeanMale),
        other => Err(format!(
            "unknown archetype `{other}` (expected slim_athletic_female|curvy_female|hourglass_female|muscular_male|lean_male)"
        )),
    }
}

fn flag_val(args: &[String], flag: &str) -> Result<Option<String>, String> {
    let Some(i) = args.iter().position(|a| a == flag) else {
        return Ok(None);
    };
    let next = args
        .get(i + 1)
        .ok_or_else(|| format!("missing value after flag {flag}"))?;
    if next.starts_with("--") {
        return Err(format!("missing value after flag {flag} (got flag `{next}`)"));
    }
    Ok(Some(next.clone()))
}

fn flag_f32(args: &[String], flag: &str, def: f32) -> Result<f32, String> {
    match flag_val(args, flag)? {
        Some(raw) => {
            let v = raw
                .parse::<f32>()
                .map_err(|e| format!("invalid float for {flag} (`{raw}`): {e}"))?;
            if !v.is_finite() {
                return Err(format!("non-finite float for {flag} (`{raw}`)"));
            }
            Ok(v)
        }
        None => Ok(def),
    }
}

fn cmd_build(args: &[String]) -> Result<(), String> {
    let arch = parse_archetype(
        &flag_val(args, "--archetype")?.unwrap_or_else(|| "slim_athletic_female".into()),
    )?;
    let out_dir = PathBuf::from(
        flag_val(args, "--out")?.unwrap_or_else(|| "/tmp/genny-v5-out".into()),
    );
    let expr_name = flag_val(args, "--expression")?.unwrap_or_else(|| "neutral".into());
    let include_pelvis = !args.iter().any(|a| a == "--neutral-pelvis");
    let params = PelvicAnatomyParams {
        length_scale: flag_f32(args, "--length", 1.0)?,
        girth_scale: flag_f32(args, "--girth", 1.0)?,
        scrotum_scale: flag_f32(args, "--scrotum", 1.0)?,
        hang_drop: flag_f32(args, "--hang", 1.0)?,
        foreskin: flag_f32(args, "--foreskin", 0.0)?,
    };

    let t0 = Instant::now();
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions {
        subd_levels: 1,
        pelvis_refine_levels: 1,
        anatomy_params: params,
    };
    let drive = PelvicTissueDrive::default();
    let human = basis.build_archetype(cage, arch, include_pelvis, &drive, &opts);
    let rig = FacialMuscleRig::build(&human);
    let expr = FaceMuscleState::from_preset_name(&expr_name)
        .ok_or_else(|| format!("unknown expression `{expr_name}`"))?;
    let posed = rig.apply(&human, &expr.values);

    let obj_path = out_dir.join(format!("{}.obj", arch.label()));
    std::fs::write(&obj_path, human.to_obj_with_uv(Some(&posed.positions)))
        .map_err(|e| format!("write {}: {e}", obj_path.display()))?;

    let sw = SkinSwatch::from_linear_rgb(basis.entries[arch.index()].skin_rgb);
    let body_tile = MatsynthSkinTextures::synthesize(MatsynthSkinSpec {
        size: 256,
        physical_size_m: 0.08,
        region: SkinChartRegion::Body,
        seed: 0x51A7_0001,
        swatch: sw,
    });
    let manifest_path = out_dir.join("body_manifest.json");
    std::fs::write(&manifest_path, body_tile.manifest_json())
        .map_err(|e| format!("write {}: {e}", manifest_path.display()))?;

    let stats = human.topology_stats();
    println!(
        "BUILT {} ({}) in {}ms | v={} t={} wt=({}, {}) | obj={} | manifest={}",
        arch.label(),
        expr_name,
        t0.elapsed().as_millis(),
        stats.vertices,
        stats.triangles,
        stats.boundary_edges,
        stats.non_manifold_edges,
        obj_path.display(),
        manifest_path.display()
    );
    Ok(())
}

fn load_mocap_sequence(path: &Path) -> Result<(Vec<FaceMuscleState>, &'static str), String> {
    let txt = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if ext == "json" {
        return Ok((FaceMuscleState::from_beat2_json(&txt)?, "beat2_json"));
    }
    if ext == "csv" {
        let header_upper = txt.lines().next().unwrap_or("").to_ascii_uppercase();
        if header_upper.contains("AU01")
            || header_upper.contains("AU04")
            || header_upper.contains("AU12")
            || header_upper.contains("AU26")
            || header_upper.contains("AU45")
        {
            return Ok((FaceMuscleState::from_facs_au_csv(&txt)?, "facs_au_csv"));
        }
        return Ok((FaceMuscleState::from_arkit_csv(&txt)?, "arkit_csv"));
    }
    Err(format!("unsupported mocap file extension: {}", path.display()))
}

fn cmd_train_face_pack(args: &[String]) -> Result<(), String> {
    let out_path = PathBuf::from(
        flag_val(args, "--out")?.unwrap_or_else(|| "/tmp/genny-v5-face.fipack".into()),
    );
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    let t0 = Instant::now();
    let fps = flag_f32(args, "--fps", 30.0)?;
    if fps <= 0.0 {
        return Err(format!("--fps must be > 0, got {fps}"));
    }
    let dataset_arg = match flag_val(args, "--dataset")? {
        Some(v) => Some(v),
        None => flag_val(args, "--arkit-csv")?,
    };
    let mut seqs: Vec<Vec<(FaceContext, FaceMuscleState)>> = Vec::new();
    let mut dataset_frames = 0usize;
    let mut dataset_files = 0usize;
    if let Some(arg) = dataset_arg {
        let p = Path::new(&arg);
        if !p.exists() {
            return Err(format!("dataset path does not exist: {}", p.display()));
        }
        let mut paths = Vec::new();
        if p.is_file() {
            paths.push(p.to_path_buf());
        } else if p.is_dir() {
            for ent in std::fs::read_dir(p).map_err(|e| format!("read_dir {}: {e}", p.display()))? {
                let path = ent.map_err(|e| format!("dir entry {}: {e}", p.display()))?.path();
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|s| s.to_ascii_lowercase());
                if matches!(ext.as_deref(), Some("csv" | "json")) {
                    paths.push(path);
                }
            }
            paths.sort();
        } else {
            return Err(format!("dataset path is neither file nor directory: {}", p.display()));
        }
        for path in paths {
            let (frames, kind) = load_mocap_sequence(&path)?;
            dataset_frames += frames.len();
            dataset_files += 1;
            println!("LOADED {} frames ({kind}) from {}", frames.len(), path.display());
            let pairs: Vec<_> = frames
                .into_iter()
                .map(|f| (FaceContext::infer_from_muscles(&f), f))
                .collect();
            if !pairs.is_empty() {
                seqs.push(pairs);
            }
        }
    }

    let face = if seqs.is_empty() {
        FaceInstinct::train_default_starter()
    } else {
        let mut all_samples = default_starter_curriculum();
        let flat_custom: Vec<_> = seqs.iter().flat_map(|s| s.iter().copied()).collect();
        all_samples.extend_from_slice(&flat_custom);
        // Train MLP weights across starter + mocap dataset, then calibrate
        // temporal inertia `channel_tau_s` ONLY from real temporal sequences
        // (never poisoning tau with shuffled static starter pairs).
        let mut trained = FaceInstinct::train_from_samples(
            &all_samples,
            320,
            0xFACE_2026,
            "starter+mocap_dataset",
        );
        let seq_refs: Vec<&[(FaceContext, FaceMuscleState)]> =
            seqs.iter().map(Vec::as_slice).collect();
        if seqs.iter().any(|s| s.len() >= 2) {
            let tau_cal = FaceInstinct::train_from_sequences(
                &seq_refs,
                fps,
                1,
                0xFACE_2026,
                "tau_calib",
            );
            trained.channel_tau_s = tau_cal.channel_tau_s;
        }
        let base_rms = FaceInstinct::neutral("neutral").rms_error(&flat_custom);
        let trained_rms = trained.rms_error(&flat_custom);
        println!(
            "TRAINED on {dataset_files} file(s) / {dataset_frames} frames @ {fps:.1} fps | custom_rms: {base_rms:.4} -> {trained_rms:.4}"
        );
        trained
    };
    let meta = PackMetadata {
        name: if seqs.is_empty() {
            "genny-v5-face-starter".into()
        } else {
            "genny-v5-face-adapted".into()
        },
        description: "Isolated /rig/biped/face FACS + physiology + speech Instinct controller (FPFACE01 v2)".into(),
        ..PackMetadata::default()
    };
    let pack = InstinctPack::new_multi_bus(meta, None, Vec::new()).with_face(face.clone());
    pack.save(&out_path)
        .map_err(|e| format!("save {}: {e}", out_path.display()))?;

    let reloaded = InstinctPack::load(&out_path)
        .map_err(|e| format!("reload {}: {e}", out_path.display()))?;
    let rf = reloaded
        .face()
        .ok_or_else(|| "reloaded pack missing SECTION_FACE".to_string())?;
    let ctx = foreplay_motion::FaceContext {
        valence: 0.85,
        arousal: 0.45,
        social_smile: 0.90,
        ..foreplay_motion::FaceContext::default()
    };
    let n = 1000usize;
    let tb = Instant::now();
    for _ in 0..n {
        black_box(rf.predict(black_box(&ctx)));
    }
    let infer_us = tb.elapsed().as_secs_f64() * 1e6 / n as f64;
    println!(
        "SAVED FPACK02 face pack -> {} ({} bytes, trained in {}ms, infer={:.3} us/call, namespace={}, dataset_frames={})",
        out_path.display(),
        std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0),
        t0.elapsed().as_millis(),
        infer_us,
        rf.namespace,
        dataset_frames,
    );
    Ok(())
}

fn cmd_export_glb(args: &[String]) -> Result<(), String> {
    let arch = parse_archetype(
        &flag_val(args, "--archetype")?.unwrap_or_else(|| "slim_athletic_female".into()),
    )?;
    let out_path = PathBuf::from(
        flag_val(args, "--out")?.unwrap_or_else(|| format!("/tmp/genny-v5-out/{}.glb", arch.label()).into()),
    );
    let include_pelvis = !args.iter().any(|a| a == "--neutral-pelvis");
    let hair_style = match flag_val(args, "--hair")? {
        Some(raw) => HairStylePreset::from_cli_name(&raw).ok_or_else(|| {
            format!(
                "unknown hair style `{raw}` (expected none|short_crop|bob_waves|long_waves|slick_back)"
            )
        })?,
        None => HairStylePreset::None,
    };
    let hair_color = match flag_val(args, "--hair-color")? {
        Some(raw) => parse_hair_color(&raw)?,
        None => HairColorPreset::Chestnut,
    };
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    let t0 = Instant::now();
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let human = basis.build_archetype(
        cage,
        arch,
        include_pelvis,
        &PelvicTissueDrive::default(),
        &BuildOptions::default(),
    );
    let rig = FacialMuscleRig::build(&human);
    let neutral = FaceMuscleState::neutral();
    let posed = rig.apply_into_mesh(&human, &neutral.values, DEFAULT_IRIS_RGB);
    let oral = OralCavity::build(&rig.landmarks);
    let oral_mesh = oral.pose(&neutral.values);
    let groom = FaceAndScalpGroom::build(&human, &rig.landmarks, hair_style, hair_color);
    let mut hair_mesh = groom.empty_mesh();
    groom.pose_into(
        &posed.positions,
        &posed.normals,
        bevy_math::Quat::IDENTITY,
        &mut hair_mesh,
    );
    let (tm_pos, tm_nrm, tm_col, tm_idx) = posed.tear_meniscus_mesh();
    let mut extras = vec![
        ExtraSubmesh {
            name: "OralCavity",
            positions: &oral_mesh.positions,
            normals: &oral_mesh.normals,
            colors: &oral_mesh.colors,
            indices: &oral_mesh.indices,
            metallic: 0.0,
            roughness: 0.25,
        },
        ExtraSubmesh {
            name: "TearMeniscus",
            positions: tm_pos,
            normals: tm_nrm,
            colors: tm_col,
            indices: tm_idx,
            metallic: 0.0,
            roughness: 0.04,
        },
    ];
    if !hair_mesh.positions.is_empty() {
        extras.push(hair_mesh.to_extra_submesh("HairGroom", 0.44));
    }
    let glb = export_rigged_glb(&human, Some(&rig), &extras, &GlbExportOptions::default())?;
    let summary = validate_glb_bytes(&glb)?;
    std::fs::write(&out_path, &glb).map_err(|e| format!("write {}: {e}", out_path.display()))?;
    println!(
        "EXPORTED GLB {} (hair={}/{}) in {}ms | {} bytes | joints={} morphs={} imgs={} strands={} v={} t={} -> {}",
        arch.label(),
        hair_style.name(),
        hair_color.name(),
        t0.elapsed().as_millis(),
        summary.total_bytes,
        summary.joint_count,
        summary.morph_target_count,
        summary.embedded_image_count,
        groom.total_strand_count(),
        summary.body_vertex_count,
        summary.body_triangle_count,
        out_path.display(),
    );
    Ok(())
}

fn cmd_speak(args: &[String]) -> Result<(), String> {
    let text = flag_val(args, "--text")?.unwrap_or_else(|| "Hello world! Amazing to meet you.".into());
    let duration = flag_f32(args, "--duration", 2.2)?;
    let fps = flag_f32(args, "--fps", 30.0)?;
    if duration <= 0.0 {
        return Err(format!("--duration must be > 0, got {duration}"));
    }
    if fps <= 0.0 {
        return Err(format!("--fps must be > 0, got {fps}"));
    }
    let out_path = PathBuf::from(
        flag_val(args, "--out")?.unwrap_or_else(|| "/tmp/genny-v5-out/speech_65ch.csv".into()),
    );
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    let mut frames = SpeechVisemeDriver::from_text(&text, duration, fps);
    let mut micro = FaceMicroLife::new(0x5F1E_2036);
    micro.trigger_micro(MicroExpressionKind::FlashSmile, 0.55, 0.28);
    let dt = 1.0 / fps.max(1.0);
    for (i, st) in frames.iter_mut().enumerate() {
        let breath = (i as f32 * dt * 0.25).rem_euclid(1.0);
        let gaze = [0.15 * (i as f32 * 0.08).sin(), 0.06 * (i as f32 * 0.05).cos()];
        micro.apply(dt, breath, 0.35, gaze, st);
    }
    let mut csv = String::with_capacity(frames.len() * 480);
    csv.push_str("Frame");
    for name in FACE_CHANNEL_NAMES {
        csv.push(',');
        csv.push_str(name);
    }
    csv.push('\n');
    for (i, st) in frames.iter().enumerate() {
        csv.push_str(&i.to_string());
        for v in st.values {
            csv.push(',');
            csv.push_str(&format!("{v:.5}"));
        }
        csv.push('\n');
    }
    std::fs::write(&out_path, &csv).map_err(|e| format!("write {}: {e}", out_path.display()))?;
    println!(
        "SPOKE {} frames ({:.2}s @ {:.1} fps) -> {}",
        frames.len(),
        duration,
        fps,
        out_path.display()
    );
    Ok(())
}

fn cmd_bench() -> Result<(), String> {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let stencil = FastSubdStencil::builtin();
    let e = &basis.entries[Archetype::SlimAthleticFemale.index()];
    let rest: Vec<_> = cage
        .rest_positions
        .iter()
        .zip(&e.deltas)
        .map(|(&p, &d)| p * e.scale + d)
        .collect();
    let mut out_pos = Vec::with_capacity(stencil.out_verts);

    let warmup = 5usize;
    let iters = 100usize;
    let p99_idx = ((iters * 99 + 99) / 100).saturating_sub(1).min(iters - 1);

    for _ in 0..warmup {
        stencil.apply_positions(black_box(&rest), &mut out_pos);
        black_box(&out_pos);
    }
    let mut subd_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        stencil.apply_positions(black_box(&rest), &mut out_pos);
        black_box(&out_pos);
        subd_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    subd_ms.sort_by(f64::total_cmp);

    let human = basis.build_archetype(
        cage,
        Archetype::SlimAthleticFemale,
        true,
        &PelvicTissueDrive::default(),
        &BuildOptions::default(),
    );
    let rig = FacialMuscleRig::build(&human);
    let smile = FaceMuscleState::smile();
    for _ in 0..warmup {
        black_box(rig.apply(black_box(&human), black_box(&smile.values)));
    }
    let mut face_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        black_box(rig.apply(black_box(&human), black_box(&smile.values)));
        face_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    face_ms.sort_by(f64::total_cmp);

    let mut posed_buf = PosedFace::for_rig(&human, &rig);
    for _ in 0..warmup {
        rig.apply_into(black_box(&human), black_box(&smile.values), DEFAULT_IRIS_RGB, &mut posed_buf);
        black_box(posed_buf.positions.first());
    }
    let mut face_zero_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        rig.apply_into(black_box(&human), black_box(&smile.values), DEFAULT_IRIS_RGB, &mut posed_buf);
        black_box(posed_buf.positions.first());
        face_zero_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    face_zero_ms.sort_by(f64::total_cmp);

    let b_opts = BuildOptions::default();
    let b_drive = PelvicTissueDrive::default();
    let mut build_ms = Vec::with_capacity(15);
    let _ = black_box(basis.build_archetype(cage, Archetype::SlimAthleticFemale, true, &b_drive, &b_opts));
    for _ in 0..15 {
        let t = Instant::now();
        let h = basis.build_archetype(cage, Archetype::SlimAthleticFemale, true, &b_drive, &b_opts);
        black_box(h.positions.len());
        build_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    build_ms.sort_by(f64::total_cmp);

    let oral = OralCavity::build(&rig.landmarks);
    let mut oral_buf = oral.for_cavity();
    for _ in 0..warmup {
        oral.pose_into(black_box(&smile.values), &mut oral_buf);
    }
    let to = Instant::now();
    let n_oral = 200usize;
    for _ in 0..n_oral {
        oral.pose_into(black_box(&smile.values), &mut oral_buf);
        black_box(oral_buf.positions.first());
    }
    let oral_us = to.elapsed().as_secs_f64() * 1e6 / n_oral as f64;

    let extras = [ExtraSubmesh {
        name: "OralCavity",
        positions: &oral_buf.positions,
        normals: &oral_buf.normals,
        colors: &oral_buf.colors,
        indices: &oral_buf.indices,
        metallic: 0.0,
        roughness: 0.25,
    }];
    let tg = Instant::now();
    let glb = export_rigged_glb(&human, Some(&rig), &extras, &GlbExportOptions::default())?;
    let glb_ms = tg.elapsed().as_secs_f64() * 1e3;
    black_box(glb.len());

    let fi = FaceInstinct::train_default_starter();
    let ctx = foreplay_motion::FaceContext {
        valence: 0.8,
        social_smile: 0.9,
        ..foreplay_motion::FaceContext::default()
    };
    let n_inf = 5000usize;
    for _ in 0..200 {
        black_box(fi.predict(black_box(&ctx)));
    }
    let ti = Instant::now();
    for _ in 0..n_inf {
        black_box(fi.predict(black_box(&ctx)));
    }
    let fi_us = ti.elapsed().as_secs_f64() * 1e6 / n_inf as f64;

    // Wave 2 physics & hair micro-benchmarks (zero-alloc steady state).
    let sc = rig.landmarks.scale;
    let roi_verts: Vec<u32> = human
        .rest_positions
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            if p.y >= rig.landmarks.chin_y - 0.01 * sc
                && p.y <= rig.landmarks.brow_y + 0.045 * sc
                && p.z >= rig.landmarks.eye_center_l.z - 0.055 * sc
            {
                Some(i as u32)
            } else {
                None
            }
        })
        .collect();
    let strain_solver = SurfaceStrainSolver::build(&human.rest_positions, &human.indices, &roi_verts);
    let mut strain_buf = vec![StrainSample::default(); strain_solver.roi_vertex_count()];
    for _ in 0..warmup {
        strain_solver.solve_into(black_box(&posed_buf.positions), &mut strain_buf);
    }
    let ts = Instant::now();
    let n_strain = 100usize;
    for _ in 0..n_strain {
        strain_solver.solve_into(black_box(&posed_buf.positions), &mut strain_buf);
        black_box(strain_buf.first());
    }
    let strain_tensor_us = ts.elapsed().as_secs_f64() * 1e6 / n_strain as f64;

    let groom = FaceAndScalpGroom::build(
        &human,
        &rig.landmarks,
        HairStylePreset::LongWaves,
        HairColorPreset::Auburn,
    );
    let mut hair_buf = groom.empty_mesh();
    for _ in 0..warmup {
        groom.pose_into(
            black_box(&posed_buf.positions),
            black_box(&posed_buf.normals),
            bevy_math::Quat::IDENTITY,
            &mut hair_buf,
        );
    }
    let th = Instant::now();
    let n_hair = 100usize;
    for _ in 0..n_hair {
        groom.pose_into(
            black_box(&posed_buf.positions),
            black_box(&posed_buf.normals),
            bevy_math::Quat::IDENTITY,
            &mut hair_buf,
        );
        black_box(hair_buf.positions.first());
    }
    let hair_pose_us = th.elapsed().as_secs_f64() * 1e6 / n_hair as f64;

    let kelv_brushes = cheek_compression_bulge(&rig.landmarks, 0.75, 0.75);
    let mut kelv_out = human.rest_positions.clone();
    for _ in 0..warmup {
        apply_kelvinlets_into(black_box(&kelv_brushes), black_box(&human.rest_positions), &mut kelv_out);
    }
    let tk = Instant::now();
    let n_kelv = 50usize;
    for _ in 0..n_kelv {
        apply_kelvinlets_into(black_box(&kelv_brushes), black_box(&human.rest_positions), &mut kelv_out);
        black_box(kelv_out.first());
    }
    let kelvinlet_us = tk.elapsed().as_secs_f64() * 1e6 / n_kelv as f64;

    println!(
        "{{\n  \"warmup\": {},\n  \"iters\": {},\n  \"m1_face_instinct_us\": {:.3},\n  \"m2_fast_subd_min_ms\": {:.3},\n  \"m2_fast_subd_p50_ms\": {:.3},\n  \"m2_fast_subd_p99_ms\": {:.3},\n  \"m3_facial_rig_min_ms\": {:.3},\n  \"m3_facial_rig_p50_ms\": {:.3},\n  \"m3_facial_rig_p99_ms\": {:.3},\n  \"m3_facial_rig_zero_alloc_min_ms\": {:.3},\n  \"m3_facial_rig_zero_alloc_p50_ms\": {:.3},\n  \"m3_facial_rig_zero_alloc_p99_ms\": {:.3},\n  \"oral_pose_us\": {:.3},\n  \"strain_tensor_us\": {:.3},\n  \"strain_roi_tris\": {},\n  \"hair_pose_us\": {:.3},\n  \"hair_strands\": {},\n  \"kelvinlet_us\": {:.3},\n  \"glb_export_ms\": {:.3},\n  \"glb_bytes\": {},\n  \"build_human_female_p50_ms\": {:.3},\n  \"build_human_female_p99_ms\": {:.3}\n}}",
        warmup,
        iters,
        fi_us,
        subd_ms[0],
        subd_ms[iters / 2],
        subd_ms[p99_idx],
        face_ms[0],
        face_ms[iters / 2],
        face_ms[p99_idx],
        face_zero_ms[0],
        face_zero_ms[iters / 2],
        face_zero_ms[p99_idx],
        oral_us,
        strain_tensor_us,
        strain_solver.roi_triangle_count(),
        hair_pose_us,
        groom.total_strand_count(),
        kelvinlet_us,
        glb_ms,
        glb.len(),
        build_ms[build_ms.len() / 2],
        build_ms[build_ms.len() - 1],
    );
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("build") => cmd_build(&args[1..]),
        Some("export-glb") => cmd_export_glb(&args[1..]),
        Some("train-face-pack") => cmd_train_face_pack(&args[1..]),
        Some("speak") => cmd_speak(&args[1..]),
        Some("bench") => cmd_bench(),
        _ => {
            println!(
                "genny-v5 factory CLI\n\
                 USAGE:\n  \
                   genny-v5 build --archetype <name> [--girth F] [--length F] [--foreskin F] [--expression <name>] [--out <dir>]\n  \
                   genny-v5 export-glb --archetype <name> [--hair <style>] [--hair-color <color>] [--neutral-pelvis] --out <path.glb>\n  \
                   genny-v5 train-face-pack --out <path.fipack> [--fps F] [--dataset <file-or-dir> | --arkit-csv <file-or-dir>]\n  \
                   genny-v5 speak --text \"<phrase>\" [--duration F] [--fps F] --out <path.csv>\n  \
                   genny-v5 bench"
            );
            Ok(())
        }
    }
}
