// SPDX-License-Identifier: GPL-3.0-only

//! Factory CLI for `genny-v5`: fast zero-ICP character build, MatSynth PBR
//! texture bake, `/rig/biped/face` `FPACK02` Instinct trainer, and `--release`
//! micro-benchmarks (`M1` FaceInstinct + `M2` FastSubdStencil + `M3` FacialMuscleRig).

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use bevy_math::{Quat, Vec3, vec3};
use foreplay_motion::face_instinct::default_starter_curriculum;
use foreplay_motion::{
    FACE_CHANNEL_NAMES, FaceContext, FaceInstinct, FaceMicroLife, FaceMuscleState, InstinctPack,
    MicroExpressionKind, PackMetadata, SpeechVisemeDriver,
};
use foreplay_physiology::plugin::PelvicTissueDrive;
use foreplay_physiology::{Activity, Bed, Physiology, Subject};
use genny_pelvis::{PelvisPhysiologyPlugin, PelvisStimulus};
use genny_v5::glb_export::compute_pelvic_morph_targets_for_human;
use genny_v5::{
    Archetype, BaseCage, BiophysicalChromophores, BuildOptions, BurleyDiffusionProfile,
    DEFAULT_IRIS_RGB, ExtraSubmesh, FaceAndScalpGroom, FacialMuscleRig, FastSubdStencil,
    GennyV5Basis, GlbExportOptions, GrownHuman, HairColorPreset, HairStylePreset, HumanBone,
    HumanPose, MatsynthSkinSpec, MatsynthSkinTextures, OralCavity, PelvicAnatomyParams, PosedFace,
    SkinChartRegion, SkinSurfaceMask, SkinSwatch, StrainSample, SurfaceStrainSolver,
    apply_kelvinlets_into, cheek_compression_bulge, evaluate_pelvis_qa, export_rigged_glb,
    measure_height, standard_pelvis_stress_poses, validate_glb_bytes,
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
    let mut glb_opts = GlbExportOptions::default();
    if include_pelvis {
        glb_opts.pelvic_morph_targets = compute_pelvic_morph_targets_for_human(
            &human,
            cage,
            basis,
            arch,
            &BuildOptions::default(),
        );
    }
    let glb = export_rigged_glb(&human, Some(&rig), &extras, &glb_opts)?;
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

// ============================================================================
// Pure-Rust zero-dependency PNG writer & spectral Burley SSS pelvic QA renderer
// ============================================================================

fn png_crc32(parts: &[&[u8]]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for part in parts {
        for &b in *part {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
    }
    !crc
}

fn png_adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let mut a = 1u32;
    let mut b = 0u32;
    for chunk in data.chunks(5_552) {
        for &byte in chunk {
            a += u32::from(byte);
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    (b << 16) | a
}

fn png_push_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let crc = png_crc32(&[chunk_type, data]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn write_rgb_png(path: &Path, width: usize, height: usize, rgb: &[u8]) -> Result<(), String> {
    if width == 0 || height == 0 || rgb.len() != width * height * 3 {
        return Err("invalid RGB image dimensions for PNG write".to_string());
    }
    let row_bytes = width * 3;
    let mut raw = Vec::with_capacity(height * (1 + row_bytes));
    for y in 0..height {
        raw.push(0);
        let start = y * row_bytes;
        raw.extend_from_slice(&rgb[start..start + row_bytes]);
    }
    let blocks = raw.len().div_ceil(65_535).max(1);
    let mut zlib = Vec::with_capacity(6 + raw.len() + blocks * 5);
    zlib.push(0x78);
    zlib.push(0x01);
    let mut off = 0usize;
    while off < raw.len() {
        let len = (raw.len() - off).min(65_535);
        zlib.push(if off + len == raw.len() { 0x01 } else { 0x00 });
        let l16 = len as u16;
        zlib.extend_from_slice(&l16.to_le_bytes());
        zlib.extend_from_slice(&(!l16).to_le_bytes());
        zlib.extend_from_slice(&raw[off..off + len]);
        off += len;
    }
    zlib.extend_from_slice(&png_adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(64 + zlib.len());
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 2;
    png_push_chunk(&mut png, b"IHDR", &ihdr);
    png_push_chunk(&mut png, b"IDAT", &zlib);
    png_push_chunk(&mut png, b"IEND", &[]);
    std::fs::write(path, &png).map_err(|e| format!("write {}: {e}", path.display()))
}

struct RgbCanvas {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

impl RgbCanvas {
    fn new(width: usize, height: usize, bg: [u8; 3]) -> Self {
        let mut pixels = Vec::with_capacity(width * height * 3);
        for _ in 0..width * height {
            pixels.extend_from_slice(&bg);
        }
        Self {
            width,
            height,
            pixels,
        }
    }

    #[inline]
    fn set_px(&mut self, x: usize, y: usize, rgb: [u8; 3]) {
        let idx = (y * self.width + x) * 3;
        self.pixels[idx] = rgb[0];
        self.pixels[idx + 1] = rgb[1];
        self.pixels[idx + 2] = rgb[2];
    }
}

fn qa_find_pelvis_center(pos: &[Vec3], rest: &[Vec3]) -> Vec3 {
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

fn qa_pelvis_roi(human: &GrownHuman) -> Vec<u32> {
    let h = measure_height(&human.rest_positions).unwrap_or(1.72).max(1.2);
    human
        .rest_positions
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            if p.x.abs() < 0.145 && p.y > 0.37 * h && p.y < 0.57 * h {
                Some(i as u32)
            } else {
                None
            }
        })
        .collect()
}

fn qa_strain_color(sample: &StrainSample) -> [f32; 3] {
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

#[allow(clippy::too_many_arguments)]
fn render_qa_tile(
    canvas: &mut RgbCanvas,
    ox: usize,
    oy: usize,
    size: usize,
    pos: &[Vec3],
    nrm: &[Vec3],
    colors: &[[f32; 3]],
    masks: &[SkinSurfaceMask],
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
    let key = (right * 0.42 + up * 0.58 + view_dir * 0.69).normalize();
    let fill = (-right * 0.58 + up * 0.24 + view_dir * 0.34).normalize();
    let rim = (-right * 0.35 + up * 0.48 - view_dir * 0.42).normalize();
    let half_key = (key + view_dir).normalize();
    let scale = size as f32 / span_m;
    let half = size as f32 * 0.5;

    let inv_burley_albedo = [
        1.0 / burley.albedo_rgb[0].max(0.05),
        1.0 / burley.albedo_rgb[1].max(0.05),
        1.0 / burley.albedo_rgb[2].max(0.05),
    ];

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

        let (n0, n1, n2) = (nrm[i0], nrm[i1], nrm[i2]);
        let color_of = |vi: usize| -> [f32; 3] {
            if let Some(smap) = strain_lookup {
                smap.get(&vi).map_or([0.42, 0.44, 0.48], qa_strain_color)
            } else {
                colors[vi]
            }
        };
        let (c0, c1, c2) = (color_of(i0), color_of(i1), color_of(i2));
        let m0 = masks.get(i0).copied().unwrap_or_default();
        let m1 = masks.get(i1).copied().unwrap_or_default();
        let m2 = masks.get(i2).copied().unwrap_or_default();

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
                if n.dot(view_dir) < 0.0 {
                    n = -n;
                }
                let base = [
                    c0[0] * w0 + c1[0] * w1 + c2[0] * w2,
                    c0[1] * w0 + c1[1] * w1 + c2[1] * w2,
                    c0[2] * w0 + c1[2] * w1 + c2[2] * w2,
                ];

                let col = if strain_lookup.is_some() {
                    let ndl = n.dot(key).max(0.0);
                    let lit = 0.28 + 0.58 * ndl + 0.18 * n.dot(fill).max(0.0);
                    [base[0] * lit, base[1] * lit, base[2] * lit]
                } else {
                    // Localized per-vertex moisture, roughness, flush & Burley spectral SSS
                    // (ZERO global specular glare on dry upper thighs!).
                    let v_moist = (m0.moisture * w0 + m1.moisture * w1 + m2.moisture * w2).clamp(0.0, 1.0);
                    let v_rough = (m0.roughness * w0 + m1.roughness * w1 + m2.roughness * w2).clamp(0.12, 0.95);
                    let v_flush = (m0.flush * w0 + m1.flush * w1 + m2.flush * w2).clamp(0.0, 1.0);
                    let v_cav = (m0.microcavity * w0 + m1.microcavity * w1 + m2.microcavity * w2).clamp(0.0, 0.5);

                    let ndl_signed = n.dot(key);
                    let fill_ndl = n.dot(fill).max(0.0);
                    let rim_ndl = n.dot(rim).max(0.0);
                    let ndv = n.dot(view_dir).clamp(0.0, 1.0);

                    // Thinner optical depth on perfused mucosal folds -> warm crimson Burley wrap.
                    let flush_excess = ((v_flush - 0.14) / 0.86).clamp(0.0, 1.0);
                    let thickness = (0.76 - 0.42 * flush_excess).clamp(0.28, 0.85);
                    let sss_wrap = burley.subsurface_wrap_rgb(ndl_signed, thickness);
                    let ao = 1.0 - 0.18 * v_cav;
                    let hemi = 0.15 + 0.05 * n.y.clamp(-1.0, 1.0);

                    // Subtle hemoglobin perfusion warmth strictly localized to flushed tissue.
                    let flushed_albedo = [
                        (base[0] * (1.0 + 0.06 * flush_excess)).clamp(0.0, 1.0),
                        (base[1] * (1.0 - 0.14 * flush_excess)).clamp(0.0, 1.0),
                        (base[2] * (1.0 - 0.11 * flush_excess)).clamp(0.0, 1.0),
                    ];

                    // Wet specular film strictly gated by localized per-vertex moisture
                    // (dry skin has moisture ~0.05 -> wet = 0.0 -> soft matte!).
                    let wet = ((v_moist - 0.12) / 0.88).clamp(0.0, 1.0);
                    let ndh = n.dot(half_key).max(0.0);
                    let f0 = 0.02 + 0.03 * wet;
                    let fresnel = f0 + (1.0 - f0) * (1.0 - ndv).powi(5);
                    let dry_spec = ndh.powf(12.0) * 0.016 * (1.0 - v_rough).max(0.10);
                    let wet_pow = 36.0 + 130.0 * wet * (1.0 - v_rough).clamp(0.15, 0.90);
                    let wet_spec = ndh.powf(wet_pow) * (0.34 * wet * (0.40 + 0.60 * fresnel));
                    let spec = dry_spec + wet_spec;

                    let mut out = [0.0f32; 3];
                    for ch_i in 0..3 {
                        let sss_key = (sss_wrap[ch_i] * inv_burley_albedo[ch_i]).clamp(0.0, 1.35);
                        let irr = (hemi + 0.72 * sss_key + 0.20 * fill_ndl + 0.06 * rim_ndl) * ao;
                        out[ch_i] = flushed_albedo[ch_i] * irr + spec;
                    }
                    out
                };

                let to_u8 = |v: f32| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
                canvas.set_px(ox + x, oy + y, [to_u8(col[0]), to_u8(col[1]), to_u8(col[2])]);
            }
        }
    }
}

fn bench_pose_into(human: &GrownHuman, pose: &HumanPose, iters: usize) -> (f64, f64, f64, bool) {
    let mut pos_buf = Vec::with_capacity(human.positions.len());
    let mut nrm_buf = Vec::with_capacity(human.normals.len());
    // Warmup & establish steady-state capacity.
    for _ in 0..5 {
        human.pose_into(black_box(pose), &mut pos_buf, &mut nrm_buf);
        black_box(pos_buf.first());
    }
    let pos_ptr = pos_buf.as_ptr();
    let nrm_ptr = nrm_buf.as_ptr();
    let pos_cap = pos_buf.capacity();
    let nrm_cap = nrm_buf.capacity();

    let mut samples = Vec::with_capacity(iters);
    let mut zero_alloc = true;
    for _ in 0..iters {
        let t = Instant::now();
        human.pose_into(black_box(pose), &mut pos_buf, &mut nrm_buf);
        black_box(pos_buf.first());
        black_box(nrm_buf.first());
        samples.push(t.elapsed().as_secs_f64() * 1e3);
        if pos_buf.as_ptr() != pos_ptr
            || nrm_buf.as_ptr() != nrm_ptr
            || pos_buf.capacity() != pos_cap
            || nrm_buf.capacity() != nrm_cap
        {
            zero_alloc = false;
        }
    }
    samples.sort_by(f64::total_cmp);
    let p99_idx = ((iters * 99 + 99) / 100).saturating_sub(1).min(iters - 1);
    (samples[0], samples[iters / 2], samples[p99_idx], zero_alloc)
}

fn cmd_qa_pelvis(args: &[String]) -> Result<(), String> {
    let out_dir = PathBuf::from(
        flag_val(args, "--out")?.unwrap_or_else(|| "/tmp/genny-v5-qa-pelvis".into()),
    );
    let strict = args.iter().any(|a| a == "--strict");
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;

    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();

    // 1. Live closed-loop PelvisPhysiologyPlugin sweep (Rest -> Mid -> Peak -> PFContract).
    let mut phys = Physiology::new(Subject::default());
    phys.advance(10.0 * 60.0, &Activity::rest());
    let mut plugin = PelvisPhysiologyPlugin::new();
    let d_rest = phys
        .advance_with_plugins(30.0, &Activity::rest(), &mut [&mut plugin])
        .unwrap_or_default();
    plugin.set_stimulus(PelvisStimulus {
        arousal: 1.0,
        pelvic_floor_command: 0.15,
        thermal_delta_c: 0.4,
    });
    let d_mid = phys
        .advance_with_plugins(25.0, &Activity::rest(), &mut [&mut plugin])
        .unwrap_or_default();
    let d_peak = phys
        .advance_with_plugins(155.0, &Activity::rest(), &mut [&mut plugin])
        .unwrap_or_default();
    plugin.set_stimulus(PelvisStimulus {
        arousal: 1.0,
        pelvic_floor_command: 1.0,
        thermal_delta_c: 0.4,
    });
    let d_pf = phys
        .advance_with_plugins(12.0, &Activity::rest(), &mut [&mut plugin])
        .unwrap_or_default();

    println!(
        "=== genny-v5 qa-pelvis (strict={strict}) ===\n\
         Physiology Peak: HR={:.1} CVP={:.2} VE={:.1} Other={:.2}L/m eng={:.2} moist={:.2} cs={:.2} pf={:.2}",
        phys.blood.heart_bpm,
        phys.blood.cvp,
        phys.breath.ventilation,
        phys.blood.flow[Bed::Other],
        d_peak.engorgement,
        d_peak.moisture,
        d_peak.color_shift,
        d_pf.pelvic_floor_tone,
    );

    let burley = BurleyDiffusionProfile::from_chromophores(&BiophysicalChromophores::fitzpatrick(2));
    let poses = standard_pelvis_stress_poses();
    let drives = [
        ("Rest", d_rest),
        ("MidArousal", d_mid),
        ("PeakPlateau", d_peak),
        ("PFContract", d_pf),
    ];

    println!(
        "\n{:<8} {:<14} {:>7} {:>7} {:>4} {:>7} {:>5} {:>7} {:>8} {:>19}",
        "Sex", "Pose", "verts", "tris", "bnd", "non_man", "inv", "self_ix", "max_dih", "stretch [min..max]"
    );
    println!("{}", "-".repeat(96));

    let mut watertight_failed = false;
    let mut strict_failed = false;

    let tile = 300usize;
    let pad = 8usize;
    let mut multiangle_canvas = RgbCanvas::new(4 * tile + 5 * pad, 2 * tile + 3 * pad, [18, 20, 26]);
    let mut sweep_canvas = RgbCanvas::new(4 * tile + 5 * pad, 2 * tile + 3 * pad, [18, 20, 26]);

    let mut inspect_pose = HumanPose::default();
    inspect_pose.local_rot[HumanBone::ThighL as usize] = Quat::from_rotation_z(0.36);
    inspect_pose.local_rot[HumanBone::ThighR as usize] = Quat::from_rotation_z(-0.36);

    for (row, (label, arch, default_pitch, rigged_fname)) in [
        (
            "Female",
            Archetype::SlimAthleticFemale,
            -20.0f32,
            "qa_pelvis_rigged_female.png",
        ),
        (
            "Male",
            Archetype::MuscularMale,
            -10.0f32,
            "qa_pelvis_rigged_male.png",
        ),
    ]
    .iter()
    .enumerate()
    {
        // 4-stage physiology sweep sheet.
        let mut peak_human = None;
        for (col, (_dname, drv)) in drives.iter().enumerate() {
            let human = basis.build_archetype(cage, *arch, true, drv, &opts);
            let (p_pos, p_nrm) = human.posed(&inspect_pose);
            let cen = qa_find_pelvis_center(&p_pos, &human.rest_positions);
            let span = if row == 0 { 0.25 } else { 0.31 };
            render_qa_tile(
                &mut sweep_canvas,
                pad + col * (tile + pad),
                pad + row * (tile + pad),
                tile,
                &p_pos,
                &p_nrm,
                &human.colors,
                &human.skin_masks,
                &human.indices,
                None,
                &burley,
                cen,
                span,
                16.0,
                *default_pitch,
            );
            if col == 2 {
                peak_human = Some(human);
            }
        }
        let human = peak_human.expect("peak human must be built");
        let topo = human.topology_stats();

        // Multi-angle close-up sheet: Front, 3/4 Grazing, Inferior/Perineal, Lateral.
        let (insp_pos, insp_nrm) = human.posed(&inspect_pose);
        let insp_cen = qa_find_pelvis_center(&insp_pos, &human.rest_positions);
        let base_span = if row == 0 { 0.24 } else { 0.30 };
        let angles: [(f32, f32, f32); 4] = [
            (0.0, if row == 0 { -16.0 } else { -8.0 }, base_span),
            (34.0, if row == 0 { -18.0 } else { -10.0 }, base_span),
            (0.0, -62.0, base_span * 0.96),
            (82.0, -8.0, base_span * 1.05),
        ];
        for (col, &(yaw, pitch, span)) in angles.iter().enumerate() {
            render_qa_tile(
                &mut multiangle_canvas,
                pad + col * (tile + pad),
                pad + row * (tile + pad),
                tile,
                &insp_pos,
                &insp_nrm,
                &human.colors,
                &human.skin_masks,
                &human.indices,
                None,
                &burley,
                insp_cen,
                span,
                yaw,
                pitch,
            );
        }

        // Rest QA row.
        let rest_qa = evaluate_pelvis_qa(&human, None);
        if rest_qa.boundary_edges > 0 || rest_qa.non_manifold_edges > 0 {
            watertight_failed = true;
        }
        if rest_qa.inverted_triangles > 0
            || rest_qa.self_intersections > 0
            || rest_qa.max_dihedral_deg > 78.0
        {
            strict_failed = true;
        }
        println!(
            "{:<8} {:<14} {:>7} {:>7} {:>4} {:>7} {:>5} {:>7} {:>7.1}° [{:>6.3}..{:>6.3}]",
            label,
            "Rest",
            topo.vertices,
            topo.triangles,
            rest_qa.boundary_edges,
            rest_qa.non_manifold_edges,
            rest_qa.inverted_triangles,
            rest_qa.self_intersections,
            rest_qa.max_dihedral_deg,
            rest_qa.min_stretch,
            rest_qa.max_stretch,
        );

        // 6-pose stress QA + rigged/strain contact sheet.
        let roi = qa_pelvis_roi(&human);
        let solver = SurfaceStrainSolver::build(&human.rest_positions, &human.indices, &roi);
        let mut strain_samples = vec![StrainSample::default(); solver.roi_vertex_count()];
        let mut rigged_canvas = RgbCanvas::new(
            poses.len() * tile + (poses.len() + 1) * pad,
            2 * tile + 3 * pad,
            [18, 20, 26],
        );

        for (ci, (pname, pose)) in poses.iter().enumerate() {
            let qa = evaluate_pelvis_qa(&human, Some(pose));
            if qa.boundary_edges > 0 || qa.non_manifold_edges > 0 {
                watertight_failed = true;
            }
            if qa.inverted_triangles > 0 || qa.self_intersections > 0 || qa.max_dihedral_deg > 78.0
            {
                strict_failed = true;
            }
            println!(
                "{:<8} {:<14} {:>7} {:>7} {:>4} {:>7} {:>5} {:>7} {:>7.1}° [{:>6.3}..{:>6.3}]",
                label,
                pname,
                topo.vertices,
                topo.triangles,
                qa.boundary_edges,
                qa.non_manifold_edges,
                qa.inverted_triangles,
                qa.self_intersections,
                qa.max_dihedral_deg,
                qa.min_stretch,
                qa.max_stretch,
            );

            let (p_pos, p_nrm) = human.posed(pose);
            solver.solve_into(&p_pos, &mut strain_samples);
            let mut lookup = HashMap::with_capacity(roi.len());
            for (&vi, &smp) in roi.iter().zip(&strain_samples) {
                lookup.insert(vi as usize, smp);
            }
            let cen = qa_find_pelvis_center(&p_pos, &human.rest_positions);
            let (cyaw, cpitch) = if *pname == "DeepSquat" {
                (0.0, -48.0)
            } else {
                (18.0, *default_pitch)
            };
            let span = if row == 0 { 0.28 } else { 0.34 };
            let ox = pad + ci * (tile + pad);
            render_qa_tile(
                &mut rigged_canvas,
                ox,
                pad,
                tile,
                &p_pos,
                &p_nrm,
                &human.colors,
                &human.skin_masks,
                &human.indices,
                None,
                &burley,
                cen,
                span,
                cyaw,
                cpitch,
            );
            render_qa_tile(
                &mut rigged_canvas,
                ox,
                2 * pad + tile,
                tile,
                &p_pos,
                &p_nrm,
                &human.colors,
                &human.skin_masks,
                &human.indices,
                Some(&lookup),
                &burley,
                cen,
                span,
                cyaw,
                cpitch,
            );
        }

        // pose_into zero-alloc micro-benchmark (40 iters, DeepSquat stress pose).
        let squat_pose = &poses[3].1;
        let (p_min, p_p50, p_p99, zero_alloc) = bench_pose_into(&human, squat_pose, 40);
        println!(
            "  pose_into ({label}, 40 iters): min={p_min:.3}ms p50={p_p50:.3}ms p99={p_p99:.3}ms zero_alloc={zero_alloc}"
        );

        let rigged_path = out_dir.join(rigged_fname);
        write_rgb_png(
            &rigged_path,
            rigged_canvas.width,
            rigged_canvas.height,
            &rigged_canvas.pixels,
        )?;
        println!("  Wrote {}", rigged_path.display());
    }

    let multi_path = out_dir.join("qa_pelvis_multiangle.png");
    write_rgb_png(
        &multi_path,
        multiangle_canvas.width,
        multiangle_canvas.height,
        &multiangle_canvas.pixels,
    )?;
    let sweep_path = out_dir.join("qa_pelvis_physiology_sweep.png");
    write_rgb_png(
        &sweep_path,
        sweep_canvas.width,
        sweep_canvas.height,
        &sweep_canvas.pixels,
    )?;
    println!("Wrote {}", multi_path.display());
    println!("Wrote {}", sweep_path.display());

    if watertight_failed {
        eprintln!("QA-PELVIS GATE FAILED: non-watertight mesh detected (bnd > 0 || non_man > 0)");
        std::process::exit(1);
    }
    if strict && strict_failed {
        eprintln!(
            "QA-PELVIS STRICT GATE FAILED: at least one pose violated inv == 0 && self_ix == 0 && max_dih <= 78.0"
        );
        std::process::exit(1);
    }
    println!(
        "QA-PELVIS GATE: watertight=PASS | strict_thresholds={}",
        if strict_failed { "WARN" } else { "PASS" }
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

    let male_stencil = FastSubdStencil::builtin_male();
    let male_in_pos = vec![vec3(0.0, 1.0, 0.0); male_stencil.in_verts];
    let mut male_out_pos = Vec::with_capacity(male_stencil.out_verts);
    for _ in 0..warmup {
        male_stencil.apply_positions(black_box(&male_in_pos), &mut male_out_pos);
        black_box(&male_out_pos);
    }
    let mut subd_male_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        male_stencil.apply_positions(black_box(&male_in_pos), &mut male_out_pos);
        black_box(&male_out_pos);
        subd_male_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    subd_male_ms.sort_by(f64::total_cmp);

    let human = basis.build_archetype(
        cage,
        Archetype::SlimAthleticFemale,
        true,
        &PelvicTissueDrive::default(),
        &BuildOptions::default(),
    );
    let male_human = basis.build_archetype(
        cage,
        Archetype::MuscularMale,
        true,
        &PelvicTissueDrive::default(),
        &BuildOptions::default(),
    );
    let stress_poses = standard_pelvis_stress_poses();
    let squat_pose = &stress_poses[3].1;
    let (pose_f_min, pose_f_p50, pose_f_p99, pose_f_zero) =
        bench_pose_into(&human, squat_pose, iters);
    let (pose_m_min, pose_m_p50, pose_m_p99, pose_m_zero) =
        bench_pose_into(&male_human, squat_pose, iters);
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

    let mut build_male_ms = Vec::with_capacity(15);
    let _ = black_box(basis.build_archetype(cage, Archetype::MuscularMale, true, &b_drive, &b_opts));
    for _ in 0..15 {
        let t = Instant::now();
        let h = basis.build_archetype(cage, Archetype::MuscularMale, true, &b_drive, &b_opts);
        black_box(h.positions.len());
        build_male_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    build_male_ms.sort_by(f64::total_cmp);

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
        "{{\n  \"warmup\": {},\n  \"iters\": {},\n  \"m1_face_instinct_us\": {:.3},\n  \"m2_fast_subd_min_ms\": {:.3},\n  \"m2_fast_subd_p50_ms\": {:.3},\n  \"m2_fast_subd_p99_ms\": {:.3},\n  \"m2_fast_subd_male_min_ms\": {:.3},\n  \"m2_fast_subd_male_p50_ms\": {:.3},\n  \"m2_fast_subd_male_p99_ms\": {:.3},\n  \"m3_facial_rig_min_ms\": {:.3},\n  \"m3_facial_rig_p50_ms\": {:.3},\n  \"m3_facial_rig_p99_ms\": {:.3},\n  \"m3_facial_rig_zero_alloc_min_ms\": {:.3},\n  \"m3_facial_rig_zero_alloc_p50_ms\": {:.3},\n  \"m3_facial_rig_zero_alloc_p99_ms\": {:.3},\n  \"pose_into_female_min_ms\": {:.3},\n  \"pose_into_female_p50_ms\": {:.3},\n  \"pose_into_female_p99_ms\": {:.3},\n  \"pose_into_female_zero_alloc\": {},\n  \"pose_into_male_min_ms\": {:.3},\n  \"pose_into_male_p50_ms\": {:.3},\n  \"pose_into_male_p99_ms\": {:.3},\n  \"pose_into_male_zero_alloc\": {},\n  \"oral_pose_us\": {:.3},\n  \"strain_tensor_us\": {:.3},\n  \"strain_roi_tris\": {},\n  \"hair_pose_us\": {:.3},\n  \"hair_strands\": {},\n  \"kelvinlet_us\": {:.3},\n  \"glb_export_ms\": {:.3},\n  \"glb_bytes\": {},\n  \"build_human_female_p50_ms\": {:.3},\n  \"build_human_female_p99_ms\": {:.3},\n  \"build_human_male_p50_ms\": {:.3},\n  \"build_human_male_p99_ms\": {:.3}\n}}",
        warmup,
        iters,
        fi_us,
        subd_ms[0],
        subd_ms[iters / 2],
        subd_ms[p99_idx],
        subd_male_ms[0],
        subd_male_ms[iters / 2],
        subd_male_ms[p99_idx],
        face_ms[0],
        face_ms[iters / 2],
        face_ms[p99_idx],
        face_zero_ms[0],
        face_zero_ms[iters / 2],
        face_zero_ms[p99_idx],
        pose_f_min,
        pose_f_p50,
        pose_f_p99,
        pose_f_zero,
        pose_m_min,
        pose_m_p50,
        pose_m_p99,
        pose_m_zero,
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
        build_male_ms[build_male_ms.len() / 2],
        build_male_ms[build_male_ms.len() - 1],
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
        Some("qa-pelvis") => cmd_qa_pelvis(&args[1..]),
        Some("bench") => cmd_bench(),
        _ => {
            println!(
                "genny-v5 factory CLI\n\
                 USAGE:\n  \
                   genny-v5 build --archetype <name> [--girth F] [--length F] [--foreskin F] [--expression <name>] [--out <dir>]\n  \
                   genny-v5 export-glb --archetype <name> [--hair <style>] [--hair-color <color>] [--neutral-pelvis] --out <path.glb>\n  \
                   genny-v5 train-face-pack --out <path.fipack> [--fps F] [--dataset <file-or-dir> | --arkit-csv <file-or-dir>]\n  \
                   genny-v5 speak --text \"<phrase>\" [--duration F] [--fps F] --out <path.csv>\n  \
                   genny-v5 qa-pelvis --out <dir> [--strict]\n  \
                   genny-v5 bench"
            );
            Ok(())
        }
    }
}
