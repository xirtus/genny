// SPDX-License-Identifier: GPL-3.0-only

//! Factory CLI for `genny-v5`: fast zero-ICP character build, MatSynth PBR
//! texture bake, `/rig/biped/face` `FPACK02` Instinct trainer, and `--release`
//! micro-benchmarks (`M1` FaceInstinct + `M2` FastSubdStencil + `M3` FacialMuscleRig).

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use bevy_math::{Quat, Vec3, vec3};
use foreplay_motion::face_instinct::default_starter_curriculum;
use foreplay_motion::rig_instinct::{InstinctBus, RigClass};
use foreplay_motion::{
    FACE_CHANNEL_NAMES, FaceContext, FaceInstinct, FaceMicroLife, FaceMuscleState, InstinctPack,
    MicroExpressionKind, PackMetadata, SpeechVisemeDriver,
};
use foreplay_physiology::plugin::PelvicTissueDrive;
use foreplay_physiology::{Activity, Bed, Physiology, Subject};
use genny_pelvis::{PelvisPhysiologyPlugin, PelvisStimulus};
use genny_v5::anatomy_action::{AnatomyActionController, AnatomyBusChannels};
use genny_v5::anatomy_contracts::{
    AnatomyActionId, AnatomyActionInputs, AnatomyPhysicsConfig, AnatomyTelemetry,
    HydrostaticPressures,
};
use genny_v5::glb_export::compute_pelvic_morph_targets_for_human;
use genny_v5::hip_muscles::{HIP_MUSCLE_COUNT, HipMuscleCoupling, HipMuscleId, HipPelvisMuscleRig};
use genny_v5::pelvic_instinct::{
    PelvisTrainConfig, load_pelvis_instinct_from_fpack02, save_fpack02_file,
    train_pelvis_instinct_from_folder,
};
use genny_v5::pelvic_instinct_bridge::{PelvisBridgeFrame, PelvisInstinctBridge};
use genny_v5::pelvic_live::{LivingPelvisRig, PelvicLiveDriver};
use genny_v5::pelvic_shading::{
    CavityAoGraph, GlandularWetnessField, MatsynthPelvicAtlas, PelvicLightRig,
    PelvicMicroNormalParams, PelvicMicroZone, PelvicZonalMaterial, aces_filmic_tonemap_rgb,
    blend_collar_host_normals, classify_pelvic_micro_zone, compute_cavity_ao,
    grade_pelvic_chromophores, modulate_cavity_live_into, perturb_dorsal_vein_normal,
    shade_pelvic_barycentric_matsynth,
};
use genny_v5::pelvic_subsurface::PhysiCompartmentDrive;
use genny_v5::pelvis_qa::{
    PelvicFidelityReport, evaluate_pelvis_fidelity, evaluate_pelvis_qa_for_posed_cached,
    evaluate_pelvis_qa_with_muscles_cached, pelvic_roi_vertices,
};
use genny_v5::wiggy_xpbd::{SoftCollider, WiggyStepInput, WiggyXpbdSolver};
use genny_v5::{
    Archetype, BaseCage, BiophysicalChromophores, BuildOptions, BurleyDiffusionProfile,
    DEFAULT_IRIS_RGB, ExtraSubmesh, FaceAndScalpGroom, FacialMuscleRig, FastSubdStencil,
    GennyInstinctRouter, GennyV5Basis, GlbExportOptions, GrownHuman, HairColorPreset,
    HairStylePreset, HumanBone, HumanPose, LivingHuman, MatsynthSkinSpec, MatsynthSkinTextures,
    OralCavity, PelvicAnatomyKind, PelvicAnatomyParams, PosedFace, SkinChartRegion, SkinSwatch,
    StrainSample, SurfaceStrainSolver, apply_kelvinlets_into, cheek_compression_bulge,
    compute_smooth_normals, export_rigged_glb, measure_height, standard_pelvis_stress_poses,
    validate_glb_bytes,
};

fn shared_matsynth_pelvic_atlas() -> &'static MatsynthPelvicAtlas {
    static ATLAS: OnceLock<MatsynthPelvicAtlas> = OnceLock::new();
    ATLAS.get_or_init(MatsynthPelvicAtlas::default)
}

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
    let include_pelvis = match flag_val(args, "--pelvis")?.as_deref() {
        Some("off" | "false" | "0" | "neutral" | "mannequin") => false,
        Some("on" | "true" | "1") => true,
        Some(other) => return Err(format!("invalid --pelvis value `{other}` (expected on|off)")),
        None => !args.iter().any(|a| a == "--neutral-pelvis"),
    };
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
        let opts = if include_pelvis {
        BuildOptions {
            subd_levels: 1,
            pelvis_refine_levels: 1,
            anatomy_params: params,
        }
    } else {
        BuildOptions::mannequin_only()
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
    let include_pelvis = match flag_val(args, "--pelvis")?.as_deref() {
        Some("off" | "false" | "0" | "neutral" | "mannequin") => false,
        Some("on" | "true" | "1") => true,
        Some(other) => return Err(format!("invalid --pelvis value `{other}` (expected on|off)")),
        None => !args.iter().any(|a| a == "--neutral-pelvis"),
    };
    let force_micro_rig = args.iter().any(|a| a == "--pelvic-micro-rig");
    let no_micro_rig = args.iter().any(|a| a == "--no-pelvic-micro-rig");
    if force_micro_rig && no_micro_rig {
        return Err("cannot pass both --pelvic-micro-rig and --no-pelvic-micro-rig".into());
    }
    let enable_micro_rig = if no_micro_rig {
        false
    } else if force_micro_rig {
        true
    } else {
        include_pelvis && arch.default_pelvic_kind() != PelvicAnatomyKind::Neutral
    };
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
    glb_opts.include_pelvic_micro_rig = enable_micro_rig;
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
        if x < self.width && y < self.height {
            let idx = (y * self.width + x) * 3;
            self.pixels[idx] = rgb[0];
            self.pixels[idx + 1] = rgb[1];
            self.pixels[idx + 2] = rgb[2];
        }
    }

    #[inline]
    fn blend_px(&mut self, x: usize, y: usize, rgb: [u8; 3], alpha: f32) {
        if x < self.width && y < self.height {
            let a = alpha.clamp(0.0, 1.0);
            let inv = 1.0 - a;
            let idx = (y * self.width + x) * 3;
            self.pixels[idx] = (f32::from(self.pixels[idx]) * inv + f32::from(rgb[0]) * a).round() as u8;
            self.pixels[idx + 1] =
                (f32::from(self.pixels[idx + 1]) * inv + f32::from(rgb[1]) * a).round() as u8;
            self.pixels[idx + 2] =
                (f32::from(self.pixels[idx + 2]) * inv + f32::from(rgb[2]) * a).round() as u8;
        }
    }
}

/// Crisp 5x7 bitmap glyph bitmasks (5 bits per row, MSB = leftmost pixel).
fn hud_glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'b' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E],
        'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E],
        'd' => [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        'f' => [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08],
        'g' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'h' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x15, 0x11],
        'n' => [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'p' => [0x00, 0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10],
        'q' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E],
        't' => [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        'y' => [0x00, 0x11, 0x11, 0x0F, 0x01, 0x11, 0x0E],
        'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x06, 0x04, 0x08],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '°' => [0x06, 0x09, 0x06, 0x00, 0x00, 0x00, 0x00],
        '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        _ => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
    }
}

/// Draws a crisp 5x7 HUD label inside a dark translucent pill backdrop.
fn draw_hud_pill(
    canvas: &mut RgbCanvas,
    x: usize,
    y: usize,
    text: &str,
    scale: usize,
    fg_rgb: [u8; 3],
    border_rgb: [u8; 3],
) {
    let sc = scale.max(1);
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return;
    }
    let pad_x = 4 * sc;
    let pad_y = 3 * sc;
    let glyph_w = 5 * sc;
    let glyph_h = 7 * sc;
    let advance = 6 * sc;
    let text_w = chars.len() * advance - sc;
    let pill_w = text_w + 2 * pad_x;
    let pill_h = glyph_h + 2 * pad_y;

    for dy in 0..pill_h {
        for dx in 0..pill_w {
            let is_corner = (dx == 0 || dx + 1 == pill_w) && (dy == 0 || dy + 1 == pill_h);
            if is_corner {
                continue;
            }
            let is_border = dx == 0 || dx + 1 == pill_w || dy == 0 || dy + 1 == pill_h;
            if is_border {
                canvas.blend_px(x + dx, y + dy, border_rgb, 0.55);
            } else {
                canvas.blend_px(x + dx, y + dy, [10, 12, 18], 0.80);
            }
        }
    }

    let mut cx = x + pad_x;
    let cy = y + pad_y;
    for ch in chars {
        let mask = hud_glyph_5x7(ch);
        for (row, &bits) in mask.iter().enumerate() {
            for col in 0..5 {
                if (bits >> (4 - col)) & 1 != 0 {
                    for sy in 0..sc {
                        for sx in 0..sc {
                            canvas.set_px(cx + col * sc + sx, cy + row * sc + sy, fg_rgb);
                        }
                    }
                }
            }
        }
        let _ = glyph_w;
        cx += advance;
    }
}

/// Applies clean arm abduction away from the hips so hands never clip thighs
/// or photobomb pelvic close-up QA renders.
fn abduct_arms_clear(pose: &mut HumanPose) {
    pose.local_rot[HumanBone::UpperArmL as usize] = Quat::from_rotation_z(0.82);
    pose.local_rot[HumanBone::UpperArmR as usize] = Quat::from_rotation_z(-0.82);
    pose.local_rot[HumanBone::ForearmL as usize] = Quat::from_rotation_x(-0.22);
    pose.local_rot[HumanBone::ForearmR as usize] = Quat::from_rotation_x(-0.22);
}

fn make_pelvis_inspect_pose() -> HumanPose {
    let mut pose = HumanPose::default();
    pose.local_rot[HumanBone::ThighL as usize] = Quat::from_rotation_z(0.36);
    pose.local_rot[HumanBone::ThighR as usize] = Quat::from_rotation_z(-0.36);
    abduct_arms_clear(&mut pose);
    pose
}

/// Dedicated lateral inspection pose: near-side thigh (`ThighL`) extended
/// slightly backward (`+0.42 rad`) and far-side thigh (`ThighR`) flexed slightly
/// forward (`-0.28 rad`) so lateral pelvic profiles are 100% unobstructed.
fn make_pelvis_lateral_pose() -> HumanPose {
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

enum QaTileOverlay<'a> {
    None,
    Strain(&'a HashMap<usize, StrainSample>),
    MuscleHeat(&'a [f32], &'a [bool]),
}

struct QaShadingInputs {
    cavity_ao: Vec<f32>,
    blended_nrm: Vec<Vec3>,
    zones: Vec<PelvicMicroZone>,
    zonal_mats: Vec<PelvicZonalMaterial>,
    shaft_vein_mask: Vec<f32>,
    dartos_tone: f32,
    pf_tone: f32,
    scrotal_center: Vec3,
    anal_center: Vec3,
    shaft_origin: Vec3,
    shaft_axis: Vec3,
    dorsal_up: Vec3,
    dorsal_vein_relief: f32,
}

#[derive(Default)]
struct GlansClipStats {
    total_px: usize,
    flagged_px: usize,
    pre_aces_excess_px: usize,
    post_aces_hotspot_px: usize,
    clipped_252_px: usize,
}

fn estimate_posed_male_shaft_frame(
    human: &GrownHuman,
    pos: &[Vec3],
    crotch_y: f32,
    sc: f32,
) -> (Vec3, Vec3, Vec3) {
    let mut z_pubis_sum = 0.0f32;
    let mut z_pubis_cnt = 0usize;
    for &p in pos {
        if p.x.abs() < 0.028 * sc
            && p.y > crotch_y + 0.055 * sc
            && p.y < crotch_y + 0.095 * sc
            && p.z > 0.04 * sc
        {
            z_pubis_sum += p.z;
            z_pubis_cnt += 1;
        }
    }
    let z_pubis = if z_pubis_cnt > 0 {
        z_pubis_sum / z_pubis_cnt as f32
    } else {
        0.085 * sc
    };
    let mut tip = vec3(0.0, crotch_y + 0.01 * sc, z_pubis + 0.10 * sc);
    let mut best_z = f32::MIN;
    for (i, &p) in pos.iter().enumerate() {
        let is_mucosa = human
            .skin_masks
            .get(i)
            .is_some_and(|m| m.chart == SkinChartRegion::PelvicMucosa);
        if p.x.abs() < 0.036 * sc
            && p.y > crotch_y - 0.12 * sc
            && p.y < crotch_y + 0.14 * sc
            && (is_mucosa || p.z > z_pubis + 0.04 * sc)
            && p.z > best_z
        {
            best_z = p.z;
            tip = p;
        }
    }
    let mut root_sum = Vec3::ZERO;
    let mut root_cnt = 0usize;
    for &p in pos {
        if p.x.abs() < 0.026 * sc
            && p.z > z_pubis + 0.002 * sc
            && p.z < z_pubis + 0.028 * sc
            && p.y > crotch_y - 0.025 * sc
            && p.y < crotch_y + 0.055 * sc
        {
            root_sum += p;
            root_cnt += 1;
        }
    }
    let origin = if root_cnt > 0 {
        root_sum / root_cnt as f32
    } else {
        vec3(0.0, crotch_y + 0.012 * sc, z_pubis)
    };
    let axis = (tip - origin).normalize_or(Vec3::Z);
    let mut up = Vec3::X.cross(axis).normalize_or(Vec3::Y);
    if up.y < 0.0 {
        up = -up;
    }
    (origin, axis, up)
}

impl QaShadingInputs {
    #[allow(clippy::too_many_arguments)]
    fn build_cached(
        human: &GrownHuman,
        pos: &[Vec3],
        nrm: &[Vec3],
        kind: PelvicAnatomyKind,
        drive: &PelvicTissueDrive,
        fitzpatrick_type: u8,
        ao_graph: Option<&CavityAoGraph>,
        ao_roi: Option<&[u32]>,
        base_ao: Option<&[f32]>,
        dorsal_vein_override: Option<f32>,
    ) -> Self {
        let nv = human.rest_positions.len();
        let h_m = measure_height(&human.rest_positions).unwrap_or(1.72).max(1.2);
        let sc = h_m / 1.72;
        let hip_y = human.rest_heads[HumanBone::Pelvis as usize].y;
        let crotch_y = (hip_y - 0.095 * sc).clamp(0.42 * h_m, 0.52 * h_m);

        // Reuse cached CavityAoGraph CSR + live ROI update whenever topology matches (`G10`).
        let mut cavity_ao = if let Some(g) = ao_graph.filter(|g| g.vertex_count() == nv) {
            if let (Some(roi), Some(b_ao)) = (ao_roi, base_ao.filter(|b| b.len() == nv)) {
                let mut cav = b_ao.to_vec();
                modulate_cavity_live_into(g, roi, pos, nrm, &mut cav);
                cav
            } else {
                let mut cav = vec![0.0f32; nv];
                g.compute_all_into(pos, nrm, &mut cav);
                cav
            }
        } else {
            compute_cavity_ao(pos, nrm, &human.indices)
        };

        // Pre-grade all 8 anatomical micro-zones via 8-band Beer-Lambert Fitzpatrick chromophores.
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
        let mut zonal_mats = Vec::with_capacity(nv);
        let mut shaft_vein_mask = vec![0.0f32; nv];
        let mut collar_weights = vec![0.0f32; nv];
        let female_wet_field = if kind == PelvicAnatomyKind::Female {
            let comp = PhysiCompartmentDrive::from_pelvic_drive(
                drive,
                drive.pelvic_floor_tone,
                0.0,
            );
            let mut z_pub_sum = 0.0f32;
            let mut z_pub_cnt = 0usize;
            for rp in &human.rest_positions {
                if rp.x.abs() < 0.025 * sc && (rp.y - crotch_y).abs() < 0.030 * sc {
                    z_pub_sum += rp.z;
                    z_pub_cnt += 1;
                }
            }
            let z_ref = if z_pub_cnt > 0 {
                z_pub_sum / z_pub_cnt as f32
            } else {
                0.0
            };
            Some(
                GlandularWetnessField::for_female_pelvis(
                    vec3(0.0, crotch_y, z_ref),
                    vec3(0.0, -0.82, 0.57).normalize(),
                    vec3(0.0, 0.57, 0.82).normalize(),
                    sc,
                )
                .with_drives(
                    comp.bartholin_moisture_l,
                    comp.bartholin_moisture_r,
                    comp.skene_secretion,
                    drive.moisture.max(0.20),
                    comp.labia_minora_vasocongestion,
                ),
            )
        } else {
            None
        };
        let mut scro_sum = Vec3::ZERO;
        let mut scro_cnt = 0usize;
        let mut anal_sum = Vec3::ZERO;
        let mut anal_cnt = 0usize;
        let mut groin_nrm_sum = Vec3::ZERO;
        let mut groin_nrm_cnt = 0usize;

        for vi in 0..nv {
            let rp = human.rest_positions[vi];
            let p_cur = pos.get(vi).copied().unwrap_or(rp);
            let uv = human.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
            let mask = human.skin_masks.get(vi).copied().unwrap_or_default();
            let col = human.colors.get(vi).copied().unwrap_or([0.58, 0.39, 0.30]);
            let pelvis_dom = human
                .bones
                .get(vi)
                .zip(human.weights.get(vi))
                .is_some_and(|(b, w)| b[0] == HumanBone::Pelvis as u8 && w[0] > 0.55);
            let is_mucosa = mask.chart == SkinChartRegion::PelvicMucosa;
            let is_shaft_uv = kind == PelvicAnatomyKind::Male
                && pelvis_dom
                && uv[0] >= 0.51
                && (0.461..=0.5125).contains(&uv[1])
                && rp.x.abs() < 0.044 * sc
                && rp.z > 0.055 * sc
                && rp.y > crotch_y - 0.16 * sc;
            let is_scro_uv = kind == PelvicAnatomyKind::Male
                && pelvis_dom
                && !is_shaft_uv
                && !is_mucosa
                && uv[0] >= 0.51
                && uv[1] > 0.5245
                && uv[1] <= 0.566
                && rp.x.abs() < 0.044 * sc
                && rp.y < crotch_y - 0.008 * sc
                && rp.y > crotch_y - 0.14 * sc
                && rp.z > -0.015 * sc;
            let _ = p_cur;

            if kind == PelvicAnatomyKind::Male
                && pelvis_dom
                && !is_shaft_uv
                && !is_scro_uv
                && !is_mucosa
                && rp.x.abs() < 0.072 * sc
                && rp.y > crotch_y - 0.010 * sc
                && rp.y < crotch_y + 0.095 * sc
                && rp.z > 0.030 * sc
            {
                if let Some(&gn) = nrm.get(vi) {
                    groin_nrm_sum += gn;
                    groin_nrm_cnt += 1;
                }
            }

            let mut z = classify_pelvic_micro_zone(rp, &mask, kind, h_m, crotch_y);
            // Strictly scope Male shaft to smooth DrySkin (never ScrotalRugae corduroy stripes
            // when `rest_positions` is flaccid below `crotch_y`!) and scope ScrotalRugae strictly
            // to the extruded Pelvis-weighted scrotal sac UV patch.
            if kind == PelvicAnatomyKind::Male {
                if is_shaft_uv && !is_mucosa {
                    z = PelvicMicroZone::DrySkin;
                    shaft_vein_mask[vi] = 1.0;
                    // Smooth shaft root collar normal blend (`uv[1] in [0.461..0.478]`).
                    if uv[1] < 0.478 {
                        let t = ((0.478 - uv[1]) / (0.478 - 0.461)).clamp(0.0, 1.0);
                        collar_weights[vi] = 0.72 * t * t * (3.0 - 2.0 * t);
                    }
                } else if z == PelvicMicroZone::ScrotalRugae && !is_scro_uv {
                    z = PelvicMicroZone::DrySkin;
                } else if is_scro_uv {
                    z = PelvicMicroZone::ScrotalRugae;
                    // Gentle scrotal neck collar normal blend (`uv[1] in [0.5245..0.5315]`).
                    if uv[1] < 0.5315 {
                        let t = ((0.5315 - uv[1]) / (0.5315 - 0.5245)).clamp(0.0, 1.0);
                        collar_weights[vi] = 0.28 * t * t * (3.0 - 2.0 * t);
                    }
                }
            }
            // Gently suppress shallow outer skin dimples on DrySkin, MonsFollicle, and outer
            // LabiaMajora while preserving full rich Crease AO inside real sulci & cavities.
            if matches!(
                z,
                PelvicMicroZone::DrySkin | PelvicMicroZone::MonsFollicle | PelvicMicroZone::LabiaMajora
            ) {
                let raw_c = cavity_ao[vi];
                let lo = if z == PelvicMicroZone::LabiaMajora { 0.30 } else { 0.24 };
                let t = ((raw_c - lo) / (0.86 - lo)).clamp(0.0, 1.0);
                cavity_ao[vi] = raw_c * (t * t * (3.0 - 2.0 * t));
            }
            let mut zm = zonal_for(z);

            if z == PelvicMicroZone::ScrotalRugae {
                scro_sum += rp;
                scro_cnt += 1;
            } else if z == PelvicMicroZone::AnalRosette {
                anal_sum += rp;
                anal_cnt += 1;
            }

            // Smoothly combine Beer-Lambert zonal chromophore grading with per-vertex mesh gradients.
            zm.albedo_rgb = [
                (0.58 * col[0] + 0.42 * zm.albedo_rgb[0]).clamp(0.01, 0.98),
                (0.58 * col[1] + 0.42 * zm.albedo_rgb[1]).clamp(0.01, 0.98),
                (0.58 * col[2] + 0.42 * zm.albedo_rgb[2]).clamp(0.01, 0.98),
            ];
            zm.roughness = (0.55 * mask.roughness + 0.45 * zm.roughness).clamp(0.14, 0.90);
            zm.moisture = if z == PelvicMicroZone::DrySkin || z == PelvicMicroZone::MonsFollicle {
                (0.50 * mask.moisture + 0.50 * zm.moisture).clamp(0.0, 0.08)
            } else {
                (0.55 * mask.moisture + 0.45 * zm.moisture).clamp(0.0, 1.0)
            };
            zm.flush = (0.55 * mask.flush + 0.45 * zm.flush).clamp(0.0, 1.0);

            // WB4 Hart's line histological optical step & localized Bartholin's (4/8 o'clock)
            // + Skene's (5/7 o'clock) glandular wetness modulation on Female vulva/vestibule.
            if let Some(ref wf) = female_wet_field {
                if rp.x.abs() < 0.048 * sc
                    && (rp.y - crotch_y).abs() < 0.075 * sc
                    && rp.z > -0.095 * sc
                    && rp.z < 0.115 * sc
                {
                    let h = wf.evaluate_harts_line_optical(fitzpatrick_type, rp, drive);
                    if h.mucosa_blend > 0.02 {
                        let w_h = h.mucosa_blend.clamp(0.0, 1.0);
                        zm.roughness = (zm.roughness * (1.0 - 0.55 * w_h)
                            + h.material.roughness * (0.55 * w_h))
                            .clamp(0.11, 0.90);
                        zm.moisture = zm
                            .moisture
                            .max((h.total_wetness * 0.92).clamp(0.0, 0.96));
                        zm.flush = zm
                            .flush
                            .max((h.material.flush * 0.85).clamp(0.0, 1.0));
                        zm.albedo_rgb = [
                            (zm.albedo_rgb[0] * (1.0 - 0.30 * w_h)
                                + h.material.albedo_rgb[0] * (0.30 * w_h))
                                .clamp(0.01, 0.98),
                            (zm.albedo_rgb[1] * (1.0 - 0.30 * w_h)
                                + h.material.albedo_rgb[1] * (0.30 * w_h))
                                .clamp(0.01, 0.98),
                            (zm.albedo_rgb[2] * (1.0 - 0.30 * w_h)
                                + h.material.albedo_rgb[2] * (0.30 * w_h))
                                .clamp(0.01, 0.98),
                        ];
                    }
                }
            }

            zones.push(z);
            zonal_mats.push(zm);
        }

        // Smoothly transfer host groin/pubic normals onto shaft root & scrotal neck collars.
        let mut blended_nrm = nrm.to_vec();
        if kind == PelvicAnatomyKind::Male && groin_nrm_cnt > 0 {
            let host_groin_n = groin_nrm_sum.normalize_or(Vec3::Z);
            let host_normals: Vec<Vec3> = (0..nv)
                .map(|vi| {
                    let rp = human.rest_positions[vi];
                    let side_tilt = (rp.x / (0.045 * sc)).clamp(-0.65, 0.65);
                    (host_groin_n + Vec3::X * (0.28 * side_tilt)).normalize_or(host_groin_n)
                })
                .collect();
            blend_collar_host_normals(&mut blended_nrm, &host_normals, &collar_weights);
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
        let (shaft_origin, shaft_axis, dorsal_up, dorsal_vein_relief) =
            if kind == PelvicAnatomyKind::Male {
                let (o, ax, up) = estimate_posed_male_shaft_frame(human, pos, crotch_y, sc);
                let vr = dorsal_vein_override.unwrap_or_else(|| {
                    HydrostaticPressures::from_engorgement(
                        d_san.engorgement,
                        d_san.pelvic_floor_tone,
                        0.25,
                    )
                    .dorsal_vein_relief
                });
                (o, ax, up, vr.clamp(0.0, 1.0))
            } else {
                (Vec3::ZERO, Vec3::Z, Vec3::Y, 0.0)
            };

        Self {
            cavity_ao,
            blended_nrm,
            zones,
            zonal_mats,
            shaft_vein_mask,
            dartos_tone,
            pf_tone: d_san.pelvic_floor_tone,
            scrotal_center,
            anal_center,
            shaft_origin,
            shaft_axis,
            dorsal_up,
            dorsal_vein_relief,
        }
    }
}

fn qa_muscle_heat_color(heat: f32, is_furrow: bool) -> [f32; 3] {
    let h = heat.clamp(0.0, 1.0);
    if h < 0.04 {
        return [0.28, 0.30, 0.35];
    }
    if is_furrow {
        // Cool indigo/cyan highlight for the inguinal aponeurotic furrow.
        return [
            0.18 + 0.14 * h,
            0.44 + 0.44 * h,
            0.78 + 0.20 * h,
        ];
    }
    if h < 0.5 {
        let t = h * 2.0;
        [
            0.18 + 0.64 * t,
            0.48 + 0.30 * t,
            0.60 - 0.36 * t,
        ]
    } else {
        let t = (h - 0.5) * 2.0;
        [
            0.82 + 0.16 * t,
            0.78 - 0.54 * t,
            0.24 - 0.10 * t,
        ]
    }
}

fn build_muscle_heatmap(
    nv: usize,
    muscles: &HipPelvisMuscleRig,
    coupling: &HipMuscleCoupling,
) -> (Vec<f32>, Vec<bool>) {
    let mut heat = vec![0.0f32; nv];
    let mut is_furrow = vec![false; nv];
    for k in 0..muscles.vert_idx.len() {
        let vi = muscles.vert_idx[k] as usize;
        let mid = muscles.muscle_id[k] as usize;
        if vi >= nv || mid >= HIP_MUSCLE_COUNT {
            continue;
        }
        let act = coupling.activations[mid];
        let w = muscles.belly_weight[k].max(muscles.tendon_factor[k]);
        let val = (w * (0.28 + 0.72 * act)).clamp(0.0, 1.0);
        if val > heat[vi] {
            heat[vi] = val;
            is_furrow[vi] = mid == HipMuscleId::InguinalLigamentL as usize
                || mid == HipMuscleId::InguinalLigamentR as usize;
        }
    }
    (heat, is_furrow)
}

#[inline]
fn linear_to_srgb_u8(v: f32) -> u8 {
    let c = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

#[inline]
fn srgb_u8_to_linear(v: u8) -> f32 {
    let c = v as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[allow(clippy::too_many_arguments)]
fn render_qa_tile(
    canvas: &mut RgbCanvas,
    ox: usize,
    oy: usize,
    size: usize,
    pos: &[Vec3],
    rest_pos: &[Vec3],
    nrm: &[Vec3],
    shading: &QaShadingInputs,
    indices: &[u32],
    overlay: QaTileOverlay<'_>,
    burley: &BurleyDiffusionProfile,
    target: Vec3,
    span_m: f32,
    yaw_deg: f32,
    pitch_deg: f32,
    ssaa: usize,
    mut glans_clip_stats: Option<&mut GlansClipStats>,
) {
    let ssaa_f = ssaa.clamp(1, 2);
    let rsize = size * ssaa_f;
    let filter_width_m = span_m / (size as f32 * ssaa_f as f32);
    let eff_nrm: &[Vec3] = if shading.blended_nrm.len() == nrm.len() {
        &shading.blended_nrm
    } else {
        nrm
    };

    let (sy, cy) = yaw_deg.to_radians().sin_cos();
    let (sp, cp) = pitch_deg.to_radians().sin_cos();
    let cam_dir = vec3(sy * cp, sp, cy * cp).normalize();
    let fwd = -cam_dir;
    let right = fwd.cross(Vec3::Y).normalize_or(Vec3::X);
    let up = right.cross(fwd).normalize_or(Vec3::Y);
    let view_dir = -fwd;
    let lights = PelvicLightRig::studio_for_camera(right, up, view_dir);
    let scale = rsize as f32 / span_m;
    let half = rsize as f32 * 0.5;

    let proj: Vec<[f32; 3]> = pos
        .iter()
        .map(|&p| {
            let d = p - target;
            [half + d.dot(right) * scale, half - d.dot(up) * scale, d.dot(fwd)]
        })
        .collect();
    let px_count = rsize * rsize;
    let mut zbuf = vec![f32::INFINITY; px_count];
    let is_shaded = matches!(overlay, QaTileOverlay::None);
    let bg_lin = [
        srgb_u8_to_linear(18),
        srgb_u8_to_linear(20),
        srgb_u8_to_linear(26),
    ];
    let mut hdr_buf = if is_shaded {
        vec![bg_lin; px_count]
    } else {
        Vec::new()
    };
    let mut cov_buf = if is_shaded {
        vec![false; px_count]
    } else {
        Vec::new()
    };
    let mut glans_tag = if glans_clip_stats.is_some() {
        vec![false; px_count]
    } else {
        Vec::new()
    };

    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (p0, p1, p2) = (proj[i0], proj[i1], proj[i2]);
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        if area.abs() < 1e-6 {
            continue;
        }
        let inv = 1.0 / area;
        let x0 = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as usize;
        let x1 = p0[0].max(p1[0]).max(p2[0]).ceil().min((rsize - 1) as f32) as usize;
        let y0 = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as usize;
        let y1 = p0[1].max(p1[1]).max(p2[1]).ceil().min((rsize - 1) as f32) as usize;

        let geo_n = (pos[i1] - pos[i0]).cross(pos[i2] - pos[i0]);
        if geo_n.dot(view_dir) <= 0.0 {
            continue;
        }

        let (n0, n1, n2) = (eff_nrm[i0], eff_nrm[i1], eff_nrm[i2]);
        let (w0_pos, w1_pos, w2_pos) = (pos[i0], pos[i1], pos[i2]);
        let (r0, r1, r2) = (rest_pos[i0], rest_pos[i1], rest_pos[i2]);
        let overlay_color_of = |vi: usize| -> [f32; 3] {
            match overlay {
                QaTileOverlay::None => [0.0; 3],
                QaTileOverlay::Strain(smap) => {
                    smap.get(&vi).map_or([0.42, 0.44, 0.48], qa_strain_color)
                }
                QaTileOverlay::MuscleHeat(heat, furrow) => {
                    qa_muscle_heat_color(heat[vi], furrow[vi])
                }
            }
        };
        let (c0, c1, c2) = (
            overlay_color_of(i0),
            overlay_color_of(i1),
            overlay_color_of(i2),
        );
        let corner_cavs = [
            shading.cavity_ao[i0],
            shading.cavity_ao[i1],
            shading.cavity_ao[i2],
        ];
        let corner_zones = [shading.zones[i0], shading.zones[i1], shading.zones[i2]];
        let corner_mats = [
            shading.zonal_mats[i0],
            shading.zonal_mats[i1],
            shading.zonal_mats[i2],
        ];
        let corner_is_glans = [
            corner_zones[0] == PelvicMicroZone::GlansCorona,
            corner_zones[1] == PelvicMicroZone::GlansCorona,
            corner_zones[2] == PelvicMicroZone::GlansCorona,
        ];
        let corner_shaft_vein_mask = [
            shading.shaft_vein_mask[i0],
            shading.shaft_vein_mask[i1],
            shading.shaft_vein_mask[i2],
        ];
        let anatomy_center = if corner_zones.contains(&PelvicMicroZone::AnalRosette) {
            shading.anal_center
        } else if corner_zones.contains(&PelvicMicroZone::ScrotalRugae) {
            shading.scrotal_center
        } else {
            Vec3::ZERO
        };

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
                let idx = y * rsize + x;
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

                match overlay {
                    QaTileOverlay::Strain(_) | QaTileOverlay::MuscleHeat(_, _) => {
                        let base = [
                            c0[0] * w0 + c1[0] * w1 + c2[0] * w2,
                            c0[1] * w0 + c1[1] * w1 + c2[1] * w2,
                            c0[2] * w0 + c1[2] * w1 + c2[2] * w2,
                        ];
                        let ndl = n_oriented.dot(lights.key_dir).max(0.0);
                        let fill_ndl = n_oriented.dot(lights.fill_dir).max(0.0);
                        let cav = (corner_cavs[0] * w0 + corner_cavs[1] * w1 + corner_cavs[2] * w2)
                            .clamp(0.0, 0.96);
                        let ao = 1.0 - 0.35 * cav;
                        let lit = (0.28 + 0.58 * ndl + 0.18 * fill_ndl) * ao;
                        let to_u8 = |v: f32| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
                        canvas.set_px(
                            ox + x / ssaa_f,
                            oy + y / ssaa_f,
                            [to_u8(base[0] * lit), to_u8(base[1] * lit), to_u8(base[2] * lit)],
                        );
                    }
                    QaTileOverlay::None => {
                        let frag_rest = r0 * w0 + r1 * w1 + r2 * w2;
                        let vein_mask = corner_shaft_vein_mask[0] * w0
                            + corner_shaft_vein_mask[1] * w1
                            + corner_shaft_vein_mask[2] * w2;
                        let corner_norms = if !grazing_back
                            && shading.dorsal_vein_relief > 1e-4
                            && vein_mask > 0.05
                        {
                            let frag_pos = w0_pos * w0 + w1_pos * w1 + w2_pos * w2;
                            let nv = perturb_dorsal_vein_normal(
                                frag_pos,
                                n_oriented,
                                shading.shaft_origin,
                                shading.shaft_axis,
                                shading.dorsal_up,
                                shading.dorsal_vein_relief * vein_mask,
                            );
                            [nv, nv, nv]
                        } else if grazing_back {
                            [n_oriented, n_oriented, n_oriented]
                        } else {
                            [n0, n1, n2]
                        };
                        let mp = PelvicMicroNormalParams {
                            dartos_tone: shading.dartos_tone,
                            pf_tone: shading.pf_tone,
                            strength: if grazing_back { 0.0 } else { 1.0 },
                            anatomy_center,
                        };
                        // Nyquist band-limited barycentric PBR + Burley SSS + MatSynth triplanar skin/mucosa micro-detail.
                        let br = shade_pelvic_barycentric_matsynth(
                            &corner_mats,
                            &corner_norms,
                            &corner_cavs,
                            &corner_zones,
                            frag_rest,
                            view_dir,
                            [w0, w1, w2],
                            &mp,
                            &lights,
                            burley,
                            filter_width_m,
                            if grazing_back {
                                None
                            } else {
                                Some(shared_matsynth_pelvic_atlas())
                            },
                        );
                        let spec_scale = if grazing_back {
                            0.02
                        } else {
                            let t = ((raw_ndv - 0.04) / 0.18).clamp(0.0, 1.0);
                            t * t * (3.0 - 2.0 * t)
                        };
                        hdr_buf[idx] = [
                            br.diffuse_rgb[0]
                                + (br.spec_lobe1_rgb[0] + br.spec_lobe2_rgb[0]) * spec_scale,
                            br.diffuse_rgb[1]
                                + (br.spec_lobe1_rgb[1] + br.spec_lobe2_rgb[1]) * spec_scale,
                            br.diffuse_rgb[2]
                                + (br.spec_lobe1_rgb[2] + br.spec_lobe2_rgb[2]) * spec_scale,
                        ];
                        cov_buf[idx] = true;
                        if !glans_tag.is_empty() {
                            let gw = f32::from(corner_is_glans[0]) * w0
                                + f32::from(corner_is_glans[1]) * w1
                                + f32::from(corner_is_glans[2]) * w2;
                            glans_tag[idx] = gw >= 0.5;
                        }
                    }
                }
            }
        }
    }

    if is_shaded {
        let inv_n = 1.0 / ((ssaa_f * ssaa_f) as f32);
        for y in 0..size {
            for x in 0..size {
                let mut acc = [0.0f32; 3];
                let mut glans_hits = 0usize;
                let mut any_cov = false;
                for sy_i in 0..ssaa_f {
                    let ry = y * ssaa_f + sy_i;
                    for sx_i in 0..ssaa_f {
                        let rx = x * ssaa_f + sx_i;
                        let ridx = ry * rsize + rx;
                        let h = hdr_buf[ridx];
                        acc[0] += h[0];
                        acc[1] += h[1];
                        acc[2] += h[2];
                        any_cov |= cov_buf[ridx];
                        if !glans_tag.is_empty() && glans_tag[ridx] {
                            glans_hits += 1;
                        }
                    }
                }
                if !any_cov {
                    continue;
                }
                let hdr_avg = [acc[0] * inv_n, acc[1] * inv_n, acc[2] * inv_n];
                let mapped = aces_filmic_tonemap_rgb(hdr_avg);
                let px_rgb = [
                    linear_to_srgb_u8(mapped[0]),
                    linear_to_srgb_u8(mapped[1]),
                    linear_to_srgb_u8(mapped[2]),
                ];
                canvas.set_px(ox + x, oy + y, px_rgb);

                // Honest glans hotspot audit: check BOTH pre-ACES HDR specular excess AND
                // post-ACES bright-desaturated pixels (`max >= 235 && sat < 0.15`).
                if let Some(stats) = glans_clip_stats.as_deref_mut()
                    && glans_hits * 2 >= ssaa_f * ssaa_f
                {
                    stats.total_px += 1;
                    let h_max = hdr_avg[0].max(hdr_avg[1]).max(hdr_avg[2]);
                    let h_min = hdr_avg[0].min(hdr_avg[1]).min(hdr_avg[2]);
                    let h_sat = if h_max > 1e-5 {
                        (h_max - h_min) / h_max
                    } else {
                        0.0
                    };
                    let pre_excess = h_max > 1.25 && h_sat < 0.25;

                    let p_max = px_rgb[0].max(px_rgb[1]).max(px_rgb[2]);
                    let p_min = px_rgb[0].min(px_rgb[1]).min(px_rgb[2]);
                    let p_sat = if p_max > 0 {
                        (p_max - p_min) as f32 / p_max as f32
                    } else {
                        0.0
                    };
                    let post_hotspot = p_max >= 235 && p_sat < 0.15;
                    let clipped_252 = px_rgb[0] >= 252 && px_rgb[1] >= 252 && px_rgb[2] >= 252;
                    if pre_excess {
                        stats.pre_aces_excess_px += 1;
                    }
                    if post_hotspot {
                        stats.post_aces_hotspot_px += 1;
                    }
                    if clipped_252 {
                        stats.clipped_252_px += 1;
                    }
                    if pre_excess || post_hotspot || clipped_252 {
                        stats.flagged_px += 1;
                    }
                }
            }
        }
    }
}

fn build_pelvic_wiggy_solver(
    human: &GrownHuman,
    pos: &[Vec3],
    kind: PelvicAnatomyKind,
) -> (WiggyXpbdSolver, Vec<u32>, Vec<f32>) {
    let h_m = measure_height(&human.rest_positions).unwrap_or(1.72).max(1.2);
    let sc = h_m / 1.72;
    let hip_y = human.rest_heads[HumanBone::Pelvis as usize].y;
    let crotch_y = (hip_y - 0.095 * sc).clamp(0.42 * h_m, 0.52 * h_m);
    let (x_lim, y_lo, y_hi, z_lo) = match kind {
        PelvicAnatomyKind::Male => (0.068 * sc, crotch_y - 0.145 * sc, crotch_y + 0.090 * sc, -0.045 * sc),
        _ => (0.062 * sc, crotch_y - 0.048 * sc, crotch_y + 0.065 * sc, -0.055 * sc),
    };
    let mut roi = Vec::new();
    let mut pins = Vec::new();
    for (i, rp) in human.rest_positions.iter().enumerate() {
        let p_cur = pos.get(i).copied().unwrap_or(*rp);
        let pelvis_dom = human
            .bones
            .get(i)
            .zip(human.weights.get(i))
            .is_some_and(|(b, w)| b[0] == HumanBone::Pelvis as u8 && w[0] > 0.50);
        let in_box = match kind {
            PelvicAnatomyKind::Male => {
                let uv = human.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
                let is_mucosa = human
                    .skin_masks
                    .get(i)
                    .is_some_and(|m| m.chart == SkinChartRegion::PelvicMucosa);
                let is_shaft_uv = uv[0] >= 0.51
                    && (0.461..=0.5125).contains(&uv[1])
                    && rp.x.abs() < 0.044 * sc
                    && rp.z > 0.050 * sc;
                let is_scro_uv = !is_shaft_uv
                    && !is_mucosa
                    && uv[0] >= 0.51
                    && uv[1] > 0.5245
                    && uv[1] <= 0.566
                    && rp.x.abs() < 0.032 * sc
                    && rp.y < crotch_y - 0.008 * sc
                    && rp.z > 0.002 * sc;
                let is_root_collar = rp.x.abs() < 0.046 * sc
                    && rp.y > crotch_y - 0.025 * sc
                    && rp.y < crotch_y + 0.068 * sc
                    && rp.z > 0.035 * sc
                    && rp.z < 0.095 * sc;
                pelvis_dom && (is_shaft_uv || is_scro_uv || is_mucosa || is_root_collar)
            }
            _ => pelvis_dom && rp.x.abs() < x_lim && rp.y > y_lo && rp.y < y_hi && rp.z > z_lo,
        };
        if !in_box {
            continue;
        }
        let pin = if kind == PelvicAnatomyKind::Male {
            let uv = human.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
            let is_mucosa = human
                .skin_masks
                .get(i)
                .is_some_and(|m| m.chart == SkinChartRegion::PelvicMucosa);
            let is_shaft_uv = uv[0] >= 0.51 && (0.461..=0.5125).contains(&uv[1]) && rp.z > 0.050 * sc;
            let is_scro_uv = !is_shaft_uv
                && !is_mucosa
                && uv[0] >= 0.51
                && uv[1] > 0.5245
                && uv[1] <= 0.566
                && rp.x.abs() < 0.032 * sc
                && rp.y < crotch_y - 0.008 * sc
                && rp.z > 0.002 * sc;
            let _ = p_cur;
            if is_mucosa {
                // Distal glans & tip: freely swaying/compliant tissue.
                0.0
            } else if is_shaft_uv {
                // Root collar (`uv[1] <= 0.469`) anchored to pelvis; shaft belly & distal end free (`0.0..0.4`).
                if uv[1] < 0.469 {
                    1.0
                } else {
                    let t = ((uv[1] - 0.469) / (0.5125 - 0.469)).clamp(0.0, 1.0);
                    (0.40 * (1.0 - t)).clamp(0.0, 0.40)
                }
            } else if is_scro_uv {
                // Scrotal neck collar (`uv[1] <= 0.531`) anchored; hanging sac belly free (`0.0..0.35`).
                if uv[1] < 0.531 {
                    1.0
                } else {
                    let t = ((uv[1] - 0.531) / (0.566 - 0.531)).clamp(0.0, 1.0);
                    (0.35 * (1.0 - t)).clamp(0.0, 0.35)
                }
            } else {
                // Narrow pubic/perineal collar stays rigidly pinned to host pelvis.
                1.0
            }
        } else {
            let ex = (rp.x.abs() / x_lim).clamp(0.0, 1.0);
            let ey_lo = ((y_lo + 0.015 * sc - rp.y) / (0.015 * sc)).clamp(0.0, 1.0);
            let ey_hi = ((rp.y - (y_hi - 0.015 * sc)) / (0.015 * sc)).clamp(0.0, 1.0);
            let ez = ((z_lo + 0.015 * sc - rp.z) / (0.015 * sc)).clamp(0.0, 1.0);
            let edge = ex.max(ey_lo).max(ey_hi).max(ez);
            if edge > 0.85 {
                1.0
            } else {
                (edge * edge * 0.65).clamp(0.0, 0.90)
            }
        };
        roi.push(i as u32);
        pins.push(pin);
    }
    let tris: Vec<[u32; 3]> = human
        .indices
        .chunks_exact(3)
        .map(|t| [t[0], t[1], t[2]])
        .collect();
    let mut cfg = AnatomyPhysicsConfig::default();
    if kind == PelvicAnatomyKind::Male {
        // Hanging shaft + scrotum belly respond softly to sway/Kegel impulses while
        // preserving closed-volume invariance (`<= 1.0%`).
        cfg.mass_kg = 2.4;
        cfg.bone_restore_strength = 0.14;
        cfg.damping = 0.35;
        cfg.stretchiness = 0.85;
        cfg.bendiness = 0.98;
        cfg.pressure = 0.85;
    }
    let solver = WiggyXpbdSolver::from_pelvic_roi(pos, &tris, &roi, &pins, cfg);
    (solver, roi, pins)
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

struct LivePelvisBench {
    drive_min_us: f64,
    drive_p50_us: f64,
    drive_p95_us: f64,
    drive_zero_alloc: bool,
    unified_min_ms: f64,
    unified_p50_ms: f64,
    unified_p95_ms: f64,
    unified_zero_alloc: bool,
}

fn bench_pelvic_live_and_unified(
    human: &mut GrownHuman,
    driver: &PelvicLiveDriver,
    drive: &PelvicTissueDrive,
    pose: &HumanPose,
    iters: usize,
) -> LivePelvisBench {
    let n = iters.max(1);
    let p95_idx = ((n * 95 + 99) / 100).saturating_sub(1).min(n - 1);

    // 1. Warmup & benchmark zero-alloc PelvicLiveDriver::apply_pelvic_drive_into.
    for _ in 0..8 {
        driver.apply_pelvic_drive_into(
            black_box(drive),
            None,
            &mut human.positions,
            &mut human.colors,
            &mut human.skin_masks,
        );
        black_box(human.positions.first());
    }
    let p_ptr = human.positions.as_ptr();
    let c_ptr = human.colors.as_ptr();
    let m_ptr = human.skin_masks.as_ptr();
    let p_cap = human.positions.capacity();
    let c_cap = human.colors.capacity();
    let m_cap = human.skin_masks.capacity();

    let mut drive_us = Vec::with_capacity(n);
    let mut drive_zero_alloc = true;
    for _ in 0..n {
        let t = Instant::now();
        driver.apply_pelvic_drive_into(
            black_box(drive),
            None,
            &mut human.positions,
            &mut human.colors,
            &mut human.skin_masks,
        );
        black_box(human.positions.first());
        black_box(human.skin_masks.first());
        drive_us.push(t.elapsed().as_secs_f64() * 1e6);
        if human.positions.as_ptr() != p_ptr
            || human.colors.as_ptr() != c_ptr
            || human.skin_masks.as_ptr() != m_ptr
            || human.positions.capacity() != p_cap
            || human.colors.capacity() != c_cap
            || human.skin_masks.capacity() != m_cap
        {
            drive_zero_alloc = false;
        }
    }
    drive_us.sort_by(f64::total_cmp);

    // 2. Warmup & benchmark unified zero-alloc pelvis frame (apply_pelvic_drive_into + pose_into).
    let mut pos_buf = Vec::with_capacity(human.positions.len());
    let mut nrm_buf = Vec::with_capacity(human.normals.len());
    for _ in 0..5 {
        driver.apply_pelvic_drive_into(
            black_box(drive),
            None,
            &mut human.positions,
            &mut human.colors,
            &mut human.skin_masks,
        );
        human.pose_into(black_box(pose), &mut pos_buf, &mut nrm_buf);
        black_box(pos_buf.first());
    }
    let out_p_ptr = pos_buf.as_ptr();
    let out_n_ptr = nrm_buf.as_ptr();
    let out_p_cap = pos_buf.capacity();
    let out_n_cap = nrm_buf.capacity();

    let mut unified_ms = Vec::with_capacity(n);
    let mut unified_zero_alloc = true;
    for _ in 0..n {
        let t = Instant::now();
        driver.apply_pelvic_drive_into(
            black_box(drive),
            None,
            &mut human.positions,
            &mut human.colors,
            &mut human.skin_masks,
        );
        human.pose_into(black_box(pose), &mut pos_buf, &mut nrm_buf);
        black_box(pos_buf.first());
        black_box(nrm_buf.first());
        unified_ms.push(t.elapsed().as_secs_f64() * 1e3);
        if human.positions.as_ptr() != p_ptr
            || human.colors.as_ptr() != c_ptr
            || human.skin_masks.as_ptr() != m_ptr
            || pos_buf.as_ptr() != out_p_ptr
            || nrm_buf.as_ptr() != out_n_ptr
            || pos_buf.capacity() != out_p_cap
            || nrm_buf.capacity() != out_n_cap
        {
            unified_zero_alloc = false;
        }
    }
    unified_ms.sort_by(f64::total_cmp);

    LivePelvisBench {
        drive_min_us: drive_us[0],
        drive_p50_us: drive_us[n / 2],
        drive_p95_us: drive_us[p95_idx],
        drive_zero_alloc,
        unified_min_ms: unified_ms[0],
        unified_p50_ms: unified_ms[n / 2],
        unified_p95_ms: unified_ms[p95_idx],
        unified_zero_alloc,
    }
}

fn format_fidelity_json(f: &PelvicFidelityReport) -> String {
    let d = &f.defects;
    format!(
        "{{\n        \"crease_ao_contrast\": {:.4},\n        \"sulcus_ao_p98\": {:.4},\n        \"ridge_ao_p25\": {:.4},\n        \"shaft_glans_length_mm\": {:.2},\n        \"corona_overhang_ratio\": {:.3},\n        \"scrotal_width_mm\": {:.2},\n        \"scrotal_lr_asymmetry_mm\": {:.2},\n        \"cremaster_lift_mm\": {:.2},\n        \"majora_relief_mm\": {:.2},\n        \"introitus_recess_depth_mm\": {:.2},\n        \"pf_lift_displacement_mm\": {:.2},\n        \"thigh_abduction_labial_spread\": {:.4},\n        \"gluteus_maximus_bulge_mm\": {:.2},\n        \"rectus_femoris_bulge_mm\": {:.2},\n        \"inguinal_furrow_mm\": {:.2},\n        \"adductor_cord_mm\": {:.2},\n        \"hip_muscle_p50_us\": {:.3},\n        \"defects\": {{\n          \"male_base_flare_ratio\": {:.3},\n          \"male_scrotum_neck_ratio\": {:.3},\n          \"male_fundus_inversion_mm\": {:.3},\n          \"male_glans_clipped_white_pct\": {:.3},\n          \"female_majora_teardrop_bow_mm\": {:.3},\n          \"female_anal_spoke_amp_mm\": {:.4},\n          \"worst_min_stretch\": {:.4},\n          \"worst_max_stretch\": {:.4},\n          \"male_live_parity_err_mm\": {:.3}\n        }},\n        \"strict_fidelity_pass\": {}\n      }}",
        f.crease_ao_contrast,
        f.sulcus_ao_p98,
        f.ridge_ao_p25,
        f.shaft_glans_length_mm,
        f.corona_overhang_ratio,
        f.scrotal_width_mm,
        f.scrotal_lr_asymmetry_mm,
        f.cremaster_lift_mm,
        f.majora_relief_mm,
        f.introitus_recess_depth_mm,
        f.pf_lift_displacement_mm,
        f.thigh_abduction_labial_spread,
        f.gluteus_maximus_bulge_mm,
        f.rectus_femoris_bulge_mm,
        f.inguinal_furrow_mm,
        f.adductor_cord_mm,
        f.hip_muscle_p50_us,
        d.male_base_flare_ratio,
        d.male_scrotum_neck_ratio,
        d.male_fundus_inversion_mm,
        d.male_glans_clipped_white_pct,
        d.female_majora_teardrop_bow_mm,
        d.female_anal_spoke_amp_mm,
        d.worst_min_stretch,
        d.worst_max_stretch,
        d.male_live_parity_err_mm,
        f.passes_strict_fidelity_gate(),
    )
}

fn measure_pose_inguinal_furrow_mm(
    muscles: &HipPelvisMuscleRig,
    pre_pos: &[Vec3],
    post_pos: &[Vec3],
    posed_nrm: &[Vec3],
) -> f32 {
    let mut max_mm = 0.0f32;
    for k in 0..muscles.vert_idx.len() {
        let mid = muscles.muscle_id[k];
        if mid == HipMuscleId::InguinalLigamentL as u8
            || mid == HipMuscleId::InguinalLigamentR as u8
        {
            let vi = muscles.vert_idx[k] as usize;
            if vi < pre_pos.len() && vi < post_pos.len() && vi < posed_nrm.len() {
                let d_mm = -(post_pos[vi] - pre_pos[vi]).dot(posed_nrm[vi]) * 1000.0;
                if d_mm.is_finite() {
                    max_mm = max_mm.max(d_mm);
                }
            }
        }
    }
    max_mm
}

fn cmd_qa_pelvis(args: &[String]) -> Result<(), String> {
    let out_dir = PathBuf::from(
        flag_val(args, "--out")?.unwrap_or_else(|| "/tmp/genny-v5-qa-pelvis".into()),
    );
    let strict = args.iter().any(|a| a == "--strict");
    let show_fidelity = args.iter().any(|a| a == "--fidelity");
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
        "=== genny-v5 qa-pelvis (fidelity={show_fidelity} strict={strict}) ===\n\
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
    let mut fidelity_strict_failed = false;

    let tile = 300usize;
    let pad = 8usize;
    let mut multiangle_canvas = RgbCanvas::new(4 * tile + 5 * pad, 2 * tile + 3 * pad, [18, 20, 26]);
    let mut sweep_canvas = RgbCanvas::new(4 * tile + 5 * pad, 2 * tile + 3 * pad, [18, 20, 26]);
    let mut controls_canvas = RgbCanvas::new(4 * tile + 5 * pad, 2 * tile + 3 * pad, [18, 20, 26]);
    let mut instinct_canvas = RgbCanvas::new(4 * tile + 5 * pad, 2 * tile + 3 * pad, [18, 20, 26]);
    let mut muscles_canvas = RgbCanvas::new(
        poses.len() * tile + (poses.len() + 1) * pad,
        4 * tile + 5 * pad,
        [18, 20, 26],
    );

    // Train & round-trip a real `/rig/biped/anatomy` `FPACK02` Instinct brain once (zero
    // dummy sibling buses) for live `PelvisInstinctBridge` playback captures on
    // `qa_pelvis_instinct_sheet.png`.
    let trained_bundle = train_pelvis_instinct_from_folder(
        None,
        &PelvisTrainConfig::default(),
        "genny-v5-pelvis-instinct",
        "Genny v5 Cleanroom",
    )?;
    let trained_pelvis = trained_bundle.trained_pelvis;
    let trained_pack = trained_bundle.pack;
    let trained_pack_bytes = trained_pack.to_bytes();
    let (_loaded_pack, loaded_instinct) = load_pelvis_instinct_from_fpack02(&trained_pack_bytes)
        .map_err(|e| format!("FPACK02 /rig/biped/anatomy round-trip failed: {e:?}"))?;
    let shared_instinct_bus = InstinctBus::new(vec![loaded_instinct]);
    let mut instinct_bridge_p50_us = 0.0f64;
    let mut instinct_worst_inv = 0usize;
    let mut instinct_worst_self_ix = 0usize;
    let mut instinct_worst_max_stretch = 0.0f32;
    let mut instinct_qa_failed = false;

    let inspect_pose = make_pelvis_inspect_pose();
    let lateral_pose = make_pelvis_lateral_pose();

    let mut max_wiggy_active_p50_us = 0.0f64;
    let mut json_archetypes: Vec<String> = Vec::with_capacity(2);
    let mut fidelity_reports: Vec<(&'static str, PelvicFidelityReport)> = Vec::with_capacity(2);

    for (row, (label, short_tag, arch, default_pitch, rigged_fname)) in [
        (
            "Female",
            "F",
            Archetype::SlimAthleticFemale,
            -20.0f32,
            "qa_pelvis_rigged_female.png",
        ),
        (
            "Male",
            "M",
            Archetype::MuscularMale,
            -10.0f32,
            "qa_pelvis_rigged_male.png",
        ),
    ]
    .iter()
    .enumerate()
    {
        let kind = arch.default_pelvic_kind();

        // 4-stage physiology sweep: drive & verify zero-alloc LivingPelvisRig (PelvicLiveDriver + PelvicMicroRig) parity alongside build_archetype.
        let (mut live_human, mut live_rig) =
            LivingPelvisRig::for_archetype(cage, basis, *arch, &opts);
        let (_, live_driver) = PelvicLiveDriver::for_archetype(cage, basis, *arch, &opts);
        let n_cc = match kind {
            PelvicAnatomyKind::Male => FastSubdStencil::builtin_male().out_verts,
            _ => FastSubdStencil::builtin().out_verts,
        };
        let mut live_peak_max_disp = 0.0f32;
        let mut build_peak_max_disp = 0.0f32;
        let mut peak_parity_max_err = 0.0f32;
        let mut rest_human = None;
        let mut peak_human = None;
        let mut pf_human = None;
        let mut hip_muscles_opt: Option<HipPelvisMuscleRig> = None;
        let mut sweep_ao_graph: Option<CavityAoGraph> = None;
        let mut sweep_base_ao: Vec<f32> = Vec::new();
        let mut sweep_ao_roi: Vec<u32> = Vec::new();

        for (col, (dname, drv)) in drives.iter().enumerate() {
            live_driver.apply_pelvic_drive_into(
                drv,
                None,
                &mut live_human.positions,
                &mut live_human.colors,
                &mut live_human.skin_masks,
            );
            let stage_human = basis.build_archetype(cage, *arch, true, drv, &opts);
            let stage_muscles = hip_muscles_opt
                .get_or_insert_with(|| HipPelvisMuscleRig::build(&stage_human, 1.0));
            if col == 2 {
                let cc_lim = n_cc
                    .min(live_human.positions.len())
                    .min(stage_human.positions.len());
                live_peak_max_disp = live_human.positions[..cc_lim]
                    .iter()
                    .zip(&live_human.rest_positions[..cc_lim])
                    .map(|(p, r)| p.distance(*r))
                    .fold(0.0f32, f32::max);
                build_peak_max_disp = stage_human.positions[..cc_lim]
                    .iter()
                    .zip(&live_human.rest_positions[..cc_lim])
                    .map(|(p, r)| p.distance(*r))
                    .fold(0.0f32, f32::max);
                peak_parity_max_err = live_human.positions[..cc_lim]
                    .iter()
                    .zip(&stage_human.positions[..cc_lim])
                    .map(|(a, b)| a.distance(*b))
                    .fold(0.0f32, f32::max);
            }
            let (mut p_pos, mut p_nrm) = stage_human.posed(&inspect_pose);
            let _ = stage_muscles.apply_hip_muscles_into(
                &inspect_pose,
                &stage_human.rest_heads,
                &stage_human.parents,
                drv.pelvic_floor_tone,
                &mut p_pos,
                &p_nrm,
            );
            p_nrm = compute_smooth_normals(&p_pos, &stage_human.indices);
            let sv_nv = stage_human.rest_positions.len();
            if sweep_ao_graph.as_ref().is_none_or(|g| g.vertex_count() != sv_nv) {
                let g = CavityAoGraph::build(sv_nv, &stage_human.indices);
                sweep_base_ao.resize(sv_nv, 0.0);
                g.compute_all_into(&stage_human.positions, &stage_human.normals, &mut sweep_base_ao);
                sweep_ao_roi = pelvic_roi_vertices(&stage_human);
                sweep_ao_graph = Some(g);
            }
            let stage_shading = QaShadingInputs::build_cached(
                &stage_human,
                &p_pos,
                &p_nrm,
                kind,
                drv,
                2,
                sweep_ao_graph.as_ref(),
                Some(&sweep_ao_roi),
                Some(&sweep_base_ao),
                None,
            );
            let cen = qa_find_pelvis_center(&p_pos, &stage_human.rest_positions)
                + if row == 1 && col >= 2 {
                    vec3(0.0, 0.055, 0.025)
                } else {
                    Vec3::ZERO
                };
            let span = if row == 0 {
                0.25
            } else if col >= 2 {
                0.39
            } else {
                0.32
            };
            let ox = pad + col * (tile + pad);
            let oy = pad + row * (tile + pad);
            render_qa_tile(
                &mut sweep_canvas,
                ox,
                oy,
                tile,
                &p_pos,
                &stage_human.rest_positions,
                &p_nrm,
                &stage_shading,
                &stage_human.indices,
                QaTileOverlay::None,
                &burley,
                cen,
                span,
                16.0,
                *default_pitch,
                2,
                None,
            );
            draw_hud_pill(
                &mut sweep_canvas,
                ox + 6,
                oy + 6,
                &format!("{short_tag}: {dname}"),
                1,
                [242, 245, 250],
                [130, 150, 180],
            );
            draw_hud_pill(
                &mut sweep_canvas,
                ox + 6,
                oy + tile - 19,
                &format!(
                    "eng={:.2} m={:.2} pf={:.2}",
                    drv.engorgement, drv.moisture, drv.pelvic_floor_tone
                ),
                1,
                [190, 224, 255],
                [90, 115, 145],
            );
            if col == 0 {
                rest_human = Some(stage_human);
            } else if col == 2 {
                peak_human = Some(stage_human);
            } else if col == 3 {
                pf_human = Some(stage_human);
            }
        }

        let rest_h = rest_human.expect("rest human must be built");
        let human = peak_human.expect("peak human must be built");
        let pf_h = pf_human.expect("pf human must be built");
        let hip_muscles = hip_muscles_opt.unwrap_or_else(|| HipPelvisMuscleRig::build(&rest_h, 1.0));
        let mut fidelity = evaluate_pelvis_fidelity(kind, &rest_h, &human, &pf_h);
        if kind == PelvicAnatomyKind::Male {
            fidelity.defects.male_live_parity_err_mm = peak_parity_max_err * 1000.0;
        }

        // Build CavityAoGraph ONCE per sex for `peak_human` and reuse across all angles & poses (`G10`).
        let peak_nv = human.rest_positions.len();
        let peak_ao_graph = if sweep_ao_graph.as_ref().is_some_and(|g| g.vertex_count() == peak_nv) {
            sweep_ao_graph.take().expect("graph checked")
        } else {
            CavityAoGraph::build(peak_nv, &human.indices)
        };
        let mut peak_base_ao = vec![0.0f32; peak_nv];
        peak_ao_graph.compute_all_into(&human.positions, &human.normals, &mut peak_base_ao);
        let roi = pelvic_roi_vertices(&human);

        let topo = human.topology_stats();
        let live_topo = live_human.topology_stats();
        if !live_topo.is_watertight() {
            watertight_failed = true;
        }

        // Multi-angle close-up sheet: Front, 3/4 Grazing, Inferior, Lateral (unobstructed!)
        // with live HipPelvisMuscleRig + PelvicMicroRig + Dual-Lobe GGX / ACES / Barycentric shading.
        let (mut insp_pos, mut insp_nrm) = human.posed(&inspect_pose);
        let insp_coup = hip_muscles.apply_hip_muscles_into(
            &inspect_pose,
            &human.rest_heads,
            &human.parents,
            d_peak.pelvic_floor_tone,
            &mut insp_pos,
            &insp_nrm,
        );
        let mut live_scratch = human.clone();
        let mut act_ctrl = AnatomyActionController::new();
        let peak_act_in = AnatomyActionInputs {
            action: AnatomyActionId::ArousalRamp,
            intensity: 1.0,
            engorgement_target: d_peak.engorgement,
            ..AnatomyActionInputs::default()
        };
        let mut peak_act_out = act_ctrl.step(&peak_act_in, 1.0 / 60.0);
        for _ in 0..90 {
            peak_act_out = act_ctrl.step(&peak_act_in, 1.0 / 60.0);
        }
        let peak_bus = AnatomyBusChannels::from_outputs(&peak_act_out);
        let live_micro_tel = live_rig.step_action_and_apply_into(
            1.0 / 60.0,
            &peak_act_out,
            &inspect_pose,
            &d_peak,
            Some(&peak_bus),
            Some(&insp_coup),
            0.0,
            &mut live_scratch,
            &mut insp_pos,
            &mut insp_nrm,
        );
        insp_nrm = compute_smooth_normals(&insp_pos, &human.indices);
        let insp_shading = QaShadingInputs::build_cached(
            &human,
            &insp_pos,
            &insp_nrm,
            kind,
            &d_peak,
            2,
            Some(&peak_ao_graph),
            Some(&roi),
            Some(&peak_base_ao),
            Some(peak_act_out.pressures.dorsal_vein_relief),
        );
        let insp_cen = qa_find_pelvis_center(&insp_pos, &human.rest_positions);

        let (mut lat_pos, mut lat_nrm) = human.posed(&lateral_pose);
        let lat_coup = hip_muscles.apply_hip_muscles_into(
            &lateral_pose,
            &human.rest_heads,
            &human.parents,
            d_peak.pelvic_floor_tone,
            &mut lat_pos,
            &lat_nrm,
        );
        let _ = live_rig.step_action_and_apply_into(
            1.0 / 60.0,
            &peak_act_out,
            &lateral_pose,
            &d_peak,
            Some(&peak_bus),
            Some(&lat_coup),
            0.0,
            &mut live_scratch,
            &mut lat_pos,
            &mut lat_nrm,
        );
        lat_nrm = compute_smooth_normals(&lat_pos, &human.indices);
        let lat_shading = QaShadingInputs::build_cached(
            &human,
            &lat_pos,
            &lat_nrm,
            kind,
            &d_peak,
            2,
            Some(&peak_ao_graph),
            Some(&roi),
            Some(&peak_base_ao),
            Some(peak_act_out.pressures.dorsal_vein_relief),
        );
        let lat_cen = qa_find_pelvis_center(&lat_pos, &human.rest_positions);

        let base_span = if row == 0 { 0.24 } else { 0.42 };
        let angles: [(&str, f32, f32, f32, bool, Vec3); 4] = [
            (
                "Front",
                0.0,
                if row == 0 { -16.0 } else { -8.0 },
                base_span,
                false,
                if row == 0 { Vec3::ZERO } else { vec3(0.0, 0.055, 0.035) },
            ),
            (
                "3/4 Grazing",
                34.0,
                if row == 0 { -18.0 } else { -10.0 },
                base_span * if row == 0 { 1.0 } else { 1.06 },
                false,
                if row == 0 { Vec3::ZERO } else { vec3(0.0, 0.055, 0.045) },
            ),
            (
                "Inferior",
                0.0,
                -62.0,
                base_span * if row == 0 { 0.96 } else { 1.12 },
                false,
                if row == 0 { Vec3::ZERO } else { vec3(0.0, 0.035, 0.050) },
            ),
            (
                "Lateral",
                if row == 0 { 64.0 } else { 66.0 },
                if row == 0 { -14.0 } else { -6.0 },
                base_span * if row == 0 { 1.12 } else { 1.06 },
                true,
                if row == 0 { Vec3::ZERO } else { vec3(0.0, 0.045, 0.050) },
            ),
        ];
        let mut glans_clip_stats = GlansClipStats::default();
        for (col, &(aname, yaw, pitch, span, use_lateral_pose, cen_off)) in angles.iter().enumerate()
        {
            let ox = pad + col * (tile + pad);
            let oy = pad + row * (tile + pad);
            let (r_pos, r_nrm, r_shd, r_cen) = if use_lateral_pose {
                (&lat_pos, &lat_nrm, &lat_shading, lat_cen + cen_off)
            } else {
                (&insp_pos, &insp_nrm, &insp_shading, insp_cen + cen_off)
            };
            render_qa_tile(
                &mut multiangle_canvas,
                ox,
                oy,
                tile,
                r_pos,
                &human.rest_positions,
                r_nrm,
                r_shd,
                &human.indices,
                QaTileOverlay::None,
                &burley,
                r_cen,
                span,
                yaw,
                pitch,
                2,
                if kind == PelvicAnatomyKind::Male {
                    Some(&mut glans_clip_stats)
                } else {
                    None
                },
            );
            draw_hud_pill(
                &mut multiangle_canvas,
                ox + 6,
                oy + 6,
                &format!("{short_tag}: {aname}"),
                1,
                [242, 245, 250],
                [130, 150, 180],
            );
        }
        if kind == PelvicAnatomyKind::Male && glans_clip_stats.total_px > 0 {
            fidelity.defects.male_glans_clipped_white_pct =
                (glans_clip_stats.flagged_px as f32 * 100.0) / (glans_clip_stats.total_px as f32);
            println!(
                "  Glans hotspot audit: total_px={} flagged={} ({:.3}%) [pre_aces_excess={} post_aces_235_desat={} clip_252={}]",
                glans_clip_stats.total_px,
                glans_clip_stats.flagged_px,
                fidelity.defects.male_glans_clipped_white_pct,
                glans_clip_stats.pre_aces_excess_px,
                glans_clip_stats.post_aces_hotspot_px,
                glans_clip_stats.clipped_252_px,
            );
        }

        // 6th Proof Sheet (`qa_pelvis_aaa_controls_sheet.png`): live AnatomyActionController +
        // LivingPelvisRig (PelvicMicroRig) + WiggyXpbdSolver (`G5`).
        let mut ctrl_wiggy_active_disp_mm = 0.0f32;
        let mut ctrl_wiggy_vol_err_pct = 0.0f32;
        let mut ctrl_wiggy_active_p50_us = 0.0f64;
        let (mut wiggy_solver, wiggy_roi, _wiggy_pins) =
            build_pelvic_wiggy_solver(&human, &human.positions, kind);
        let mut wiggy_targets = vec![Vec3::ZERO; wiggy_roi.len()];
        let mut wiggy_out = vec![Vec3::ZERO; wiggy_roi.len()];
        for (k, &vi) in wiggy_roi.iter().enumerate() {
            wiggy_targets[k] = human.positions[vi as usize];
        }
        let idle_tel = wiggy_solver.step_into(
            WiggyStepInput::new(1.0 / 120.0, &wiggy_targets),
            &mut wiggy_out,
        );
        let ctrl_wiggy_idle_bypassed = idle_tel.xpbd_idle_bypassed;

        let ctrl_specs: [(&str, AnatomyActionId, f32, f32, Vec3, f32, f32, bool); 4] =
            if kind == PelvicAnatomyKind::Male {
                [
                    ("Rest Plump", AnatomyActionId::AutonomicRest, 0.4, 0.0, Vec3::ZERO, 0.0, 0.0, false),
                    ("MidArousal", AnatomyActionId::ArousalRamp, 0.85, 0.42, Vec3::ZERO, 0.0, 0.0, false),
                    ("Peak+Vein", AnatomyActionId::ArousalRamp, 1.0, 1.0, Vec3::ZERO, 0.0, 0.0, false),
                    ("Kegel+Sway", AnatomyActionId::PelvicFloorPulse, 1.0, 0.85, vec3(2.8, 1.4, -0.8), 0.0, 0.35, true),
                ]
            } else {
                [
                    ("AutoRest", AnatomyActionId::AutonomicRest, 0.5, 0.0, Vec3::ZERO, 0.0, 0.0, false),
                    ("ArousalRamp", AnatomyActionId::ArousalRamp, 1.0, 0.85, Vec3::ZERO, 0.0, 0.0, false),
                    ("PF Pulse", AnatomyActionId::PelvicFloorPulse, 1.0, 0.35, Vec3::ZERO, 0.0, 0.0, false),
                    ("Abd+Wiggy", AnatomyActionId::AbductionStretch, 1.0, 0.55, vec3(1.6, 0.0, 0.6), 0.85, 0.25, true),
                ]
            };

        for (col, &(clabel, action, intensity, eng_t, accel, squeeze, restore, use_wiggy)) in
            ctrl_specs.iter().enumerate()
        {
            let mut c_ctrl = AnatomyActionController::new();
            let c_in = AnatomyActionInputs {
                action,
                intensity,
                engorgement_target: eng_t,
                pelvis_accel_mps2: accel,
                thigh_abduction_rad: if matches!(action, AnatomyActionId::AbductionStretch) {
                    0.72
                } else {
                    0.0
                },
                thigh_squeeze: squeeze,
                bone_restore_strength: if restore > 0.0 { restore } else { 0.35 },
                ..AnatomyActionInputs::default()
            };
            let steps = match action {
                AnatomyActionId::AutonomicRest => 12,
                AnatomyActionId::ArousalRamp if eng_t < 0.7 => 45,
                AnatomyActionId::ArousalRamp => 140,
                _ => 65,
            };
            let mut c_out = c_ctrl.step(&c_in, 1.0 / 60.0);
            for _ in 1..steps {
                c_out = c_ctrl.step(&c_in, 1.0 / 60.0);
            }
            let c_eng = ((c_out.pressures.p_cavernosa_kpa - c_out.pressures.pulse_delta_kpa - 1.35)
                / 12.8)
                .clamp(0.0, 1.0);
            let c_drv = PelvicTissueDrive {
                engorgement: c_eng,
                perfusion: c_eng.max(c_out.pressures.tunica_tension),
                moisture: c_out.moisture,
                color_shift: c_eng,
                pelvic_floor_tone: c_out.bulbospongiosus.max(c_out.levator_ani),
                ..PelvicTissueDrive::default()
            }
            .sanitized();
            let c_bus = AnatomyBusChannels::from_outputs(&c_out);
            let mut c_pose = inspect_pose.clone();
            if matches!(action, AnatomyActionId::AbductionStretch) {
                c_pose.local_rot[HumanBone::ThighL as usize] = Quat::from_rotation_z(0.62);
                c_pose.local_rot[HumanBone::ThighR as usize] = Quat::from_rotation_z(-0.62);
            }
            let mut c_human = rest_h.clone();
            let (_, mut c_rig) = LivingPelvisRig::for_archetype(cage, basis, *arch, &opts);
            // Apply live rest-pose morph ONCE before skinning so posed silhouette matches
            // current pressure; `LivingPelvisRig::step_action_and_apply_into` runs ONCE below.
            let c_bus_targets = c_bus.to_bus_targets();
            live_driver.apply_pelvic_drive_into(
                &c_drv,
                Some(&c_bus_targets),
                &mut c_human.positions,
                &mut c_human.colors,
                &mut c_human.skin_masks,
            );
            let (mut cp_pos, mut cp_nrm) = c_human.posed(&c_pose);
            let c_coup = hip_muscles.apply_hip_muscles_into(
                &c_pose,
                &c_human.rest_heads,
                &c_human.parents,
                c_drv.pelvic_floor_tone,
                &mut cp_pos,
                &cp_nrm,
            );
            let _ = c_rig.step_action_and_apply_into(
                1.0 / 60.0,
                &c_out,
                &c_pose,
                &c_drv,
                Some(&c_bus),
                Some(&c_coup),
                0.0,
                &mut c_human,
                &mut cp_pos,
                &mut cp_nrm,
            );
            let mut tile_sub_hud = format!(
                "P={:.2}kPa v={:.2} pf={:.2}",
                c_out.pressures.p_cavernosa_kpa,
                c_out.pressures.dorsal_vein_relief,
                c_drv.pelvic_floor_tone
            );
            if use_wiggy && !wiggy_roi.is_empty() {
                let (mut ws, w_roi, w_pins) = build_pelvic_wiggy_solver(&c_human, &cp_pos, kind);
                let mut wt = vec![Vec3::ZERO; w_roi.len()];
                let mut wo = vec![Vec3::ZERO; w_roi.len()];
                let mut free_sum = Vec3::ZERO;
                let mut free_cnt = 0usize;
                for (k, &vi) in w_roi.iter().enumerate() {
                    let p = cp_pos[vi as usize];
                    wt[k] = p;
                    if w_pins[k] < 0.5 {
                        free_sum += p;
                        free_cnt += 1;
                    }
                }
                let center_roi = if free_cnt > 0 {
                    free_sum / free_cnt as f32
                } else if !wt.is_empty() {
                    wt.iter().copied().sum::<Vec3>() / wt.len() as f32
                } else {
                    qa_find_pelvis_center(&cp_pos, &c_human.rest_positions)
                };
                ws.trigger_ripple(center_roi, 0.0045, 0.045);
                let colliders = [SoftCollider::Sphere {
                    center: center_roi + vec3(0.036, 0.0, 0.012),
                    radius: 0.022,
                }];
                let mut w_tel = AnatomyTelemetry::default();
                let mut w_step_us = Vec::with_capacity(28);
                let bend_scale = if kind == PelvicAnatomyKind::Male {
                    1.0
                } else {
                    c_out.pressures.bending_stiffness_ratio()
                };
                for step_i in 0..32 {
                    let mut w_in = WiggyStepInput::new(1.0 / 120.0, &wt);
                    w_in.external_accel = accel;
                    if kind == PelvicAnatomyKind::Male && step_i == 0 {
                        // Phasic Kegel/sway velocity impulse driving hanging shaft + scrotum motion.
                        w_in.external_impulse = vec3(0.32, 0.16, -0.08);
                    }
                    w_in.colliders = if squeeze > 0.0 { &colliders } else { &[] };
                    w_in.bending_stiffness_scale = bend_scale;
                    let t_w = Instant::now();
                    w_tel = ws.step_into(w_in, &mut wo);
                    let dt_us = t_w.elapsed().as_secs_f64() * 1e6;
                    if step_i >= 4 {
                        w_step_us.push(dt_us);
                    }
                }
                w_step_us.sort_by(f64::total_cmp);
                if !w_step_us.is_empty() {
                    ctrl_wiggy_active_p50_us = w_step_us[w_step_us.len() / 2];
                }
                ws.apply_to_host_into(&mut cp_pos);
                ctrl_wiggy_active_disp_mm = w_tel.xpbd_max_disp_mm;
                ctrl_wiggy_vol_err_pct = w_tel.volume_error_pct;
                tile_sub_hud = format!(
                    "P={:.1}kPa xpbd={:.1}mm",
                    c_out.pressures.p_cavernosa_kpa, w_tel.xpbd_max_disp_mm
                );
            }
            cp_nrm = compute_smooth_normals(&cp_pos, &c_human.indices);
            let c_shd = QaShadingInputs::build_cached(
                &c_human,
                &cp_pos,
                &cp_nrm,
                kind,
                &c_drv,
                2,
                if c_human.rest_positions.len() == peak_nv {
                    Some(&peak_ao_graph)
                } else {
                    None
                },
                if c_human.rest_positions.len() == peak_nv {
                    Some(&roi)
                } else {
                    None
                },
                if c_human.rest_positions.len() == peak_nv {
                    Some(&peak_base_ao)
                } else {
                    None
                },
                Some(c_out.pressures.dorsal_vein_relief),
            );
            let c_cen = qa_find_pelvis_center(&cp_pos, &c_human.rest_positions)
                + if row == 1 && col >= 2 {
                    vec3(0.0, 0.065, 0.040)
                } else if row == 1 && col == 1 {
                    vec3(0.0, 0.025, 0.020)
                } else {
                    Vec3::ZERO
                };
            let c_span = if row == 0 {
                0.25
            } else if col >= 2 {
                0.44
            } else {
                0.34
            };
            let ox = pad + col * (tile + pad);
            let oy = pad + row * (tile + pad);
            render_qa_tile(
                &mut controls_canvas,
                ox,
                oy,
                tile,
                &cp_pos,
                &c_human.rest_positions,
                &cp_nrm,
                &c_shd,
                &c_human.indices,
                QaTileOverlay::None,
                &burley,
                c_cen,
                c_span,
                if row == 1 && col == 2 { 28.0 } else { 18.0 },
                *default_pitch,
                2,
                None,
            );
            draw_hud_pill(
                &mut controls_canvas,
                ox + 6,
                oy + 6,
                &format!("{short_tag}: {clabel}"),
                1,
                [242, 245, 250],
                [130, 150, 180],
            );
            draw_hud_pill(
                &mut controls_canvas,
                ox + 6,
                oy + tile - 19,
                &tile_sub_hud,
                1,
                [175, 235, 210],
                [85, 165, 130],
            );
        }

        // 7th Proof Sheet (`qa_pelvis_instinct_sheet.png`): REAL trained & FPACK02-round-tripped
        // `/rig/biped/anatomy` RigInstinct driving `PelvisInstinctBridge::step_checked` ->
        // `LivingPelvisRig` (`PelvicMicroRig` + `PelvicLiveDriver` + `HipMuscleCoupling` + `WiggyXpbdSolver`)
        // across 4 coupled states, strictly QA-gated (`G1` + `G6`)!
        let mut i_router = GennyInstinctRouter::new(LivingHuman::new(
            foreplay_skin::Physique::default(),
            foreplay_skin::Surroundings::mild(),
        ))
        .with_bus(shared_instinct_bus.clone());
        i_router.set_anatomy_enabled(true);
        let i_hash = Some(trained_pelvis.metrics.schema_hash);
        let instinct_scenes: [(&str, &str, f32, f32, f32, f32, bool); 4] = [
            ("Instinct Walk", "Walk", 0.15, 0.15, 78.0, 0.0, false),
            ("Instinct Squat+PF", "DeepSquat", 0.35, 0.85, 96.0, 0.2, false),
            ("Instinct Abd+Peak", "WideAbduction", 0.88, 0.25, 112.0, 0.35, false),
            ("Instinct Recoil+XPBD", "Run", 0.72, 0.65, 128.0, 0.6, true),
        ];
        let mut inst_strain_buf = vec![StrainSample::default(); roi.len()];
        for (col, (ilabel, pose_name, eng_t, pf_t, bpm, contact, use_xpbd)) in
            instinct_scenes.iter().enumerate()
        {
            let mut i_human = rest_h.clone();
            let (_, mut i_rig) = LivingPelvisRig::for_archetype(cage, basis, *arch, &opts);
            let mut i_bridge = PelvisInstinctBridge::for_human(&i_human);
            let i_pose = poses
                .iter()
                .find(|(n, _)| *n == *pose_name)
                .map(|(_, p)| p.clone())
                .unwrap_or_else(|| inspect_pose.clone());
            let i_drv = PelvicTissueDrive {
                engorgement: *eng_t,
                perfusion: *eng_t,
                moisture: (*eng_t * 0.85).clamp(0.0, 1.0),
                color_shift: *eng_t,
                pelvic_floor_tone: *pf_t,
                ..PelvicTissueDrive::default()
            }
            .sanitized();
            // Compute live `HipMuscleCoupling` for this pose; when `use_xpbd` is active,
            // build `WiggyXpbdSolver` right after step 0 settles `i_human` to the MLP's
            // exact hemodynamic equilibrium so XPBD rest lengths & volume match 1:1.
            i_rig.driver.apply_to_human(&i_drv, None, &mut i_human);
            let (mut pre_pos, pre_nrm) = i_human.posed(&i_pose);
            let i_coup = hip_muscles.apply_hip_muscles_into(
                &i_pose,
                &i_human.rest_heads,
                &i_human.parents,
                i_drv.pelvic_floor_tone,
                &mut pre_pos,
                &pre_nrm,
            );
            let mut i_wiggy_opt: Option<WiggyXpbdSolver> = None;
            let mut last_out = None;
            for step_i in 0..4usize {
                let frame = PelvisBridgeFrame {
                    dt_s: 1.0 / 60.0,
                    gait_phase: (step_i as f32) * 0.75 + (col as f32) * 0.5,
                    breath_phase: (step_i as f32) * 0.4,
                    heart_bpm: *bpm,
                    drive: i_drv,
                    thermal_delta: 0.1,
                    contact_cue: *contact,
                    foreskin_retract: 0.0,
                    hip_coupling: Some(&i_coup),
                };
                let out = i_bridge
                    .step_checked(
                        &i_router,
                        &RigClass::BipedAnatomy,
                        i_hash,
                        &i_pose,
                        &frame,
                        &mut i_rig,
                        &mut i_human,
                        i_wiggy_opt.as_mut(),
                    )
                    .map_err(|e| format!("PelvisInstinctBridge step_checked failed: {e:?}"))?;
                if *use_xpbd && step_i == 0 {
                    let (ws, _, _) =
                        build_pelvic_wiggy_solver(&i_human, i_bridge.posed_positions(), kind);
                    i_wiggy_opt = Some(ws);
                }
                last_out = Some(out);
            }
            let out = last_out.expect("4 bridge steps executed");
            let mut ip_pos = i_bridge.posed_positions().to_vec();
            let ip_nrm_pre = compute_smooth_normals(&ip_pos, &i_human.indices);
            let _ = hip_muscles.apply_hip_muscles_into(
                &i_pose,
                &i_human.rest_heads,
                &i_human.parents,
                out.channels.levator_ani,
                &mut ip_pos,
                &ip_nrm_pre,
            );
            let ip_nrm = compute_smooth_normals(&ip_pos, &i_human.indices);

            // Strict `G1` QA verification on EVERY rendered `qa_pelvis_instinct_sheet` tile!
            // Compare posed geometry against the morphed rest-pose `i_human.positions` for this
            // hemodynamic state (matching `retarget_s2.rs`), so erect elevation isn't misread as
            // inversion against the flaccid eng=0 baseline.
            let mut qa_ref_human = i_human.clone();
            qa_ref_human.rest_positions = i_human.positions.clone();
            let tile_strain_solver =
                SurfaceStrainSolver::build(&qa_ref_human.rest_positions, &qa_ref_human.indices, &roi);
            let i_qa = evaluate_pelvis_qa_for_posed_cached(
                &qa_ref_human,
                &ip_pos,
                Some(&i_pose),
                &roi,
                &tile_strain_solver,
                &mut inst_strain_buf,
            );
            instinct_worst_inv = instinct_worst_inv.max(i_qa.inverted_triangles);
            instinct_worst_self_ix = instinct_worst_self_ix.max(i_qa.self_intersections);
            instinct_worst_max_stretch = instinct_worst_max_stretch.max(i_qa.max_stretch);
            if i_qa.inverted_triangles > 0 || i_qa.self_intersections > 0 || i_qa.max_stretch > 3.85
            {
                instinct_qa_failed = true;
                strict_failed = true;
            }

            let i_shd = QaShadingInputs::build_cached(
                &i_human,
                &ip_pos,
                &ip_nrm,
                kind,
                &i_drv,
                2,
                if i_human.rest_positions.len() == peak_nv {
                    Some(&peak_ao_graph)
                } else {
                    None
                },
                if i_human.rest_positions.len() == peak_nv {
                    Some(&roi)
                } else {
                    None
                },
                if i_human.rest_positions.len() == peak_nv {
                    Some(&peak_base_ao)
                } else {
                    None
                },
                Some(out.action_outputs.pressures.dorsal_vein_relief),
            );
            let i_cen = qa_find_pelvis_center(&ip_pos, &i_human.rest_positions)
                + if row == 1 && col >= 2 {
                    vec3(0.0, 0.045, 0.030)
                } else {
                    Vec3::ZERO
                };
            let i_span = if row == 0 {
                if col == 1 { 0.34 } else { 0.27 }
            } else if col >= 2 {
                0.38
            } else if col == 1 {
                0.36
            } else {
                0.32
            };
            let ox = pad + col * (tile + pad);
            let oy = pad + row * (tile + pad);
            render_qa_tile(
                &mut instinct_canvas,
                ox,
                oy,
                tile,
                &ip_pos,
                &i_human.rest_positions,
                &ip_nrm,
                &i_shd,
                &i_human.indices,
                QaTileOverlay::None,
                &burley,
                i_cen,
                i_span,
                if col == 1 { 0.0 } else { 12.0 },
                if col == 1 { -55.0 } else { *default_pitch },
                2,
                None,
            );
            draw_hud_pill(
                &mut instinct_canvas,
                ox + 6,
                oy + 6,
                &format!("{short_tag}: {ilabel}"),
                1,
                [242, 245, 250],
                [130, 150, 180],
            );
            draw_hud_pill(
                &mut instinct_canvas,
                ox + 6,
                oy + tile - 19,
                &format!(
                    "P={:.1}kPa pf={:.2} inv={} ix={}",
                    out.action_outputs.pressures.p_cavernosa_kpa,
                    out.channels.levator_ani,
                    i_qa.inverted_triangles,
                    i_qa.self_intersections,
                ),
                1,
                [195, 225, 255],
                [100, 145, 210],
            );
        }

        // Honest `G6` release benchmark: 32 warmup + 100 `black_box` frames of
        // `PelvisInstinctBridge::step_live_into` on the real loaded 126-dim `FPACK02` bus!
        {
            let mut b_human = rest_h.clone();
            let (_, mut b_rig) = LivingPelvisRig::for_archetype(cage, basis, *arch, &opts);
            let mut b_bridge = PelvisInstinctBridge::for_human(&b_human);
            let (mut b_pos, mut b_nrm) = b_human.posed(&inspect_pose);
            let b_frame = PelvisBridgeFrame {
                dt_s: 1.0 / 60.0,
                gait_phase: 0.4,
                breath_phase: 0.2,
                heart_bpm: 92.0,
                drive: d_peak,
                thermal_delta: 0.0,
                contact_cue: 0.2,
                foreskin_retract: 0.5,
                hip_coupling: None,
            };
            for _ in 0..32usize {
                let _ = black_box(b_bridge.step_live_into(
                    &i_router,
                    &RigClass::BipedAnatomy,
                    i_hash,
                    &inspect_pose,
                    &b_frame,
                    &mut b_rig,
                    &mut b_human,
                    &mut b_pos,
                    &mut b_nrm,
                    None,
                ));
            }
            let mut b_times: Vec<f64> = Vec::with_capacity(100);
            for iter in 0..100usize {
                let mut f_it = b_frame;
                f_it.gait_phase = (iter as f32) * 0.1;
                let t0 = Instant::now();
                let res = black_box(b_bridge.step_live_into(
                    &i_router,
                    &RigClass::BipedAnatomy,
                    i_hash,
                    black_box(&inspect_pose),
                    black_box(&f_it),
                    &mut b_rig,
                    &mut b_human,
                    &mut b_pos,
                    &mut b_nrm,
                    None,
                ));
                let us = t0.elapsed().as_secs_f64() * 1e6;
                assert!(res.is_ok(), "real FPACK02 step_live_into benchmark failed");
                b_times.push(us);
            }
            b_times.sort_by(f64::total_cmp);
            instinct_bridge_p50_us = instinct_bridge_p50_us.max(b_times[b_times.len() / 2]);
        }

        let mut pose_json_rows: Vec<String> = Vec::with_capacity(poses.len() + 1);
        let solver = SurfaceStrainSolver::build(&human.rest_positions, &human.indices, &roi);
        let mut strain_samples = vec![StrainSample::default(); solver.roi_vertex_count()];
        let mut worst_min_stretch = f32::INFINITY;
        let mut worst_max_stretch = 0.0f32;

        // Rest QA row (with HipPelvisMuscleRig active + cached SurfaceStrainSolver).
        let (rest_qa, _) = evaluate_pelvis_qa_with_muscles_cached(
            &human,
            None,
            Some(&hip_muscles),
            0.25,
            &roi,
            &solver,
            &mut strain_samples,
        );
        worst_min_stretch = worst_min_stretch.min(rest_qa.min_stretch);
        worst_max_stretch = worst_max_stretch.max(rest_qa.max_stretch);
        let rest_strict_ok = rest_qa.passes_strict_gate(78.0, 0.25, 1.60);
        if rest_qa.boundary_edges > 0 || rest_qa.non_manifold_edges > 0 {
            watertight_failed = true;
        }
        if !rest_strict_ok {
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
        pose_json_rows.push(format!(
            "        {{\"pose\":\"Rest\",\"roi_vertices\":{},\"roi_triangles\":{},\"boundary_edges\":{},\"non_manifold_edges\":{},\"inverted_triangles\":{},\"self_intersections\":{},\"max_dihedral_deg\":{:.3},\"min_stretch\":{:.4},\"max_stretch\":{:.4},\"min_signed_normal_dot\":{:.4},\"strict_pass\":{}}}",
            rest_qa.roi_vertices,
            rest_qa.roi_triangles,
            rest_qa.boundary_edges,
            rest_qa.non_manifold_edges,
            rest_qa.inverted_triangles,
            rest_qa.self_intersections,
            rest_qa.max_dihedral_deg,
            rest_qa.min_stretch,
            rest_qa.max_stretch,
            rest_qa.min_signed_normal_dot,
            rest_strict_ok,
        ));

        // 6-pose stress QA + rigged/strain contact sheet + M3/M4 muscles contact sheet.
        let mut rigged_canvas = RgbCanvas::new(
            poses.len() * tile + (poses.len() + 1) * pad,
            2 * tile + 3 * pad,
            [18, 20, 26],
        );

        for (ci, (pname, pose)) in poses.iter().enumerate() {
            let pose_pf_tone = if *pname == "Idle" {
                0.85
            } else if *pname == "DeepSquat" || *pname == "HighLegLift" {
                0.35
            } else {
                0.20
            };
            // Keep lower-body pose 100% canonical while abducting arms clear for unoccluded Walk/Run framing.
            // Evaluate PelvicQaReport directly on the EXACT live-rig-posed mesh rendered below so
            // JSON `min_stretch`/`max_stretch` & `worst_*_stretch` match HUD pills 1-to-1!
            let mut render_pose = pose.clone();
            abduct_arms_clear(&mut render_pose);
            let (mut p_pos, mut p_nrm) = human.posed(&render_pose);
            let pre_m_pos = p_pos.clone();
            let coupling = hip_muscles.apply_hip_muscles_into(
                &render_pose,
                &human.rest_heads,
                &human.parents,
                pose_pf_tone,
                &mut p_pos,
                &p_nrm,
            );
            let _ = live_rig.step_action_and_apply_into(
                1.0 / 60.0,
                &peak_act_out,
                &render_pose,
                &d_peak,
                Some(&peak_bus),
                Some(&coupling),
                0.0,
                &mut live_scratch,
                &mut p_pos,
                &mut p_nrm,
            );
            let pose_ing_mm =
                measure_pose_inguinal_furrow_mm(&hip_muscles, &pre_m_pos, &p_pos, &p_nrm);
            p_nrm = compute_smooth_normals(&p_pos, &human.indices);

            let qa = evaluate_pelvis_qa_for_posed_cached(
                &human,
                &p_pos,
                Some(&render_pose),
                &roi,
                &solver,
                &mut strain_samples,
            );
            worst_min_stretch = worst_min_stretch.min(qa.min_stretch);
            worst_max_stretch = worst_max_stretch.max(qa.max_stretch);
            let max_stretch_lim = if *pname == "Idle" { 1.60 } else { 3.85 };
            let pose_strict_ok = qa.passes_strict_gate(78.0, 0.25, max_stretch_lim);
            if qa.boundary_edges > 0 || qa.non_manifold_edges > 0 {
                watertight_failed = true;
            }
            if !pose_strict_ok {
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
            pose_json_rows.push(format!(
                "        {{\"pose\":\"{}\",\"roi_vertices\":{},\"roi_triangles\":{},\"boundary_edges\":{},\"non_manifold_edges\":{},\"inverted_triangles\":{},\"self_intersections\":{},\"max_dihedral_deg\":{:.3},\"min_stretch\":{:.4},\"max_stretch\":{:.4},\"min_signed_normal_dot\":{:.4},\"strict_pass\":{}}}",
                pname,
                qa.roi_vertices,
                qa.roi_triangles,
                qa.boundary_edges,
                qa.non_manifold_edges,
                qa.inverted_triangles,
                qa.self_intersections,
                qa.max_dihedral_deg,
                qa.min_stretch,
                qa.max_stretch,
                qa.min_signed_normal_dot,
                pose_strict_ok,
            ));

            let pose_shading = QaShadingInputs::build_cached(
                &human,
                &p_pos,
                &p_nrm,
                kind,
                &d_peak,
                2,
                Some(&peak_ao_graph),
                Some(&roi),
                Some(&peak_base_ao),
                Some(peak_act_out.pressures.dorsal_vein_relief),
            );

            let mut lookup = HashMap::with_capacity(roi.len());
            let mut lin_min = f32::INFINITY;
            let mut lin_max = 0.0f32;
            for (&vi, &smp) in roi.iter().zip(&strain_samples) {
                lin_min = lin_min.min(smp.lambda_min.sqrt());
                lin_max = lin_max.max(smp.lambda_max.sqrt());
                lookup.insert(vi as usize, smp);
            }
            let cen = qa_find_pelvis_center(&p_pos, &human.rest_positions)
                + if row == 1 && *pname != "DeepSquat" {
                    vec3(0.0, 0.055, 0.035)
                } else {
                    Vec3::ZERO
                };
            let (cyaw, cpitch) = if *pname == "DeepSquat" {
                (0.0, -48.0)
            } else {
                (18.0, *default_pitch)
            };
            let span = if row == 0 {
                0.28
            } else if *pname == "DeepSquat" {
                0.38
            } else {
                0.44
            };
            let ox = pad + ci * (tile + pad);
            render_qa_tile(
                &mut rigged_canvas,
                ox,
                pad,
                tile,
                &p_pos,
                &human.rest_positions,
                &p_nrm,
                &pose_shading,
                &human.indices,
                QaTileOverlay::None,
                &burley,
                cen,
                span,
                cyaw,
                cpitch,
                1,
                None,
            );
            draw_hud_pill(
                &mut rigged_canvas,
                ox + 6,
                pad + 6,
                pname,
                1,
                [242, 245, 250],
                [130, 150, 180],
            );
            let badge_fg = if pose_strict_ok {
                [125, 235, 165]
            } else {
                [255, 185, 110]
            };
            let badge_border = if pose_strict_ok {
                [75, 175, 110]
            } else {
                [210, 130, 65]
            };
            draw_hud_pill(
                &mut rigged_canvas,
                ox + 6,
                pad + tile - 19,
                &format!(
                    "inv={} ix={} dih={:.0}°",
                    qa.inverted_triangles, qa.self_intersections, qa.max_dihedral_deg
                ),
                1,
                badge_fg,
                badge_border,
            );

            render_qa_tile(
                &mut rigged_canvas,
                ox,
                2 * pad + tile,
                tile,
                &p_pos,
                &human.rest_positions,
                &p_nrm,
                &pose_shading,
                &human.indices,
                QaTileOverlay::Strain(&lookup),
                &burley,
                cen,
                span,
                cyaw,
                cpitch,
                1,
                None,
            );
            draw_hud_pill(
                &mut rigged_canvas,
                ox + 6,
                2 * pad + tile + 6,
                &format!("{pname} Strain"),
                1,
                [235, 240, 248],
                [120, 140, 170],
            );
            draw_hud_pill(
                &mut rigged_canvas,
                ox + 6,
                2 * pad + 2 * tile - 19,
                &format!("s=[{:.2}..{:.2}]", lin_min, lin_max),
                1,
                [245, 220, 150],
                [150, 130, 80],
            );

            // Render 5th sheet (`qa_pelvis_muscles_sheet.png`): wider hip/thigh/abdomen framing
            // showing M4-shaded live muscle anatomy (top) + live muscle-activation heatmap (bottom).
            let (m_heat, m_furrow) =
                build_muscle_heatmap(p_pos.len(), &hip_muscles, &coupling);
            let (myaw, mpitch, mspan, mcen) = match *pname {
                "DeepSquat" => (142.0f32, -12.0f32, 0.58f32, cen + vec3(0.0, 0.04, -0.02)),
                "WideAbduction" => (0.0, -10.0, 0.56, cen + vec3(0.0, 0.02, 0.0)),
                "HighLegLift" => (26.0, -8.0, 0.58, cen + vec3(0.0, 0.03, 0.02)),
                _ => (28.0, -8.0, 0.56, cen + vec3(0.0, 0.04, 0.0)),
            };
            let m_oy_anat = pad + (row * 2) * (tile + pad);
            let m_oy_heat = pad + (row * 2 + 1) * (tile + pad);
            render_qa_tile(
                &mut muscles_canvas,
                ox,
                m_oy_anat,
                tile,
                &p_pos,
                &human.rest_positions,
                &p_nrm,
                &pose_shading,
                &human.indices,
                QaTileOverlay::None,
                &burley,
                mcen,
                mspan,
                myaw,
                mpitch,
                1,
                None,
            );
            draw_hud_pill(
                &mut muscles_canvas,
                ox + 6,
                m_oy_anat + 6,
                &format!("{short_tag}: {pname} (M3+M4)"),
                1,
                [242, 245, 250],
                [130, 150, 180],
            );
            draw_hud_pill(
                &mut muscles_canvas,
                ox + 6,
                m_oy_anat + tile - 19,
                &format!(
                    "glut={:.1} rf={:.1} ing={:.1}mm",
                    coupling.gluteus_bulge_mm,
                    coupling.rectus_femoris_bulge_mm,
                    pose_ing_mm
                ),
                1,
                [150, 235, 190],
                [80, 165, 125],
            );

            render_qa_tile(
                &mut muscles_canvas,
                ox,
                m_oy_heat,
                tile,
                &p_pos,
                &human.rest_positions,
                &p_nrm,
                &pose_shading,
                &human.indices,
                QaTileOverlay::MuscleHeat(&m_heat, &m_furrow),
                &burley,
                mcen,
                mspan,
                myaw,
                mpitch,
                1,
                None,
            );
            draw_hud_pill(
                &mut muscles_canvas,
                ox + 6,
                m_oy_heat + 6,
                &format!("{short_tag}: {pname} Activation"),
                1,
                [240, 242, 248],
                [140, 155, 185],
            );
            draw_hud_pill(
                &mut muscles_canvas,
                ox + 6,
                m_oy_heat + tile - 19,
                &format!(
                    "add={:.1}mm abd_spread={:.2}",
                    coupling.adductor_cord_mm, coupling.thigh_abduction_labial_spread
                ),
                1,
                [255, 210, 130],
                [175, 135, 70],
            );
        }

        fidelity.defects.worst_min_stretch = if worst_min_stretch.is_finite() {
            worst_min_stretch
        } else {
            1.0
        };
        fidelity.defects.worst_max_stretch = worst_max_stretch;
        if !fidelity.passes_strict_fidelity_gate() {
            fidelity_strict_failed = true;
        }
        fidelity_reports.push((label, fidelity));

        // pose_into + PelvicLiveDriver + unified frame zero-alloc micro-benchmarks.
        let squat_pose = &poses[3].1;
        let (p_min, p_p50, p_p99, zero_alloc) = bench_pose_into(&human, squat_pose, 40);
        let live_bench =
            bench_pelvic_live_and_unified(&mut live_human, &live_driver, &d_peak, squat_pose, 60);
        println!(
            "  pose_into ({label}, 40 iters): min={p_min:.3}ms p50={p_p50:.3}ms p99={p_p99:.3}ms zero_alloc={zero_alloc}"
        );
        if ctrl_wiggy_active_p50_us > max_wiggy_active_p50_us {
            max_wiggy_active_p50_us = ctrl_wiggy_active_p50_us;
        }
        println!(
            "  PelvicLiveDriver ({label}, roi={}, mucosa={}): min={:.2}us p50={:.2}us p95={:.2}us zero_alloc={} | unified(pose+drive): min={:.3}ms p50={:.3}ms p95={:.3}ms zero_alloc={} | peak_disp={:.4}m (build={:.4}m parity_err={:.4}m) | wiggy(roi={} idle_bypass={} disp={:.2}mm vol_err={:.3}% p50={:.1}us)",
            live_driver.roi_len(),
            live_driver.mucosa_vertex_count(),
            live_bench.drive_min_us,
            live_bench.drive_p50_us,
            live_bench.drive_p95_us,
            live_bench.drive_zero_alloc,
            live_bench.unified_min_ms,
            live_bench.unified_p50_ms,
            live_bench.unified_p95_ms,
            live_bench.unified_zero_alloc,
            live_peak_max_disp,
            build_peak_max_disp,
            peak_parity_max_err,
            wiggy_roi.len(),
            ctrl_wiggy_idle_bypassed,
            ctrl_wiggy_active_disp_mm,
            ctrl_wiggy_vol_err_pct,
            ctrl_wiggy_active_p50_us,
        );

        let rigged_path = out_dir.join(rigged_fname);
        write_rgb_png(
            &rigged_path,
            rigged_canvas.width,
            rigged_canvas.height,
            &rigged_canvas.pixels,
        )?;
        println!("  Wrote {}", rigged_path.display());

        let micro_active = live_micro_tel.is_some();
        let micro_shaft_deg = live_micro_tel.map_or(0.0, |t| t.shaft_pitch_deg);
        let micro_thigh_deg = live_micro_tel.map_or(0.0, |t| t.thigh_deflection_deg);
        let micro_labial_spread_mm = live_micro_tel.map_or(0.0, |t| t.labial_spread_mm);
        let micro_hood_retraction_mm = live_micro_tel.map_or(0.0, |t| t.hood_retraction_mm);
        let micro_perineal_lift_mm = live_micro_tel.map_or(0.0, |t| t.perineal_lift_mm);
        let micro_anal_pucker = live_micro_tel.map_or(0.0, |t| t.anal_pucker);
        json_archetypes.push(format!(
            "    {{\n      \"sex\": \"{label}\",\n      \"archetype\": \"{}\",\n      \"vertices\": {},\n      \"triangles\": {},\n      \"boundary_edges\": {},\n      \"non_manifold_edges\": {},\n      \"fidelity\": {},\n      \"live_micro_rig\": {{\n        \"active\": {micro_active},\n        \"shaft_pitch_deg\": {micro_shaft_deg:.2},\n        \"thigh_deflection_deg\": {micro_thigh_deg:.2},\n        \"labial_spread_mm\": {micro_labial_spread_mm:.3},\n        \"hood_retraction_mm\": {micro_hood_retraction_mm:.3},\n        \"perineal_lift_mm\": {micro_perineal_lift_mm:.3},\n        \"anal_pucker\": {micro_anal_pucker:.4}\n      }},\n      \"wiggy_xpbd\": {{\n        \"roi_verts\": {},\n        \"idle_bypassed\": {ctrl_wiggy_idle_bypassed},\n        \"active_max_disp_mm\": {ctrl_wiggy_active_disp_mm:.3},\n        \"active_p50_us\": {ctrl_wiggy_active_p50_us:.3},\n        \"volume_error_pct\": {ctrl_wiggy_vol_err_pct:.4}\n      }},\n      \"pelvic_live_driver\": {{\n        \"roi_verts\": {},\n        \"mucosa_verts\": {},\n        \"min_us\": {:.3},\n        \"p50_us\": {:.3},\n        \"p95_us\": {:.3},\n        \"zero_alloc\": {},\n        \"peak_max_disp_m\": {:.5},\n        \"build_peak_max_disp_m\": {:.5},\n        \"peak_parity_max_err_m\": {:.5}\n      }},\n      \"pose_into\": {{\n        \"min_ms\": {:.3},\n        \"p50_ms\": {:.3},\n        \"p99_ms\": {:.3},\n        \"zero_alloc\": {}\n      }},\n      \"unified_frame\": {{\n        \"min_ms\": {:.3},\n        \"p50_ms\": {:.3},\n        \"p95_ms\": {:.3},\n        \"zero_alloc\": {}\n      }},\n      \"poses\": [\n{}\n      ]\n    }}",
            arch.label(),
            topo.vertices,
            topo.triangles,
            topo.boundary_edges,
            topo.non_manifold_edges,
            format_fidelity_json(&fidelity),
            wiggy_roi.len(),
            live_driver.roi_len(),
            live_driver.mucosa_vertex_count(),
            live_bench.drive_min_us,
            live_bench.drive_p50_us,
            live_bench.drive_p95_us,
            live_bench.drive_zero_alloc,
            live_peak_max_disp,
            build_peak_max_disp,
            peak_parity_max_err,
            p_min,
            p_p50,
            p_p99,
            zero_alloc,
            live_bench.unified_min_ms,
            live_bench.unified_p50_ms,
            live_bench.unified_p95_ms,
            live_bench.unified_zero_alloc,
            pose_json_rows.join(",\n"),
        ));
    }

    if show_fidelity {
        println!("\n=== PelvicFidelityReport (M3 HipPelvisMuscleRig + M4 Crease AO + M5 Metrics) ===");
        println!(
            "{:<8} {:>9} {:>9} {:>9} {:>9} {:>9} {:>10}",
            "Sex", "CreaseAO", "Glut(mm)", "RF(mm)", "Ing(mm)", "Add(mm)", "HipM(us)"
        );
        println!("{}", "-".repeat(70));
        for (sex_lbl, f) in &fidelity_reports {
            println!(
                "{:<8} {:>9.3} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>10.2}",
                sex_lbl,
                f.crease_ao_contrast,
                f.gluteus_maximus_bulge_mm,
                f.rectus_femoris_bulge_mm,
                f.inguinal_furrow_mm,
                f.adductor_cord_mm,
                f.hip_muscle_p50_us,
            );
            match f.kind {
                PelvicAnatomyKind::Male => {
                    println!(
                        "  Male   anatomy: shaft_glans={:.1}mm | corona_overhang={:.2}x | scrotum_w={:.1}mm | lr_asym={:.1}mm | cremaster_lift={:.1}mm",
                        f.shaft_glans_length_mm,
                        f.corona_overhang_ratio,
                        f.scrotal_width_mm,
                        f.scrotal_lr_asymmetry_mm,
                        f.cremaster_lift_mm,
                    );
                    println!(
                        "  Male   defects: base_flare={:.3}x | scro_neck={:.3} | fundus_inv={:.3}mm | glans_clip={:.3}% | live_parity={:.3}mm | stretch=[{:.3}..{:.3}]",
                        f.defects.male_base_flare_ratio,
                        f.defects.male_scrotum_neck_ratio,
                        f.defects.male_fundus_inversion_mm,
                        f.defects.male_glans_clipped_white_pct,
                        f.defects.male_live_parity_err_mm,
                        f.defects.worst_min_stretch,
                        f.defects.worst_max_stretch,
                    );
                }
                PelvicAnatomyKind::Female => {
                    println!(
                        "  Female anatomy: majora_relief={:.1}mm | introitus_depth={:.1}mm | pf_lift={:.1}mm | abd_labial_spread={:.3}",
                        f.majora_relief_mm,
                        f.introitus_recess_depth_mm,
                        f.pf_lift_displacement_mm,
                        f.thigh_abduction_labial_spread,
                    );
                    println!(
                        "  Female defects: majora_bow={:.2}mm | anal_spoke={:.4}mm | stretch=[{:.3}..{:.3}]",
                        f.defects.female_majora_teardrop_bow_mm,
                        f.defects.female_anal_spoke_amp_mm,
                        f.defects.worst_min_stretch,
                        f.defects.worst_max_stretch,
                    );
                }
                PelvicAnatomyKind::Neutral => {}
            }
        }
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
    let muscles_path = out_dir.join("qa_pelvis_muscles_sheet.png");
    write_rgb_png(
        &muscles_path,
        muscles_canvas.width,
        muscles_canvas.height,
        &muscles_canvas.pixels,
    )?;

    let controls_path = out_dir.join("qa_pelvis_aaa_controls_sheet.png");
    write_rgb_png(
        &controls_path,
        controls_canvas.width,
        controls_canvas.height,
        &controls_canvas.pixels,
    )?;

    let instinct_path = out_dir.join("qa_pelvis_instinct_sheet.png");
    write_rgb_png(
        &instinct_path,
        instinct_canvas.width,
        instinct_canvas.height,
        &instinct_canvas.pixels,
    )?;

    let all_strict_pass = !strict_failed && !fidelity_strict_failed;
    let report_json_path = out_dir.join("qa_pelvis_report.json");
    let report_json = format!(
        "{{\n  \"strict\": {strict},\n  \"fidelity\": {show_fidelity},\n  \"watertight_pass\": {},\n  \"strict_pass\": {},\n  \"fidelity_pass\": {},\n  \"wiggy_xpbd_active_p50_us\": {:.3},\n  \"instinct_pelvis\": {{\n    \"schema_hash\": \"{:016x}\",\n    \"fpack02_bytes\": {},\n    \"train_samples\": {},\n    \"holdout_samples\": {},\n    \"train_rmse\": {:.5},\n    \"holdout_rmse\": {:.5},\n    \"baseline_rmse\": {:.5},\n    \"improvement_ratio\": {:.3},\n    \"infer_p50_us\": {:.3},\n    \"bridge_step_p50_us\": {:.3},\n    \"instinct_qa_pass\": {},\n    \"instinct_worst_inv\": {},\n    \"instinct_worst_self_ix\": {},\n    \"instinct_worst_max_stretch\": {:.3}\n  }},\n  \"physiology_peak\": {{\n    \"heart_bpm\": {:.3},\n    \"cvp\": {:.3},\n    \"ventilation\": {:.3},\n    \"other_flow_l_min\": {:.3},\n    \"engorgement\": {:.4},\n    \"moisture\": {:.4},\n    \"color_shift\": {:.4},\n    \"pelvic_floor_tone\": {:.4}\n  }},\n  \"archetypes\": [\n{}\n  ],\n  \"artifacts\": [\n    \"qa_pelvis_multiangle.png\",\n    \"qa_pelvis_physiology_sweep.png\",\n    \"qa_pelvis_rigged_female.png\",\n    \"qa_pelvis_rigged_male.png\",\n    \"qa_pelvis_muscles_sheet.png\",\n    \"qa_pelvis_aaa_controls_sheet.png\",\n    \"qa_pelvis_instinct_sheet.png\",\n    \"qa_pelvis_report.json\"\n  ]\n}}\n",
        !watertight_failed,
        all_strict_pass,
        !fidelity_strict_failed,
        max_wiggy_active_p50_us,
        trained_pelvis.metrics.schema_hash,
        trained_pack_bytes.len(),
        trained_pelvis.metrics.train_samples,
        trained_pelvis.metrics.holdout_samples,
        trained_pelvis.metrics.train_rmse,
        trained_pelvis.metrics.holdout_rmse,
        trained_pelvis.metrics.baseline_rmse,
        trained_pelvis.metrics.improvement_ratio,
        trained_pelvis.metrics.infer_p50_us,
        instinct_bridge_p50_us,
        !instinct_qa_failed,
        instinct_worst_inv,
        instinct_worst_self_ix,
        instinct_worst_max_stretch,
        phys.blood.heart_bpm,
        phys.blood.cvp,
        phys.breath.ventilation,
        phys.blood.flow[Bed::Other],
        d_peak.engorgement,
        d_peak.moisture,
        d_peak.color_shift,
        d_pf.pelvic_floor_tone,
        json_archetypes.join(",\n"),
    );
    std::fs::write(&report_json_path, report_json)
        .map_err(|e| format!("write {}: {e}", report_json_path.display()))?;

    println!("Wrote {}", multi_path.display());
    println!("Wrote {}", sweep_path.display());
    println!("Wrote {}", muscles_path.display());
    println!("Wrote {}", controls_path.display());
    println!("Wrote {}", instinct_path.display());
    println!("Wrote {}", report_json_path.display());

    if watertight_failed {
        eprintln!("QA-PELVIS GATE FAILED: non-watertight mesh detected (bnd > 0 || non_man > 0)");
        std::process::exit(1);
    }
    if strict && !all_strict_pass {
        eprintln!(
            "QA-PELVIS STRICT GATE FAILED: geometry_ok={} fidelity_ok={} (requires inv==0, self_ix==0, max_dih<=78.0, min_stretch>=0.25, max_stretch<=1.60(idle)/3.85(extreme), crease_ao>=0.25, glut>=3.0mm, rf>=2.5mm, ing>=2.0mm, add>=2.0mm, base_flare>=1.18, scro_neck>=0.72, fundus_inv<=0.35mm, glans_clip<=0.25%, majora_bow>=2.0mm, anal_spoke<=0.08mm, male_live_parity<=1.8mm)",
            !strict_failed,
            !fidelity_strict_failed
        );
        std::process::exit(1);
    }
    println!(
        "QA-PELVIS GATE: watertight=PASS | strict_thresholds={} | fidelity_thresholds={}",
        if strict_failed { "WARN" } else { "PASS" },
        if fidelity_strict_failed { "WARN" } else { "PASS" }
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

    let (mut live_female, live_female_driver) = PelvicLiveDriver::for_archetype(
        cage,
        basis,
        Archetype::SlimAthleticFemale,
        &BuildOptions::default(),
    );
    let peak_drive = PelvicTissueDrive {
        perfusion: 0.92,
        engorgement: 0.95,
        compliance_scale: 0.72,
        moisture: 0.88,
        temp_delta_c: 0.8,
        color_shift: 0.90,
        pelvic_floor_tone: 0.35,
    };
    let live_bench = bench_pelvic_live_and_unified(
        &mut live_female,
        &live_female_driver,
        &peak_drive,
        squat_pose,
        iters,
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

    // M3 HipPelvisMuscleRig zero-alloc micro-benchmark + M4 compute_cavity_ao benchmark.
    let hip_muscles = HipPelvisMuscleRig::build(&human, 1.0);
    let (base_sq_pos, base_sq_nrm) = human.posed(squat_pose);
    let mut hm_pos = base_sq_pos.clone();
    for _ in 0..warmup {
        hm_pos.copy_from_slice(&base_sq_pos);
        black_box(hip_muscles.apply_hip_muscles_into(
            black_box(squat_pose),
            &human.rest_heads,
            &human.parents,
            0.35,
            &mut hm_pos,
            &base_sq_nrm,
        ));
    }
    let hm_ptr = hm_pos.as_ptr();
    let hm_cap = hm_pos.capacity();
    let mut hm_us = Vec::with_capacity(iters);
    let mut hip_muscles_zero_alloc = true;
    for _ in 0..iters {
        hm_pos.copy_from_slice(&base_sq_pos);
        let t = Instant::now();
        let c = hip_muscles.apply_hip_muscles_into(
            black_box(squat_pose),
            &human.rest_heads,
            &human.parents,
            0.35,
            &mut hm_pos,
            &base_sq_nrm,
        );
        black_box(c);
        black_box(hm_pos.first());
        hm_us.push(t.elapsed().as_secs_f64() * 1e6);
        if hm_pos.as_ptr() != hm_ptr || hm_pos.capacity() != hm_cap {
            hip_muscles_zero_alloc = false;
        }
    }
    hm_us.sort_by(f64::total_cmp);
    let hip_muscles_p50_us = hm_us[iters / 2];

    let mut micro_f = genny_v5::PelvicMicroRig::build(&human, PelvicAnatomyKind::Female);
    let mut micro_m = genny_v5::PelvicMicroRig::build(&male_human, PelvicAnatomyKind::Male);
    let mut mf_pos = human.positions.clone();
    let mut mf_nrm = human.normals.clone();
    let mut mm_pos = male_human.positions.clone();
    let mut mm_nrm = male_human.normals.clone();
    let mf_ptr = mf_pos.as_ptr();
    let mm_ptr = mm_pos.as_ptr();
    let mut micro_zero_alloc = true;
    for _ in 0..warmup {
        black_box(micro_f.step_and_apply_into(
            1.0 / 120.0,
            black_box(squat_pose),
            &human.rest_heads,
            &human.parents,
            &peak_drive,
            None,
            None,
            0.0,
            0.0,
            &mut mf_pos,
            &mut mf_nrm,
        ));
        black_box(micro_m.step_and_apply_into(
            1.0 / 120.0,
            black_box(squat_pose),
            &male_human.rest_heads,
            &male_human.parents,
            &peak_drive,
            None,
            None,
            0.0,
            0.0,
            &mut mm_pos,
            &mut mm_nrm,
        ));
    }
    let mut micro_f_us = Vec::with_capacity(iters);
    let mut micro_m_us = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        let tf = micro_f.step_and_apply_into(
            1.0 / 120.0,
            black_box(squat_pose),
            &human.rest_heads,
            &human.parents,
            &peak_drive,
            None,
            None,
            0.0,
            0.0,
            &mut mf_pos,
            &mut mf_nrm,
        );
        black_box(tf);
        micro_f_us.push(t.elapsed().as_secs_f64() * 1e6);

        let t2 = Instant::now();
        let tm = micro_m.step_and_apply_into(
            1.0 / 120.0,
            black_box(squat_pose),
            &male_human.rest_heads,
            &male_human.parents,
            &peak_drive,
            None,
            None,
            0.0,
            0.0,
            &mut mm_pos,
            &mut mm_nrm,
        );
        black_box(tm);
        micro_m_us.push(t2.elapsed().as_secs_f64() * 1e6);
        if mf_pos.as_ptr() != mf_ptr || mm_pos.as_ptr() != mm_ptr {
            micro_zero_alloc = false;
        }
    }
    micro_f_us.sort_by(f64::total_cmp);
    micro_m_us.sort_by(f64::total_cmp);
    let pelvic_micro_rig_female_p50_us = micro_f_us[iters / 2];
    let pelvic_micro_rig_male_p50_us = micro_m_us[iters / 2];

    for _ in 0..2 {
        black_box(compute_cavity_ao(
            black_box(&human.positions),
            black_box(&human.normals),
            black_box(&human.indices),
        ));
    }
    let n_cao = 10usize;
    let mut cao_ms = Vec::with_capacity(n_cao);
    for _ in 0..n_cao {
        let t = Instant::now();
        let cav = compute_cavity_ao(
            black_box(&human.positions),
            black_box(&human.normals),
            black_box(&human.indices),
        );
        black_box(cav.first());
        cao_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    cao_ms.sort_by(f64::total_cmp);
    let cavity_ao_ms = cao_ms[n_cao / 2];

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

    // Wave 1 AAA telemetry benchmarks: Wiggy XPBD (idle & active), AnatomyActionController, Male live parity.
    let (mut wiggy_solver, wiggy_roi, _) =
        build_pelvic_wiggy_solver(&human, &human.positions, PelvicAnatomyKind::Female);
    let wiggy_targets: Vec<Vec3> = wiggy_roi.iter().map(|&i| human.positions[i as usize]).collect();
    let mut wiggy_out = wiggy_targets.clone();
    let wiggy_center = if !wiggy_targets.is_empty() {
        wiggy_targets.iter().copied().sum::<Vec3>() / wiggy_targets.len() as f32
    } else {
        Vec3::ZERO
    };
    let mut wiggy_idle_us_vec = Vec::with_capacity(iters);
    for _ in 0..warmup {
        black_box(wiggy_solver.step_into(
            WiggyStepInput::new(1.0 / 120.0, black_box(&wiggy_targets)),
            &mut wiggy_out,
        ));
    }
    for _ in 0..iters {
        let t = Instant::now();
        let tel = wiggy_solver.step_into(
            WiggyStepInput::new(1.0 / 120.0, black_box(&wiggy_targets)),
            &mut wiggy_out,
        );
        black_box(tel);
        wiggy_idle_us_vec.push(t.elapsed().as_secs_f64() * 1e6);
    }
    wiggy_idle_us_vec.sort_by(f64::total_cmp);
    let wiggy_xpbd_idle_p50_us = wiggy_idle_us_vec[iters / 2];

    let wiggy_cols = [SoftCollider::Sphere {
        center: wiggy_center + vec3(0.032, 0.0, 0.010),
        radius: 0.022,
    }];
    let mut wiggy_active_us_vec = Vec::with_capacity(iters);
    wiggy_solver.trigger_ripple(wiggy_center, 0.004, 0.040);
    for _ in 0..iters {
        let mut wi = WiggyStepInput::new(1.0 / 120.0, black_box(&wiggy_targets));
        wi.external_accel = vec3(1.8, -0.5, 0.8);
        wi.colliders = &wiggy_cols;
        let t = Instant::now();
        let tel = wiggy_solver.step_into(wi, &mut wiggy_out);
        black_box(tel);
        wiggy_active_us_vec.push(t.elapsed().as_secs_f64() * 1e6);
    }
    wiggy_active_us_vec.sort_by(f64::total_cmp);
    let wiggy_xpbd_active_p50_us = wiggy_active_us_vec[iters / 2];

    let mut act_ctrl = AnatomyActionController::new();
    let act_in = AnatomyActionInputs {
        action: AnatomyActionId::PelvicFloorPulse,
        intensity: 0.9,
        engorgement_target: 0.85,
        pelvis_accel_mps2: vec3(1.5, 0.5, -0.4),
        ..AnatomyActionInputs::default()
    };
    let n_act = 500usize;
    for _ in 0..50 {
        black_box(act_ctrl.step(black_box(&act_in), 1.0 / 120.0));
    }
    let mut act_us_vec = Vec::with_capacity(n_act);
    for _ in 0..n_act {
        let t = Instant::now();
        let out = act_ctrl.step(black_box(&act_in), 1.0 / 120.0);
        black_box(out);
        act_us_vec.push(t.elapsed().as_secs_f64() * 1e6);
    }
    act_us_vec.sort_by(f64::total_cmp);
    let anatomy_action_p50_us = act_us_vec[n_act / 2];

    let (mut live_male, live_male_driver) = PelvicLiveDriver::for_archetype(
        cage,
        basis,
        Archetype::MuscularMale,
        &BuildOptions::default(),
    );
    // Measure honest worst-case Male live-driver parity error across off-node MidArousal(0.20) & Peak(0.8622).
    let male_probe_drives = [
        PelvicTissueDrive {
            perfusion: 0.20,
            engorgement: 0.20,
            compliance_scale: 0.93,
            moisture: 0.05,
            temp_delta_c: 0.1,
            color_shift: 0.15,
            pelvic_floor_tone: 0.0,
        },
        PelvicTissueDrive {
            perfusion: 0.85,
            engorgement: 0.8622,
            compliance_scale: 0.598,
            moisture: 0.8554,
            temp_delta_c: 1.03,
            color_shift: 0.8857,
            pelvic_floor_tone: 0.25,
        },
    ];
    let male_cc_lim = FastSubdStencil::builtin_male()
        .out_verts
        .min(live_male.positions.len());
    let mut male_live_parity_err_mm = 0.0f32;
    for probe in &male_probe_drives {
        live_male_driver.apply_pelvic_drive_into(
            probe,
            None,
            &mut live_male.positions,
            &mut live_male.colors,
            &mut live_male.skin_masks,
        );
        let built_probe = basis.build_archetype(
            cage,
            Archetype::MuscularMale,
            true,
            probe,
            &BuildOptions::default(),
        );
        let lim = male_cc_lim.min(built_probe.positions.len());
        let err_mm = live_male.positions[..lim]
            .iter()
            .zip(&built_probe.positions[..lim])
            .map(|(a, b)| a.distance(*b))
            .fold(0.0f32, f32::max)
            * 1000.0;
        male_live_parity_err_mm = male_live_parity_err_mm.max(err_mm);
    }

    println!(
        "{{\n  \"warmup\": {},\n  \"iters\": {},\n  \"m1_face_instinct_us\": {:.3},\n  \"m2_fast_subd_min_ms\": {:.3},\n  \"m2_fast_subd_p50_ms\": {:.3},\n  \"m2_fast_subd_p99_ms\": {:.3},\n  \"m2_fast_subd_male_min_ms\": {:.3},\n  \"m2_fast_subd_male_p50_ms\": {:.3},\n  \"m2_fast_subd_male_p99_ms\": {:.3},\n  \"m3_facial_rig_min_ms\": {:.3},\n  \"m3_facial_rig_p50_ms\": {:.3},\n  \"m3_facial_rig_p99_ms\": {:.3},\n  \"m3_facial_rig_zero_alloc_min_ms\": {:.3},\n  \"m3_facial_rig_zero_alloc_p50_ms\": {:.3},\n  \"m3_facial_rig_zero_alloc_p99_ms\": {:.3},\n  \"pose_into_female_min_ms\": {:.3},\n  \"pose_into_female_p50_ms\": {:.3},\n  \"pose_into_female_p99_ms\": {:.3},\n  \"pose_into_female_zero_alloc\": {},\n  \"pose_into_male_min_ms\": {:.3},\n  \"pose_into_male_p50_ms\": {:.3},\n  \"pose_into_male_p99_ms\": {:.3},\n  \"pose_into_male_zero_alloc\": {},\n  \"pelvic_live_drive_min_us\": {:.3},\n  \"pelvic_live_drive_p50_us\": {:.3},\n  \"pelvic_live_drive_p95_us\": {:.3},\n  \"pelvic_live_drive_zero_alloc\": {},\n  \"unified_pelvis_frame_min_ms\": {:.3},\n  \"unified_pelvis_frame_p50_ms\": {:.3},\n  \"unified_pelvis_frame_p95_ms\": {:.3},\n  \"unified_pelvis_frame_zero_alloc\": {},\n  \"hip_muscles_p50_us\": {:.3},\n  \"hip_muscles_zero_alloc\": {},\n  \"pelvic_micro_rig_female_p50_us\": {:.3},\n  \"pelvic_micro_rig_male_p50_us\": {:.3},\n  \"pelvic_micro_rig_zero_alloc\": {},\n  \"wiggy_xpbd_idle_p50_us\": {:.3},\n  \"wiggy_xpbd_active_p50_us\": {:.3},\n  \"anatomy_action_p50_us\": {:.3},\n  \"male_live_parity_err_mm\": {:.3},\n  \"cavity_ao_ms\": {:.3},\n  \"oral_pose_us\": {:.3},\n  \"strain_tensor_us\": {:.3},\n  \"strain_roi_tris\": {},\n  \"hair_pose_us\": {:.3},\n  \"hair_strands\": {},\n  \"kelvinlet_us\": {:.3},\n  \"glb_export_ms\": {:.3},\n  \"glb_bytes\": {},\n  \"build_human_female_p50_ms\": {:.3},\n  \"build_human_female_p99_ms\": {:.3},\n  \"build_human_male_p50_ms\": {:.3},\n  \"build_human_male_p99_ms\": {:.3}\n}}",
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
        live_bench.drive_min_us,
        live_bench.drive_p50_us,
        live_bench.drive_p95_us,
        live_bench.drive_zero_alloc,
        live_bench.unified_min_ms,
        live_bench.unified_p50_ms,
        live_bench.unified_p95_ms,
        live_bench.unified_zero_alloc,
        hip_muscles_p50_us,
        hip_muscles_zero_alloc,
        pelvic_micro_rig_female_p50_us,
        pelvic_micro_rig_male_p50_us,
        micro_zero_alloc,
        wiggy_xpbd_idle_p50_us,
        wiggy_xpbd_active_p50_us,
        anatomy_action_p50_us,
        male_live_parity_err_mm,
        cavity_ao_ms,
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

fn cmd_train_pelvis_instinct(args: &[String]) -> Result<(), String> {
    let mut out_path = PathBuf::from("/tmp/genny_pelvis_instinct.fipack");
    let mut clips_path: Option<PathBuf> = None;
    let mut seed: u64 = 0x5045_4C56_4953_0001;
    let mut epochs: usize = PelvisTrainConfig::default().epochs;
    let mut pack_name = String::from("genny-v5-pelvis-instinct");
    let mut json_mode = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                out_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--clips" if i + 1 < args.len() => {
                clips_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1]
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --seed: {e}"))?;
                i += 2;
            }
            "--epochs" if i + 1 < args.len() => {
                epochs = args[i + 1]
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --epochs: {e}"))?;
                i += 2;
            }
            "--name" if i + 1 < args.len() => {
                pack_name = args[i + 1].clone();
                i += 2;
            }
            "--json" => {
                json_mode = true;
                i += 1;
            }
            other => return Err(format!("unknown train-pelvis-instinct arg: {other}")),
        }
    }

    let t0 = Instant::now();
    let cfg = PelvisTrainConfig {
        epochs,
        seed,
        ..PelvisTrainConfig::default()
    };
    let bundle = train_pelvis_instinct_from_folder(
        clips_path.as_deref(),
        &cfg,
        &pack_name,
        "Genny v5 Cleanroom",
    )?;
    let (bytes_len, checksum) =
        save_fpack02_file(&bundle.pack, &out_path).map_err(|e| format!("save FPACK02 failed: {e}"))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let m = bundle.trained_pelvis.metrics;
    let sum = &bundle.summary;

    if json_mode {
        let sibs_json: Vec<String> = bundle
            .sibling_buses_trained
            .iter()
            .map(|s| format!("\"{s}\""))
            .collect();
        println!(
            "{{\"out\":\"{}\",\"bytes\":{},\"fnv1a_64\":\"{:016x}\",\"buses\":{},\"sibling_buses_trained\":[{}],\"bvh_clips\":{},\"json_clips\":{},\"clip_frames\":{},\"skipped_files\":{},\"schema_hash\":\"{:016x}\",\"train_samples\":{},\"holdout_samples\":{},\"train_rmse\":{:.5},\"holdout_rmse\":{:.5},\"baseline_rmse\":{:.5},\"improvement_ratio\":{:.3},\"infer_p50_us\":{:.3},\"train_elapsed_ms\":{:.2}}}",
            out_path.display(),
            bytes_len,
            checksum,
            bundle.pack.buses().len(),
            sibs_json.join(","),
            sum.bvh_clips,
            sum.json_clips,
            sum.total_frames,
            sum.skipped_files.len(),
            m.schema_hash,
            m.train_samples,
            m.holdout_samples,
            m.train_rmse,
            m.holdout_rmse,
            m.baseline_rmse,
            m.improvement_ratio,
            m.infer_p50_us,
            elapsed_ms,
        );
    } else {
        println!(
            "Trained & saved deterministic FPACK02 Pelvis Instinct -> {} ({} bytes, fnv1a_64={:016x}, {} isolated buses, siblings={:?}) in {:.1} ms\n  clips: bvh={} json={} frames={} skipped={} | schema_hash={:016x} | train={} holdout={} | holdout_rmse={:.5} vs baseline={:.5} ({:.2}x gain) | infer_p50={:.3} us",
            out_path.display(),
            bytes_len,
            checksum,
            bundle.pack.buses().len(),
            bundle.sibling_buses_trained,
            elapsed_ms,
            sum.bvh_clips,
            sum.json_clips,
            sum.total_frames,
            sum.skipped_files.len(),
            m.schema_hash,
            m.train_samples,
            m.holdout_samples,
            m.holdout_rmse,
            m.baseline_rmse,
            m.improvement_ratio,
            m.infer_p50_us,
        );
    }
    Ok(())
}

fn cmd_showcase(args: &[String]) -> Result<(), String> {
    if let Some(dir) = flag_val(args, "--export-dir")? {
        let path = PathBuf::from(&dir);
        genny_v5::export_showcase_static(&path)?;
        println!("Exported static Three.js showcase bundle -> {}", path.display());
        return Ok(());
    }
    let port = match flag_val(args, "--port")? {
        Some(raw) => raw
            .parse::<u16>()
            .map_err(|e| format!("invalid --port `{raw}`: {e}"))?,
        None => 8765,
    };
    genny_v5::run_showcase_server(port)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("build") => cmd_build(&args[1..]),
        Some("export-glb") => cmd_export_glb(&args[1..]),
        Some("train-face-pack") => cmd_train_face_pack(&args[1..]),
        Some("train-pelvis-instinct") => cmd_train_pelvis_instinct(&args[1..]),
        Some("speak") => cmd_speak(&args[1..]),
        Some("qa-pelvis") => cmd_qa_pelvis(&args[1..]),
        Some("showcase") => cmd_showcase(&args[1..]),
        Some("bench") => cmd_bench(),
        _ => {
            println!(
                "genny-v5 factory CLI\n\
                 USAGE:\n  \
                   genny-v5 build --archetype <name> [--girth F] [--length F] [--foreskin F] [--expression <name>] [--out <dir>]\n  \
                   genny-v5 export-glb --archetype <name> [--hair <style>] [--hair-color <color>] [--neutral-pelvis] [--pelvic-micro-rig | --no-pelvic-micro-rig] --out <path.glb>\n  \
                   genny-v5 train-face-pack --out <path.fipack> [--fps F] [--dataset <file-or-dir> | --arkit-csv <file-or-dir>]\n  \
                   genny-v5 train-pelvis-instinct [--clips <dir-or-file>] --out <path.fipack> [--seed N] [--epochs N] [--name <str>] [--json]\n  \
                   genny-v5 speak --text \"<phrase>\" [--duration F] [--fps F] --out <path.csv>\n  \
                   genny-v5 qa-pelvis --out <dir> [--fidelity] [--strict]\n  \
                   genny-v5 showcase [--port 8765 | --export-dir <dir>]\n  \
                   genny-v5 bench"
            );
            Ok(())
        }
    }
}
