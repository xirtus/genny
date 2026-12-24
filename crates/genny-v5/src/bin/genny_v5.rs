// SPDX-License-Identifier: GPL-3.0-only

//! Factory CLI for `genny-v5`: fast zero-ICP character build, MatSynth PBR
//! texture bake, `/rig/biped/face` `FPACK02` Instinct trainer, and `--release`
//! micro-benchmarks (`M1` FaceInstinct + `M2` FastSubdStencil + `M3` FacialMuscleRig).

#![forbid(unsafe_code)]

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use foreplay_motion::{
    FaceInstinct, FaceMuscleState, InstinctPack, PackMetadata,
};
use foreplay_physiology::plugin::PelvicTissueDrive;
use genny_v5::{
    Archetype, BaseCage, BuildOptions, FacialMuscleRig, FastSubdStencil, GennyV5Basis,
    MatsynthSkinSpec, MatsynthSkinTextures, PelvicAnatomyParams, SkinChartRegion, SkinSwatch,
};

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
    let face = FaceInstinct::train_default_starter();
    let meta = PackMetadata {
        name: "genny-v5-face-starter".into(),
        description: "Isolated /rig/biped/face FACS + physiology + speech Instinct controller (FPFACE01)".into(),
        ..PackMetadata::default()
    };
    let pack = InstinctPack::new_multi_bus(meta, None, Vec::new()).with_face(face.clone());
    pack.save(&out_path)
        .map_err(|e| format!("save {}: {e}", out_path.display()))?;

    // Verify round-trip load and report latency.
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
        "SAVED FPACK02 face pack -> {} ({} bytes, trained in {}ms, infer={:.3} us/call, namespace={})",
        out_path.display(),
        std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0),
        t0.elapsed().as_millis(),
        infer_us,
        rf.namespace
    );
    if let Some(csv_arg) = flag_val(args, "--arkit-csv")? {
        let p = Path::new(&csv_arg);
        if !p.exists() {
            return Err(format!("--arkit-csv path does not exist: {}", p.display()));
        }
        let mut parsed = 0usize;
        if p.is_file() {
            let txt = std::fs::read_to_string(p)
                .map_err(|e| format!("read {}: {e}", p.display()))?;
            parsed += FaceMuscleState::from_arkit_csv(&txt)?.len();
        } else if p.is_dir() {
            for ent in std::fs::read_dir(p).map_err(|e| format!("read_dir {}: {e}", p.display()))? {
                let path = ent.map_err(|e| format!("dir entry {}: {e}", p.display()))?.path();
                if path.extension().and_then(|e| e.to_str()) == Some("csv") {
                    let txt = std::fs::read_to_string(&path)
                        .map_err(|e| format!("read {}: {e}", path.display()))?;
                    parsed += FaceMuscleState::from_arkit_csv(&txt)?.len();
                }
            }
        } else {
            return Err(format!("--arkit-csv path is neither file nor directory: {}", p.display()));
        }
        println!("VALIDATED {parsed} ARKit CSV frames from {}", p.display());
    }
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

    println!(
        "{{\n  \"warmup\": {},\n  \"iters\": {},\n  \"m1_face_instinct_us\": {:.3},\n  \"m2_fast_subd_min_ms\": {:.3},\n  \"m2_fast_subd_p50_ms\": {:.3},\n  \"m2_fast_subd_p99_ms\": {:.3},\n  \"m3_facial_rig_min_ms\": {:.3},\n  \"m3_facial_rig_p50_ms\": {:.3},\n  \"m3_facial_rig_p99_ms\": {:.3}\n}}",
        warmup,
        iters,
        fi_us,
        subd_ms[0],
        subd_ms[iters / 2],
        subd_ms[p99_idx],
        face_ms[0],
        face_ms[iters / 2],
        face_ms[p99_idx],
    );
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("build") => cmd_build(&args[1..]),
        Some("train-face-pack") => cmd_train_face_pack(&args[1..]),
        Some("bench") => cmd_bench(),
        _ => {
            println!(
                "genny-v5 factory CLI\n\
                 USAGE:\n  \
                   genny-v5 build --archetype <name> [--girth F] [--length F] [--foreskin F] [--expression <name>] [--out <dir>]\n  \
                   genny-v5 train-face-pack --out <path.fipack> [--arkit-csv <dir>]\n  \
                   genny-v5 bench"
            );
            Ok(())
        }
    }
}
