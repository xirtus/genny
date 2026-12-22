// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! Genny pose suite: run the reference poses (T-pose, biceps curl hold,
//! squat hold, run cycle phases) through the real GPU tissue solver and
//! render clay views with the same camera contract as the Houdini/Otis
//! reference captures (`docs/genny/05-houdini-live-session.md`).
//!
//! For every shot it writes three skins so their difference is visible:
//! * `lbs`    plain linear-blend skinning (no tissue, the kinematic baseline),
//! * `solved` the skin carried by the solved tissue cage,
//! * `genny`  skinning plus the tissue's own motion relative to its bone
//!            (bulge, jiggle, sag) - the result a game uses.
//!
//! ```sh
//! cargo run --release -p foreplay-render --example genny_pose_suite -- \
//!   --out /tmp/genny_suite [--width 960] [--shots tpose,curl,squat,run]
//! ```
//! Works on any wgpu adapter, including a CPU one (lavapipe) for headless runs.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use foreplay_anatomy::pose::{ProtocolPose, embed_skin, protocol_pose};
use foreplay_anatomy::rigged::{GennyBody, RiggedMesh, fit_dna, mhr_landmarks};
use foreplay_anatomy::{AnatomyAsset, AnatomyDna};
use genny_tissue::{GennyCharacter, MeshSmoother};

const FPS: f32 = 24.0;
/// Smoothing passes over the tissue correction carried onto a body mesh.
const SMOOTH_ITERATIONS: u32 = 30;
/// Solver steps per 24 fps source frame (each runs the HERO substeps).
const STEPS_PER_FRAME: u32 = 3;

struct Shot {
    name: String,
    /// Pose at a source frame (frames from the T-pose start).
    pose_at: Box<dyn Fn(f32) -> ProtocolPose>,
    /// Blend-in from rest over the first `blend_frames` (run only).
    blend_frames: f32,
    end_frame: f32,
}

fn shots(filter: &[String]) -> Vec<Shot> {
    let mut v: Vec<Shot> = Vec::new();
    let want = |s: &str| filter.is_empty() || filter.iter().any(|f| s.starts_with(f.as_str()));
    if want("tpose") {
        v.push(Shot { name: "tpose".into(), pose_at: Box::new(|_| ProtocolPose::TPose), blend_frames: 0.0, end_frame: 12.0 });
    }
    if want("curl") {
        v.push(Shot { name: "bicep_curl_hold".into(), pose_at: Box::new(|f| ProtocolPose::BicepCurl { frame: f }), blend_frames: 0.0, end_frame: 36.0 });
    }
    if want("squat") {
        v.push(Shot { name: "squat_hold".into(), pose_at: Box::new(|f| ProtocolPose::Squat { frame: f }), blend_frames: 0.0, end_frame: 36.0 });
    }
    if want("run") {
        // 16 frames blending into the loop, then one full loop to the phase.
        for phase in [0.0f32, 4.0, 8.0, 12.0] {
            v.push(Shot {
                name: format!("run_cycle_phase{:02}", phase as u32),
                pose_at: Box::new(|f| ProtocolPose::Run { phase: f }),
                blend_frames: 16.0,
                end_frame: 32.0 + phase,
            });
        }
    }
    v
}

fn create_device() -> Result<(wgpu::Device, wgpu::Queue, String), String> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .map_err(|e| format!("no adapter: {e:?}"))?;
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("genny_pose_suite"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .map_err(|e| format!("request_device: {e:?}"))?;
    Ok((device, queue, format!("{} ({:?})", info.name, info.backend)))
}

// ---------------------------------------------------------------------------
// Clay rasterizer (orthographic, z-buffer, Lambert + headlight, alpha)
// ---------------------------------------------------------------------------

struct View {
    name: &'static str,
    /// Camera right, up, forward (toward the subject) in world space.
    right: [f32; 3],
    up: [f32; 3],
    fwd: [f32; 3],
}

fn views() -> Vec<View> {
    let (s, c) = 35f32.to_radians().sin_cos();
    let (se, ce) = 8f32.to_radians().sin_cos();
    // 3/4-left: camera at azimuth 35 deg from +Z toward +X, elevation 8 deg.
    let pos = [s * ce, se, c * ce];
    let fwd = [-pos[0], -pos[1], -pos[2]];
    let right = norm(cross(fwd, [0.0, 1.0, 0.0]));
    let up = cross(right, fwd);
    vec![
        View { name: "front_ortho", right: [1.0, 0.0, 0.0], up: [0.0, 1.0, 0.0], fwd: [0.0, 0.0, -1.0] },
        View { name: "back_ortho", right: [-1.0, 0.0, 0.0], up: [0.0, 1.0, 0.0], fwd: [0.0, 0.0, 1.0] },
        View { name: "left_ortho", right: [0.0, 0.0, -1.0], up: [0.0, 1.0, 0.0], fwd: [-1.0, 0.0, 0.0] },
        View { name: "right_ortho", right: [0.0, 0.0, 1.0], up: [0.0, 1.0, 0.0], fwd: [1.0, 0.0, 0.0] },
        View { name: "three_quarter_left_ortho", right, up, fwd },
    ]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt().max(1e-12);
    [a[0] / l, a[1] / l, a[2] / l]
}
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Renders RGBA8 (premultiplied-free, straight alpha) clay of `pos`/`tris`.
/// `ortho_w` is the horizontal span in metres, centred on `target`.
fn render_clay(pos: &[[f32; 3]], tris: &[[u32; 3]], view: &View, target: [f32; 3], ortho_w: f32, w: usize, h: usize) -> Vec<u8> {
    // Smooth vertex normals.
    let mut nrm = vec![[0.0f32; 3]; pos.len()];
    for t in tris {
        let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
        let n = cross(sub(b, a), sub(c, a));
        for &i in t {
            for k in 0..3 {
                nrm[i as usize][k] += n[k];
            }
        }
    }
    let scale = w as f32 / ortho_w;
    let proj: Vec<[f32; 3]> = pos
        .iter()
        .map(|p| {
            let d = sub(*p, target);
            [w as f32 * 0.5 + dot(d, view.right) * scale, h as f32 * 0.5 - dot(d, view.up) * scale, dot(d, view.fwd)]
        })
        .collect();
    let mut zbuf = vec![f32::INFINITY; w * h];
    let mut nbuf = vec![[0.0f32; 3]; w * h];
    for t in tris {
        let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
        let (p0, p1, p2) = (proj[i0], proj[i1], proj[i2]);
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
        if area.abs() < 1e-9 {
            continue;
        }
        let minx = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as usize;
        let maxx = (p0[0].max(p1[0]).max(p2[0]).ceil() as isize).min(w as isize - 1);
        let miny = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as usize;
        let maxy = (p0[1].max(p1[1]).max(p2[1]).ceil() as isize).min(h as isize - 1);
        if maxx < 0 || maxy < 0 {
            continue;
        }
        for y in miny..=maxy as usize {
            for x in minx..=maxx as usize {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let w0 = ((p1[0] - px) * (p2[1] - py) - (p1[1] - py) * (p2[0] - px)) / area;
                let w1 = ((p2[0] - px) * (p0[1] - py) - (p2[1] - py) * (p0[0] - px)) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let z = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                let idx = y * w + x;
                if z < zbuf[idx] {
                    zbuf[idx] = z;
                    let mut n = [0.0; 3];
                    for k in 0..3 {
                        n[k] = w0 * nrm[i0][k] + w1 * nrm[i1][k] + w2 * nrm[i2][k];
                    }
                    nbuf[idx] = n;
                }
            }
        }
    }
    let key = norm([-0.35, 0.55, 0.75]);
    let key_cam = norm([
        key[0] * view.right[0] + key[1] * view.up[0] - key[2] * view.fwd[0],
        key[0] * view.right[1] + key[1] * view.up[1] - key[2] * view.fwd[1],
        key[0] * view.right[2] + key[1] * view.up[2] - key[2] * view.fwd[2],
    ]);
    let eye = [-view.fwd[0], -view.fwd[1], -view.fwd[2]];
    let mut out = vec![0u8; w * h * 4];
    for i in 0..w * h {
        let (r, g, b, a) = if zbuf[i].is_finite() {
            let mut n = norm(nbuf[i]);
            if dot(n, eye) < 0.0 {
                n = [-n[0], -n[1], -n[2]];
            }
            let head = dot(n, eye).max(0.0);
            let k = dot(n, key_cam).max(0.0);
            let rim = (1.0 - head).powf(3.0) * 0.25;
            let l = (0.18 + 0.42 * head + 0.45 * k + rim).min(1.0);
            let c = (l.powf(1.0 / 2.2) * 235.0) as u8;
            (c, c, (c as f32 * 1.02).min(255.0) as u8, 255u8)
        } else {
            (54, 58, 68, 0)
        };
        out[i * 4..i * 4 + 4].copy_from_slice(&[r, g, b, a]);
    }
    out
}

fn put_label(img: &mut image::RgbaImage, x0: u32, y0: u32, _text: &str) {
    // Small marker bar only; names go in the receipt (no font dependency).
    for y in y0..y0 + 4 {
        for x in x0..x0 + 60 {
            if x < img.width() && y < img.height() {
                img.put_pixel(x, y, image::Rgba([235, 120, 150, 255]));
            }
        }
    }
}

// ---------------------------------------------------------------------------

struct Args {
    out: PathBuf,
    width: usize,
    shots: Vec<String>,
    body: Option<PathBuf>,
}

fn parse_args() -> Args {
    let mut a = Args { out: PathBuf::from("target/genny_pose_suite"), width: 960, shots: vec![], body: None };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        match k.as_str() {
            "--out" => a.out = PathBuf::from(it.next().expect("--out DIR")),
            "--width" => a.width = it.next().and_then(|v| v.parse().ok()).expect("--width N"),
            "--body" => a.body = Some(PathBuf::from(it.next().expect("--body FILE.grig"))),
            "--shots" => a.shots = it.next().expect("--shots a,b").split(',').map(str::to_string).collect(),
            other => panic!("unknown argument {other}"),
        }
    }
    a
}

fn main() {
    if let Err(e) = run() {
        eprintln!("genny_pose_suite: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = parse_args();
    fs::create_dir_all(&args.out).map_err(|e| e.to_string())?;
    let t_all = Instant::now();
    let (device, queue, adapter) = create_device()?;
    // Optional real body (Persona / MHR .grig): fit Genny's DNA to it and map
    // it onto Genny's skeleton; its skin then gets Genny's tissue correction.
    let rigged = match &args.body {
        Some(p) => Some(RiggedMesh::from_grig_bytes(&fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?).map_err(|e| e.to_string())?),
        None => None,
    };
    let dna = match &rigged {
        Some(m) => fit_dna(&mhr_landmarks(m).map_err(|e| e.to_string())?, &AnatomyDna::default()).map_err(|e| e.to_string())?,
        None => AnatomyDna::default(),
    };
    let mut genny = GennyCharacter::new(&device, &queue, &dna).map_err(|e| e.to_string())?;
    let body = match &rigged {
        Some(m) => Some(GennyBody::from_rigged(genny.asset(), m).map_err(|e| e.to_string())?),
        None => None,
    };
    let body_emb = body.as_ref().map(|b| genny.embed_mesh(&b.rest_positions, 0.04));
    let smoother = body.as_ref().map(|b| MeshSmoother::new(b.rest_positions.len(), &b.triangles));
    genny.steps_per_frame = STEPS_PER_FRAME;
    let t_settle = Instant::now();
    genny.settle(&device, &queue, 1.0).map_err(|e| e.to_string())?;
    let settle_s = t_settle.elapsed().as_secs_f32();
    let asset: &AnatomyAsset = genny.asset();
    let tris: Vec<[u32; 3]> = match &body {
        Some(b) => b.triangles.clone(),
        None => asset.skin_triangles().to_vec(),
    };
    let h_rest = match &body {
        Some(b) => b.rest_positions.iter().map(|p| p[1]).fold(f32::MIN, f32::max),
        None => asset.rest_positions().iter().map(|p| p[1]).fold(f32::MIN, f32::max),
    };
    let skin_n = body.as_ref().map_or(asset.rest_positions().len(), |b| b.rest_positions.len());
    let cage_n = asset.tet_positions().len();
    let tet_n = asset.tetrahedra().len();
    let target = [0.0, 0.5 * h_rest, 0.0];
    let ortho_w = 1.25 * h_rest * 16.0 / 9.0;
    let (w, h) = (args.width, args.width * 9 / 16);

    let body_name = args.body.as_ref().map(|p| p.file_name().unwrap_or_default().to_string_lossy().into_owned()).unwrap_or_else(|| "genny proxy skin".into());
    let middle_row = if body.is_some() { "tissue correction exaggerated x4" } else { "solved cage (raw, with gravity sag)" };
    let mut receipt = String::new();
    let _ = writeln!(receipt, "{{\n  \"adapter\": \"{adapter}\",\n  \"h_rest_m\": {h_rest:.6},\n  \"skin_vertices\": {skin_n},\n  \"cage_vertices\": {cage_n},\n  \"tets\": {tet_n},\n  \"settle_seconds\": {settle_s:.3},\n  \"body\": \"{}\",\n  \"rows\": [\"lbs (skinning only)\", \"{}\", \"genny (skinning + tissue correction)\"],\n  \"shots\": [", body_name, middle_row);
    let shot_list = shots(&args.shots);
    for (si, shot) in shot_list.iter().enumerate() {
        let t0 = Instant::now();
        genny.settle(&device, &queue, 1.0).map_err(|e| e.to_string())?;
        let frames = shot.end_frame.round() as u32;
        let blend = |f: f32| {
            let s = if shot.blend_frames > 0.0 { (f / shot.blend_frames).clamp(0.0, 1.0) } else { 1.0 };
            s * s * (3.0 - 2.0 * s)
        };
        for fr in 1..=frames {
            let f = fr as f32;
            genny.step_protocol(&device, &queue, (shot.pose_at)(f), blend(f), 1.0 / FPS).map_err(|e| e.to_string())?;
        }
        let cage = genny.read_cage(&device, &queue).map_err(|e| e.to_string())?;
        let finite = cage.iter().all(|p| p.iter().all(|v| v.is_finite()));
        let (lbs, embedded, skin) = match (&body, &body_emb) {
            (Some(b), Some(emb)) => {
                let lbs = b.skin(genny.bone_matrices());
                let mut corr = genny.correction_for(&genny.cage_correction(&cage), emb);
                if let Some(sm) = &smoother {
                    sm.smooth(&mut corr, SMOOTH_ITERATIONS);
                }
                // Middle row for a body: the correction alone, exaggerated x4.
                let exaggerated: Vec<[f32; 3]> = lbs.iter().zip(&corr).map(|(p, c)| [p[0] + 4.0 * c[0], p[1] + 4.0 * c[1], p[2] + 4.0 * c[2]]).collect();
                let skin: Vec<[f32; 3]> = lbs.iter().zip(&corr).map(|(p, c)| [p[0] + c[0], p[1] + c[1], p[2] + c[2]]).collect();
                (lbs, exaggerated, skin)
            }
            _ => (genny.lbs_skin(), embed_skin(genny.asset(), &cage), genny.read_skin(&device, &queue).map_err(|e| e.to_string())?),
        };
        let (mut maxd, mut sumd) = (0.0f32, 0.0f64);
        for (a, b) in skin.iter().zip(&lbs) {
            let d = dot(sub(*a, *b), sub(*a, *b)).sqrt();
            maxd = maxd.max(d);
            sumd += f64::from(d * d);
        }
        let rmsd = (sumd / skin.len().max(1) as f64).sqrt();
        let sim_s = t0.elapsed().as_secs_f32();
        let spec = protocol_pose(genny.asset(), (shot.pose_at)(shot.end_frame)).scaled(blend(shot.end_frame));

        let dir = args.out.join(&shot.name);
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        fs::write(dir.join("pose.json"), spec.to_json()).map_err(|e| e.to_string())?;
        let vs = views();
        let (tw, th) = (w as u32 / 2, h as u32 / 2);
        let mut sheet = image::RgbaImage::from_pixel(tw * vs.len() as u32, th * 3, image::Rgba([54, 58, 68, 255]));
        for (row, (label, sk)) in [("lbs", &lbs), ("solved", &embedded), ("genny", &skin)].into_iter().enumerate() {
            for (col, v) in vs.iter().enumerate() {
                let px = render_clay(sk, &tris, v, target, ortho_w, w, h);
                let img = image::RgbaImage::from_raw(w as u32, h as u32, px).ok_or("image")?;
                if label == "genny" {
                    img.save(dir.join(format!("{}.png", v.name))).map_err(|e| e.to_string())?;
                }
                let small = image::imageops::resize(&img, tw, th, image::imageops::FilterType::Triangle);
                let mut tile = image::RgbaImage::from_pixel(tw, th, image::Rgba([54, 58, 68, 255]));
                image::imageops::overlay(&mut tile, &small, 0, 0);
                image::imageops::overlay(&mut sheet, &tile, (col as u32 * tw) as i64, (row as u32 * th) as i64);
            }
            put_label(&mut sheet, 6, row as u32 * th + 6, label);
        }
        sheet.save(dir.join("contact_sheet.png")).map_err(|e| e.to_string())?;
        write_obj(&dir.join("genny_skin.obj"), &skin, &tris)?;
        eprintln!("{}: {frames} frames, {sim_s:.1} s, genny vs lbs max {:.1} mm rms {:.1} mm, finite={finite}", shot.name, maxd * 1e3, rmsd * 1e3);
        let _ = writeln!(
            receipt,
            "    {{\"shot\": \"{}\", \"end_frame\": {}, \"seconds\": {sim_s:.3}, \"finite\": {finite}, \"genny_vs_lbs_max_mm\": {:.3}, \"genny_vs_lbs_rms_mm\": {:.3}}}{}",
            shot.name,
            shot.end_frame,
            maxd * 1e3,
            rmsd * 1e3,
            if si + 1 < shot_list.len() { "," } else { "" }
        );
    }
    let _ = writeln!(receipt, "  ],\n  \"total_seconds\": {:.3}\n}}", t_all.elapsed().as_secs_f32());
    fs::write(args.out.join("receipt.json"), receipt).map_err(|e| e.to_string())?;
    Ok(())
}
fn write_obj(path: &Path, pos: &[[f32; 3]], tris: &[[u32; 3]]) -> Result<(), String> {
    let mut s = String::with_capacity(pos.len() * 32 + tris.len() * 24);
    for p in pos {
        let _ = writeln!(s, "v {:.5} {:.5} {:.5}", p[0], p[1], p[2]);
    }
    for t in tris {
        let _ = writeln!(s, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1);
    }
    fs::write(path, s).map_err(|e| e.to_string())
}
