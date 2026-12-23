// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Fit our procedural body to a body model and write a preset.
//!
//! Most people run `python3 scripts/people/fit_body.py` instead, which reads
//! any format (OBJ, glTF, GLB, FBX, PLY, STL) and calls this.
//!
//! ```text
//! cargo run --release -p foreplay-people --example fit_body -- MODEL.obj|MODEL.fpm OUT_DIR
//!     [--name NAME] [--sex woman|man|0..1] [--height METRES] [--fat 0.25]
//!     [--wrap] [--keep-head] [--keep-feet] [--reach-m M] [--rounds LIST|N]
//!     [--min-cos C] [--along-normal A] [--face] [--face-warp]
//! ```
//!
//! `--wrap` also lays our body onto the model's skin
//! ([`foreplay_people::body_wrap`]) and writes `OUT_DIR/NAME.fpwrap` and
//! `OUT_DIR/NAME-wrap-compare.png`. A wrap is close to a copy of the
//! model's shape: only wrap your own, CC0 or permitted adult models.
//!
//! `--face` also reads the face ([`foreplay_people::face_fit`]) and writes the whole person,
//! body and face, to `OUT_DIR/NAME.fpperson`. `--face-warp` layers a bounded dense residual
//! warp onto `OUT_DIR/NAME.fpfacewarp`. When `--face` and `--wrap` are both passed in one
//! run, `keep_head` is enabled automatically and the wrap is computed on top of the fitted
//! face person so outputs compose cleanly without overwriting each other.
//!
//! Writes `OUT_DIR/NAME.fpbody` (the preset), `OUT_DIR/NAME-compare.png`
//! (the model and our body side by side, front, side and back, and both outlines
//! on top of each other), `OUT_DIR/NAME-report.txt`, `OUT_DIR/NAME-report.json`
//! (including a non-breaking `physiology` profile), and `OUT_DIR/NAME-physiology.json`.

use foreplay_anatomy::landmarks::{LANDMARK_DEFS, LandmarkId};
use foreplay_anatomy::soa::fixed_name_str;
use foreplay_people::BodyArea;
use foreplay_people::body_fit::{BodyFit, FitMesh, FitOptions, Profile, fit, read_fpm, read_obj};
use foreplay_people::body_wrap::{WrapOptions, silhouette_iou, wrap, wrap_person, write_wrap};
use foreplay_people::face_fit::{FaceOptions, Likeness, fit_face, fit_face_warp};
use foreplay_people::Person;
use image::{Rgb, RgbImage};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Instant;

const PELVIS_BONES: &[&str] = &[
    "sacrum",
    "coccyx",
    "ilium.L",
    "ilium.R",
    "ischium.L",
    "ischium.R",
    "pubis.L",
    "pubis.R",
    "femur.L",
    "femur.R",
];

const PELVIS_LANDMARKS: &[LandmarkId] = &[
    LandmarkId::SacrumDorsum,
    LandmarkId::Coccyx,
    LandmarkId::IliacCrest,
    LandmarkId::AnteriorSuperiorIliacSpine,
    LandmarkId::PosteriorSuperiorIliacSpine,
    LandmarkId::AnteriorInferiorIliacSpine,
    LandmarkId::GlutealSurfaceIlium,
    LandmarkId::PubicCrest,
    LandmarkId::IschialTuberosity,
    LandmarkId::GreaterTrochanter,
];

fn main() {
    if let Err(e) = run() {
        eprintln!("fit_body: {e}");
        std::process::exit(1);
    }
}

fn parse_rounds(spec: &str) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("--rounds cannot be empty".into());
    }
    if !trimmed.contains(',') {
        if let Ok(count) = trimmed.parse::<usize>() {
            if count == 0 || count > 64 {
                return Err("--rounds count must be in 1..=64".into());
            }
            if count == 1 {
                return Ok(vec![40.0]);
            }
            let start = 40.0f32;
            let end = 0.3f32;
            return Ok((0..count)
                .map(|i| {
                    let t = i as f32 / (count - 1) as f32;
                    start * (end / start).powf(t)
                })
                .collect());
        }
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let v: f32 = part.trim().parse()?;
        if !v.is_finite() || v <= 0.0 {
            return Err(format!("invalid --rounds stiffness value: {part}").into());
        }
        out.push(v);
    }
    if out.is_empty() {
        return Err("--rounds cannot be empty".into());
    }
    Ok(out)
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut pos = Vec::new();
    let mut opt = FitOptions::default();
    let mut wrap_opt = WrapOptions::default();
    let mut name = None;
    let mut do_wrap = false;
    let mut do_face = false;
    let mut do_face_warp = false;
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let val = || args.get(i + 1).cloned().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--name" => name = Some(val()?),
            "--sex" => {
                opt.sex = Some(match val()?.as_str() {
                    "woman" | "female" | "f" => 0.0,
                    "man" | "male" | "m" => 1.0,
                    v => v.parse()?,
                })
            }
            "--height" => opt.height_m = Some(val()?.parse()?),
            "--fat" => opt.body_fat = val()?.parse()?,
            "--threads" => opt.threads = val()?.parse()?,
            "--reach-m" => {
                let v: f32 = val()?.parse()?;
                if !v.is_finite() || v <= 0.0 {
                    return Err("--reach-m must be a positive number".into());
                }
                wrap_opt.reach_m = v;
            }
            "--rounds" => wrap_opt.rounds = parse_rounds(&val()?)?,
            "--min-cos" => {
                let v: f32 = val()?.parse()?;
                if !v.is_finite() || !(-1.0..=1.0).contains(&v) {
                    return Err("--min-cos must be in -1..=1".into());
                }
                wrap_opt.min_cos = v;
            }
            "--along-normal" => {
                let v: f32 = val()?.parse()?;
                if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                    return Err("--along-normal must be in 0..=1".into());
                }
                wrap_opt.along_normal = v;
            }
            "--keep-head" => {
                wrap_opt.keep_head = true;
                i += 1;
                continue;
            }
            "--keep-feet" => {
                wrap_opt.keep_feet = true;
                i += 1;
                continue;
            }
            "--face" => {
                do_face = true;
                i += 1;
                continue;
            }
            "--face-warp" => {
                do_face = true;
                do_face_warp = true;
                i += 1;
                continue;
            }
            "--wrap" => {
                do_wrap = true;
                i += 1;
                continue;
            }
            _ => {
                pos.push(a.clone());
                i += 1;
                continue;
            }
        }
        i += 2;
    }
    if pos.len() != 2 {
        return Err("usage: fit_body MODEL.obj|MODEL.fpm OUT_DIR [--name N] [--sex woman|man] [--height M] [--fat F] [--wrap] [--keep-head] [--keep-feet] [--reach-m M] [--rounds LIST|N] [--min-cos C] [--along-normal A] [--face] [--face-warp]".into());
    }
    let input = PathBuf::from(&pos[0]);
    let out = PathBuf::from(&pos[1]);
    std::fs::create_dir_all(&out)?;
    let name = name.unwrap_or_else(|| {
        input
            .file_stem()
            .map_or("body".into(), |s| s.to_string_lossy().into_owned())
    });
    let bytes = std::fs::read(&input)?;
    let mesh: FitMesh = if bytes.starts_with(b"FPM1") {
        read_fpm(&bytes)?
    } else {
        read_obj(&String::from_utf8_lossy(&bytes))
    };
    let t = Instant::now();
    let mut f = fit(&mesh, &opt)?;
    f.preset.name = name.clone();
    let secs = t.elapsed().as_secs_f32();
    std::fs::write(out.join(format!("{name}.fpbody")), f.preset.to_text())?;
    let report = report(&f, secs);
    std::fs::write(out.join(format!("{name}-report.txt")), &report)?;
    picture(&f).save(out.join(format!("{name}-compare.png")))?;
    print!("{report}");
    println!("wrote {}", out.join(format!("{name}.fpbody")).display());

    // Compose face + optional face_warp first so wrap runs cleanly on top of it
    // without overwriting outputs or fighting a mismatched default face.
    let mut composed_person: Option<Person> = None;
    let mut composed_likeness: Option<Likeness> = None;
    let mut applied_face_warp = None;
    if do_face {
        let t = Instant::now();
        let face = fit_face(&f, &FaceOptions::default())?;
        println!(
            "face: {:.2} mm from the model with the average face, {:.2} mm with its own; head {:.0} % of ours ({:.1} s){}",
            face.before_mm,
            face.after_mm,
            100.0 * face.size,
            t.elapsed().as_secs_f32(),
            if face.unusual > 1.5 { "\n  this face is far from real ones, so the likeness is loose" } else { "" }
        );
        let likeness = Likeness::new(&f.preset, &face);
        let path = out.join(format!("{name}.fpperson"));
        std::fs::write(&path, likeness.to_text())?;
        println!("wrote {}", path.display());
        let mut person = likeness.person(1)?;
        if do_face_warp {
            let t = Instant::now();
            let (fw, before_mm, after_mm) = fit_face_warp(&f, &person, 0.015)?;
            let fw_path = out.join(format!("{name}.fpfacewarp"));
            std::fs::write(&fw_path, fw.to_bytes())?;
            fw.apply(&mut person)?;
            println!(
                "face_warp: {:.2} mm before, {:.2} mm after ({} vertices, {:.1} s)",
                before_mm,
                after_mm,
                fw.index.len(),
                t.elapsed().as_secs_f32()
            );
            println!("wrote {}", fw_path.display());
            applied_face_warp = Some(fw);
        }
        composed_likeness = Some(likeness);
        composed_person = Some(person);
    }

    let anchor_person = match composed_person.as_ref() {
        Some(p) => p.clone(),
        None => f.preset.person(1)?,
    };
    let phys_json = physiology_json(&f, &anchor_person);
    let phys_path = out.join(format!("{name}-physiology.json"));
    std::fs::write(&phys_path, format!("{phys_json}\n"))?;
    std::fs::write(out.join(format!("{name}-report.json")), json(&f, &phys_json))?;
    println!("wrote {}", phys_path.display());

    if do_wrap {
        println!(
            "wrap: this copies the model's own shape; only wrap your own, CC0 or permitted adult models"
        );
        if do_face && !wrap_opt.keep_head {
            wrap_opt.keep_head = true;
            println!("wrap: enabling --keep-head automatically to preserve fitted face");
        }
        let t = Instant::now();
        let w = match composed_person.as_ref() {
            Some(p) => wrap_person(&f, p, &wrap_opt)?,
            None => wrap(&f, &wrap_opt)?,
        };
        let path = out.join(format!("{name}.fpwrap"));
        std::fs::write(&path, write_wrap(&w.offsets))?;
        let prof = Profile::measure(&w.wrapped.positions, &w.wrapped.triangles);
        let r = prof.residuals(&f.source_profile);
        let rms = (r.iter().map(|e| e * e).sum::<f32>() / r.len().max(1) as f32).sqrt();
        let iou_before = silhouette_iou(&w.unwrapped, &f.source, 0.002);
        let iou_after = silhouette_iou(&w.wrapped, &f.source, 0.002);
        let mut s = String::new();
        let _ = writeln!(s, "Wrap ({:.1} s):", t.elapsed().as_secs_f32());
        let _ = writeln!(
            s,
            "  options: keep_head={}, keep_hands={}, keep_feet={}, reach_m={:.4}, min_cos={:.3}, along_normal={:.3}, rounds={:?}",
            wrap_opt.keep_head,
            wrap_opt.keep_hands,
            wrap_opt.keep_feet,
            wrap_opt.reach_m,
            wrap_opt.min_cos,
            wrap_opt.along_normal,
            wrap_opt.rounds
        );
        let _ = writeln!(
            s,
            "  our skin to the model's: {:.1} mm average before, {:.1} mm after",
            w.before_mm, w.after_mm
        );
        let _ = writeln!(
            s,
            "  the model's skin to ours: {:.1} mm before, {:.1} mm after",
            w.back_before_mm, w.back_after_mm
        );
        let _ = writeln!(
            s,
            "  silhouette IoU (7 views, 2 mm): mean {:.5} -> {:.5}, min {:.5} -> {:.5}",
            iou_before.mean, iou_after.mean, iou_before.min, iou_after.min
        );
        let _ = writeln!(s, "  tape rms: {:.2} cm before, {rms:.2} cm after", f.rms_cm);
        let _ = writeln!(s, "  held smooth between the legs: {} vertices", w.held_smooth);
        let _ = writeln!(s, "  tape            model  sliders  wrapped (cm)");
        for (((n, a), (_, b)), (_, c)) in f
            .source_profile
            .tape
            .iter()
            .zip(&f.fitted_profile.tape)
            .zip(&prof.tape)
        {
            let _ = writeln!(s, "    {n:<14}{a:>6.1}  {b:>6.1}  {c:>6.1}");
        }
        // Played back: the composed person (or preset) with its wrap, rebuilt and posed.
        {
            let person = if let Some(likeness) = composed_likeness.as_ref() {
                let mut l = likeness.clone();
                l.body.wrap = None;
                let mut p = l.person(1)?;
                if let Some(fw) = applied_face_warp.as_ref() {
                    fw.apply(&mut p)?;
                }
                p.add_rest_offsets(&w.offsets);
                p
            } else {
                let mut p = f.preset.clone();
                p.wrap = Some(std::sync::Arc::new(w.offsets.clone()));
                p.person(1)?
            };
            let back = person.pose(&w.pose)?;
            let mut worst = 0.0f32;
            let mut sum = 0.0f32;
            for (a, b) in back.iter().zip(&w.wrapped.positions) {
                let d = ((0..3).map(|k| (a[k] + f.shift[k] - b[k]).powi(2)).sum::<f32>()).sqrt();
                worst = worst.max(d);
                sum += d;
            }
            let _ = writeln!(
                s,
                "  rebuilt from the preset: {:.2} mm average from the wrap, {:.1} mm at most",
                1000.0 * sum / back.len() as f32,
                1000.0 * worst
            );
            let mut big: Vec<f32> = w
                .offsets
                .iter()
                .map(|o| 1000.0 * (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]).sqrt())
                .collect();
            big.sort_by(f32::total_cmp);
            let q = |t: f32| big[((big.len() - 1) as f32 * t) as usize];
            let _ = writeln!(
                s,
                "  offsets (mm): median {:.1}, 95% {:.1}, 99% {:.1}, max {:.1}",
                q(0.5),
                q(0.95),
                q(0.99),
                q(1.0)
            );
        }
        print!("{s}");
        std::fs::write(out.join(format!("{name}-wrap-report.txt")), &s)?;
        let mut g = f.clone();
        g.fitted = w.wrapped;
        g.fitted_profile = prof;
        picture(&g).save(out.join(format!("{name}-wrap-compare.png")))?;
        println!("wrote {}", path.display());
    }
    Ok(())
}

fn report(f: &BodyFit, secs: f32) -> String {
    let p = &f.preset;
    let mut s = String::new();
    let _ = writeln!(s, "Body fit: {}", p.name);
    let _ = writeln!(
        s,
        "  model stood up: up was {}, facing {}, {} units per metre{}",
        f.alignment.up,
        f.alignment.facing,
        f.alignment.units_per_metre,
        if f.alignment.facing_from_feet {
            ""
        } else {
            " (facing guessed from the hips: check the picture)"
        }
    );
    let _ = writeln!(
        s,
        "  pose: arms {:.0} deg below level, legs {:.0} deg apart",
        f.source_profile.arm_drop_deg, f.source_profile.leg_spread_deg
    );
    let _ = writeln!(
        s,
        "  closeness: {:.2} cm average tape difference (average body of that height: {:.2} cm); {} bodies built in {:.1} s",
        f.rms_cm, f.start_rms_cm, f.builds, secs
    );
    let _ = writeln!(
        s,
        "  sex {:.2} (0 woman .. 1 man), height {:.3} m, mass {:.1} kg",
        p.sex, p.height_m, p.mass_kg
    );
    let _ = writeln!(s, "  tape            model    ours   (cm)");
    for ((n, a), (_, b)) in f.source_profile.tape.iter().zip(&f.fitted_profile.tape) {
        if *a <= 0.0 {
            continue;
        }
        let _ = writeln!(s, "    {n:<14}{a:>6.1}  {b:>6.1}");
    }
    let _ = writeln!(
        s,
        "  where our body can't follow (cm, average difference per region):"
    );
    for (n, g) in &f.gaps {
        let _ = writeln!(
            s,
            "    {n:<20}{g:>6.2}{}",
            if *g > 1.0 {
                "   <- beyond our controls"
            } else {
                ""
            }
        );
    }
    if !f.at_limit.is_empty() {
        let _ = writeln!(s, "  at the end of their range: {}", f.at_limit.join(", "));
    }
    let _ = writeln!(s, "  sliders (standard deviations among adults):");
    for a in BodyArea::ALL {
        let v = p.shape.get(a);
        if v.abs() >= 0.05 {
            let _ = writeln!(s, "    {:<14}{v:>+6.2}", a.name());
        }
    }
    s
}

// ------------------------------------------------------------ picture

const H: u32 = 600;

/// Shaded orthographic view: `side` false = from the front, true = from the
/// person's left. Returns colour and a coverage mask.
fn view(m: &FitMesh, side: bool, s: f32, w: u32, tint: [f32; 3]) -> (RgbImage, Vec<bool>) {
    #[allow(non_snake_case)]
    let W = w;
    let to = |v: [f32; 3]| {
        let (u, d) = if side { (-v[2], v[0]) } else { (v[0], v[2]) };
        (W as f32 * 0.5 + u * s, H as f32 * 0.96 - v[1] * s, d)
    };
    let mut img = RgbImage::from_pixel(W, H, Rgb([246, 246, 244]));
    let mut z = vec![f32::MIN; (W * H) as usize];
    let mut nrm = vec![[0.0f32; 3]; (W * H) as usize];
    for t in &m.triangles {
        let [a, b, c] = t.map(|i| m.positions[i as usize]);
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let mut n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
        n = n.map(|x| x / l);
        let (pa, pb, pc) = (to(a), to(b), to(c));
        let x0 = pa.0.min(pb.0).min(pc.0).floor().max(0.0) as i32;
        let x1 = pa.0.max(pb.0).max(pc.0).ceil().min(W as f32 - 1.0) as i32;
        let y0 = pa.1.min(pb.1).min(pc.1).floor().max(0.0) as i32;
        let y1 = pa.1.max(pb.1).max(pc.1).ceil().min(H as f32 - 1.0) as i32;
        let area = (pb.0 - pa.0) * (pc.1 - pa.1) - (pb.1 - pa.1) * (pc.0 - pa.0);
        if area.abs() < 1e-9 {
            continue;
        }
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let w0 = ((pb.0 - px) * (pc.1 - py) - (pb.1 - py) * (pc.0 - px)) / area;
                let w1 = ((pc.0 - px) * (pa.1 - py) - (pc.1 - py) * (pa.0 - px)) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let d = w0 * pa.2 + w1 * pb.2 + w2 * pc.2;
                let k = (y as u32 * W + x as u32) as usize;
                if d > z[k] {
                    z[k] = d;
                    nrm[k] = n;
                }
            }
        }
    }
    // Light from the camera side, up and over the shoulder; both windings.
    let light: [f32; 3] = if side {
        [0.75, 0.5, -0.4]
    } else {
        [0.4, 0.5, 0.75]
    };
    let ll = light.iter().map(|x| x * x).sum::<f32>().sqrt();
    let mut mask = vec![false; (W * H) as usize];
    for k in 0..(W * H) as usize {
        if z[k] > f32::MIN {
            mask[k] = true;
            let n = nrm[k];
            let d = (n[0] * light[0] + n[1] * light[1] + n[2] * light[2]).abs() / ll;
            let v = 0.3 + 0.7 * d;
            let c = tint.map(|t| (255.0 * (t * v).clamp(0.0, 1.0)) as u8);
            img.put_pixel(k as u32 % W, k as u32 / W, Rgb(c));
        }
    }
    (img, mask)
}

fn outline(img: &mut RgbImage, mask: &[bool], colour: [u8; 3]) {
    #[allow(non_snake_case)]
    let W = img.width();
    for y in 1..H - 1 {
        for x in 1..W - 1 {
            let k = (y * W + x) as usize;
            if mask[k]
                && (!mask[k - 1] || !mask[k + 1] || !mask[k - W as usize] || !mask[k + W as usize])
            {
                for (dx, dy) in [(0, 0), (1, 0), (0, 1)] {
                    img.put_pixel(x + dx, y + dy, Rgb(colour));
                }
            }
        }
    }
}

/// Model | ours | outlines: front, side and back rows.
fn picture(f: &BodyFit) -> RgbImage {
    // One scale for all six views, set by height; panels widen for a
    // T-pose's arm span.
    let reach = f
        .source
        .positions
        .iter()
        .chain(&f.fitted.positions)
        .fold(0.0f32, |m, v| m.max(v[0].abs()));
    let h = f.source_profile.height_m.max(f.fitted_profile.height_m);
    let s = H as f32 * 0.92 / h;
    let w = ((2.0 * reach * s / 0.96).ceil() as u32).max(300);
    let mut img = RgbImage::from_pixel(3 * w, 3 * H, Rgb([246, 246, 244]));
    // Turned round for the back row.
    let back = |m: &FitMesh| FitMesh {
        positions: m.positions.iter().map(|v| [-v[0], v[1], -v[2]]).collect(),
        triangles: m.triangles.clone(),
    };
    let (src_back, fit_back) = (back(&f.source), back(&f.fitted));
    for (row, side) in [false, true, false].into_iter().enumerate() {
        let (src, fitted) = if row == 2 { (&src_back, &fit_back) } else { (&f.source, &f.fitted) };
        let (a, ma) = view(src, side, s, w, [0.78, 0.78, 0.78]);
        let (b, mb) = view(fitted, side, s, w, [0.62, 0.74, 0.92]);
        let mut both = RgbImage::from_pixel(w, H, Rgb([255, 255, 255]));
        outline(&mut both, &ma, [40, 40, 40]);
        outline(&mut both, &mb, [30, 110, 230]);
        for (col, im) in [a, b, both].into_iter().enumerate() {
            image::imageops::overlay(
                &mut img,
                &im,
                i64::from(col as u32 * w),
                i64::from(row as u32 * H),
            );
        }
    }
    img
}

/// Baseline physiology defaults matching `foreplay_physiology::Subject`
/// (computed directly so `foreplay-people` stays permissive with zero
/// GPL-3.0-only dependency), plus live `genny-pelvis` anchor verification.
fn physiology_json(f: &BodyFit, person: &Person) -> String {
    let p = &f.preset;
    let sex = p.sex.clamp(0.0, 1.0);
    let h = p.height_m;
    let w = p.mass_kg;
    let fat = p.body_fat.clamp(0.04, 0.55);
    let age_years = 30.0f32;
    let fitness = 0.45f32;
    let area_m2 = 0.202 * w.powf(0.425) * h.powf(0.725);
    let hb_g_dl = 13.6 + 1.6 * sex;
    let blood_man = 0.3669 * h * h * h + 0.032_19 * w + 0.6041;
    let blood_woman = 0.3561 * h * h * h + 0.033_08 * w + 0.1833;
    let blood_volume_l = (blood_woman + (blood_man - blood_woman) * sex)
        * (1.0 + 0.12 * (fitness - 0.45).max(0.0));
    let vo2_max_ml_kg = (30.0 + 34.0 * fitness + 6.0 * (sex - 0.5))
        * (1.0 - 0.006 * (age_years - 30.0).max(0.0));
    let vo2_max_l = vo2_max_ml_kg * w * 1.0e-3;
    let lean = w * (1.0 - fat);
    let vo2_rest_l = (3.9 * lean + 1.0 * (w - lean)) * 1.0e-3;
    let muscle_kg = lean * 0.52;
    let resting_hr_bpm = 76.0 - 26.0 * fitness.clamp(0.0, 1.0);
    let max_hr_bpm = 208.0 - 0.7 * age_years;
    let cardiac_output_rest_l = 3.0 * area_m2;
    let lung_vital_capacity_l = (3.7 + 1.5 * sex) * (h / 1.70).powi(2);

    let bones: HashSet<&str> = person
        .anatomy
        .bone_names()
        .iter()
        .filter_map(|n| fixed_name_str(n))
        .collect();
    let mut bones_present = Vec::new();
    let mut bones_missing = Vec::new();
    for &b in PELVIS_BONES {
        if bones.contains(b) {
            bones_present.push(b);
        } else {
            bones_missing.push(b);
        }
    }

    let landmark_ids: HashSet<u32> = person
        .anatomy
        .landmarks()
        .iter()
        .map(|l| l.landmark_id)
        .collect();
    let mut lm_present = Vec::new();
    let mut lm_missing = Vec::new();
    for &id in PELVIS_LANDMARKS {
        let name = LANDMARK_DEFS[id as usize].name;
        if landmark_ids.contains(&(id as u32)) {
            lm_present.push(name);
        } else {
            lm_missing.push(name);
        }
    }
    let ready = bones_missing.is_empty() && lm_missing.is_empty();
    let qlist = |xs: &[&str]| {
        xs.iter()
            .map(|s| format!("{s:?}"))
            .collect::<Vec<_>>()
            .join(", ")
    };

    format!(
        "{{\"schema\": \"foreplay.physiology-profile.v1\", \"source\": \"foreplay_physiology::Subject defaults\", \"sex\": {sex:.3}, \"height_m\": {h:.3}, \"mass_kg\": {w:.1}, \"body_fat\": {fat:.3}, \"age_years\": {age_years:.1}, \"fitness\": {fitness:.2}, \"body_surface_area_m2\": {area_m2:.3}, \"muscle_kg\": {muscle_kg:.2}, \"resting_hr_bpm\": {resting_hr_bpm:.1}, \"max_hr_bpm\": {max_hr_bpm:.1}, \"vo2_max_ml_kg_min\": {vo2_max_ml_kg:.2}, \"vo2_max_l_min\": {vo2_max_l:.3}, \"vo2_rest_l_min\": {vo2_rest_l:.3}, \"blood_volume_l\": {blood_volume_l:.3}, \"haemoglobin_g_dl\": {hb_g_dl:.2}, \"cardiac_output_rest_l_min\": {cardiac_output_rest_l:.3}, \"lung_vital_capacity_l\": {lung_vital_capacity_l:.3}, \"genny_pelvis_anchors\": {{\"ready\": {ready}, \"bones_present\": [{}], \"bones_missing\": [{}], \"landmarks_present\": [{}], \"landmarks_missing\": [{}]}}}}",
        qlist(&bones_present),
        qlist(&bones_missing),
        qlist(&lm_present),
        qlist(&lm_missing),
    )
}

/// Numbers only, for batch summaries.
fn json(f: &BodyFit, phys_json: &str) -> String {
    let pairs = |v: &[(&str, f32)]| {
        v.iter()
            .map(|(n, x)| format!("{n:?}: {x:.3}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let sliders = BodyArea::ALL
        .iter()
        .map(|a| format!("{:?}: {:.3}", a.name(), f.preset.shape.get(*a)))
        .collect::<Vec<_>>()
        .join(", ");
    let scan = f.preset.scan.map_or(String::new(), |c| {
        c.iter()
            .map(|x| format!("{x:.3}"))
            .collect::<Vec<_>>()
            .join(", ")
    });
    format!(
        "{{\"name\": {:?}, \"sex\": {:.3}, \"height_m\": {:.3}, \"mass_kg\": {:.1}, \"rms_cm\": {:.3}, \"start_rms_cm\": {:.3}, \"model\": {{{}}}, \"ours\": {{{}}}, \"gaps\": {{{}}}, \"at_limit\": [{}], \"sliders\": {{{}}}, \"scan\": [{}], \"physiology\": {phys_json}}}\n",
        f.preset.name,
        f.preset.sex,
        f.preset.height_m,
        f.preset.mass_kg,
        f.rms_cm,
        f.start_rms_cm,
        pairs(&f.source_profile.tape),
        pairs(&f.fitted_profile.tape),
        pairs(&f.gaps),
        f.at_limit
            .iter()
            .map(|s| format!("{s:?}"))
            .collect::<Vec<_>>()
            .join(", "),
        sliders,
        scan
    )
}
