// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Renders proof sheets for foreplay-people on the CPU (no GPU needed):
//! a crowd lineup (idle and walking) and a face expression sheet.
//!
//! `cargo run --release -p foreplay-people --example people_showcase -- OUT_DIR [N] [SEED]`

use foreplay_people::{Expression, Motion, Person};
use std::time::Instant;

struct Cam {
    right: [f32; 3],
    up: [f32; 3],
    fwd: [f32; 3],
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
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

fn cam(azimuth_deg: f32, elev_deg: f32) -> Cam {
    let (s, c) = azimuth_deg.to_radians().sin_cos();
    let (se, ce) = elev_deg.to_radians().sin_cos();
    let pos = [s * ce, se, c * ce];
    let fwd = [-pos[0], -pos[1], -pos[2]];
    let right = norm(cross(fwd, [0.0, 1.0, 0.0]));
    let up = cross(right, fwd);
    Cam { right, up, fwd }
}

struct Canvas {
    w: usize,
    h: usize,
    z: Vec<f32>,
    rgb: Vec<[f32; 3]>,
}

impl Canvas {
    fn new(w: usize, h: usize) -> Self {
        let mut rgb = vec![[0.0; 3]; w * h];
        for y in 0..h {
            let t = y as f32 / h as f32;
            for x in 0..w {
                rgb[y * w + x] = [0.20 - 0.08 * t, 0.21 - 0.08 * t, 0.24 - 0.08 * t];
            }
        }
        Canvas {
            w,
            h,
            z: vec![f32::INFINITY; w * h],
            rgb,
        }
    }

    /// Ortho draw: `scale` px per metre, `origin` = pixel of world `target`.
    #[allow(clippy::too_many_arguments)]
    fn draw(
        &mut self,
        pos: &[[f32; 3]],
        tris: &[[u32; 3]],
        cam: &Cam,
        target: [f32; 3],
        origin: [f32; 2],
        scale: f32,
        colors: &[[f32; 3]],
    ) {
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
        let proj: Vec<[f32; 3]> = pos
            .iter()
            .map(|p| {
                let d = sub(*p, target);
                [
                    origin[0] + dot(d, cam.right) * scale,
                    origin[1] - dot(d, cam.up) * scale,
                    dot(d, cam.fwd),
                ]
            })
            .collect();
        let key = norm([0.45, 0.65, 0.6]);
        let fill = norm([-0.6, 0.2, 0.5]);
        let eye = [-cam.fwd[0], -cam.fwd[1], -cam.fwd[2]];
        let (w, h) = (self.w, self.h);
        for t in tris {
            let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
            let (p0, p1, p2) = (proj[i0], proj[i1], proj[i2]);
            let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
            if area.abs() < 1e-9 {
                continue;
            }
            let minx = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as isize;
            let maxx = (p0[0].max(p1[0]).max(p2[0]).ceil() as isize).min(w as isize - 1);
            let miny = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as isize;
            let maxy = (p0[1].max(p1[1]).max(p2[1]).ceil() as isize).min(h as isize - 1);
            for y in miny..=maxy {
                for x in minx..=maxx {
                    let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                    let w0 = ((p1[0] - px) * (p2[1] - py) - (p1[1] - py) * (p2[0] - px)) / area;
                    let w1 = ((p2[0] - px) * (p0[1] - py) - (p2[1] - py) * (p0[0] - px)) / area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                        continue;
                    }
                    let z = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                    let idx = y as usize * w + x as usize;
                    if z >= self.z[idx] {
                        continue;
                    }
                    self.z[idx] = z;
                    let mut n = [0.0; 3];
                    for k in 0..3 {
                        n[k] = w0 * nrm[i0][k] + w1 * nrm[i1][k] + w2 * nrm[i2][k];
                    }
                    let mut albedo = [0.0f32; 3];
                    for k in 0..3 {
                        albedo[k] = w0 * colors[i0][k] + w1 * colors[i1][k] + w2 * colors[i2][k];
                    }
                    let mut n = norm(n);
                    if dot(n, eye) < 0.0 {
                        n = [-n[0], -n[1], -n[2]];
                    }
                    // Wrapped diffuse (cheap subsurface look) + soft spec.
                    let wrap = |l: [f32; 3]| ((dot(n, l) + 0.35) / 1.35).max(0.0);
                    let k = wrap(key);
                    let f = wrap(fill) * 0.35;
                    let hv = norm([key[0] + eye[0], key[1] + eye[1], key[2] + eye[2]]);
                    let spec = dot(n, hv).max(0.0).powf(40.0) * 0.08;
                    let rim = (1.0 - dot(n, eye).max(0.0)).powf(4.0) * 0.15;
                    let sss: [f32; 3] = [1.0, 0.82, 0.75];
                    let mut c = [0.0; 3];
                    for ch in 0..3 {
                        c[ch] = albedo[ch] * (0.12 + 1.1 * k * sss[ch].powf(1.0 - k) + f)
                            + spec
                            + rim * albedo[ch];
                    }
                    self.rgb[idx] = c;
                }
            }
        }
    }

    fn save(&self, path: &std::path::Path) {
        let mut img = image::RgbImage::new(self.w as u32, self.h as u32);
        for (i, c) in self.rgb.iter().enumerate() {
            let f = |v: f32| {
                ((v.max(0.0) / (1.0 + v.max(0.0) * 0.15)).powf(1.0 / 2.2) * 255.0).min(255.0) as u8
            };
            img.put_pixel(
                (i % self.w) as u32,
                (i / self.w) as u32,
                image::Rgb([f(c[0]), f(c[1]), f(c[2])]),
            );
        }
        img.save(path).expect("save png");
        println!("wrote {}", path.display());
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = std::path::PathBuf::from(args.get(1).cloned().unwrap_or_else(|| "people-out".into()));
    let n: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10);
    let seed: u64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(7);
    std::fs::create_dir_all(&out).expect("out dir");

    let t0 = Instant::now();
    let crowd = Person::crowd(n, seed).expect("crowd");
    let build_ms = t0.elapsed().as_secs_f32() * 1000.0;
    println!(
        "built {n} people in {build_ms:.0} ms ({:.1} ms each)",
        build_ms / n as f32
    );
    for (i, p) in crowd.iter().enumerate() {
        println!(
            "  #{i}: sex {:.2} height {:.2} m mass {:.1} kg (asked {:?}) fat {:.2} tone {:.2}",
            p.recipe.sex,
            p.height_m,
            p.mass_kg,
            p.recipe.mass_kg.map(|m| (m * 10.0).round() / 10.0),
            p.recipe.body_fat,
            p.recipe.skin_tone
        );
    }

    // Lineups: idle and walking, 3/4 view.
    for (name, motion, tm) in [
        ("lineup_idle", Motion::Idle, 0.0f32),
        ("lineup_walk", Motion::Walk, 0.2),
    ] {
        let spacing = 0.75f32;
        let scale = 260.0;
        let w = ((n as f32 * spacing + 0.6) * scale) as usize;
        let h = (2.25 * scale) as usize;
        let mut cv = Canvas::new(w, h);
        let c = cam(20.0, 6.0);
        let t1 = Instant::now();
        // Draw back to front is unnecessary (z-buffer), offsets along camera right.
        for (i, p) in crowd.iter().enumerate() {
            let skin = p.animate(motion, tm + i as f32 * 0.13).expect("pose");
            let x = (i as f32 + 0.5) * spacing * scale + 0.3 * scale;
            cv.draw(
                &skin,
                p.triangles(),
                &c,
                [0.0, 0.0, 0.0],
                [x, h as f32 - 0.12 * scale],
                scale,
                &p.vertex_colors(),
            );
        }
        println!(
            "{name}: posed+drawn in {:.0} ms",
            t1.elapsed().as_secs_f32() * 1000.0
        );
        cv.save(&out.join(format!("{name}.png")));
    }

    // Face sheet: two people x all expressions, close front 3/4.
    // Rows: three women, then three men.
    let faces: Vec<Person> = (0..6u64)
        .map(|k| {
            let mut r = foreplay_people::PersonRecipe::random(seed.wrapping_add(100 + k));
            r.sex = if k < 3 { 0.0 } else { 1.0 };
            r.height_m = if k < 3 { 1.65 } else { 1.78 };
            Person::new(&r).expect("face person")
        })
        .collect();
    let ex = Expression::ALL;
    let cell = 300usize;
    let mut cv = Canvas::new(cell * ex.len(), cell * faces.len());
    let c = cam(18.0, 4.0);
    let scale = cell as f32 / 0.30;
    for (row, p0) in faces.iter().enumerate() {
        let mut p = p0.clone();
        let rest = p.animate(Motion::Idle, 0.0).expect("pose");
        // Head centre: average of the topmost 4% of vertices' y, front-ish.
        let top = rest.iter().map(|v| v[1]).fold(f32::MIN, f32::max);
        let target = [0.0, top - 0.12, 0.0];
        let neck = target;
        for (col, e) in ex.iter().enumerate() {
            p.set_face(&e.muscles());
            let skin = p.animate(Motion::Idle, 0.0).expect("pose");
            let mut cell_cv = Canvas::new(cell, cell);
            let hx = skin
                .iter()
                .filter(|v| v[1] > top - 0.25)
                .fold([0.0f32; 3], |a, v| [a[0] + v[0], a[1], a[2] + v[2]]);
            let cnt = skin.iter().filter(|v| v[1] > top - 0.25).count().max(1) as f32;
            let t = [hx[0] / cnt, neck[1], hx[2] / cnt];
            cell_cv.draw(
                &skin,
                p.triangles(),
                &c,
                t,
                [cell as f32 * 0.5, cell as f32 * 0.5],
                scale,
                &p.vertex_colors(),
            );
            for y in 0..cell {
                for x in 0..cell {
                    cv.rgb[(row * cell + y) * cv.w + col * cell + x] = cell_cv.rgb[y * cell + x];
                }
            }
        }
    }
    cv.save(&out.join("faces_expressions.png"));
    println!(
        "expression columns: {}",
        ex.iter().map(|e| e.name()).collect::<Vec<_>>().join(", ")
    );
}
