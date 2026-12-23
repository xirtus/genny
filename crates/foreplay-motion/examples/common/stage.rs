// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A small sunny stage for people on the CPU: skinned meshes, a tiled floor
//! with footprints, one soft sun shadow and sky light. For motion studies.

use bevy_math::{Vec2, Vec3};

pub struct Actor<'a> {
    pub positions: &'a [[f32; 3]],
    pub triangles: &'a [[u32; 3]],
    /// Linear RGB per vertex.
    pub colors: &'a [[f32; 3]],
}

pub struct Footprint {
    pub p: Vec3,
    pub yaw: f32,
    pub color: Vec3,
    pub alpha: f32,
}

pub struct View {
    pub eye: Vec3,
    pub target: Vec3,
    pub fov_y: f32,
}

const SHADOW: usize = 1024;
const SUN: Vec3 = Vec3::new(0.52, 0.78, 0.35);

/// Three screen points -> covered pixels with barycentrics.
fn raster(p: [Vec2; 3], w: usize, rows: std::ops::Range<usize>, mut hit: impl FnMut(usize, usize, [f32; 3])) {
    let area = (p[1] - p[0]).perp_dot(p[2] - p[0]);
    if area.abs() < 1e-9 {
        return;
    }
    let lo = p[0].min(p[1]).min(p[2]).floor().max(Vec2::ZERO);
    let hi = p[0].max(p[1]).max(p[2]).ceil();
    let (x1, y1) = ((hi.x.max(0.0) as usize).min(w), (hi.y.max(0.0) as usize).min(rows.end));
    for y in (lo.y as usize).max(rows.start)..y1 {
        for x in lo.x as usize..x1 {
            let q = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
            let b0 = (p[1] - q).perp_dot(p[2] - q) / area;
            let b1 = (p[2] - q).perp_dot(p[0] - q) / area;
            let b2 = 1.0 - b0 - b1;
            if b0 >= 0.0 && b1 >= 0.0 && b2 >= 0.0 {
                hit(x, y, [b0, b1, b2]);
            }
        }
    }
}

struct ShadowMap {
    depth: Vec<f32>,
    center: Vec3,
    x: Vec3,
    y: Vec3,
    half: f32,
}

impl ShadowMap {
    fn new(actor: &Actor, center: Vec3) -> Self {
        let sun = SUN.normalize();
        let x = sun.cross(Vec3::Y).normalize();
        // One person fits the small map; a group needs a wider, softer one.
        let far = actor.positions.iter().map(|p| Vec3::from(*p).distance(center)).fold(0.0, f32::max);
        let half = if far > 2.2 { far } else { 1.5 };
        let mut m = Self { depth: vec![f32::NEG_INFINITY; SHADOW * SHADOW], center, x, y: x.cross(sun), half };
        let p: Vec<Vec3> = actor.positions.iter().map(|p| m.project(Vec3::from(*p))).collect();
        for t in actor.triangles {
            let v = t.map(|i| p[i as usize]);
            raster(v.map(|v| v.truncate()), SHADOW, 0..SHADOW, |x, y, b| {
                let d = b[0] * v[0].z + b[1] * v[1].z + b[2] * v[2].z;
                let c = &mut m.depth[y * SHADOW + x];
                *c = c.max(d);
            });
        }
        m
    }

    /// Map pixel and height towards the sun.
    fn project(&self, p: Vec3) -> Vec3 {
        let d = p - self.center;
        let s = SHADOW as f32 * 0.5;
        Vec3::new(s + d.dot(self.x) / self.half * s, s + d.dot(self.y) / self.half * s, d.dot(SUN.normalize()))
    }

    /// 1 = lit. Wider blur where the blocker is far (real sun softness).
    fn lit(&self, p: Vec3, bias: f32) -> f32 {
        const DISK: [Vec2; 12] = [
            Vec2::new(-0.33, -0.84), Vec2::new(0.52, -0.77), Vec2::new(-0.70, -0.46), Vec2::new(0.20, -0.33),
            Vec2::new(0.96, -0.19), Vec2::new(-0.24, -0.04), Vec2::new(-0.84, 0.21), Vec2::new(0.44, 0.24),
            Vec2::new(-0.32, 0.57), Vec2::new(0.79, 0.52), Vec2::new(0.19, 0.79), Vec2::new(-0.61, 0.76),
        ];
        let q = self.project(p);
        let at = |o: Vec2| {
            let (x, y) = (q.x + o.x, q.y + o.y);
            if x < 0.0 || y < 0.0 || x >= SHADOW as f32 || y >= SHADOW as f32 {
                return f32::NEG_INFINITY;
            }
            self.depth[y as usize * SHADOW + x as usize]
        };
        let (mut gap, mut n) = (0.0, 0.0);
        for d in DISK {
            let b = at(d * 9.0) - q.z;
            if b > bias {
                gap += b;
                n += 1.0;
            }
        }
        if n == 0.0 {
            return 1.0;
        }
        let r = (1.5 + gap / n * 9.0).min(12.0);
        DISK.iter().filter(|d| at(**d * r) - q.z <= bias).count() as f32 / DISK.len() as f32
    }
}

#[derive(Clone, Copy)]
struct Texel {
    z: f32,
    n: Vec3,
    c: Vec3,
}

/// Render one view into `rgb` (`w * h * 3` bytes), 2x2 samples per pixel.
pub fn render(rgb: &mut [u8], w: usize, h: usize, view: &View, actor: &Actor, prints: &[Footprint]) {
    let (sw, sh) = (w * 2, h * 2);
    let fwd = (view.target - view.eye).normalize();
    let right = fwd.cross(Vec3::Y).normalize();
    let up = right.cross(fwd);
    let k = sh as f32 * 0.5 / (view.fov_y * 0.5).tan();
    let mut nrm = vec![Vec3::ZERO; actor.positions.len()];
    let at = |i: u32| Vec3::from(actor.positions[i as usize]);
    for t in actor.triangles {
        let n = (at(t[1]) - at(t[0])).cross(at(t[2]) - at(t[0]));
        t.iter().for_each(|&i| nrm[i as usize] += n);
    }
    nrm.iter_mut().for_each(|n| *n = n.normalize_or_zero());
    let screen: Vec<Vec3> = actor
        .positions
        .iter()
        .map(|p| {
            let d = Vec3::from(*p) - view.eye;
            let z = d.dot(fwd).max(0.05);
            Vec3::new(sw as f32 * 0.5 + d.dot(right) / z * k, sh as f32 * 0.5 - d.dot(up) / z * k, 1.0 / z)
        })
        .collect();
    let mid = actor.positions.iter().fold(Vec3::ZERO, |a, p| a + Vec3::from(*p)) / actor.positions.len() as f32;
    let shadow = ShadowMap::new(actor, mid);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let rows_per = h.div_ceil(threads * 2);
    let (nrm, screen, shadow) = (&nrm, &screen, &shadow);
    let jobs = std::sync::Mutex::new(rgb.chunks_mut(rows_per * w * 3).enumerate());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let Some((job, chunk)) = jobs.lock().unwrap().next() else { break };
                    let y0 = job * rows_per * 2;
                    let rows = chunk.len() / (w * 3);
                    let mut buf = vec![Texel { z: 0.0, n: Vec3::ZERO, c: Vec3::ZERO }; sw * rows * 2];
                    for t in actor.triangles {
                        let i = t.map(|i| i as usize);
                        let v = i.map(|i| screen[i]);
                        raster(v.map(|v| v.truncate()), sw, y0..y0 + rows * 2, |x, y, b| {
                            let z = b[0] * v[0].z + b[1] * v[1].z + b[2] * v[2].z;
                            let t = &mut buf[(y - y0) * sw + x];
                            if z > t.z {
                                let mix = |f: &dyn Fn(usize) -> Vec3| f(i[0]) * b[0] + f(i[1]) * b[1] + f(i[2]) * b[2];
                                *t = Texel { z, n: mix(&|i| nrm[i]), c: mix(&|i| Vec3::from(actor.colors[i])) };
                            }
                        });
                    }
                    for y in 0..rows {
                        for x in 0..w {
                            let mut c = Vec3::ZERO;
                            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                                let (px, py) = (x * 2 + dx, y * 2 + dy);
                                let sx = (px as f32 + 0.5 - sw as f32 * 0.5) / k;
                                let sy = (sh as f32 * 0.5 - (y0 + py) as f32 - 0.5) / k;
                                c += shade(view.eye, fwd + right * sx + up * sy, &buf[py * sw + px], shadow, prints, mid);
                            }
                            let c = (c * 0.25 * 1.05).clamp(Vec3::ZERO, Vec3::splat(8.0));
                            // Soft shoulder, then sRGB.
                            let c = c * (Vec3::ONE + c * 0.12) / (Vec3::ONE + c * 0.45);
                            for (o, v) in chunk[(y * w + x) * 3..][..3].iter_mut().zip(c.to_array()) {
                                *o = (v.powf(1.0 / 2.2) * 255.0).min(255.0) as u8;
                            }
                        }
                    }
                }
            });
        }
    });
}

/// `ray` has length 1 along the view direction, so depth = its scale.
fn shade(eye: Vec3, ray: Vec3, t: &Texel, shadow: &ShadowMap, prints: &[Footprint], mid: Vec3) -> Vec3 {
    let sun = SUN.normalize();
    let sun_c = Vec3::new(1.55, 1.42, 1.22);
    let sky_c = Vec3::new(0.42, 0.52, 0.66);
    let horizon = Vec3::new(0.74, 0.82, 0.90);
    let rd = ray.normalize();
    let floor_t = if rd.y < -1e-4 { -eye.y / ray.y } else { f32::INFINITY };
    if t.z > 0.0 && 1.0 / t.z < floor_t + 0.02 {
        let p = eye + ray / t.z;
        let n = t.n.normalize_or(Vec3::Y);
        let lit = if n.dot(sun) > 0.0 { shadow.lit(p + n * 0.008, 0.012) } else { 0.0 };
        // Wrapped sun with a red edge reads as skin and cloth, not plastic.
        let d = n.dot(sun);
        let wrap = Vec3::new(0.28, 0.12, 0.08);
        let sun_d = ((Vec3::splat(d) + wrap) / (Vec3::ONE + wrap)).max(Vec3::ZERO) * (lit * 0.85 + 0.15 * (d < 0.15) as u8 as f32);
        let ao = 0.55 + 0.45 * (p.y / 0.5).clamp(0.0, 1.0);
        let bounce = Vec3::new(0.30, 0.27, 0.24) * (0.5 - 0.5 * n.y);
        let h = (sun - rd).normalize();
        let spec = n.dot(h).max(0.0).powf(38.0) * 0.16 * lit;
        let rim = (1.0 - n.dot(-rd).max(0.0)).powi(4) * 0.18;
        return t.c * (sun_c * sun_d + (sky_c * (0.55 + 0.45 * n.y) + bounce) * ao) + sun_c * spec + sky_c * rim * ao;
    }
    if !floor_t.is_finite() {
        return horizon.lerp(Vec3::new(0.30, 0.50, 0.80), rd.y.max(0.0).sqrt());
    }
    let p = eye + ray * floor_t;
    let tile = ((p.x / 0.5).floor() as i32 + (p.z / 0.5).floor() as i32).rem_euclid(2);
    let mut c = if tile == 0 { Vec3::new(0.60, 0.57, 0.52) } else { Vec3::new(0.50, 0.475, 0.44) };
    let line = (p.x - p.x.round()).abs().min((p.z - p.z.round()).abs());
    if line < 0.006 {
        c *= 0.75;
    }
    for f in prints {
        let d = p - f.p;
        if d.x.abs() < 0.2 && d.z.abs() < 0.2 {
            let (s, co) = f.yaw.sin_cos();
            let (x, z) = (d.x * co - d.z * s, d.x * s + d.z * co);
            // Two ovals: ball and heel.
            let oval = |cz: f32, rx: f32, rz: f32| 1.0 - (x / rx).powi(2) - ((z - cz) / rz).powi(2);
            let m = oval(0.10, 0.044, 0.085).max(oval(-0.035, 0.032, 0.05));
            c = c.lerp(f.color, (m * 5.0).clamp(0.0, 1.0) * f.alpha);
        }
    }
    let near = Vec2::new(p.x - mid.x, p.z - mid.z).length();
    let lit = if near < 2.5_f32.max(shadow.half * 1.2) { shadow.lit(p, 0.004) } else { 1.0 };
    let ao = 1.0 - 0.35 * (-(near / 0.35).powi(2)).exp();
    let col = c * (sun_c * sun.y * lit + sky_c * ao);
    let fog = (-(floor_t / 26.0).powi(2)).exp();
    col * fog + horizon * (1.0 - fog)
}
