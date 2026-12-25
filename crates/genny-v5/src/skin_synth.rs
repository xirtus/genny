// SPDX-License-Identifier: GPL-3.0-only

//! Pure-Rust MatSynth-compatible procedural PBR skin texture synthesizer.
//!
//! Emits seamless, tileable linear-light PBR charts matching MatSynth's
//! 4-texture layout (`diffuse`, `normal`, `roughness`, `displacement`) plus a
//! JSON manifest describing physical extent, chart region, and channel ranges.
//! All microrelief is computed deterministically from integer hashes, smooth
//! periodic FBM, Worley cellular pores, and diamond microsulci — zero external
//! image dependencies and zero proprietary pixels.

use crate::cage::SkinChartRegion;

/// Linear-light skin-color swatch with mask-driven melanin and hemoglobin tint hooks.
///
/// Mirrors `foreplay-persona::PersonaSkinAlbedoSwatch` conventions so charts
/// transfer directly into MatSynth and engine shaders.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinSwatch {
    pub base_linear_rgb: [f32; 3],
    pub melanin_tint: [f32; 3],
    pub flush_tint: [f32; 3],
    pub melanin_strength: f32,
    pub flush_strength: f32,
}

impl Default for SkinSwatch {
    fn default() -> Self {
        Self {
            base_linear_rgb: [0.64, 0.45, 0.35],
            melanin_tint: [0.22, 0.11, 0.065],
            flush_tint: [0.68, 0.23, 0.19],
            melanin_strength: 0.26,
            flush_strength: 0.16,
        }
    }
}

impl SkinSwatch {
    /// Creates a swatch centered on `base_linear_rgb` with balanced tint hooks.
    #[must_use]
    pub fn from_linear_rgb(base_linear_rgb: [f32; 3]) -> Self {
        let base = base_linear_rgb.map(|c| if c.is_finite() { c.clamp(0.02, 0.98) } else { 0.5 });
        Self {
            base_linear_rgb: base,
            melanin_tint: [
                (base[0] * 0.42).clamp(0.02, 0.9),
                (base[1] * 0.32).clamp(0.015, 0.8),
                (base[2] * 0.27).clamp(0.01, 0.7),
            ],
            flush_tint: [
                (base[0] * 1.12 + 0.04).clamp(0.05, 0.98),
                (base[1] * 0.52).clamp(0.02, 0.8),
                (base[2] * 0.48).clamp(0.02, 0.8),
            ],
            melanin_strength: 0.24,
            flush_strength: 0.16,
        }
    }
}

/// Specification for synthesizing one square, tileable MatSynth skin chart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatsynthSkinSpec {
    pub size: usize,
    pub physical_size_m: f32,
    pub region: SkinChartRegion,
    pub seed: u32,
    pub swatch: SkinSwatch,
}

impl Default for MatsynthSkinSpec {
    fn default() -> Self {
        Self {
            size: 256,
            physical_size_m: 0.06,
            region: SkinChartRegion::Body,
            seed: 0x51A7_C0DE,
            swatch: SkinSwatch::default(),
        }
    }
}

/// Synthesized square tileable PBR skin maps in linear space.
#[derive(Clone, Debug)]
pub struct MatsynthSkinTextures {
    pub size: usize,
    pub physical_size_m: f32,
    pub region: SkinChartRegion,
    pub albedo_rgb: Vec<[f32; 3]>,
    pub normal_xyz: Vec<[f32; 3]>,
    pub roughness: Vec<f32>,
    pub height_m: Vec<f32>,
    pub ao: Vec<f32>,
}

#[derive(Clone, Copy)]
struct RegionProfile {
    pore_cells: i32,
    pore_depth_m: f32,
    sulcus_cells: i32,
    sulcus_depth_m: f32,
    fbm_amp_m: f32,
    base_rough: f32,
    rough_span: f32,
    flush_bias: f32,
    melanin_bias: f32,
}

fn region_profile(region: SkinChartRegion) -> RegionProfile {
    match region {
        SkinChartRegion::Body => RegionProfile {
            pore_cells: 18,
            pore_depth_m: 0.000_038,
            sulcus_cells: 24,
            sulcus_depth_m: 0.000_028,
            fbm_amp_m: 0.000_018,
            base_rough: 0.56,
            rough_span: 0.14,
            flush_bias: 0.08,
            melanin_bias: 0.14,
        },
        SkinChartRegion::Face => RegionProfile {
            pore_cells: 28,
            pore_depth_m: 0.000_048,
            sulcus_cells: 32,
            sulcus_depth_m: 0.000_020,
            fbm_amp_m: 0.000_015,
            base_rough: 0.45,
            rough_span: 0.15,
            flush_bias: 0.22,
            melanin_bias: 0.10,
        },
        SkinChartRegion::Lips => RegionProfile {
            pore_cells: 10,
            pore_depth_m: 0.000_018,
            sulcus_cells: 28,
            sulcus_depth_m: 0.000_060,
            fbm_amp_m: 0.000_016,
            base_rough: 0.30,
            rough_span: 0.12,
            flush_bias: 0.65,
            melanin_bias: 0.04,
        },
        SkinChartRegion::Areola => RegionProfile {
            pore_cells: 14,
            pore_depth_m: 0.000_065,
            sulcus_cells: 20,
            sulcus_depth_m: 0.000_050,
            fbm_amp_m: 0.000_040,
            base_rough: 0.48,
            rough_span: 0.15,
            flush_bias: 0.34,
            melanin_bias: 0.44,
        },
        SkinChartRegion::PelvicMucosa => RegionProfile {
            pore_cells: 12,
            pore_depth_m: 0.000_020,
            sulcus_cells: 18,
            sulcus_depth_m: 0.000_038,
            fbm_amp_m: 0.000_024,
            base_rough: 0.28,
            rough_span: 0.14,
            flush_bias: 0.68,
            melanin_bias: 0.06,
        },
        SkinChartRegion::Nails => RegionProfile {
            pore_cells: 8,
            pore_depth_m: 0.000_006,
            sulcus_cells: 36,
            sulcus_depth_m: 0.000_014,
            fbm_amp_m: 0.000_005,
            base_rough: 0.24,
            rough_span: 0.08,
            flush_bias: 0.25,
            melanin_bias: 0.02,
        },
    }
}

#[inline]
fn hash2(ix: i32, iy: i32, seed: u32) -> u32 {
    let mut h = seed
        ^ (ix as u32).wrapping_mul(0x9E37_79B1)
        ^ (iy as u32).wrapping_mul(0x85EB_CA77);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^ (h >> 15)
}

#[inline]
fn hash01(ix: i32, iy: i32, seed: u32) -> f32 {
    (hash2(ix, iy, seed) >> 8) as f32 / 16_777_216.0
}

#[inline]
fn smooth01(t: f32) -> f32 {
    let c = t.clamp(0.0, 1.0);
    c * c * (3.0 - 2.0 * c)
}

fn tileable_value_noise(u: f32, v: f32, period: i32, seed: u32) -> f32 {
    let p = period.max(1);
    let pf = p as f32;
    let x = u.rem_euclid(1.0) * pf;
    let y = v.rem_euclid(1.0) * pf;
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let fx = smooth01(x - x0 as f32);
    let fy = smooth01(y - y0 as f32);
    let x1 = (x0 + 1).rem_euclid(p);
    let y1 = (y0 + 1).rem_euclid(p);
    let x0w = x0.rem_euclid(p);
    let y0w = y0.rem_euclid(p);
    let v00 = hash01(x0w, y0w, seed);
    let v10 = hash01(x1, y0w, seed);
    let v01 = hash01(x0w, y1, seed);
    let v11 = hash01(x1, y1, seed);
    let a = v00 + (v10 - v00) * fx;
    let b = v01 + (v11 - v01) * fx;
    a + (b - a) * fy
}

fn tileable_fbm(u: f32, v: f32, base_period: i32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut norm = 0.0f32;
    let mut amp = 1.0f32;
    let mut per = base_period.max(2);
    for oct in 0..4u32 {
        sum += amp * tileable_value_noise(u, v, per, seed ^ oct.wrapping_mul(0x7F4A_7C15));
        norm += amp;
        amp *= 0.5;
        per *= 2;
    }
    sum / norm.max(1e-6)
}

/// Returns `(pore_pit, cell_edge)` where `pore_pit` peaks at `1.0` inside a pore
/// and `cell_edge` peaks near Worley cell borders (forming subtle skin polygons).
fn tileable_worley(u: f32, v: f32, cells: i32, seed: u32) -> (f32, f32) {
    let n = cells.max(2);
    let nf = n as f32;
    let gx = u.rem_euclid(1.0) * nf;
    let gy = v.rem_euclid(1.0) * nf;
    let bx = gx.floor() as i32;
    let by = gy.floor() as i32;
    let mut d1 = f32::MAX;
    let mut d2 = f32::MAX;
    for oy in -1..=1 {
        for ox in -1..=1 {
            let cx = (bx + ox).rem_euclid(n);
            let cy = (by + oy).rem_euclid(n);
            let jx = hash01(cx, cy, seed ^ 0xA1B2_C3D4);
            let jy = hash01(cx, cy, seed ^ 0x1F2E_3D4C);
            let px = (bx + ox) as f32 + 0.16 + 0.68 * jx;
            let py = (by + oy) as f32 + 0.16 + 0.68 * jy;
            let d = ((px - gx) * (px - gx) + (py - gy) * (py - gy)).sqrt();
            if d < d1 {
                d2 = d1;
                d1 = d;
            } else if d < d2 {
                d2 = d;
            }
        }
    }
    let pore = (1.0 - smooth01(d1 / 0.28)).powf(1.6);
    let edge = 1.0 - smooth01((d2 - d1) / 0.16);
    (pore, edge)
}

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let c = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * c,
        a[1] + (b[1] - a[1]) * c,
        a[2] + (b[2] - a[2]) * c,
    ]
}

#[inline]
fn linear_to_srgb_u8(v: f32) -> u8 {
    let c = v.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

impl MatsynthSkinTextures {
    /// Synthesizes one deterministic square tileable PBR skin chart.
    #[must_use]
    pub fn synthesize(spec: MatsynthSkinSpec) -> Self {
        let size = spec.size.clamp(16, 1024);
        let phys = if spec.physical_size_m.is_finite() {
            spec.physical_size_m.clamp(0.005, 1.0)
        } else {
            0.06
        };
        let prof = region_profile(spec.region);
        let sw = spec.swatch;
        let len = size * size;
        let inv = 1.0 / size as f32;

        let mut height_m = Vec::with_capacity(len);
        let mut roughness = Vec::with_capacity(len);
        let mut ao = Vec::with_capacity(len);
        let mut albedo_rgb = Vec::with_capacity(len);

        for y in 0..size {
            let v = (y as f32 + 0.5) * inv;
            for x in 0..size {
                let u = (x as f32 + 0.5) * inv;
                let (pore, cell_edge) = tileable_worley(u, v, prof.pore_cells, spec.seed);
                let (_, sulcus) = tileable_worley(
                    u + 0.07,
                    v + 0.13,
                    prof.sulcus_cells,
                    spec.seed ^ 0x55AA_33CC,
                );
                let fbm_hi = tileable_fbm(u, v, 8, spec.seed ^ 0x1357_2468) - 0.5;
                let fbm_mel = tileable_fbm(u, v, 4, spec.seed ^ 0x9E37_79B9);
                let fbm_fl = tileable_fbm(u + 0.31, v + 0.19, 3, spec.seed ^ 0xC2B2_AE35);
                let fbm_seb = tileable_fbm(u + 0.53, v + 0.41, 6, spec.seed ^ 0x85EB_CA6B);

                let micro_diag = ((u * prof.sulcus_cells as f32 * core::f32::consts::TAU).sin()
                    * (v * prof.sulcus_cells as f32 * core::f32::consts::TAU).sin())
                    .abs();
                let groove = (0.55 * sulcus + 0.30 * cell_edge + 0.15 * micro_diag).clamp(0.0, 1.0);

                // Region-specific subtle anatomical micro-relief & localized roughness contrast:
                // - PelvicMucosa: longitudinal mucosal micro-striations + fine transverse rugae
                //   wavelets so exported GLBs & triplanar renderers catch crisp clearcoat sheen.
                // - Body: subtle follicular dimple & epidermal grain eliminating flat clay plastic.
                let (zone_height_m, zone_rough_delta) = match spec.region {
                    SkinChartRegion::PelvicMucosa => {
                        let warp = 0.35 * (v * 4.0 * core::f32::consts::TAU).sin();
                        let striation =
                            (u * 16.0 * core::f32::consts::TAU + warp).sin() * 0.5 + 0.5;
                        let rugae_ripple =
                            (v * 12.0 * core::f32::consts::TAU + 0.25 * (u * 3.0 * core::f32::consts::TAU).sin())
                                .sin()
                                * 0.5
                                + 0.5;
                        let h_zone = (striation - 0.5) * 0.000_026 + (rugae_ripple - 0.5) * 0.000_018;
                        // Smooth wet crests vs slightly rougher micro-troughs.
                        let r_delta = (0.5 - striation) * 0.055 + (0.5 - rugae_ripple) * 0.030;
                        (h_zone, r_delta)
                    }
                    SkinChartRegion::Body => {
                        // Subtle anisotropic skin-tension micro-ridges + follicular pit roughness.
                        let grain =
                            (u * 20.0 * core::f32::consts::TAU + 0.3 * (v * 6.0 * core::f32::consts::TAU).sin())
                                .sin()
                                * (v * 14.0 * core::f32::consts::TAU).cos();
                        let h_zone = grain * 0.000_011;
                        let r_delta = (pore - 0.22) * 0.055 - grain * 0.018;
                        (h_zone, r_delta)
                    }
                    _ => (0.0, 0.0),
                };

                let h = fbm_hi * prof.fbm_amp_m
                    - pore * prof.pore_depth_m
                    - groove * prof.sulcus_depth_m
                    + zone_height_m;
                height_m.push(h);

                let cavity = (0.68 * pore + 0.32 * groove).clamp(0.0, 1.0);
                let occ = (1.0 - 0.10 * cavity).clamp(0.86, 1.0);
                ao.push(occ);

                let rough = (prof.base_rough
                    + (cavity - 0.25) * prof.rough_span
                    - (fbm_seb - 0.5) * 0.10
                    + zone_rough_delta)
                    .clamp(0.14, 0.92);
                roughness.push(rough);

                let mel_w = ((fbm_mel * 0.72 + 0.28 * prof.melanin_bias) * sw.melanin_strength)
                    .clamp(0.0, 0.75);
                let fl_w = ((fbm_fl * 0.55 + 0.45 * prof.flush_bias) * sw.flush_strength)
                    .clamp(0.0, 0.75);
                let c0 = lerp_rgb(sw.base_linear_rgb, sw.melanin_tint, mel_w);
                let c1 = lerp_rgb(c0, sw.flush_tint, fl_w);
                // Warm hemoglobin-tinted multi-bounce micro-cavity occlusion (red bounces deeper).
                let occ_r = (0.60 * occ + 0.40 * occ.sqrt()).clamp(0.0, 1.0);
                let occ_g = (0.94 * occ + 0.06 * occ * occ).clamp(0.0, 1.0);
                let occ_b = (0.88 * occ + 0.12 * occ * occ).clamp(0.0, 1.0);
                albedo_rgb.push([
                    (c1[0] * occ_r).clamp(0.0, 1.0),
                    (c1[1] * occ_g).clamp(0.0, 1.0),
                    (c1[2] * occ_b).clamp(0.0, 1.0),
                ]);
            }
        }

        // Wrapped central-difference tangent-space normals (+Y up, OpenGL/glTF/MatSynth).
        let cell_m = phys * inv;
        let denom = 2.0 * cell_m.max(1e-6);
        let mut normal_xyz = Vec::with_capacity(len);
        for y in 0..size {
            let ym = (y + size - 1) % size;
            let yp = (y + 1) % size;
            for x in 0..size {
                let xm = (x + size - 1) % size;
                let xp = (x + 1) % size;
                let dh_dx = (height_m[y * size + xp] - height_m[y * size + xm]) / denom;
                let dh_dy = (height_m[yp * size + x] - height_m[ym * size + x]) / denom;
                let nx = -dh_dx;
                let ny = -dh_dy;
                let nz = 1.0f32;
                let inv_l = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
                normal_xyz.push([nx * inv_l, ny * inv_l, nz * inv_l]);
            }
        }

        Self {
            size,
            physical_size_m: phys,
            region: spec.region,
            albedo_rgb,
            normal_xyz,
            roughness,
            height_m,
            ao,
        }
    }

    /// Tileable bilinear sampler returning `(albedo, tangent_normal, roughness, ao)`.
    #[must_use]
    pub fn sample(&self, u: f32, v: f32) -> ([f32; 3], [f32; 3], f32, f32) {
        let n = self.size;
        let nf = n as f32;
        let fx = u.rem_euclid(1.0) * nf - 0.5;
        let fy = v.rem_euclid(1.0) * nf - 0.5;
        let x0 = fx.floor() as isize;
        let y0 = fy.floor() as isize;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let ix0 = x0.rem_euclid(n as isize) as usize;
        let iy0 = y0.rem_euclid(n as isize) as usize;
        let ix1 = (ix0 + 1) % n;
        let iy1 = (iy0 + 1) % n;
        let i00 = iy0 * n + ix0;
        let i10 = iy0 * n + ix1;
        let i01 = iy1 * n + ix0;
        let i11 = iy1 * n + ix1;
        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;

        let mix3 = |a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3]| {
            [
                a[0] * w00 + b[0] * w10 + c[0] * w01 + d[0] * w11,
                a[1] * w00 + b[1] * w10 + c[1] * w01 + d[1] * w11,
                a[2] * w00 + b[2] * w10 + c[2] * w01 + d[2] * w11,
            ]
        };
        let alb = mix3(
            self.albedo_rgb[i00],
            self.albedo_rgb[i10],
            self.albedo_rgb[i01],
            self.albedo_rgb[i11],
        );
        let nr = mix3(
            self.normal_xyz[i00],
            self.normal_xyz[i10],
            self.normal_xyz[i01],
            self.normal_xyz[i11],
        );
        let nl = (nr[0] * nr[0] + nr[1] * nr[1] + nr[2] * nr[2]).sqrt().max(1e-6);
        let nrm = [nr[0] / nl, nr[1] / nl, nr[2] / nl];
        let rough = self.roughness[i00] * w00
            + self.roughness[i10] * w10
            + self.roughness[i01] * w01
            + self.roughness[i11] * w11;
        let ao = self.ao[i00] * w00 + self.ao[i10] * w10 + self.ao[i01] * w01 + self.ao[i11] * w11;
        (alb, nrm, rough, ao)
    }

    /// Encodes sRGB RGBA8 bytes for MatSynth `{prefix}_diffuse.png`.
    #[must_use]
    pub fn to_rgba_diffuse_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.albedo_rgb.len() * 4);
        for &rgb in &self.albedo_rgb {
            out.push(linear_to_srgb_u8(rgb[0]));
            out.push(linear_to_srgb_u8(rgb[1]));
            out.push(linear_to_srgb_u8(rgb[2]));
            out.push(255);
        }
        out
    }

    /// Encodes tangent-space linear RGBA8 bytes (`+Y` up) for MatSynth `{prefix}_normal.png`.
    #[must_use]
    pub fn to_rgba_normal_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.normal_xyz.len() * 4);
        for &n in &self.normal_xyz {
            out.push(((n[0] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push(((n[1] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push(((n[2] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push(255);
        }
        out
    }

    /// Encodes linear L8 bytes for MatSynth `{prefix}_roughness.png`.
    #[must_use]
    pub fn to_gray_roughness_bytes(&self) -> Vec<u8> {
        self.roughness
            .iter()
            .map(|&r| (r.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect()
    }

    /// Encodes normalized linear L8 displacement bytes for MatSynth `{prefix}_displacement.png`.
    #[must_use]
    pub fn to_gray_displacement_bytes(&self) -> Vec<u8> {
        let (h_min, h_max) = self
            .height_m
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &h| (lo.min(h), hi.max(h)));
        let span = (h_max - h_min).max(1e-8);
        self.height_m
            .iter()
            .map(|&h| (((h - h_min) / span).clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect()
    }

    /// Returns a MatSynth-compatible JSON metadata manifest for this skin tile.
    #[must_use]
    pub fn manifest_json(&self) -> String {
        let (h_min, h_max) = self
            .height_m
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &h| (lo.min(h), hi.max(h)));
        format!(
            "{{\n  \"schema\": \"genny.v5-matsynth-skin/1\",\n  \"region\": \"{}\",\n  \"size\": {},\n  \"physical_size_m\": {:.5},\n  \"normal_convention\": \"opengl_plus_y_up\",\n  \"height_min_m\": {:.8},\n  \"height_max_m\": {:.8}\n}}\n",
            self.region.label(),
            self.size,
            self.physical_size_m,
            h_min,
            h_max,
        )
    }
}
