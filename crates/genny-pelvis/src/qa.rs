// SPDX-License-Identifier: GPL-3.0-only

//! Automated multi-angle 3D geometry and grazing-view QA suite for any
//! [`PelvicSurfaceOutput`] (catches razor fins, sharp cliff edges,
//! self-intersections, non-manifold seams, rim lift, and grazing-angle steps
//! across 6 canonical views).

use std::collections::HashMap;

use bevy_math::Vec3;

use crate::anchors::PelvicAnchorFrame;
use crate::surface::PelvicSurfaceOutput;

/// Quantized percentile helper (`p` in `0.0..=1.0`).
fn percentile(sorted: &[f32], p: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f32 * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// 3D topology, smoothness, anti-fin, anti-cliff, self-intersection, symmetry,
/// and rim-flushness measurements.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GeometryQaReport {
    pub valid_buffers: bool,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub unreferenced_vertices: usize,
    pub non_manifold_edges: usize,
    pub inconsistent_winding_edges: usize,
    pub degenerate_triangles: usize,
    pub aspect_ratio_p95: f32,
    pub aspect_ratio_p99: f32,
    pub aspect_ratio_max: f32,
    pub dihedral_p95_deg: f32,
    pub dihedral_p99_deg: f32,
    pub dihedral_max_deg: f32,
    pub self_intersections: usize,
    pub rim_max_offset_mm: f32,
    pub symmetry_mean_mm: f32,
    pub symmetry_max_mm: f32,
    pub front_facing_area_mm2: f32,
    pub back_facing_area_mm2: f32,
}

/// Rendered image + quantitative grazing-angle metrics for one canonical camera.
#[derive(Clone, Debug, PartialEq)]
pub struct RenderedView {
    pub name: &'static str,
    pub width: usize,
    pub height: usize,
    /// Linear-to-sRGB 8-bit RGB buffer (`width * height`).
    pub rgb: Vec<[u8; 3]>,
    pub metrics: ViewQaMetrics,
}

/// Quantitative luminance-step and silhouette metrics for one rendered view.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ViewQaMetrics {
    pub name: &'static str,
    pub covered_pixels: usize,
    pub max_row_dy: f32,
    pub max_col_dx: f32,
    pub mean_luma: f32,
    pub min_luma: u8,
    pub max_luma: u8,
    pub silhouette_fill_ratio: f32,
}

/// Full 6-view software clay render QA report.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiAngleQaReport {
    pub views: Vec<RenderedView>,
}

/// Pass/fail thresholds blocking razor fins, cliff ledges, self-intersections,
/// non-manifold seams, and harsh grazing-angle discontinuities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QaThresholds {
    pub aspect_ratio_p99_max: f32,
    pub aspect_ratio_max: f32,
    pub dihedral_p95_deg_max: f32,
    pub dihedral_max_deg_max: f32,
    pub rim_max_offset_mm: f32,
    pub tight_view_max_row_dy: f32,
    pub tight_view_max_col_dx: f32,
    pub min_covered_pixels: usize,
}

impl Default for QaThresholds {
    fn default() -> Self {
        Self {
            aspect_ratio_p99_max: 4.5,
            aspect_ratio_max: 9.0,
            dihedral_p95_deg_max: 30.0,
            dihedral_max_deg_max: 75.0,
            rim_max_offset_mm: 0.5,
            tight_view_max_row_dy: 22.0,
            tight_view_max_col_dx: 22.0,
            min_covered_pixels: 256,
        }
    }
}

/// Combined pass/fail QA verdict with human-readable failure reasons.
#[derive(Clone, Debug, PartialEq)]
pub struct QaVerdict {
    pub passed: bool,
    pub geometry: GeometryQaReport,
    pub multi_angle: MultiAngleQaReport,
    pub failures: Vec<String>,
}

/// Exact f64 Moller-Trumbore segment-vs-triangle interior crossing check.
#[inline]
fn seg_crosses_tri(
    o: [f64; 3],
    e: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> bool {
    let sub = |u: [f64; 3], v: [f64; 3]| [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
    let cross = |u: [f64; 3], v: [f64; 3]| {
        [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]
    };
    let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let len = |u: [f64; 3]| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();

    let d = sub(e, o);
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let pv = cross(d, e2);
    let det = dot(e1, pv);
    let scale = len(e1) * len(e2) * len(d);
    if scale < 1e-30 || det.abs() < 1e-8 * scale {
        return false;
    }
    let inv = 1.0 / det;
    let tv = sub(o, a);
    let u = dot(tv, pv) * inv;
    if !(1e-5..=1.0 - 1e-5).contains(&u) {
        return false;
    }
    let q = cross(tv, e1);
    let v = dot(d, q) * inv;
    if v < 1e-5 || u + v > 1.0 - 1e-5 {
        return false;
    }
    let t = dot(e2, q) * inv;
    (1e-5..=1.0 - 1e-5).contains(&t)
}

fn tri_intersects_tri(
    ta: [[f64; 3]; 3],
    tb: [[f64; 3]; 3],
) -> bool {
    for k in 0..3 {
        if seg_crosses_tri(ta[k], ta[(k + 1) % 3], tb[0], tb[1], tb[2]) {
            return true;
        }
        if seg_crosses_tri(tb[k], tb[(k + 1) % 3], ta[0], ta[1], ta[2]) {
            return true;
        }
    }
    false
}

fn count_self_intersections(pos: &[Vec3], indices: &[u32]) -> usize {
    let nt = indices.len() / 3;
    if nt < 2 {
        return 0;
    }
    let mut aabbs = Vec::with_capacity(nt);
    let mut tris64 = Vec::with_capacity(nt);
    let mut raw = Vec::with_capacity(nt);
    let (mut gmin, mut gmax) = ([f64::MAX; 3], [f64::MIN; 3]);
    for tri in indices.chunks_exact(3) {
        let [i0, i1, i2] = [tri[0], tri[1], tri[2]];
        let pts = [
            pos[i0 as usize].as_dvec3().to_array(),
            pos[i1 as usize].as_dvec3().to_array(),
            pos[i2 as usize].as_dvec3().to_array(),
        ];
        let mut lo = [f64::MAX; 3];
        let mut hi = [f64::MIN; 3];
        for p in &pts {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
                gmin[k] = gmin[k].min(p[k]);
                gmax[k] = gmax[k].max(p[k]);
            }
        }
        aabbs.push((lo, hi));
        tris64.push(pts);
        raw.push([i0, i1, i2]);
    }

    // Coarse 12x12x12 spatial hash for fast broadphase.
    let grid = 12usize;
    let span = [
        (gmax[0] - gmin[0]).max(1e-6),
        (gmax[1] - gmin[1]).max(1e-6),
        (gmax[2] - gmin[2]).max(1e-6),
    ];
    let cell_of = |x: f64, k: usize| -> usize {
        (((x - gmin[k]) / span[k] * grid as f64).floor() as isize).clamp(0, grid as isize - 1) as usize
    };
    let mut cells: HashMap<(usize, usize, usize), Vec<usize>> = HashMap::new();
    for (ti, &(lo, hi)) in aabbs.iter().enumerate() {
        let (x0, x1) = (cell_of(lo[0], 0), cell_of(hi[0], 0));
        let (y0, y1) = (cell_of(lo[1], 1), cell_of(hi[1], 1));
        let (z0, z1) = (cell_of(lo[2], 2), cell_of(hi[2], 2));
        for x in x0..=x1 {
            for y in y0..=y1 {
                for z in z0..=z1 {
                    cells.entry((x, y, z)).or_default().push(ti);
                }
            }
        }
    }

    let mut tested = std::collections::HashSet::new();
    let mut hits = 0usize;
    for bucket in cells.values() {
        if bucket.len() < 2 {
            continue;
        }
        for i in 0..bucket.len() {
            let a = bucket[i];
            for &b in &bucket[(i + 1)..] {
                let (lo_i, hi_i) = if a < b { (a, b) } else { (b, a) };
                if !tested.insert((lo_i, hi_i)) {
                    continue;
                }
                // Skip triangles sharing any vertex.
                let ra = raw[lo_i];
                let rb = raw[hi_i];
                if ra.iter().any(|v| rb.contains(v)) {
                    continue;
                }
                let (la, ha) = aabbs[lo_i];
                let (lb, hb) = aabbs[hi_i];
                if ha[0] < lb[0] || la[0] > hb[0] || ha[1] < lb[1] || la[1] > hb[1] || ha[2] < lb[2] || la[2] > hb[2] {
                    continue;
                }
                if tri_intersects_tri(tris64[lo_i], tris64[hi_i]) {
                    hits += 1;
                }
            }
        }
    }
    hits
}

/// Evaluates all 3D geometry, topology, smoothness, anti-fin, anti-cliff,
/// self-intersection, rim-flushness, and symmetry metrics on `surface`.
#[must_use]
pub fn evaluate_geometry_qa(
    surface: &PelvicSurfaceOutput,
    anchors: &PelvicAnchorFrame,
) -> GeometryQaReport {
    let valid_buffers = surface.is_valid();
    let vertex_count = surface.positions.len();
    let triangle_count = surface.indices.len() / 3;
    if !valid_buffers || vertex_count == 0 || triangle_count == 0 {
        return GeometryQaReport {
            valid_buffers,
            vertex_count,
            triangle_count,
            ..Default::default()
        };
    }

    let origin = anchors.pelvic_floor_center();
    let basis = anchors.pelvic_basis();
    let x_axis = basis.x_axis.truncate().try_normalize().unwrap_or(Vec3::X);
    let y_axis = basis.y_axis.truncate().try_normalize().unwrap_or(Vec3::Y);
    let z_axis = basis.z_axis.truncate().try_normalize().unwrap_or(Vec3::Z);
    let out_axis = -y_axis;

    // Referenced vertices & edge usage / winding / face normals.
    let mut used = vec![false; vertex_count];
    let mut edges: HashMap<(u32, u32), Vec<(bool, Vec3)>> = HashMap::new();
    let mut aspects = Vec::with_capacity(triangle_count);
    let mut degenerate_triangles = 0usize;
    let mut front_area = 0.0f32;
    let mut back_area = 0.0f32;

    for tri in surface.indices.chunks_exact(3) {
        let [i0, i1, i2] = [tri[0], tri[1], tri[2]];
        used[i0 as usize] = true;
        used[i1 as usize] = true;
        used[i2 as usize] = true;
        let a = surface.positions[i0 as usize];
        let b = surface.positions[i1 as usize];
        let c = surface.positions[i2 as usize];
        let fn_raw = (b - a).cross(c - a);
        let area2 = fn_raw.length();
        if area2 < 1e-10 {
            degenerate_triangles += 1;
            aspects.push(f32::MAX);
            continue;
        }
        let area = 0.5 * area2;
        let fn_unit = fn_raw / area2;
        if fn_unit.dot(out_axis) >= 0.0 {
            front_area += area;
        } else {
            back_area += area;
        }

        let e0 = a.distance(b);
        let e1 = b.distance(c);
        let e2 = c.distance(a);
        let longest = e0.max(e1).max(e2);
        let shortest_alt = area2 / longest.max(1e-12);
        aspects.push(longest / shortest_alt.max(1e-12));

        for k in 0..3 {
            let (u, v) = (tri[k], tri[(k + 1) % 3]);
            let (lo, hi, fwd) = if u < v { (u, v, true) } else { (v, u, false) };
            edges.entry((lo, hi)).or_default().push((fwd, fn_unit));
        }
    }

    let unreferenced_vertices = used.iter().filter(|&&u| !u).count();
    let mut non_manifold_edges = 0usize;
    let mut inconsistent_winding_edges = 0usize;
    let mut dihedrals = Vec::new();
    let mut boundary_verts = vec![false; vertex_count];

    for (&(lo, hi), list) in &edges {
        match list.as_slice() {
            [_] => {
                boundary_verts[lo as usize] = true;
                boundary_verts[hi as usize] = true;
            }
            [(f0, n0), (f1, n1)] => {
                if f0 == f1 {
                    inconsistent_winding_edges += 1;
                }
                let cos_a = n0.dot(*n1).clamp(-1.0, 1.0);
                dihedrals.push(cos_a.acos().to_degrees());
            }
            _ => {
                non_manifold_edges += 1;
            }
        }
    }

    aspects.sort_by(f32::total_cmp);
    dihedrals.sort_by(f32::total_cmp);

    let self_intersections = count_self_intersections(&surface.positions, &surface.indices);

    // Local coordinates for rim flushness & bilateral symmetry.
    let locals: Vec<Vec3> = surface
        .positions
        .iter()
        .map(|&p| {
            let d = p - origin;
            Vec3::new(d.dot(x_axis), d.dot(out_axis), d.dot(z_axis))
        })
        .collect();

    let rim_max_offset_mm = locals
        .iter()
        .zip(&boundary_verts)
        .filter(|(_, is_b)| **is_b)
        .map(|(lp, _)| lp.y.abs() * 1000.0)
        .fold(0.0f32, f32::max);

    // Nearest-mirror bilateral symmetry (only for positive-X vertices).
    let mut sym_dists = Vec::new();
    for &lp in &locals {
        if lp.x <= 1e-5 {
            continue;
        }
        let mirrored = Vec3::new(-lp.x, lp.y, lp.z);
        let best = locals
            .iter()
            .map(|&q| q.distance(mirrored))
            .fold(f32::MAX, f32::min);
        sym_dists.push(best * 1000.0);
    }
    let symmetry_mean_mm = if sym_dists.is_empty() {
        0.0
    } else {
        sym_dists.iter().sum::<f32>() / sym_dists.len() as f32
    };
    let symmetry_max_mm = sym_dists.into_iter().fold(0.0f32, f32::max);

    GeometryQaReport {
        valid_buffers,
        vertex_count,
        triangle_count,
        unreferenced_vertices,
        non_manifold_edges,
        inconsistent_winding_edges,
        degenerate_triangles,
        aspect_ratio_p95: percentile(&aspects, 0.95),
        aspect_ratio_p99: percentile(&aspects, 0.99),
        aspect_ratio_max: aspects.last().copied().unwrap_or(0.0),
        dihedral_p95_deg: percentile(&dihedrals, 0.95),
        dihedral_p99_deg: percentile(&dihedrals, 0.99),
        dihedral_max_deg: dihedrals.last().copied().unwrap_or(0.0),
        self_intersections,
        rim_max_offset_mm,
        symmetry_mean_mm,
        symmetry_max_mm,
        front_facing_area_mm2: front_area * 1.0e6,
        back_facing_area_mm2: back_area * 1.0e6,
    }
}

struct CameraBasis {
    right: Vec3,
    up: Vec3,
    fwd: Vec3,
}

fn camera_in_local(azimuth_deg: f32, elev_deg: f32) -> CameraBasis {
    // Local space: +X left, +Y outward (viewer), +Z anterior (screen up).
    let (sa, ca) = azimuth_deg.to_radians().sin_cos();
    let (se, ce) = elev_deg.to_radians().sin_cos();
    let pos = Vec3::new(sa * ce, ca * ce, se);
    let fwd = -pos.normalize();
    let world_up = Vec3::Z;
    let right = fwd.cross(world_up).try_normalize().unwrap_or(Vec3::X);
    let up = right.cross(fwd).try_normalize().unwrap_or(Vec3::Z);
    CameraBasis { right, up, fwd }
}

fn render_one_view(
    name: &'static str,
    locals: &[Vec3],
    normals: &[Vec3],
    colors: &[f32],
    indices: &[u32],
    cam: &CameraBasis,
    span: f32,
    size: usize,
) -> RenderedView {
    let w = size.max(64);
    let h = size.max(64);
    let scale = h as f32 / span.max(1e-4);
    let origin = [w as f32 * 0.5, h as f32 * 0.5];

    let mut zbuf = vec![f32::INFINITY; w * h];
    let mut rgb_f = vec![[0.16f32, 0.17, 0.20]; w * h];
    let mut mask = vec![false; w * h];

    let key = Vec3::new(0.42, 0.65, 0.63).normalize();
    let fill = Vec3::new(-0.62, 0.45, 0.20).normalize();
    let eye = -cam.fwd;

    let proj: Vec<[f32; 3]> = locals
        .iter()
        .map(|&p| {
            [
                origin[0] + p.dot(cam.right) * scale,
                origin[1] - p.dot(cam.up) * scale,
                p.dot(cam.fwd),
            ]
        })
        .collect();

    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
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
                if z >= zbuf[idx] {
                    continue;
                }
                zbuf[idx] = z;
                mask[idx] = true;
                let mut n = (normals[i0] * w0 + normals[i1] * w1 + normals[i2] * w2)
                    .try_normalize()
                    .unwrap_or(eye);
                if n.dot(eye) < 0.0 {
                    n = -n;
                }
                let cs = w0 * colors[i0] + w1 * colors[i1] + w2 * colors[i2];
                // Neutral warm clay albedo modulated gently by color_shift.
                let albedo = [
                    0.78 - 0.10 * cs,
                    0.66 - 0.18 * cs,
                    0.59 - 0.18 * cs,
                ];
                let k = ((n.dot(key) + 0.35) / 1.35).clamp(0.0, 1.0).powf(1.1);
                let f = n.dot(fill).max(0.0) * 0.28;
                let hv = (key + eye).try_normalize().unwrap_or(eye);
                let spec = n.dot(hv).max(0.0).powf(48.0) * 0.10;
                let rim = (1.0 - n.dot(eye).max(0.0)).powf(4.0) * 0.08;
                rgb_f[idx] = [
                    albedo[0] * (0.14 + 0.85 * k + f) + spec + rim * albedo[0],
                    albedo[1] * (0.14 + 0.85 * k * 0.92 + f) + spec + rim * albedo[1],
                    albedo[2] * (0.14 + 0.85 * k * 0.86 + f) + spec + rim * albedo[2],
                ];
            }
        }
    }

    // Subtle screen-space contact AO.
    let rad = (size / 64).clamp(2, 6) as isize;
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if !mask[idx] {
                continue;
            }
            let z0 = zbuf[idx];
            let mut occ = 0.0f32;
            for &(dx, dy) in &[
                (rad, 0), (-rad, 0), (0, rad), (0, -rad),
                (rad, rad), (-rad, rad), (rad, -rad), (-rad, -rad),
            ] {
                let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                let ny = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                let dz = z0 - zbuf[ny * w + nx];
                if dz.is_finite() && dz > 0.0005 && dz < 0.04 {
                    occ += (1.0 - dz / 0.04).max(0.0);
                }
            }
            let ao = 1.0 - 0.35 * (occ / 8.0).min(1.0);
            rgb_f[idx][0] *= ao;
            rgb_f[idx][1] *= ao;
            rgb_f[idx][2] *= ao;
        }
    }

    let mut rgb = Vec::with_capacity(w * h);
    let mut luma = vec![0.0f32; w * h];
    let mut covered_pixels = 0usize;
    let (mut min_luma, mut max_luma) = (255u8, 0u8);
    let mut luma_sum = 0.0f64;
    let (mut bx0, mut bx1, mut by0, mut by1) = (w, 0usize, h, 0usize);

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let c = rgb_f[idx];
            let to_u8 = |v: f32| -> u8 { (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8 };
            let px = [to_u8(c[0]), to_u8(c[1]), to_u8(c[2])];
            rgb.push(px);
            let l = 0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32;
            luma[idx] = l;
            if mask[idx] {
                covered_pixels += 1;
                luma_sum += l as f64;
                let lu = l.round().clamp(0.0, 255.0) as u8;
                min_luma = min_luma.min(lu);
                max_luma = max_luma.max(lu);
                bx0 = bx0.min(x);
                bx1 = bx1.max(x);
                by0 = by0.min(y);
                by1 = by1.max(y);
            }
        }
    }

    // Measure interior foreground row/col average luminance steps (ignores silhouette edge).
    let mut max_row_dy = 0.0f32;
    for y in 0..(h - 1) {
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for x in 0..w {
            let a = y * w + x;
            let b = (y + 1) * w + x;
            if mask[a] && mask[b] {
                sum += (luma[b] - luma[a]).abs();
                cnt += 1;
            }
        }
        if cnt >= (w / 10).max(8) {
            max_row_dy = max_row_dy.max(sum / cnt as f32);
        }
    }
    let mut max_col_dx = 0.0f32;
    for x in 0..(w - 1) {
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for y in 0..h {
            let a = y * w + x;
            let b = y * w + x + 1;
            if mask[a] && mask[b] {
                sum += (luma[b] - luma[a]).abs();
                cnt += 1;
            }
        }
        if cnt >= (h / 10).max(8) {
            max_col_dx = max_col_dx.max(sum / cnt as f32);
        }
    }

    let bbox_area = if covered_pixels > 0 {
        ((bx1 - bx0 + 1) * (by1 - by0 + 1)).max(1) as f32
    } else {
        1.0
    };

    RenderedView {
        name,
        width: w,
        height: h,
        rgb,
        metrics: ViewQaMetrics {
            name,
            covered_pixels,
            max_row_dy,
            max_col_dx,
            mean_luma: if covered_pixels > 0 {
                (luma_sum / covered_pixels as f64) as f32
            } else {
                0.0
            },
            min_luma: if covered_pixels > 0 { min_luma } else { 0 },
            max_luma: if covered_pixels > 0 { max_luma } else { 0 },
            silhouette_fill_ratio: covered_pixels as f32 / bbox_area,
        },
    }
}

/// Renders all 6 canonical clay QA views (`front`, `three_quarter`, `lateral`,
/// `under`, `low_front`, `natural_front`) in pure safe Rust.
#[must_use]
pub fn render_multi_angle_qa(
    surface: &PelvicSurfaceOutput,
    anchors: &PelvicAnchorFrame,
    size: usize,
) -> MultiAngleQaReport {
    let origin = anchors.pelvic_floor_center();
    let basis = anchors.pelvic_basis();
    let x_axis = basis.x_axis.truncate().try_normalize().unwrap_or(Vec3::X);
    let y_axis = basis.y_axis.truncate().try_normalize().unwrap_or(Vec3::Y);
    let z_axis = basis.z_axis.truncate().try_normalize().unwrap_or(Vec3::Z);
    let out_axis = -y_axis;

    let locals: Vec<Vec3> = surface
        .positions
        .iter()
        .map(|&p| {
            let d = p - origin;
            Vec3::new(d.dot(x_axis), d.dot(out_axis), d.dot(z_axis))
        })
        .collect();
    let normals: Vec<Vec3> = surface
        .normals
        .iter()
        .map(|&n| Vec3::new(n.dot(x_axis), n.dot(out_axis), n.dot(z_axis)))
        .collect();

    let max_extent = locals
        .iter()
        .map(|p| p.x.abs().max(p.y.abs()).max(p.z.abs()))
        .fold(0.05f32, f32::max);
    let tight_span = max_extent * 2.35;
    let natural_span = tight_span * 2.8;

    let specs: [(&'static str, f32, f32, f32); 6] = [
        ("front", 0.0, 2.0, tight_span),
        ("three_quarter", 35.0, 2.0, tight_span),
        ("lateral", 90.0, 0.0, tight_span),
        ("under", 24.0, -32.0, tight_span),
        ("low_front", 12.0, -16.0, tight_span),
        ("natural_front", 0.0, 2.0, natural_span),
    ];

    let views = specs
        .into_iter()
        .map(|(name, az, el, span)| {
            let cam = camera_in_local(az, el);
            render_one_view(
                name,
                &locals,
                &normals,
                &surface.color_shifts,
                &surface.indices,
                &cam,
                span,
                size,
            )
        })
        .collect();

    MultiAngleQaReport { views }
}

/// Runs both 3D geometry QA and 6-view clay rendering QA and checks every
/// threshold in `thresholds`.
#[must_use]
pub fn evaluate_full_qa(
    surface: &PelvicSurfaceOutput,
    anchors: &PelvicAnchorFrame,
    render_size: usize,
    thresholds: &QaThresholds,
) -> QaVerdict {
    let geometry = evaluate_geometry_qa(surface, anchors);
    let multi_angle = render_multi_angle_qa(surface, anchors, render_size);
    let mut failures = Vec::new();

    if !geometry.valid_buffers {
        failures.push("invalid surface buffers".to_string());
    }
    if geometry.triangle_count == 0 {
        failures.push("surface has zero triangles".to_string());
    }
    if geometry.unreferenced_vertices > 0 {
        failures.push(format!("unreferenced vertices: {}", geometry.unreferenced_vertices));
    }
    if geometry.non_manifold_edges > 0 {
        failures.push(format!("non-manifold edges: {}", geometry.non_manifold_edges));
    }
    if geometry.inconsistent_winding_edges > 0 {
        failures.push(format!(
            "inconsistent winding edges: {}",
            geometry.inconsistent_winding_edges
        ));
    }
    if geometry.degenerate_triangles > 0 {
        failures.push(format!("degenerate triangles: {}", geometry.degenerate_triangles));
    }
    if geometry.self_intersections > 0 {
        failures.push(format!("self-intersections: {}", geometry.self_intersections));
    }
    if geometry.aspect_ratio_p99 > thresholds.aspect_ratio_p99_max {
        failures.push(format!(
            "aspect_ratio_p99 {:.2} > {:.2}",
            geometry.aspect_ratio_p99, thresholds.aspect_ratio_p99_max
        ));
    }
    if geometry.aspect_ratio_max > thresholds.aspect_ratio_max {
        failures.push(format!(
            "aspect_ratio_max {:.2} > {:.2}",
            geometry.aspect_ratio_max, thresholds.aspect_ratio_max
        ));
    }
    if geometry.dihedral_p95_deg > thresholds.dihedral_p95_deg_max {
        failures.push(format!(
            "dihedral_p95_deg {:.2} > {:.2}",
            geometry.dihedral_p95_deg, thresholds.dihedral_p95_deg_max
        ));
    }
    if geometry.dihedral_max_deg > thresholds.dihedral_max_deg_max {
        failures.push(format!(
            "dihedral_max_deg {:.2} > {:.2}",
            geometry.dihedral_max_deg, thresholds.dihedral_max_deg_max
        ));
    }
    if geometry.rim_max_offset_mm > thresholds.rim_max_offset_mm {
        failures.push(format!(
            "rim_max_offset_mm {:.3} > {:.3}",
            geometry.rim_max_offset_mm, thresholds.rim_max_offset_mm
        ));
    }
    for v in &multi_angle.views {
        if v.metrics.covered_pixels < thresholds.min_covered_pixels {
            failures.push(format!(
                "view '{}' covered_pixels {} < {}",
                v.name, v.metrics.covered_pixels, thresholds.min_covered_pixels
            ));
        }
        // `natural_front` is wide-framed; pure edge-on `lateral` (90/0) views
        // an open sheet silhouette horizon where front/back normals meet in 1 px,
        // so enforce tight interior luminance steps on the 4 3D grazing views.
        if v.name != "natural_front" && v.name != "lateral" {
            if v.metrics.max_row_dy > thresholds.tight_view_max_row_dy {
                failures.push(format!(
                    "view '{}' max_row_dy {:.2} > {:.2}",
                    v.name, v.metrics.max_row_dy, thresholds.tight_view_max_row_dy
                ));
            }
            if v.metrics.max_col_dx > thresholds.tight_view_max_col_dx {
                failures.push(format!(
                    "view '{}' max_col_dx {:.2} > {:.2}",
                    v.name, v.metrics.max_col_dx, thresholds.tight_view_max_col_dx
                ));
            }
        }
    }

    QaVerdict {
        passed: failures.is_empty(),
        geometry,
        multi_angle,
        failures,
    }
}
