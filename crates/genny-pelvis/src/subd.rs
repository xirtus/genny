// SPDX-License-Identifier: GPL-3.0-only

//! Pure-Rust Catmull-Clark subdivision and Wavefront `.obj` control-cage I/O
//! for `genny-pelvis`.
//!
//! Coordinates are normalized in [`crate::PelvicAnchorFrame`] local space
//! (dimensionless units of `ischial_span_m`):
//! * `+X`: character's left (`pelvic_basis().x_axis`)
//! * `+Z`: posterior-to-anterior (`pelvic_basis().z_axis`)
//! * `+Y`: outward / inferior (`-pelvic_basis().y_axis`, positive protrudes)
//!
//! The starter cage is a clean, bilaterally symmetric, pure-quad manifold
//! (`9 x 11 = 99` vertices, `80` quads) ready to import into Blender, sculpt
//! organically, export back as `.obj`, and validate with `qa`.

use core::fmt;
use std::collections::HashMap;

use bevy_math::{Vec2, Vec3};

/// Per-vertex semantic weights in `0.0..=1.0`, linearly interpolated during
/// Catmull-Clark subdivision so parameters and physiology drives stay C2 smooth.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RegionWeights {
    pub rim: f32,
    pub mons: f32,
    pub outer_fold: f32,
    pub inner_fold: f32,
    pub hood: f32,
    pub vestibule: f32,
    pub aperture_rim: f32,
    pub posterior_recess: f32,
}

impl RegionWeights {
    /// Returns semantic weights associated with a Wavefront `.obj` group,
    /// object, or material name (case-insensitive substring match).
    #[must_use]
    pub fn from_group_name(name: &str) -> Self {
        let lower = name.to_ascii_lowercase();
        let mut w = Self::default();
        if lower.contains("rim") || lower.contains("border") || lower.contains("edge") {
            w.rim = 1.0;
        }
        if lower.contains("mons") || lower.contains("pubic") {
            w.mons = 1.0;
        }
        if lower.contains("outer") || lower.contains("majora") {
            w.outer_fold = 1.0;
        }
        if lower.contains("inner") || lower.contains("minora") {
            w.inner_fold = 1.0;
        }
        if lower.contains("hood") || lower.contains("prepuce") || lower.contains("clit") {
            w.hood = 1.0;
        }
        if lower.contains("vestibule") || lower.contains("cleft") {
            w.vestibule = 1.0;
        }
        if lower.contains("aperture") || lower.contains("slit") || lower.contains("introitus") {
            w.aperture_rim = 1.0;
        }
        if lower.contains("posterior") || lower.contains("anus") || lower.contains("perineum") {
            w.posterior_recess = 1.0;
        }
        w
    }

    /// Smooth positional fallback used when an imported `.obj` lacks semantic
    /// group tags so `PelvicParameters` and `PelvicTissueDrive` still work.
    #[must_use]
    pub fn infer_from_local_pos(p: Vec3, is_boundary: bool) -> Self {
        let ax = p.x.abs();
        let c2 = |u: f32| -> f32 {
            let r2 = u * u;
            if r2 >= 1.0 {
                0.0
            } else {
                let q = 1.0 - r2;
                q * q
            }
        };
        Self {
            rim: if is_boundary { 1.0 } else { 0.0 },
            mons: c2(ax / 0.30) * c2((p.z - 0.30) / 0.22),
            outer_fold: c2((ax - 0.14) / 0.12) * c2((p.z - 0.02) / 0.34),
            inner_fold: c2((ax - 0.06) / 0.06) * c2((p.z - 0.01) / 0.24),
            hood: c2(ax / 0.08) * c2((p.z - 0.16) / 0.12),
            vestibule: c2(ax / 0.07) * c2((p.z + 0.02) / 0.16),
            aperture_rim: c2(ax / 0.045) * c2((p.z + 0.02) / 0.10),
            posterior_recess: c2((ax / 0.10).hypot((p.z + 0.32) / 0.12)),
        }
    }

    /// Dominant semantic group name for Wavefront `.obj` export.
    #[must_use]
    pub fn dominant_group_name(self) -> &'static str {
        let pairs = [
            ("rim", self.rim),
            ("mons", self.mons),
            ("outer_fold", self.outer_fold),
            ("inner_fold", self.inner_fold),
            ("hood", self.hood),
            ("vestibule", self.vestibule),
            ("aperture_rim", self.aperture_rim),
            ("posterior_recess", self.posterior_recess),
        ];
        pairs
            .into_iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .filter(|&(_, v)| v > 0.05)
            .map_or("body", |(name, _)| name)
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self {
            rim: self.rim + o.rim,
            mons: self.mons + o.mons,
            outer_fold: self.outer_fold + o.outer_fold,
            inner_fold: self.inner_fold + o.inner_fold,
            hood: self.hood + o.hood,
            vestibule: self.vestibule + o.vestibule,
            aperture_rim: self.aperture_rim + o.aperture_rim,
            posterior_recess: self.posterior_recess + o.posterior_recess,
        }
    }

    #[inline]
    fn scale(self, s: f32) -> Self {
        Self {
            rim: self.rim * s,
            mons: self.mons * s,
            outer_fold: self.outer_fold * s,
            inner_fold: self.inner_fold * s,
            hood: self.hood * s,
            vestibule: self.vestibule * s,
            aperture_rim: self.aperture_rim * s,
            posterior_recess: self.posterior_recess * s,
        }
    }

    #[inline]
    fn clamped(self) -> Self {
        Self {
            rim: self.rim.clamp(0.0, 1.0),
            mons: self.mons.clamp(0.0, 1.0),
            outer_fold: self.outer_fold.clamp(0.0, 1.0),
            inner_fold: self.inner_fold.clamp(0.0, 1.0),
            hood: self.hood.clamp(0.0, 1.0),
            vestibule: self.vestibule.clamp(0.0, 1.0),
            aperture_rim: self.aperture_rim.clamp(0.0, 1.0),
            posterior_recess: self.posterior_recess.clamp(0.0, 1.0),
        }
    }

    #[inline]
    fn max_componentwise(self, o: Self) -> Self {
        Self {
            rim: self.rim.max(o.rim),
            mons: self.mons.max(o.mons),
            outer_fold: self.outer_fold.max(o.outer_fold),
            inner_fold: self.inner_fold.max(o.inner_fold),
            hood: self.hood.max(o.hood),
            vestibule: self.vestibule.max(o.vestibule),
            aperture_rim: self.aperture_rim.max(o.aperture_rim),
            posterior_recess: self.posterior_recess.max(o.posterior_recess),
        }
    }

    #[inline]
    fn is_zero(self) -> bool {
        self.rim == 0.0
            && self.mons == 0.0
            && self.outer_fold == 0.0
            && self.inner_fold == 0.0
            && self.hood == 0.0
            && self.vestibule == 0.0
            && self.aperture_rim == 0.0
            && self.posterior_recess == 0.0
    }
}

/// Parse error returned by [`ControlCage::from_obj`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CageParseError {
    EmptyMesh,
    InvalidVertex { line: usize },
    InvalidFace { line: usize },
    IndexOutOfRange { line: usize, index: i64 },
    DegenerateFace { line: usize },
    NonFinite { line: usize },
}

impl fmt::Display for CageParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyMesh => write!(f, "control cage OBJ has no vertices or faces"),
            Self::InvalidVertex { line } => write!(f, "invalid vertex record on line {line}"),
            Self::InvalidFace { line } => write!(f, "invalid face record on line {line}"),
            Self::IndexOutOfRange { line, index } => {
                write!(f, "face vertex index {index} out of range on line {line}")
            }
            Self::DegenerateFace { line } => write!(f, "face has fewer than 3 vertices on line {line}"),
            Self::NonFinite { line } => write!(f, "non-finite coordinate on line {line}"),
        }
    }
}

impl std::error::Error for CageParseError {}

/// Low-poly polygonal control cage (typically pure quads) in normalized
/// [`crate::PelvicAnchorFrame`] local coordinates.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ControlCage {
    pub vertices: Vec<Vec3>,
    pub faces: Vec<Vec<u32>>,
    pub weights: Vec<RegionWeights>,
    pub creases: Vec<(u32, u32, f32)>,
    pub uvs: Vec<Vec2>,
}

/// Triangulated result of [`ControlCage::subdivide`], still in normalized
/// pelvic local space.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SubdividedMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub indices: Vec<u32>,
    pub uvs: Vec<Vec2>,
    pub weights: Vec<RegionWeights>,
}

#[inline]
fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

fn auto_uvs(vertices: &[Vec3]) -> Vec<Vec2> {
    if vertices.is_empty() {
        return Vec::new();
    }
    let (mut minx, mut maxx) = (f32::MAX, f32::MIN);
    let (mut minz, mut maxz) = (f32::MAX, f32::MIN);
    for p in vertices {
        minx = minx.min(p.x);
        maxx = maxx.max(p.x);
        minz = minz.min(p.z);
        maxz = maxz.max(p.z);
    }
    let sx = (maxx - minx).max(1e-5);
    let sz = (maxz - minz).max(1e-5);
    vertices
        .iter()
        .map(|p| Vec2::new((p.x - minx) / sx, (p.z - minz) / sz))
        .collect()
}

fn boundary_vertex_mask(vertex_count: usize, faces: &[Vec<u32>]) -> Vec<bool> {
    let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::new();
    for f in faces {
        let n = f.len();
        for i in 0..n {
            *edge_counts.entry(edge_key(f[i], f[(i + 1) % n])).or_insert(0) += 1;
        }
    }
    let mut mask = vec![false; vertex_count];
    for (&(a, b), &count) in &edge_counts {
        if count == 1 {
            if let Some(m) = mask.get_mut(a as usize) {
                *m = true;
            }
            if let Some(m) = mask.get_mut(b as usize) {
                *m = true;
            }
        }
    }
    mask
}

impl ControlCage {
    /// Clean, bilaterally symmetric pure-quad starter cage (`9 x 11 = 99`
    /// vertices, `80` quads) ready to import into Blender and sculpt.
    #[must_use]
    pub fn starter_cage() -> Self {
        const NX: usize = 9;
        const NZ: usize = 11;
        let half_w = 0.34f32;
        let half_l = 0.50f32;
        let depth = 0.11f32;

        let c2 = |u: f32| -> f32 {
            let r2 = u * u;
            if r2 >= 1.0 {
                0.0
            } else {
                let q = 1.0 - r2;
                q * q
            }
        };
        let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };

        let mut vertices = Vec::with_capacity(NX * NZ);
        let mut weights = Vec::with_capacity(NX * NZ);
        let mut uvs = Vec::with_capacity(NX * NZ);

        for j in 0..NZ {
            let v = j as f32 / (NZ - 1) as f32;
            let s = -1.0 + 2.0 * v; // -1 posterior -> +1 anterior
            let z = s * half_l;
            let wv = smoothstep(0.0, 0.22, v) * (1.0 - smoothstep(0.78, 1.0, v));

            for i in 0..NX {
                let u = i as f32 / (NX - 1) as f32;
                let r = -1.0 + 2.0 * u; // -1 right -> +1 left
                let x = r * half_w;
                let ar = r.abs();
                let wu = 1.0 - smoothstep(0.75, 1.0, ar);
                let edge_w = wu * wv;
                let is_border = i == 0 || i == NX - 1 || j == 0 || j == NZ - 1;

                // Gentle, organic low-frequency forms (no sharp fins or cliffs).
                let mons = c2(r / 0.78) * c2((s - 0.48) / 0.36);
                let outer = c2((ar - 0.36) / 0.32) * c2((s - 0.04) / 0.62);
                let inner = c2((ar - 0.16) / 0.18) * c2((s - 0.02) / 0.42);
                let hood = c2(r / 0.30) * c2((s - 0.28) / 0.22);
                let vest = c2(r / 0.16) * c2((s + 0.04) / 0.28);
                let ap = c2(r / 0.11) * c2((s + 0.04) / 0.20);
                let post = c2((r / 0.28).hypot((s + 0.56) / 0.24));

                let h = 0.50 * mons + 0.42 * outer + 0.24 * inner + 0.28 * hood
                    - 0.26 * vest
                    - 0.20 * post;
                let y = h * depth * edge_w;

                vertices.push(Vec3::new(x, y, z));
                uvs.push(Vec2::new(u, v));
                weights.push(
                    RegionWeights {
                        rim: if is_border { 1.0 } else { 0.0 },
                        mons: mons * edge_w,
                        outer_fold: outer * edge_w,
                        inner_fold: inner * edge_w,
                        hood: hood * edge_w,
                        vestibule: vest * edge_w,
                        aperture_rim: ap * edge_w,
                        posterior_recess: post * edge_w,
                    }
                    .clamped(),
                );
            }
        }

        let mut faces = Vec::with_capacity((NX - 1) * (NZ - 1));
        for j in 0..(NZ - 1) {
            for i in 0..(NX - 1) {
                let a = (j * NX + i) as u32;
                let b = a + 1;
                let c = a + NX as u32;
                let d = c + 1;
                // Winding [a, c, d, b] yields (+Z) x (+X) = +Y outward normals.
                faces.push(vec![a, c, d, b]);
            }
        }

        Self {
            vertices,
            faces,
            weights,
            creases: Vec::new(),
            uvs,
        }
    }

    /// Parses a Wavefront `.obj` control cage (`v`, `vt`, `f`, `g`/`o`/`usemtl`,
    /// and optional `# crease <a> <b> <weight>` directives).
    pub fn from_obj(src: &str) -> Result<Self, CageParseError> {
        let mut vertices = Vec::new();
        let mut raw_uvs = Vec::new();
        let mut faces = Vec::new();
        let mut face_uvs = Vec::new();
        let mut face_groups: Vec<RegionWeights> = Vec::new();
        let mut creases = Vec::new();
        let mut current_group = RegionWeights::default();
        let mut saw_named_group = false;

        for (idx, raw_line) in src.lines().enumerate() {
            let line_no = idx + 1;
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("# crease ") {
                let mut parts = rest.split_whitespace();
                if let (Some(a), Some(b), Some(w)) = (parts.next(), parts.next(), parts.next())
                    && let (Ok(ai), Ok(bi), Ok(wf)) =
                        (a.parse::<u32>(), b.parse::<u32>(), w.parse::<f32>())
                    && wf.is_finite()
                {
                    creases.push((ai, bi, wf.clamp(0.0, 4.0)));
                }
                continue;
            }
            if line.starts_with('#') {
                continue;
            }
            let mut tokens = line.split_whitespace();
            let Some(head) = tokens.next() else {
                continue;
            };
            match head {
                "v" => {
                    let (Some(xs), Some(ys), Some(zs)) =
                        (tokens.next(), tokens.next(), tokens.next())
                    else {
                        return Err(CageParseError::InvalidVertex { line: line_no });
                    };
                    let (Ok(x), Ok(y), Ok(z)) =
                        (xs.parse::<f32>(), ys.parse::<f32>(), zs.parse::<f32>())
                    else {
                        return Err(CageParseError::InvalidVertex { line: line_no });
                    };
                    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                        return Err(CageParseError::NonFinite { line: line_no });
                    }
                    vertices.push(Vec3::new(x, y, z));
                }
                "vt" => {
                    if let (Some(us), Some(vs)) = (tokens.next(), tokens.next())
                        && let (Ok(u), Ok(v)) = (us.parse::<f32>(), vs.parse::<f32>())
                        && u.is_finite()
                        && v.is_finite()
                    {
                        raw_uvs.push(Vec2::new(u, v));
                    }
                }
                "g" | "o" | "usemtl" => {
                    let name = tokens.collect::<Vec<_>>().join(" ");
                    let w = RegionWeights::from_group_name(&name);
                    if !w.is_zero() {
                        saw_named_group = true;
                    }
                    current_group = w;
                }
                "f" => {
                    let mut fverts = Vec::new();
                    let mut fuv = Vec::new();
                    for tok in tokens {
                        let mut segs = tok.split('/');
                        let Some(v_tok) = segs.next() else {
                            return Err(CageParseError::InvalidFace { line: line_no });
                        };
                        let Ok(v_idx) = v_tok.parse::<i64>() else {
                            return Err(CageParseError::InvalidFace { line: line_no });
                        };
                        let resolved_v = if v_idx > 0 {
                            v_idx - 1
                        } else if v_idx < 0 {
                            vertices.len() as i64 + v_idx
                        } else {
                            return Err(CageParseError::IndexOutOfRange {
                                line: line_no,
                                index: v_idx,
                            });
                        };
                        if resolved_v < 0 || resolved_v as usize >= vertices.len() {
                            return Err(CageParseError::IndexOutOfRange {
                                line: line_no,
                                index: v_idx,
                            });
                        }
                        fverts.push(resolved_v as u32);
                        if let Some(vt_tok) = segs.next()
                            && !vt_tok.is_empty()
                            && let Ok(vt_idx) = vt_tok.parse::<i64>()
                        {
                            let r_vt = if vt_idx > 0 {
                                vt_idx - 1
                            } else {
                                raw_uvs.len() as i64 + vt_idx
                            };
                            if r_vt >= 0 && (r_vt as usize) < raw_uvs.len() {
                                fuv.push(raw_uvs[r_vt as usize]);
                            }
                        }
                    }
                    if fverts.len() < 3 {
                        return Err(CageParseError::DegenerateFace { line: line_no });
                    }
                    faces.push(fverts);
                    face_uvs.push(fuv);
                    face_groups.push(current_group);
                }
                _ => {}
            }
        }

        if vertices.is_empty() || faces.is_empty() {
            return Err(CageParseError::EmptyMesh);
        }

        // Validate crease indices cleanly.
        creases.retain(|&(a, b, _)| (a as usize) < vertices.len() && (b as usize) < vertices.len() && a != b);

        // Assign UVs per vertex (from `vt` if available, else auto planar UV).
        let mut uvs = auto_uvs(&vertices);
        if !raw_uvs.is_empty() {
            let mut uv_acc = vec![Vec2::ZERO; vertices.len()];
            let mut uv_cnt = vec![0u32; vertices.len()];
            for (f, fuv) in faces.iter().zip(&face_uvs) {
                if fuv.len() == f.len() {
                    for (&vi, &uv) in f.iter().zip(fuv) {
                        uv_acc[vi as usize] += uv;
                        uv_cnt[vi as usize] += 1;
                    }
                }
            }
            for i in 0..vertices.len() {
                if uv_cnt[i] > 0 {
                    uvs[i] = uv_acc[i] / uv_cnt[i] as f32;
                }
            }
        }

        // Assign semantic weights from positional fallback + group overrides.
        let boundary = boundary_vertex_mask(vertices.len(), &faces);
        let mut weights: Vec<RegionWeights> = vertices
            .iter()
            .zip(&boundary)
            .map(|(&p, &is_b)| RegionWeights::infer_from_local_pos(p, is_b))
            .collect();
        if saw_named_group {
            for (f, &gw) in faces.iter().zip(&face_groups) {
                if !gw.is_zero() {
                    for &vi in f {
                        let w = &mut weights[vi as usize];
                        *w = w.max_componentwise(gw).clamped();
                    }
                }
            }
        }

        Ok(Self {
            vertices,
            faces,
            weights,
            creases,
            uvs,
        })
    }

    /// Exports this control cage as a Blender-ready Wavefront `.obj` string.
    #[must_use]
    pub fn to_obj(&self) -> String {
        let mut out = String::new();
        out.push_str("# genny-pelvis Catmull-Clark control cage\n");
        out.push_str("# Local space (units of ischial_span_m): +X left, +Y outward, +Z anterior\n");
        out.push_str("# Semantic face groups: rim, mons, outer_fold, inner_fold, hood, vestibule, aperture_rim, posterior_recess\n");
        out.push_str("# Optional crease edges: # crease <v0_zero_based> <v1_zero_based> <weight>\n");
        for p in &self.vertices {
            out.push_str(&format!("v {:.6} {:.6} {:.6}\n", p.x, p.y, p.z));
        }
        for uv in &self.uvs {
            out.push_str(&format!("vt {:.6} {:.6}\n", uv.x, uv.y));
        }
        for &(a, b, w) in &self.creases {
            out.push_str(&format!("# crease {a} {b} {w:.4}\n"));
        }
        let has_uvs = self.uvs.len() == self.vertices.len();
        let mut last_group = "";
        for f in &self.faces {
            if f.is_empty() {
                continue;
            }
            let mut avg = RegionWeights::default();
            for &vi in f {
                if let Some(&w) = self.weights.get(vi as usize) {
                    avg = avg.add(w);
                }
            }
            let group = avg.scale(1.0 / f.len() as f32).dominant_group_name();
            if group != last_group {
                out.push_str(&format!("g {group}\n"));
                last_group = group;
            }
            out.push('f');
            for &vi in f {
                let idx = vi + 1;
                if has_uvs {
                    out.push_str(&format!(" {idx}/{idx}"));
                } else {
                    out.push_str(&format!(" {idx}"));
                }
            }
            out.push('\n');
        }
        out
    }

    /// Runs `levels` (clamped `0..=4`) of pure-Rust Catmull-Clark subdivision
    /// with semi-sharp creases and smooth linear interpolation of UVs and
    /// [`RegionWeights`], then triangulates consistently with area-weighted
    /// welded vertex normals.
    #[must_use]
    pub fn subdivide(&self, levels: u8) -> SubdividedMesh {
        let levels = levels.min(4);
        let mut verts = self.vertices.clone();
        let mut faces = self.faces.clone();
        let mut weights = if self.weights.len() == verts.len() {
            self.weights.clone()
        } else {
            let b = boundary_vertex_mask(verts.len(), &faces);
            verts
                .iter()
                .zip(&b)
                .map(|(&p, &is_b)| RegionWeights::infer_from_local_pos(p, is_b))
                .collect()
        };
        let mut uvs = if self.uvs.len() == verts.len() {
            self.uvs.clone()
        } else {
            auto_uvs(&verts)
        };
        let mut creases: HashMap<(u32, u32), f32> = HashMap::new();
        for &(a, b, w) in &self.creases {
            if w > 0.0 && a != b {
                creases.insert(edge_key(a, b), w.clamp(0.0, 4.0));
            }
        }

        for _ in 0..levels {
            let nv = verts.len();
            let nf = faces.len();
            if nv == 0 || nf == 0 {
                break;
            }

            // 1. Face points (average of each face's corners).
            let mut face_pos = Vec::with_capacity(nf);
            let mut face_uv = Vec::with_capacity(nf);
            let mut face_w = Vec::with_capacity(nf);
            let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
            let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); nv];

            for (fi, f) in faces.iter().enumerate() {
                let mut sp = Vec3::ZERO;
                let mut su = Vec2::ZERO;
                let mut sw = RegionWeights::default();
                let m = f.len();
                for i in 0..m {
                    let v = f[i];
                    sp += verts[v as usize];
                    su += uvs[v as usize];
                    sw = sw.add(weights[v as usize]);
                    vert_faces[v as usize].push(fi);
                    edge_faces.entry(edge_key(v, f[(i + 1) % m])).or_default().push(fi);
                }
                let inv = 1.0 / m as f32;
                face_pos.push(sp * inv);
                face_uv.push(su * inv);
                face_w.push(sw.scale(inv).clamped());
            }

            // 2. Edge points (with boundary & semi-sharp crease handling).
            let mut next_verts = vec![Vec3::ZERO; nv];
            let mut next_uvs = vec![Vec2::ZERO; nv];
            let mut next_weights = vec![RegionWeights::default(); nv];
            let mut vert_edges: Vec<Vec<(u32, u32)>> = vec![Vec::new(); nv];
            let mut edge_point_idx: HashMap<(u32, u32), u32> = HashMap::with_capacity(edge_faces.len());
            let mut edge_order: Vec<(u32, u32)> = edge_faces.keys().copied().collect();
            edge_order.sort_unstable();

            let face_pt_base = nv as u32;
            let mut next_creases: HashMap<(u32, u32), f32> = HashMap::new();

            next_verts.extend(face_pos.iter().copied());
            next_uvs.extend(face_uv.iter().copied());
            next_weights.extend(face_w.iter().copied());

            for e in edge_order {
                let (a, b) = e;
                vert_edges[a as usize].push(e);
                vert_edges[b as usize].push(e);
                let incident = &edge_faces[&e];
                let mid_p = 0.5 * (verts[a as usize] + verts[b as usize]);
                let mid_u = 0.5 * (uvs[a as usize] + uvs[b as usize]);
                let mid_w = weights[a as usize].add(weights[b as usize]).scale(0.5).clamped();

                let ep = if incident.len() == 2 {
                    let smooth_p =
                        0.25 * (verts[a as usize] + verts[b as usize] + face_pos[incident[0]] + face_pos[incident[1]]);
                    if let Some(&cw) = creases.get(&e) {
                        let t = cw.clamp(0.0, 1.0);
                        smooth_p.lerp(mid_p, t)
                    } else {
                        smooth_p
                    }
                } else {
                    mid_p
                };

                let e_idx = next_verts.len() as u32;
                next_verts.push(ep);
                next_uvs.push(mid_u);
                next_weights.push(mid_w);
                edge_point_idx.insert(e, e_idx);

                if let Some(&cw) = creases.get(&e) {
                    let rem = cw - 1.0;
                    if rem > 0.0 {
                        next_creases.insert(edge_key(a, e_idx), rem);
                        next_creases.insert(edge_key(e_idx, b), rem);
                    }
                }
            }

            // 3. Updated original vertex points.
            for v in 0..nv {
                let p = verts[v];
                let inc_f = &vert_faces[v];
                let inc_e = &vert_edges[v];
                let n = inc_f.len();
                if n == 0 || inc_e.is_empty() {
                    next_verts[v] = p;
                    next_uvs[v] = uvs[v];
                    next_weights[v] = weights[v];
                    continue;
                }

                let bnd_nbrs: Vec<u32> = inc_e
                    .iter()
                    .filter(|e| edge_faces[e].len() == 1)
                    .map(|&(a, b)| if a as usize == v { b } else { a })
                    .collect();

                let sharp_nbrs: Vec<(u32, f32)> = inc_e
                    .iter()
                    .filter_map(|e| {
                        let &cw = creases.get(e)?;
                        if cw > 0.0 {
                            let nbr = if e.0 as usize == v { e.1 } else { e.0 };
                            Some((nbr, cw))
                        } else {
                            None
                        }
                    })
                    .collect();

                let updated = if !bnd_nbrs.is_empty() {
                    if bnd_nbrs.len() == 2 && n >= 2 {
                        (verts[bnd_nbrs[0] as usize] + 6.0 * p + verts[bnd_nbrs[1] as usize]) / 8.0
                    } else {
                        // Open boundary corner stays pinned.
                        p
                    }
                } else if n >= 3 && inc_e.len() == n {
                    let mut f_avg = Vec3::ZERO;
                    for &fi in inc_f {
                        f_avg += face_pos[fi];
                    }
                    f_avg /= n as f32;
                    let mut r_avg = Vec3::ZERO;
                    for &(a, b) in inc_e {
                        r_avg += 0.5 * (verts[a as usize] + verts[b as usize]);
                    }
                    r_avg /= inc_e.len() as f32;
                    let nf_f = n as f32;
                    let smooth_p = (f_avg + 2.0 * r_avg + (nf_f - 3.0) * p) / nf_f;
                    if sharp_nbrs.len() >= 3 {
                        p
                    } else if sharp_nbrs.len() == 2 {
                        let avg_c = (0.5 * (sharp_nbrs[0].1 + sharp_nbrs[1].1)).clamp(0.0, 1.0);
                        let crease_p =
                            (verts[sharp_nbrs[0].0 as usize] + 6.0 * p + verts[sharp_nbrs[1].0 as usize]) / 8.0;
                        smooth_p.lerp(crease_p, avg_c)
                    } else {
                        smooth_p
                    }
                } else {
                    p
                };

                next_verts[v] = updated;
                next_uvs[v] = uvs[v];
                next_weights[v] = weights[v];
            }

            // 4. Emit subdivided quads (preserving face winding).
            let mut next_faces = Vec::with_capacity(faces.iter().map(Vec::len).sum());
            for (fi, f) in faces.iter().enumerate() {
                let m = f.len();
                let fp = face_pt_base + fi as u32;
                for i in 0..m {
                    let v = f[i];
                    let v_next = f[(i + 1) % m];
                    let v_prev = f[(i + m - 1) % m];
                    let e_next = edge_point_idx[&edge_key(v, v_next)];
                    let e_prev = edge_point_idx[&edge_key(v_prev, v)];
                    next_faces.push(vec![v, e_next, fp, e_prev]);
                }
            }

            verts = next_verts;
            faces = next_faces;
            uvs = next_uvs;
            weights = next_weights;
            creases = next_creases;
        }

        // Triangulate quads along their shorter diagonal for balanced aspect ratios.
        let mut indices = Vec::with_capacity(faces.len() * 6);
        for f in &faces {
            let m = f.len();
            if m == 4 {
                let (a, b, c, d) = (f[0], f[1], f[2], f[3]);
                let d_ac = verts[a as usize].distance_squared(verts[c as usize]);
                let d_bd = verts[b as usize].distance_squared(verts[d as usize]);
                if d_ac <= d_bd {
                    indices.extend_from_slice(&[a, b, c, a, c, d]);
                } else {
                    indices.extend_from_slice(&[a, b, d, b, c, d]);
                }
            } else if m >= 3 {
                for i in 1..(m - 1) {
                    indices.extend_from_slice(&[f[0], f[i], f[i + 1]]);
                }
            }
        }

        // Welded area-weighted smooth normals.
        let mut normals = vec![Vec3::ZERO; verts.len()];
        for tri in indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let fn_ = (verts[i1] - verts[i0]).cross(verts[i2] - verts[i0]);
            normals[i0] += fn_;
            normals[i1] += fn_;
            normals[i2] += fn_;
        }
        for n in &mut normals {
            *n = n.try_normalize().unwrap_or(Vec3::Y);
        }

        SubdividedMesh {
            positions: verts,
            normals,
            indices,
            uvs,
            weights,
        }
    }
}
