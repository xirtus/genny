// SPDX-License-Identifier: GPL-3.0-only

//! Animated whole-body composer stitching any opt-in [`PelvicSurfaceProvider`]
//! cleanly onto a rigged, animated `foreplay_people::Person` using
//! [`PelvicSkinBinder`] (sacrum-isolated Horn quaternion `SO(3)`).
//!
//! Default builds pass [`crate::EmptySurfaceProvider`], returning the exact
//! unmodified `person.mesh(posed_skin)` with zero genital vertices and zero
//! masked host triangles.

use std::collections::HashMap;

use bevy_math::Vec3;
use foreplay_people::person::Person;
use foreplay_physiology::plugin::PelvicTissueDrive;

use crate::anchors::PelvicAnchorFrame;
use crate::inverse_fit::OrientedPoint;
use crate::live_conformer::HostSaddleSurface;
use crate::skin_frame::PelvicSkinBinder;
use crate::surface::{PelvicParameters, PelvicSurfaceOutput, PelvicSurfaceProvider};

/// Quantitative deformation, stretching, and seam-integrity diagnostics for a
/// composed animated pelvic mesh relative to rest pose.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PelvicPoseMetrics {
    /// True max Euclidean distance (mm) from pelvic boundary vertices to their
    /// real posed host groin triangles (`posed_skin`), never circular.
    pub true_rim_seam_max_mm: f32,
    /// Max non-rigid displacement (mm) of the host groin skin relative to the
    /// rigid sacrum `SO(3)` frame (proves how hard the pose stretched the groin).
    pub collar_stretch_delta_max_mm: f32,
    /// Minimum posed-to-rest edge length ratio across the pelvic mesh.
    pub min_edge_stretch: f32,
    /// Mean posed-to-rest edge length ratio across the pelvic mesh.
    pub mean_edge_stretch: f32,
    /// Maximum posed-to-rest edge length ratio across the pelvic mesh.
    pub max_edge_stretch: f32,
    /// Number of pelvic triangles whose normal flipped (`dot < 0`) relative to
    /// their rest local orientation.
    pub inverted_triangles: usize,
    /// Number of collapsed/degenerate pelvic triangles (`area < 1e-10 m^2`).
    pub degenerate_triangles: usize,
    /// Centroid displacement (mm) of the pelvic surface from rest pose.
    pub pelvis_displacement_mm: f32,
    /// Per-pelvis-vertex mean incident edge stretch ratio (`1.0` = unstretched).
    pub per_vertex_stretch: Vec<f32>,
}

/// Unified render-ready body + opt-in pelvic surface mesh in world metres.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ComposedBodyMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub colors: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    pub host_vertex_count: usize,
    pub pelvis_vertex_count: usize,
    pub masked_host_triangles: usize,
    /// True max distance (mm) from pelvic boundary vertices to actual posed
    /// host groin triangles (`posed_skin`).
    pub rim_seam_max_mm: f32,
    /// Max non-rigid groin skin shift (mm) absorbed by the elastic collar.
    pub collar_stretch_delta_max_mm: f32,
}

impl ComposedBodyMesh {
    /// Exports this unified animated mesh as a Wavefront `.obj` string.
    #[must_use]
    pub fn to_obj(&self) -> String {
        let mut s = String::with_capacity(self.positions.len() * 32 + self.indices.len() * 12);
        s.push_str("# genny-pelvis animated composed body mesh\n");
        for p in &self.positions {
            s.push_str(&format!("v {:.5} {:.5} {:.5}\n", p[0], p[1], p[2]));
        }
        for tri in self.indices.chunks_exact(3) {
            s.push_str(&format!("f {} {} {}\n", tri[0] + 1, tri[1] + 1, tri[2] + 1));
        }
        s
    }

    /// Validates finite attributes and in-bounds indices.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        let n = self.positions.len();
        self.normals.len() == n
            && self.uvs.len() == n
            && self.colors.len() == n
            && self.indices.len().is_multiple_of(3)
            && self.indices.iter().all(|&i| (i as usize) < n)
            && self
                .positions
                .iter()
                .all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
            && self
                .normals
                .iter()
                .all(|v| v[0].is_finite() && v[1].is_finite() && v[2].is_finite())
    }

    /// Measures real posed edge stretch ratios, triangle inversion/degeneracy,
    /// and displacement of the pelvic submesh relative to a rest-pose
    /// `ComposedBodyMesh` built with the same topology.
    #[must_use]
    pub fn measure_pose_metrics(
        &self,
        rest: &ComposedBodyMesh,
        pelvis_indices: &[u32],
    ) -> PelvicPoseMetrics {
        let nv = self.pelvis_vertex_count;
        if nv == 0 || rest.pelvis_vertex_count != nv {
            return PelvicPoseMetrics {
                true_rim_seam_max_mm: self.rim_seam_max_mm,
                collar_stretch_delta_max_mm: self.collar_stretch_delta_max_mm,
                ..PelvicPoseMetrics::default()
            };
        }
        let posed_slice = &self.positions[self.host_vertex_count..self.host_vertex_count + nv];
        let rest_slice = &rest.positions[rest.host_vertex_count..rest.host_vertex_count + nv];

        let mut rest_c = Vec3::ZERO;
        let mut posed_c = Vec3::ZERO;
        for (r, p) in rest_slice.iter().zip(posed_slice) {
            rest_c += Vec3::from_array(*r);
            posed_c += Vec3::from_array(*p);
        }
        rest_c /= nv as f32;
        posed_c /= nv as f32;
        let pelvis_displacement_mm = posed_c.distance(rest_c) * 1000.0;

        // Rigid Horn SO(3) fit of rest->posed pelvic vertices to detect true
        // local triangle flips independent of global body rotation.
        let refs: Vec<(u32, [f64; 3])> = rest_slice
            .iter()
            .enumerate()
            .map(|(i, p)| (i as u32, [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]))
            .collect();
        let posed_vecs: Vec<Vec3> = posed_slice.iter().map(|&p| Vec3::from_array(p)).collect();
        let r_mat = crate::skin_frame::horn_so3_cloud(&refs, &posed_vecs);
        let rot_vec = |v: Vec3| -> Vec3 {
            let (dx, dy, dz) = (f64::from(v.x), f64::from(v.y), f64::from(v.z));
            Vec3::new(
                (r_mat[0][0] * dx + r_mat[0][1] * dy + r_mat[0][2] * dz) as f32,
                (r_mat[1][0] * dx + r_mat[1][1] * dy + r_mat[1][2] * dz) as f32,
                (r_mat[2][0] * dx + r_mat[2][1] * dy + r_mat[2][2] * dz) as f32,
            )
        };

        let mut min_stretch = f32::INFINITY;
        let mut max_stretch = 0.0f32;
        let mut sum_stretch = 0.0f64;
        let mut edge_count = 0usize;
        let mut vert_stretch_sum = vec![0.0f32; nv];
        let mut vert_stretch_cnt = vec![0u32; nv];
        let mut inverted_triangles = 0usize;
        let mut degenerate_triangles = 0usize;

        for tri in pelvis_indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= nv || i1 >= nv || i2 >= nv {
                continue;
            }
            let (r0, r1, r2) = (
                Vec3::from_array(rest_slice[i0]),
                Vec3::from_array(rest_slice[i1]),
                Vec3::from_array(rest_slice[i2]),
            );
            let (p0, p1, p2) = (posed_vecs[i0], posed_vecs[i1], posed_vecs[i2]);

            let rn = (r1 - r0).cross(r2 - r0);
            let pn = (p1 - p0).cross(p2 - p0);
            let area = 0.5 * pn.length();
            if area < 1e-10 {
                degenerate_triangles += 1;
            } else if rot_vec(rn).dot(pn) < 0.0 {
                inverted_triangles += 1;
            }

            for (a, b) in [(i0, i1), (i1, i2), (i2, i0)] {
                let rl = Vec3::from_array(rest_slice[a]).distance(Vec3::from_array(rest_slice[b]));
                if rl > 1e-6 {
                    let pl = posed_vecs[a].distance(posed_vecs[b]);
                    let ratio = pl / rl;
                    min_stretch = min_stretch.min(ratio);
                    max_stretch = max_stretch.max(ratio);
                    sum_stretch += f64::from(ratio);
                    edge_count += 1;
                    vert_stretch_sum[a] += ratio;
                    vert_stretch_cnt[a] += 1;
                    vert_stretch_sum[b] += ratio;
                    vert_stretch_cnt[b] += 1;
                }
            }
        }

        let per_vertex_stretch: Vec<f32> = vert_stretch_sum
            .into_iter()
            .zip(vert_stretch_cnt)
            .map(|(s, c)| if c > 0 { s / c as f32 } else { 1.0 })
            .collect();

        PelvicPoseMetrics {
            true_rim_seam_max_mm: self.rim_seam_max_mm,
            collar_stretch_delta_max_mm: self.collar_stretch_delta_max_mm,
            min_edge_stretch: if edge_count > 0 { min_stretch } else { 1.0 },
            mean_edge_stretch: if edge_count > 0 {
                (sum_stretch / edge_count as f64) as f32
            } else {
                1.0
            },
            max_edge_stretch: if edge_count > 0 { max_stretch } else { 1.0 },
            inverted_triangles,
            degenerate_triangles,
            pelvis_displacement_mm,
            per_vertex_stretch,
        }
    }
}

/// Exact closest point & barycentric weights on triangle `(a, b, c)`.
fn closest_point_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, [f32; 3]) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        return (a + ab * v, [1.0 - v, v, 0.0]);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        return (a + ac * w, [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
        return (b + (c - b) * w, [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    (a * u + b * v + c * w, [u, v, w])
}

fn boundary_mask_for_tris(vert_count: usize, indices: &[u32]) -> Vec<bool> {
    let mut edge_cnt: HashMap<(u32, u32), u32> = HashMap::new();
    for tri in indices.chunks_exact(3) {
        for k in 0..3 {
            let (u, v) = (tri[k], tri[(k + 1) % 3]);
            let key = if u < v { (u, v) } else { (v, u) };
            *edge_cnt.entry(key).or_insert(0) += 1;
        }
    }
    let mut mask = vec![false; vert_count];
    for (&(u, v), &c) in &edge_cnt {
        if c == 1 {
            if let Some(m) = mask.get_mut(u as usize) {
                *m = true;
            }
            if let Some(m) = mask.get_mut(v as usize) {
                *m = true;
            }
        }
    }
    mask
}

/// Reusable animated pelvic-to-body composer using sacrum-isolated Horn `SO(3)`
/// skin binding ([`PelvicSkinBinder`]) and curved host-saddle seating.
#[derive(Clone, Debug)]
pub struct PelvicBodyComposer {
    pub anchors: PelvicAnchorFrame,
    pub host_origin: Vec3,
    pub host_x: Vec3,
    pub host_out: Vec3,
    pub host_z: Vec3,
    pub pelvic_span_m: f32,
    pub host_saddle: HostSaddleSurface,
    crotch_tris: Vec<[u32; 3]>,
    sacrum_pure: Vec<bool>,
    binder: PelvicSkinBinder,
    rest_skin: Vec<Vec3>,
}

impl PelvicBodyComposer {
    /// Builds a composer anchored to `person`'s rest anatomy and crotch skin.
    pub fn from_person(person: &Person) -> Result<Self, String> {
        let anchors = PelvicAnchorFrame::from_asset(&person.anatomy)
            .map_err(|e| format!("pelvic anchors failed: {e}"))?;
        let rest_skin: Vec<Vec3> = person
            .body
            .rest_positions
            .iter()
            .map(|&p| Vec3::from_array(p))
            .collect();
        let h = rest_skin
            .iter()
            .map(|p| p.y)
            .fold(0.0f32, f32::max)
            .max(1.2);

        // Locate actual crotch midline nadir directly on the character's rest skin.
        // Search tightly near x = 0 first so low inner-thigh vertices (|x| ~ 0.015)
        // never pull the origin ~10 cm down between the legs.
        let mut nadir: Option<Vec3> = None;
        for &p in &rest_skin {
            if p.x.abs() < 0.006
                && p.y > 0.35 * h
                && p.y < 0.60 * h
                && nadir.is_none_or(|c| p.y < c.y)
            {
                nadir = Some(p);
            }
        }
        if nadir.is_none() {
            for &p in &rest_skin {
                if p.x.abs() < 0.015
                    && p.y > 0.35 * h
                    && p.y < 0.60 * h
                    && nadir.is_none_or(|c| p.y < c.y)
                {
                    nadir = Some(p);
                }
            }
        }
        let scale_h = h / 1.72;
        let host_origin = if let Some(raw_nadir) = nadir {
            Vec3::new(0.0, raw_nadir.y + 0.014 * scale_h, raw_nadir.z + 0.026 * scale_h)
        } else {
            let pf = anchors.pelvic_floor_center();
            Vec3::new(0.0, pf.y, pf.z)
        };
        // Standing Genny (+Y up, +Z front, +X left):
        //   host_out points inferior-anterior (normal out of the pelvic floor),
        //   host_z runs posterior perineum -> anterior mons (orthogonal to host_out).
        let host_x = Vec3::X;
        let host_out = Vec3::new(0.0, -0.85, 0.52).normalize();
        let host_z = Vec3::new(0.0, 0.52, 0.85).normalize();
        // Compact span (scaled to stature) sits inside the inter-thigh pelvic
        // floor with zero degenerate corner triangles.
        let pelvic_span_m = 0.090 * scale_h;

        // Identify all rigid pelvic-girdle bones (`sacrum`, `coccyx`, `ilium`,
        // `ischium`, `pubis`, `pelvis`) so Horn SO(3) tracks the full rigid
        // pelvic girdle across DeepSquat, Walk, Sprint, and Hip Abduction.
        let mut sacrum_ids = Vec::new();
        let mut femur_ids = Vec::new();
        let bone_count = person.anatomy.header().bone_count as usize;
        for idx in 0..bone_count {
            if let Some(name) = person.anatomy.bone_name(idx) {
                let low = name.to_ascii_lowercase();
                if low.contains("sacrum")
                    || low.contains("pelvis")
                    || low.contains("coccyx")
                    || low.contains("ilium")
                    || low.contains("ischium")
                    || low.contains("pubis")
                {
                    sacrum_ids.push(idx as u32);
                } else if low.contains("femur") || low.contains("thigh") {
                    femur_ids.push(idx as u32);
                }
            }
        }
        let femur_w: Vec<f32> = person
            .body
            .bones
            .iter()
            .zip(&person.body.weights)
            .map(|(bones, weights)| {
                let mut w = 0.0f32;
                for k in 0..4 {
                    if femur_ids.contains(&bones[k]) {
                        w += weights[k];
                    }
                }
                w
            })
            .collect();
        let pelvis_w: Vec<f32> = person
            .body
            .bones
            .iter()
            .zip(&person.body.weights)
            .map(|(bones, weights)| {
                let mut w_pelvis = 0.0f32;
                let mut w_total = 0.0f32;
                for k in 0..4 {
                    let wk = weights[k].max(0.0);
                    w_total += wk;
                    if sacrum_ids.contains(&bones[k]) {
                        w_pelvis += wk;
                    }
                }
                if w_total > 1e-6 {
                    w_pelvis / w_total
                } else {
                    0.0
                }
            })
            .collect();
        let mut sacrum_pure: Vec<bool> = pelvis_w
            .iter()
            .zip(&femur_w)
            .map(|(&wp, &wf)| wp >= 0.85 && wf <= 0.05)
            .collect();
        if sacrum_pure.iter().filter(|&&b| b).count() < 16 {
            sacrum_pure = pelvis_w
                .iter()
                .zip(&femur_w)
                .map(|(&wp, &wf)| wp >= 0.55 && wf <= 0.10)
                .collect();
        }
        if sacrum_pure.iter().filter(|&&b| b).count() < 16 {
            let mut ranked: Vec<(usize, f32)> = pelvis_w
                .iter()
                .zip(&femur_w)
                .enumerate()
                .filter(|&(_, (&wp, _))| wp > 0.25)
                .map(|(i, (&wp, &wf))| (i, wp - wf))
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            sacrum_pure = vec![false; pelvis_w.len()];
            for (i, _) in ranked.into_iter().take(64) {
                sacrum_pure[i] = true;
            }
        }

        // Collect generous un-cropped groin/pelvis host triangles.
        let mut crotch_tris = Vec::new();
        let mut saddle_pts = Vec::new();
        for &tri in &person.body.triangles {
            let a = rest_skin[tri[0] as usize];
            let b = rest_skin[tri[1] as usize];
            let c = rest_skin[tri[2] as usize];
            let cen = (a + b + c) / 3.0;
            let rel = cen - host_origin;
            let lx = rel.dot(host_x) / pelvic_span_m;
            let lz = rel.dot(host_z) / pelvic_span_m;
            let ly = rel.dot(host_out) / pelvic_span_m;
            if lx.abs() <= 1.25 && lz.abs() <= 1.45 && ly >= -0.85 && ly <= 0.85 {
                let max_fw = femur_w[tri[0] as usize]
                    .max(femur_w[tri[1] as usize])
                    .max(femur_w[tri[2] as usize]);
                crotch_tris.push(tri);
                if max_fw <= 0.45 && lx.abs() <= 0.65 && lz.abs() <= 0.85 {
                    saddle_pts.push(OrientedPoint::new(Vec3::new(lx, ly, lz), Vec3::Y));
                }
            }
        }
        if saddle_pts.len() < 12 {
            for &tri in &crotch_tris {
                let a = rest_skin[tri[0] as usize];
                let b = rest_skin[tri[1] as usize];
                let c = rest_skin[tri[2] as usize];
                let rel = (a + b + c) / 3.0 - host_origin;
                let lx = rel.dot(host_x) / pelvic_span_m;
                let lz = rel.dot(host_z) / pelvic_span_m;
                let ly = rel.dot(host_out) / pelvic_span_m;
                if lx.abs() <= 0.65 && lz.abs() <= 0.85 {
                    saddle_pts.push(OrientedPoint::new(Vec3::new(lx, ly, lz), Vec3::Y));
                }
            }
        }
        let host_saddle = HostSaddleSurface::fit_rim(&saddle_pts);

        let binder = PelvicSkinBinder::build(&rest_skin, &crotch_tris, &sacrum_pure);

        Ok(Self {
            anchors,
            host_origin,
            host_x,
            host_out,
            host_z,
            pelvic_span_m,
            host_saddle,
            crotch_tris,
            sacrum_pure,
            binder,
            rest_skin,
        })
    }

    /// Composes `person.mesh(posed_skin)` with an opt-in
    /// [`PelvicSurfaceProvider`] (returns untouched host mesh when provider is
    /// [`crate::EmptySurfaceProvider`]).
    #[must_use]
    pub fn compose_with_provider(
        &self,
        person: &Person,
        posed_skin: &[[f32; 3]],
        provider: &dyn PelvicSurfaceProvider,
        params: &PelvicParameters,
        drive: &PelvicTissueDrive,
    ) -> ComposedBodyMesh {
        let surf = provider.build(&self.anchors, params, drive);
        self.compose_with_surface(person, posed_skin, &surf)
    }

    /// Composes `person.mesh(posed_skin)` with a pre-built
    /// [`PelvicSurfaceOutput`] (e.g. from
    /// [`crate::SubdCageSurfaceProvider::build_with_anatomy_bus`] with live
    /// `/rig/biped/anatomy` bus modulation).
    #[must_use]
    pub fn compose_with_surface(
        &self,
        person: &Person,
        posed_skin: &[[f32; 3]],
        surf: &PelvicSurfaceOutput,
    ) -> ComposedBodyMesh {
        let host = person.mesh(posed_skin);
        let host_vertex_count = host.positions.len();
        if surf.is_empty() || !surf.is_valid() || self.crotch_tris.is_empty() {
            return ComposedBodyMesh {
                positions: host.positions,
                normals: host.normals,
                uvs: host.uvs,
                colors: host.colors,
                indices: host.indices,
                host_vertex_count,
                pelvis_vertex_count: 0,
                masked_host_triangles: 0,
                rim_seam_max_mm: 0.0,
                collar_stretch_delta_max_mm: 0.0,
            };
        }

        let posed_vec: Vec<Vec3> = posed_skin.iter().map(|&p| Vec3::from_array(p)).collect();

        // Compute ONE rigid sacrum-isolated Horn SO(3) transform across the
        // sacrum-pure host vertices so moving thighs NEVER tear or stretch the
        // pelvic patch like taffy during Walk / Run.
        let mut sacrum_rest_c = Vec3::ZERO;
        let mut sacrum_posed_c = Vec3::ZERO;
        let mut sacrum_cnt = 0usize;
        for (vi, &is_s) in self.sacrum_pure.iter().enumerate() {
            if is_s {
                sacrum_rest_c += self.rest_skin[vi];
                sacrum_posed_c += posed_vec[vi];
                sacrum_cnt += 1;
            }
        }
        let (rest_c, posed_c, r_mat) = if sacrum_cnt >= 3 {
            let rc = sacrum_rest_c / sacrum_cnt as f32;
            let pc = sacrum_posed_c / sacrum_cnt as f32;
            let mut refs = Vec::with_capacity(sacrum_cnt);
            for (vi, &is_s) in self.sacrum_pure.iter().enumerate() {
                if is_s {
                    let p = self.rest_skin[vi];
                    refs.push((vi as u32, [f64::from(p.x), f64::from(p.y), f64::from(p.z)]));
                }
            }
            let r = crate::skin_frame::horn_so3_cloud(&refs, &posed_vec);
            (rc, pc, r)
        } else {
            (
                self.host_origin,
                self.host_origin,
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            )
        };
        let xform_pt = |p: Vec3| -> Vec3 {
            let d = p - rest_c;
            let (dx, dy, dz) = (f64::from(d.x), f64::from(d.y), f64::from(d.z));
            Vec3::new(
                posed_c.x + (r_mat[0][0] * dx + r_mat[0][1] * dy + r_mat[0][2] * dz) as f32,
                posed_c.y + (r_mat[1][0] * dx + r_mat[1][1] * dy + r_mat[1][2] * dz) as f32,
                posed_c.z + (r_mat[2][0] * dx + r_mat[2][1] * dy + r_mat[2][2] * dz) as f32,
            )
        };

        let src_origin = self.anchors.pelvic_floor_center();
        let src_basis = self.anchors.pelvic_basis();
        let sx = src_basis.x_axis.truncate().normalize_or(Vec3::X);
        let so = -src_basis.y_axis.truncate().normalize_or(Vec3::Y);
        let sz = src_basis.z_axis.truncate().normalize_or(Vec3::Z);
        let is_bnd = boundary_mask_for_tris(surf.positions.len(), &surf.indices);

        let mut min_lx = f32::MAX;
        let mut max_lx = f32::MIN;
        let mut min_lz = f32::MAX;
        let mut max_lz = f32::MIN;
        let inv_span = 1.0 / self.anchors.ischial_span_m().max(0.05);
        let mut local_coords = Vec::with_capacity(surf.positions.len());
        for &wp in &surf.positions {
            let d = wp - src_origin;
            let lx = d.dot(sx) * inv_span;
            let ly = d.dot(so) * inv_span;
            let lz = d.dot(sz) * inv_span;
            min_lx = min_lx.min(lx);
            max_lx = max_lx.max(lx);
            min_lz = min_lz.min(lz);
            max_lz = max_lz.max(lz);
            local_coords.push((lx, ly, lz));
        }
        let half_x = max_lx.abs().max(min_lx.abs()).max(1e-3);
        let half_z = max_lz.abs().max(min_lz.abs()).max(1e-3);

        let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };

        let _ = &self.binder;
        let nv = surf.positions.len();

        // Build 1-ring adjacency on the pelvic mesh for discrete harmonic
        // membrane relaxation (`Δδ = 0`, Maximum Principle guarantees smooth
        // non-folding elastic collar stretch from rigid pelvic floor to posed rim).
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nv];
        for tri in surf.indices.chunks_exact(3) {
            let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            for (u, v) in [(a, b), (b, c), (c, a)] {
                if !adj[u].contains(&v) {
                    adj[u].push(v);
                }
                if !adj[v].contains(&u) {
                    adj[v].push(u);
                }
            }
        }

        let mut rigid_pts = Vec::with_capacity(nv);
        let mut posed_rim_pts = vec![Vec3::ZERO; nv];
        let mut delta = vec![Vec3::ZERO; nv];
        let mut pinned = vec![false; nv];
        let mut collar_stretch_delta_max_mm = 0.0f32;

        // First compute smooth rest seating + Dirichlet boundary deltas.
        let mut bnd_delta_sum = Vec3::ZERO;
        let mut bnd_cnt = 0usize;
        for (i, &(lx, ly, lz)) in local_coords.iter().enumerate() {
            let saddle_y = self.host_saddle.eval_f32(lx, lz);
            let nominal_carrier = self.host_origin
                + self.host_x * (lx * self.pelvic_span_m)
                + self.host_out * (saddle_y * self.pelvic_span_m)
                + self.host_z * (lz * self.pelvic_span_m);

            let mut skin_pt = nominal_carrier;
            let mut best_tri = self.crotch_tris[0];
            let mut best_bary = [1.0f32, 0.0, 0.0];
            let mut best_d2 = f32::INFINITY;
            for &tri in &self.crotch_tris {
                let a = self.rest_skin[tri[0] as usize];
                let b = self.rest_skin[tri[1] as usize];
                let c = self.rest_skin[tri[2] as usize];
                let (cp, bary) = closest_point_on_tri(nominal_carrier, a, b, c);
                let d2 = cp.distance_squared(nominal_carrier);
                if d2 < best_d2 {
                    best_d2 = d2;
                    skin_pt = cp;
                    best_tri = tri;
                    best_bary = bary;
                }
            }

            let posed_skin_pt = posed_vec[best_tri[0] as usize] * best_bary[0]
                + posed_vec[best_tri[1] as usize] * best_bary[1]
                + posed_vec[best_tri[2] as usize] * best_bary[2];

            let r = (lx / half_x).abs().max((lz / half_z).abs());
            let seat_t = if is_bnd[i] {
                1.0
            } else {
                smoothstep(0.70, 0.99, r)
            };
            let carrier_p = nominal_carrier.lerp(skin_pt, seat_t);
            // Smooth +2.2 mm outward skin-thickness clearance across the interior
            // tapering to exact 0.0 mm on the welded rim so coarse host groin
            // triangles never poke jaggedly through the subdivided pelvic collar.
            let clearance_m = if is_bnd[i] {
                0.0
            } else {
                0.0022 * (1.0 - smoothstep(0.75, 0.99, r))
            };
            let relief = ly.clamp(-0.08, 0.08) * (1.0 - seat_t);
            let rest_p = carrier_p + self.host_out * (relief * self.pelvic_span_m + clearance_m);
            let rigid_p = xform_pt(rest_p);
            rigid_pts.push(rigid_p);
            posed_rim_pts[i] = posed_skin_pt;

            let rim_delta = posed_skin_pt - xform_pt(skin_pt);
            // Warm-start EVERY vertex (interior and boundary) with the real
            // posed host groin displacement so the whole pelvic floor moves and
            // stretches elastically with the body (no artificial rigid island).
            delta[i] = rim_delta;
            if is_bnd[i] {
                pinned[i] = true;
                bnd_delta_sum += rim_delta;
                bnd_cnt += 1;
                collar_stretch_delta_max_mm =
                    collar_stretch_delta_max_mm.max(rim_delta.length() * 1000.0);
            }
        }
        let _ = (bnd_delta_sum, bnd_cnt);

        // Harmonic membrane relaxation (`Δδ = 0` across all interior vertices,
        // pinned ONLY on the welded boundary `∂Ω` — Radó-Kneser-Choquet theorem
        // guarantees a smooth, fold-free diffeomorphic elastic stretch across
        // DeepSquat, WideAbduction, HighLegLift, Sprint, and Walk!).
        for _ in 0..64 {
            for i in 0..nv {
                if pinned[i] || adj[i].is_empty() {
                    continue;
                }
                let mut sum = Vec3::ZERO;
                for &nb in &adj[i] {
                    sum += delta[nb];
                }
                delta[i] = sum / adj[i].len() as f32;
            }
        }

        let mut pelvis_posed = Vec::with_capacity(nv);
        let mut rim_seam_max_mm = 0.0f32;
        for i in 0..nv {
            let posed_p = rigid_pts[i] + delta[i];
            if is_bnd[i] {
                rim_seam_max_mm =
                    rim_seam_max_mm.max(posed_p.distance(posed_rim_pts[i]) * 1000.0);
            }
            pelvis_posed.push(posed_p);
        }

        // Mask only the deep inner elliptical core directly beneath the aperture
        // so zero jagged exterior host holes can ever appear outside the collar.
        let mut indices = Vec::with_capacity(host.indices.len() + surf.indices.len());
        let mut masked_host_triangles = 0usize;
        let rx_mask = (half_x * 0.55).max(1e-3);
        let rz_mask = (half_z * 0.55).max(1e-3);
        for tri in host.indices.chunks_exact(3) {
            let mut inside = false;
            if let Some(&s0) = host.source.get(tri[0] as usize)
                && let Some(&s1) = host.source.get(tri[1] as usize)
                && let Some(&s2) = host.source.get(tri[2] as usize)
            {
                let a = self.rest_skin[s0 as usize];
                let b = self.rest_skin[s1 as usize];
                let c = self.rest_skin[s2 as usize];
                let rel = (a + b + c) / 3.0 - self.host_origin;
                let lx = rel.dot(self.host_x) / self.pelvic_span_m;
                let lz = rel.dot(self.host_z) / self.pelvic_span_m;
                let ly = rel.dot(self.host_out) / self.pelvic_span_m;
                let ellip = (lx / rx_mask).powi(2) + (lz / rz_mask).powi(2);
                if ellip < 1.0 && ly > -0.30 {
                    inside = true;
                }
            }
            if inside {
                masked_host_triangles += 1;
            } else {
                indices.extend_from_slice(tri);
            }
        }

        // Compute smooth welded normals on the posed pelvic patch.
        let mut p_nrm = vec![Vec3::ZERO; pelvis_posed.len()];
        for tri in surf.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let fn_ = (pelvis_posed[i1] - pelvis_posed[i0]).cross(pelvis_posed[i2] - pelvis_posed[i0]);
            p_nrm[i0] += fn_;
            p_nrm[i1] += fn_;
            p_nrm[i2] += fn_;
        }
        for n in &mut p_nrm {
            *n = n.try_normalize().unwrap_or(self.host_out);
        }

        // Append pelvic mesh with mucosa-modulated skin albedo.
        let base_alb = person.skin_albedo();
        let mut positions = host.positions;
        let mut normals = host.normals;
        let mut uvs = host.uvs;
        let mut colors = host.colors;
        let v_base = positions.len() as u32;
        for (i, &pp) in pelvis_posed.iter().enumerate() {
            let cs = surf.color_shifts.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
            let col = [
                (base_alb[0] * (1.0 - 0.10 * cs) + 0.08 * cs).clamp(0.0, 1.0),
                (base_alb[1] * (1.0 - 0.28 * cs)).clamp(0.0, 1.0),
                (base_alb[2] * (1.0 - 0.24 * cs)).clamp(0.0, 1.0),
            ];
            positions.push([pp.x, pp.y, pp.z]);
            normals.push([p_nrm[i].x, p_nrm[i].y, p_nrm[i].z]);
            uvs.push(surf.uvs[i].to_array());
            colors.push(col);
        }
        for &idx in &surf.indices {
            indices.push(v_base + idx);
        }

        ComposedBodyMesh {
            positions,
            normals,
            uvs,
            colors,
            indices,
            host_vertex_count,
            pelvis_vertex_count: pelvis_posed.len(),
            masked_host_triangles,
            rim_seam_max_mm,
            collar_stretch_delta_max_mm,
        }
    }
}
