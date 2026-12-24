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
    pub rim_seam_max_mm: f32,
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
        // Compact span (scaled to stature) sits strictly inside the inter-thigh gap.
        let pelvic_span_m = 0.092 * scale_h;

        // Identify sacrum/pelvis-pure vertices from Genny's skeleton weights first
        // so thigh-dominant triangles never stretch the pelvic patch during Walk/Run.
        let mut sacrum_ids = Vec::new();
        let mut femur_ids = Vec::new();
        let bone_count = person.anatomy.header().bone_count as usize;
        for idx in 0..bone_count {
            if let Some(name) = person.anatomy.bone_name(idx) {
                let low = name.to_ascii_lowercase();
                if low.contains("sacrum") || low.contains("pelvis") || low.contains("coccyx") {
                    sacrum_ids.push(idx as u32);
                } else if low.contains("femur") || low.contains("thigh") {
                    femur_ids.push(idx as u32);
                }
            }
        }
        let sacrum_pure: Vec<bool> = person
            .body
            .bones
            .iter()
            .zip(&person.body.weights)
            .map(|(bones, weights)| {
                let mut w_pelvis = 0.0f32;
                for k in 0..4 {
                    if sacrum_ids.contains(&bones[k]) {
                        w_pelvis += weights[k];
                    }
                }
                w_pelvis >= 0.85
            })
            .collect();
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

        // Collect nearby pelvis-dominated crotch triangles for clean seating & binding.
        let mut crotch_tris = Vec::new();
        let mut saddle_pts = Vec::new();
        for &tri in &person.body.triangles {
            let max_fw = femur_w[tri[0] as usize]
                .max(femur_w[tri[1] as usize])
                .max(femur_w[tri[2] as usize]);
            if max_fw > 0.45 {
                continue;
            }
            let a = rest_skin[tri[0] as usize];
            let b = rest_skin[tri[1] as usize];
            let c = rest_skin[tri[2] as usize];
            let cen = (a + b + c) / 3.0;
            let rel = cen - host_origin;
            let lx = rel.dot(host_x) / pelvic_span_m;
            let lz = rel.dot(host_z) / pelvic_span_m;
            let ly = rel.dot(host_out) / pelvic_span_m;
            if lx.abs() <= 0.60 && lz.abs() <= 0.80 && ly >= -0.70 && ly <= 0.60 {
                crotch_tris.push(tri);
                saddle_pts.push(OrientedPoint::new(Vec3::new(lx, ly, lz), Vec3::Y));
            }
        }
        // Fallback if a custom rig has high thigh weights everywhere in the crotch band.
        if crotch_tris.len() < 12 {
            for &tri in &person.body.triangles {
                let a = rest_skin[tri[0] as usize];
                let b = rest_skin[tri[1] as usize];
                let c = rest_skin[tri[2] as usize];
                let rel = (a + b + c) / 3.0 - host_origin;
                let lx = rel.dot(host_x) / pelvic_span_m;
                let lz = rel.dot(host_z) / pelvic_span_m;
                let ly = rel.dot(host_out) / pelvic_span_m;
                if lx.abs() <= 0.55 && lz.abs() <= 0.75 && ly >= -0.60 && ly <= 0.55 {
                    crotch_tris.push(tri);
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
        let mut pelvis_posed = Vec::with_capacity(surf.positions.len());
        let mut rim_seam_max_mm = 0.0f32;
        for (i, &(lx, ly, lz)) in local_coords.iter().enumerate() {
            let saddle_y = self.host_saddle.eval_f32(lx, lz);
            let nominal_carrier = self.host_origin
                + self.host_x * (lx * self.pelvic_span_m)
                + self.host_out * (saddle_y * self.pelvic_span_m)
                + self.host_z * (lz * self.pelvic_span_m);

            // Find closest actual host crotch triangle point so the rim seats
            // flush onto the curved groin skin rather than extrapolated air.
            let mut skin_pt = nominal_carrier;
            let mut best_d2 = f32::INFINITY;
            for &tri in &self.crotch_tris {
                let a = self.rest_skin[tri[0] as usize];
                let b = self.rest_skin[tri[1] as usize];
                let c = self.rest_skin[tri[2] as usize];
                let (cp, _) = closest_point_on_tri(nominal_carrier, a, b, c);
                let d2 = cp.distance_squared(nominal_carrier);
                if d2 < best_d2 {
                    best_d2 = d2;
                    skin_pt = cp;
                }
            }

            let edge_t = if is_bnd[i] {
                1.0
            } else {
                let r = (lx / half_x).abs().max((lz / half_z).abs());
                smoothstep(0.62, 0.96, r)
            };
            let carrier_p = nominal_carrier.lerp(skin_pt, edge_t);
            let relief = ly.clamp(-0.08, 0.08) * (1.0 - edge_t);
            let rest_p = carrier_p + self.host_out * (relief * self.pelvic_span_m);
            let posed_p = xform_pt(rest_p);
            if is_bnd[i] {
                let posed_rim_anchor = xform_pt(skin_pt);
                rim_seam_max_mm = rim_seam_max_mm.max(posed_p.distance(posed_rim_anchor) * 1000.0);
            }
            pelvis_posed.push(posed_p);
        }

        // Mask strictly interior host crotch triangles covered by the pelvic patch.
        let mut indices = Vec::with_capacity(host.indices.len() + surf.indices.len());
        let mut masked_host_triangles = 0usize;
        let inner_x_lo = min_lx * 0.72;
        let inner_x_hi = max_lx * 0.72;
        let inner_z_lo = min_lz * 0.72;
        let inner_z_hi = max_lz * 0.72;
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
                if lx > inner_x_lo
                    && lx < inner_x_hi
                    && lz > inner_z_lo
                    && lz < inner_z_hi
                    && ly > -0.35
                {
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
        }
    }
}
