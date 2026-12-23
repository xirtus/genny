// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Semantic validation for anatomy blobs (called by `AnatomyAsset::from_bytes`
//! after the structural/layout checks in `soa.rs`).

use crate::AnatomyError;
use crate::AnatomyAsset;
use crate::landmarks::LANDMARK_DEFS;
use crate::math::{V3, add, cross, dist, dot, from4, len, len_sq, sub};
use crate::soa::*;

fn bad<T>(msg: impl Into<String>) -> Result<T, AnatomyError> {
    Err(AnatomyError::InvalidBlob(msg.into()))
}

fn finite3(p: [f32; 3]) -> bool {
    p.iter().all(|v| v.is_finite())
}
fn finite4(p: [f32; 4]) -> bool {
    p.iter().all(|v| v.is_finite())
}
fn unit4(p: [f32; 4], tol: f32) -> bool {
    finite4(p) && (dot(from4(p), from4(p)).sqrt() - 1.0).abs() <= tol
}
fn near(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol
}

fn tet_volume(p: [V3; 4]) -> f64 {
    let a = [p[1][0] as f64 - p[0][0] as f64, p[1][1] as f64 - p[0][1] as f64, p[1][2] as f64 - p[0][2] as f64];
    let b = [p[2][0] as f64 - p[0][0] as f64, p[2][1] as f64 - p[0][1] as f64, p[2][2] as f64 - p[0][2] as f64];
    let c = [p[3][0] as f64 - p[0][0] as f64, p[3][1] as f64 - p[0][1] as f64, p[3][2] as f64 - p[0][2] as f64];
    (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0]))
        / 6.0
}

pub(crate) fn validate_semantics(a: &AnatomyAsset) -> Result<(), AnatomyError> {
    let h = a.header();
    let dna = a.dna()[0];
    dna.validate()?;
    let _ = h;
    if a.bones().is_empty() {
        return bad("anatomy has no bones");
    }
    if a.rest_positions().is_empty() || a.skin_triangles().is_empty() {
        return bad("anatomy has no skin");
    }

    // --- Bones ---------------------------------------------------------------
    let bones = a.bones();
    let rest = a.bone_rest_matrices();
    let inv = a.bone_inverse_bind();
    let mut roots = 0usize;
    for (i, b) in bones.iter().enumerate() {
        if b.name_id as usize != i {
            return bad(format!("bone {i}: name_id {} != index", b.name_id));
        }
        if b.parent == NO_PARENT {
            roots += 1;
        } else if b.parent as usize >= bones.len() {
            return bad(format!("bone {i}: parent {} out of range", b.parent));
        } else {
            let mut cursor = b.parent as usize;
            let mut hops = 0usize;
            while cursor != i {
                let p = bones[cursor].parent;
                if p == NO_PARENT {
                    break;
                }
                cursor = p as usize;
                hops += 1;
                if hops > bones.len() {
                    return bad(format!("bone {i}: parent cycle"));
                }
            }
            if cursor == i {
                return bad(format!("bone {i}: parent cycle"));
            }
        }
        if !finite4(b.head) || !finite4(b.tail) || !finite4(b.head) || b.head[3] != 1.0 || b.tail[3] != 1.0 {
            return bad(format!("bone {i}: non-finite or bad-w head/tail"));
        }
        let length = dist(from4(b.head), from4(b.tail));
        if !(b.length_m > 0.0) || !near(b.length_m, length, 1e-4 * length.max(1.0)) {
            return bad(format!("bone {i}: length_m {} != |tail-head| {length}", b.length_m));
        }
        if !(b.radius_m > 0.0) || !b.radius_m.is_finite() {
            return bad(format!("bone {i}: bad radius"));
        }
        if !rest[i].iter().all(|v| v.is_finite()) || !inv[i].iter().all(|v| v.is_finite()) {
            return bad(format!("bone {i}: non-finite matrix"));
        }
        if !fixed_name_str(&a.bone_names()[i]).is_some_and(|s| !s.is_empty()) {
            return bad(format!("bone {i}: missing/ill-formed name"));
        }
        // rest frame is rigid: orthonormal rows/columns and det = 1
        let r = rest[i];
        for col in 0..3 {
            let mut v = [0.0f32; 3];
            for row in 0..3 {
                v[row] = r[row * 4 + col];
            }
            if !near(dot(v, v), 1.0, 2e-3) {
                return bad(format!("bone {i}: rest frame not orthonormal"));
            }
            for other in 0..col {
                let mut w = [0.0f32; 3];
                for row in 0..3 {
                    w[row] = r[row * 4 + other];
                }
                if dot(v, w).abs() > 2e-3 {
                    return bad(format!("bone {i}: rest frame columns not orthogonal"));
                }
            }
        }
        let det = r[0] * (r[5] * r[10] - r[6] * r[9]) - r[1] * (r[4] * r[10] - r[6] * r[8])
            + r[2] * (r[4] * r[9] - r[5] * r[8]);
        if !near(det, 1.0, 5e-3) {
            return bad(format!("bone {i}: rest frame determinant {det} != 1"));
        }
        for c in 0..3 {
            if !near(r[c * 4 + 3], b.head[c], 1e-5) {
                return bad(format!("bone {i}: rest translation != head"));
            }
        }
        // rest * inverse_bind == identity
        for rr in 0..4 {
            for cc in 0..4 {
                let mut sum = 0.0f32;
                for k in 0..4 {
                    sum += r[rr * 4 + k] * inv[i][k * 4 + cc];
                }
                let expect = if rr == cc { 1.0 } else { 0.0 };
                if !near(sum, expect, 2e-3) {
                    return bad(format!("bone {i}: rest*inverse_bind[{rr},{cc}] = {sum}"));
                }
            }
        }
    }
    if roots != 1 {
        return bad(format!("expected exactly one root bone, found {roots}"));
    }

    // --- Skin ----------------------------------------------------------------
    let pos = a.rest_positions();
    let nrm = a.rest_normals();
    let uv = a.rest_uv();
    let sv = pos.len();
    for (i, p) in pos.iter().enumerate() {
        if !finite4(*p) || p[3] != 1.0 {
            return bad(format!("skin vertex {i}: bad position"));
        }
        if !unit4(nrm[i], 5e-3) {
            return bad(format!("skin vertex {i}: normal not unit"));
        }
        if nrm[i][3] != 0.0 || !uv[i].iter().all(|v| v.is_finite()) {
            return bad(format!("skin vertex {i}: bad normal w or uv"));
        }
    }
    for (i, t) in a.skin_triangles().iter().enumerate() {
        if t[0] as usize >= sv || t[1] as usize >= sv || t[2] as usize >= sv {
            return bad(format!("skin triangle {i}: index out of range"));
        }
        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            return bad(format!("skin triangle {i}: degenerate index triple"));
        }
    }

    // --- Tets ----------------------------------------------------------------
    let tp = a.tet_positions();
    let tets = a.tetrahedra();
    let tinv = a.tet_inv_rest();
    let tc = tets.len();
    for (i, p) in tp.iter().enumerate() {
        if !finite4(*p) || p[3] != 1.0 {
            return bad(format!("tet vertex {i}: bad position"));
        }
    }
    for i in 0..tc {
        let t = tets[i];
        for &vi in &t {
            if vi as usize >= tp.len() {
                return bad(format!("tet {i}: vertex index out of range"));
            }
        }
        if t[0] == t[1] || t[0] == t[2] || t[0] == t[3] || t[1] == t[2] || t[1] == t[3] || t[2] == t[3] {
            return bad(format!("tet {i}: repeated vertex"));
        }
        let p = [
            from4(tp[t[0] as usize]),
            from4(tp[t[1] as usize]),
            from4(tp[t[2] as usize]),
            from4(tp[t[3] as usize]),
        ];
        let vol = tet_volume(p);
        if !(vol > 1e-12) || !vol.is_finite() {
            return bad(format!("tet {i}: non-positive or tiny volume {vol}"));
        }
        if !tinv[i].iter().all(|v| v.is_finite()) {
            return bad(format!("tet {i}: non-finite inv_rest"));
        }
        // Verify the affine map recovers the unit barycentric coordinates.
        let expect: [[f32; 3]; 4] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for (vi, e) in expect.iter().enumerate() {
            let x = p[vi];
            let m = tinv[i];
            let l1 = m[0] * x[0] + m[1] * x[1] + m[2] * x[2] + m[3];
            let l2 = m[4] * x[0] + m[5] * x[1] + m[6] * x[2] + m[7];
            let l3 = m[8] * x[0] + m[9] * x[1] + m[10] * x[2] + m[11];
            if !near(l1, e[0], 3e-3) || !near(l2, e[1], 3e-3) || !near(l3, e[2], 3e-3) {
                return bad(format!("tet {i}: inv_rest mismatch at vertex {vi}"));
            }
        }
        if a.tet_groups()[i] as usize >= a.tissue_group_names().len() {
            return bad(format!("tet {i}: group out of range"));
        }
    }

    // --- Skin bindings -------------------------------------------------------
    for (i, b) in a.skin_bindings().iter().enumerate() {
        let mut sum = 0.0f32;
        for k in 0..4 {
            if b.bones[k] as usize >= bones.len() {
                return bad(format!("skin binding {i}: bone index out of range"));
            }
            if !b.weights[k].is_finite() || b.weights[k] < -1e-4 {
                return bad(format!("skin binding {i}: bad weight"));
            }
            sum += b.weights[k];
        }
        if !near(sum, 1.0, 2e-3) {
            return bad(format!("skin binding {i}: weights sum to {sum}"));
        }
        if b.tet as usize >= tc {
            return bad(format!("skin binding {i}: tet index out of range"));
        }
        let mut bsum = 0.0f32;
        for w in b.bary {
            if !w.is_finite() {
                return bad(format!("skin binding {i}: non-finite bary"));
            }
            bsum += w;
        }
        if !near(bsum, 1.0, 2e-3) {
            return bad(format!("skin binding {i}: bary sum {bsum}"));
        }
        let t = tets[b.tet as usize];
        let mut rec = [0.0f32; 3];
        for k in 0..4 {
            let q = tp[t[k] as usize];
            for c in 0..3 {
                rec[c] += b.bary[k] * q[c];
            }
        }
        let p = from4(pos[i]);
        let err = dist(p, rec);
        if err > 2e-4 * dna.stature_m.max(1.0).min(2.15) + 5e-5 {
            return bad(format!("skin binding {i}: bary reconstruction error {err}"));
        }
    }

    // --- Muscle groups / vertices / triangles / fibers ------------------------
    let groups = a.muscle_groups();
    let mv = a.muscle_vertices();
    let mt = a.muscle_triangles();
    let fibers = a.muscle_fibers();
    let fpts = a.fiber_points();
    let fdirs = a.fiber_directions();
    if groups.len() != a.muscle_pair_names().len() * 2 {
        return bad("muscle group count != 2 * muscle pair count");
    }
    let mut vcur = 0u32;
    for (gi, g) in groups.iter().enumerate() {
        if g.pair as usize >= a.muscle_pair_names().len() {
            return bad(format!("muscle group {gi}: pair out of range"));
        }
        if g.side != SIDE_LEFT && g.side != SIDE_RIGHT {
            return bad(format!("muscle group {gi}: bad side"));
        }
        if g.first_vertex != vcur || g.vertex_count == 0 {
            return bad(format!("muscle group {gi}: vertex range not contiguous"));
        }
        vcur += g.vertex_count;
        if (g.first_vertex + g.vertex_count) as usize > mv.len()
            || (g.first_triangle + g.triangle_count) as usize > mt.len()
            || (g.first_fiber + g.fiber_count) as usize > fibers.len()
        {
            return bad(format!("muscle group {gi}: range out of bounds"));
        }
        if g.origin_attachment as usize >= a.attachments().len()
            || g.insertion_attachment as usize >= a.attachments().len()
        {
            return bad(format!("muscle group {gi}: attachment out of range"));
        }
        if a.attachments()[g.origin_attachment as usize].kind != KIND_ORIGIN
            || a.attachments()[g.insertion_attachment as usize].kind != KIND_INSERTION
        {
            return bad(format!("muscle group {gi}: attachment kind mismatch"));
        }
        if !(g.rest_volume_m3 > 0.0) || !g.rest_volume_m3.is_finite() {
            return bad(format!("muscle group {gi}: non-positive volume"));
        }
        if !(0.0..1.0).contains(&g.tendon_fraction) || g.tendon_fraction <= 0.0 {
            return bad(format!("muscle group {gi}: bad tendon_fraction"));
        }
        if !(g.max_stress_kpa > 0.0) || !g.max_stress_kpa.is_finite() {
            return bad(format!("muscle group {gi}: bad stress"));
        }
        for tri in &mt[g.first_triangle as usize..(g.first_triangle + g.triangle_count) as usize] {
            for &vi in tri {
                if vi < g.first_vertex || vi >= g.first_vertex + g.vertex_count {
                    return bad(format!("muscle group {gi}: triangle vertex outside group range"));
                }
            }
            if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
                return bad(format!("muscle group {gi}: degenerate triangle"));
            }
        }
    }
    if vcur as usize != mv.len() {
        return bad("muscle group vertex ranges do not cover muscle vertices");
    }
    for (gi, g) in groups.iter().enumerate() {
        if g.first_vertex < vcur {
            let _ = gi;
        }
    }

    for (i, v) in mv.iter().enumerate() {
        if !finite4(v.position) || v.position[3] != 1.0 {
            return bad(format!("muscle vertex {i}: bad position"));
        }
        if !unit4(v.normal, 5e-3) {
            return bad(format!("muscle vertex {i}: normal not unit"));
        }
        if v.group as usize >= groups.len() {
            return bad(format!("muscle vertex {i}: group out of range"));
        }
        if !(0.0..=1.0).contains(&v.tendon_weight) || !(0.0..=1.0).contains(&v.skin_weight)
            || !(0.0..=1.0).contains(&v.u) || !(0.0..=1.0).contains(&v.v)
        {
            return bad(format!("muscle vertex {i}: weight/uv out of range"));
        }
        if v.flags & !(MUSCLE_VERTEX_PINNED | MUSCLE_VERTEX_TENDON | MUSCLE_VERTEX_INSERTION_SIDE
            | MUSCLE_VERTEX_ORIGIN_SIDE | MUSCLE_VERTEX_CAP) != 0
        {
            return bad(format!("muscle vertex {i}: unknown flag bits"));
        }
    }
    // Group membership of each vertex must agree with its group field.
    for (gi, g) in groups.iter().enumerate() {
        for vi in g.first_vertex..g.first_vertex + g.vertex_count {
            if mv[vi as usize].group != gi as u32 {
                return bad("muscle vertex group field disagrees with owning group");
            }
        }
    }

    let mut fcur_check = 0u32;
    for (fi, f) in fibers.iter().enumerate() {
        if f.group as usize >= groups.len() {
            return bad(format!("fiber {fi}: group out of range"));
        }
        if f.first_point != fcur_check {
            return bad(format!("fiber {fi}: points are not contiguous"));
        }
        fcur_check += f.point_count;
        if f.point_count < 2
            || (f.first_point + f.point_count) as usize > fpts.len()
            || fdirs.len() != fpts.len()
        {
            return bad(format!("fiber {fi}: bad point range"));
        }
        if f.flags & !FIBER_CENTERLINE != 0 {
            return bad(format!("fiber {fi}: unknown flags"));
        }
    }
    if fcur_check as usize != fpts.len() {
        return bad("fiber point ranges do not cover all fiber points");
    }
    for (i, p) in fpts.iter().enumerate() {
        if !finite4(*p) || !(0.0..=1.0).contains(&p[3]) {
            return bad(format!("fiber point {i}: bad position/t"));
        }
        let d = fdirs[i];
        if !finite4(d) || (dot(from4(d), from4(d)).sqrt() - 1.0).abs() > 5e-3 || d[3] < 0.0 || !d[3].is_finite() {
            return bad(format!("fiber direction {i}: not a unit direction / bad arc length"));
        }
    }
    for g in groups.iter() {
        for fi in g.first_fiber..g.first_fiber + g.fiber_count {
            if fibers[fi as usize].group != fibers[g.first_fiber as usize].group {
                return bad("fibers inside a group's range belong to a different group");
            }
        }
    }

    // --- Landmarks / attachments / pins --------------------------------------
    let lms = a.landmarks();
    for (i, lm) in lms.iter().enumerate() {
        if lm.landmark_id as usize >= LANDMARK_DEFS.len() {
            return bad(format!("landmark {i}: id out of range"));
        }
        if lm.bone as usize >= bones.len() {
            return bad(format!("landmark {i}: bone out of range"));
        }
        if lm.side > SIDE_CENTER {
            return bad(format!("landmark {i}: bad side"));
        }
        if !finite4(lm.position) || lm.position[3] != 1.0 {
            return bad(format!("landmark {i}: bad position"));
        }
    }
    let atts = a.attachments();
    for (i, at) in atts.iter().enumerate() {
        if at.muscle_group as usize >= groups.len() || at.landmark as usize >= lms.len() {
            return bad(format!("attachment {i}: out of range"));
        }
        if at.kind != KIND_ORIGIN && at.kind != KIND_INSERTION {
            return bad(format!("attachment {i}: bad kind"));
        }
        if at.bone != lms[at.landmark as usize].bone {
            return bad(format!("attachment {i}: bone != landmark bone"));
        }
        let lp = lms[at.landmark as usize].position;
        if !finite4(at.position) || at.position[3] != 1.0 {
            return bad(format!("attachment {i}: bad position"));
        }
        for c in 0..4 {
            if !near(at.position[c], lp[c], 1e-5) {
                return bad(format!("attachment {i}: position != landmark position"));
            }
        }
        if !unit4(at.pull_dir, 5e-3) {
            return bad(format!("attachment {i}: pull_dir not unit"));
        }
        if !(at.area_m2 >= 0.0) || !at.area_m2.is_finite() {
            return bad(format!("attachment {i}: bad area"));
        }
    }
    let pins = a.pins();
    if pins.len() % 2 != 0 {
        return bad("pin count is not even (expected origin+insertion pairs)");
    }
    let mut pinned = vec![false; mv.len()];
    for (i, pin) in pins.iter().enumerate() {
        let vi = pin.vertex as usize;
        if vi >= mv.len() || pin.muscle_group as usize >= groups.len() || pin.attachment as usize >= atts.len() {
            return bad(format!("pin {i}: out of range"));
        }
        if pin.kind != atts[pin.attachment as usize].kind || (pin.kind != KIND_ORIGIN && pin.kind != KIND_INSERTION) {
            return bad(format!("pin {i}: kind mismatch"));
        }
        if !finite4(pin.position) || pin.position[3] != 1.0 {
            return bad(format!("pin {i}: bad position"));
        }
        for c in 0..4 {
            if !near(pin.position[c], atts[pin.attachment as usize].position[c], 1e-5)
                || !near(pin.position[c], mv[vi].position[c], 1e-5)
            {
                return bad(format!("pin {i}: position does not equal anchor/vertex"));
            }
        }
        for c in 0..3 {
            if !near(pin.direction[c], atts[pin.attachment as usize].pull_dir[c], 5e-3) {
                return bad(format!("pin {i}: direction != attachment pull_dir"));
            }
        }
        if mv[vi].group != pin.muscle_group || mv[vi].flags & MUSCLE_VERTEX_PINNED == 0 {
            return bad(format!("pin {i}: vertex group/flag mismatch"));
        }
        pinned[vi] = true;
    }
    for (i, v) in mv.iter().enumerate() {
        if v.flags & MUSCLE_VERTEX_PINNED != 0 && !pinned[i] {
            return bad(format!("muscle vertex {i}: pinned flag without a Pin"));
        }
    }

    // --- Fascia --------------------------------------------------------------
    let fv = a.fascia_vertices();
    let ft = a.fascia_triangles();
    let cells = a.fascia_cells();
    let regions = a.fascia_regions();
    for (i, v) in fv.iter().enumerate() {
        if !finite4(*v) || v[3] != 1.0 {
            return bad(format!("fascia vertex {i}: bad position"));
        }
    }
    for (i, t) in ft.iter().enumerate() {
        if t[0] as usize >= fv.len() || t[1] as usize >= fv.len() || t[2] as usize >= fv.len() || t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            return bad(format!("fascia triangle {i}: bad index triple"));
        }
    }
    if cells.len() != regions.len() {
        return bad("fascia cell/region count mismatch");
    }
    for (ci, c) in cells.iter().enumerate() {
        let v0 = c.first_vertex as usize;
        let v1 = v0 + c.vertex_count as usize;
        let t0 = c.first_triangle as usize;
        let t1 = t0 + c.triangle_count as usize;
        if v1 > fv.len() || t1 > ft.len() || c.vertex_count < 4 || c.triangle_count < 4 {
            return bad(format!("fascia cell {ci}: range out of bounds"));
        }
        let mut edges: std::collections::HashMap<(u32, u32), i32> = std::collections::HashMap::new();
        let mut vol = 0.0f64;
        for t in &ft[t0..t1] {
            for &vi in t {
                if vi < c.first_vertex || vi >= c.first_vertex + c.vertex_count {
                    return bad(format!("fascia cell {ci}: triangle vertex outside cell range"));
                }
            }
            edges.entry((t[0], t[1])).or_insert(0);
            *edges.get_mut(&(t[0], t[1])).unwrap() += 1;
            edges.entry((t[1], t[2])).or_insert(0);
            *edges.get_mut(&(t[1], t[2])).unwrap() += 1;
            edges.entry((t[2], t[0])).or_insert(0);
            *edges.get_mut(&(t[2], t[0])).unwrap() += 1;
            let a = from4(fv[t[0] as usize]);
            let b = from4(fv[t[1] as usize]);
            let cc = from4(fv[t[2] as usize]);
            vol += (a[0] as f64 * (b[1] as f64 * cc[2] as f64 - b[2] as f64 * cc[1] as f64)
                - a[1] as f64 * (b[0] as f64 * cc[2] as f64 - b[2] as f64 * cc[0] as f64)
                + a[2] as f64 * (b[0] as f64 * cc[1] as f64 - b[1] as f64 * cc[0] as f64))
                / 6.0;
        }
        if !(vol > 0.0) {
            return bad(format!("fascia cell {ci}: non-positive volume"));
        }
        if !edges.values().all(|&v| v == 1) {
            return bad(format!("fascia cell {ci}: inconsistent/duplicate directed edges"));
        }
        for (&(x, y), _) in edges.iter() {
            if edges.get(&(y, x)).copied().unwrap_or(0) != 1 {
                return bad(format!("fascia cell {ci}: boundary edge without opposite half-edge"));
            }
        }
        if c.flags & FASCIA_CELL_CLOSED == 0 {
            return bad(format!("fascia cell {ci}: closed flag missing"));
        }
        if c.group as usize >= a.tissue_group_names().len() {
            return bad(format!("fascia cell {ci}: group out of range"));
        }
    }
    for (ri, r) in regions.iter().enumerate() {
        if (r.first_cell + r.cell_count) as usize > cells.len()
            || (r.first_triangle + r.triangle_count) as usize > ft.len()
            || r.material > FASCIA_MATERIAL_CRANIAL
        {
            return bad(format!("fascia region {ri}: bad range/material"));
        }
    }

    // --- Capsules -------------------------------------------------------------
    for (i, c) in a.capsules().iter().enumerate() {
        if !finite4(c.a) || !finite4(c.b) || c.a[3] != 1.0 || c.b[3] != 1.0 {
            return bad(format!("capsule {i}: bad endpoints"));
        }
        if !(c.radius > 0.0) || !c.radius.is_finite() {
            return bad(format!("capsule {i}: bad radius"));
        }
        if c.group as usize >= a.tissue_group_names().len() || c.name_id as usize >= bones.len() {
            return bad(format!("capsule {i}: bad group/name id"));
        }
        if c.flags & !CAPSULE_FLAG_CROWD_PRIMARY != 0 {
            return bad(format!("capsule {i}: unknown flags"));
        }
    }

    // --- Names ---------------------------------------------------------------
    for (i, n) in a.tissue_group_names().iter().enumerate() {
        if fixed_name_str(n).is_none_or(|s| s.is_empty()) {
            return bad(format!("tissue group name {i}: invalid"));
        }
    }
    for (i, n) in a.muscle_pair_names().iter().enumerate() {
        if fixed_name_str(n).is_none_or(|s| s.is_empty()) {
            return bad(format!("muscle pair name {i}: invalid"));
        }
    }

    // Silence unused imports/helpers in this module build.
    let _ = (add, cross, len, len_sq, sub, finite3);
    Ok(())
}
