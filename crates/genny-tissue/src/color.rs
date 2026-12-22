// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! CPU-side adjacency, graph colouring, index packing and LOD schedules for
//! the anatomy compute core.
//!
//! VBD updates one vertex block at a time (Gauss-Seidel).  Two vertices
//! sharing a tet cannot be updated simultaneously: both would read/modify the
//! same tet's deformation gradient.  A proper colouring of the *vertex
//! adjacency graph* (clique per tet) therefore gives a set of vertex lists
//! that can run as independent, race-free dispatches; colours must run in
//! ascending order.  A tet mesh is 4-colourable in many cases but greedy
//! colouring on the degree-sorted vertex order typically needs 5-9 colours
//! (a K4 clique alone needs 4).
//!
//! All of this is asset-time work: `AnatomySolver::new` calls
//! [`AnatomyColorPlan`] builders once and uploads the packed `indices` buffer.

use super::contract::{IndexLayout, PinRecord};

/// Static vertex colouring of a tet mesh.
#[derive(Clone, Debug, Default)]
pub struct ColorPlan {
    /// Number of colours (C).  0 only for an empty mesh.
    pub color_count: u32,
    /// CSR offsets over [`Self::color_vertices`], length C+1.
    pub color_offsets: Vec<u32>,
    /// Vertex ids grouped by colour, length V.
    pub color_vertices: Vec<u32>,
    /// Colour of each vertex, length V.
    pub color_of_vertex: Vec<u32>,
}

impl ColorPlan {
    /// Vertex count implied by the plan.
    pub fn vertex_count(&self) -> usize {
        self.color_vertices.len()
    }
    /// Number of vertices in colour `c`.
    pub fn color_len(&self, c: u32) -> u32 {
        if (c as usize) + 1 < self.color_offsets.len() {
            self.color_offsets[c as usize + 1] - self.color_offsets[c as usize]
        } else {
            0
        }
    }
    /// Number of workgroups to dispatch for colour `c` at the module's
    /// workgroup size (64).
    pub fn color_workgroups(&self, c: u32) -> u32 {
        self.color_len(c).div_ceil(super::contract::ANATOMY_WORKGROUP_SIZE)
    }
    /// Total block dispatches of one full colour sweep.
    pub fn block_dispatch_count(&self) -> u32 {
        self.color_count
    }
}

/// Greedy graph colouring of the tet-mesh vertex adjacency graph.
///
/// Vertices are visited in (degree descending, id ascending) order and get
/// the smallest colour not used by an adjacent vertex.  This is deterministic
/// and independent of the mesh's vertex order permutation (up to ties broken
/// by id).  The result is a proper colouring: no tet has two equal colours.
///
/// `tets` must contain in-range vertex ids.
pub fn greedy_color_vertices(vertex_count: usize, tets: &[[u32; 4]]) -> Result<ColorPlan, String> {
    if vertex_count == 0 {
        return Ok(ColorPlan { color_count: 0, color_offsets: vec![0], ..Default::default() });
    }
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); vertex_count];
    for (ti, tet) in tets.iter().enumerate() {
        for &v in tet {
            if v as usize >= vertex_count {
                return Err(format!("greedy_color_vertices: tets[{ti}] vertex {v} out of range ({vertex_count})"));
            }
        }
        // Every pair in a tet shares that tet (K4 clique per tet).
        for a in 0..4 {
            for b in 0..4 {
                if a != b {
                    adj[tet[a] as usize].push(tet[b]);
                }
            }
        }
    }
    for neighbours in &mut adj {
        neighbours.sort_unstable();
        neighbours.dedup();
    }

    let mut order: Vec<u32> = (0..vertex_count as u32).collect();
    order.sort_by(|&a, &b| {
        adj[b as usize]
            .len()
            .cmp(&adj[a as usize].len())
            .then_with(|| a.cmp(&b))
    });

    let mut color_of = vec![u32::MAX; vertex_count];
    let mut marks = vec![0u32; vertex_count + 2];
    let mut epoch = 0u32;
    let mut color_count = 0u32;
    for &v in &order {
        epoch = epoch.wrapping_add(1);
        if epoch == 0 {
            // Wrapped: clear marks once in a blue moon (never in practice).
            marks.fill(0);
            epoch = 1;
        }
        for &n in &adj[v as usize] {
            let cn = color_of[n as usize];
            if cn != u32::MAX {
                marks[cn as usize] = epoch;
            }
        }
        let mut c = 0u32;
        while marks[c as usize] == epoch {
            c += 1;
        }
        color_of[v as usize] = c;
        color_count = color_count.max(c + 1);
    }

    let mut counts = vec![0u32; color_count as usize];
    for &c in &color_of {
        counts[c as usize] += 1;
    }
    let mut color_offsets = Vec::with_capacity(color_count as usize + 1);
    color_offsets.push(0u32);
    for &n in &counts {
        let last = *color_offsets.last().unwrap();
        color_offsets.push(last + n);
    }
    let mut cursor: Vec<u32> = color_offsets[..color_count as usize].to_vec();
    let mut color_vertices = vec![0u32; vertex_count];
    for v in 0..vertex_count {
        let c = color_of[v] as usize;
        color_vertices[cursor[c] as usize] = v as u32;
        cursor[c] += 1;
    }

    Ok(ColorPlan {
        color_count,
        color_offsets,
        color_vertices,
        color_of_vertex: color_of,
    })
}

/// Verify that no tet has two vertices with the same colour and that the
/// colour of every vertex matches the plan's `color_of_vertex`.
pub fn validate_coloring(plan: &ColorPlan, tets: &[[u32; 4]]) -> Result<(), String> {
    let v = plan.color_of_vertex.len();
    if plan.color_vertices.len() != v || plan.color_offsets.len() != plan.color_count as usize + 1 {
        return Err("validate_coloring: plan arrays are inconsistent".into());
    }
    for (i, tet) in tets.iter().enumerate() {
        for a in 0..4 {
            for b in (a + 1)..4 {
                let ca = plan.color_of_vertex[tet[a] as usize];
                let cb = plan.color_of_vertex[tet[b] as usize];
                if ca == cb {
                    return Err(format!("validate_coloring: tet {i} has two vertices of colour {ca}"));
                }
            }
        }
    }
    // colour_vertices must be a permutation grouped by colour.
    let mut seen = vec![false; v];
    for c in 0..plan.color_count as usize {
        let (s, e) = (plan.color_offsets[c] as usize, plan.color_offsets[c + 1] as usize);
        for &vert in &plan.color_vertices[s..e] {
            let vi = vert as usize;
            if vi >= v || seen[vi] {
                return Err("validate_coloring: color_vertices is not a permutation".into());
            }
            if plan.color_of_vertex[vi] as usize != c {
                return Err("validate_coloring: color_vertices disagrees with color_of_vertex".into());
            }
            seen[vi] = true;
        }
    }
    if seen.iter().any(|s| !s) {
        return Err("validate_coloring: some vertices are missing from color_vertices".into());
    }
    Ok(())
}

/// CSR vertex -> incident tet adjacency: `(offsets[V+1], vertex_tets[4T])`.
/// Each variable-length list is ordered by tet index.
pub fn vertex_tet_csr(vertex_count: usize, tets: &[[u32; 4]]) -> Result<(Vec<u32>, Vec<u32>), String> {
    let mut offsets = vec![0u32; vertex_count + 1];
    for (ti, tet) in tets.iter().enumerate() {
        for &v in tet {
            if v as usize >= vertex_count {
                return Err(format!("vertex_tet_csr: tets[{ti}] vertex {v} out of range ({vertex_count})"));
            }
            offsets[v as usize + 1] += 1;
        }
    }
    for i in 0..vertex_count {
        offsets[i + 1] += offsets[i];
    }
    let mut cursor = offsets[..vertex_count].to_vec();
    let mut vertex_tets = vec![0u32; tets.len() * 4];
    for (ti, tet) in tets.iter().enumerate() {
        for &v in tet {
            let p = cursor[v as usize] as usize;
            vertex_tets[p] = ti as u32;
            cursor[v as usize] += 1;
        }
    }
    Ok((offsets, vertex_tets))
}

/// Pack the single `indices: array<u32>` buffer described by
/// [`IndexLayout`]: vertex->tet CSR, colour CSR, then `P` pin records as
/// `(bone_index, f32::to_bits(weight))` word pairs.
pub fn pack_index_words(
    vertex_count: usize,
    tets: &[[u32; 4]],
    vertex_tet_offsets: &[u32],
    vertex_tets: &[u32],
    colors: &ColorPlan,
    pins: &[PinRecord],
) -> Result<Vec<u32>, String> {
    if vertex_tet_offsets.len() != vertex_count + 1 || vertex_tets.len() != tets.len() * 4 {
        return Err("pack_index_words: vertex->tet CSR length mismatch".into());
    }
    if colors.color_offsets.len() != colors.color_count as usize + 1
        || colors.color_vertices.len() != vertex_count
    {
        return Err("pack_index_words: colour plan length mismatch".into());
    }
    let layout = IndexLayout {
        vertex_count: vertex_count as u32,
        tet_count: tets.len() as u32,
        color_count: colors.color_count,
        pin_count: pins.len() as u32,
    };
    let mut words = Vec::with_capacity(layout.total_words() as usize);
    words.extend_from_slice(vertex_tet_offsets);
    words.extend_from_slice(vertex_tets);
    words.extend_from_slice(&colors.color_offsets);
    words.extend_from_slice(&colors.color_vertices);
    for pin in pins {
        words.push(pin.bone);
        words.push(pin.weight.to_bits());
    }
    if words.len() != layout.total_words() as usize {
        return Err(format!(
            "pack_index_words: produced {} words, layout expects {}",
            words.len(),
            layout.total_words()
        ));
    }
    Ok(words)
}

/// LOD tier for one anatomy instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnatomyLod {
    /// Full VBD tet solve.
    Hero,
    /// Same solver, fewer substeps/sweeps (still tet based, no geometry LOD).
    Reduced,
    /// No tet solve: analytical volume-preserving capsule proxies.
    Crowd,
}

/// Per-frame solver schedule.  `sweeps` = full colour sweeps per substep.
/// All values are clamped to >= 1 by the solver before upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnatomySchedule {
    /// Substeps per frame (VBD: `h = dt / substeps`).
    pub substeps: u32,
    /// Colour sweeps (Gauss-Seidel passes over all colours) per substep.
    pub sweeps: u32,
    /// Crowd capsule Newton iterations (ignored by the tet solve).
    pub capsule_iterations: u32,
}

impl AnatomySchedule {
    /// Full-quality target schedule.  TARGET budgets live in the design doc.
    pub const HERO: Self = Self { substeps: 2, sweeps: 2, capsule_iterations: 6 };
    /// Mid-distance schedule (1 substep, 1 sweep).
    pub const REDUCED: Self = Self { substeps: 1, sweeps: 1, capsule_iterations: 5 };
    /// Crowd schedule: analytical capsules only, activation integrated once.
    pub const CROWD: Self = Self { substeps: 1, sweeps: 0, capsule_iterations: 6 };

    /// Schedule for a LOD tier.
    pub const fn for_lod(lod: AnatomyLod) -> Self {
        match lod {
            AnatomyLod::Hero => Self::HERO,
            AnatomyLod::Reduced => Self::REDUCED,
            AnatomyLod::Crowd => Self::CROWD,
        }
    }

    /// Clamp every field into the range the solver accepts.
    pub fn sanitized(self) -> Self {
        Self {
            substeps: self.substeps.max(1),
            sweeps: self.sweeps.max(1),
            capsule_iterations: self.capsule_iterations.max(1),
        }
    }
}

impl Default for AnatomySchedule {
    fn default() -> Self {
        Self::HERO
    }
}

impl AnatomyLod {
    /// Host-side LOD heuristic from the instance's projected height as a
    /// fraction of viewport height.  Hero >= 0.20, Reduced >= 0.05, else Crowd.
    /// This is only a default: games can override it (distance, importance,
    /// number of simultaneous instances, GPU budget).
    pub fn from_projected_height(fraction_of_viewport: f32) -> Self {
        if fraction_of_viewport >= 0.20 {
            AnatomyLod::Hero
        } else if fraction_of_viewport >= 0.05 {
            AnatomyLod::Reduced
        } else {
            AnatomyLod::Crowd
        }
    }
}

#[cfg(test)]
mod unit_checks {
    use super::*;

    #[test]
    fn schedule_sanitize_is_non_zero() {
        let s = AnatomySchedule { substeps: 0, sweeps: 0, capsule_iterations: 0 }.sanitized();
        assert_eq!(s.substeps, 1);
        assert_eq!(s.sweeps, 1);
        assert_eq!(s.capsule_iterations, 1);
    }
}
