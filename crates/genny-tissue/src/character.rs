// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! `GennyCharacter`: the one-object entry point a game uses.
//!
//! ```text
//! let mut genny = GennyCharacter::new(&device, &queue, &AnatomyDna::default())?;
//! genny.settle(&device, &queue, 1.0)?;                   // once, at spawn
//! // every frame:
//! genny.step(&device, &queue, &pose, &activation, dt)?;  // bones + muscles -> tissue
//! let skin = genny.read_skin(&device, &queue)?;          // CPU copy (tools, bakes)
//! // or bind genny.solver().output_positions_buffer() in a render pass.
//! ```
//!
//! Output skin = linear-blend skinning plus the tissue's own motion relative
//! to its bones (bulge from active fibres, inertia, jiggle). Gravity sag that
//! is already present in the settled rest state is removed, so a body at
//! rest looks exactly like its authored rest shape and only the *change*
//! the tissue makes in a pose shows. The same correction can be carried to
//! any other mesh (e.g. a Persona body) through a [`SkinEmbedding`].

use foreplay_anatomy::pose::{
    Affine, PoseSpec, ProtocolPose, affine_point, lbs_skin, protocol_activation, protocol_pose,
    skinning_matrices,
};
use foreplay_anatomy::{AnatomyAsset, AnatomyDna, generate_anatomy};

use super::{
    AnatomyBridge, AnatomyError, AnatomyFrame, AnatomySchedule, AnatomySolver, AnatomySolverConfig,
    BoneAffine,
};

/// Per-cage-vertex skinning weights (4 bones) used to separate tissue motion
/// from skeletal motion.
#[derive(Clone, Copy, Debug, Default)]
struct CageWeights {
    bones: [u32; 4],
    weights: [f32; 4],
}

/// Embedding of an arbitrary mesh's vertices into Genny's tissue cage
/// (closest tet, barycentric, may extrapolate a little outside the cage).
#[derive(Clone, Debug, Default)]
pub struct SkinEmbedding {
    /// Per target vertex: the 4 cage vertices and their barycentric weights.
    pub cage_vertices: Vec<[u32; 4]>,
    pub bary: Vec<[f32; 4]>,
    /// Fade (0..1) of the tissue correction per target vertex; 0 far from
    /// the cage (hair, clothes sticking out), 1 inside it.
    pub strength: Vec<f32>,
}

/// One simulated character: anatomy, tissue solver and skin output.
pub struct GennyCharacter {
    asset: AnatomyAsset,
    bridge: AnatomyBridge,
    solver: AnatomySolver,
    cage_weights: Vec<CageWeights>,
    /// Settled rest offset of each cage vertex in its own blended bone frame.
    rest_offset: Vec<[f32; 3]>,
    mats: Vec<Affine>,
    /// Steps per `step` call (substeps inside the solver come on top).
    pub steps_per_frame: u32,
    pub schedule: AnatomySchedule,
}

impl GennyCharacter {
    /// Grow anatomy from `dna` and build the GPU solver.
    pub fn new(device: &wgpu::Device, _queue: &wgpu::Queue, dna: &AnatomyDna) -> Result<Self, AnatomyError> {
        let asset = generate_anatomy(dna).map_err(|e| AnatomyError::Invalid(e.to_string()))?;
        Self::from_asset(device, asset)
    }

    /// Build from an already generated asset.
    pub fn from_asset(device: &wgpu::Device, asset: AnatomyAsset) -> Result<Self, AnatomyError> {
        Self::with_config(device, asset, &GennyConfig::default())
    }

    /// Build with explicit tuning.
    pub fn with_config(device: &wgpu::Device, asset: AnatomyAsset, config: &GennyConfig) -> Result<Self, AnatomyError> {
        let mut bridge = AnatomyBridge::from_asset(&asset)?;
        let cage_weights = cage_weights(&asset, &bridge);
        // Skinned anchors: every cage vertex is tethered to its own blended
        // skinning transform (one extra bone slot per vertex) instead of a
        // single nearest bone. Tissue then follows the skeleton the way the
        // skin does and only adds its own motion; a lone bone pin across a
        // joint tears the cage at hips and shoulders.
        let nb = asset.bones().len() as u32;
        for p in bridge.mesh.pins.iter_mut() {
            p.bone = nb + p.vertex;
            if p.weight < 1.0 {
                p.weight = config.tether_weight;
            }
        }
        let n_cage = bridge.mesh.rest_positions.len();
        bridge.mesh.bones.resize(nb as usize + n_cage, BoneAffine::IDENTITY);
        let solver = AnatomySolver::new(device, &bridge.mesh, &AnatomySolverConfig::default())?;
        let n = asset.tet_positions().len();
        let mats = skinning_matrices(&asset, &PoseSpec::rest()).map_err(|e| AnatomyError::Invalid(e.to_string()))?;
        Ok(Self {
            asset,
            bridge,
            solver,
            cage_weights,
            rest_offset: vec![[0.0; 3]; n],
            mats,
            steps_per_frame: 1,
            schedule: AnatomySchedule::HERO,
        })
    }

    pub fn asset(&self) -> &AnatomyAsset {
        &self.asset
    }
    pub fn solver(&self) -> &AnatomySolver {
        &self.solver
    }
    /// Number of activation groups (one target per group, `TISSUE_GROUP_NAMES`).
    pub fn group_count(&self) -> usize {
        self.bridge.mesh.groups.len()
    }

    /// Reset to rest and let the tissue settle under gravity for `seconds`,
    /// then record the settled sag so it is not reported as pose motion.
    pub fn settle(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, seconds: f32) -> Result<(), AnatomyError> {
        self.solver.reset_to_rest(queue);
        self.rest_offset.iter_mut().for_each(|o| *o = [0.0; 3]);
        let zero = vec![0.0f32; self.group_count()];
        let frames = (seconds * 60.0).ceil().max(1.0) as u32;
        for _ in 0..frames {
            self.step(device, queue, &PoseSpec::rest(), &zero, 1.0 / 60.0)?;
        }
        let cage = self.read_cage(device, queue)?;
        self.rest_offset = self.local_offsets(&cage);
        Ok(())
    }

    /// Advance one frame: pose the bones, set muscle activation per group
    /// (missing groups = 0), run the tissue solve.
    pub fn step(&mut self, _device: &wgpu::Device, queue: &wgpu::Queue, pose: &PoseSpec, activation: &[f32], dt: f32) -> Result<(), AnatomyError> {
        self.mats = skinning_matrices(&self.asset, pose).map_err(|e| AnatomyError::Invalid(e.to_string()))?;
        let mut bones: Vec<BoneAffine> = self.mats.iter().map(|m| BoneAffine::from_rows(*m)).collect();
        for w in &self.cage_weights {
            bones.push(BoneAffine::from_rows(blend_affine(&self.mats, w)));
        }
        self.solver.write_bones(queue, &bones)?;
        let mut targets = vec![0.0f32; self.group_count()];
        for (t, a) in targets.iter_mut().zip(activation) {
            *t = a.clamp(0.0, 1.0);
        }
        self.solver.write_activation_targets(queue, &targets)?;
        let steps = self.steps_per_frame.max(1);
        let h = dt / steps as f32;
        let device = _device;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("genny step") });
        for _ in 0..steps {
            self.solver.encode_frame(&mut enc, queue, &AnatomyFrame::with_schedule(h, self.schedule));
        }
        queue.submit(Some(enc.finish()));
        Ok(())
    }

    /// Convenience for the reference pose suite: pose + matching activation.
    pub fn step_protocol(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, pose: ProtocolPose, blend: f32, dt: f32) -> Result<(), AnatomyError> {
        let spec = protocol_pose(&self.asset, pose).scaled(blend);
        let act: Vec<f32> = protocol_activation(pose).iter().map(|a| a * blend).collect();
        self.step(device, queue, &spec, &act, dt)
    }

    /// Solved tissue cage positions (CPU readback).
    pub fn read_cage(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Vec<[f32; 3]>, AnatomyError> {
        Ok(self.solver.read_positions(device, queue)?.iter().map(|p| [p[0], p[1], p[2]]).collect())
    }

    /// Current bone skinning matrices (world-from-bind).
    pub fn bone_matrices(&self) -> &[Affine] {
        &self.mats
    }

    /// Plain skinning of Genny's own skin hull for the current pose.
    pub fn lbs_skin(&self) -> Vec<[f32; 3]> {
        lbs_skin(&self.asset, &self.mats)
    }

    /// Tissue correction per cage vertex, world space: solved position minus
    /// its skinned rest position, minus the settled rest sag (rotated along).
    pub fn cage_correction(&self, cage: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let rest = self.asset.tet_positions();
        cage.iter()
            .enumerate()
            .map(|(i, p)| {
                let (rigid, rot) = blend_point(&self.mats, &self.cage_weights[i], [rest[i][0], rest[i][1], rest[i][2]]);
                let o = mat_vec(&rot, self.rest_offset[i]);
                [p[0] - rigid[0] - o[0], p[1] - rigid[1] - o[1], p[2] - rigid[2] - o[2]]
            })
            .collect()
    }

    /// Final skin of Genny's own hull: skinning + tissue correction.
    pub fn read_skin(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Vec<[f32; 3]>, AnatomyError> {
        let cage = self.read_cage(device, queue)?;
        let corr = self.cage_correction(&cage);
        let lbs = self.lbs_skin();
        let tets = self.asset.tetrahedra();
        Ok(self
            .asset
            .skin_bindings()
            .iter()
            .zip(lbs)
            .map(|(b, p)| {
                let t = tets[b.tet as usize];
                let mut q = p;
                for k in 0..4 {
                    let c = corr[t[k] as usize];
                    for a in 0..3 {
                        q[a] += b.bary[k] * c[a];
                    }
                }
                q
            })
            .collect())
    }

    /// Embed any mesh given in Genny's rest space (e.g. a Persona body fitted
    /// to the same proportions) into the tissue cage.
    pub fn embed_mesh(&self, rest_positions: &[[f32; 3]], fade_out_m: f32) -> SkinEmbedding {
        embed_points(&self.asset, rest_positions, fade_out_m)
    }

    /// Tissue correction carried to an embedded mesh: add this to the mesh's
    /// own skinned positions.
    pub fn correction_for(&self, cage_correction: &[[f32; 3]], emb: &SkinEmbedding) -> Vec<[f32; 3]> {
        emb.cage_vertices
            .iter()
            .zip(&emb.bary)
            .zip(&emb.strength)
            .map(|((cv, b), s)| {
                let mut d = [0.0f32; 3];
                for k in 0..4 {
                    let c = cage_correction[cv[k] as usize];
                    for a in 0..3 {
                        d[a] += s * b[k] * c[a];
                    }
                }
                d
            })
            .collect()
    }

    fn local_offsets(&self, cage: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let rest = self.asset.tet_positions();
        cage.iter()
            .enumerate()
            .map(|(i, p)| {
                let (rigid, rot) = blend_point(&self.mats, &self.cage_weights[i], [rest[i][0], rest[i][1], rest[i][2]]);
                let d = [p[0] - rigid[0], p[1] - rigid[1], p[2] - rigid[2]];
                mat_t_vec(&rot, d)
            })
            .collect()
    }
}

/// Smooths a per-vertex field (e.g. the tissue correction carried onto a
/// body) over a mesh's edges, like a delta-mush pass on the correction
/// only. The coarse tissue cage gives neighbouring body vertices slightly
/// different tets; smoothing removes the resulting seams and spikes.
#[derive(Clone, Debug, Default)]
pub struct MeshSmoother {
    offsets: Vec<u32>,
    neighbors: Vec<u32>,
}

impl MeshSmoother {
    pub fn new(vertex_count: usize, triangles: &[[u32; 3]]) -> Self {
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); vertex_count];
        for t in triangles {
            for k in 0..3 {
                let (a, b) = (t[k] as usize, t[(k + 1) % 3]);
                if a < vertex_count && (b as usize) < vertex_count {
                    adj[a].push(b);
                    adj[b as usize].push(a as u32);
                }
            }
        }
        let mut offsets = Vec::with_capacity(vertex_count + 1);
        let mut neighbors = Vec::new();
        offsets.push(0);
        for mut n in adj {
            n.sort_unstable();
            n.dedup();
            neighbors.extend(n);
            offsets.push(neighbors.len() as u32);
        }
        Self { offsets, neighbors }
    }

    /// `iterations` Jacobi steps of `x <- (1-a) x + a * mean(neighbours)`, a = 0.5.
    pub fn smooth(&self, field: &mut [[f32; 3]], iterations: u32) {
        let n = self.offsets.len().saturating_sub(1).min(field.len());
        let mut tmp = field.to_vec();
        for _ in 0..iterations {
            for i in 0..n {
                let (s, e) = (self.offsets[i] as usize, self.offsets[i + 1] as usize);
                if s == e {
                    tmp[i] = field[i];
                    continue;
                }
                let mut m = [0.0f32; 3];
                for &j in &self.neighbors[s..e] {
                    for a in 0..3 {
                        m[a] += field[j as usize][a];
                    }
                }
                let inv = 1.0 / (e - s) as f32;
                for a in 0..3 {
                    tmp[i][a] = 0.5 * field[i][a] + 0.5 * m[a] * inv;
                }
            }
            field[..n].copy_from_slice(&tmp[..n]);
        }
    }
}

/// Tuning for [`GennyCharacter`].
#[derive(Clone, Copy, Debug)]
pub struct GennyConfig {
    /// Soft tether weight of non-anchor cage vertices to their skinned
    /// position (times the solver's pin stiffness, 1e5 N/m). Lower = more
    /// jiggle and lag, higher = closer to plain skinning.
    pub tether_weight: f32,
}

impl Default for GennyConfig {
    fn default() -> Self {
        Self { tether_weight: 0.01 }
    }
}

impl core::fmt::Debug for GennyCharacter {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GennyCharacter")
            .field("bones", &self.asset.bones().len())
            .field("cage_vertices", &self.cage_weights.len())
            .field("steps_per_frame", &self.steps_per_frame)
            .finish()
    }
}

/// Linear blend of bone affines.
fn blend_affine(mats: &[Affine], w: &CageWeights) -> Affine {
    let mut r = [[0.0f32; 4]; 3];
    for k in 0..4 {
        let wk = w.weights[k];
        if wk == 0.0 {
            continue;
        }
        let m = &mats[w.bones[k] as usize];
        for a in 0..3 {
            for b in 0..4 {
                r[a][b] += wk * m[a][b];
            }
        }
    }
    r
}

type M3 = [[f32; 3]; 3];

fn mat_vec(m: &M3, v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}
fn mat_t_vec(m: &M3, v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

/// Blended skinned point and an orthonormalised blended rotation.
fn blend_point(mats: &[Affine], w: &CageWeights, p: [f32; 3]) -> ([f32; 3], M3) {
    let mut q = [0.0f32; 3];
    let mut r = [[0.0f32; 3]; 3];
    for k in 0..4 {
        let wk = w.weights[k];
        if wk == 0.0 {
            continue;
        }
        let m = &mats[w.bones[k] as usize];
        let x = affine_point(m, p);
        for a in 0..3 {
            q[a] += wk * x[a];
            for b in 0..3 {
                r[a][b] += wk * m[a][b];
            }
        }
    }
    (q, orthonormalize(r))
}

fn orthonormalize(m: M3) -> M3 {
    // Gram-Schmidt on columns.
    let col = |c: usize| [m[0][c], m[1][c], m[2][c]];
    let n = |v: [f32; 3]| {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if l > 1e-8 { [v[0] / l, v[1] / l, v[2] / l] } else { v }
    };
    let x = n(col(0));
    let y0 = col(1);
    let d = x[0] * y0[0] + x[1] * y0[1] + x[2] * y0[2];
    let y = n([y0[0] - d * x[0], y0[1] - d * x[1], y0[2] - d * x[2]]);
    let z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
    if !(x.iter().chain(&y).all(|v| v.is_finite())) || (x == [0.0; 3]) {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]]
}

/// Cage-vertex skin weights: gathered from the skin vertices embedded in the
/// tets around each cage vertex; cage vertices no skin vertex touches use
/// their pin bone.
fn cage_weights(asset: &AnatomyAsset, bridge: &AnatomyBridge) -> Vec<CageWeights> {
    let n = asset.tet_positions().len();
    let nb = asset.bones().len();
    let mut acc: Vec<std::collections::HashMap<u32, f32>> = vec![Default::default(); n];
    let tets = asset.tetrahedra();
    for b in asset.skin_bindings() {
        let t = tets[b.tet as usize];
        for k in 0..4 {
            let lam = b.bary[k].max(0.0);
            if lam <= 0.0 {
                continue;
            }
            for j in 0..4 {
                if b.weights[j] > 0.0 && (b.bones[j] as usize) < nb {
                    *acc[t[k] as usize].entry(b.bones[j]).or_default() += lam * b.weights[j];
                }
            }
        }
    }
    let mut pin_bone = vec![0u32; n];
    for p in &bridge.mesh.pins {
        if (p.bone as usize) < nb {
            pin_bone[p.vertex as usize] = p.bone;
        }
    }
    acc.into_iter()
        .enumerate()
        .map(|(i, m)| {
            let mut v: Vec<(u32, f32)> = m.into_iter().collect();
            v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
            v.truncate(4);
            let s: f32 = v.iter().map(|x| x.1).sum();
            let mut w = CageWeights::default();
            if s <= 1e-6 {
                w.bones[0] = pin_bone[i];
                w.weights[0] = 1.0;
            } else {
                for (k, (b, x)) in v.into_iter().enumerate() {
                    w.bones[k] = b;
                    w.weights[k] = x / s;
                }
            }
            w
        })
        .collect()
}

/// Closest-tet barycentric embedding of points into the cage.
fn embed_points(asset: &AnatomyAsset, pts: &[[f32; 3]], fade_out_m: f32) -> SkinEmbedding {
    let cage = asset.tet_positions();
    let tets = asset.tetrahedra();
    let centers: Vec<[f32; 3]> = tets
        .iter()
        .map(|t| {
            let mut c = [0.0f32; 3];
            for k in 0..4 {
                for a in 0..3 {
                    c[a] += 0.25 * cage[t[k] as usize][a];
                }
            }
            c
        })
        .collect();
    let mut out = SkinEmbedding::default();
    for p in pts {
        // Best tet = least "outsideness" (most negative bary), ties by centre distance.
        let mut best = (f32::INFINITY, 0usize, [0.25f32; 4]);
        // Pre-filter by centre distance to keep this O(N * k).
        let mut cand: Vec<(f32, usize)> = centers
            .iter()
            .enumerate()
            .map(|(i, c)| ((c[0] - p[0]).powi(2) + (c[1] - p[1]).powi(2) + (c[2] - p[2]).powi(2), i))
            .collect();
        let k = 24.min(cand.len());
        cand.select_nth_unstable_by(k.saturating_sub(1), |a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        for &(_, ti) in &cand[..k] {
            let t = tets[ti];
            let v: Vec<[f32; 3]> = (0..4).map(|k| [cage[t[k] as usize][0], cage[t[k] as usize][1], cage[t[k] as usize][2]]).collect();
            let Some(b) = barycentric(&v, *p) else { continue };
            let outside = -b.iter().cloned().fold(f32::INFINITY, f32::min);
            let score = outside.max(0.0);
            if score < best.0 {
                best = (score, ti, b);
            }
        }
        let t = tets[best.1];
        // Distance outside the cage ~ outsideness * tet size.
        let size = {
            let a = cage[t[0] as usize];
            let b = cage[t[1] as usize];
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
        };
        let dist = best.0 * size;
        let strength = if fade_out_m > 0.0 { (1.0 - dist / fade_out_m).clamp(0.0, 1.0) } else { 1.0 };
        out.cage_vertices.push(t);
        out.bary.push(best.2);
        out.strength.push(strength);
    }
    out
}

fn barycentric(v: &[[f32; 3]], p: [f32; 3]) -> Option<[f32; 4]> {
    let e = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let (a, b, c, d) = (e(v[1], v[0]), e(v[2], v[0]), e(v[3], v[0]), e(p, v[0]));
    let det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
    if det.abs() < 1e-14 {
        return None;
    }
    let solve = |x: [f32; 3], y: [f32; 3], z: [f32; 3]| {
        (x[0] * (y[1] * z[2] - y[2] * z[1]) - x[1] * (y[0] * z[2] - y[2] * z[0]) + x[2] * (y[0] * z[1] - y[1] * z[0])) / det
    };
    let l1 = solve(d, b, c);
    let l2 = solve(a, d, c);
    let l3 = solve(a, b, d);
    Some([1.0 - l1 - l2 - l3, l1, l2, l3])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoother_flattens_a_spike_and_keeps_constants() {
        let tris = [[0u32, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]];
        let sm = MeshSmoother::new(5, &tris);
        let mut f = vec![[1.0f32, 2.0, 3.0]; 5];
        sm.smooth(&mut f, 10);
        assert!(f.iter().all(|v| (v[0] - 1.0).abs() < 1e-6 && (v[2] - 3.0).abs() < 1e-6));
        let mut g = vec![[0.0f32; 3]; 5];
        g[0] = [1.0, 0.0, 0.0];
        sm.smooth(&mut g, 4);
        assert!(g[0][0] < 0.5);
    }

    #[test]
    fn barycentric_reproduces_point() {
        let v = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let b = barycentric(&v, [0.2, 0.3, 0.1]).unwrap();
        assert!((b[1] - 0.2).abs() < 1e-6 && (b[2] - 0.3).abs() < 1e-6 && (b[3] - 0.1).abs() < 1e-6);
    }

    #[test]
    fn cage_weights_cover_every_vertex_and_sum_to_one() {
        let asset = generate_anatomy(&AnatomyDna::default()).unwrap();
        let bridge = AnatomyBridge::from_asset(&asset).unwrap();
        let w = cage_weights(&asset, &bridge);
        assert_eq!(w.len(), asset.tet_positions().len());
        for c in &w {
            let s: f32 = c.weights.iter().sum();
            assert!((s - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn rest_pose_correction_is_zero_without_solve() {
        let asset = generate_anatomy(&AnatomyDna::default()).unwrap();
        let bridge = AnatomyBridge::from_asset(&asset).unwrap();
        let w = cage_weights(&asset, &bridge);
        let mats = skinning_matrices(&asset, &PoseSpec::rest()).unwrap();
        for (i, r) in asset.tet_positions().iter().enumerate() {
            let (q, _) = blend_point(&mats, &w[i], [r[0], r[1], r[2]]);
            for a in 0..3 {
                assert!((q[a] - r[a]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn embedding_own_skin_matches_asset_binding_inside() {
        let asset = generate_anatomy(&AnatomyDna::default()).unwrap();
        let pts: Vec<[f32; 3]> = asset.rest_positions().iter().take(200).map(|p| [p[0], p[1], p[2]]).collect();
        let emb = embed_points(&asset, &pts, 0.05);
        let cage = asset.tet_positions();
        for (i, p) in pts.iter().enumerate() {
            let mut q = [0.0f32; 3];
            for k in 0..4 {
                for a in 0..3 {
                    q[a] += emb.bary[i][k] * cage[emb.cage_vertices[i][k] as usize][a];
                }
            }
            for a in 0..3 {
                assert!((q[a] - p[a]).abs() < 1e-3, "embedding reproduces vertex {i}");
            }
        }
    }
}
