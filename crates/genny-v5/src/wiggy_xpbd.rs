// SPDX-License-Identifier: GPL-3.0-only

//! Cleanroom `Wiggy` + `GN_Tools` XPBD soft-tissue solver.
//!
//! Pure-Rust, `#![forbid(unsafe_code)]`, zero hot-loop heap allocations.
//! Uses packed 16-byte `[x, y, z, inv_mass]` flat workspaces, compact
//! streaming constraint records, and temporally coherent 1D Sweep-and-Prune
//! (SAP) broadphase so an active 500-vertex pelvic ROI (`4×6`) stays far
//! below frame budget.
//!
//! Features:
//! - Area-weighted vertex masses (`Wiggy Area Mass Weight`), resolution-invariant.
//! - `GN_Tools` Bone Restore (`k = s^3 * 1600 / m`, implicit `D = 1 + k*h^2`,
//!   rest-relative damping `v_goal = (target - prev_target) / dt`).
//! - XPBD edge stretch (`α = stretch^2 * 0.01 * L_0 / h^2`) and 3-color
//!   rotation-invariant local bend (`θ = atan2(|u×w|, u·w)` signed via hinge axis)
//!   with implicit angular damping and flap-altitude step clamp.
//! - Open-ended hydrostatic cone volume preservation (`r = max(V_0 / |V|, 0.05)`)
//!   with persistent `inflation` accumulator (`0.995` leak per substep).
//! - `Wiggy Squeeze` outward area-compression bulge.
//! - `Wiggy Self Collision` with `Far-At-Rest` pair mask + 3-ray odd-parity
//!   `sb_rest_in` mask, 1D SAP broadphase, energy-free depenetration, and
//!   exponential tangential friction.
//! - `Wiggy Return Wave` (CFL-safe membrane wave) + 3-slot damped normal ripple
//!   and 3-slot contact dent with `relax_time_s` decay and `0.2 m/s` closing-speed
//!   deadzone.
//! - Delta-only `Wiggy Corrective Smooth` preserving rest anatomy verbatim.
//! - `Wiggy Max Distance` leash, bounce reflection, NaN/teleport auto-reset, and
//!   idle bypass.
//! - [`ReciprocalSoftBodyWorld`] for mutual soft-body-to-soft-body coupling.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

use bevy_math::{Vec3, vec3};

use crate::anatomy_contracts::{AnatomyPhysicsConfig, AnatomyTelemetry};

/// Minimum safe float divisor.
const EPS: f32 = 1.0e-7;
/// Minimum volume denominator in open-ended pressure ratio.
const MIN_ABS_VOL: f32 = 1.0e-6;
/// Minimum open-ended pressure ratio `r`.
const MIN_PRESSURE_RATIO: f32 = 0.05;
/// Per-substep leak factor for the persistent `inflation` accumulator.
const INFLATION_LEAK_PER_SUBSTEP: f32 = 0.995;
/// Closing-speed deadzone (m/s) before contact presses emit ripples/dents/waves.
const PRESS_SPEED_DEADZONE_MPS: f32 = 0.2;
/// Fixed number of damped normal ripple slots (`Wave Soft Bodies`).
pub const RIPPLE_SLOT_COUNT: usize = 3;
/// Fixed number of spherical contact dent slots (`Wave Soft Bodies`).
pub const DENT_SLOT_COUNT: usize = 3;
/// Number of bend constraint color buckets.
pub const BEND_COLOR_COUNT: usize = 3;
/// Max frame `dt_s` processed in one step (guards against pause/stall spikes).
const MAX_DT_S: f32 = 0.05;
/// Empty bucket sentinel for rest-overlap open-addressed hash table.
const EMPTY_U64: u64 = u64::MAX;

/// External rigid collider proxy for soft-tissue interaction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SoftCollider {
    Sphere { center: Vec3, radius: f32 },
    Capsule { a: Vec3, b: Vec3, radius: f32 },
}

/// Per-frame inputs to [`WiggyXpbdSolver::step_into`].
#[derive(Clone, Copy, Debug)]
pub struct WiggyStepInput<'a> {
    /// Frame delta time in seconds (`<= 0.05`).
    pub dt_s: f32,
    /// Target positions for each ROI particle (model/world space, len >= `vertex_count`).
    pub targets: &'a [Vec3],
    /// Gravity acceleration in m/s² (e.g. `Vec3::new(0.0, -9.81, 0.0)` or `Vec3::ZERO`).
    pub gravity: Vec3,
    /// Additional uniform external acceleration in m/s².
    pub external_accel: Vec3,
    /// One-shot uniform velocity impulse in m/s applied this frame.
    pub external_impulse: Vec3,
    /// External capsule/sphere colliders interacting with the soft body.
    pub colliders: &'a [SoftCollider],
    /// Pressure-driven bending stiffness multiplier (`EI(P)/EI_0`, default `1.0`).
    pub bending_stiffness_scale: f32,
}

impl<'a> WiggyStepInput<'a> {
    #[must_use]
    pub const fn new(dt_s: f32, targets: &'a [Vec3]) -> Self {
        Self {
            dt_s,
            targets,
            gravity: Vec3::ZERO,
            external_accel: Vec3::ZERO,
            external_impulse: Vec3::ZERO,
            colliders: &[],
            bending_stiffness_scale: 1.0,
        }
    }
}

/// One damped normal-axis ripple wave slot (`Wave Soft Bodies`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RippleSlot {
    pub active: bool,
    pub center: Vec3,
    pub radius: f32,
    pub amp: f32,
    pub age_s: f32,
    pub decay: f32,
}

impl RippleSlot {
    /// Evaluates the damped cosine ripple wave at `self.age_s`.
    #[inline]
    #[must_use]
    pub fn wave_value(&self) -> f32 {
        if !self.active {
            return 0.0;
        }
        self.amp * (-self.decay * self.age_s * 3.0).exp() * (self.age_s * TAU * 3.0).cos()
    }
}

/// One spherical contact dent slot with exponential `relax_time_s` decay.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DentSlot {
    pub active: bool,
    pub center: Vec3,
    pub normal: Vec3,
    pub radius: f32,
    pub depth: f32,
    pub age_s: f32,
}

#[derive(Clone, Copy, Debug)]
struct EdgeConstraint {
    a: u32,
    b: u32,
    rest_len: f32,
}

#[derive(Clone, Copy, Debug)]
struct BendHinge {
    v0: u32,
    v1: u32,
    v2: u32,
    v3: u32,
    edge_len: f32,
    rest_cos: f32,
    rest_sin: f32,
}

/// Immutable topology, rest geometry, area weights, 3-color bend hinges, and
/// precomputed rest-overlap self-collision masks for a soft-tissue ROI.
#[derive(Clone, Debug)]
pub struct WiggyXpbdMesh {
    pub vertex_count: usize,
    /// Mapping from local ROI particle index `0..N` back to host mesh vertex index.
    pub roi_indices: Vec<u32>,
    /// Packed rest positions `[x, y, z, 0.0]`.
    pub rest_pos: Vec<[f32; 4]>,
    /// Packed rest vertex normals `[nx, ny, nz, 0.0]`.
    pub rest_norm: Vec<[f32; 4]>,
    /// Per-vertex area fraction summing to `1.0` (used for mass-resolution invariance).
    pub area_frac: Vec<f32>,
    /// Per-vertex pin weight in `[0.0, 1.0]` (`>= 1.0 - 1e-5` means `inv_mass = 0.0`).
    pub pin_weights: Vec<f32>,
    pub triangles: Vec<[u32; 3]>,
    pub tri_rest_area: Vec<f32>,
    pub rest_volume: f32,
    pub volume_sign: f32,
    pub avg_edge_len: f32,
    pub contact_radius: f32,
    // Compact streaming constraint records.
    edges: Vec<EdgeConstraint>,
    bends: Vec<BendHinge>,
    bend_color_bounds: [usize; BEND_COLOR_COUNT + 1],
    // CSR 1-ring adjacency for corrective smooth, membrane wave, and collision exclusion.
    adj_offsets: Vec<usize>,
    adj_neighbors: Vec<u32>,
    // Open-addressed sorted-pair hash table of `Far-At-Rest` excluded pairs.
    rest_overlap_keys: Vec<u64>,
    rest_overlap_mask: usize,
    // 3-ray odd-parity mask marking vertices lying inside another rest shell.
    sb_rest_in: Vec<bool>,
}

impl WiggyXpbdMesh {
    /// Builds a [`WiggyXpbdMesh`] directly from local positions, triangles, and pin weights.
    #[must_use]
    pub fn from_local(positions: &[Vec3], triangles: &[[u32; 3]], pin_weights: &[f32]) -> Self {
        let roi_indices: Vec<u32> = (0..positions.len()).map(|i| i as u32).collect();
        Self::build_internal(positions, triangles, &roi_indices, pin_weights, true)
    }

    /// Extracts an ROI subset from a full host mesh (`positions`, `triangles`,
    /// `roi_indices`, `pin_weights`), deduplicating `roi_indices` while preserving order.
    #[must_use]
    pub fn from_pelvic_roi(
        positions: &[Vec3],
        triangles: &[[u32; 3]],
        roi_indices: &[u32],
        pin_weights: &[f32],
    ) -> Self {
        Self::build_internal(positions, triangles, roi_indices, pin_weights, false)
    }

    fn build_internal(
        positions: &[Vec3],
        triangles: &[[u32; 3]],
        roi_indices: &[u32],
        pin_weights: &[f32],
        is_local: bool,
    ) -> Self {
        let mut local_roi = Vec::with_capacity(roi_indices.len());
        let mut local_pins = Vec::with_capacity(roi_indices.len());
        let mut global_to_local: HashMap<u32, u32> = HashMap::with_capacity(roi_indices.len());
        let mut rest_pos = Vec::with_capacity(roi_indices.len());

        for (i, &gidx) in roi_indices.iter().enumerate() {
            let Some(&p) = positions.get(gidx as usize) else {
                continue;
            };
            if global_to_local.contains_key(&gidx) {
                continue;
            }
            let lidx = local_roi.len() as u32;
            global_to_local.insert(gidx, lidx);
            local_roi.push(gidx);
            let p_clean = if p.is_finite() { p } else { Vec3::ZERO };
            rest_pos.push([p_clean.x, p_clean.y, p_clean.z, 0.0]);
            let pin = pin_weights
                .get(i)
                .copied()
                .filter(|v| v.is_finite())
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            local_pins.push(pin);
        }

        let n = local_roi.len();
        let mut local_tris = Vec::with_capacity(triangles.len());
        for &tri in triangles {
            let mapped = if is_local {
                let (a, b, c) = (tri[0], tri[1], tri[2]);
                if (a as usize) < n && (b as usize) < n && (c as usize) < n {
                    Some([a, b, c])
                } else {
                    None
                }
            } else {
                match (
                    global_to_local.get(&tri[0]),
                    global_to_local.get(&tri[1]),
                    global_to_local.get(&tri[2]),
                ) {
                    (Some(&a), Some(&b), Some(&c)) => Some([a, b, c]),
                    _ => None,
                }
            };
            if let Some([a, b, c]) = mapped
                && a != b
                && b != c
                && c != a
            {
                local_tris.push([a, b, c]);
            }
        }

        // Area-weighted vertex fractions & rest normals.
        let mut tri_rest_area = Vec::with_capacity(local_tris.len());
        let mut vert_area = vec![0.0_f32; n];
        let mut rest_norm = vec![[0.0_f32; 4]; n];

        let mut centroid = Vec3::ZERO;
        if n > 0 {
            let inv_n = 1.0 / n as f32;
            for p in &rest_pos {
                centroid.x += p[0];
                centroid.y += p[1];
                centroid.z += p[2];
            }
            centroid *= inv_n;
        }

        let mut raw_signed_vol = 0.0_f32;
        for &[i0, i1, i2] in &local_tris {
            let p0 = p4_vec3(rest_pos[i0 as usize]);
            let p1 = p4_vec3(rest_pos[i1 as usize]);
            let p2 = p4_vec3(rest_pos[i2 as usize]);
            let cross = (p1 - p0).cross(p2 - p0);
            let area = 0.5 * cross.length();
            tri_rest_area.push(area);
            let a_third = area * (1.0 / 3.0);
            vert_area[i0 as usize] += a_third;
            vert_area[i1 as usize] += a_third;
            vert_area[i2 as usize] += a_third;

            for idx in [i0 as usize, i1 as usize, i2 as usize] {
                rest_norm[idx][0] += cross.x;
                rest_norm[idx][1] += cross.y;
                rest_norm[idx][2] += cross.z;
            }
            raw_signed_vol += (p0 - centroid).dot(cross) * (1.0 / 6.0);
        }

        let volume_sign = if raw_signed_vol >= 0.0 { 1.0 } else { -1.0 };
        let rest_volume = raw_signed_vol.abs();

        for rn in &mut rest_norm {
            let v = vec3(rn[0], rn[1], rn[2]);
            let len = v.length();
            if len > EPS {
                let inv = 1.0 / len;
                *rn = [v.x * inv, v.y * inv, v.z * inv, 0.0];
            } else {
                *rn = [0.0, 1.0, 0.0, 0.0];
            }
        }

        let area_sum: f32 = vert_area.iter().copied().sum();
        let mut area_frac = if area_sum > 1.0e-12 {
            let inv = 1.0 / area_sum;
            vert_area
                .iter()
                .map(|&a| (a * inv).max(1.0e-5 / n.max(1) as f32))
                .collect::<Vec<_>>()
        } else {
            vec![1.0 / n.max(1) as f32; n]
        };
        let frac_sum: f32 = area_frac.iter().copied().sum();
        if frac_sum > 0.0 {
            let inv = 1.0 / frac_sum;
            for f in &mut area_frac {
                *f *= inv;
            }
        }

        // Single HashMap pass for unique stretch edges + directed dihedral hinges.
        let mut edge_dir_map: HashMap<u64, (u32, u32, u32, Option<u32>)> =
            HashMap::with_capacity(local_tris.len() * 2);
        let mut edges = Vec::with_capacity(local_tris.len() * 2);
        let mut adj_sets: Vec<Vec<u32>> = vec![Vec::new(); n];

        for &[i0, i1, i2] in &local_tris {
            for (u, v, opp) in [(i0, i1, i2), (i1, i2, i0), (i2, i0, i1)] {
                let (lo, hi) = if u < v { (u, v) } else { (v, u) };
                let key = pack_pair(lo, hi);
                edge_dir_map
                    .entry(key)
                    .and_modify(|entry| {
                        if entry.3.is_none() && entry.2 != opp {
                            entry.3 = Some(opp);
                        }
                    })
                    .or_insert_with(|| {
                        let p0 = p4_vec3(rest_pos[lo as usize]);
                        let p1 = p4_vec3(rest_pos[hi as usize]);
                        let len = (p1 - p0).length();
                        if len > EPS {
                            edges.push(EdgeConstraint {
                                a: lo,
                                b: hi,
                                rest_len: len,
                            });
                            adj_sets[lo as usize].push(hi);
                            adj_sets[hi as usize].push(lo);
                        }
                        (u, v, opp, None)
                    });
            }
        }

        // Reorder stretch edges into greedy conflict-free waves so consecutive
        // edges share zero vertices (eliminates RAW store-forwarding stalls).
        edges.sort_unstable_by_key(|e| (e.a, e.b));
        let mut edge_color = vec![0_u8; edges.len()];
        let mut edge_used_mask = vec![0_u32; n];
        for (ei, e) in edges.iter().enumerate() {
            let busy = edge_used_mask[e.a as usize] | edge_used_mask[e.b as usize];
            let c = (!busy).trailing_zeros().min(31) as u8;
            edge_color[ei] = c;
            let bit = 1_u32 << c;
            edge_used_mask[e.a as usize] |= bit;
            edge_used_mask[e.b as usize] |= bit;
        }
        let mut paired_edges: Vec<(u8, EdgeConstraint)> = edges
            .into_iter()
            .zip(edge_color)
            .map(|(e, c)| (c, e))
            .collect();
        paired_edges.sort_unstable_by_key(|&(c, e)| (c, e.a, e.b));
        let edges: Vec<EdgeConstraint> = paired_edges.into_iter().map(|(_, e)| e).collect();

        // Build rotation-invariant dihedral hinges storing `(rest_cos, rest_sin)`.
        let mut raw_hinges = Vec::with_capacity(edge_dir_map.len());
        for &(v0, v1, v2, opt_v3) in edge_dir_map.values() {
            let Some(v3) = opt_v3 else { continue };
            let p0 = p4_vec3(rest_pos[v0 as usize]);
            let p1 = p4_vec3(rest_pos[v1 as usize]);
            let p2 = p4_vec3(rest_pos[v2 as usize]);
            let p3 = p4_vec3(rest_pos[v3 as usize]);
            let e = p1 - p0;
            let e_len = e.length();
            if e_len <= EPS {
                continue;
            }
            let n1 = e.cross(p2 - p0);
            let n2 = (p3 - p0).cross(e);
            let l1 = n1.length();
            let l2 = n2.length();
            if l1 <= 1.0e-10 || l2 <= 1.0e-10 {
                continue;
            }
            let u = n1 / l1;
            let w = n2 / l2;
            let e_hat = e / e_len;
            let rest_cos = u.dot(w).clamp(-1.0, 1.0);
            let rest_sin = u.cross(w).dot(e_hat);
            raw_hinges.push(BendHinge {
                v0,
                v1,
                v2,
                v3,
                edge_len: e_len,
                rest_cos,
                rest_sin,
            });
        }

        // Greedy 3-coloring for rotation-invariant bend hinges, ordered within each
        // color into vertex-disjoint sub-waves to break RAW store-forwarding chains.
        raw_hinges.sort_unstable_by_key(|h| (h.v0, h.v1, h.v2, h.v3));
        let mut color_buckets: [Vec<(u32, BendHinge)>; BEND_COLOR_COUNT] =
            [Vec::new(), Vec::new(), Vec::new()];
        let mut vert_color_counts = vec![[0_u16; BEND_COLOR_COUNT]; n];
        let mut subwave_mask = [vec![0_u64; n], vec![0_u64; n], vec![0_u64; n]];
        for h in raw_hinges {
            let mut best_c = 0_usize;
            let mut best_cost = u32::MAX;
            for c in 0..BEND_COLOR_COUNT {
                let cost = vert_color_counts[h.v0 as usize][c] as u32
                    + vert_color_counts[h.v1 as usize][c] as u32
                    + vert_color_counts[h.v2 as usize][c] as u32
                    + vert_color_counts[h.v3 as usize][c] as u32;
                if cost < best_cost {
                    best_cost = cost;
                    best_c = c;
                    if cost == 0 {
                        break;
                    }
                }
            }
            for v in [h.v0, h.v1, h.v2, h.v3] {
                vert_color_counts[v as usize][best_c] += 1;
            }
            let busy = subwave_mask[best_c][h.v0 as usize]
                | subwave_mask[best_c][h.v1 as usize]
                | subwave_mask[best_c][h.v2 as usize]
                | subwave_mask[best_c][h.v3 as usize];
            let sw = (!busy).trailing_zeros().min(63);
            let bit = 1_u64 << sw;
            for v in [h.v0, h.v1, h.v2, h.v3] {
                subwave_mask[best_c][v as usize] |= bit;
            }
            color_buckets[best_c].push((sw, h));
        }

        let total_hinges: usize = color_buckets.iter().map(Vec::len).sum();
        let mut bends = Vec::with_capacity(total_hinges);
        let mut bend_color_bounds = [0_usize; BEND_COLOR_COUNT + 1];
        for c in 0..BEND_COLOR_COUNT {
            color_buckets[c].sort_unstable_by_key(|&(sw, _)| sw);
            for (_, h) in color_buckets[c].drain(..) {
                bends.push(h);
            }
            bend_color_bounds[c + 1] = bends.len();
        }

        // CSR 1-ring adjacency (sorted & deduped).
        let mut adj_offsets = Vec::with_capacity(n + 1);
        let mut adj_neighbors = Vec::with_capacity(edges.len() * 2);
        adj_offsets.push(0);
        for mut nbrs in adj_sets {
            nbrs.sort_unstable();
            nbrs.dedup();
            adj_neighbors.extend_from_slice(&nbrs);
            adj_offsets.push(adj_neighbors.len());
        }

        let avg_edge_len = if edges.is_empty() {
            0.01
        } else {
            let sum: f32 = edges.iter().map(|e| e.rest_len).sum();
            (sum / edges.len() as f32).max(1.0e-4)
        };
        let contact_radius = (avg_edge_len * 0.42).clamp(0.001, 0.015);

        // Precompute Far-At-Rest non-adjacent close pairs + 3-ray odd-parity `sb_rest_in`.
        let (rest_overlap_keys, rest_overlap_mask) = build_rest_overlap_table(
            &rest_pos,
            &adj_offsets,
            &adj_neighbors,
            contact_radius * 2.25,
        );
        let sb_rest_in =
            compute_rest_in_parity_mask(&rest_pos, &rest_norm, &local_tris, avg_edge_len);

        Self {
            vertex_count: n,
            roi_indices: local_roi,
            rest_pos,
            rest_norm,
            area_frac,
            pin_weights: local_pins,
            triangles: local_tris,
            tri_rest_area,
            rest_volume,
            volume_sign,
            avg_edge_len,
            contact_radius,
            edges,
            bends,
            bend_color_bounds,
            adj_offsets,
            adj_neighbors,
            rest_overlap_keys,
            rest_overlap_mask,
            sb_rest_in,
        }
    }

    #[inline]
    #[must_use]
    pub fn is_rest_overlap_pair(&self, a: u32, b: u32) -> bool {
        if self.rest_overlap_keys.is_empty() {
            return false;
        }
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        let key = pack_pair(lo, hi);
        let mask = self.rest_overlap_mask;
        let mut idx = mix_u64(key) & mask;
        loop {
            let slot = self.rest_overlap_keys[idx];
            if slot == key {
                return true;
            }
            if slot == EMPTY_U64 {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    #[must_use]
    pub fn are_adjacent(&self, a: u32, b: u32) -> bool {
        let start = self.adj_offsets[a as usize];
        let end = self.adj_offsets[a as usize + 1];
        self.adj_neighbors[start..end].binary_search(&b).is_ok()
    }

    #[inline]
    #[must_use]
    pub fn vertex_rest_in(&self, idx: usize) -> bool {
        self.sb_rest_in.get(idx).copied().unwrap_or(false)
    }

    #[inline]
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    #[inline]
    #[must_use]
    pub fn bend_count(&self) -> usize {
        self.bends.len()
    }
}

#[derive(Clone, Copy, Debug)]
struct SelfContact {
    a: u32,
    b: u32,
    nx: f32,
    ny: f32,
    nz: f32,
    v_n_in: f32,
}

/// Zero-allocation runtime solver state paired with a [`WiggyXpbdMesh`].
#[derive(Clone, Debug)]
pub struct WiggyXpbdSolver {
    mesh: WiggyXpbdMesh,
    config: AnatomyPhysicsConfig,
    // Packed 16-byte SoA/AoSoA particle state (`pos_w[i] = [x, y, z, inv_mass]`).
    pos_w: Vec<[f32; 4]>,
    prev_p: Vec<[f32; 4]>,
    vel: Vec<[f32; 4]>,
    prev_t: Vec<[f32; 4]>,
    mass: Vec<f32>,
    // Preallocated XPBD constraint multipliers & scratch arrays.
    edge_lambda: Vec<f32>,
    /// Packed `[alpha, inv_denom, l0_sq, inv_l0]` per edge, refreshed only when `alpha` or mass changes.
    edge_params: Vec<[f32; 4]>,
    cached_edge_alpha_scale: f32,
    cached_mass_kg: f32,
    bend_lambda: Vec<f32>,
    vol_g: Vec<[f32; 3]>,
    norm: Vec<[f32; 3]>,
    sqz: Vec<[f32; 3]>,
    // Delta-only corrective smooth ping-pong scratch.
    delta_a: Vec<[f32; 3]>,
    delta_b: Vec<[f32; 3]>,
    // Membrane wave field (`Wiggy Return Wave`).
    wave_u: Vec<f32>,
    wave_v: Vec<f32>,
    wave_next: Vec<f32>,
    has_membrane_wave: bool,
    // Persistent hydrostatic inflation accumulator (`0.995` leak per substep).
    inflation: f32,
    // 3-slot damped normal ripple and 3-slot contact dent (`Wave Soft Bodies`).
    ripples: [RippleSlot; RIPPLE_SLOT_COUNT],
    dents: [DentSlot; DENT_SLOT_COUNT],
    // Preallocated 1D Sweep-and-Prune (SAP) broadphase arrays (zero alloc).
    sap_order: Vec<u32>,
    sap_x: Vec<f32>,
    contacts: Vec<SelfContact>,
    // Cached telemetry / diagnostics.
    current_volume: f32,
    cached_max_disp_mm: f32,
    last_reset_count: u32,
    aabb_min: Vec3,
    aabb_max: Vec3,
    prev_targets_initialized: bool,
    sleeping: bool,
}

impl WiggyXpbdSolver {
    /// Builds a solver from an already-constructed [`WiggyXpbdMesh`].
    #[must_use]
    pub fn new(mesh: WiggyXpbdMesh, config: AnatomyPhysicsConfig) -> Self {
        let cfg = config.sanitized();
        let n = mesh.vertex_count;
        let max_contacts = (n * 4).max(16);
        let sap_order: Vec<u32> = (0..n as u32).collect();
        let sap_x: Vec<f32> = mesh.rest_pos.iter().map(|p| p[0]).collect();

        let mut solver = Self {
            pos_w: mesh.rest_pos.clone(),
            prev_p: mesh.rest_pos.clone(),
            vel: vec![[0.0; 4]; n],
            prev_t: mesh.rest_pos.clone(),
            mass: vec![0.0; n],
            edge_lambda: vec![0.0; mesh.edges.len()],
            edge_params: vec![[0.0; 4]; mesh.edges.len()],
            cached_edge_alpha_scale: -1.0,
            cached_mass_kg: -1.0,
            bend_lambda: vec![0.0; mesh.bends.len()],
            vol_g: vec![[0.0; 3]; n],
            norm: mesh.rest_norm.iter().map(|r| [r[0], r[1], r[2]]).collect(),
            sqz: vec![[0.0; 3]; n],
            delta_a: vec![[0.0; 3]; n],
            delta_b: vec![[0.0; 3]; n],
            wave_u: vec![0.0; n],
            wave_v: vec![0.0; n],
            wave_next: vec![0.0; n],
            has_membrane_wave: false,
            inflation: 0.0,
            ripples: [RippleSlot::default(); RIPPLE_SLOT_COUNT],
            dents: [DentSlot::default(); DENT_SLOT_COUNT],
            sap_order,
            sap_x,
            contacts: Vec::with_capacity(max_contacts),
            current_volume: mesh.rest_volume,
            cached_max_disp_mm: 0.0,
            last_reset_count: 0,
            aabb_min: Vec3::ZERO,
            aabb_max: Vec3::ZERO,
            prev_targets_initialized: true,
            sleeping: true,
            mesh,
            config: cfg,
        };
        solver.recompute_masses();
        solver.recompute_aabb();
        solver.sort_sap();
        solver
    }

    /// Zero-boilerplate helper constructing a ready-to-step solver directly on
    /// a `GrownHuman` (or any indexed mesh) pelvic ROI.
    #[must_use]
    pub fn from_pelvic_roi(
        positions: &[Vec3],
        triangles: &[[u32; 3]],
        roi_indices: &[u32],
        pin_weights: &[f32],
        config: AnatomyPhysicsConfig,
    ) -> Self {
        let mesh = WiggyXpbdMesh::from_pelvic_roi(positions, triangles, roi_indices, pin_weights);
        Self::new(mesh, config)
    }

    /// Convenience builder from a local vertex/triangle array.
    #[must_use]
    pub fn from_local(
        positions: &[Vec3],
        triangles: &[[u32; 3]],
        pin_weights: &[f32],
        config: AnatomyPhysicsConfig,
    ) -> Self {
        let mesh = WiggyXpbdMesh::from_local(positions, triangles, pin_weights);
        Self::new(mesh, config)
    }

    #[inline]
    #[must_use]
    pub fn mesh(&self) -> &WiggyXpbdMesh {
        &self.mesh
    }

    #[inline]
    #[must_use]
    pub fn config(&self) -> AnatomyPhysicsConfig {
        self.config
    }

    /// Updates physics config in place without allocating.
    pub fn set_config(&mut self, config: AnatomyPhysicsConfig) {
        let cfg = config.sanitized();
        let mass_changed = (cfg.mass_kg - self.config.mass_kg).abs() > 1.0e-7;
        self.config = cfg;
        if mass_changed {
            self.recompute_masses();
        }
        self.sleeping = false;
    }

    fn recompute_masses(&mut self) {
        let n = self.mesh.vertex_count;
        for i in 0..n {
            let m = (self.config.mass_kg * self.mesh.area_frac[i]).max(1.0e-5);
            self.mass[i] = m;
            self.pos_w[i][3] = if self.mesh.pin_weights[i] >= 1.0 - 1.0e-5 {
                0.0
            } else {
                1.0 / m
            };
        }
    }

    /// Resets all particle state, velocities, waves, ripples, dents, and inflation to rest.
    pub fn reset_to_rest(&mut self) {
        for i in 0..self.mesh.vertex_count {
            let r = self.mesh.rest_pos[i];
            self.pos_w[i][0] = r[0];
            self.pos_w[i][1] = r[1];
            self.pos_w[i][2] = r[2];
            self.prev_p[i] = r;
            self.prev_t[i] = r;
        }
        self.vel.fill([0.0; 4]);
        self.wave_u.fill(0.0);
        self.wave_v.fill(0.0);
        self.has_membrane_wave = false;
        self.inflation = 0.0;
        self.ripples = [RippleSlot::default(); RIPPLE_SLOT_COUNT];
        self.dents = [DentSlot::default(); DENT_SLOT_COUNT];
        self.current_volume = self.mesh.rest_volume;
        self.cached_max_disp_mm = 0.0;
        self.last_reset_count = 0;
        self.prev_targets_initialized = true;
        self.sleeping = true;
        self.recompute_aabb();
        self.sort_sap();
    }

    /// Directly sets a particle's position and velocity (useful for perturbation
    /// and NaN/Inf self-recovery testing).
    pub fn inject_vertex_state(&mut self, idx: usize, pos: Vec3, vel: Vec3) {
        if idx < self.mesh.vertex_count {
            self.pos_w[idx][0] = pos.x;
            self.pos_w[idx][1] = pos.y;
            self.pos_w[idx][2] = pos.z;
            self.vel[idx] = [vel.x, vel.y, vel.z, 0.0];
            self.sleeping = false;
        }
    }

    /// Applies a smooth Gaussian velocity impulse around `center` (zero alloc).
    pub fn apply_impulse_at(&mut self, center: Vec3, radius: f32, impulse_mps: Vec3) {
        if !center.is_finite() || !impulse_mps.is_finite() || impulse_mps.length_squared() == 0.0 {
            return;
        }
        let r = radius.max(1.0e-4);
        let inv_r2 = 1.0 / (r * r);
        let mag = impulse_mps.length();
        for i in 0..self.mesh.vertex_count {
            let pw = self.pos_w[i];
            if pw[3] == 0.0 {
                continue;
            }
            let dx = pw[0] - center.x;
            let dy = pw[1] - center.y;
            let dz = pw[2] - center.z;
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < r * r * 9.0 {
                let w = (-d2 * inv_r2).exp();
                self.vel[i][0] += impulse_mps.x * w;
                self.vel[i][1] += impulse_mps.y * w;
                self.vel[i][2] += impulse_mps.z * w;
                let nm = self.norm[i];
                let vn = (impulse_mps.x * nm[0] + impulse_mps.y * nm[1] + impulse_mps.z * nm[2]) * w;
                if mag * w > PRESS_SPEED_DEADZONE_MPS {
                    self.wave_v[i] = (self.wave_v[i] + vn * 0.08 * self.config.ripple_amp)
                        .clamp(-2.0, 2.0);
                    self.has_membrane_wave = true;
                }
            }
        }
        self.sleeping = false;
    }

    /// Queues a damped normal ripple in one of the 3 fixed wave slots (zero alloc).
    pub fn trigger_ripple(&mut self, center: Vec3, amp: f32, radius: f32) {
        if !center.is_finite() || !amp.is_finite() || !radius.is_finite() || amp.abs() <= 1.0e-6 {
            return;
        }
        let mut slot_idx = 0_usize;
        let mut max_age = -1.0_f32;
        for (i, slot) in self.ripples.iter().enumerate() {
            if !slot.active {
                slot_idx = i;
                break;
            }
            if slot.age_s > max_age {
                max_age = slot.age_s;
                slot_idx = i;
            }
        }
        self.ripples[slot_idx] = RippleSlot {
            active: true,
            center,
            radius: radius.max(1.0e-3),
            amp: amp.clamp(-0.02, 0.02),
            age_s: 0.0,
            decay: self.config.wave_decay,
        };
        self.sleeping = false;
    }

    /// Queues a spherical contact dent in one of the 3 fixed dent slots (zero alloc).
    pub fn trigger_dent(&mut self, center: Vec3, normal: Vec3, depth: f32, radius: f32) {
        if !center.is_finite() || !normal.is_finite() || !depth.is_finite() || depth <= 1.0e-6 {
            return;
        }
        let n_len = normal.length();
        if n_len <= EPS {
            return;
        }
        let n_hat = normal / n_len;
        let mut slot_idx = 0_usize;
        let mut max_age = -1.0_f32;
        for (i, slot) in self.dents.iter().enumerate() {
            if !slot.active {
                slot_idx = i;
                break;
            }
            if slot.age_s > max_age {
                max_age = slot.age_s;
                slot_idx = i;
            }
        }
        self.dents[slot_idx] = DentSlot {
            active: true,
            center,
            normal: n_hat,
            radius: radius.max(1.0e-3),
            depth: depth.clamp(0.0, self.config.max_distance_m * 0.8),
            age_s: 0.0,
        };
        self.sleeping = false;
    }

    #[inline]
    #[must_use]
    pub fn position(&self, idx: usize) -> Vec3 {
        p4_vec3(self.pos_w[idx])
    }

    #[inline]
    #[must_use]
    pub fn velocity(&self, idx: usize) -> Vec3 {
        p4_vec3(self.vel[idx])
    }

    #[inline]
    #[must_use]
    pub fn vertex_mass(&self, idx: usize) -> f32 {
        self.mass[idx]
    }

    #[inline]
    #[must_use]
    pub fn vertex_inv_mass(&self, idx: usize) -> f32 {
        self.pos_w[idx][3]
    }

    #[inline]
    #[must_use]
    pub fn rest_volume(&self) -> f32 {
        self.mesh.rest_volume
    }

    #[inline]
    #[must_use]
    pub fn current_volume(&self) -> f32 {
        self.current_volume
    }

    #[inline]
    #[must_use]
    pub fn inflation(&self) -> f32 {
        self.inflation
    }

    #[inline]
    #[must_use]
    pub fn last_reset_count(&self) -> u32 {
        self.last_reset_count
    }

    #[inline]
    #[must_use]
    pub fn ripples(&self) -> &[RippleSlot; RIPPLE_SLOT_COUNT] {
        &self.ripples
    }

    #[inline]
    #[must_use]
    pub fn dents(&self) -> &[DentSlot; DENT_SLOT_COUNT] {
        &self.dents
    }

    #[inline]
    #[must_use]
    pub fn aabb(&self) -> (Vec3, Vec3) {
        (self.aabb_min, self.aabb_max)
    }

    /// Scatters simulated ROI positions straight back into a host mesh vertex buffer.
    pub fn apply_to_host_into(&self, host_positions: &mut [Vec3]) {
        for (i, &gidx) in self.mesh.roi_indices.iter().enumerate() {
            if let Some(slot) = host_positions.get_mut(gidx as usize) {
                *slot = p4_vec3(self.pos_w[i]);
            }
        }
    }

    /// Advances the solver by `input.dt_s` and writes output ROI positions into
    /// `out_positions` with **0 heap allocations**.
    pub fn step_into(
        &mut self,
        input: WiggyStepInput<'_>,
        out_positions: &mut [Vec3],
    ) -> AnatomyTelemetry {
        self.step_with_schedule(input, self.config.substeps, self.config.solver_passes, out_positions)
    }

    fn step_with_schedule(
        &mut self,
        input: WiggyStepInput<'_>,
        substeps: u32,
        solver_passes: u32,
        out_positions: &mut [Vec3],
    ) -> AnatomyTelemetry {
        let n = self.mesh.vertex_count;
        if n == 0 || input.targets.len() < n || out_positions.len() < n {
            return AnatomyTelemetry {
                xpbd_idle_bypassed: true,
                bone_restore_strength: self.config.bone_restore_strength,
                ..AnatomyTelemetry::default()
            };
        }

        let dt = if input.dt_s.is_finite() && input.dt_s > 0.0 {
            input.dt_s.min(MAX_DT_S)
        } else {
            self.write_outputs(out_positions, false);
            return self.build_telemetry_cached(true);
        };
        let inv_dt = 1.0 / dt;

        // 1. Pre-step NaN / Inf / teleport guard + idle scan in one tight L1 pass.
        let max_dist = self.config.max_distance_m;
        let max_reach = max_dist * 4.0;
        let max_reach_sq = max_reach * max_reach;
        let mut resets = 0_u32;
        if !self.inflation.is_finite() {
            self.inflation = 0.0;
        }
        let mut max_target_speed_sq = 0.0_f32;
        let mut max_vel_sq = 0.0_f32;
        let mut max_disp_sq = 0.0_f32;
        let prev_init = self.prev_targets_initialized;

        for i in 0..n {
            let t_raw = input.targets[i];
            let r = self.mesh.rest_pos[i];
            let (tx, ty, tz) = if t_raw.is_finite() {
                (t_raw.x, t_raw.y, t_raw.z)
            } else {
                resets += 1;
                (r[0], r[1], r[2])
            };

            let pw = self.pos_w[i];
            let vv = self.vel[i];
            let dtx = pw[0] - tx;
            let dty = pw[1] - ty;
            let dtz = pw[2] - tz;
            let d_sq = dtx * dtx + dty * dty + dtz * dtz;
            let state_ok = pw[0].is_finite()
                && pw[1].is_finite()
                && pw[2].is_finite()
                && vv[0].is_finite()
                && vv[1].is_finite()
                && vv[2].is_finite()
                && d_sq.is_finite()
                && d_sq < max_reach_sq;
            if !state_ok || !self.wave_u[i].is_finite() || !self.wave_v[i].is_finite() {
                self.pos_w[i] = [tx, ty, tz, pw[3]];
                self.prev_p[i] = [tx, ty, tz, pw[3]];
                self.vel[i] = [0.0; 4];
                self.wave_u[i] = 0.0;
                self.wave_v[i] = 0.0;
                resets += 1;
            } else if pw[3] > 0.0 {
                let v_sq = vv[0] * vv[0] + vv[1] * vv[1] + vv[2] * vv[2];
                if v_sq > max_vel_sq {
                    max_vel_sq = v_sq;
                }
                if d_sq > max_disp_sq {
                    max_disp_sq = d_sq;
                }
            }

            if prev_init {
                let pt = self.prev_t[i];
                let gdx = tx - pt[0];
                let gdy = ty - pt[1];
                let gdz = tz - pt[2];
                let gs_sq = (gdx * gdx + gdy * gdy + gdz * gdz) * (inv_dt * inv_dt);
                if gs_sq > max_target_speed_sq {
                    max_target_speed_sq = gs_sq;
                }
            }
        }
        self.last_reset_count = resets;
        self.prev_targets_initialized = true;

        // 2. Idle bypass check.
        let thresh = self.config.idle_threshold_mps;
        let thresh_sq = thresh * thresh;
        let grav = if input.gravity.is_finite() {
            input.gravity
        } else {
            Vec3::ZERO
        };
        let ext_acc = if input.external_accel.is_finite() {
            input.external_accel
        } else {
            Vec3::ZERO
        };
        let ext_imp = if input.external_impulse.is_finite() {
            input.external_impulse
        } else {
            Vec3::ZERO
        };
        let total_acc = grav + ext_acc;
        let has_waves =
            self.ripples.iter().any(|s| s.active) || self.dents.iter().any(|s| s.active);

        if resets == 0
            && !has_waves
            && input.colliders.is_empty()
            && self.inflation <= 1.0e-5
            && max_vel_sq <= thresh_sq
            && max_target_speed_sq <= thresh_sq
            && total_acc.length_squared() <= thresh_sq
            && ext_imp.length_squared() <= thresh_sq
            && max_disp_sq <= (thresh * 0.25) * (thresh * 0.25)
        {
            self.sleeping = true;
            self.cached_max_disp_mm = max_disp_sq.sqrt() * 1000.0;
            for (dst, src) in out_positions.iter_mut().zip(&self.pos_w) {
                *dst = vec3(src[0], src[1], src[2]);
            }
            return self.build_telemetry_cached(true);
        }

        self.sleeping = false;
        let sub_n = substeps.clamp(1, 8);
        let pass_n = solver_passes.clamp(2, 16);
        let h = dt / sub_n as f32;
        let h2 = h * h;
        let inv_h = 1.0 / h;
        let bend_scale = if input.bending_stiffness_scale.is_finite() {
            input.bending_stiffness_scale.clamp(0.1, 20.0)
        } else {
            1.0
        };

        let s_global = self.config.bone_restore_strength;
        let s3_k_base = s_global * s_global * s_global * 1600.0;
        let drag_c = self.config.damping * 8.0;
        let hc = h * drag_c;
        let edge_alpha_scale = self.config.stretchiness * self.config.stretchiness * 0.01 / h2;
        let bend_alpha_scale =
            (self.config.bendiness * self.config.bendiness * 0.05) / (h2 * bend_scale);
        let bend_damp_gamma = (0.04 * self.config.damping).clamp(0.0, 0.5);
        let friction_damp = (-self.config.friction * h * 60.0).exp().clamp(0.0, 1.0);
        let bounce = self.config.bounce;
        let v0 = self.mesh.rest_volume;
        let has_volume = self.config.pressure > 1.0e-4 && v0 > MIN_ABS_VOL;
        let vol_alpha = if has_volume {
            let scale_ref = v0.powf(4.0 / 3.0) / self.config.mass_kg.max(1.0e-4);
            let h_ratio = 1.0 / (240.0 * h);
            0.012 * (1.0 / self.config.pressure.max(0.05)) * scale_ref * h_ratio * h_ratio
        } else {
            f32::INFINITY
        };
        let has_squeeze = has_volume && self.config.squeeze_strength > 1.0e-4;
        let has_colliders = !input.colliders.is_empty();

        // One-shot external velocity impulse distributed at start of frame.
        if ext_imp.length_squared() > 0.0 {
            for i in 0..n {
                if self.pos_w[i][3] > 0.0 {
                    self.vel[i][0] += ext_imp.x;
                    self.vel[i][1] += ext_imp.y;
                    self.vel[i][2] += ext_imp.z;
                }
            }
        }

        // Advance damped ripples & dents once per frame.
        self.advance_waves_and_dents(dt);

        // Triangle-inequality SAP early-out: every non-excluded pair starts >= 2.25*r apart,
        // so zero dynamic contacts are possible while every vertex stays within 0.12*r of rest.
        let safe_r = self.mesh.contact_radius * 0.12;
        if max_disp_sq > safe_r * safe_r || max_target_speed_sq > 0.0 {
            self.detect_self_contacts_sap();
        } else {
            self.contacts.clear();
        }
        let has_self_contacts = !self.contacts.is_empty();

        // Precompute per-edge `[alpha, inv_denom, l0_sq, inv_l0]` when `alpha` or mass changes
        // (eliminates both fsqrt and fdiv from the 99.9% hot stretch path).
        if (edge_alpha_scale - self.cached_edge_alpha_scale).abs() > 1.0e-12
            || (self.config.mass_kg - self.cached_mass_kg).abs() > 1.0e-7
        {
            for (edge, params) in self.mesh.edges.iter().zip(self.edge_params.iter_mut()) {
                let w_sum = self.pos_w[edge.a as usize][3] + self.pos_w[edge.b as usize][3];
                let l0 = edge.rest_len;
                let alpha = edge_alpha_scale * l0;
                *params = if w_sum > 0.0 {
                    [alpha, 1.0 / (w_sum + alpha), l0 * l0, 1.0 / l0]
                } else {
                    [0.0, 0.0, l0 * l0, 0.0]
                };
            }
            self.cached_edge_alpha_scale = edge_alpha_scale;
            self.cached_mass_kg = self.config.mass_kg;
        }

        let inv_sub = 1.0 / sub_n as f32;
        let mut last_vol = self.mesh.rest_volume;
        for sub in 0..sub_n {
            let frac = (sub + 1) as f32 * inv_sub;

            // A. Integrate external forces + GN_Tools Bone Restore + rest-relative damping.
            for i in 0..n {
                let t_raw = input.targets[i];
                let r = self.mesh.rest_pos[i];
                let (t_end_x, t_end_y, t_end_z) = if t_raw.is_finite() {
                    (t_raw.x, t_raw.y, t_raw.z)
                } else {
                    (r[0], r[1], r[2])
                };
                let pt = self.prev_t[i];
                let tx = pt[0] + (t_end_x - pt[0]) * frac;
                let ty = pt[1] + (t_end_y - pt[1]) * frac;
                let tz = pt[2] + (t_end_z - pt[2]) * frac;

                let pw = self.pos_w[i];
                let w = pw[3];
                if w == 0.0 {
                    self.pos_w[i] = [tx, ty, tz, 0.0];
                    self.prev_p[i] = [tx, ty, tz, 0.0];
                    self.vel[i] = [
                        (t_end_x - pt[0]) * inv_dt,
                        (t_end_y - pt[1]) * inv_dt,
                        (t_end_z - pt[2]) * inv_dt,
                        0.0,
                    ];
                    continue;
                }

                self.prev_p[i] = pw;
                let pin = self.mesh.pin_weights[i];
                let k_restore = if pin > 0.0 && pin > s_global {
                    pin * pin * pin * 1600.0 * w
                } else {
                    s3_k_base * w
                };
                let d_imp = 1.0 + k_restore * h2;
                let v_gx = (t_end_x - pt[0]) * inv_dt;
                let v_gy = (t_end_y - pt[1]) * inv_dt;
                let v_gz = (t_end_z - pt[2]) * inv_dt;

                let mut vx = self.vel[i][0] + total_acc.x * h;
                let mut vy = self.vel[i][1] + total_acc.y * h;
                let mut vz = self.vel[i][2] + total_acc.z * h;

                // Rest-relative damping: v = (v*D + v_goal*drag*h*c) / (D + h*c), drag = 1.0.
                let inv_damp = 1.0 / (d_imp + hc);
                vx = (vx * d_imp + v_gx * hc) * inv_damp;
                vy = (vy * d_imp + v_gy * hc) * inv_damp;
                vz = (vz * d_imp + v_gz * hc) * inv_damp;

                // Implicit GN_Tools Bone Restore spring pull (A-stable Backward Euler).
                if k_restore > 0.0 {
                    let kh = k_restore * h;
                    let inv_d = 1.0 / d_imp;
                    vx = (vx + (tx - pw[0]) * kh) * inv_d;
                    vy = (vy + (ty - pw[1]) * kh) * inv_d;
                    vz = (vz + (tz - pw[2]) * kh) * inv_d;
                }

                self.vel[i] = [vx, vy, vz, 0.0];
                self.pos_w[i] = [pw[0] + vx * h, pw[1] + vy * h, pw[2] + vz * h, w];
            }

            // Reset per-substep XPBD Lagrange multipliers.
            self.edge_lambda.fill(0.0);
            self.bend_lambda.fill(0.0);

            // Compute substep centroid once for volume preservation.
            let centroid = if has_volume {
                self.compute_centroid()
            } else {
                Vec3::ZERO
            };

            // B. Substep constraint solver passes: full stretch passes per substep,
            // 3-color dihedral bend at >=120 Hz (low-frequency curvature mode,
            // exact compliance scaling), and squeeze + volume preservation.
            let run_bend_sub = sub_n < 4 || (sub & 1) == 0;
            let mut vol_lambda = 0.0_f32;
            for pass in 0..pass_n {
                self.solve_edges(pass == 0);
                if pass == 0 && run_bend_sub {
                    let b_scale = if sub_n >= 4 { 0.25 } else { 1.0 };
                    self.solve_bends_3color(bend_alpha_scale * b_scale, bend_damp_gamma);
                }
                if has_colliders {
                    self.solve_external_colliders(input.colliders, h, friction_damp, bounce);
                }
                if has_volume && pass == pass_n - 1 {
                    if has_squeeze && (sub == sub_n - 1 || has_colliders) {
                        self.apply_squeeze_bulge();
                    }
                    last_vol = self.solve_volume_pressure(centroid, vol_alpha, &mut vol_lambda, true);
                }
                if has_self_contacts {
                    self.solve_self_contact_positions();
                }
            }

            // C. Derive post-constraint velocities & apply energy-free self-collision impulse.
            for i in 0..n {
                let pw = self.pos_w[i];
                if pw[3] == 0.0 {
                    continue;
                }
                let pp = self.prev_p[i];
                self.vel[i] = [
                    (pw[0] - pp[0]) * inv_h,
                    (pw[1] - pp[1]) * inv_h,
                    (pw[2] - pp[2]) * inv_h,
                    0.0,
                ];
            }
            if has_self_contacts {
                self.solve_self_contact_velocities(friction_damp);
            }

            // D. CFL-safe membrane wave update (`Wiggy Return Wave`), skipped when calm.
            if self.has_membrane_wave && self.config.ripple_amp > 1.0e-5 {
                self.step_membrane_wave(h);
            }

            // E. Max-distance leash & bounce reflection (per-substep guard).
            self.enforce_max_distance_leash(input.targets, frac, max_dist, bounce, max_reach_sq);
        }

        // F. Delta-only Wiggy Corrective Smooth (preserves sharp rest anatomy!).
        if self.config.smoothing_passes > 0 {
            self.apply_corrective_smooth(input.targets);
        }

        // Refresh previous-frame targets, cached disp, volume, and AABB telemetry.
        let mut max_d_sq = 0.0_f32;
        for i in 0..n {
            let t_raw = input.targets[i];
            let r = self.mesh.rest_pos[i];
            let t = if t_raw.is_finite() {
                [t_raw.x, t_raw.y, t_raw.z, 0.0]
            } else {
                r
            };
            self.prev_t[i] = t;
            let pw = self.pos_w[i];
            let dx = pw[0] - t[0];
            let dy = pw[1] - t[1];
            let dz = pw[2] - t[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > max_d_sq {
                max_d_sq = d2;
            }
        }
        self.cached_max_disp_mm = max_d_sq.sqrt() * 1000.0;
        self.current_volume = if has_volume && (has_colliders || max_d_sq > 1.0e-5) {
            self.compute_signed_volume()
        } else {
            last_vol
        };
        self.recompute_aabb();
        self.write_outputs(out_positions, true);
        self.build_telemetry_cached(false)
    }

    /// Zero-`sqrt`/zero-`div` XPBD stretch solver for normal strain (`0.45..1.7 * L_0²`),
    /// falling back to exact `sqrt` only on extreme deformation.
    #[inline]
    fn solve_edges(&mut self, first_pass: bool) {
        let pos_w = &mut self.pos_w;
        let edges = &self.mesh.edges;
        let lambdas = &mut self.edge_lambda;
        let params = &self.edge_params;
        if first_pass {
            for ((edge, lambda), &[_, inv_denom, l0_sq, inv_l0]) in
                edges.iter().zip(lambdas.iter_mut()).zip(params.iter())
            {
                let ia = edge.a as usize;
                let ib = edge.b as usize;
                let pa = pos_w[ia];
                let pb = pos_w[ib];
                let dx = pb[0] - pa[0];
                let dy = pb[1] - pa[1];
                let dz = pb[2] - pa[2];
                let len_sq = dx * dx + dy * dy + dz * dz;
                let (dl, s) = if len_sq >= 0.45 * l0_sq && len_sq <= 1.70 * l0_sq {
                    let dl = (l0_sq - len_sq) * (0.5 * inv_l0) * inv_denom;
                    (dl, dl * inv_l0)
                } else if len_sq > 1.0e-16 {
                    let len = len_sq.sqrt();
                    let inv_len = 1.0 / len;
                    let dl = (edge.rest_len - len) * inv_denom;
                    (dl, dl * inv_len)
                } else {
                    (0.0, 0.0)
                };
                *lambda = dl;
                let cx = dx * s;
                let cy = dy * s;
                let cz = dz * s;
                let wa = pa[3];
                let wb = pb[3];
                pos_w[ia][0] = pa[0] - cx * wa;
                pos_w[ia][1] = pa[1] - cy * wa;
                pos_w[ia][2] = pa[2] - cz * wa;
                pos_w[ib][0] = pb[0] + cx * wb;
                pos_w[ib][1] = pb[1] + cy * wb;
                pos_w[ib][2] = pb[2] + cz * wb;
            }
        } else {
            for ((edge, lambda), &[alpha, inv_denom, l0_sq, inv_l0]) in
                edges.iter().zip(lambdas.iter_mut()).zip(params.iter())
            {
                let ia = edge.a as usize;
                let ib = edge.b as usize;
                let pa = pos_w[ia];
                let pb = pos_w[ib];
                let dx = pb[0] - pa[0];
                let dy = pb[1] - pa[1];
                let dz = pb[2] - pa[2];
                let len_sq = dx * dx + dy * dy + dz * dz;
                let lam_term = alpha * *lambda;
                let (dl, s) = if len_sq >= 0.45 * l0_sq && len_sq <= 1.70 * l0_sq {
                    let dl = ((l0_sq - len_sq) * (0.5 * inv_l0) - lam_term) * inv_denom;
                    (dl, dl * inv_l0)
                } else if len_sq > 1.0e-16 {
                    let len = len_sq.sqrt();
                    let inv_len = 1.0 / len;
                    let dl = (edge.rest_len - len - lam_term) * inv_denom;
                    (dl, dl * inv_len)
                } else {
                    (0.0, 0.0)
                };
                *lambda += dl;
                let cx = dx * s;
                let cy = dy * s;
                let cz = dz * s;
                let wa = pa[3];
                let wb = pb[3];
                pos_w[ia][0] = pa[0] - cx * wa;
                pos_w[ia][1] = pa[1] - cy * wa;
                pos_w[ia][2] = pa[2] - cz * wa;
                pos_w[ib][0] = pb[0] + cx * wb;
                pos_w[ib][1] = pb[1] + cy * wb;
                pos_w[ib][2] = pb[2] + cz * wb;
            }
        }
    }

    #[inline]
    fn solve_bends_3color(&mut self, alpha_scale: f32, damp_gamma: f32) {
        let pos_w = &mut self.pos_w;
        let prev_p = &self.prev_p;
        let lambdas = &mut self.bend_lambda;
        let one_plus_g = 1.0 + damp_gamma;

        for color in 0..BEND_COLOR_COUNT {
            let start = self.mesh.bend_color_bounds[color];
            let end = self.mesh.bend_color_bounds[color + 1];
            let hinges = &self.mesh.bends[start..end];
            let lams = &mut lambdas[start..end];
            for (h, lambda) in hinges.iter().zip(lams.iter_mut()) {
                let i0 = h.v0 as usize;
                let i1 = h.v1 as usize;
                let i2 = h.v2 as usize;
                let i3 = h.v3 as usize;
                let p0 = pos_w[i0];
                let p1 = pos_w[i1];
                let p2 = pos_w[i2];
                let p3 = pos_w[i3];
                let w0 = p0[3];
                let w1 = p1[3];
                let w2 = p2[3];
                let w3 = p3[3];
                if w0 + w1 + w2 + w3 == 0.0 {
                    continue;
                }

                let ex = p1[0] - p0[0];
                let ey = p1[1] - p0[1];
                let ez = p1[2] - p0[2];
                let e_sq = ex * ex + ey * ey + ez * ez;
                if e_sq <= 1.0e-14 {
                    continue;
                }
                let e_len = e_sq.sqrt();
                let inv_e = 1.0 / e_len;
                let ehx = ex * inv_e;
                let ehy = ey * inv_e;
                let ehz = ez * inv_e;

                let ax = p2[0] - p0[0];
                let ay = p2[1] - p0[1];
                let az = p2[2] - p0[2];
                let bx = p3[0] - p0[0];
                let by = p3[1] - p0[1];
                let bz = p3[2] - p0[2];

                // n1 = e × a, n2 = b × e (both point +normal when flat).
                let n1x = ey * az - ez * ay;
                let n1y = ez * ax - ex * az;
                let n1z = ex * ay - ey * ax;
                let n2x = by * ez - bz * ey;
                let n2y = bz * ex - bx * ez;
                let n2z = bx * ey - by * ex;

                let l1_sq = n1x * n1x + n1y * n1y + n1z * n1z;
                let l2_sq = n2x * n2x + n2y * n2y + n2z * n2z;
                if l1_sq <= 1.0e-20 || l2_sq <= 1.0e-20 {
                    continue;
                }
                let inv_l1 = 1.0 / l1_sq.sqrt();
                let inv_l2 = 1.0 / l2_sq.sqrt();
                let ux = n1x * inv_l1;
                let uy = n1y * inv_l1;
                let uz = n1z * inv_l1;
                let wx = n2x * inv_l2;
                let wy = n2y * inv_l2;
                let wz = n2z * inv_l2;

                let cos_t = (ux * wx + uy * wy + uz * wz).clamp(-1.0, 1.0);
                let sin_t = (uy * wz - uz * wy) * ehx
                    + (uz * wx - ux * wz) * ehy
                    + (ux * wy - uy * wx) * ehz;
                let ds = sin_t * h.rest_cos - cos_t * h.rest_sin;
                let dc = cos_t * h.rest_cos + sin_t * h.rest_sin;
                let c = if dc > 0.85 {
                    ds * (1.0 + ds * ds * (1.0 / 6.0))
                } else {
                    fast_atan2(ds, dc)
                };
                if c.abs() < 1.0e-5 {
                    continue;
                }

                let inv_la = -e_len * inv_l1;
                let inv_lb = -e_len * inv_l2;
                let g2x = ux * inv_la;
                let g2y = uy * inv_la;
                let g2z = uz * inv_la;
                let g3x = wx * inv_lb;
                let g3y = wy * inv_lb;
                let g3z = wz * inv_lb;

                let s2 = (ax * ehx + ay * ehy + az * ehz) * inv_e;
                let s3 = (bx * ehx + by * ehy + bz * ehz) * inv_e;
                let om2 = 1.0 - s2;
                let om3 = 1.0 - s3;
                let g1x = -s2 * g2x - s3 * g3x;
                let g1y = -s2 * g2y - s3 * g3y;
                let g1z = -s2 * g2z - s3 * g3z;
                let g0x = -om2 * g2x - om3 * g3x;
                let g0y = -om2 * g2y - om3 * g3y;
                let g0z = -om2 * g2z - om3 * g3z;

                let g0_sq = g0x * g0x + g0y * g0y + g0z * g0z;
                let g1_sq = g1x * g1x + g1y * g1y + g1z * g1z;
                let g2_sq = g2x * g2x + g2y * g2y + g2z * g2z;
                let g3_sq = g3x * g3x + g3y * g3y + g3z * g3z;
                let sum_wg2 = w0 * g0_sq + w1 * g1_sq + w2 * g2_sq + w3 * g3_sq;
                if sum_wg2 <= 1.0e-12 {
                    continue;
                }

                let q0 = prev_p[i0];
                let q1 = prev_p[i1];
                let q2 = prev_p[i2];
                let q3 = prev_p[i3];
                let c_dot = damp_gamma
                    * (g0x * (p0[0] - q0[0])
                        + g0y * (p0[1] - q0[1])
                        + g0z * (p0[2] - q0[2])
                        + g1x * (p1[0] - q1[0])
                        + g1y * (p1[1] - q1[1])
                        + g1z * (p1[2] - q1[2])
                        + g2x * (p2[0] - q2[0])
                        + g2y * (p2[1] - q2[1])
                        + g2z * (p2[2] - q2[2])
                        + g3x * (p3[0] - q3[0])
                        + g3y * (p3[1] - q3[1])
                        + g3z * (p3[2] - q3[2]));

                let alpha = alpha_scale * h.edge_len;
                let mut dl = (-c - alpha * *lambda - c_dot) / (one_plus_g * sum_wg2 + alpha);

                // Squared step clamp check (0 sqrts in common unclamped path!).
                let max_wg2 = (w0 * w0 * g0_sq)
                    .max(w1 * w1 * g1_sq)
                    .max(w2 * w2 * g2_sq)
                    .max(w3 * w3 * g3_sq);
                let min_l_sq = l1_sq.min(l2_sq) * (inv_e * inv_e);
                let rhs = 0.0625 * min_l_sq;
                if dl * dl * max_wg2 > rhs && max_wg2 > 1.0e-18 {
                    let lim = (rhs / max_wg2).sqrt();
                    dl = dl.clamp(-lim, lim);
                }

                *lambda += dl;
                let s0 = dl * w0;
                let s1 = dl * w1;
                let s2w = dl * w2;
                let s3w = dl * w3;
                pos_w[i0][0] = p0[0] + g0x * s0;
                pos_w[i0][1] = p0[1] + g0y * s0;
                pos_w[i0][2] = p0[2] + g0z * s0;
                pos_w[i1][0] = p1[0] + g1x * s1;
                pos_w[i1][1] = p1[1] + g1y * s1;
                pos_w[i1][2] = p1[2] + g1z * s1;
                pos_w[i2][0] = p2[0] + g2x * s2w;
                pos_w[i2][1] = p2[1] + g2y * s2w;
                pos_w[i2][2] = p2[2] + g2z * s2w;
                pos_w[i3][0] = p3[0] + g3x * s3w;
                pos_w[i3][1] = p3[1] + g3y * s3w;
                pos_w[i3][2] = p3[2] + g3z * s3w;
            }
        }
    }

    #[inline]
    fn compute_centroid(&self) -> Vec3 {
        let n = self.mesh.vertex_count;
        if n == 0 {
            return Vec3::ZERO;
        }
        let mut cx = 0.0_f32;
        let mut cy = 0.0_f32;
        let mut cz = 0.0_f32;
        for p in &self.pos_w {
            cx += p[0];
            cy += p[1];
            cz += p[2];
        }
        let inv_n = 1.0 / n as f32;
        vec3(cx * inv_n, cy * inv_n, cz * inv_n)
    }

    fn compute_signed_volume(&self) -> f32 {
        if self.mesh.vertex_count == 0 || self.mesh.triangles.is_empty() {
            return 0.0;
        }
        let c = self.compute_centroid();
        let mut vol = 0.0_f32;
        for &[i0, i1, i2] in &self.mesh.triangles {
            let p0 = self.pos_w[i0 as usize];
            let p1 = self.pos_w[i1 as usize];
            let p2 = self.pos_w[i2 as usize];
            let ax = p0[0] - c.x;
            let ay = p0[1] - c.y;
            let az = p0[2] - c.z;
            let bx = p1[0] - p0[0];
            let by = p1[1] - p0[1];
            let bz = p1[2] - p0[2];
            let ex = p2[0] - p0[0];
            let ey = p2[1] - p0[1];
            let ez = p2[2] - p0[2];
            let nx = by * ez - bz * ey;
            let ny = bz * ex - bx * ez;
            let nz = bx * ey - by * ex;
            vol += ax * nx + ay * ny + az * nz;
        }
        vol * (1.0 / 6.0) * self.mesh.volume_sign
    }

    /// `Wiggy Squeeze`: measures per-face area compression `A_now / A_rest` and
    /// redistributes compressed area smoothly outward along local normals.
    fn apply_squeeze_bulge(&mut self) {
        let n = self.mesh.vertex_count;
        if n == 0 || self.mesh.triangles.is_empty() {
            return;
        }
        self.sqz.fill([0.0; 3]);
        let strength = self.config.squeeze_strength;
        let v_sign = self.mesh.volume_sign;

        for (ti, &[i0, i1, i2]) in self.mesh.triangles.iter().enumerate() {
            let a_rest = self.mesh.tri_rest_area[ti];
            if a_rest <= 1.0e-12 {
                continue;
            }
            let p0 = self.pos_w[i0 as usize];
            let p1 = self.pos_w[i1 as usize];
            let p2 = self.pos_w[i2 as usize];
            let bx = p1[0] - p0[0];
            let by = p1[1] - p0[1];
            let bz = p1[2] - p0[2];
            let ex = p2[0] - p0[0];
            let ey = p2[1] - p0[1];
            let ez = p2[2] - p0[2];
            let nx = (by * ez - bz * ey) * v_sign;
            let ny = (bz * ex - bx * ez) * v_sign;
            let nz = (bx * ey - by * ex) * v_sign;
            let area2 = (nx * nx + ny * ny + nz * nz).sqrt();
            let ratio = ((0.5 * area2) / a_rest).clamp(0.2, 4.0);
            if ratio < 1.0 && area2 > 1.0e-10 {
                let mag = (1.0 - ratio).min(0.65) * strength * a_rest.sqrt() * 0.045 / area2;
                let ox = nx * mag;
                let oy = ny * mag;
                let oz = nz * mag;
                for idx in [i0 as usize, i1 as usize, i2 as usize] {
                    self.sqz[idx][0] += ox;
                    self.sqz[idx][1] += oy;
                    self.sqz[idx][2] += oz;
                }
            }
        }

        let max_bulge = self.config.max_distance_m * 0.15;
        let max_bulge_sq = max_bulge * max_bulge;
        for (pw, s) in self.pos_w.iter_mut().zip(&self.sqz) {
            if pw[3] == 0.0 {
                continue;
            }
            let sq = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
            if sq > 0.0 {
                let scale = if sq > max_bulge_sq {
                    max_bulge / sq.sqrt()
                } else {
                    1.0
                };
                pw[0] += s[0] * scale;
                pw[1] += s[1] * scale;
                pw[2] += s[2] * scale;
            }
        }
    }

    #[inline]
    fn solve_volume_pressure(
        &mut self,
        centroid: Vec3,
        vol_alpha: f32,
        vol_lambda: &mut f32,
        update_inflation: bool,
    ) -> f32 {
        let v0 = self.mesh.rest_volume;
        if self.mesh.vertex_count == 0 || v0 <= MIN_ABS_VOL || !vol_alpha.is_finite() {
            return v0;
        }
        self.vol_g.fill([0.0; 3]);
        let v_sign = self.mesh.volume_sign * (1.0 / 6.0);
        let mut vol_acc = 0.0_f32;
        let cx = centroid.x;
        let cy = centroid.y;
        let cz = centroid.z;

        for &[i0, i1, i2] in &self.mesh.triangles {
            let i0 = i0 as usize;
            let i1 = i1 as usize;
            let i2 = i2 as usize;
            let p0 = self.pos_w[i0];
            let p1 = self.pos_w[i1];
            let p2 = self.pos_w[i2];
            let bx = p1[0] - p0[0];
            let by = p1[1] - p0[1];
            let bz = p1[2] - p0[2];
            let ex = p2[0] - p0[0];
            let ey = p2[1] - p0[1];
            let ez = p2[2] - p0[2];
            let gx = (by * ez - bz * ey) * v_sign;
            let gy = (bz * ex - bx * ez) * v_sign;
            let gz = (bx * ey - by * ex) * v_sign;
            vol_acc += (p0[0] - cx) * gx + (p0[1] - cy) * gy + (p0[2] - cz) * gz;
            self.vol_g[i0][0] += gx;
            self.vol_g[i0][1] += gy;
            self.vol_g[i0][2] += gz;
            self.vol_g[i1][0] += gx;
            self.vol_g[i1][1] += gy;
            self.vol_g[i1][2] += gz;
            self.vol_g[i2][0] += gx;
            self.vol_g[i2][1] += gy;
            self.vol_g[i2][2] += gz;
        }

        // Open-ended hydrostatic pressure ratio `r` + persistent `inflation` accumulator.
        let r = (v0 / vol_acc.abs().max(MIN_ABS_VOL)).max(MIN_PRESSURE_RATIO);
        if update_inflation {
            let deficit = ((v0 - vol_acc) / v0).max(0.0);
            self.inflation =
                (self.inflation * INFLATION_LEAK_PER_SUBSTEP + deficit * 0.04).clamp(0.0, 1.5);
        }

        let mut sum_wg2 = 0.0_f32;
        for (pw, g) in self.pos_w.iter().zip(&self.vol_g) {
            let w = pw[3];
            if w > 0.0 {
                sum_wg2 += w * (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
            }
        }
        if sum_wg2 <= 1.0e-18 {
            return vol_acc;
        }
        let boost = (r.min(4.0) - 1.0).max(0.0) * 0.002 * self.inflation;
        let c = (vol_acc - v0) - v0 * boost;
        let dl = (-c - vol_alpha * *vol_lambda) / (sum_wg2 + vol_alpha);
        *vol_lambda += dl;
        for (pw, g) in self.pos_w.iter_mut().zip(&self.vol_g) {
            let sw = dl * pw[3];
            if sw != 0.0 {
                pw[0] += g[0] * sw;
                pw[1] += g[1] * sw;
                pw[2] += g[2] * sw;
            }
        }
        vol_acc + dl * sum_wg2
    }

    /// Insertion-sorts `sap_order` by `pos_w[i][0]` (O(N) for coherent motion, 0 alloc).
    fn sort_sap(&mut self) {
        let n = self.sap_order.len();
        for k in 1..n {
            let idx = self.sap_order[k];
            let key_x = self.pos_w[idx as usize][0];
            let mut j = k;
            while j > 0 {
                let prev = self.sap_order[j - 1];
                if self.pos_w[prev as usize][0] <= key_x {
                    break;
                }
                self.sap_order[j] = prev;
                j -= 1;
            }
            self.sap_order[j] = idx;
        }
        for (k, &idx) in self.sap_order.iter().enumerate() {
            self.sap_x[k] = self.pos_w[idx as usize][0];
        }
    }

    /// Temporally coherent 1D Sweep-and-Prune self-collision broadphase (0 alloc).
    fn detect_self_contacts_sap(&mut self) {
        self.contacts.clear();
        let n = self.mesh.vertex_count;
        if n < 4 {
            return;
        }
        self.sort_sap();
        let max_contacts = self.contacts.capacity();
        let min_dist = self.mesh.contact_radius * 2.0;
        let min_dist_sq = min_dist * min_dist;
        let rest_in = &self.mesh.sb_rest_in;

        for a_k in 0..n {
            if self.contacts.len() >= max_contacts {
                break;
            }
            let ia = self.sap_order[a_k] as usize;
            if rest_in[ia] {
                continue;
            }
            let pa = self.pos_w[ia];
            let x_limit = pa[0] + min_dist;
            for b_k in (a_k + 1)..n {
                if self.sap_x[b_k] > x_limit {
                    break;
                }
                let ib = self.sap_order[b_k] as usize;
                if rest_in[ib] {
                    continue;
                }
                let pb = self.pos_w[ib];
                if pa[3] == 0.0 && pb[3] == 0.0 {
                    continue;
                }
                let ry = pb[1] - pa[1];
                if ry.abs() >= min_dist {
                    continue;
                }
                let rz = pb[2] - pa[2];
                if rz.abs() >= min_dist {
                    continue;
                }
                let rx = pb[0] - pa[0];
                let d_sq = rx * rx + ry * ry + rz * rz;
                if d_sq >= min_dist_sq || d_sq <= 1.0e-14 {
                    continue;
                }
                let (lo, hi) = if ia < ib {
                    (ia as u32, ib as u32)
                } else {
                    (ib as u32, ia as u32)
                };
                if self.mesh.are_adjacent(lo, hi) || self.mesh.is_rest_overlap_pair(lo, hi) {
                    continue;
                }
                let inv_d = 1.0 / d_sq.sqrt();
                let nx = rx * inv_d;
                let ny = ry * inv_d;
                let nz = rz * inv_d;
                let va = self.vel[ia];
                let vb = self.vel[ib];
                let v_n_in = (vb[0] - va[0]) * nx + (vb[1] - va[1]) * ny + (vb[2] - va[2]) * nz;
                self.contacts.push(SelfContact {
                    a: ia as u32,
                    b: ib as u32,
                    nx,
                    ny,
                    nz,
                    v_n_in,
                });
                if self.contacts.len() >= max_contacts {
                    break;
                }
            }
        }
    }

    fn solve_self_contact_positions(&mut self) {
        let min_dist = self.mesh.contact_radius * 2.0;
        let min_dist_sq = min_dist * min_dist;
        for c in &mut self.contacts {
            let ia = c.a as usize;
            let ib = c.b as usize;
            let pa = self.pos_w[ia];
            let pb = self.pos_w[ib];
            let wa = pa[3];
            let wb = pb[3];
            let w_sum = wa + wb;
            if w_sum == 0.0 {
                continue;
            }
            let rx = pb[0] - pa[0];
            let ry = pb[1] - pa[1];
            let rz = pb[2] - pa[2];
            let d_sq = rx * rx + ry * ry + rz * rz;
            if d_sq >= min_dist_sq || d_sq <= 1.0e-14 {
                continue;
            }
            let dist = d_sq.sqrt();
            let inv_d = 1.0 / dist;
            let nx = rx * inv_d;
            let ny = ry * inv_d;
            let nz = rz * inv_d;
            let inv_w = (min_dist - dist) / w_sum;
            self.pos_w[ia][0] = pa[0] - nx * wa * inv_w;
            self.pos_w[ia][1] = pa[1] - ny * wa * inv_w;
            self.pos_w[ia][2] = pa[2] - nz * wa * inv_w;
            self.pos_w[ib][0] = pb[0] + nx * wb * inv_w;
            self.pos_w[ib][1] = pb[1] + ny * wb * inv_w;
            self.pos_w[ib][2] = pb[2] + nz * wb * inv_w;
            c.nx = nx;
            c.ny = ny;
            c.nz = nz;
        }
    }

    /// Energy-free depenetration (`v_n_out = min(max(v_n, 0), max(v_n_in, 0))`)
    /// plus exponential tangential friction (`exp(-friction * h * 60)`).
    fn solve_self_contact_velocities(&mut self, friction_damp: f32) {
        let mut emit_wave = false;
        let mut hit_center = Vec3::ZERO;
        let mut hit_normal = Vec3::Y;
        let mut hit_speed = 0.0_f32;

        for c in &self.contacts {
            let ia = c.a as usize;
            let ib = c.b as usize;
            let wa = self.pos_w[ia][3];
            let wb = self.pos_w[ib][3];
            let w_sum = wa + wb;
            if w_sum == 0.0 {
                continue;
            }
            let va = self.vel[ia];
            let vb = self.vel[ib];
            let vrx = vb[0] - va[0];
            let vry = vb[1] - va[1];
            let vrz = vb[2] - va[2];
            let v_n = vrx * c.nx + vry * c.ny + vrz * c.nz;
            let v_n_out = v_n.max(0.0).min(c.v_n_in.max(0.0));
            let dvn = v_n_out - v_n;
            let f_m1 = friction_damp - 1.0;
            let dvx = c.nx * dvn + (vrx - c.nx * v_n) * f_m1;
            let dvy = c.ny * dvn + (vry - c.ny * v_n) * f_m1;
            let dvz = c.nz * dvn + (vrz - c.nz * v_n) * f_m1;
            let sa = wa / w_sum;
            let sb = wb / w_sum;
            self.vel[ia][0] = va[0] - dvx * sa;
            self.vel[ia][1] = va[1] - dvy * sa;
            self.vel[ia][2] = va[2] - dvz * sa;
            self.vel[ib][0] = vb[0] + dvx * sb;
            self.vel[ib][1] = vb[1] + dvy * sb;
            self.vel[ib][2] = vb[2] + dvz * sb;

            let closing = -c.v_n_in;
            if closing > PRESS_SPEED_DEADZONE_MPS && closing > hit_speed {
                hit_speed = closing;
                emit_wave = true;
                let pa = self.pos_w[ia];
                let pb = self.pos_w[ib];
                hit_center = vec3(
                    0.5 * (pa[0] + pb[0]),
                    0.5 * (pa[1] + pb[1]),
                    0.5 * (pa[2] + pb[2]),
                );
                hit_normal = vec3(c.nx, c.ny, c.nz);
            }
        }

        if emit_wave && self.config.ripple_amp > 1.0e-4 {
            let amp = ((hit_speed - PRESS_SPEED_DEADZONE_MPS) * 0.002 * self.config.ripple_amp)
                .clamp(0.0, 0.006);
            if amp > 1.0e-5 {
                let rad = (self.mesh.avg_edge_len * 4.0).clamp(0.008, 0.06);
                self.trigger_ripple(hit_center, amp, rad);
                self.trigger_dent(hit_center, hit_normal, amp * 1.4, rad * 1.2);
            }
        }
    }

    fn solve_external_colliders(
        &mut self,
        colliders: &[SoftCollider],
        h: f32,
        friction_damp: f32,
        bounce: f32,
    ) {
        let pad = self.mesh.contact_radius * 0.5;
        let inv_h = 1.0 / h;
        let mut emit_speed = 0.0_f32;
        let mut emit_center = Vec3::ZERO;
        let mut emit_normal = Vec3::Y;

        for col in colliders {
            match *col {
                SoftCollider::Sphere { center, radius } => {
                    if !center.is_finite() || !radius.is_finite() || radius <= 0.0 {
                        continue;
                    }
                    let r = radius + pad;
                    let r_sq = r * r;
                    for i in 0..self.mesh.vertex_count {
                        let pw = self.pos_w[i];
                        if pw[3] == 0.0 {
                            continue;
                        }
                        let dx = pw[0] - center.x;
                        let dy = pw[1] - center.y;
                        let dz = pw[2] - center.z;
                        let d_sq = dx * dx + dy * dy + dz * dz;
                        if d_sq < r_sq {
                            let (nx, ny, nz, pen) = if d_sq > 1.0e-14 {
                                let d = d_sq.sqrt();
                                (dx / d, dy / d, dz / d, r - d)
                            } else {
                                (0.0, 1.0, 0.0, r)
                            };
                            let pp = self.prev_p[i];
                            let v_n_in = ((pw[0] - pp[0]) * nx
                                + (pw[1] - pp[1]) * ny
                                + (pw[2] - pp[2]) * nz)
                                * inv_h;
                            let npx = pw[0] + nx * pen;
                            let npy = pw[1] + ny * pen;
                            let npz = pw[2] + nz * pen;
                            self.pos_w[i] = [npx, npy, npz, pw[3]];
                            let vv = self.vel[i];
                            let v_dot = vv[0] * nx + vv[1] * ny + vv[2] * nz;
                            let vn_out = if v_n_in < 0.0 {
                                (-v_n_in) * bounce * 0.25
                            } else {
                                0.0
                            };
                            self.vel[i] = [
                                nx * vn_out + (vv[0] - nx * v_dot) * friction_damp,
                                ny * vn_out + (vv[1] - ny * v_dot) * friction_damp,
                                nz * vn_out + (vv[2] - nz * v_dot) * friction_damp,
                                0.0,
                            ];
                            if -v_n_in > PRESS_SPEED_DEADZONE_MPS && -v_n_in > emit_speed {
                                emit_speed = -v_n_in;
                                emit_center = vec3(npx, npy, npz);
                                emit_normal = vec3(-nx, -ny, -nz);
                            }
                        }
                    }
                }
                SoftCollider::Capsule { a, b, radius } => {
                    if !a.is_finite() || !b.is_finite() || !radius.is_finite() || radius <= 0.0 {
                        continue;
                    }
                    let ab = b - a;
                    let ab_sq = ab.length_squared();
                    let r = radius + pad;
                    let r_sq = r * r;
                    for i in 0..self.mesh.vertex_count {
                        let pw = self.pos_w[i];
                        if pw[3] == 0.0 {
                            continue;
                        }
                        let p = vec3(pw[0], pw[1], pw[2]);
                        let t = if ab_sq > 1.0e-12 {
                            (p - a).dot(ab) / ab_sq
                        } else {
                            0.0
                        }
                        .clamp(0.0, 1.0);
                        let q = a + ab * t;
                        let dx = p.x - q.x;
                        let dy = p.y - q.y;
                        let dz = p.z - q.z;
                        let d_sq = dx * dx + dy * dy + dz * dz;
                        if d_sq < r_sq {
                            let (nx, ny, nz, pen) = if d_sq > 1.0e-14 {
                                let d = d_sq.sqrt();
                                (dx / d, dy / d, dz / d, r - d)
                            } else {
                                (0.0, 1.0, 0.0, r)
                            };
                            let pp = self.prev_p[i];
                            let v_n_in = ((pw[0] - pp[0]) * nx
                                + (pw[1] - pp[1]) * ny
                                + (pw[2] - pp[2]) * nz)
                                * inv_h;
                            let npx = pw[0] + nx * pen;
                            let npy = pw[1] + ny * pen;
                            let npz = pw[2] + nz * pen;
                            self.pos_w[i] = [npx, npy, npz, pw[3]];
                            let vv = self.vel[i];
                            let v_dot = vv[0] * nx + vv[1] * ny + vv[2] * nz;
                            let vn_out = if v_n_in < 0.0 {
                                (-v_n_in) * bounce * 0.25
                            } else {
                                0.0
                            };
                            self.vel[i] = [
                                nx * vn_out + (vv[0] - nx * v_dot) * friction_damp,
                                ny * vn_out + (vv[1] - ny * v_dot) * friction_damp,
                                nz * vn_out + (vv[2] - nz * v_dot) * friction_damp,
                                0.0,
                            ];
                            if -v_n_in > PRESS_SPEED_DEADZONE_MPS && -v_n_in > emit_speed {
                                emit_speed = -v_n_in;
                                emit_center = vec3(npx, npy, npz);
                                emit_normal = vec3(-nx, -ny, -nz);
                            }
                        }
                    }
                }
            }
        }

        if emit_speed > PRESS_SPEED_DEADZONE_MPS && self.config.ripple_amp > 1.0e-4 {
            let amp = ((emit_speed - PRESS_SPEED_DEADZONE_MPS) * 0.002 * self.config.ripple_amp)
                .clamp(0.0, 0.005);
            if amp > 1.0e-5 {
                let rad = (self.mesh.avg_edge_len * 4.0).clamp(0.008, 0.06);
                self.trigger_ripple(emit_center, amp, rad);
                self.trigger_dent(emit_center, emit_normal, amp * 1.4, rad * 1.2);
            }
        }
    }

    fn advance_waves_and_dents(&mut self, dt: f32) {
        for slot in &mut self.ripples {
            if slot.active {
                slot.age_s += dt;
                if slot.amp.abs() * (-slot.decay * slot.age_s * 3.0).exp() < 1.0e-6 {
                    *slot = RippleSlot::default();
                }
            }
        }
        let inv_relax = 1.0 / self.config.relax_time_s.max(0.05);
        for slot in &mut self.dents {
            if slot.active {
                slot.age_s += dt;
                if slot.depth * (-slot.age_s * inv_relax).exp() < 1.0e-6 {
                    *slot = DentSlot::default();
                }
            }
        }
    }

    /// CFL-safe explicit membrane wave (`Wiggy Return Wave`).
    fn step_membrane_wave(&mut self, h: f32) {
        let n = self.mesh.vertex_count;
        let c_wave = (14.0 * h).min(0.45);
        let c2_inv_h = (c_wave * c_wave) / h.max(1.0e-4);
        let damp = (-self.config.wave_decay * h * 4.5).exp().clamp(0.0, 1.0);
        let max_u = self.config.max_distance_m * 0.08 * self.config.ripple_amp;

        let mut max_w = 0.0_f32;
        for i in 0..n {
            if self.pos_w[i][3] == 0.0 {
                self.wave_next[i] = 0.0;
                self.wave_v[i] = 0.0;
                continue;
            }
            let start = self.mesh.adj_offsets[i];
            let end = self.mesh.adj_offsets[i + 1];
            let deg = end - start;
            if deg == 0 {
                self.wave_next[i] = 0.0;
                continue;
            }
            let mut sum = 0.0_f32;
            for &nbr in &self.mesh.adj_neighbors[start..end] {
                sum += self.wave_u[nbr as usize];
            }
            let lap = sum / deg as f32 - self.wave_u[i];
            let v_new = (self.wave_v[i] + c2_inv_h * lap - self.wave_u[i] * 8.0 * h) * damp;
            let vc = v_new.clamp(-2.0, 2.0);
            let un = (self.wave_u[i] + vc * h).clamp(-max_u, max_u);
            self.wave_v[i] = vc;
            self.wave_next[i] = un;
            max_w = max_w.max(un.abs()).max(vc.abs() * h);
        }
        core::mem::swap(&mut self.wave_u, &mut self.wave_next);
        if max_w < 1.0e-6 {
            self.has_membrane_wave = false;
        }
    }

    fn enforce_max_distance_leash(
        &mut self,
        targets: &[Vec3],
        frac: f32,
        max_dist: f32,
        bounce: f32,
        max_reach_sq: f32,
    ) {
        let max_dist_sq = max_dist * max_dist;
        for i in 0..self.mesh.vertex_count {
            let pw = self.pos_w[i];
            if pw[3] == 0.0 {
                continue;
            }
            let t_raw = targets[i];
            let r = self.mesh.rest_pos[i];
            let (t_end_x, t_end_y, t_end_z) = if t_raw.is_finite() {
                (t_raw.x, t_raw.y, t_raw.z)
            } else {
                (r[0], r[1], r[2])
            };
            let pt = self.prev_t[i];
            let tx = pt[0] + (t_end_x - pt[0]) * frac;
            let ty = pt[1] + (t_end_y - pt[1]) * frac;
            let tz = pt[2] + (t_end_z - pt[2]) * frac;

            let dx = pw[0] - tx;
            let dy = pw[1] - ty;
            let dz = pw[2] - tz;
            let d_sq = dx * dx + dy * dy + dz * dz;
            if !(d_sq.is_finite() && d_sq < max_reach_sq) {
                self.pos_w[i] = [tx, ty, tz, pw[3]];
                self.prev_p[i] = [tx, ty, tz, pw[3]];
                self.vel[i] = [0.0; 4];
                self.last_reset_count += 1;
            } else if d_sq > max_dist_sq {
                let inv_d = 1.0 / d_sq.sqrt();
                let nx = dx * inv_d;
                let ny = dy * inv_d;
                let nz = dz * inv_d;
                self.pos_w[i] = [tx + nx * max_dist, ty + ny * max_dist, tz + nz * max_dist, pw[3]];
                let vv = self.vel[i];
                let v_out = vv[0] * nx + vv[1] * ny + vv[2] * nz;
                if v_out > 0.0 {
                    let refl = (1.0 + bounce * 0.5) * v_out;
                    self.vel[i] = [vv[0] - nx * refl, vv[1] - ny * refl, vv[2] - nz * refl, 0.0];
                }
            }
        }
    }

    /// Delta-only `Wiggy Corrective Smooth`: `delta = x - target`,
    /// `delta += (avg(delta) - delta) * amount`, preserving sharp rest anatomy.
    fn apply_corrective_smooth(&mut self, targets: &[Vec3]) {
        let n = self.mesh.vertex_count;
        let passes = self.config.smoothing_passes;
        let amount = 0.35_f32;
        for i in 0..n {
            let t_raw = targets[i];
            let r = self.mesh.rest_pos[i];
            let (tx, ty, tz) = if t_raw.is_finite() {
                (t_raw.x, t_raw.y, t_raw.z)
            } else {
                (r[0], r[1], r[2])
            };
            let pw = self.pos_w[i];
            self.delta_a[i] = [pw[0] - tx, pw[1] - ty, pw[2] - tz];
        }
        for _ in 0..passes {
            for i in 0..n {
                let cur = self.delta_a[i];
                if self.pos_w[i][3] == 0.0 {
                    self.delta_b[i] = cur;
                    continue;
                }
                let start = self.mesh.adj_offsets[i];
                let end = self.mesh.adj_offsets[i + 1];
                let deg = end - start;
                if deg == 0 {
                    self.delta_b[i] = cur;
                    continue;
                }
                let mut sx = 0.0_f32;
                let mut sy = 0.0_f32;
                let mut sz = 0.0_f32;
                for &nbr in &self.mesh.adj_neighbors[start..end] {
                    let dn = self.delta_a[nbr as usize];
                    sx += dn[0];
                    sy += dn[1];
                    sz += dn[2];
                }
                let inv_deg = 1.0 / deg as f32;
                self.delta_b[i] = [
                    cur[0] + (sx * inv_deg - cur[0]) * amount,
                    cur[1] + (sy * inv_deg - cur[1]) * amount,
                    cur[2] + (sz * inv_deg - cur[2]) * amount,
                ];
            }
            core::mem::swap(&mut self.delta_a, &mut self.delta_b);
        }
        for i in 0..n {
            if self.pos_w[i][3] == 0.0 {
                continue;
            }
            let t_raw = targets[i];
            let r = self.mesh.rest_pos[i];
            let (tx, ty, tz) = if t_raw.is_finite() {
                (t_raw.x, t_raw.y, t_raw.z)
            } else {
                (r[0], r[1], r[2])
            };
            let da = self.delta_a[i];
            self.pos_w[i][0] = tx + da[0];
            self.pos_w[i][1] = ty + da[1];
            self.pos_w[i][2] = tz + da[2];
        }
    }

    fn recompute_normals(&mut self) {
        self.norm.fill([0.0; 3]);
        let v_sign = self.mesh.volume_sign;
        for &[i0, i1, i2] in &self.mesh.triangles {
            let p0 = self.pos_w[i0 as usize];
            let p1 = self.pos_w[i1 as usize];
            let p2 = self.pos_w[i2 as usize];
            let bx = p1[0] - p0[0];
            let by = p1[1] - p0[1];
            let bz = p1[2] - p0[2];
            let ex = p2[0] - p0[0];
            let ey = p2[1] - p0[1];
            let ez = p2[2] - p0[2];
            let nx = (by * ez - bz * ey) * v_sign;
            let ny = (bz * ex - bx * ez) * v_sign;
            let nz = (bx * ey - by * ex) * v_sign;
            for idx in [i0 as usize, i1 as usize, i2 as usize] {
                self.norm[idx][0] += nx;
                self.norm[idx][1] += ny;
                self.norm[idx][2] += nz;
            }
        }
        for (nm, rn) in self.norm.iter_mut().zip(&self.mesh.rest_norm) {
            let len_sq = nm[0] * nm[0] + nm[1] * nm[1] + nm[2] * nm[2];
            if len_sq > 1.0e-14 {
                let inv = 1.0 / len_sq.sqrt();
                *nm = [nm[0] * inv, nm[1] * inv, nm[2] * inv];
            } else {
                *nm = [rn[0], rn[1], rn[2]];
            }
        }
    }

    fn write_outputs(&mut self, out_positions: &mut [Vec3], include_surface_waves: bool) {
        let has_ripple = self.ripples.iter().any(|s| s.active);
        let has_dent = self.dents.iter().any(|s| s.active);
        let has_wave_u =
            include_surface_waves && self.has_membrane_wave && self.config.ripple_amp > 1.0e-5;
        let apply_surf = include_surface_waves && (has_ripple || has_dent || has_wave_u);

        if !apply_surf {
            for (dst, src) in out_positions.iter_mut().zip(&self.pos_w) {
                *dst = vec3(src[0], src[1], src[2]);
            }
            return;
        }
        if has_ripple || has_wave_u {
            self.recompute_normals();
        }
        let inv_relax = 1.0 / self.config.relax_time_s.max(0.05);

        for i in 0..self.mesh.vertex_count {
            let pw = self.pos_w[i];
            let mut ox = pw[0];
            let mut oy = pw[1];
            let mut oz = pw[2];
            if pw[3] > 0.0 {
                let mut normal_disp = if has_wave_u { self.wave_u[i] } else { 0.0 };
                if has_ripple {
                    for slot in &self.ripples {
                        if !slot.active {
                            continue;
                        }
                        let dx = ox - slot.center.x;
                        let dy = oy - slot.center.y;
                        let dz = oz - slot.center.z;
                        let r2 = slot.radius * slot.radius;
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if d2 < r2 * 9.0 {
                            normal_disp += slot.wave_value() * (-d2 / r2).exp();
                        }
                    }
                }
                let nm = self.norm[i];
                ox += nm[0] * normal_disp;
                oy += nm[1] * normal_disp;
                oz += nm[2] * normal_disp;

                if has_dent {
                    for slot in &self.dents {
                        if !slot.active {
                            continue;
                        }
                        let dx = ox - slot.center.x;
                        let dy = oy - slot.center.y;
                        let dz = oz - slot.center.z;
                        let r2 = slot.radius * slot.radius;
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if d2 < r2 * 9.0 {
                            let d_val = slot.depth
                                * (-slot.age_s * inv_relax).exp()
                                * (-d2 / r2).exp();
                            ox += slot.normal.x * d_val;
                            oy += slot.normal.y * d_val;
                            oz += slot.normal.z * d_val;
                        }
                    }
                }
            }
            out_positions[i] = vec3(ox, oy, oz);
        }
    }

    fn recompute_aabb(&mut self) {
        if self.mesh.vertex_count == 0 {
            self.aabb_min = Vec3::ZERO;
            self.aabb_max = Vec3::ZERO;
            return;
        }
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut min_z = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        for pw in &self.pos_w {
            min_x = min_x.min(pw[0]);
            min_y = min_y.min(pw[1]);
            min_z = min_z.min(pw[2]);
            max_x = max_x.max(pw[0]);
            max_y = max_y.max(pw[1]);
            max_z = max_z.max(pw[2]);
        }
        self.aabb_min = vec3(min_x, min_y, min_z);
        self.aabb_max = vec3(max_x, max_y, max_z);
    }

    #[inline]
    fn build_telemetry_cached(&self, idle_bypassed: bool) -> AnatomyTelemetry {
        let v0 = self.mesh.rest_volume;
        let volume_error_pct = if v0 > MIN_ABS_VOL {
            ((self.current_volume - v0).abs() / v0) * 100.0
        } else {
            0.0
        };
        AnatomyTelemetry {
            volume_error_pct,
            xpbd_idle_bypassed: idle_bypassed,
            xpbd_max_disp_mm: self.cached_max_disp_mm,
            bone_restore_strength: self.config.bone_restore_strength,
            ..AnatomyTelemetry::default()
        }
    }
}

/// Optional soft-body proxy shape attached to bodies inside [`ReciprocalSoftBodyWorld`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SoftBodyProxy {
    None,
    Sphere { radius: f32 },
    Capsule { half_axis: Vec3, radius: f32 },
}

/// Multi-body soft-tissue world stepping 2+ [`WiggyXpbdSolver`] bodies together
/// at `max(substeps), max(solver_passes)` with zero-allocation reciprocal
/// soft-body-to-soft-body contact impulses.
#[derive(Clone, Debug, Default)]
pub struct ReciprocalSoftBodyWorld {
    bodies: Vec<WiggyXpbdSolver>,
    proxies: Vec<SoftBodyProxy>,
    last_reciprocal_contacts: u32,
}

impl ReciprocalSoftBodyWorld {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a soft body (with optional capsule/sphere proxy) into the world.
    /// Returns its body handle index.
    pub fn add_body(&mut self, solver: WiggyXpbdSolver, proxy: SoftBodyProxy) -> usize {
        let idx = self.bodies.len();
        self.bodies.push(solver);
        self.proxies.push(proxy);
        idx
    }

    #[inline]
    #[must_use]
    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    #[inline]
    #[must_use]
    pub fn body(&self, idx: usize) -> &WiggyXpbdSolver {
        &self.bodies[idx]
    }

    #[inline]
    #[must_use]
    pub fn body_mut(&mut self, idx: usize) -> &mut WiggyXpbdSolver {
        &mut self.bodies[idx]
    }

    #[inline]
    #[must_use]
    pub fn last_reciprocal_contacts(&self) -> u32 {
        self.last_reciprocal_contacts
    }

    /// Steps every registered body at `max(substeps)` / `max(solver_passes)`
    /// and resolves reciprocal vertex-to-vertex and proxy contacts with **0 heap allocations**.
    pub fn step_into(
        &mut self,
        inputs: &[WiggyStepInput<'_>],
        out_positions: &mut [&mut [Vec3]],
        out_telemetry: &mut [AnatomyTelemetry],
    ) {
        let count = self.bodies.len();
        if count == 0 || inputs.len() < count || out_positions.len() < count {
            return;
        }
        let mut max_substeps = 1_u32;
        let mut max_passes = 2_u32;
        for b in &self.bodies {
            max_substeps = max_substeps.max(b.config.substeps);
            max_passes = max_passes.max(b.config.solver_passes);
        }

        for i in 0..count {
            let tel = self.bodies[i].step_with_schedule(
                inputs[i],
                max_substeps,
                max_passes,
                out_positions[i],
            );
            if let Some(slot) = out_telemetry.get_mut(i) {
                *slot = tel;
            }
        }

        let mut total_contacts = 0_u32;
        for a in 0..count {
            for b in (a + 1)..count {
                let contact_r =
                    self.bodies[a].mesh.contact_radius + self.bodies[b].mesh.contact_radius;
                let pad = vec3(contact_r, contact_r, contact_r);
                let (min_a, max_a) = self.bodies[a].aabb();
                let (min_b, max_b) = self.bodies[b].aabb();
                let overlap = (min_a.x - pad.x <= max_b.x)
                    && (max_a.x + pad.x >= min_b.x)
                    && (min_a.y - pad.y <= max_b.y)
                    && (max_a.y + pad.y >= min_b.y)
                    && (min_a.z - pad.z <= max_b.z)
                    && (max_a.z + pad.z >= min_b.z);
                if !overlap {
                    continue;
                }

                let (left, right) = self.bodies.split_at_mut(b);
                let body_a = &mut left[a];
                let body_b = &mut right[0];
                let c_vtx = resolve_reciprocal_vertices_sap(body_a, body_b, contact_r);
                let c_prx =
                    resolve_reciprocal_proxies(body_a, self.proxies[a], body_b, self.proxies[b]);
                total_contacts += c_vtx + c_prx;
            }
        }
        self.last_reciprocal_contacts = total_contacts;

        if total_contacts > 0 {
            for i in 0..count {
                self.bodies[i].recompute_aabb();
                self.bodies[i].current_volume = self.bodies[i].compute_signed_volume();
                self.bodies[i].write_outputs(out_positions[i], true);
                if let Some(slot) = out_telemetry.get_mut(i) {
                    *slot = self.bodies[i].build_telemetry_cached(false);
                }
            }
        }
    }
}

/// Two-body 1D Sweep-and-Prune reciprocal soft-body vertex collision (0 alloc).
fn resolve_reciprocal_vertices_sap(
    body_a: &mut WiggyXpbdSolver,
    body_b: &mut WiggyXpbdSolver,
    contact_dist: f32,
) -> u32 {
    body_a.sort_sap();
    body_b.sort_sap();
    let na = body_a.mesh.vertex_count;
    let nb = body_b.mesh.vertex_count;
    let min_dist = contact_dist.max(1.0e-4);
    let min_dist_sq = min_dist * min_dist;
    let friction = 0.5 * (body_a.config.friction + body_b.config.friction);
    let fric_damp = (-friction * 0.25).exp().clamp(0.0, 1.0);
    let mut hits = 0_u32;
    let mut b_start = 0_usize;

    for a_k in 0..na {
        let ia = body_a.sap_order[a_k] as usize;
        let ax = body_a.sap_x[a_k];
        let x_lo = ax - min_dist;
        let x_hi = ax + min_dist;
        while b_start < nb && body_b.sap_x[b_start] < x_lo {
            b_start += 1;
        }
        let pa = body_a.pos_w[ia];
        let wa = pa[3];
        for b_k in b_start..nb {
            if body_b.sap_x[b_k] > x_hi {
                break;
            }
            let ib = body_b.sap_order[b_k] as usize;
            let pb = body_b.pos_w[ib];
            let wb = pb[3];
            let w_sum = wa + wb;
            if w_sum == 0.0 {
                continue;
            }
            let ry = pb[1] - pa[1];
            if ry.abs() >= min_dist {
                continue;
            }
            let rz = pb[2] - pa[2];
            if rz.abs() >= min_dist {
                continue;
            }
            let rx = pb[0] - pa[0];
            let d_sq = rx * rx + ry * ry + rz * rz;
            if d_sq >= min_dist_sq || d_sq <= 1.0e-14 {
                continue;
            }
            let dist = d_sq.sqrt();
            let pen = min_dist - dist;
            let inv_d = 1.0 / dist;
            let nx = rx * inv_d;
            let ny = ry * inv_d;
            let nz = rz * inv_d;
            let sa = wa / w_sum;
            let sb = wb / w_sum;
            body_a.pos_w[ia][0] -= nx * pen * sa;
            body_a.pos_w[ia][1] -= ny * pen * sa;
            body_a.pos_w[ia][2] -= nz * pen * sa;
            body_b.pos_w[ib][0] += nx * pen * sb;
            body_b.pos_w[ib][1] += ny * pen * sb;
            body_b.pos_w[ib][2] += nz * pen * sb;

            let va = body_a.vel[ia];
            let vb = body_b.vel[ib];
            let vrx = vb[0] - va[0];
            let vry = vb[1] - va[1];
            let vrz = vb[2] - va[2];
            let v_n = vrx * nx + vry * ny + vrz * nz;
            let dvn = v_n.max(0.0) - v_n;
            let f_m1 = fric_damp - 1.0;
            let dvx = nx * dvn + (vrx - nx * v_n) * f_m1;
            let dvy = ny * dvn + (vry - ny * v_n) * f_m1;
            let dvz = nz * dvn + (vrz - nz * v_n) * f_m1;
            body_a.vel[ia][0] -= dvx * sa;
            body_a.vel[ia][1] -= dvy * sa;
            body_a.vel[ia][2] -= dvz * sa;
            body_b.vel[ib][0] += dvx * sb;
            body_b.vel[ib][1] += dvy * sb;
            body_b.vel[ib][2] += dvz * sb;

            body_a.sleeping = false;
            body_b.sleeping = false;
            hits += 1;
        }
    }
    hits
}

fn resolve_reciprocal_proxies(
    body_a: &mut WiggyXpbdSolver,
    proxy_a: SoftBodyProxy,
    body_b: &mut WiggyXpbdSolver,
    proxy_b: SoftBodyProxy,
) -> u32 {
    let ca = 0.5 * (body_a.aabb_min + body_a.aabb_max);
    let cb = 0.5 * (body_b.aabb_min + body_b.aabb_max);
    let wa = 1.0 / body_a.config.mass_kg.max(1.0e-3);
    let wb = 1.0 / body_b.config.mass_kg.max(1.0e-3);
    let w_sum = wa + wb;
    push_verts_against_proxy(body_a, proxy_b, cb, wa / w_sum, body_b, wb / w_sum)
        + push_verts_against_proxy(body_b, proxy_a, ca, wb / w_sum, body_a, wa / w_sum)
}

fn push_verts_against_proxy(
    mover: &mut WiggyXpbdSolver,
    proxy: SoftBodyProxy,
    proxy_center: Vec3,
    mover_share: f32,
    other: &mut WiggyXpbdSolver,
    other_share: f32,
) -> u32 {
    let (a, b, r) = match proxy {
        SoftBodyProxy::None => return 0,
        SoftBodyProxy::Sphere { radius } => (proxy_center, proxy_center, radius),
        SoftBodyProxy::Capsule { half_axis, radius } => {
            (proxy_center - half_axis, proxy_center + half_axis, radius)
        }
    };
    if r <= 0.0 {
        return 0;
    }
    let ab = b - a;
    let ab_sq = ab.length_squared();
    let r_sq = r * r;
    let mut acc_rx = 0.0_f32;
    let mut acc_ry = 0.0_f32;
    let mut acc_rz = 0.0_f32;
    let mut hits = 0_u32;

    for pw in &mut mover.pos_w {
        if pw[3] == 0.0 {
            continue;
        }
        let p = vec3(pw[0], pw[1], pw[2]);
        let t = if ab_sq > 1.0e-12 {
            (p - a).dot(ab) / ab_sq
        } else {
            0.0
        }
        .clamp(0.0, 1.0);
        let q = a + ab * t;
        let dx = p.x - q.x;
        let dy = p.y - q.y;
        let dz = p.z - q.z;
        let d_sq = dx * dx + dy * dy + dz * dz;
        if d_sq < r_sq && d_sq > 1.0e-14 {
            let d = d_sq.sqrt();
            let pen = r - d;
            let nx = dx / d;
            let ny = dy / d;
            let nz = dz / d;
            pw[0] += nx * pen * mover_share;
            pw[1] += ny * pen * mover_share;
            pw[2] += nz * pen * mover_share;
            acc_rx -= nx * pen * other_share;
            acc_ry -= ny * pen * other_share;
            acc_rz -= nz * pen * other_share;
            mover.sleeping = false;
            hits += 1;
        }
    }

    if hits > 0 {
        let inv_hits = 1.0 / hits as f32;
        let sx = acc_rx * inv_hits;
        let sy = acc_ry * inv_hits;
        let sz = acc_rz * inv_hits;
        for pw in &mut other.pos_w {
            if pw[3] > 0.0 {
                pw[0] += sx;
                pw[1] += sy;
                pw[2] += sz;
            }
        }
        other.sleeping = false;
    }
    hits
}

// ============================================================================
// Pure helpers (zero allocations, `#![forbid(unsafe_code)]`)
// ============================================================================

#[inline]
fn p4_vec3(p: [f32; 4]) -> Vec3 {
    vec3(p[0], p[1], p[2])
}

#[inline]
fn pack_pair(lo: u32, hi: u32) -> u64 {
    ((lo as u64) << 32) | (hi as u64)
}

#[inline]
fn mix_u64(mut x: u64) -> usize {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^= x >> 33;
    x as usize
}

#[inline]
fn spatial_hash(ix: i32, iy: i32, iz: i32) -> usize {
    ((ix as u32).wrapping_mul(73_856_093)
        ^ (iy as u32).wrapping_mul(19_349_663)
        ^ (iz as u32).wrapping_mul(83_492_791)) as usize
}

/// Fast branch-minimal `atan2(y, x)` approximation (`< 0.00025 rad` max error).
#[inline]
fn fast_atan2(y: f32, x: f32) -> f32 {
    let ax = x.abs();
    let ay = y.abs();
    let max_a = ax.max(ay);
    if max_a <= 1.0e-12 {
        return 0.0;
    }
    let min_a = ax.min(ay);
    let a = min_a / max_a;
    let s = a * a;
    let mut r = ((-0.046_496_474_f32 * s + 0.159_314_22) * s - 0.327_622_76) * s * a + a;
    if ay > ax {
        r = core::f32::consts::FRAC_PI_2 - r;
    }
    if x < 0.0 {
        r = PI - r;
    }
    if y < 0.0 { -r } else { r }
}

fn build_rest_overlap_table(
    rest_pos: &[[f32; 4]],
    adj_offsets: &[usize],
    adj_neighbors: &[u32],
    threshold: f32,
) -> (Vec<u64>, usize) {
    let n = rest_pos.len();
    if n < 4 || threshold <= 0.0 {
        return (Vec::new(), 0);
    }
    let inv_cell = 1.0 / threshold;
    let t_sq = threshold * threshold;
    let hash_cap = (n * 2).next_power_of_two().max(64);
    let hash_mask = hash_cap - 1;
    let mut head = vec![u32::MAX; hash_cap];
    let mut next = vec![u32::MAX; n];
    for (i, p) in rest_pos.iter().enumerate() {
        let ix = (p[0] * inv_cell).floor() as i32;
        let iy = (p[1] * inv_cell).floor() as i32;
        let iz = (p[2] * inv_cell).floor() as i32;
        let h = spatial_hash(ix, iy, iz) & hash_mask;
        next[i] = head[h];
        head[h] = i as u32;
    }

    let mut pairs = Vec::new();
    for (i, pi) in rest_pos.iter().enumerate() {
        let ix = (pi[0] * inv_cell).floor() as i32;
        let iy = (pi[1] * inv_cell).floor() as i32;
        let iz = (pi[2] * inv_cell).floor() as i32;
        let nbrs = &adj_neighbors[adj_offsets[i]..adj_offsets[i + 1]];
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let h = spatial_hash(ix + dx, iy + dy, iz + dz) & hash_mask;
                    let mut j = head[h];
                    while j != u32::MAX {
                        let ju = j as usize;
                        j = next[ju];
                        if ju <= i {
                            continue;
                        }
                        if nbrs.binary_search(&(ju as u32)).is_ok() {
                            continue;
                        }
                        let pj = rest_pos[ju];
                        let dxr = pj[0] - pi[0];
                        let dyr = pj[1] - pi[1];
                        let dzr = pj[2] - pi[2];
                        if dxr * dxr + dyr * dyr + dzr * dzr < t_sq {
                            pairs.push(pack_pair(i as u32, ju as u32));
                        }
                    }
                }
            }
        }
    }

    if pairs.is_empty() {
        return (Vec::new(), 0);
    }
    let cap = (pairs.len() * 2).next_power_of_two().max(16);
    let mask = cap - 1;
    let mut keys = vec![EMPTY_U64; cap];
    for key in pairs {
        let mut idx = mix_u64(key) & mask;
        while keys[idx] != EMPTY_U64 && keys[idx] != key {
            idx = (idx + 1) & mask;
        }
        keys[idx] = key;
    }
    (keys, mask)
}

/// 3-ray odd-parity `sb_rest_in` mask: casts 3 slightly tilted orthogonal rays
/// from `p_i + n_i * eps` against all rest triangles. A vertex sitting strictly
/// inside another closed shell crosses an odd number of triangles on >= 2 of 3 rays,
/// while vertices on a single closed convex shell cross an even number (0 or 2).
fn compute_rest_in_parity_mask(
    rest_pos: &[[f32; 4]],
    rest_norm: &[[f32; 4]],
    tris: &[[u32; 3]],
    avg_edge_len: f32,
) -> Vec<bool> {
    let n = rest_pos.len();
    let mut mask = vec![false; n];
    if n < 4 || tris.len() < 4 {
        return mask;
    }
    let dirs = [
        vec3(1.0, 0.137_19, 0.071_23).normalize(),
        vec3(-0.083_41, 1.0, 0.119_37).normalize(),
        vec3(0.097_13, -0.061_73, 1.0).normalize(),
    ];
    let eps = (avg_edge_len * 1.0e-3).max(1.0e-5);

    let mut tri_data = Vec::with_capacity(tris.len());
    for &[i0, i1, i2] in tris {
        let v0 = p4_vec3(rest_pos[i0 as usize]);
        let v1 = p4_vec3(rest_pos[i1 as usize]);
        let v2 = p4_vec3(rest_pos[i2 as usize]);
        let max_p = v0.max(v1).max(v2);
        tri_data.push((v0, v1 - v0, v2 - v0, max_p));
    }

    for i in 0..n {
        let p = rest_pos[i];
        let rn = rest_norm[i];
        let o = vec3(p[0] + rn[0] * eps, p[1] + rn[1] * eps, p[2] + rn[2] * eps);
        let mut odd_votes = 0_u32;
        for &d in &dirs {
            let mut hits = 0_u32;
            for &(v0, e1, e2, max_p) in &tri_data {
                if (d.x > 0.5 && max_p.x < o.x)
                    || (d.y > 0.5 && max_p.y < o.y)
                    || (d.z > 0.5 && max_p.z < o.z)
                {
                    continue;
                }
                if ray_intersects_tri(o, d, v0, e1, e2) {
                    hits += 1;
                }
            }
            if hits & 1 == 1 {
                odd_votes += 1;
            }
        }
        mask[i] = odd_votes >= 2;
    }
    mask
}

/// Möller–Trumbore ray-triangle intersection (positive `t` only, no backface cull).
#[inline]
fn ray_intersects_tri(origin: Vec3, dir: Vec3, v0: Vec3, e1: Vec3, e2: Vec3) -> bool {
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1.0e-12 {
        return false;
    }
    let f = 1.0 / a;
    let s = origin - v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return false;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return false;
    }
    let t = f * e2.dot(q);
    t > 1.0e-7
}
