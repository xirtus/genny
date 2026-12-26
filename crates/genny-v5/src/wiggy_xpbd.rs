// SPDX-License-Identifier: GPL-3.0-only

//! Cleanroom `Wiggy` + `GN_Tools` XPBD soft-tissue solver.
//!
//! Pure-Rust, `#![forbid(unsafe_code)]`, zero hot-loop heap allocations.
//! Uses 16-byte SIMD `Vec3A` particle state, build-time pinned-constraint culling,
//! 32-byte cache-line-aligned pre-baked edge/bend constraints, O(1) pinned-triangle
//! volume invariants, and principal-axis 1D Sweep-and-Prune (SAP) broadphase so
//! active 1,480-vertex Male pelvic ROIs stay well under `180 µs`.
//!
//! Features:
//! - Area-weighted vertex masses (`Wiggy Area Mass Weight`), resolution-invariant.
//! - `GN_Tools` Bone Restore (`k = s^3 * 1600 / m`, implicit `D = 1 + k*h^2`,
//!   rest-relative damping `v_goal = (target - prev_target) / dt`).
//! - XPBD edge stretch (`α = stretch^2 * 0.01 * L_0 / h^2`) and 3-color
//!   rotation-invariant isometric opposite-vertex bend (`|p3 - p2| = d_0`,
//!   zero-`sqrt` / zero-`div` normal-strain fast path) with pressure-scaled compliance.
//! - Open-ended hydrostatic cone volume preservation (`r = max(V_0 / |V|, 0.05)`)
//!   with persistent `inflation` accumulator (`0.995` leak per substep).
//! - `Wiggy Squeeze` outward area-compression bulge.
//! - `Wiggy Self Collision` with `Far-At-Rest` pair mask + 3-ray odd-parity
//!   `sb_rest_in` mask, principal-axis 1D SAP broadphase, energy-free depenetration,
//!   and exponential tangential friction.
//! - `Wiggy Return Wave` (CFL-safe membrane wave) + 3-slot damped normal ripple
//!   and 3-slot contact dent with `relax_time_s` decay and `0.2 m/s` closing-speed
//!   deadzone.
//! - Delta-only `Wiggy Corrective Smooth` preserving rest anatomy verbatim.
//! - `Wiggy Max Distance` leash, bounce reflection, NaN/teleport auto-reset, and
//!   idle bypass.
//! - [`ReciprocalSoftBodyWorld`] for mutual soft-body-to-soft-body coupling.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::f32::consts::TAU;

use bevy_math::{Vec3, Vec3A, vec3};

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
/// Pin weight threshold treated as infinitely massive (`inv_mass == 0.0`).
const PIN_RIGID_THRESH: f32 = 1.0 - 1.0e-5;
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
    v2: u32,
    v3: u32,
    opp_len: f32,
    inv_opp_len: f32,
    edge_len: f32,
}

/// 32-byte L1-aligned pre-baked edge stretch constraint (2 edges per cache line,
/// zero `fdiv`, zero `fsqrt`, and zero `inv_mass` lookup on the 99.9% normal-strain path).
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Default)]
struct EdgeHot {
    a: u32,
    b: u32,
    l0_sq: f32,
    /// `0.5 * inv_l0 * inv_denom`
    c_err: f32,
    /// `alpha * inv_denom`
    c_lam: f32,
    /// `wa * inv_l0`
    wa_l: f32,
    /// `wb * inv_l0`
    wb_l: f32,
    /// `1.0 / l0`
    inv_l0: f32,
}

/// 32-byte L1-aligned pre-baked opposite-vertex bend constraint (zero `fdiv`,
/// zero `fsqrt`, zero `w_sum == 0` branch on the 99.9% normal-strain path).
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Default)]
struct BendHot {
    a: u32,
    b: u32,
    l0_sq: f32,
    /// `0.5 * inv_l0 * inv_l0 * inv_denom * wa`
    k_a: f32,
    /// `0.5 * inv_l0 * inv_l0 * inv_denom * wb`
    k_b: f32,
    l0: f32,
    /// `inv_denom * wa` (extreme-strain fallback)
    inv_d_wa: f32,
    /// `inv_denom * wb` (extreme-strain fallback)
    inv_d_wb: f32,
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
    // SIMD rest positions & normals for zero-unpack hot loops.
    rest_pos_a: Vec<Vec3A>,
    rest_norm_a: Vec<Vec3A>,
    // Disjoint sorted vertex lists separating active dynamic vs rigidly pinned verts.
    dynamic_verts: Vec<u32>,
    pinned_verts: Vec<u32>,
    // Active-only triangles (>= 1 dynamic vertex) & fully-pinned triangles (O(1) volume cache).
    active_tris: Vec<[u32; 3]>,
    /// `[a_rest, 4.0 * a_rest^2, sqrt(a_rest) * 0.045]` parallel to `active_tris`.
    active_tri_squeeze: Vec<[f32; 3]>,
    pinned_tris: Vec<[u32; 3]>,
    // Principal SAP sweep axis (`0 = X, 1 = Y, 2 = Z`) with widest rest AABB span.
    sap_axis: u8,
    // Compact streaming constraint records (fully-pinned constraints culled at build time).
    edges: Vec<EdgeConstraint>,
    bends: Vec<BendHinge>,
    // CSR 1-ring adjacency for corrective smooth, membrane wave, and collision exclusion.
    adj_offsets: Vec<usize>,
    adj_neighbors: Vec<u32>,
    inv_adj_deg: Vec<f32>,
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
        let mut rest_pos_a = Vec::with_capacity(roi_indices.len());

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
            rest_pos_a.push(Vec3A::from(p_clean));
            let pin = pin_weights
                .get(i)
                .copied()
                .filter(|v| v.is_finite())
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            local_pins.push(pin);
        }

        let n = local_roi.len();
        let mut dynamic_verts = Vec::with_capacity(n);
        let mut pinned_verts = Vec::new();
        for (i, &pin) in local_pins.iter().enumerate() {
            if pin >= PIN_RIGID_THRESH {
                pinned_verts.push(i as u32);
            } else {
                dynamic_verts.push(i as u32);
            }
        }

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

        // Area-weighted vertex fractions, rest normals, rest AABB (for principal SAP axis),
        // and split active vs fully-pinned triangles.
        let mut tri_rest_area = Vec::with_capacity(local_tris.len());
        let mut active_tris = Vec::with_capacity(local_tris.len());
        let mut active_tri_squeeze = Vec::with_capacity(local_tris.len());
        let mut pinned_tris = Vec::new();
        let mut vert_area = vec![0.0_f32; n];
        let mut rest_norm = vec![[0.0_f32; 4]; n];

        let mut centroid = Vec3A::ZERO;
        let mut bb_min = Vec3A::splat(f32::INFINITY);
        let mut bb_max = Vec3A::splat(f32::NEG_INFINITY);
        if n > 0 {
            for &p in &rest_pos_a {
                centroid += p;
                bb_min = bb_min.min(p);
                bb_max = bb_max.max(p);
            }
            centroid *= 1.0 / n as f32;
        }
        let span = if n > 0 { bb_max - bb_min } else { Vec3A::ZERO };
        let sap_axis = if span.y >= span.x && span.y >= span.z {
            1_u8
        } else if span.z >= span.x && span.z >= span.y {
            2_u8
        } else {
            0_u8
        };

        let mut raw_signed_vol = 0.0_f32;
        for &[i0, i1, i2] in &local_tris {
            let p0 = rest_pos_a[i0 as usize];
            let p1 = rest_pos_a[i1 as usize];
            let p2 = rest_pos_a[i2 as usize];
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

            let all_pinned = local_pins[i0 as usize] >= PIN_RIGID_THRESH
                && local_pins[i1 as usize] >= PIN_RIGID_THRESH
                && local_pins[i2 as usize] >= PIN_RIGID_THRESH;
            if all_pinned {
                pinned_tris.push([i0, i1, i2]);
            } else {
                active_tris.push([i0, i1, i2]);
                active_tri_squeeze.push([area, 4.0 * area * area, area.sqrt() * 0.045]);
            }
        }

        let volume_sign = if raw_signed_vol >= 0.0 { 1.0 } else { -1.0 };
        let rest_volume = raw_signed_vol.abs();

        let mut rest_norm_a = Vec::with_capacity(n);
        for rn in &mut rest_norm {
            let v = Vec3A::new(rn[0], rn[1], rn[2]);
            let len = v.length();
            if len > EPS {
                let u = v * (1.0 / len);
                *rn = [u.x, u.y, u.z, 0.0];
                rest_norm_a.push(u);
            } else {
                *rn = [0.0, 1.0, 0.0, 0.0];
                rest_norm_a.push(Vec3A::Y);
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
        // Adjacency and `avg_edge_len` include all mesh edges; constraint arrays cull
        // fully-pinned pairs (`pin >= PIN_RIGID_THRESH` on both endpoints) so hot
        // substeps never touch rigid collar edges or hinges.
        let mut edge_dir_map: HashMap<u64, (u32, u32, u32, Option<u32>)> =
            HashMap::with_capacity(local_tris.len() * 2);
        let mut edges = Vec::with_capacity(local_tris.len() * 2);
        let mut adj_sets: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut all_edge_len_sum = 0.0_f32;
        let mut all_edge_count = 0_usize;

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
                        let len = (rest_pos_a[hi as usize] - rest_pos_a[lo as usize]).length();
                        if len > EPS {
                            all_edge_len_sum += len;
                            all_edge_count += 1;
                            adj_sets[lo as usize].push(hi);
                            adj_sets[hi as usize].push(lo);
                            let both_pinned = local_pins[lo as usize] >= PIN_RIGID_THRESH
                                && local_pins[hi as usize] >= PIN_RIGID_THRESH;
                            if !both_pinned {
                                edges.push(EdgeConstraint {
                                    a: lo,
                                    b: hi,
                                    rest_len: len,
                                });
                            }
                        }
                        (u, v, opp, None)
                    });
            }
        }

        // Reorder active stretch edges into greedy conflict-free waves so consecutive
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

        // Build rotation-invariant isometric opposite-vertex bend hinges (`|p3 - p2| = d_0`),
        // culling hinges where both opposite vertices are rigidly pinned.
        let mut raw_hinges = Vec::with_capacity(edge_dir_map.len());
        for &(v0, v1, v2, opt_v3) in edge_dir_map.values() {
            let Some(v3) = opt_v3 else { continue };
            if local_pins[v2 as usize] >= PIN_RIGID_THRESH
                && local_pins[v3 as usize] >= PIN_RIGID_THRESH
            {
                continue;
            }
            let e_len = (rest_pos_a[v1 as usize] - rest_pos_a[v0 as usize]).length();
            let opp_len = (rest_pos_a[v3 as usize] - rest_pos_a[v2 as usize]).length();
            if e_len <= EPS || opp_len <= EPS {
                continue;
            }
            let (lo, hi) = if v2 < v3 { (v2, v3) } else { (v3, v2) };
            raw_hinges.push(BendHinge {
                v2: lo,
                v3: hi,
                opp_len,
                inv_opp_len: 1.0 / opp_len,
                edge_len: e_len,
            });
        }

        // Greedy 3-coloring for isometric bend hinges, ordered within each
        // color into vertex-disjoint sub-waves to break RAW store-forwarding chains.
        raw_hinges.sort_unstable_by_key(|h| (h.v2, h.v3));
        let mut color_buckets: [Vec<(u32, BendHinge)>; BEND_COLOR_COUNT] =
            [Vec::new(), Vec::new(), Vec::new()];
        let mut vert_color_counts = vec![[0_u16; BEND_COLOR_COUNT]; n];
        let mut subwave_mask = [vec![0_u64; n], vec![0_u64; n], vec![0_u64; n]];
        for h in raw_hinges {
            let mut best_c = 0_usize;
            let mut best_cost = u32::MAX;
            for c in 0..BEND_COLOR_COUNT {
                let cost = vert_color_counts[h.v2 as usize][c] as u32
                    + vert_color_counts[h.v3 as usize][c] as u32;
                if cost < best_cost {
                    best_cost = cost;
                    best_c = c;
                    if cost == 0 {
                        break;
                    }
                }
            }
            for v in [h.v2, h.v3] {
                vert_color_counts[v as usize][best_c] += 1;
            }
            let busy = subwave_mask[best_c][h.v2 as usize] | subwave_mask[best_c][h.v3 as usize];
            let sw = (!busy).trailing_zeros().min(63);
            let bit = 1_u64 << sw;
            for v in [h.v2, h.v3] {
                subwave_mask[best_c][v as usize] |= bit;
            }
            color_buckets[best_c].push((sw, h));
        }

        let total_hinges: usize = color_buckets.iter().map(Vec::len).sum();
        let mut bends = Vec::with_capacity(total_hinges);
        for bucket in &mut color_buckets {
            bucket.sort_unstable_by_key(|&(sw, _)| sw);
            for (_, h) in bucket.drain(..) {
                bends.push(h);
            }
        }

        // CSR 1-ring adjacency (sorted & deduped) + precomputed reciprocal degree.
        let mut adj_offsets = Vec::with_capacity(n + 1);
        let mut adj_neighbors = Vec::with_capacity(all_edge_count * 2);
        let mut inv_adj_deg = Vec::with_capacity(n);
        adj_offsets.push(0);
        for mut nbrs in adj_sets {
            nbrs.sort_unstable();
            nbrs.dedup();
            let deg = nbrs.len();
            inv_adj_deg.push(if deg > 0 { 1.0 / deg as f32 } else { 0.0 });
            adj_neighbors.extend_from_slice(&nbrs);
            adj_offsets.push(adj_neighbors.len());
        }

        let avg_edge_len = if all_edge_count == 0 {
            0.01
        } else {
            (all_edge_len_sum / all_edge_count as f32).max(1.0e-4)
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
            rest_pos_a,
            rest_norm_a,
            dynamic_verts,
            pinned_verts,
            active_tris,
            active_tri_squeeze,
            pinned_tris,
            sap_axis,
            edges,
            bends,
            adj_offsets,
            adj_neighbors,
            inv_adj_deg,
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
        // Typical mesh vertex valence is 4..8: linear scan avoids binary-search mispredicts.
        self.adj_neighbors[start..end].contains(&b)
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
    // 16-byte SIMD particle state (`Vec3A`) + separate read-only `inv_mass`.
    pos: Vec<Vec3A>,
    inv_mass: Vec<f32>,
    prev_p: Vec<Vec3A>,
    vel: Vec<Vec3A>,
    prev_t: Vec<Vec3A>,
    cur_t: Vec<Vec3A>,
    mass: Vec<f32>,
    // Preallocated XPBD constraint multipliers & 32-byte pre-baked constraint caches.
    edge_lambda: Vec<f32>,
    edge_hot: Vec<EdgeHot>,
    cached_edge_alpha_scale: f32,
    cached_edge_mass_kg: f32,
    bend_hot: Vec<BendHot>,
    cached_bend_alpha_eff: f32,
    cached_bend_mass_kg: f32,
    // Precomputed `[c_v, c_g, c_t]` implicit predict coefficients parallel to `mesh.dynamic_verts`.
    dyn_predict: Vec<[f32; 3]>,
    cached_pred_s: f32,
    cached_pred_drag: f32,
    cached_pred_h: f32,
    cached_pred_mass: f32,
    // O(1) pinned-geometry caches for centroid, volume, and AABB.
    pinned_pos_sum: Vec3A,
    pinned_vol_const: f32,
    pinned_vol_area_vec: Vec3A,
    pinned_aabb_min: Vec3A,
    pinned_aabb_max: Vec3A,
    pinned_cache_valid: bool,
    // Preallocated scratch arrays.
    vol_g: Vec<Vec3A>,
    norm: Vec<Vec3A>,
    sqz: Vec<Vec3A>,
    // Delta-only corrective smooth ping-pong scratch (pinned verts stay `Vec3A::ZERO`).
    delta_a: Vec<Vec3A>,
    delta_b: Vec<Vec3A>,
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
    /// Contiguous `[axis0, axis1, axis2, inv_mass]` sorted in `sap_order` for L1-resident sweeps.
    sap_pos: Vec<[f32; 4]>,
    /// Per-vertex moved flag indexed by vertex id.
    sap_moved: Vec<u8>,
    /// Packed `[moved | (rest_in<<1) | (dynamic<<2)]` sorted in `sap_order` for linear scans.
    sap_flags: Vec<u8>,
    sap_sorted_axis: u8,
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
        let sap_x: Vec<f32> = vec![0.0; n];
        let sap_pos: Vec<[f32; 4]> = vec![[0.0; 4]; n];
        let sap_moved: Vec<u8> = vec![0_u8; n];
        let sap_flags: Vec<u8> = vec![0_u8; n];
        let sap_axis = mesh.sap_axis;
        let n_edges = mesh.edges.len();
        let n_bends = mesh.bends.len();
        let n_dyn = mesh.dynamic_verts.len();

        let mut solver = Self {
            pos: mesh.rest_pos_a.clone(),
            inv_mass: vec![0.0; n],
            prev_p: mesh.rest_pos_a.clone(),
            vel: vec![Vec3A::ZERO; n],
            prev_t: mesh.rest_pos_a.clone(),
            cur_t: mesh.rest_pos_a.clone(),
            mass: vec![0.0; n],
            edge_lambda: vec![0.0; n_edges],
            edge_hot: vec![EdgeHot::default(); n_edges],
            cached_edge_alpha_scale: -1.0,
            cached_edge_mass_kg: -1.0,
            bend_hot: vec![BendHot::default(); n_bends],
            cached_bend_alpha_eff: -1.0,
            cached_bend_mass_kg: -1.0,
            dyn_predict: vec![[0.0; 3]; n_dyn],
            cached_pred_s: -1.0,
            cached_pred_drag: -1.0,
            cached_pred_h: -1.0,
            cached_pred_mass: -1.0,
            pinned_pos_sum: Vec3A::ZERO,
            pinned_vol_const: 0.0,
            pinned_vol_area_vec: Vec3A::ZERO,
            pinned_aabb_min: Vec3A::splat(f32::INFINITY),
            pinned_aabb_max: Vec3A::splat(f32::NEG_INFINITY),
            pinned_cache_valid: false,
            vol_g: vec![Vec3A::ZERO; n],
            norm: mesh.rest_norm_a.clone(),
            sqz: vec![Vec3A::ZERO; n],
            delta_a: vec![Vec3A::ZERO; n],
            delta_b: vec![Vec3A::ZERO; n],
            wave_u: vec![0.0; n],
            wave_v: vec![0.0; n],
            wave_next: vec![0.0; n],
            has_membrane_wave: false,
            inflation: 0.0,
            ripples: [RippleSlot::default(); RIPPLE_SLOT_COUNT],
            dents: [DentSlot::default(); DENT_SLOT_COUNT],
            sap_order,
            sap_x,
            sap_pos,
            sap_moved,
            sap_flags,
            sap_sorted_axis: sap_axis,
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
        solver.recompute_pinned_caches();
        solver.recompute_aabb();
        solver.sort_sap_axis(sap_axis, false);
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
            self.inv_mass[i] = if self.mesh.pin_weights[i] >= PIN_RIGID_THRESH {
                0.0
            } else {
                1.0 / m
            };
        }
    }

    /// Recomputes O(1) pinned centroid sum, pinned AABB, and exact O(1) pinned-triangle
    /// volume invariants `(A, B)` where `V_pinned(c) = A - c · B`.
    fn recompute_pinned_caches(&mut self) {
        let mut p_sum = Vec3A::ZERO;
        let mut bb_min = Vec3A::splat(f32::INFINITY);
        let mut bb_max = Vec3A::splat(f32::NEG_INFINITY);
        for &vi in &self.mesh.pinned_verts {
            let p = self.pos[vi as usize];
            p_sum += p;
            bb_min = bb_min.min(p);
            bb_max = bb_max.max(p);
        }
        self.pinned_pos_sum = p_sum;
        self.pinned_aabb_min = bb_min;
        self.pinned_aabb_max = bb_max;

        let v_scale = self.mesh.volume_sign * (1.0 / 6.0);
        let mut vol_c = 0.0_f32;
        let mut area_v = Vec3A::ZERO;
        for &[i0, i1, i2] in &self.mesh.pinned_tris {
            let p0 = self.pos[i0 as usize];
            let p1 = self.pos[i1 as usize];
            let p2 = self.pos[i2 as usize];
            vol_c += p0.dot(p1.cross(p2));
            area_v += (p1 - p0).cross(p2 - p0);
        }
        self.pinned_vol_const = vol_c * v_scale;
        self.pinned_vol_area_vec = area_v * v_scale;
        self.pinned_cache_valid = true;
    }

    /// Resets all particle state, velocities, waves, ripples, dents, and inflation to rest.
    pub fn reset_to_rest(&mut self) {
        self.pos.copy_from_slice(&self.mesh.rest_pos_a);
        self.prev_p.copy_from_slice(&self.mesh.rest_pos_a);
        self.prev_t.copy_from_slice(&self.mesh.rest_pos_a);
        self.cur_t.copy_from_slice(&self.mesh.rest_pos_a);
        self.vel.fill(Vec3A::ZERO);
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
        self.recompute_pinned_caches();
        self.recompute_aabb();
        self.sort_sap_axis(self.mesh.sap_axis, false);
    }

    /// Directly sets a particle's position and velocity (useful for perturbation
    /// and NaN/Inf self-recovery testing).
    pub fn inject_vertex_state(&mut self, idx: usize, pos: Vec3, vel: Vec3) {
        if idx < self.mesh.vertex_count {
            self.pos[idx] = Vec3A::from(pos);
            self.vel[idx] = Vec3A::from(vel);
            if self.inv_mass[idx] == 0.0 {
                self.pinned_cache_valid = false;
            }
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
        let max_d2 = r * r * 9.0;
        let mag = impulse_mps.length();
        let c = Vec3A::from(center);
        let imp = Vec3A::from(impulse_mps);
        for &vi in &self.mesh.dynamic_verts {
            let i = vi as usize;
            let d2 = (self.pos[i] - c).length_squared();
            if d2 < max_d2 {
                let w = (-d2 * inv_r2).exp();
                self.vel[i] += imp * w;
                let vn = imp.dot(self.norm[i]) * w;
                if mag * w > PRESS_SPEED_DEADZONE_MPS {
                    self.wave_v[i] =
                        (self.wave_v[i] + vn * 0.08 * self.config.ripple_amp).clamp(-2.0, 2.0);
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
        Vec3::from(self.pos[idx])
    }

    #[inline]
    #[must_use]
    pub fn velocity(&self, idx: usize) -> Vec3 {
        Vec3::from(self.vel[idx])
    }

    #[inline]
    #[must_use]
    pub fn vertex_mass(&self, idx: usize) -> f32 {
        self.mass[idx]
    }

    #[inline]
    #[must_use]
    pub fn vertex_inv_mass(&self, idx: usize) -> f32 {
        self.inv_mass[idx]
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
                *slot = Vec3::from(self.pos[i]);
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
        self.step_with_schedule(
            input,
            self.config.substeps,
            self.config.solver_passes,
            out_positions,
        )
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
        let inv_dt_sq = inv_dt * inv_dt;

        // 1. Pre-step target sanitization (`cur_t`), NaN/Inf/teleport guard, and idle scan
        //    in a single L1 pass (eliminates 7 redundant `is_finite()` target passes later).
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
        let mut pinned_moved = false;
        let prev_init = self.prev_targets_initialized;

        for i in 0..n {
            let t_raw = input.targets[i];
            let t = if t_raw.is_finite() {
                Vec3A::from(t_raw)
            } else {
                resets += 1;
                self.mesh.rest_pos_a[i]
            };
            self.cur_t[i] = t;

            let p = self.pos[i];
            let v = self.vel[i];
            let d_sq = (p - t).length_squared();
            let state_ok = p.is_finite()
                && v.is_finite()
                && d_sq.is_finite()
                && d_sq < max_reach_sq
                && self.wave_u[i].is_finite()
                && self.wave_v[i].is_finite();
            if !state_ok {
                self.pos[i] = t;
                self.prev_p[i] = t;
                self.vel[i] = Vec3A::ZERO;
                self.wave_u[i] = 0.0;
                self.wave_v[i] = 0.0;
                if self.inv_mass[i] == 0.0 {
                    pinned_moved = true;
                }
                resets += 1;
            } else if self.inv_mass[i] > 0.0 {
                let v_sq = v.length_squared();
                if v_sq > max_vel_sq {
                    max_vel_sq = v_sq;
                }
                if d_sq > max_disp_sq {
                    max_disp_sq = d_sq;
                }
            }

            if prev_init {
                let g_sq = (t - self.prev_t[i]).length_squared();
                if g_sq > 0.0 {
                    let gs_sq = g_sq * inv_dt_sq;
                    if gs_sq > max_target_speed_sq {
                        max_target_speed_sq = gs_sq;
                    }
                    if self.inv_mass[i] == 0.0 {
                        pinned_moved = true;
                    }
                }
            }
        }
        self.last_reset_count = resets;
        self.prev_targets_initialized = true;

        // 2. Idle bypass check.
        let thresh = self.config.idle_threshold_mps;
        let thresh_sq = thresh * thresh;
        let grav = if input.gravity.is_finite() {
            Vec3A::from(input.gravity)
        } else {
            Vec3A::ZERO
        };
        let ext_acc = if input.external_accel.is_finite() {
            Vec3A::from(input.external_accel)
        } else {
            Vec3A::ZERO
        };
        let ext_imp = if input.external_impulse.is_finite() {
            Vec3A::from(input.external_impulse)
        } else {
            Vec3A::ZERO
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
            for (dst, &src) in out_positions.iter_mut().zip(&self.pos) {
                *dst = Vec3::from(src);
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
        let drag_c = self.config.damping * 8.0;
        let hc = h * drag_c;
        let edge_alpha_scale = self.config.stretchiness * self.config.stretchiness * 0.01 / h2;
        let bend_alpha_scale =
            (self.config.bendiness * self.config.bendiness * 0.05) / (h2 * bend_scale);
        let bend_alpha_eff = bend_alpha_scale * if sub_n >= 4 { 0.25 } else { 1.0 };
        let friction_damp = (-self.config.friction * h * 60.0).exp().clamp(0.0, 1.0);
        let bounce = self.config.bounce;
        let v0 = self.mesh.rest_volume;
        let has_volume = self.config.pressure > 1.0e-4 && v0 > MIN_ABS_VOL;
        let vol_alpha = if has_volume {
            let scale_ref = v0.powf(4.0 / 3.0) / self.config.mass_kg.max(1.0e-4);
            let h_ratio = 1.0 / (240.0 * h);
            0.0035 * (1.0 / self.config.pressure.max(0.05)) * scale_ref * h_ratio * h_ratio
        } else {
            f32::INFINITY
        };
        let has_squeeze = has_volume && self.config.squeeze_strength > 1.0e-4;
        let has_colliders = !input.colliders.is_empty();
        let targets_moved = max_target_speed_sq > 0.0;

        // One-shot external velocity impulse distributed across dynamic vertices.
        if ext_imp.length_squared() > 0.0 {
            for &vi in &self.mesh.dynamic_verts {
                self.vel[vi as usize] += ext_imp;
            }
        }

        // Advance damped ripples & dents once per frame.
        self.advance_waves_and_dents(dt);

        // Triangle-inequality SAP early-out: every non-excluded pair starts >= 2.25*r apart,
        // so skip `sort_sap` + self-collision pairs when `max_disp < 0.35 * r` or there are no active movers.
        let has_active_movers = max_vel_sq > thresh_sq
            || max_target_speed_sq > thresh_sq
            || total_acc.length_squared() > thresh_sq
            || ext_imp.length_squared() > thresh_sq;
        let safe_r = self.mesh.contact_radius * 0.35;
        if has_active_movers && max_disp_sq > safe_r * safe_r {
            self.detect_self_contacts_sap();
        } else {
            self.contacts.clear();
        }
        let has_self_contacts = !self.contacts.is_empty();

        // Refresh pre-baked constraint & predict caches only when dt / compliance / mass changes.
        if (edge_alpha_scale - self.cached_edge_alpha_scale).abs() > 1.0e-12
            || (self.config.mass_kg - self.cached_edge_mass_kg).abs() > 1.0e-7
        {
            for (edge, hot) in self.mesh.edges.iter().zip(self.edge_hot.iter_mut()) {
                let wa = self.inv_mass[edge.a as usize];
                let wb = self.inv_mass[edge.b as usize];
                let w_sum = wa + wb;
                let l0 = edge.rest_len;
                let inv_l0 = 1.0 / l0;
                let alpha = edge_alpha_scale * l0;
                let inv_denom = 1.0 / (w_sum + alpha);
                *hot = EdgeHot {
                    a: edge.a,
                    b: edge.b,
                    l0_sq: l0 * l0,
                    c_err: 0.5 * inv_l0 * inv_denom,
                    c_lam: alpha * inv_denom,
                    wa_l: wa * inv_l0,
                    wb_l: wb * inv_l0,
                    inv_l0,
                };
            }
            self.cached_edge_alpha_scale = edge_alpha_scale;
            self.cached_edge_mass_kg = self.config.mass_kg;
        }

        if (bend_alpha_eff - self.cached_bend_alpha_eff).abs() > 1.0e-12
            || (self.config.mass_kg - self.cached_bend_mass_kg).abs() > 1.0e-7
        {
            for (hinge, hot) in self.mesh.bends.iter().zip(self.bend_hot.iter_mut()) {
                let wa = self.inv_mass[hinge.v2 as usize];
                let wb = self.inv_mass[hinge.v3 as usize];
                let inv_denom = 1.0 / (wa + wb + bend_alpha_eff * hinge.edge_len);
                let half_inv_l0_sq_d = 0.5 * hinge.inv_opp_len * hinge.inv_opp_len * inv_denom;
                *hot = BendHot {
                    a: hinge.v2,
                    b: hinge.v3,
                    l0_sq: hinge.opp_len * hinge.opp_len,
                    k_a: half_inv_l0_sq_d * wa,
                    k_b: half_inv_l0_sq_d * wb,
                    l0: hinge.opp_len,
                    inv_d_wa: inv_denom * wa,
                    inv_d_wb: inv_denom * wb,
                };
            }
            self.cached_bend_alpha_eff = bend_alpha_eff;
            self.cached_bend_mass_kg = self.config.mass_kg;
        }

        if (s_global - self.cached_pred_s).abs() > 1.0e-7
            || (drag_c - self.cached_pred_drag).abs() > 1.0e-7
            || (h - self.cached_pred_h).abs() > 1.0e-9
            || (self.config.mass_kg - self.cached_pred_mass).abs() > 1.0e-7
        {
            let s3_k_base = s_global * s_global * s_global * 1600.0;
            for (&vi, pred) in self
                .mesh
                .dynamic_verts
                .iter()
                .zip(self.dyn_predict.iter_mut())
            {
                let i = vi as usize;
                let w = self.inv_mass[i];
                let pin = self.mesh.pin_weights[i];
                let k_restore = if pin > 0.0 && pin > s_global {
                    pin * pin * pin * 1600.0 * w
                } else {
                    s3_k_base * w
                };
                let d_imp = 1.0 + k_restore * h2;
                let inv_d_hc = 1.0 / (d_imp + hc);
                let inv_d = 1.0 / d_imp;
                *pred = [inv_d_hc, hc * inv_d_hc * inv_d, k_restore * h * inv_d];
            }
            self.cached_pred_s = s_global;
            self.cached_pred_drag = drag_c;
            self.cached_pred_h = h;
            self.cached_pred_mass = self.config.mass_kg;
        }

        // Refresh O(1) pinned-geometry caches if pinned targets moved or were invalidated.
        if !targets_moved && (!self.pinned_cache_valid || pinned_moved) {
            for &vi in &self.mesh.pinned_verts {
                let i = vi as usize;
                let t = self.cur_t[i];
                self.pos[i] = t;
                self.prev_p[i] = t;
                self.vel[i] = Vec3A::ZERO;
            }
            self.recompute_pinned_caches();
        }

        let inv_sub = 1.0 / sub_n as f32;
        let inv_n = 1.0 / n as f32;
        let acc_h = total_acc * h;
        let mut last_vol = self.mesh.rest_volume;

        for sub in 0..sub_n {
            let frac = (sub + 1) as f32 * inv_sub;

            // A. Integrate external forces + GN_Tools Bone Restore + rest-relative damping,
            //    zero `fdiv`, skipping rigidly pinned vertices when targets are static.
            let mut centroid_sum = if targets_moved {
                for &vi in &self.mesh.pinned_verts {
                    let i = vi as usize;
                    let pt = self.prev_t[i];
                    let diff = self.cur_t[i] - pt;
                    let t = pt + diff * frac;
                    self.pos[i] = t;
                    self.prev_p[i] = t;
                    self.vel[i] = diff * inv_dt;
                }
                self.recompute_pinned_caches();
                self.pinned_pos_sum
            } else {
                self.pinned_pos_sum
            };

            if targets_moved {
                for (&vi, &[c_v, c_g, c_t]) in
                    self.mesh.dynamic_verts.iter().zip(self.dyn_predict.iter())
                {
                    let i = vi as usize;
                    let p = self.pos[i];
                    self.prev_p[i] = p;
                    let pt = self.prev_t[i];
                    let diff = self.cur_t[i] - pt;
                    let t = pt + diff * frac;
                    let v = (self.vel[i] + acc_h) * c_v
                        + diff * (inv_dt * c_g)
                        + (t - p) * c_t;
                    let np = p + v * h;
                    self.vel[i] = v;
                    self.pos[i] = np;
                    centroid_sum += np;
                }
            } else {
                for (&vi, &[c_v, _, c_t]) in
                    self.mesh.dynamic_verts.iter().zip(self.dyn_predict.iter())
                {
                    let i = vi as usize;
                    let p = self.pos[i];
                    self.prev_p[i] = p;
                    let t = self.cur_t[i];
                    let v = (self.vel[i] + acc_h) * c_v + (t - p) * c_t;
                    let np = p + v * h;
                    self.vel[i] = v;
                    self.pos[i] = np;
                    centroid_sum += np;
                }
            }
            let centroid = centroid_sum * inv_n;

            // B. Substep constraint solver:
            // - Edge stretch runs `solver_passes` times (first pass overwrites `edge_lambda`).
            // - Pre-baked 3-color bend, external colliders, and fused squeeze + volume pressure
            //   run at most once per substep.
            for pass in 0..pass_n {
                self.solve_edges(pass == 0);
                if has_self_contacts {
                    self.solve_self_contact_positions();
                }
            }
            if sub_n < 4 || (sub & 1) == 0 {
                self.solve_bends_3color();
            }
            if has_colliders {
                self.solve_external_colliders(input.colliders, h, friction_damp, bounce);
            }
            if has_volume && (sub + 1 < sub_n || self.config.smoothing_passes == 0) {
                last_vol = self.solve_volume_and_squeeze(
                    centroid,
                    vol_alpha,
                    true,
                    has_squeeze && sub == sub_n - 1,
                );
            }

            // C. Derive post-constraint velocities (dynamic verts only) & self-collision impulse.
            for &vi in &self.mesh.dynamic_verts {
                let i = vi as usize;
                self.vel[i] = (self.pos[i] - self.prev_p[i]) * inv_h;
            }
            if has_self_contacts {
                self.solve_self_contact_velocities(friction_damp);
            }

            // D. CFL-safe membrane wave update (`Wiggy Return Wave`), skipped when calm.
            if self.has_membrane_wave && self.config.ripple_amp > 1.0e-5 {
                self.step_membrane_wave(h);
            }

            // E. Max-distance leash & bounce reflection (dynamic verts only).
            self.enforce_max_distance_leash(targets_moved, frac, max_dist, bounce, max_reach_sq);
        }

        // F. Delta-only Wiggy Corrective Smooth (preserves sharp rest anatomy!),
        //    followed by final substep's squeeze + volume projection.
        if self.config.smoothing_passes > 0 {
            self.apply_corrective_smooth();
            if has_volume {
                let centroid = self.compute_centroid();
                last_vol = self.solve_volume_and_squeeze(centroid, vol_alpha, true, has_squeeze);
            }
        }

        // Fused end-of-step `max_d_sq` + AABB over dynamic vertices + O(1) target swap.
        let mut max_d_sq = 0.0_f32;
        let mut bb_min = self.pinned_aabb_min;
        let mut bb_max = self.pinned_aabb_max;
        for &vi in &self.mesh.dynamic_verts {
            let i = vi as usize;
            let p = self.pos[i];
            bb_min = bb_min.min(p);
            bb_max = bb_max.max(p);
            let d2 = (p - self.cur_t[i]).length_squared();
            if d2 > max_d_sq {
                max_d_sq = d2;
            }
        }
        core::mem::swap(&mut self.prev_t, &mut self.cur_t);
        self.aabb_min = Vec3::from(bb_min);
        self.aabb_max = Vec3::from(bb_max);
        self.cached_max_disp_mm = max_d_sq.sqrt() * 1000.0;
        self.current_volume = if has_volume && (has_colliders || max_d_sq > 1.0e-5) {
            self.compute_signed_volume()
        } else {
            last_vol
        };
        self.write_outputs(out_positions, true);
        self.build_telemetry_cached(false)
    }

    /// Zero-`sqrt`/zero-`div` SIMD `Vec3A` XPBD stretch solver for normal strain
    /// (`0.45..1.7 * L_0²`), falling back to exact `sqrt` only on extreme deformation.
    #[inline]
    fn solve_edges(&mut self, first_pass: bool) {
        let pos = &mut self.pos;
        let edges = &self.edge_hot;
        let lambdas = &mut self.edge_lambda;
        if first_pass {
            for (e, lambda) in edges.iter().zip(lambdas.iter_mut()) {
                let ia = e.a as usize;
                let ib = e.b as usize;
                let pa = pos[ia];
                let pb = pos[ib];
                let d = pb - pa;
                let len_sq = d.length_squared();
                if (len_sq - 1.075 * e.l0_sq).abs() <= 0.625 * e.l0_sq {
                    let dl = (e.l0_sq - len_sq) * e.c_err;
                    *lambda = dl;
                    pos[ia] = pa - d * (dl * e.wa_l);
                    pos[ib] = pb + d * (dl * e.wb_l);
                } else if len_sq > 1.0e-16 {
                    let len = len_sq.sqrt();
                    let l0 = e.l0_sq * e.inv_l0;
                    let inv_denom = e.c_err * (2.0 * l0);
                    let dl = (l0 - len) * inv_denom;
                    *lambda = dl;
                    let s_rel = dl * (l0 / len);
                    pos[ia] = pa - d * (s_rel * e.wa_l);
                    pos[ib] = pb + d * (s_rel * e.wb_l);
                } else {
                    *lambda = 0.0;
                }
            }
        } else {
            for (e, lambda) in edges.iter().zip(lambdas.iter_mut()) {
                let ia = e.a as usize;
                let ib = e.b as usize;
                let pa = pos[ia];
                let pb = pos[ib];
                let d = pb - pa;
                let len_sq = d.length_squared();
                let lam = *lambda;
                if (len_sq - 1.075 * e.l0_sq).abs() <= 0.625 * e.l0_sq {
                    let dl = (e.l0_sq - len_sq) * e.c_err - e.c_lam * lam;
                    *lambda = lam + dl;
                    pos[ia] = pa - d * (dl * e.wa_l);
                    pos[ib] = pb + d * (dl * e.wb_l);
                } else if len_sq > 1.0e-16 {
                    let len = len_sq.sqrt();
                    let l0 = e.l0_sq * e.inv_l0;
                    let inv_denom = e.c_err * (2.0 * l0);
                    let dl = (l0 - len) * inv_denom - e.c_lam * lam;
                    *lambda = lam + dl;
                    let s_rel = dl * (l0 / len);
                    pos[ia] = pa - d * (s_rel * e.wa_l);
                    pos[ib] = pb + d * (s_rel * e.wb_l);
                }
            }
        }
    }

    /// Pre-baked 3-color rotation-invariant isometric opposite-vertex bend solver
    /// (`|p3 - p2| = d_0`), zero `fdiv` / zero `fsqrt` on normal strain.
    #[inline]
    fn solve_bends_3color(&mut self) {
        let pos = &mut self.pos;
        for h in &self.bend_hot {
            let ia = h.a as usize;
            let ib = h.b as usize;
            let pa = pos[ia];
            let pb = pos[ib];
            let d = pb - pa;
            let len_sq = d.length_squared();
            if (len_sq - 1.075 * h.l0_sq).abs() <= 0.625 * h.l0_sq {
                let err = h.l0_sq - len_sq;
                pos[ia] = pa - d * (err * h.k_a);
                pos[ib] = pb + d * (err * h.k_b);
            } else if len_sq > 1.0e-16 {
                let len = len_sq.sqrt();
                let s = (h.l0 - len) / len;
                pos[ia] = pa - d * (s * h.inv_d_wa);
                pos[ib] = pb + d * (s * h.inv_d_wb);
            }
        }
    }

    #[inline]
    fn compute_centroid(&self) -> Vec3A {
        let n = self.mesh.vertex_count;
        if n == 0 {
            return Vec3A::ZERO;
        }
        let mut sum = self.pinned_pos_sum;
        for &vi in &self.mesh.dynamic_verts {
            sum += self.pos[vi as usize];
        }
        sum * (1.0 / n as f32)
    }

    fn compute_signed_volume(&self) -> f32 {
        if self.mesh.vertex_count == 0 || self.mesh.triangles.is_empty() {
            return 0.0;
        }
        let c = self.compute_centroid();
        let v_scale = self.mesh.volume_sign * (1.0 / 6.0);
        let mut vol = self.pinned_vol_const - c.dot(self.pinned_vol_area_vec);
        let pos = &self.pos;
        let mut active_acc = 0.0_f32;
        for &[i0, i1, i2] in &self.mesh.active_tris {
            let p0 = pos[i0 as usize];
            let p1 = pos[i1 as usize];
            let p2 = pos[i2 as usize];
            active_acc += (p0 - c).dot((p1 - p0).cross(p2 - p0));
        }
        vol += active_acc * v_scale;
        vol
    }

    /// Fused `Wiggy Squeeze` + open-ended hydrostatic volume preservation using SIMD `Vec3A`,
    /// iterating only `active_tris` and adding `pinned_tris` in O(1) via `A - c · B`.
    #[inline]
    fn solve_volume_and_squeeze(
        &mut self,
        centroid: Vec3A,
        vol_alpha: f32,
        update_inflation: bool,
        do_squeeze: bool,
    ) -> f32 {
        let v0 = self.mesh.rest_volume;
        if self.mesh.vertex_count == 0
            || self.config.pressure <= 1.0e-4
            || v0 <= MIN_ABS_VOL
            || !vol_alpha.is_finite()
        {
            return v0;
        }
        self.vol_g.fill(Vec3A::ZERO);
        if do_squeeze {
            self.sqz.fill(Vec3A::ZERO);
        }
        let v_sign = self.mesh.volume_sign;
        let v_scale = v_sign * (1.0 / 6.0);
        let sqz_strength = self.config.squeeze_strength;
        let mut vol_raw = 0.0_f32;

        let pos = &self.pos;
        let vol_g = &mut self.vol_g;
        let sqz = &mut self.sqz;

        // Hoist `v_scale` out of the triangle loop (eliminates 3 vector multiplies per active tri).
        if do_squeeze {
            for (&[i0, i1, i2], &[a_rest, four_a_rest_sq, sqrt_a_k]) in self
                .mesh
                .active_tris
                .iter()
                .zip(self.mesh.active_tri_squeeze.iter())
            {
                let i0 = i0 as usize;
                let i1 = i1 as usize;
                let i2 = i2 as usize;
                let r0 = pos[i0] - centroid;
                let r1 = pos[i1] - centroid;
                let r2 = pos[i2] - centroid;
                let g0 = r1.cross(r2);
                let g1 = r2.cross(r0);
                let g2 = r0.cross(r1);

                vol_raw += r0.dot(g0);
                vol_g[i0] += g0;
                vol_g[i1] += g1;
                vol_g[i2] += g2;

                // `g0 + g1 + g2 == (p1 - p0) x (p2 - p0)`.
                let n_tri = g0 + g1 + g2;
                let area2_sq = n_tri.length_squared();
                if a_rest > 1.0e-12 && area2_sq < four_a_rest_sq && area2_sq > 1.0e-20 {
                    let area2 = area2_sq.sqrt();
                    let ratio = ((0.5 * area2) / a_rest).max(0.2);
                    let mag = (1.0 - ratio).min(0.65) * sqz_strength * sqrt_a_k * v_sign / area2;
                    let off = n_tri * mag;
                    sqz[i0] += off;
                    sqz[i1] += off;
                    sqz[i2] += off;
                }
            }
        } else {
            for &[i0, i1, i2] in &self.mesh.active_tris {
                let i0 = i0 as usize;
                let i1 = i1 as usize;
                let i2 = i2 as usize;
                let r0 = pos[i0] - centroid;
                let r1 = pos[i1] - centroid;
                let r2 = pos[i2] - centroid;
                let g0 = r1.cross(r2);
                let g1 = r2.cross(r0);
                let g2 = r0.cross(r1);

                vol_raw += r0.dot(g0);
                vol_g[i0] += g0;
                vol_g[i1] += g1;
                vol_g[i2] += g2;
            }
        }

        let mut vol_acc =
            vol_raw * v_scale + (self.pinned_vol_const - centroid.dot(self.pinned_vol_area_vec));
        let mut sum_wg2_raw = 0.0_f32;
        if do_squeeze {
            let max_bulge = self.config.max_distance_m * 0.15;
            let max_bulge_sq = max_bulge * max_bulge;
            let mut d_vol_raw = 0.0_f32;
            for &vi in &self.mesh.dynamic_verts {
                let i = vi as usize;
                let g = self.vol_g[i];
                let s = self.sqz[i];
                let sq = s.length_squared();
                if sq > 0.0 {
                    let s_clamped = if sq > max_bulge_sq {
                        s * (max_bulge / sq.sqrt())
                    } else {
                        s
                    };
                    self.pos[i] += s_clamped;
                    d_vol_raw += s_clamped.dot(g);
                }
                sum_wg2_raw += self.inv_mass[i] * g.length_squared();
            }
            vol_acc += d_vol_raw * v_scale;
        } else {
            for &vi in &self.mesh.dynamic_verts {
                let i = vi as usize;
                sum_wg2_raw += self.inv_mass[i] * self.vol_g[i].length_squared();
            }
        }
        let sum_wg2 = sum_wg2_raw * (1.0 / 36.0);

        // Open-ended hydrostatic pressure ratio `r` + persistent `inflation` accumulator.
        let r = (v0 / vol_acc.abs().max(MIN_ABS_VOL)).max(MIN_PRESSURE_RATIO);
        if update_inflation {
            let deficit = ((v0 - vol_acc) / v0).max(0.0);
            self.inflation =
                (self.inflation * INFLATION_LEAK_PER_SUBSTEP + deficit * 0.04).clamp(0.0, 1.5);
        }

        if sum_wg2 <= 1.0e-18 {
            return vol_acc;
        }
        let boost = (r.min(4.0) - 1.0).max(0.0) * 0.002 * self.inflation;
        let c = (vol_acc - v0) - v0 * boost;
        let dl = -c / (sum_wg2 + vol_alpha);
        let dl_scaled = dl * v_scale;
        for &vi in &self.mesh.dynamic_verts {
            let i = vi as usize;
            self.pos[i] += self.vol_g[i] * (dl_scaled * self.inv_mass[i]);
        }
        vol_acc + dl * sum_wg2
    }

    /// Insertion-sorts `sap_order` along `axis` (`0 = X, 1 = Y, 2 = Z`; O(N) for coherent motion, 0 alloc).
    fn sort_sap_axis(&mut self, axis: u8, pack_flags: bool) {
        let n = self.sap_order.len();
        let pos = &self.pos;
        if self.sap_sorted_axis != axis {
            self.sap_sorted_axis = axis;
        }
        match axis {
            1 => {
                for k in 1..n {
                    let idx = self.sap_order[k];
                    let key = pos[idx as usize].y;
                    let mut j = k;
                    while j > 0 {
                        let prev = self.sap_order[j - 1];
                        if pos[prev as usize].y <= key {
                            break;
                        }
                        self.sap_order[j] = prev;
                        j -= 1;
                    }
                    self.sap_order[j] = idx;
                }
                for (k, &idx) in self.sap_order.iter().enumerate() {
                    let i = idx as usize;
                    let p = pos[i];
                    let w = self.inv_mass[i];
                    self.sap_x[k] = p.y;
                    self.sap_pos[k] = [p.y, p.x, p.z, w];
                    if pack_flags {
                        self.sap_flags[k] = self.sap_moved[i]
                            | ((self.mesh.sb_rest_in[i] as u8) << 1)
                            | (((w > 0.0) as u8) << 2);
                    }
                }
            }
            2 => {
                for k in 1..n {
                    let idx = self.sap_order[k];
                    let key = pos[idx as usize].z;
                    let mut j = k;
                    while j > 0 {
                        let prev = self.sap_order[j - 1];
                        if pos[prev as usize].z <= key {
                            break;
                        }
                        self.sap_order[j] = prev;
                        j -= 1;
                    }
                    self.sap_order[j] = idx;
                }
                for (k, &idx) in self.sap_order.iter().enumerate() {
                    let i = idx as usize;
                    let p = pos[i];
                    let w = self.inv_mass[i];
                    self.sap_x[k] = p.z;
                    self.sap_pos[k] = [p.z, p.x, p.y, w];
                    if pack_flags {
                        self.sap_flags[k] = self.sap_moved[i]
                            | ((self.mesh.sb_rest_in[i] as u8) << 1)
                            | (((w > 0.0) as u8) << 2);
                    }
                }
            }
            _ => {
                for k in 1..n {
                    let idx = self.sap_order[k];
                    let key = pos[idx as usize].x;
                    let mut j = k;
                    while j > 0 {
                        let prev = self.sap_order[j - 1];
                        if pos[prev as usize].x <= key {
                            break;
                        }
                        self.sap_order[j] = prev;
                        j -= 1;
                    }
                    self.sap_order[j] = idx;
                }
                for (k, &idx) in self.sap_order.iter().enumerate() {
                    let i = idx as usize;
                    let p = pos[i];
                    let w = self.inv_mass[i];
                    self.sap_x[k] = p.x;
                    self.sap_pos[k] = [p.x, p.y, p.z, w];
                    if pack_flags {
                        self.sap_flags[k] = self.sap_moved[i]
                            | ((self.mesh.sb_rest_in[i] as u8) << 1)
                            | (((w > 0.0) as u8) << 2);
                    }
                }
            }
        }
    }

    /// Temporally coherent principal-axis 1D Sweep-and-Prune self-collision broadphase
    /// (0 alloc, L1-resident packed `sap_pos` + `sap_flags`, forward-only single-visit
    /// sweep when > 25% of vertices moved).
    fn detect_self_contacts_sap(&mut self) {
        self.contacts.clear();
        let n = self.mesh.vertex_count;
        if n < 4 {
            return;
        }
        let move_thresh = self.mesh.contact_radius * 0.125;
        let move_thresh_sq = move_thresh * move_thresh;
        let mut moved_count = 0_usize;
        let rest_pos = &self.mesh.rest_pos_a;
        for i in 0..n {
            let m = (self.pos[i] - rest_pos[i]).length_squared() > move_thresh_sq;
            self.sap_moved[i] = m as u8;
            moved_count += m as usize;
        }
        if moved_count == 0 {
            return;
        }
        self.sort_sap_axis(self.mesh.sap_axis, true);
        let max_contacts = self.contacts.capacity();
        let min_dist = self.mesh.contact_radius * 2.0;
        let min_dist_sq = min_dist * min_dist;
        let sap_order = &self.sap_order;
        let sap_pos = &self.sap_pos;
        let sap_x = &self.sap_x;
        let sap_flags = &self.sap_flags;

        if moved_count * 4 > n {
            // Broad-motion fast path: single forward-only sweep visits every close pair ONCE
            // with 100% linear L1 streaming (zero backward walk, zero duplicate checks).
            for a_k in 0..n {
                let fa = sap_flags[a_k];
                if (fa & 2) != 0 {
                    continue;
                }
                if self.contacts.len() >= max_contacts {
                    break;
                }
                let pa = sap_pos[a_k];
                let x_hi = pa[0] + min_dist;
                for b_k in (a_k + 1)..n {
                    let pb = sap_pos[b_k];
                    if pb[0] > x_hi {
                        break;
                    }
                    let fb = sap_flags[b_k];
                    if ((fa | fb) & 1) == 0 || (fb & 2) != 0 || ((fa | fb) & 4) == 0 {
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
                    let ia = sap_order[a_k] as usize;
                    let ib = sap_order[b_k] as usize;
                    let (lo, hi) = if ia < ib {
                        (ia as u32, ib as u32)
                    } else {
                        (ib as u32, ia as u32)
                    };
                    if self.mesh.are_adjacent(lo, hi) || self.mesh.is_rest_overlap_pair(lo, hi) {
                        continue;
                    }
                    let r_w = self.pos[ib] - self.pos[ia];
                    let inv_d = 1.0 / d_sq.sqrt();
                    let n_w = r_w * inv_d;
                    let v_n_in = (self.vel[ib] - self.vel[ia]).dot(n_w);
                    self.contacts.push(SelfContact {
                        a: ia as u32,
                        b: ib as u32,
                        nx: n_w.x,
                        ny: n_w.y,
                        nz: n_w.z,
                        v_n_in,
                    });
                    if self.contacts.len() >= max_contacts {
                        break;
                    }
                }
            }
        } else {
            // Localized-poke fast path: only iterate moved vertices.
            for a_k in 0..n {
                let fa = sap_flags[a_k];
                if (fa & 1) == 0 || (fa & 2) != 0 {
                    continue;
                }
                if self.contacts.len() >= max_contacts {
                    break;
                }
                let pa = sap_pos[a_k];
                let x_lo = pa[0] - min_dist;
                let x_hi = pa[0] + min_dist;
                let mut b_start = a_k;
                while b_start > 0 && sap_x[b_start - 1] >= x_lo {
                    b_start -= 1;
                }
                for b_k in b_start..n {
                    let pb = sap_pos[b_k];
                    if pb[0] > x_hi {
                        break;
                    }
                    if b_k == a_k {
                        continue;
                    }
                    let fb = sap_flags[b_k];
                    if (fb & 2) != 0 || ((fa | fb) & 4) == 0 {
                        continue;
                    }
                    if (fb & 1) != 0 && b_k < a_k {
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
                    let ia = sap_order[a_k] as usize;
                    let ib = sap_order[b_k] as usize;
                    let (lo, hi) = if ia < ib {
                        (ia as u32, ib as u32)
                    } else {
                        (ib as u32, ia as u32)
                    };
                    if self.mesh.are_adjacent(lo, hi) || self.mesh.is_rest_overlap_pair(lo, hi) {
                        continue;
                    }
                    let r_w = self.pos[ib] - self.pos[ia];
                    let inv_d = 1.0 / d_sq.sqrt();
                    let n_w = r_w * inv_d;
                    let v_n_in = (self.vel[ib] - self.vel[ia]).dot(n_w);
                    self.contacts.push(SelfContact {
                        a: ia as u32,
                        b: ib as u32,
                        nx: n_w.x,
                        ny: n_w.y,
                        nz: n_w.z,
                        v_n_in,
                    });
                    if self.contacts.len() >= max_contacts {
                        break;
                    }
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
            let wa = self.inv_mass[ia];
            let wb = self.inv_mass[ib];
            let w_sum = wa + wb;
            if w_sum == 0.0 {
                continue;
            }
            let pa = self.pos[ia];
            let pb = self.pos[ib];
            let r = pb - pa;
            let d_sq = r.length_squared();
            if d_sq >= min_dist_sq || d_sq <= 1.0e-14 {
                continue;
            }
            let dist = d_sq.sqrt();
            let n = r * (1.0 / dist);
            let inv_w = (min_dist - dist) / w_sum;
            self.pos[ia] = pa - n * (wa * inv_w);
            self.pos[ib] = pb + n * (wb * inv_w);
            c.nx = n.x;
            c.ny = n.y;
            c.nz = n.z;
        }
    }

    /// Energy-free depenetration (`v_n_out = min(max(v_n, 0), max(v_n_in, 0))`)
    /// plus exponential tangential friction (`exp(-friction * h * 60)`).
    fn solve_self_contact_velocities(&mut self, friction_damp: f32) {
        let mut emit_wave = false;
        let mut hit_center = Vec3::ZERO;
        let mut hit_normal = Vec3::Y;
        let mut hit_speed = 0.0_f32;
        let f_m1 = friction_damp - 1.0;

        for c in &self.contacts {
            let ia = c.a as usize;
            let ib = c.b as usize;
            let wa = self.inv_mass[ia];
            let wb = self.inv_mass[ib];
            let w_sum = wa + wb;
            if w_sum == 0.0 {
                continue;
            }
            let n = Vec3A::new(c.nx, c.ny, c.nz);
            let va = self.vel[ia];
            let vb = self.vel[ib];
            let vr = vb - va;
            let v_n = vr.dot(n);
            let v_n_out = v_n.max(0.0).min(c.v_n_in.max(0.0));
            let dvn = v_n_out - v_n;
            let dv = n * dvn + (vr - n * v_n) * f_m1;
            let inv_ws = 1.0 / w_sum;
            self.vel[ia] = va - dv * (wa * inv_ws);
            self.vel[ib] = vb + dv * (wb * inv_ws);

            let closing = -c.v_n_in;
            if closing > PRESS_SPEED_DEADZONE_MPS && closing > hit_speed {
                hit_speed = closing;
                emit_wave = true;
                hit_center = Vec3::from((self.pos[ia] + self.pos[ib]) * 0.5);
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
                    let c = Vec3A::from(center);
                    let r = radius + pad;
                    let r_sq = r * r;
                    for &vi in &self.mesh.dynamic_verts {
                        let i = vi as usize;
                        let p = self.pos[i];
                        let d_vec = p - c;
                        let d_sq = d_vec.length_squared();
                        if d_sq < r_sq {
                            let (n, pen) = if d_sq > 1.0e-14 {
                                let d = d_sq.sqrt();
                                (d_vec * (1.0 / d), r - d)
                            } else {
                                (Vec3A::Y, r)
                            };
                            let v_n_in = (p - self.prev_p[i]).dot(n) * inv_h;
                            let np = p + n * pen;
                            self.pos[i] = np;
                            let vv = self.vel[i];
                            let v_dot = vv.dot(n);
                            let vn_out = if v_n_in < 0.0 {
                                (-v_n_in) * bounce * 0.25
                            } else {
                                0.0
                            };
                            self.vel[i] = n * vn_out + (vv - n * v_dot) * friction_damp;
                            if -v_n_in > PRESS_SPEED_DEADZONE_MPS && -v_n_in > emit_speed {
                                emit_speed = -v_n_in;
                                emit_center = Vec3::from(np);
                                emit_normal = Vec3::from(-n);
                            }
                        }
                    }
                }
                SoftCollider::Capsule { a, b, radius } => {
                    if !a.is_finite() || !b.is_finite() || !radius.is_finite() || radius <= 0.0 {
                        continue;
                    }
                    let a_a = Vec3A::from(a);
                    let ab = Vec3A::from(b) - a_a;
                    let ab_sq = ab.length_squared();
                    let inv_ab_sq = if ab_sq > 1.0e-12 { 1.0 / ab_sq } else { 0.0 };
                    let r = radius + pad;
                    let r_sq = r * r;
                    for &vi in &self.mesh.dynamic_verts {
                        let i = vi as usize;
                        let p = self.pos[i];
                        let t = ((p - a_a).dot(ab) * inv_ab_sq).clamp(0.0, 1.0);
                        let q = a_a + ab * t;
                        let d_vec = p - q;
                        let d_sq = d_vec.length_squared();
                        if d_sq < r_sq {
                            let (n, pen) = if d_sq > 1.0e-14 {
                                let d = d_sq.sqrt();
                                (d_vec * (1.0 / d), r - d)
                            } else {
                                (Vec3A::Y, r)
                            };
                            let v_n_in = (p - self.prev_p[i]).dot(n) * inv_h;
                            let np = p + n * pen;
                            self.pos[i] = np;
                            let vv = self.vel[i];
                            let v_dot = vv.dot(n);
                            let vn_out = if v_n_in < 0.0 {
                                (-v_n_in) * bounce * 0.25
                            } else {
                                0.0
                            };
                            self.vel[i] = n * vn_out + (vv - n * v_dot) * friction_damp;
                            if -v_n_in > PRESS_SPEED_DEADZONE_MPS && -v_n_in > emit_speed {
                                emit_speed = -v_n_in;
                                emit_center = Vec3::from(np);
                                emit_normal = Vec3::from(-n);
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

    /// CFL-safe explicit membrane wave (`Wiggy Return Wave`), dynamic vertices only.
    fn step_membrane_wave(&mut self, h: f32) {
        let c_wave = (14.0 * h).min(0.45);
        let c2_inv_h = (c_wave * c_wave) / h.max(1.0e-4);
        let damp = (-self.config.wave_decay * h * 4.5).exp().clamp(0.0, 1.0);
        let max_u = self.config.max_distance_m * 0.08 * self.config.ripple_amp;

        let mut max_w = 0.0_f32;
        for &vi in &self.mesh.dynamic_verts {
            let i = vi as usize;
            let inv_deg = self.mesh.inv_adj_deg[i];
            if inv_deg == 0.0 {
                self.wave_next[i] = 0.0;
                continue;
            }
            let start = self.mesh.adj_offsets[i];
            let end = self.mesh.adj_offsets[i + 1];
            let mut sum = 0.0_f32;
            for &nbr in &self.mesh.adj_neighbors[start..end] {
                sum += self.wave_u[nbr as usize];
            }
            let lap = sum * inv_deg - self.wave_u[i];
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
        targets_moved: bool,
        frac: f32,
        max_dist: f32,
        bounce: f32,
        max_reach_sq: f32,
    ) {
        let max_dist_sq = max_dist * max_dist;
        let bounce_k = 1.0 + bounce * 0.5;
        if targets_moved {
            for &vi in &self.mesh.dynamic_verts {
                let i = vi as usize;
                let pt = self.prev_t[i];
                let t = pt + (self.cur_t[i] - pt) * frac;
                let d = self.pos[i] - t;
                let d_sq = d.length_squared();
                if !(d_sq.is_finite() && d_sq < max_reach_sq) {
                    self.pos[i] = t;
                    self.prev_p[i] = t;
                    self.vel[i] = Vec3A::ZERO;
                    self.last_reset_count += 1;
                } else if d_sq > max_dist_sq {
                    let n = d * (1.0 / d_sq.sqrt());
                    self.pos[i] = t + n * max_dist;
                    let vv = self.vel[i];
                    let v_out = vv.dot(n);
                    if v_out > 0.0 {
                        self.vel[i] = vv - n * (bounce_k * v_out);
                    }
                }
            }
        } else {
            for &vi in &self.mesh.dynamic_verts {
                let i = vi as usize;
                let t = self.cur_t[i];
                let d = self.pos[i] - t;
                let d_sq = d.length_squared();
                if !(d_sq.is_finite() && d_sq < max_reach_sq) {
                    self.pos[i] = t;
                    self.prev_p[i] = t;
                    self.vel[i] = Vec3A::ZERO;
                    self.last_reset_count += 1;
                } else if d_sq > max_dist_sq {
                    let n = d * (1.0 / d_sq.sqrt());
                    self.pos[i] = t + n * max_dist;
                    let vv = self.vel[i];
                    let v_out = vv.dot(n);
                    if v_out > 0.0 {
                        self.vel[i] = vv - n * (bounce_k * v_out);
                    }
                }
            }
        }
    }

    /// Delta-only `Wiggy Corrective Smooth` (dynamic vertices only, zero `fdiv`,
    /// pinned deltas remain `Vec3A::ZERO`), preserving sharp rest anatomy verbatim.
    fn apply_corrective_smooth(&mut self) {
        let passes = self.config.smoothing_passes;
        let amount = 0.35_f32;
        for &vi in &self.mesh.dynamic_verts {
            let i = vi as usize;
            self.delta_a[i] = self.pos[i] - self.cur_t[i];
        }
        for _ in 0..passes {
            let adj_offsets = &self.mesh.adj_offsets;
            let adj_neighbors = &self.mesh.adj_neighbors;
            let inv_adj_deg = &self.mesh.inv_adj_deg;
            let delta_a = &self.delta_a;
            let delta_b = &mut self.delta_b;
            for &vi in &self.mesh.dynamic_verts {
                let i = vi as usize;
                let cur = delta_a[i];
                let inv_deg = inv_adj_deg[i];
                if inv_deg == 0.0 {
                    delta_b[i] = cur;
                    continue;
                }
                let start = adj_offsets[i];
                let end = adj_offsets[i + 1];
                let mut sum = Vec3A::ZERO;
                for &nbr in &adj_neighbors[start..end] {
                    sum += delta_a[nbr as usize];
                }
                delta_b[i] = cur + (sum * inv_deg - cur) * amount;
            }
            core::mem::swap(&mut self.delta_a, &mut self.delta_b);
        }
        for &vi in &self.mesh.dynamic_verts {
            let i = vi as usize;
            self.pos[i] = self.cur_t[i] + self.delta_a[i];
        }
    }

    fn recompute_normals(&mut self) {
        self.norm.fill(Vec3A::ZERO);
        let v_sign = self.mesh.volume_sign;
        for &[i0, i1, i2] in &self.mesh.triangles {
            let p0 = self.pos[i0 as usize];
            let p1 = self.pos[i1 as usize];
            let p2 = self.pos[i2 as usize];
            let n = (p1 - p0).cross(p2 - p0) * v_sign;
            self.norm[i0 as usize] += n;
            self.norm[i1 as usize] += n;
            self.norm[i2 as usize] += n;
        }
        for (nm, &rn) in self.norm.iter_mut().zip(&self.mesh.rest_norm_a) {
            let len_sq = nm.length_squared();
            if len_sq > 1.0e-14 {
                *nm *= 1.0 / len_sq.sqrt();
            } else {
                *nm = rn;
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
            for (dst, &src) in out_positions.iter_mut().zip(&self.pos) {
                *dst = Vec3::from(src);
            }
            return;
        }

        // Hoist per-slot ripple wave value & inverse squared radii outside the vertex loop.
        let mut ripple_pre = [(Vec3A::ZERO, 0.0_f32, 0.0_f32, 0.0_f32); RIPPLE_SLOT_COUNT];
        let mut n_ripples = 0_usize;
        if has_ripple {
            for slot in &self.ripples {
                if slot.active {
                    let wv = slot.wave_value();
                    if wv.abs() > 1.0e-6 {
                        let r2 = slot.radius * slot.radius;
                        ripple_pre[n_ripples] = (Vec3A::from(slot.center), wv, 1.0 / r2, r2 * 9.0);
                        n_ripples += 1;
                    }
                }
            }
        }
        let inv_relax = 1.0 / self.config.relax_time_s.max(0.05);
        let mut dent_pre = [(Vec3A::ZERO, Vec3A::Y, 0.0_f32, 0.0_f32, 0.0_f32); DENT_SLOT_COUNT];
        let mut n_dents = 0_usize;
        if has_dent {
            for slot in &self.dents {
                if slot.active {
                    let amp = slot.depth * (-slot.age_s * inv_relax).exp();
                    if amp > 1.0e-6 {
                        let r2 = slot.radius * slot.radius;
                        dent_pre[n_dents] = (
                            Vec3A::from(slot.center),
                            Vec3A::from(slot.normal),
                            amp,
                            1.0 / r2,
                            r2 * 9.0,
                        );
                        n_dents += 1;
                    }
                }
            }
        }
        if n_ripples == 0 && n_dents == 0 && !has_wave_u {
            for (dst, &src) in out_positions.iter_mut().zip(&self.pos) {
                *dst = Vec3::from(src);
            }
            return;
        }
        // Only recompute full-mesh normals when a global membrane wave is active;
        // localized ripples displace smoothly along pre-normalized rest normals.
        if has_wave_u {
            self.recompute_normals();
        }
        let rest_norm = &self.mesh.rest_norm_a;

        // Copy pinned vertices verbatim; evaluate surface waves/ripples/dents on dynamic verts only.
        for &vi in &self.mesh.pinned_verts {
            let i = vi as usize;
            out_positions[i] = Vec3::from(self.pos[i]);
        }
        for &vi in &self.mesh.dynamic_verts {
            let i = vi as usize;
            let mut o = self.pos[i];
            let mut normal_disp = if has_wave_u { self.wave_u[i] } else { 0.0 };
            for &(center, wv, inv_r2, max_d2) in &ripple_pre[..n_ripples] {
                let d2 = (o - center).length_squared();
                if d2 < max_d2 {
                    normal_disp += wv * (-d2 * inv_r2).exp();
                }
            }
            if normal_disp != 0.0 {
                let nm = if has_wave_u {
                    self.norm[i]
                } else {
                    rest_norm[i]
                };
                o += nm * normal_disp;
            }
            for &(center, normal, amp, inv_r2, max_d2) in &dent_pre[..n_dents] {
                let d2 = (o - center).length_squared();
                if d2 < max_d2 {
                    o += normal * (amp * (-d2 * inv_r2).exp());
                }
            }
            out_positions[i] = Vec3::from(o);
        }
    }

    fn recompute_aabb(&mut self) {
        if self.mesh.vertex_count == 0 {
            self.aabb_min = Vec3::ZERO;
            self.aabb_max = Vec3::ZERO;
            return;
        }
        let mut bb_min = if self.pinned_cache_valid {
            self.pinned_aabb_min
        } else {
            Vec3A::splat(f32::INFINITY)
        };
        let mut bb_max = if self.pinned_cache_valid {
            self.pinned_aabb_max
        } else {
            Vec3A::splat(f32::NEG_INFINITY)
        };
        if self.pinned_cache_valid {
            for &vi in &self.mesh.dynamic_verts {
                let p = self.pos[vi as usize];
                bb_min = bb_min.min(p);
                bb_max = bb_max.max(p);
            }
        } else {
            for &p in &self.pos {
                bb_min = bb_min.min(p);
                bb_max = bb_max.max(p);
            }
        }
        self.aabb_min = Vec3::from(bb_min);
        self.aabb_max = Vec3::from(bb_max);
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
    body_a.sort_sap_axis(0, false);
    body_b.sort_sap_axis(0, false);
    let na = body_a.mesh.vertex_count;
    let nb = body_b.mesh.vertex_count;
    let min_dist = contact_dist.max(1.0e-4);
    let min_dist_sq = min_dist * min_dist;
    let friction = 0.5 * (body_a.config.friction + body_b.config.friction);
    let fric_damp = (-friction * 0.25).exp().clamp(0.0, 1.0);
    let f_m1 = fric_damp - 1.0;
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
        let pa = body_a.pos[ia];
        let wa = body_a.inv_mass[ia];
        for b_k in b_start..nb {
            if body_b.sap_x[b_k] > x_hi {
                break;
            }
            let ib = body_b.sap_order[b_k] as usize;
            let wb = body_b.inv_mass[ib];
            let w_sum = wa + wb;
            if w_sum == 0.0 {
                continue;
            }
            let pb = body_b.pos[ib];
            let r = pb - pa;
            if r.y.abs() >= min_dist || r.z.abs() >= min_dist {
                continue;
            }
            let d_sq = r.length_squared();
            if d_sq >= min_dist_sq || d_sq <= 1.0e-14 {
                continue;
            }
            let dist = d_sq.sqrt();
            let pen = min_dist - dist;
            let n = r * (1.0 / dist);
            let inv_ws = 1.0 / w_sum;
            let sa = wa * inv_ws;
            let sb = wb * inv_ws;
            body_a.pos[ia] -= n * (pen * sa);
            body_b.pos[ib] += n * (pen * sb);

            let va = body_a.vel[ia];
            let vb = body_b.vel[ib];
            let vr = vb - va;
            let v_n = vr.dot(n);
            let dvn = v_n.max(0.0) - v_n;
            let dv = n * dvn + (vr - n * v_n) * f_m1;
            body_a.vel[ia] = va - dv * sa;
            body_b.vel[ib] = vb + dv * sb;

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
    let a_a = Vec3A::from(a);
    let ab = Vec3A::from(b) - a_a;
    let ab_sq = ab.length_squared();
    let inv_ab_sq = if ab_sq > 1.0e-12 { 1.0 / ab_sq } else { 0.0 };
    let r_sq = r * r;
    let mut acc_r = Vec3A::ZERO;
    let mut hits = 0_u32;

    for &vi in &mover.mesh.dynamic_verts {
        let i = vi as usize;
        let p = mover.pos[i];
        let t = ((p - a_a).dot(ab) * inv_ab_sq).clamp(0.0, 1.0);
        let q = a_a + ab * t;
        let d_vec = p - q;
        let d_sq = d_vec.length_squared();
        if d_sq < r_sq && d_sq > 1.0e-14 {
            let d = d_sq.sqrt();
            let pen = r - d;
            let n = d_vec * (1.0 / d);
            mover.pos[i] = p + n * (pen * mover_share);
            acc_r -= n * (pen * other_share);
            mover.sleeping = false;
            hits += 1;
        }
    }

    if hits > 0 {
        let s = acc_r * (1.0 / hits as f32);
        for &vi in &other.mesh.dynamic_verts {
            other.pos[vi as usize] += s;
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
