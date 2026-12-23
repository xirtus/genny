// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Bilateral superficial muscle proxies: 43 pairs (86 unilateral groups) with
//! landmark-anchored origin / insertion attachments, lofted closed muscle
//! bellies, tendon-weighted ends, per-group pins, and 3 internal fibre
//! polylines per group.
//!
//! All muscle definitions below are an original hand-written table. Every
//! origin/insertion refers to [`LandmarkId`] from our own landmark vocabulary;
//! radii are metres at the 1.75 m balanced default and scale with stature,
//! muscle mass and a small deterministic seed jitter.

use crate::AnatomyError;
use crate::dna::AnatomyDna;
use crate::landmarks::LandmarkId;
use crate::math::*;
use crate::skeleton::{Metrics, SkeletonBuild, side_sign};
use crate::soa::{
    Attachment, FIBER_CENTERLINE, Fiber, KIND_INSERTION, KIND_ORIGIN, MUSCLE_FLAG_BIPENNATE_PROXY,
    MUSCLE_FLAG_DEEP, MUSCLE_FLAG_SUPERFICIAL, MUSCLE_FLAG_TENDONS_BOTH_ENDS, MUSCLE_VERTEX_CAP,
    MUSCLE_VERTEX_INSERTION_SIDE, MUSCLE_VERTEX_ORIGIN_SIDE, MUSCLE_VERTEX_PINNED,
    MUSCLE_VERTEX_TENDON, MuscleGroup, MuscleVertex, Pin, SIDE_LEFT, SIDE_RIGHT, pack_fixed_name,
};

const SUPER: u32 = MUSCLE_FLAG_SUPERFICIAL | MUSCLE_FLAG_TENDONS_BOTH_ENDS;
const DEEP: u32 = MUSCLE_FLAG_DEEP | MUSCLE_FLAG_TENDONS_BOTH_ENDS;

pub(crate) struct MuscleSpec {
    pub name: &'static str,
    pub origin: LandmarkId,
    pub insertion: LandmarkId,
    /// Quadratic-Bezier control offset in stature units. x is scaled by the
    /// side sign (+ outward), y and z are world offsets.
    pub bow: [f32; 3],
    /// Belly radius at the 1.75 m balanced default (metres).
    pub radius_m: f32,
    pub stress_kpa: f32,
    pub tendon_fraction: f32,
    pub skin_weight: f32,
    pub flags: u32,
}

use LandmarkId::*;

/// 43 bilateral muscle pairs = 86 unilateral [`MuscleGroup`] rows.
pub(crate) const MUSCLE_SPECS: [MuscleSpec; 43] = [
    MuscleSpec { name: "sternocleidomastoid", origin: ClavicleMedial, insertion: MastoidProcess, bow: [0.012, 0.0, 0.020], radius_m: 0.014, stress_kpa: 260.0, tendon_fraction: 0.22, skin_weight: 0.55, flags: SUPER },
    MuscleSpec { name: "trapezius_upper", origin: NuchalLine, insertion: ClavicleLateralThird, bow: [0.025, 0.020, -0.005], radius_m: 0.024, stress_kpa: 300.0, tendon_fraction: 0.16, skin_weight: 0.80, flags: SUPER },
    MuscleSpec { name: "trapezius_lower", origin: ThoracicSpineLower, insertion: ScapulaSpine, bow: [0.020, 0.010, -0.015], radius_m: 0.028, stress_kpa: 300.0, tendon_fraction: 0.16, skin_weight: 0.80, flags: SUPER },
    MuscleSpec { name: "deltoid_anterior", origin: ClavicleLateralThird, insertion: DeltoidTuberosity, bow: [0.010, 0.020, 0.008], radius_m: 0.026, stress_kpa: 320.0, tendon_fraction: 0.15, skin_weight: 0.90, flags: SUPER },
    MuscleSpec { name: "deltoid_lateral", origin: Acromion, insertion: DeltoidTuberosity, bow: [0.012, 0.018, 0.0], radius_m: 0.028, stress_kpa: 320.0, tendon_fraction: 0.15, skin_weight: 0.90, flags: SUPER | MUSCLE_FLAG_BIPENNATE_PROXY },
    MuscleSpec { name: "deltoid_posterior", origin: ScapulaSpine, insertion: DeltoidTuberosity, bow: [0.012, 0.015, -0.012], radius_m: 0.024, stress_kpa: 300.0, tendon_fraction: 0.16, skin_weight: 0.80, flags: SUPER },
    MuscleSpec { name: "pectoralis_major", origin: SternumBody, insertion: HumerusPectoralCrest, bow: [0.0, 0.0, 0.045], radius_m: 0.038, stress_kpa: 320.0, tendon_fraction: 0.14, skin_weight: 0.90, flags: SUPER },
    MuscleSpec { name: "pectoralis_minor", origin: RibsAnteriorUpper, insertion: CoracoidProcess, bow: [0.0, 0.005, 0.020], radius_m: 0.018, stress_kpa: 260.0, tendon_fraction: 0.18, skin_weight: 0.35, flags: DEEP },
    MuscleSpec { name: "serratus_anterior", origin: RibsLateral, insertion: ScapulaMedialBorder, bow: [0.030, 0.0, 0.0], radius_m: 0.020, stress_kpa: 280.0, tendon_fraction: 0.18, skin_weight: 0.60, flags: SUPER },
    MuscleSpec { name: "latissimus_dorsi", origin: LumbarSpine, insertion: HumerusMedialLip, bow: [0.075, -0.020, 0.010], radius_m: 0.045, stress_kpa: 320.0, tendon_fraction: 0.15, skin_weight: 0.85, flags: SUPER },
    MuscleSpec { name: "rhomboid_major", origin: ThoracicSpineUpper, insertion: ScapulaMedialBorder, bow: [0.015, 0.010, -0.018], radius_m: 0.020, stress_kpa: 260.0, tendon_fraction: 0.18, skin_weight: 0.35, flags: DEEP },
    MuscleSpec { name: "teres_major", origin: ScapulaInferiorAngle, insertion: HumerusMedialLip, bow: [0.018, 0.005, -0.018], radius_m: 0.020, stress_kpa: 280.0, tendon_fraction: 0.18, skin_weight: 0.60, flags: SUPER },
    MuscleSpec { name: "infraspinatus", origin: ScapulaSpine, insertion: GreaterTubercleHumerus, bow: [0.020, 0.005, -0.020], radius_m: 0.022, stress_kpa: 280.0, tendon_fraction: 0.18, skin_weight: 0.40, flags: DEEP },
    MuscleSpec { name: "biceps_brachii", origin: CoracoidProcess, insertion: RadialTuberosity, bow: [0.0, 0.008, 0.030], radius_m: 0.025, stress_kpa: 300.0, tendon_fraction: 0.18, skin_weight: 0.85, flags: SUPER },
    MuscleSpec { name: "brachialis", origin: HumerusAnteriorShaft, insertion: UlnarTuberosity, bow: [0.0, 0.0, 0.012], radius_m: 0.018, stress_kpa: 280.0, tendon_fraction: 0.18, skin_weight: 0.35, flags: DEEP },
    MuscleSpec { name: "triceps_brachii", origin: HumerusPosteriorShaft, insertion: Olecranon, bow: [0.0, 0.010, -0.030], radius_m: 0.028, stress_kpa: 320.0, tendon_fraction: 0.16, skin_weight: 0.80, flags: SUPER },
    MuscleSpec { name: "brachioradialis", origin: LateralEpicondyle, insertion: RadialStyloid, bow: [0.0, 0.010, 0.020], radius_m: 0.016, stress_kpa: 260.0, tendon_fraction: 0.20, skin_weight: 0.60, flags: SUPER },
    MuscleSpec { name: "pronator_teres", origin: MedialEpicondyle, insertion: RadiusMidShaft, bow: [0.0, 0.0, 0.020], radius_m: 0.014, stress_kpa: 260.0, tendon_fraction: 0.20, skin_weight: 0.35, flags: DEEP },
    MuscleSpec { name: "flexor_carpi_radialis", origin: MedialEpicondyle, insertion: Metacarpal2Base, bow: [0.0, -0.006, 0.022], radius_m: 0.013, stress_kpa: 250.0, tendon_fraction: 0.22, skin_weight: 0.50, flags: SUPER },
    MuscleSpec { name: "extensor_carpi_radialis_longus", origin: LateralEpicondyle, insertion: Metacarpal3DorsalBase, bow: [0.0, 0.008, 0.020], radius_m: 0.013, stress_kpa: 250.0, tendon_fraction: 0.22, skin_weight: 0.50, flags: SUPER },
    MuscleSpec { name: "rectus_abdominis", origin: PubicCrest, insertion: XiphoidProcess, bow: [0.0, 0.0, 0.028], radius_m: 0.028, stress_kpa: 300.0, tendon_fraction: 0.16, skin_weight: 0.80, flags: SUPER },
    MuscleSpec { name: "external_oblique", origin: RibsLowerLateral, insertion: IliacCrest, bow: [0.022, 0.0, 0.016], radius_m: 0.026, stress_kpa: 280.0, tendon_fraction: 0.18, skin_weight: 0.75, flags: SUPER },
    MuscleSpec { name: "erector_spinae", origin: SacrumDorsum, insertion: ThoracicSpineUpper, bow: [0.022, 0.0, -0.020], radius_m: 0.032, stress_kpa: 300.0, tendon_fraction: 0.18, skin_weight: 0.65, flags: SUPER },
    MuscleSpec { name: "gluteus_maximus", origin: GlutealSurfaceIlium, insertion: FemurGlutealTuberosity, bow: [0.035, -0.010, -0.035], radius_m: 0.048, stress_kpa: 330.0, tendon_fraction: 0.15, skin_weight: 0.90, flags: SUPER },
    MuscleSpec { name: "gluteus_medius", origin: GlutealSurfaceIlium, insertion: GreaterTrochanter, bow: [0.030, 0.010, -0.020], radius_m: 0.032, stress_kpa: 300.0, tendon_fraction: 0.16, skin_weight: 0.70, flags: SUPER },
    MuscleSpec { name: "tensor_fasciae_latae", origin: AnteriorSuperiorIliacSpine, insertion: LateralTibialCondyle, bow: [0.040, 0.0, 0.005], radius_m: 0.022, stress_kpa: 280.0, tendon_fraction: 0.18, skin_weight: 0.70, flags: SUPER },
    MuscleSpec { name: "sartorius", origin: AnteriorSuperiorIliacSpine, insertion: PesAnserinus, bow: [0.012, 0.0, 0.030], radius_m: 0.017, stress_kpa: 260.0, tendon_fraction: 0.22, skin_weight: 0.60, flags: SUPER },
    MuscleSpec { name: "quadriceps_rectus_femoris", origin: AnteriorInferiorIliacSpine, insertion: PatellaBase, bow: [0.0, 0.0, 0.030], radius_m: 0.030, stress_kpa: 320.0, tendon_fraction: 0.16, skin_weight: 0.85, flags: SUPER },
    MuscleSpec { name: "quadriceps_vastus_lateralis", origin: FemurLateralShaft, insertion: PatellaBase, bow: [0.025, 0.0, 0.012], radius_m: 0.032, stress_kpa: 320.0, tendon_fraction: 0.16, skin_weight: 0.80, flags: SUPER },
    MuscleSpec { name: "quadriceps_vastus_medialis", origin: FemurMedialShaft, insertion: PatellaBase, bow: [-0.025, 0.0, 0.012], radius_m: 0.030, stress_kpa: 320.0, tendon_fraction: 0.16, skin_weight: 0.80, flags: SUPER },
    MuscleSpec { name: "quadriceps_vastus_intermedius", origin: FemurAnteriorShaft, insertion: PatellaBase, bow: [0.0, 0.0, 0.008], radius_m: 0.026, stress_kpa: 300.0, tendon_fraction: 0.16, skin_weight: 0.35, flags: DEEP },
    MuscleSpec { name: "adductor_longus", origin: PubicCrest, insertion: LineaAspera, bow: [-0.010, 0.0, 0.012], radius_m: 0.022, stress_kpa: 280.0, tendon_fraction: 0.18, skin_weight: 0.55, flags: SUPER },
    MuscleSpec { name: "gracilis", origin: PubicCrest, insertion: PesAnserinus, bow: [0.010, 0.0, 0.012], radius_m: 0.014, stress_kpa: 250.0, tendon_fraction: 0.22, skin_weight: 0.50, flags: SUPER },
    MuscleSpec { name: "biceps_femoris", origin: IschialTuberosity, insertion: FibularHead, bow: [0.018, 0.0, -0.028], radius_m: 0.028, stress_kpa: 320.0, tendon_fraction: 0.16, skin_weight: 0.80, flags: SUPER },
    MuscleSpec { name: "semitendinosus", origin: IschialTuberosity, insertion: PesAnserinus, bow: [0.010, 0.0, -0.020], radius_m: 0.022, stress_kpa: 300.0, tendon_fraction: 0.18, skin_weight: 0.70, flags: SUPER },
    MuscleSpec { name: "semimembranosus", origin: IschialTuberosity, insertion: MedialTibialCondyle, bow: [0.0, 0.0, -0.030], radius_m: 0.026, stress_kpa: 310.0, tendon_fraction: 0.16, skin_weight: 0.75, flags: SUPER },
    MuscleSpec { name: "gastrocnemius_medialis", origin: FemurMedialCondyle, insertion: CalcanealTuberosity, bow: [-0.010, 0.0, -0.035], radius_m: 0.028, stress_kpa: 320.0, tendon_fraction: 0.20, skin_weight: 0.80, flags: SUPER },
    MuscleSpec { name: "gastrocnemius_lateralis", origin: FemurLateralCondyle, insertion: CalcanealTuberosity, bow: [0.010, 0.0, -0.035], radius_m: 0.026, stress_kpa: 320.0, tendon_fraction: 0.20, skin_weight: 0.75, flags: SUPER },
    MuscleSpec { name: "soleus", origin: TibiaPosteriorProximal, insertion: CalcanealTuberosity, bow: [0.0, 0.0, -0.020], radius_m: 0.026, stress_kpa: 320.0, tendon_fraction: 0.20, skin_weight: 0.50, flags: SUPER },
    MuscleSpec { name: "tibialis_anterior", origin: TibiaLateralShaft, insertion: MedialCuneiform, bow: [0.0, 0.0, 0.020], radius_m: 0.016, stress_kpa: 260.0, tendon_fraction: 0.22, skin_weight: 0.65, flags: SUPER },
    MuscleSpec { name: "fibularis_longus", origin: FibulaLateralShaft, insertion: FirstMetatarsalBase, bow: [0.015, 0.0, 0.010], radius_m: 0.015, stress_kpa: 260.0, tendon_fraction: 0.20, skin_weight: 0.55, flags: SUPER },
    MuscleSpec { name: "fibularis_brevis", origin: FibulaDistalShaft, insertion: FifthMetatarsalBase, bow: [0.012, 0.0, 0.005], radius_m: 0.013, stress_kpa: 250.0, tendon_fraction: 0.20, skin_weight: 0.50, flags: SUPER },
    MuscleSpec { name: "extensor_digitorum_longus", origin: LateralTibialCondyle, insertion: ToesDistalDorsal, bow: [0.0, 0.0, 0.020], radius_m: 0.016, stress_kpa: 250.0, tendon_fraction: 0.22, skin_weight: 0.55, flags: SUPER },
];

pub(crate) struct MuscleBuild {
    pub muscle_pair_names: Vec<[u8; 32]>,
    pub muscle_groups: Vec<MuscleGroup>,
    pub muscle_vertices: Vec<MuscleVertex>,
    pub muscle_triangles: Vec<[u32; 3]>,
    pub muscle_fibers: Vec<Fiber>,
    pub fiber_points: Vec<[f32; 4]>,
    pub fiber_directions: Vec<[f32; 4]>,
    pub attachments: Vec<Attachment>,
    pub pins: Vec<Pin>,
}

const RINGS: usize = 5;
const SEG: usize = 8;
const FIBER_POINTS: usize = 7;

fn bezier(a: V3, c: V3, b: V3, t: f32) -> V3 {
    let u = 1.0 - t;
    add(add(mul(a, u * u), mul(c, 2.0 * u * t)), mul(b, t * t))
}

fn bezier_tangent(a: V3, c: V3, b: V3, t: f32) -> V3 {
    let u = 1.0 - t;
    add(mul(sub(c, a), 2.0 * u), mul(sub(b, c), 2.0 * t))
}

fn frame(tangent: V3) -> (V3, V3) {
    let t = normalize_or(tangent, [1.0, 0.0, 0.0]);
    let reference = if t[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let u = normalize_or(cross(t, reference), [1.0, 0.0, 0.0]);
    let v = cross(t, u);
    (u, v)
}

pub(crate) fn build_muscles(
    m: &Metrics,
    skel: &SkeletonBuild,
    dna: &AnatomyDna,
) -> Result<MuscleBuild, AnatomyError> {
    let pair_count = MUSCLE_SPECS.len();
    let mut muscle_pair_names = Vec::with_capacity(pair_count);
    for spec in &MUSCLE_SPECS {
        muscle_pair_names.push(pack_fixed_name(spec.name));
    }

    let mut muscle_groups: Vec<MuscleGroup> = Vec::with_capacity(pair_count * 2);
    let mut muscle_vertices: Vec<MuscleVertex> = Vec::new();
    let mut muscle_triangles: Vec<[u32; 3]> = Vec::new();
    let mut muscle_fibers: Vec<Fiber> = Vec::new();
    let mut fiber_points: Vec<[f32; 4]> = Vec::new();
    let mut fiber_directions: Vec<[f32; 4]> = Vec::new();
    let mut attachments: Vec<Attachment> = Vec::new();
    let mut pins: Vec<Pin> = Vec::new();

    for (pair_idx, spec) in MUSCLE_SPECS.iter().enumerate() {
        for side in [SIDE_LEFT, SIDE_RIGHT] {
            let s = side_sign(side);
            let group_idx = muscle_groups.len() as u32;

            let origin_lm = skel.landmark_index(spec.origin, side).ok_or_else(|| {
                AnatomyError::InvalidBlob(format!(
                    "internal: missing origin landmark {:?} for {}",
                    spec.origin, spec.name
                ))
            })?;
            let insertion_lm = skel.landmark_index(spec.insertion, side).ok_or_else(|| {
                AnatomyError::InvalidBlob(format!(
                    "internal: missing insertion landmark {:?} for {}",
                    spec.insertion, spec.name
                ))
            })?;
            let a = from4(skel.landmarks[origin_lm as usize].position);
            let b = from4(skel.landmarks[insertion_lm as usize].position);

            // Deterministic, seed-driven but bilateral-symmetric proxy variation.
            let jitter = dna.jitter(pair_idx as u32 * 2 + 1);
            let bow = [spec.bow[0] * s, spec.bow[1], spec.bow[2]];
            let mid = mul(add(a, b), 0.5);
            let c = add(mid, mul(add(mul(bow, 1.0 + 0.12 * jitter), [0.0, 0.0, 0.0]), m.h));
            let radius_scale = (m.h / 1.75) * m.muscle_scale() * (1.0 + 0.035 * jitter);
            let r_max = spec.radius_m * radius_scale;
            let r_min = 0.25 * r_max;
            let tf = spec.tendon_fraction;

            let radius_at = |t: f32| -> f32 {
                let belly = (core::f32::consts::PI * t).sin().max(0.0);
                r_min + (r_max - r_min) * belly.powf(0.65)
            };

            // ---- Loft vertices ------------------------------------------------
            let vbase = muscle_vertices.len() as u32;
            let mut local: Vec<V3> = Vec::with_capacity(RINGS * SEG + 2);
            for i in 0..RINGS {
                let t = i as f32 / (RINGS - 1) as f32;
                let p = bezier(a, c, b, t);
                let tangent = bezier_tangent(a, c, b, t);
                let (u, v) = frame(tangent);
                let r = radius_at(t);
                for k in 0..SEG {
                    let theta = core::f32::consts::TAU * k as f32 / SEG as f32;
                    local.push(add(p, add(mul(u, r * theta.cos()), mul(v, r * theta.sin()))));
                }
            }
            let origin_cap = local.len() as u32;
            local.push(a);
            let insertion_cap = local.len() as u32;
            local.push(b);
            let vcount = local.len() as u32;

            // Local triangles.
            let mut tris: Vec<[u32; 3]> = Vec::new();
            let idx = |i: usize, k: usize| -> u32 { (i * SEG + (k % SEG)) as u32 };
            for i in 0..RINGS - 1 {
                for k in 0..SEG {
                    let p0 = idx(i, k);
                    let p1 = idx(i, k + 1);
                    let p2 = idx(i + 1, k + 1);
                    let p3 = idx(i + 1, k);
                    tris.push([p0, p1, p2]);
                    tris.push([p0, p2, p3]);
                }
            }
            for k in 0..SEG {
                tris.push([origin_cap, idx(0, k + 1), idx(0, k)]);
                tris.push([insertion_cap, idx(RINGS - 1, k), idx(RINGS - 1, k + 1)]);
            }
            // Orient outward.
            let vol = mesh_signed_volume(&local, &tris);
            if vol < 0.0 {
                for t in &mut tris {
                    t.swap(1, 2);
                }
            }
            let vol = mesh_signed_volume(&local, &tris).abs();

            // Per-vertex normals (accumulated face normals).
            let mut normals = vec![[0.0f32; 3]; local.len()];
            for t in &tris {
                let pa = local[t[0] as usize];
                let pb = local[t[1] as usize];
                let pc = local[t[2] as usize];
                let n = cross(sub(pb, pa), sub(pc, pa));
                for &vi in t {
                    normals[vi as usize] = add(normals[vi as usize], n);
                }
            }
            for n in &mut normals {
                *n = normalize_or(*n, [0.0, 1.0, 0.0]);
            }

            let tendon_weight = |t: f32| -> f32 {
                if t <= 0.0 {
                    1.0
                } else if t < tf {
                    1.0 - smoothstep(0.0, tf, t)
                } else if t > 1.0 - tf {
                    smoothstep(1.0 - tf, 1.0, t)
                } else {
                    0.0
                }
            };

            for i in 0..RINGS {
                let t = i as f32 / (RINGS - 1) as f32;
                let tw = tendon_weight(t);
                for k in 0..SEG {
                    let li = i * SEG + k;
                    let mut flags = 0u32;
                    if tw > 0.5 {
                        flags |= MUSCLE_VERTEX_TENDON;
                    }
                    if t <= 0.5 {
                        flags |= MUSCLE_VERTEX_ORIGIN_SIDE;
                    } else {
                        flags |= MUSCLE_VERTEX_INSERTION_SIDE;
                    }
                    muscle_vertices.push(MuscleVertex {
                        position: to4(local[li]),
                        normal: dir4(normals[li]),
                        group: group_idx,
                        flags,
                        tendon_weight: tw,
                        skin_weight: spec.skin_weight * (1.0 - tw),
                        u: k as f32 / SEG as f32,
                        v: t,
                    });
                }
            }
            // Origin cap center.
            muscle_vertices.push(MuscleVertex {
                position: to4(a),
                normal: dir4(normals[origin_cap as usize]),
                group: group_idx,
                flags: MUSCLE_VERTEX_CAP | MUSCLE_VERTEX_PINNED | MUSCLE_VERTEX_ORIGIN_SIDE | MUSCLE_VERTEX_TENDON,
                tendon_weight: 1.0,
                skin_weight: 0.0,
                u: 0.5,
                v: 0.0,
            });
            // Insertion cap center.
            muscle_vertices.push(MuscleVertex {
                position: to4(b),
                normal: dir4(normals[insertion_cap as usize]),
                group: group_idx,
                flags: MUSCLE_VERTEX_CAP | MUSCLE_VERTEX_PINNED | MUSCLE_VERTEX_INSERTION_SIDE | MUSCLE_VERTEX_TENDON,
                tendon_weight: 1.0,
                skin_weight: 0.0,
                u: 0.5,
                v: 1.0,
            });
            let tri_base = muscle_triangles.len() as u32;
            for t in &tris {
                muscle_triangles.push([vbase + t[0], vbase + t[1], vbase + t[2]]);
            }

            // ---- Attachments and pins -----------------------------------------
            let pull_origin = normalize_or(sub(bezier(a, c, b, 0.2), a), [0.0, 1.0, 0.0]);
            let pull_insertion = normalize_or(sub(bezier(a, c, b, 0.8), b), [0.0, -1.0, 0.0]);
            let area = core::f32::consts::PI * r_min * r_min;
            let origin_att = attachments.len() as u32;
            attachments.push(Attachment {
                muscle_group: group_idx,
                kind: KIND_ORIGIN,
                landmark: origin_lm,
                bone: skel.landmarks[origin_lm as usize].bone,
                position: to4(a),
                pull_dir: dir4(pull_origin),
                area_m2: area,
                flags: 0,
            });
            let insertion_att = attachments.len() as u32;
            attachments.push(Attachment {
                muscle_group: group_idx,
                kind: KIND_INSERTION,
                landmark: insertion_lm,
                bone: skel.landmarks[insertion_lm as usize].bone,
                position: to4(b),
                pull_dir: dir4(pull_insertion),
                area_m2: area,
                flags: 0,
            });
            pins.push(Pin {
                vertex: vbase + origin_cap,
                muscle_group: group_idx,
                attachment: origin_att,
                kind: KIND_ORIGIN,
                position: to4(a),
                direction: dir4(pull_origin),
            });
            pins.push(Pin {
                vertex: vbase + insertion_cap,
                muscle_group: group_idx,
                attachment: insertion_att,
                kind: KIND_INSERTION,
                position: to4(b),
                direction: dir4(pull_insertion),
            });

            // ---- Fibres: 1 centreline + 2 internal offset polylines ----------
            let first_fiber = muscle_fibers.len() as u32;
            for fiber_k in 0..3usize {
                let first_point = fiber_points.len() as u32;
                let mut pts: Vec<V3> = Vec::with_capacity(FIBER_POINTS);
                let angle = if fiber_k == 1 { 0.0f32 } else { core::f32::consts::PI };
                for j in 0..FIBER_POINTS {
                    let t = j as f32 / (FIBER_POINTS - 1) as f32;
                    let p = bezier(a, c, b, t);
                    let mut q = p;
                    if fiber_k > 0 {
                        let (u, v) = frame(bezier_tangent(a, c, b, t));
                        let taper = (core::f32::consts::PI * t).sin().max(0.0).powf(0.7);
                        let off = radius_at(t) * 0.35 * taper;
                        q = add(p, add(mul(u, off * angle.cos()), mul(v, off * angle.sin())));
                    }
                    pts.push(q);
                    fiber_points.push([q[0], q[1], q[2], t]);
                }
                let mut cum = 0.0f32;
                for j in 0..FIBER_POINTS {
                    let prev = if j == 0 { pts[0] } else { pts[j - 1] };
                    let next = if j + 1 == FIBER_POINTS { pts[j] } else { pts[j + 1] };
                    let dir = normalize_or(sub(next, prev), [1.0, 0.0, 0.0]);
                    if j > 0 {
                        cum += dist(pts[j - 1], pts[j]);
                    }
                    fiber_directions.push([dir[0], dir[1], dir[2], cum]);
                }
                muscle_fibers.push(Fiber {
                    group: group_idx,
                    first_point,
                    point_count: FIBER_POINTS as u32,
                    flags: if fiber_k == 0 { FIBER_CENTERLINE } else { 0 },
                });
            }

            // ---- Group record (rest_volume_m3 from the oriented mesh) --------
            muscle_groups.push(MuscleGroup {
                pair: pair_idx as u32,
                side: side as u32,
                flags: spec.flags,
                _reserved: 0,
                first_vertex: vbase,
                vertex_count: vcount,
                first_triangle: tri_base,
                triangle_count: tris.len() as u32,
                first_fiber,
                fiber_count: 3,
                origin_attachment: origin_att,
                insertion_attachment: insertion_att,
                max_stress_kpa: spec.stress_kpa,
                tendon_fraction: tf,
                rest_volume_m3: vol as f32,
                activation_scale: (0.6 + 0.4 * dna.muscle_mass).clamp(0.6, 1.5),
            });
        }
    }

    // Sanity: group ranges must be exactly contiguous in the order built.
    let mut v_cursor = 0u32;
    for (gi, g) in muscle_groups.iter().enumerate() {
        if g.first_vertex != v_cursor || g.triangle_count == 0 || g.vertex_count == 0 {
            return Err(AnatomyError::InvalidBlob(format!(
                "internal: muscle group {gi} vertex ranges are not contiguous"
            )));
        }
        v_cursor += g.vertex_count;
    }
    if v_cursor as usize != muscle_vertices.len() {
        return Err(AnatomyError::InvalidBlob(
            "internal: muscle vertex ranges do not cover all vertices".into(),
        ));
    }

    Ok(MuscleBuild {
        muscle_pair_names,
        muscle_groups,
        muscle_vertices,
        muscle_triangles,
        muscle_fibers,
        fiber_points,
        fiber_directions,
        attachments,
        pins,
    })
}

fn mesh_signed_volume(verts: &[V3], tris: &[[u32; 3]]) -> f64 {
    let mut v = 0.0f64;
    for t in tris {
        let a = verts[t[0] as usize];
        let b = verts[t[1] as usize];
        let c = verts[t[2] as usize];
        v += (a[0] as f64 * (b[1] as f64 * c[2] as f64 - b[2] as f64 * c[1] as f64)
            - a[1] as f64 * (b[0] as f64 * c[2] as f64 - b[2] as f64 * c[0] as f64)
            + a[2] as f64 * (b[0] as f64 * c[1] as f64 - b[1] as f64 * c[0] as f64))
            / 6.0;
    }
    v
}
