// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! Unit tests: naga validation, WGSL/Rust layout equivalence, and
//! finite-difference checks of the CPU oracle that the WGSL mirrors.

use super::*;
use crate::math::*;
use wgpu::naga::{
    TypeInner,
    front::wgsl as naga_wgsl,
    proc::{GlobalCtx, Layouter},
    valid::{Capabilities, ValidationFlags, Validator},
};

fn parse_and_validate(src: &str) -> wgpu::naga::Module {
    let module = naga_wgsl::parse_str(src).unwrap_or_else(|e| panic!("WGSL parse failed: {e}"));
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .unwrap_or_else(|e| panic!("WGSL validation failed: {e:?}"));
    module
}

fn struct_info(module: &wgpu::naga::Module, name: &str) -> (u32, Vec<(String, u32)>) {
    let mut layouter = Layouter::default();
    let gctx = GlobalCtx {
        types: &module.types,
        constants: &module.constants,
        overrides: &module.overrides,
        global_expressions: &module.global_expressions,
    };
    layouter.update(gctx).expect("naga layouter");
    for (handle, ty) in module.types.iter() {
        if ty.name.as_deref() == Some(name) {
            if let TypeInner::Struct { members, .. } = &ty.inner {
                let offsets = members
                    .iter()
                    .map(|m| (m.name.clone().unwrap_or_default(), m.offset))
                    .collect();
                return (layouter[handle].size, offsets);
            }
        }
    }
    panic!("WGSL struct `{name}` not found");
}

fn off(offs: &[(String, u32)], name: &str) -> u32 {
    offs.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("member `{name}` missing")).1
}

#[test]
fn wgsl_sources_parse_and_validate_with_naga() {
    let vbd = parse_and_validate(ANATOMY_WGSL_VBD);
    let crowd = parse_and_validate(ANATOMY_WGSL_CROWD);
    let mut names: Vec<&str> = vbd.entry_points.iter().map(|e| e.name.as_str()).collect();
    names.sort_unstable();
    assert_eq!(names, ["activate", "energy", "finalize", "predict", "tension", "vbd_block"]);
    let mut names: Vec<&str> = crowd.entry_points.iter().map(|e| e.name.as_str()).collect();
    names.sort_unstable();
    assert_eq!(names, ["activate", "crowd_capsules"]);
    assert!(ANATOMY_WGSL_VBD.contains("CONTRACT VERSION 1"));
    assert!(ANATOMY_WGSL_CROWD.contains("CONTRACT VERSION 1"));
}

#[test]
fn skin_wgsl_sources_parse_and_validate_with_naga() {
    // Skin modules use texture sampling in the fragment helper, so validate
    // with the full naga capability set.  This is the in-repo compile gate the
    // skin agent previously could only run in its scratch crate.
    let mut entry_points = Vec::new();
    for (name, src) in crate::skin::SKIN_WGSL_MODULES {
        let module = naga_wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{name} WGSL parse failed: {}", e.emit_to_string(src)));
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} WGSL validation failed: {e:?}"));
        assert!(
            !module.entry_points.is_empty(),
            "{name} must contain at least one entry point"
        );
        entry_points.extend(module.entry_points.iter().map(|e| e.name.clone()));
    }
    entry_points.sort_unstable();
    assert_eq!(
        entry_points.iter().map(String::as_str).collect::<Vec<_>>(),
        vec![
            "cs_skin_ddm_eval",
            "cs_skin_dm_apply",
            "cs_skin_lap_smooth",
            "cs_skin_slide",
            "cs_skin_slide_reset",
            "cs_skin_strain",
            "fs_skin_surface_detail",
        ]
    );
}

#[test]
fn wgsl_struct_layouts_match_rust() {
    let vbd = parse_and_validate(ANATOMY_WGSL_VBD);
    let (size, o) = struct_info(&vbd, "VertexState");
    assert_eq!(size as usize, std::mem::size_of::<VertexState>());
    for (name, field) in [
        ("pos", std::mem::offset_of!(VertexState, pos)),
        ("predicted", std::mem::offset_of!(VertexState, predicted)),
        ("previous", std::mem::offset_of!(VertexState, previous)),
        ("velocity", std::mem::offset_of!(VertexState, velocity)),
        ("rest_position", std::mem::offset_of!(VertexState, rest_position)),
        ("mass", std::mem::offset_of!(VertexState, mass)),
        ("pin", std::mem::offset_of!(VertexState, pin)),
    ] {
        assert_eq!(off(&o, name) as usize, field, "VertexState.{name}");
    }
    let (size, o) = struct_info(&vbd, "TetData");
    assert_eq!(size as usize, std::mem::size_of::<TetData>());
    for (name, field) in [
        ("verts", std::mem::offset_of!(TetData, verts)),
        ("inv_rest", std::mem::offset_of!(TetData, inv_rest)),
        ("fiber_gain", std::mem::offset_of!(TetData, fiber_gain)),
        ("group", std::mem::offset_of!(TetData, group)),
        ("volume", std::mem::offset_of!(TetData, volume)),
    ] {
        assert_eq!(off(&o, name) as usize, field, "TetData.{name}");
    }
    assert_eq!(struct_info(&vbd, "TetScratch").0 as usize, std::mem::size_of::<TetScratch>());
    let (size, o) = struct_info(&vbd, "GroupState");
    assert_eq!(size as usize, std::mem::size_of::<GroupState>());
    for (name, field) in [
        ("mu", std::mem::offset_of!(GroupState, mu)),
        ("flags", std::mem::offset_of!(GroupState, flags)),
        ("active_strain", std::mem::offset_of!(GroupState, active_strain)),
        ("activation_target", std::mem::offset_of!(GroupState, activation_target)),
    ] {
        assert_eq!(off(&o, name) as usize, field, "GroupState.{name}");
    }
    assert_eq!(struct_info(&vbd, "BoneAffine").0 as usize, std::mem::size_of::<BoneAffine>());
    let (size, o) = struct_info(&vbd, "SolverParams");
    assert_eq!(size as usize, std::mem::size_of::<SolverParams>());
    for (name, field) in [
        ("gravity_and_dt", std::mem::offset_of!(SolverParams, gravity_and_dt)),
        ("timing", std::mem::offset_of!(SolverParams, timing)),
        ("counts", std::mem::offset_of!(SolverParams, counts)),
        ("counts2", std::mem::offset_of!(SolverParams, counts2)),
        ("misc", std::mem::offset_of!(SolverParams, misc)),
        ("runtime", std::mem::offset_of!(SolverParams, runtime)),
    ] {
        assert_eq!(off(&o, name) as usize, field, "SolverParams.{name}");
    }
    let crowd = parse_and_validate(ANATOMY_WGSL_CROWD);
    assert_eq!(struct_info(&crowd, "CrowdCapsule").0 as usize, std::mem::size_of::<CrowdCapsule>());
    assert_eq!(struct_info(&crowd, "CrowdCapsuleOut").0 as usize, std::mem::size_of::<CrowdCapsuleOut>());
    // Contract sizes pinned independently of Rust's type layout.
    assert_eq!(std::mem::size_of::<CrowdCapsule>(), 64);
    assert_eq!(std::mem::size_of::<CrowdCapsuleOut>(), 48);
    assert_eq!(std::mem::size_of::<SolverParams>(), 96);
}

fn sample_group() -> GroupState {
    GroupState {
        mu: 1.3,
        lambda: 9.0,
        sigma_max: 2.5,
        v_max: 3.0,
        f_l_width: 0.45,
        vmax_ratio: 0.25,
        eccentric: 1.5,
        passive_fiber_k: 0.8,
        tau_act: 0.02,
        tau_deact: 0.06,
        activation_gain: 1.0,
        flags: group_flags::ACTIVE_FIBER | group_flags::PASSIVE_FIBER,
        active_strain: 0.7,
        activation_target: 0.7,
        pad0: 0,
        pad1: 0,
    }
}

fn sample_state() -> (Mat3, Mat3, Mat3, Vec3, f32, f32) {
    // F is a moderately deformed, still-invertible frame.
    let f = [[1.22, 0.11, -0.07], [-0.13, 0.87, 0.09], [0.06, -0.04, 1.31]];
    let inv_rest = [[0.9, 0.05, -0.12], [0.02, 1.1, 0.08], [-0.07, 0.11, 0.82]];
    let fiber = normalize3([0.3, 0.8, -0.5]).unwrap();
    (f, inv_rest, outer3(fiber), fiber, 0.45, 0.33)
}

#[test]
fn stable_neo_hookean_rest_is_stress_free() {
    let p = neo_hookean_pk1(&IDENTITY3, 1.3, 9.0);
    for c in 0..3 {
        for r in 0..3 {
            assert!(p[c][r].abs() < 1e-5, "P[{c}][{r}] = {}", p[c][r]);
        }
    }
    let e_rest = neo_hookean_energy_density(&IDENTITY3, 1.3, 9.0);
    let mu = 1.3;
    let lam = 9.0;
    let alpha = neo_hookean_alpha(mu, lam);
    let expected = 0.5 * lam * (1.0 - alpha) * (1.0 - alpha) - 0.5 * mu * 4.0f32.ln();
    assert!((e_rest - expected).abs() < 1e-5);
}

#[test]
fn tet_oracle_gradient_and_block_hessian_match_finite_differences() {
    let group = sample_group();
    let (f, inv_rest, _, fiber, _, _) = sample_state();
    // Frozen tension must match the energy used by the oracle: Hill active
    // part + tension-only passive spring at this stretch.
    let lam_f = len3(mat3_vec(&f, fiber));
    let (tension, active) = fiber_tension(&group, lam_f, 0.0, group.active_strain, 1.0);
    let oracle = tet_oracle(&f, &inv_rest, &group, fiber, tension, active);
    let ds = shape_grads(&inv_rest);
    let eps_grad = 1e-3f32;
    let eps_hess = 1e-4f32;

    for k in 0..4 {
        for i in 0..3 {
            let mut fp = f;
            let mut fm = f;
            for c in 0..3 {
                // dF/dx_{k,i} = e_i (x) d_k : column c, row i gets d_k[c].
                fp[c][i] += eps_grad * ds[k][c];
                fm[c][i] -= eps_grad * ds[k][c];
            }
            let ep = tet_oracle(&fp, &inv_rest, &group, fiber, tension, active).energy_density;
            let em = tet_oracle(&fm, &inv_rest, &group, fiber, tension, active).energy_density;
            let fd = (ep - em) / (2.0 * eps_grad);
            let an = oracle.grads[k][i];
            assert!(
                (fd - an).abs() < 2e-3 * (1.0 + an.abs()),
                "grad mismatch k={k} i={i}: fd={fd} an={an}"
            );
        }
    }
    // Hessian columns: H[c][r] = d grad_k[r] / d x_{k,c}.
    for k in 0..4 {
        let h = oracle.hessians[k];
        for c in 0..3 {
            for r in 0..3 {
                assert!((h[c][r] - h[r][c]).abs() < 1e-4 * (1.0 + h[c][r].abs()), "hessian not symmetric");
            }
        }
        for c in 0..3 {
            let mut fp = f;
            let mut fm = f;
            for rr in 0..3 {
                fp[rr][c] += eps_hess * ds[k][rr];
                fm[rr][c] -= eps_hess * ds[k][rr];
            }
            let gp = tet_oracle(&fp, &inv_rest, &group, fiber, tension, active).grads[k];
            let gm = tet_oracle(&fm, &inv_rest, &group, fiber, tension, active).grads[k];
            for r in 0..3 {
                let fd = (gp[r] - gm[r]) / (2.0 * eps_hess);
                let an = h[c][r];
                assert!(
                    (fd - an).abs() < 5e-3 * (1.0 + an.abs()),
                    "hessian mismatch k={k} c={c} r={r}: fd={fd} an={an}"
                );
            }
        }
    }
}

#[test]
fn fiber_block_hessian_and_force_match_oracle() {
    // With mu = 0 the oracle is pure frozen-tension fiber (no elastic terms),
    // which isolates the anisotropic formula.
    let mut group = sample_group();
    group.mu = 1e-12; // practically zero elastic stiffness
    group.lambda = 4e-12; // ...but lambda must be > 0 (alpha stays finite)
    group.passive_fiber_k = 0.0;
    let f = [[1.0, 0.2, 0.0], [0.0, 1.1, 0.1], [0.05, 0.0, 0.95]];
    let inv_rest = [[0.8, 0.1, 0.0], [0.0, 1.0, 0.05], [0.1, 0.0, 1.1]];
    let fiber = normalize3([0.0, 1.0, 0.0]).unwrap();
    let tension = 0.9f32;
    let oracle = tet_oracle(&f, &inv_rest, &group, fiber, tension, 0.9);
    let ds = shape_grads(&inv_rest);
    let lam = len3(mat3_vec(&f, fiber));
    let ac = scale3(mat3_vec(&f, fiber), 1.0 / lam);
    let idm = {
        let o = outer3(ac);
        let mut m = IDENTITY3;
        mat3_add_scaled(&mut m, &o, -1.0);
        m
    };
    for k in 0..4 {
        let ad = dot3(fiber, ds[k]);
        let want_h = {
            let mut m = idm;
            mat3_add_scaled(&mut m, &IDENTITY3, 0.0);
            for c in 0..3 {
                for r in 0..3 {
                    m[c][r] *= tension / lam * ad * ad;
                }
            }
            m
        };
        let want_g = scale3(ac, tension * ad);
        for i in 0..3 {
            assert!((oracle.grads[k][i] - want_g[i]).abs() < 2e-2 * (1.0 + want_g[i].abs()),
                "fiber grad k={k} i={i}: {} vs {}", oracle.grads[k][i], want_g[i]);
            for j in 0..3 {
                let e = (oracle.hessians[k][i][j] - want_h[i][j]).abs();
                let s = 1.0 + want_h[i][j].abs();
                // mu = 1e-9 is not exactly zero; allow the tiny elastic residue.
                assert!(e < 2e-2 * s || e < 1e-3, "fiber hess k={k}: {e}");
            }
        }
    }
}

#[test]
fn vertex_block_hessians_are_psd_under_large_deformation() {
    let group = sample_group();
    let inv_rest = [[0.9, 0.05, -0.12], [0.02, 1.1, 0.08], [-0.07, 0.11, 0.82]];
    let fiber = normalize3([0.2, 0.9, 0.1]).unwrap();
    for (i, f) in [
        IDENTITY3,
        [[1.6, 0.2, 0.0], [0.1, 0.6, 0.05], [0.0, 0.0, 1.2]],
        [[0.4, 0.0, 0.0], [0.0, 0.4, 0.0], [0.0, 0.0, 0.4]],
        [[1.2, 0.3, -0.2], [0.4, 0.9, 0.1], [-0.1, 0.2, 0.8]],
    ]
    .into_iter()
    .enumerate()
    {
        let oracle = tet_oracle(&f, &inv_rest, &group, fiber, 0.6, 0.6);
        for k in 0..4 {
            assert!(
                is_psd3(&oracle.hessians[k], 1e-4),
                "block {k} of case {i} is not PSD: {:?}",
                oracle.hessians[k]
            );
        }
    }
}

#[test]
fn rest_inverse_shape_roundtrip() {
    let rest = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let (inv_gpu, vol) = rest_inverse_shape(&rest, [0, 1, 2, 3]).unwrap();
    assert!((vol - 1.0 / 6.0).abs() < 1e-6);
    let inv = tet_inv_rest_to_mat3(&inv_gpu);
    let dm = mat3_from_cols([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
    let prod = mat3_mul(&dm, &inv);
    for c in 0..3 {
        for r in 0..3 {
            let want = if c == r { 1.0 } else { 0.0 };
            assert!((prod[c][r] - want).abs() < 1e-6);
        }
    }
    let f_rest = deformation_gradient(&rest, [0, 1, 2, 3], &inv);
    for c in 0..3 {
        for r in 0..3 {
            let want = if c == r { 1.0 } else { 0.0 };
            assert!((f_rest[c][r] - want).abs() < 1e-6);
        }
    }
    assert!(rest_inverse_shape(&rest, [0, 0, 1, 2]).is_none()); // repeated index -> zero Dm column
    let flat = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]];
    assert!(rest_inverse_shape(&flat, [0, 1, 2, 3]).is_none());
}

#[test]
fn greedy_coloring_and_csr_are_consistent_on_a_cube() {
    let tets: Vec<[u32; 4]> = vec![
        [0, 1, 2, 6],
        [0, 2, 3, 6],
        [0, 3, 7, 6],
        [0, 7, 4, 6],
        [0, 4, 5, 6],
        [0, 5, 1, 6],
    ];
    let plan = greedy_color_vertices(8, &tets).unwrap();
    assert!(plan.color_count >= 4, "K4 clique needs at least 4 colours");
    validate_coloring(&plan, &tets).unwrap();
    assert_eq!(plan.color_vertices.len(), 8);
    assert_eq!(plan.color_offsets.len(), plan.color_count as usize + 1);
    assert_eq!(*plan.color_offsets.last().unwrap(), 8);
    let (offsets, v_tets) = vertex_tet_csr(8, &tets).unwrap();
    assert_eq!(offsets.len(), 9);
    assert_eq!(v_tets.len(), 24);
    assert_eq!(*offsets.last().unwrap(), 24);
    assert!(offsets.windows(2).all(|w| w[0] <= w[1]));
    let pins = [PinRecord { vertex: 2, bone: 0, weight: 1.0, pad: 0 }];
    let words = pack_index_words(8, &tets, &offsets, &v_tets, &plan, &pins).unwrap();
    let layout = IndexLayout { vertex_count: 8, tet_count: 6, color_count: plan.color_count, pin_count: 1 };
    assert_eq!(words.len(), layout.total_words() as usize);
    assert_eq!(words[layout.vertex_tets() as usize], v_tets[0]);
    assert_eq!(words[layout.color_offsets() as usize], plan.color_offsets[0]);
    assert_eq!(words[layout.pins() as usize], 0);
    assert_eq!(words[layout.pins() as usize + 1], 1.0f32.to_bits());
}

#[test]
fn hill_curves_and_activation_match_documented_values() {
    assert!((hill_force_length(1.0, 0.45) - 1.0).abs() < 1e-6);
    assert!((hill_force_length(1.45, 0.45) - (-1.0f32).exp()).abs() < 1e-5);
    assert!((hill_force_velocity(0.0, 3.0, 0.25, 1.5) - 1.0).abs() < 1e-6);
    assert!(hill_force_velocity(-3.0, 3.0, 0.25, 1.5).abs() < 1e-5);
    assert!((hill_force_velocity(1e6, 3.0, 0.25, 1.5) - 1.5).abs() < 1e-6);
    assert!(hill_force_velocity(-6.0, 3.0, 0.25, 1.5) == 0.0);

    let a = activation_step(0.0, 1.0, 0.1, 0.02, 0.06);
    assert!((a - (1.0 - (-5.0f32).exp())).abs() < 1e-5);
    let fall = activation_step(1.0, 0.0, 0.1, 0.02, 0.06);
    assert!((fall - (-0.1f32 / 0.06).exp()).abs() < 1e-5);
    assert!(activation_step(1.0, 5.0, 10.0, 0.02, 0.06) <= 1.0);
    assert!(activation_step(0.0, -5.0, 10.0, 0.02, 0.06) >= 0.0);

    // Tension is active only when the group flag enables the fiber.
    let mut g = sample_group();
    let (t, a) = fiber_tension(&g, 1.0, 0.0, 1.0, 1.0);
    assert!(a > 0.0 && t >= a);
    g.flags = 0;
    let (t, a) = fiber_tension(&g, 1.2, 0.0, 1.0, 1.0);
    assert_eq!((t, a), (0.0, 0.0));
}

#[test]
fn capsule_equilibrium_is_a_root_and_zero_activation_is_neutral() {
    let lam0 = capsule_equilibrium_stretch(1.0, 2.0, 0.0, 0.45, 20, 0.25);
    assert!((lam0 - 1.0).abs() < 1e-6);
    let lam = capsule_equilibrium_stretch(1.0, 2.0, 1.0, 0.45, 30, 0.25);
    assert!(lam < 1.0 && lam >= 0.25, "lam = {lam}");
    let f = 1.0 * (lam - 1.0 / (lam * lam)) + 2.0 * hill_force_length(lam, 0.45);
    assert!(f.abs() < 5e-3, "residual {f} at lam {lam}");
    let out = capsule_oracle(1.0, 2.0, 1.0, 0.45, 30, 0.25, 1.0, 0.05, 0.2, 0.24);
    assert!(out.bulge > 1.0);
    assert!((out.bulge - lam.powf(-0.5)).abs() < 1e-6);
    assert!((out.stretch_posed - 1.2).abs() < 1e-5);
}

#[test]
fn mesh_validation_rejects_bad_inputs_and_accepts_a_minimal_mesh() {
    let rest = [[0.0, 0.0, 0.0, 0.0], [0.2, 0.0, 0.0, 0.0], [0.0, 0.2, 0.0, 0.0], [0.0, 0.0, 0.2, 0.0]];
    let tri = |t: [u32; 4]| t;
    let tet = tri([0, 1, 2, 3]);
    let rest3: Vec<Vec3> = rest.iter().map(|p| [p[0], p[1], p[2]]).collect();
    let (inv, vol) = rest_inverse_shape(&rest3, tet).unwrap();
    let mut mesh = AnatomyMesh {
        rest_positions: rest.to_vec(),
        tets: vec![tet],
        tet_inv_rest: vec![inv],
        tet_group: vec![0],
        fibers: vec![[0.0, 0.0, 1.0, 1.0]],
        tet_volume: vec![vol],
        vertex_mass: vec![0.25, 0.25, 0.25, 0.25],
        groups: vec![sample_group()],
        pins: vec![],
        bones: vec![BoneAffine::IDENTITY],
    };
    mesh.validate().unwrap();
    mesh.tet_group[0] = 3;
    assert!(mesh.validate().is_err());
    let mut bad = mesh.clone();
    bad.tet_group[0] = 0;
    bad.tets[0] = [0, 1, 1, 3];
    assert!(bad.validate().is_err());
}
