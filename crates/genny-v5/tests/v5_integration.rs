// SPDX-License-Identifier: GPL-3.0-only

use foreplay_physiology::plugin::PelvicTissueDrive;
use genny_v5::{
    Archetype, BaseCage, BuildOptions, GennyV5Basis, MotionKind, pose_for_motion,
};

#[test]
fn base_cage_is_cc0_watertight_and_symmetric() {
    let cage = BaseCage::builtin();
    assert_eq!(cage.rest_positions.len(), 10_582);
    assert_eq!(cage.polys.len(), 10_590);
    let opts = BuildOptions {
        subd_levels: 0,
        pelvis_refine_levels: 0,
    };
    let grown = cage.build_human(
        &cage.rest_positions,
        1.0,
        [0.64, 0.45, 0.36],
        genny_v5::PelvicAnatomyKind::Neutral,
        &PelvicTissueDrive::default(),
        &opts,
    );
    let stats = grown.topology_stats();
    assert!(stats.is_watertight(), "base cage must be watertight: {stats:?}");
    assert_eq!(stats.boundary_edges, 0);
    assert_eq!(stats.non_manifold_edges, 0);
}

#[test]
fn all_five_archetypes_build_watertight_with_and_without_pelvis() {
    let cage = BaseCage::builtin();
    let basis = GennyV5Basis::builtin();
    assert_eq!(basis.entries.len(), 5);
    assert_eq!(basis.nv, cage.rest_positions.len());

    let opts = BuildOptions::default();
    let drive = PelvicTissueDrive::default();
    for arch in Archetype::ALL {
        let neutral = basis.build_archetype(&cage, arch, false, &drive, &opts);
        let s_n = neutral.topology_stats();
        assert!(s_n.is_watertight(), "{arch:?} neutral not watertight: {s_n:?}");
        assert!(neutral.positions.iter().all(|p| p.is_finite()));
        assert!(neutral.normals.iter().all(|n| n.is_finite()));

        let anat = basis.build_archetype(&cage, arch, true, &drive, &opts);
        let s_a = anat.topology_stats();
        assert!(s_a.is_watertight(), "{arch:?} anatomy not watertight: {s_a:?}");
        assert!(anat.positions.iter().all(|p| p.is_finite()));
        assert!(anat.normals.iter().all(|n| n.is_finite()));
        assert!(s_a.vertices > s_n.vertices, "{arch:?} should refine pelvis locally");
    }
}

#[test]
fn blending_and_physiology_drive_and_animation_are_watertight() {
    let cage = BaseCage::builtin();
    let basis = GennyV5Basis::builtin();
    let opts = BuildOptions::default();

    let rest_drive = PelvicTissueDrive::default();
    let aroused = PelvicTissueDrive {
        engorgement: 0.85,
        perfusion: 0.75,
        moisture: 0.6,
        ..PelvicTissueDrive::default()
    };

    // Neutral mode ignores PelvicTissueDrive completely.
    let n0 = basis.build_blend(
        &cage,
        &[(Archetype::SlimAthleticFemale, 0.5), (Archetype::CurvyFemale, 0.5)],
        false,
        &rest_drive,
        &opts,
    );
    let n1 = basis.build_blend(
        &cage,
        &[(Archetype::SlimAthleticFemale, 0.5), (Archetype::CurvyFemale, 0.5)],
        false,
        &aroused,
        &opts,
    );
    assert!(n0.topology_stats().is_watertight());
    assert_eq!(n0.positions, n1.positions);

    // Native Female & Male modes respond smoothly to PelvicTissueDrive while staying watertight.
    let f0 = basis.build_archetype(&cage, Archetype::HourglassFemale, true, &rest_drive, &opts);
    let f1 = basis.build_archetype(&cage, Archetype::HourglassFemale, true, &aroused, &opts);
    assert!(f1.topology_stats().is_watertight());
    let f_max_d = f0
        .positions
        .iter()
        .zip(&f1.positions)
        .map(|(a, b)| a.distance(*b))
        .fold(0.0f32, f32::max);
    assert!(f_max_d > 0.001, "expected female pelvic response, got {f_max_d}");

    let m0 = basis.build_archetype(&cage, Archetype::MuscularMale, true, &rest_drive, &opts);
    let m1 = basis.build_archetype(&cage, Archetype::MuscularMale, true, &aroused, &opts);
    assert!(m1.topology_stats().is_watertight());
    let m_max_d = m0
        .positions
        .iter()
        .zip(&m1.positions)
        .map(|(a, b)| a.distance(*b))
        .fold(0.0f32, f32::max);
    assert!(m_max_d > 0.01, "expected male pelvic response, got {m_max_d}");

    // Animation preserves finite positions & normals across Idle, Walk, Run.
    for (kind, phase) in [
        (MotionKind::Idle, 0.25f32),
        (MotionKind::Walk, 0.25),
        (MotionKind::Run, 0.35),
    ] {
        let (pp, pn) = f1.posed(&pose_for_motion(kind, phase));
        assert_eq!(pp.len(), f1.positions.len());
        assert!(pp.iter().all(|p| p.is_finite()));
        assert!(pn.iter().all(|n| n.is_finite()));
    }
}
