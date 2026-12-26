// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]

use foreplay_physiology::plugin::PelvicTissueDrive;
use genny_v5::cage::{BONE_COUNT, BaseCage, BuildOptions};
use genny_v5::glb_export::validate_glb_bytes;
use genny_v5::presets::{Archetype, GennyV5Basis};
use genny_v5::showcase::{
    SHOWCASE_HTML, SHOWCASE_LAYERS_MAGIC, ShowcaseEngine, ShowcaseStepRequest,
    build_showcase_layers, encode_layers_binary,
};

#[test]
fn showcase_builds_aligned_bones_muscles_fascia_and_organs_both_sexes() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();

    for (arch, min_organs) in [
        (Archetype::SlimAthleticFemale, 8usize),
        (Archetype::MuscularMale, 6usize),
    ] {
        let human = basis.build_archetype(
            cage,
            arch,
            true,
            &PelvicTissueDrive::default(),
            &opts,
        );
        let layers = build_showcase_layers(&human, arch, true);
        assert!(layers.bone_count >= 180, "expected full skeleton >= 180 bones, got {}", layers.bone_count);
        assert_eq!(layers.muscle_group_count, 86, "expected 86 bilateral muscles");
        assert!(layers.fascia_cell_count >= 15, "expected fascia cells >= 15");
        assert!(
            layers.organs.len() >= min_organs,
            "{}: expected >= {} volumetric pelvic organs, got {}",
            arch.label(),
            min_organs,
            layers.organs.len()
        );

        for mesh in [&layers.skeleton, &layers.muscles, &layers.fascia] {
            assert!(!mesh.positions.is_empty() && !mesh.indices.is_empty());
            assert_eq!(mesh.positions.len(), mesh.normals.len());
            assert_eq!(mesh.positions.len(), mesh.colors.len());
            assert_eq!(mesh.positions.len(), mesh.skin_indices.len());
            assert_eq!(mesh.positions.len(), mesh.skin_weights.len());
            assert_eq!(mesh.positions.len(), mesh.fatigue_groups.len());
            for (i, &p) in mesh.positions.iter().enumerate() {
                assert!(p.is_finite(), "{} v{i} non-finite", mesh.name);
                assert!(
                    p.y >= -0.05 && p.y <= layers.height_m + 0.02 && p.x.abs() <= 0.65 && p.z.abs() <= 0.35,
                    "{} v{i} out of aligned human bounds: {p:?}",
                    mesh.name
                );
                let si = mesh.skin_indices[i];
                let sw = mesh.skin_weights[i];
                for k in 0..4 {
                    assert!((si[k] as usize) < BONE_COUNT, "skin bone index out of range");
                }
                let wsum: f32 = sw.iter().sum();
                assert!((wsum - 1.0).abs() < 1e-4, "{} skin weight sum = {wsum}", mesh.name);
            }
        }

        let bin = encode_layers_binary(&layers);
        assert_eq!(&bin[0..4], SHOWCASE_LAYERS_MAGIC);
        assert_eq!(bin.len() % 4, 0);
        let json_len = u32::from_le_bytes(bin[4..8].try_into().unwrap()) as usize;
        let json_str = std::str::from_utf8(&bin[8..8 + json_len]).expect("valid utf8 manifest");
        assert!(json_str.contains("\"skeleton\":") && json_str.contains("\"muscles\":") && json_str.contains("\"organs\":["));

        // Neutral mannequin toggle omits pelvic organs cleanly
        let neutral = build_showcase_layers(&human, arch, false);
        assert!(neutral.organs.is_empty());
    }
}

#[test]
fn showcase_engine_glbs_live_physiology_instinct_and_cross_class_rail() {
    assert!(SHOWCASE_HTML.contains("THREE.WebGLRenderer"));
    assert!(SHOWCASE_HTML.contains("/api/step"));

    let mut eng = ShowcaseEngine::new();

    // Validated GLBs for medical ON and mannequin OFF
    let fem_on = eng.get_glb("female", true, true).expect("female GLB on");
    let s_on = validate_glb_bytes(&fem_on).expect("valid female GLB");
    assert_eq!(s_on.joint_count, 31, "expected 21 core + 10 pelvic micro-rig joints");

    let fem_off = eng.get_glb("female", false, false).expect("female GLB off");
    let s_off = validate_glb_bytes(&fem_off).expect("valid mannequin GLB");
    assert_eq!(s_off.joint_count, 21, "mannequin off should export 21 core joints only");

    // Live physiology + Instinct step across Female and Male
    for sex in ["female", "male"] {
        let req = ShowcaseStepRequest {
            sex,
            pelvis_enabled: true,
            dt_s: 1.0,
            activity: "run".to_string(),
            pose: "squat".to_string(),
            phase: 0.35,
            arousal: 0.85,
            pelvic_floor: 0.65,
            fear: 0.0,
            altitude_m: 1500.0,
            cold: 0.2,
            foreskin_retract: 0.3,
            instinct_enabled: true,
        };
        let json = eng.step_json(&req);
        assert!(json.contains("\"blood_lost_l\":0.0000"), "{sex}: blood loss must stay 0.0000: {json}");
        assert!(json.contains("\"namespace\":\"/rig/biped/anatomy\""));
        assert!(json.contains("\"fatigue\":["));
        assert!(json.contains("\"micro_joints\":["));
    }

    // Cross-class Quadruped signal must be rejected by RigError::ClassMismatch
    let safety = eng.test_cross_class_isolation();
    assert!(
        safety.contains("ClassMismatch") && safety.contains("\"blocked\":true"),
        "expected live ClassMismatch rejection, got: {safety}"
    );
}
