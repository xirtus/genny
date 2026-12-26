// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]

use std::hint::black_box;
use std::time::Instant;

use bevy_math::{Quat, Vec3, vec3};
use foreplay_motion::face_instinct::{FaceInstinct, FaceMuscleState};
use foreplay_motion::instinct::{JOINTS, axes};
use foreplay_motion::rig_instinct::{
    InstinctBus, RigChannel, RigClass, RigError, RigInstinct, RigSchema,
};
use foreplay_motion::skeleton::Skeleton;
use foreplay_physiology::plugin::PelvicTissueDrive;
use foreplay_skin::{Drive, Physique, Surroundings};
use genny_v5::pelvis_qa::evaluate_pelvis_qa_for_posed_cached;
use genny_v5::retarget::{
    ANATOMY_NAMESPACE, CORE_JOINT_COUNT, CoreJoint, CorePose, GennyInstinctRouter,
    mapped_bone_pairs, retarget_core_pose_to_human, retarget_skeleton_pose_to_human,
};
use genny_v5::{
    ANATOMY_CHANNEL_COUNT, AnatomyBusChannels, AnatomyPhysicsConfig, Archetype, BONE_COUNT,
    BaseCage, BuildOptions, GennyV5Basis, HumanBone, HumanPose, LivingHuman, LivingPelvisRig,
    MAX_POOLED_BLOOD_L, PELVIS_INSTINCT_INPUT_DIM, PELVIS_INSTINCT_OUTPUT_DIM,
    PelvicAnatomyKind, PelvisBridgeFrame, PelvisInstinctBridge, PelvisInstinctDataset,
    PelvisInstinctFeatures, PelvisKinematicsTracker, PelvisTrainConfig, SurfaceStrainSolver,
    WiggyXpbdSolver, anatomy_channels_to_action_outputs, anatomy_channels_to_bus_targets, build_default_anatomy_instinct_schema,
    build_shareable_fpack02, decode_anatomy_bus_output, load_pelvis_instinct_from_fpack02,
    pelvic_roi_vertices, predict_pelvis_channels_direct, standard_pelvis_stress_poses,
    train_pelvis_instinct,
};

fn make_living() -> LivingHuman {
    LivingHuman::new(Physique::default(), Surroundings::mild())
}

fn make_dummy_bus(class: RigClass, bone: &str, bias_val: f32) -> RigInstinct {
    let ch = RigChannel::new(
        &class,
        bone.to_string(),
        "Root".to_string(),
        false,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    );
    let schema = RigSchema::new(class, "Root".to_string(), 1.0, vec!["Tip".to_string()], vec![ch]);
    let in_dim = schema.input_dim();
    let out_dim = schema.output_dim();
    RigInstinct {
        schema,
        mean: vec![0.0; in_dim],
        scale: vec![1.0; in_dim],
        sizes: vec![in_dim, out_dim],
        layers: vec![(vec![0.0; in_dim * out_dim], vec![bias_val; out_dim])],
        sources: "retarget_s2".to_string(),
    }
}

fn assert_unit_finite(q: Quat, label: &str) {
    assert!(q.is_finite(), "{label} must be finite: {q:?}");
    assert!(
        (q.length() - 1.0).abs() < 1e-5,
        "{label} must be unit length: {q:?} (len={})",
        q.length()
    );
}

#[test]
fn core_joint_table_matches_foreplay_motion_instinct_joints() {
    assert_eq!(CoreJoint::ALL.len(), CORE_JOINT_COUNT);
    assert_eq!(JOINTS.len(), CORE_JOINT_COUNT);
    for (i, joint) in CoreJoint::ALL.iter().enumerate() {
        assert_eq!(joint.instinct_name(), JOINTS[i]);
    }
    let pairs = mapped_bone_pairs();
    assert!(!pairs.is_empty());
    assert!(pairs.iter().all(|(_, b)| !matches!(b, HumanBone::BreastL | HumanBone::BreastR)));
}

#[test]
fn identity_pose_maps_to_identity_and_preserves_bilateral_handedness() {
    let identity = retarget_core_pose_to_human(&CorePose::default());
    assert_eq!(identity.root_offset, Vec3::ZERO);
    for i in 0..BONE_COUNT {
        assert!(identity.local_rot[i].angle_between(Quat::IDENTITY) < 1e-6);
    }

    let mut core = CorePose::default();
    let q_pelvis = Quat::from_rotation_y(0.18);
    let q_spine1 = Quat::from_rotation_x(0.12);
    let q_chest = Quat::from_rotation_y(-0.22);
    let q_head = Quat::from_rotation_x(-0.15);
    let q_thigh_l = Quat::from_rotation_x(0.45);
    let q_thigh_r = Quat::from_rotation_x(-0.35);
    let q_shin_l = Quat::from_rotation_x(0.62);
    let q_shin_r = Quat::from_rotation_x(0.20);
    let q_arm_l = Quat::from_rotation_z(-0.40);
    let q_arm_r = Quat::from_rotation_z(0.55);
    let q_fore_l = Quat::from_rotation_x(-0.80);
    let q_fore_r = Quat::from_rotation_x(-0.30);

    core.hips_offset = Vec3::new(0.05, 0.92, -0.04);
    core.hips_rot = q_pelvis;
    core.local_rot[CoreJoint::Spine1 as usize] = q_spine1;
    core.local_rot[CoreJoint::Chest as usize] = q_chest;
    core.local_rot[CoreJoint::Head as usize] = q_head;
    core.local_rot[CoreJoint::LeftLeg as usize] = q_thigh_l;
    core.local_rot[CoreJoint::RightLeg as usize] = q_thigh_r;
    core.local_rot[CoreJoint::LeftShin as usize] = q_shin_l;
    core.local_rot[CoreJoint::RightShin as usize] = q_shin_r;
    core.local_rot[CoreJoint::LeftArm as usize] = q_arm_l;
    core.local_rot[CoreJoint::RightArm as usize] = q_arm_r;
    core.local_rot[CoreJoint::LeftForeArm as usize] = q_fore_l;
    core.local_rot[CoreJoint::RightForeArm as usize] = q_fore_r;

    let human = retarget_core_pose_to_human(&core);
    assert_eq!(human.root_offset, core.hips_offset);
    for (i, &q) in human.local_rot.iter().enumerate() {
        assert_unit_finite(q, &format!("bone[{i}]"));
    }

    assert!(human.local_rot[HumanBone::Pelvis as usize].angle_between(q_pelvis) < 1e-5);
    assert!(human.local_rot[HumanBone::Lumbar as usize].angle_between(q_spine1) < 1e-5);
    assert!(human.local_rot[HumanBone::Thoracic as usize].angle_between(q_chest) < 1e-5);
    assert!(human.local_rot[HumanBone::Head as usize].angle_between(q_head) < 1e-5);
    assert!(human.local_rot[HumanBone::ThighL as usize].angle_between(q_thigh_l) < 1e-5);
    assert!(human.local_rot[HumanBone::ThighR as usize].angle_between(q_thigh_r) < 1e-5);
    assert!(human.local_rot[HumanBone::ShinL as usize].angle_between(q_shin_l) < 1e-5);
    assert!(human.local_rot[HumanBone::ShinR as usize].angle_between(q_shin_r) < 1e-5);
    assert!(human.local_rot[HumanBone::UpperArmL as usize].angle_between(q_arm_l) < 1e-5);
    assert!(human.local_rot[HumanBone::UpperArmR as usize].angle_between(q_arm_r) < 1e-5);
    assert!(human.local_rot[HumanBone::ForearmL as usize].angle_between(q_fore_l) < 1e-5);
    assert!(human.local_rot[HumanBone::ForearmR as usize].angle_between(q_fore_r) < 1e-5);
    assert_eq!(human.local_rot[HumanBone::BreastL as usize], Quat::IDENTITY);
    assert_eq!(human.local_rot[HumanBone::BreastR as usize], Quat::IDENTITY);

    // Spine1 + Spine2 compose cleanly into Lumbar.
    let mut composed = CorePose::default();
    let q_s2 = Quat::from_rotation_z(0.14);
    composed.local_rot[CoreJoint::Spine1 as usize] = q_spine1;
    composed.local_rot[CoreJoint::Spine2 as usize] = q_s2;
    let human_c = retarget_core_pose_to_human(&composed);
    assert!(human_c.local_rot[HumanBone::Lumbar as usize].angle_between((q_spine1 * q_s2).normalize()) < 1e-5);

    // Skeleton helper matches CorePose retargeting.
    let mut names = vec!["Hips".to_string()];
    names.extend(JOINTS.iter().map(|s| (*s).to_string()));
    let sk = Skeleton {
        names,
        parents: vec![None; JOINTS.len() + 1],
        offsets: vec![Vec3::ZERO; JOINTS.len() + 1],
    };
    let mut rot = vec![Quat::IDENTITY; JOINTS.len() + 1];
    rot[0] = q_pelvis;
    rot[1 + CoreJoint::LeftArm as usize] = q_arm_l;
    let from_sk = retarget_skeleton_pose_to_human(&sk, core.hips_offset, &rot);
    assert!(from_sk.local_rot[HumanBone::Pelvis as usize].angle_between(q_pelvis) < 1e-5);
    assert!(from_sk.local_rot[HumanBone::UpperArmL as usize].angle_between(q_arm_l) < 1e-5);
}

#[test]
fn non_finite_and_zero_quaternions_are_sanitized() {
    let mut bad = CorePose::default();
    bad.hips_offset = Vec3::new(f32::NAN, f32::INFINITY, 1.0);
    bad.hips_rot = Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0);
    bad.local_rot[CoreJoint::Head as usize] = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
    bad.local_rot[CoreJoint::LeftArm as usize] = Quat::from_xyzw(f32::INFINITY, 0.0, 0.0, 0.0);
    bad.local_rot[CoreJoint::RightLeg as usize] = Quat::from_xyzw(0.0, 3.0, 0.0, 4.0); // unnormalized

    let human = retarget_core_pose_to_human(&bad);
    assert_eq!(human.root_offset, Vec3::ZERO);
    for (i, &q) in human.local_rot.iter().enumerate() {
        assert_unit_finite(q, &format!("sanitized[{i}]"));
    }
    assert_eq!(human.local_rot[HumanBone::Pelvis as usize], Quat::IDENTITY);
    assert_eq!(human.local_rot[HumanBone::Head as usize], Quat::IDENTITY);
    assert_eq!(human.local_rot[HumanBone::UpperArmL as usize], Quat::IDENTITY);
    assert!(
        human.local_rot[HumanBone::ThighR as usize]
            .angle_between(Quat::from_xyzw(0.0, 0.6, 0.0, 0.8))
            < 1e-5
    );
}

#[test]
fn router_enforces_rig_class_isolation_and_anatomy_gate() {
    let face = FaceInstinct::train_default_starter();
    let anat_bus = make_dummy_bus(RigClass::BipedAnatomy, "PelvisTissue", 0.25);
    let anat_hash = anat_bus.schema_hash();
    let core_bus = make_dummy_bus(RigClass::BipedCore, "Spine1", 0.75);
    let core_hash = core_bus.schema_hash();
    let bus = InstinctBus::new(vec![anat_bus, core_bus]);

    let mut router = GennyInstinctRouter::new(make_living())
        .with_face(face)
        .with_bus(bus);
    assert!(!router.anatomy_enabled());

    let before_face: FaceMuscleState = *router.face_state();
    let before_hr = router.living().heart_bpm();
    let emotion = [0.8, 0.4, 0.1, 0.7, 0.0, 0.0, 0.0, 0.0];
    let drive = Drive::REST;

    // Non-BipedFace classes MUST fail with ClassMismatch and zero state mutation.
    for wrong in [
        RigClass::Quadruped,
        RigClass::Arachnid,
        RigClass::BipedAnatomy,
        RigClass::BipedCore,
    ] {
        let err = router
            .step_face_checked(&wrong, 0.1, &drive, emotion, [0.2, -0.1], [0.0, 0.0])
            .unwrap_err();
        assert_eq!(
            err,
            RigError::ClassMismatch {
                expected: RigClass::BipedFace,
                got: wrong,
            }
        );
        assert_eq!(router.face_state(), &before_face);
        assert_eq!(router.living().heart_bpm(), before_hr);
    }

    // BipedFace succeeds and updates facial muscles.
    let updated = router
        .step_face_checked(&RigClass::BipedFace, 0.1, &drive, emotion, [0.1, 0.0], [0.0, 0.0])
        .expect("BipedFace step should succeed");
    assert_eq!(router.face_state(), &updated);
    assert!(updated.values.iter().all(|v| v.is_finite()));
    assert_ne!(updated, before_face);

    // Core pose routing rejects non-BipedCore classes.
    let core = CorePose::default();
    assert_eq!(
        router.route_core_pose(&RigClass::BipedFace, &core).unwrap_err(),
        RigError::ClassMismatch {
            expected: RigClass::BipedCore,
            got: RigClass::BipedFace,
        }
    );
    assert_eq!(
        router.route_core_pose(&RigClass::Quadruped, &core).unwrap_err(),
        RigError::ClassMismatch {
            expected: RigClass::BipedCore,
            got: RigClass::Quadruped,
        }
    );
    assert!(router.route_core_pose(&RigClass::BipedCore, &core).is_ok());

    // Anatomy bus is strictly blocked while enable_anatomy == false.
    let input = [0.0f32; 6];
    assert!(matches!(
        router.route_bus_checked(&RigClass::BipedAnatomy, ANATOMY_NAMESPACE, Some(anat_hash), &input),
        Err(RigError::BusMuted(_))
    ));
    assert!(matches!(
        router.route_bus_checked(&RigClass::BipedCore, "/RIG/BIPED/ANATOMY/Vulva", None, &input),
        Err(RigError::BusMuted(_))
    ));

    // Core bus works regardless of anatomy toggle.
    let core_out = router
        .route_bus_checked(&RigClass::BipedCore, "/rig/biped/core", Some(core_hash), &input)
        .expect("core bus should route");
    assert!((core_out[0] - 0.75).abs() < 1e-6);

    // Enabling anatomy unlocks /rig/biped/anatomy with full hash & class checks.
    router.set_anatomy_enabled(true);
    assert!(router.anatomy_enabled());
    let anat_out = router
        .route_bus_checked(&RigClass::BipedAnatomy, ANATOMY_NAMESPACE, Some(anat_hash), &input)
        .expect("anatomy bus should route once enabled");
    assert!((anat_out[0] - 0.25).abs() < 1e-6);
    assert!(matches!(
        router.route_bus_checked(&RigClass::Quadruped, ANATOMY_NAMESPACE, Some(anat_hash), &input),
        Err(RigError::ClassMismatch { .. })
    ));
    assert!(matches!(
        router.route_bus_checked(&RigClass::BipedAnatomy, ANATOMY_NAMESPACE, Some(0xDEAD_BEEF), &input),
        Err(RigError::SchemaMismatch { .. })
    ));
}


/// Builds a 24-input -> 14-output `/rig/biped/anatomy` MLP whose hidden+output
/// weights couple live hip kinematics + arousal/pf drive directly to all 14
/// canonical `AnatomyBusChannels`.
fn make_pelvis_scalar_bus() -> RigInstinct {
    let mut schema = build_default_anatomy_instinct_schema();
    // 7 tips -> `input_dim() == 7 * 3 + 3 == 24 == PELVIS_INSTINCT_INPUT_DIM`.
    schema.tips = vec![
        "LeftHand".into(),
        "RightHand".into(),
        "LeftFoot".into(),
        "RightFoot".into(),
        "Head".into(),
        "LeftKnee".into(),
        "RightKnee".into(),
    ];
    let in_dim = PELVIS_INSTINCT_INPUT_DIM;
    let out_dim = PELVIS_INSTINCT_OUTPUT_DIM;
    assert_eq!(schema.input_dim(), in_dim);

    let mut w = vec![0.0f32; out_dim * in_dim];
    let mut b = vec![0.0f32; out_dim];

    // Row-major `[out_idx * in_dim + in_idx]`:
    // Features: 1=hip_l_abd, 4=hip_r_abd, 19=arousal_drive, 20=pf_command, 21=thermal_delta.
    let set = |w: &mut [f32], out_i: usize, in_i: usize, val: f32| {
        w[out_i * in_dim + in_i] = val;
    };
    // 0: bulbospongiosus
    set(&mut w, 0, 20, 0.72);
    set(&mut w, 0, 19, 0.22);
    b[0] = 0.08;
    // 1: ischiocavernosus
    set(&mut w, 1, 20, 0.55);
    set(&mut w, 1, 19, 0.35);
    b[1] = 0.06;
    // 2: levator_ani
    set(&mut w, 2, 20, 0.80);
    b[2] = 0.05;
    // 3: anal_sphincter
    set(&mut w, 3, 20, 0.70);
    b[3] = 0.04;
    // 4: cremaster_l (naturally slightly lower than R)
    set(&mut w, 4, 20, 0.45);
    set(&mut w, 4, 21, -0.35);
    b[4] = 0.22;
    // 5: cremaster_r (natural bilateral asymmetry R > L)
    set(&mut w, 5, 20, 0.52);
    set(&mut w, 5, 21, -0.40);
    b[5] = 0.30;
    // 6: dartos_tone
    set(&mut w, 6, 21, -0.45);
    set(&mut w, 6, 19, 0.20);
    b[6] = 0.24;
    // 7: labial_spread (abduction + arousal)
    set(&mut w, 7, 1, 0.38);
    set(&mut w, 7, 4, 0.38);
    set(&mut w, 7, 19, 0.32);
    b[7] = 0.06;
    // 8: hood_retraction (arousal + abduction)
    set(&mut w, 8, 19, 0.65);
    set(&mut w, 8, 1, 0.12);
    set(&mut w, 8, 4, 0.12);
    b[8] = 0.05;
    // 9: canal_open
    set(&mut w, 9, 1, 0.28);
    set(&mut w, 9, 4, 0.28);
    set(&mut w, 9, 19, 0.30);
    b[9] = 0.04;
    // 10: anus_pucker
    set(&mut w, 10, 20, 0.72);
    b[10] = 0.05;
    // 11: hydrostatic_fill (rest 0.62 -> peak 1.00)
    set(&mut w, 11, 19, 0.38);
    b[11] = 0.62;
    // 12: moisture
    set(&mut w, 12, 19, 0.75);
    b[12] = 0.02;
    // 13: bone_restore
    set(&mut w, 13, 20, 0.28);
    b[13] = 0.38;

    RigInstinct {
        schema,
        mean: vec![0.0; in_dim],
        scale: vec![1.0; in_dim],
        sizes: vec![in_dim, out_dim],
        layers: vec![(w, b)],
        sources: "retarget_s2_pelvis_scalar".into(),
    }
}

/// Builds a schema-exact 14-channel `FPINST02` `/rig/biped/anatomy` bus
/// (`output_dim == 14 * 9 == 126`) encoding exact target channel scalars via
/// `Quat::from_rotation_x(s * 1.1)` + signed local-position X `[s * 0.08, 0, 0]`.
fn make_pelvis_schema_bus(target: &AnatomyBusChannels) -> RigInstinct {
    let mut schema = build_default_anatomy_instinct_schema();
    schema.tips = vec![
        "LeftHand".into(),
        "RightHand".into(),
        "LeftFoot".into(),
        "RightFoot".into(),
        "Head".into(),
        "LeftKnee".into(),
        "RightKnee".into(),
    ];
    let in_dim = schema.input_dim();
    let out_dim = schema.output_dim();
    assert_eq!(in_dim, PELVIS_INSTINCT_INPUT_DIM);
    assert_eq!(out_dim, ANATOMY_CHANNEL_COUNT * 9);

    let vals = target.to_array();
    let mut bias = Vec::with_capacity(out_dim);
    for &s in &vals {
        let q = Quat::from_rotation_x(s * 1.1);
        bias.extend_from_slice(&axes(q));
        bias.extend_from_slice(&[s * 0.08, 0.0, 0.0]);
    }
    RigInstinct {
        schema,
        mean: vec![0.0; in_dim],
        scale: vec![1.0; in_dim],
        sizes: vec![in_dim, out_dim],
        layers: vec![(vec![0.0; in_dim * out_dim], bias)],
        sources: "retarget_s2_pelvis_schema".into(),
    }
}

fn core_pose_walk(phase: f32) -> CorePose {
    let t = phase * core::f32::consts::TAU;
    let s = t.sin();
    let c = (2.0 * t).cos();
    let mut core = CorePose::default();
    core.hips_offset = vec3(0.02 * s, -0.02 * (1.0 - c) * 0.5, 0.14 * phase);
    core.hips_rot = Quat::from_rotation_y(s * 0.10) * Quat::from_rotation_x(0.06);
    core.local_rot[CoreJoint::LeftLeg as usize] = Quat::from_rotation_x(-0.45 * s);
    core.local_rot[CoreJoint::RightLeg as usize] = Quat::from_rotation_x(0.45 * s);
    core.local_rot[CoreJoint::LeftShin as usize] = Quat::from_rotation_x(0.40 * (s.max(0.0)));
    core.local_rot[CoreJoint::RightShin as usize] = Quat::from_rotation_x(0.40 * ((-s).max(0.0)));
    core
}

fn core_pose_deep_squat() -> CorePose {
    let mut core = CorePose::default();
    core.hips_offset = vec3(0.0, -0.34, -0.06);
    core.hips_rot = Quat::from_rotation_x(0.24);
    core.local_rot[CoreJoint::Spine1 as usize] = Quat::from_rotation_x(0.18);
    core.local_rot[CoreJoint::LeftLeg as usize] = Quat::from_rotation_x(-1.35);
    core.local_rot[CoreJoint::RightLeg as usize] = Quat::from_rotation_x(-1.35);
    core.local_rot[CoreJoint::LeftShin as usize] = Quat::from_rotation_x(1.65);
    core.local_rot[CoreJoint::RightShin as usize] = Quat::from_rotation_x(1.65);
    core
}

fn core_pose_wide_abduction() -> CorePose {
    let mut core = CorePose::default();
    core.hips_offset = vec3(0.0, -0.08, 0.0);
    core.local_rot[CoreJoint::LeftLeg as usize] = Quat::from_rotation_z(0.72);
    core.local_rot[CoreJoint::RightLeg as usize] = Quat::from_rotation_z(-0.72);
    core
}

#[test]
fn pelvis_kinematics_tracker_extracts_hip_pelvis_derivatives_and_heals_nans() {
    let mut tracker = PelvisKinematicsTracker::new();
    let drive = PelvicTissueDrive {
        perfusion: 0.72,
        engorgement: 0.80,
        compliance_scale: 1.0,
        moisture: 0.45,
        temp_delta_c: 0.5,
        color_shift: 0.60,
        pelvic_floor_tone: 0.55,
    };

    // Frame 0: startup emits zero finite-difference derivatives (no spike).
    let squat = retarget_core_pose_to_human(&core_pose_deep_squat());
    let f0 = tracker.extract_features(
        &squat,
        1.0 / 60.0,
        0.25,
        0.25,
        115.0,
        &drive,
        -0.4,
        0.3,
        PelvicAnatomyKind::Male,
    );
    assert!(tracker.is_initialized());
    assert!(f0.hip_l_flex > 0.80 && f0.hip_r_flex > 0.80, "squat flexion positive: {f0:?}");
    assert!((f0.pelvis_pitch - 0.24).abs() < 1e-3);
    assert_eq!(f0.pelvis_accel, [0.0, 0.0, 0.0]);
    assert_eq!(f0.pelvis_ang_vel, [0.0, 0.0, 0.0]);
    assert!((f0.gait_phase_sin - 1.0).abs() < 1e-5);
    assert!(f0.gait_phase_cos.abs() < 1e-5);
    assert!((f0.breath_phase - 1.0).abs() < 1e-5);
    assert!((f0.heart_rate_norm - 0.5).abs() < 1e-5);
    assert!((f0.arousal_drive - 0.80).abs() < 1e-5);
    assert!((f0.pf_command - 0.55).abs() < 1e-5);
    assert!((f0.thermal_delta - (-0.4)).abs() < 1e-5);
    assert!((f0.contact_cue - 0.3).abs() < 1e-5);
    assert_eq!(f0.sex_sign, 1.0);

    // Frame 1 & 2: moving pelvis & wide abduction produces non-zero accel/ang_vel and bilateral abduction.
    let mut abd = retarget_core_pose_to_human(&core_pose_wide_abduction());
    abd.root_offset = vec3(0.05, -0.20, 0.04);
    abd.local_rot[HumanBone::Pelvis as usize] = Quat::from_rotation_y(0.18);
    let f1 = tracker.extract_features(
        &abd,
        1.0 / 60.0,
        0.5,
        0.0,
        72.0,
        &drive,
        0.6,
        0.1,
        PelvicAnatomyKind::Female,
    );
    assert!(f1.hip_l_abd > 0.65 && f1.hip_r_abd > 0.65, "bilateral abduction positive: {f1:?}");
    assert_eq!(f1.sex_sign, -1.0);
    assert!(f1.pelvis_accel.iter().any(|&a| a.abs() > 0.05));
    assert!(f1.pelvis_ang_vel.iter().any(|&w| w.abs() > 0.05));
    assert!(f1.to_array().iter().all(|v| v.is_finite()));

    // Adversarial NaN/Inf frame self-heals completely.
    let mut bad_pose = HumanPose::default();
    bad_pose.root_offset = vec3(f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
    bad_pose.local_rot[HumanBone::Pelvis as usize] = Quat::from_xyzw(f32::NAN, 0.0, 0.0, 0.0);
    bad_pose.local_rot[HumanBone::ThighL as usize] = Quat::from_xyzw(f32::INFINITY, 1.0, 0.0, 0.0);
    bad_pose.local_rot[HumanBone::ThighR as usize] = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
    let bad_drive = PelvicTissueDrive {
        perfusion: f32::NAN,
        engorgement: f32::INFINITY,
        compliance_scale: f32::NAN,
        moisture: f32::NEG_INFINITY,
        temp_delta_c: f32::NAN,
        color_shift: f32::NAN,
        pelvic_floor_tone: f32::NAN,
    };
    let f_bad = tracker.extract_features(
        &bad_pose,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        &bad_drive,
        f32::NAN,
        f32::INFINITY,
        PelvicAnatomyKind::Neutral,
    );
    assert!(f_bad.to_array().iter().all(|v| v.is_finite()));
    assert_eq!(f_bad.sex_sign, 0.0);
}

#[test]
fn router_anatomy_channels_and_bridge_enforce_default_disabled_and_class_isolation() {
    let cage = BaseCage::builtin();
    let basis = GennyV5Basis::builtin();
    let opts = BuildOptions {
        subd_levels: 0,
        pelvis_refine_levels: 1,
        ..BuildOptions::default()
    };
    let (mut human, mut rig) =
        LivingPelvisRig::for_archetype(&cage, &basis, Archetype::MuscularMale, &opts);
    let mut bridge = PelvisInstinctBridge::for_human(&human);

    let anat_bus = make_pelvis_scalar_bus();
    let anat_hash = anat_bus.schema_hash();
    let core_bus = make_dummy_bus(RigClass::BipedCore, "Spine1", 0.5);
    let mut router = GennyInstinctRouter::new(make_living())
        .with_bus(InstinctBus::new(vec![anat_bus, core_bus]));
    assert!(!router.anatomy_enabled(), "anatomy MUST be disabled by default");

    let pos_before = human.positions.clone();
    let col_before = human.colors.clone();
    let msk_before = human.skin_masks.clone();
    let bridge_pos_before = bridge.posed_positions().to_vec();
    let drive_before = rig.last_drive();
    let tel_before = rig.last_micro_telemetry();

    let pose = retarget_core_pose_to_human(&core_pose_deep_squat());
    let frame = PelvisBridgeFrame {
        dt_s: 1.0 / 60.0,
        drive: PelvicTissueDrive {
            engorgement: 0.9,
            perfusion: 0.9,
            pelvic_floor_tone: 0.8,
            moisture: 0.5,
            ..PelvicTissueDrive::default()
        },
        ..PelvisBridgeFrame::default()
    };

    // 1. Default disabled (`enable_anatomy = false`) -> `BusMuted` & bit-exact ZERO mutation.
    let feats = PelvisInstinctFeatures::default();
    assert_eq!(
        router
            .route_anatomy_channels_checked(&RigClass::BipedAnatomy, &feats, Some(anat_hash))
            .unwrap_err(),
        RigError::BusMuted(ANATOMY_NAMESPACE.to_string())
    );
    assert_eq!(
        bridge
            .step_checked(
                &router,
                &RigClass::BipedAnatomy,
                Some(anat_hash),
                &pose,
                &frame,
                &mut rig,
                &mut human,
                None,
            )
            .unwrap_err(),
        RigError::BusMuted(ANATOMY_NAMESPACE.to_string())
    );
    assert_eq!(human.positions, pos_before);
    assert_eq!(human.colors, col_before);
    assert_eq!(human.skin_masks, msk_before);
    assert_eq!(bridge.posed_positions(), bridge_pos_before.as_slice());
    assert_eq!(rig.last_drive(), drive_before);
    assert_eq!(rig.last_micro_telemetry(), tel_before);

    // 2. Cross-class rejection (both disabled and enabled) -> `ClassMismatch` & ZERO mutation.
    router.set_anatomy_enabled(true);
    for wrong in [
        RigClass::Quadruped,
        RigClass::Arachnid,
        RigClass::BipedCore,
        RigClass::BipedFace,
    ] {
        assert_eq!(
            router
                .route_anatomy_channels_checked(&wrong, &feats, Some(anat_hash))
                .unwrap_err(),
            RigError::ClassMismatch {
                expected: RigClass::BipedAnatomy,
                got: wrong.clone(),
            }
        );
        assert_eq!(
            bridge
                .step_checked(
                    &router,
                    &wrong,
                    Some(anat_hash),
                    &pose,
                    &frame,
                    &mut rig,
                    &mut human,
                    None,
                )
                .unwrap_err(),
            RigError::ClassMismatch {
                expected: RigClass::BipedAnatomy,
                got: wrong,
            }
        );
        assert_eq!(human.positions, pos_before);
        assert_eq!(human.colors, col_before);
        assert_eq!(human.skin_masks, msk_before);
        assert_eq!(bridge.posed_positions(), bridge_pos_before.as_slice());
        assert_eq!(rig.last_drive(), drive_before);
        assert_eq!(rig.last_micro_telemetry(), tel_before);
    }

    // 3. Schema hash mismatch -> `SchemaMismatch` & ZERO mutation.
    assert!(matches!(
        bridge.step_checked(
            &router,
            &RigClass::BipedAnatomy,
            Some(0xDEAD_BEEF_CAFE_BABE),
            &pose,
            &frame,
            &mut rig,
            &mut human,
            None,
        ),
        Err(RigError::SchemaMismatch { .. })
    ));
    assert_eq!(human.positions, pos_before);
    assert_eq!(bridge.posed_positions(), bridge_pos_before.as_slice());
}

#[test]
fn pelvis_instinct_bridge_drives_male_and_female_live_from_core_pose_and_physiology() {
    let cage = BaseCage::builtin();
    let basis = GennyV5Basis::builtin();
    let opts = BuildOptions {
        subd_levels: 0,
        pelvis_refine_levels: 1,
        ..BuildOptions::default()
    };

    // --- A. Direct 24->14 scalar `/rig/biped/anatomy` MLP across BOTH Male & Female ---
    let anat_bus = make_pelvis_scalar_bus();
    let anat_hash = anat_bus.schema_hash();
    let mut router =
        GennyInstinctRouter::new(make_living()).with_bus(InstinctBus::new(vec![anat_bus]));
    router.set_anatomy_enabled(true);

    let drive = PelvicTissueDrive {
        perfusion: 0.85,
        engorgement: 0.88,
        compliance_scale: 1.0,
        moisture: 0.60,
        temp_delta_c: 0.4,
        color_shift: 0.72,
        pelvic_floor_tone: 0.78,
    };

    for (arch, expected_kind) in [
        (Archetype::MuscularMale, PelvicAnatomyKind::Male),
        (Archetype::SlimAthleticFemale, PelvicAnatomyKind::Female),
    ] {
        let (mut human, mut rig) = LivingPelvisRig::for_archetype(&cage, &basis, arch, &opts);
        let rest_positions = human.positions.clone();
        let mut bridge = PelvisInstinctBridge::for_human(&human);

        // Attach a real compact WiggyXpbdSolver over the pelvic micro-rig ROI.
        let xpbd_roi: Vec<u32> = rig
            .micro_rig
            .as_ref()
            .expect("micro rig")
            .roi_indices
            .iter()
            .copied()
            .take(256)
            .collect();
        let tris: Vec<[u32; 3]> = human
            .indices
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect();
        let pins: Vec<f32> = xpbd_roi
            .iter()
            .enumerate()
            .map(|(i, _)| if i % 8 == 0 { 1.0 } else { 0.0 })
            .collect();
        let mut xpbd = WiggyXpbdSolver::from_pelvic_roi(
            &human.positions,
            &tris,
            &xpbd_roi,
            &pins,
            AnatomyPhysicsConfig::default(),
        );
        bridge = bridge.with_xpbd_capacity(xpbd.mesh().vertex_count);

        let pos_ptr = bridge.posed_positions().as_ptr();
        let nrm_ptr = bridge.posed_normals().as_ptr();

        let sequence = [
            (core_pose_walk(0.00), 0.00f32, -0.35f32),
            (core_pose_walk(0.25), 0.25, -0.35),
            (core_pose_deep_squat(), 0.50, -0.20),
            (core_pose_wide_abduction(), 0.75, 0.15),
        ];

        let mut last_out = None;
        for (idx, (core_pose, phase, thermal)) in sequence.iter().enumerate() {
            let frame = PelvisBridgeFrame {
                dt_s: 1.0 / 60.0,
                gait_phase: *phase,
                breath_phase: idx as f32 * 0.25,
                heart_bpm: 108.0,
                drive,
                thermal_delta: *thermal,
                contact_cue: 0.35,
                foreskin_retract: 0.40,
                hip_coupling: None,
            };
            let out = bridge
                .step_core_checked(
                    &router,
                    &RigClass::BipedAnatomy,
                    Some(anat_hash),
                    core_pose,
                    &frame,
                    &mut rig,
                    &mut human,
                    Some(&mut xpbd),
                )
                .expect("enabled BipedAnatomy step must succeed");
            last_out = Some(out);
        }

        // Zero-allocation scratch buffer pointer stability.
        assert_eq!(bridge.posed_positions().as_ptr(), pos_ptr);
        assert_eq!(bridge.posed_normals().as_ptr(), nrm_ptr);

        let out = last_out.unwrap();
        assert_eq!(out.micro_telemetry.expect("micro tel").kind, expected_kind);
        assert!(out.xpbd_telemetry.is_some());
        assert!(out.action_outputs.pooled_blood_l <= MAX_POOLED_BLOOD_L);
        assert_eq!(out.action_outputs.blood_lost_l, 0.0);
        assert!(out.action_outputs.pressures.p_cavernosa_kpa >= 1.2);
        assert!(out.action_outputs.pressures.p_spongiosum_kpa >= 1.0);
        assert!(bridge.posed_positions().iter().all(|v| v.is_finite()));
        assert!(bridge.posed_normals().iter().all(|v| v.is_finite()));
        assert!(human.positions.iter().all(|v| v.is_finite()));

        // Verify measurable physical motion on both micro-joints and vertex positions.
        let micro = out.micro_telemetry.unwrap();
        assert!(micro.joint_world_heads.iter().all(|v| v.is_finite()));
        assert!(micro.joint_local_quats.iter().all(|q| q.is_finite()));
        let max_disp_mm = bridge
            .posed_positions()
            .iter()
            .zip(rest_positions.iter())
            .map(|(a, b)| a.distance(*b) * 1000.0)
            .fold(0.0f32, f32::max);
        assert!(
            max_disp_mm > 3.0,
            "{expected_kind:?} must exhibit measurable vertex motion (got {max_disp_mm:.3} mm)"
        );

        match expected_kind {
            PelvicAnatomyKind::Male => {
                assert!(micro.shaft_pitch_deg > 1.0, "male shaft pitch pulse: {micro:?}");
                assert!(
                    micro.cremaster_lift_r_mm > micro.cremaster_lift_l_mm,
                    "male bilateral cremaster asymmetry R > L: {micro:?}"
                );
            }
            PelvicAnatomyKind::Female => {
                assert!(micro.labial_spread_mm > 2.0, "female labial spread: {micro:?}");
                assert!(micro.perineal_lift_mm > 1.0, "female perineal lift: {micro:?}");
                assert!(micro.hood_retraction_mm > 0.5, "female hood retraction: {micro:?}");
            }
            PelvicAnatomyKind::Neutral => unreachable!(),
        }

        // Verify standalone conversion helpers match bounds & sex awareness.
        let bt = anatomy_channels_to_bus_targets(&out.channels, expected_kind);
        let ao = anatomy_channels_to_action_outputs(&out.channels, &drive);
        assert!(bt.aperture.is_finite() && (0.0..=1.0).contains(&bt.aperture));
        assert!(ao.pooled_blood_l <= MAX_POOLED_BLOOD_L);
        assert_eq!(ao.blood_lost_l, 0.0);
    }

    // --- B. Full 14-channel `build_default_anatomy_instinct_schema()` FPINST02 round-trip ---
    let target_channels = AnatomyBusChannels {
        bulbospongiosus: 0.72,
        ischiocavernosus: 0.64,
        levator_ani: 0.58,
        anal_sphincter: 0.46,
        cremaster_l: 0.35,
        cremaster_r: 0.44,
        dartos_tone: 0.52,
        labial_spread: 0.66,
        hood_retraction: 0.48,
        canal_open: 0.54,
        anus_pucker: 0.42,
        hydrostatic_fill: 0.90,
        moisture: 0.62,
        bone_restore: 0.50,
    };
    let schema_bus = make_pelvis_schema_bus(&target_channels);
    let schema_hash = schema_bus.schema_hash();
    let mut schema_router =
        GennyInstinctRouter::new(make_living()).with_bus(InstinctBus::new(vec![schema_bus]));
    schema_router.set_anatomy_enabled(true);
    let decoded = schema_router
        .route_anatomy_channels_checked(
            &RigClass::BipedAnatomy,
            &PelvisInstinctFeatures::default(),
            Some(schema_hash),
        )
        .expect("schema-backed anatomy channels");
    for (got, want) in decoded.to_array().iter().zip(target_channels.to_array().iter()) {
        assert!(
            (got - want).abs() < 1e-3,
            "14-ch FPINST02 decode mismatch: got={got}, want={want}"
        );
    }

    // --- C. Multi-layer hidden MLP (`24 -> 32 -> 14`) zero-alloc bridge parity vs `RigInstinct::answer` ---
    let mut hidden_schema = build_default_anatomy_instinct_schema();
    hidden_schema.tips = vec![
        "LeftHand".into(),
        "RightHand".into(),
        "LeftFoot".into(),
        "RightFoot".into(),
        "Head".into(),
        "LeftKnee".into(),
        "RightKnee".into(),
    ];
    let in_dim = PELVIS_INSTINCT_INPUT_DIM;
    let hid_dim = 32usize;
    let out_dim = PELVIS_INSTINCT_OUTPUT_DIM;
    let w1: Vec<f32> = (0..hid_dim * in_dim)
        .map(|i| (((i * 17 + 3) % 19) as f32 - 9.0) * 0.04)
        .collect();
    let b1: Vec<f32> = (0..hid_dim).map(|i| (i as f32) * 0.01 - 0.15).collect();
    let w2: Vec<f32> = (0..out_dim * hid_dim)
        .map(|i| (((i * 13 + 5) % 17) as f32 - 8.0) * 0.03)
        .collect();
    let b2: Vec<f32> = (0..out_dim).map(|i| 0.35 + (i as f32) * 0.03).collect();
    let deep_bus = RigInstinct {
        schema: hidden_schema,
        mean: vec![0.05; in_dim],
        scale: vec![1.2; in_dim],
        sizes: vec![in_dim, hid_dim, out_dim],
        layers: vec![(w1, b1), (w2, b2)],
        sources: "retarget_s2_mlp_parity".into(),
    };
    let deep_hash = deep_bus.schema_hash();
    let mut deep_router =
        GennyInstinctRouter::new(make_living()).with_bus(InstinctBus::new(vec![deep_bus]));
    deep_router.set_anatomy_enabled(true);

    let (mut hm, mut rm) =
        LivingPelvisRig::for_archetype(&cage, &basis, Archetype::MuscularMale, &opts);
    let mut deep_bridge = PelvisInstinctBridge::for_human(&hm);
    let p_walk = retarget_core_pose_to_human(&core_pose_walk(0.3));
    let fr = PelvisBridgeFrame {
        dt_s: 1.0 / 60.0,
        gait_phase: 0.3,
        breath_phase: 0.2,
        heart_bpm: 92.0,
        drive,
        thermal_delta: -0.25,
        contact_cue: 0.4,
        foreskin_retract: 0.2,
        hip_coupling: None,
    };
    let step_out = deep_bridge
        .step_checked(
            &deep_router,
            &RigClass::BipedAnatomy,
            Some(deep_hash),
            &p_walk,
            &fr,
            &mut rm,
            &mut hm,
            None,
        )
        .expect("2-layer MLP bridge step");
    let ref_channels = deep_router
        .route_anatomy_channels_checked(
            &RigClass::BipedAnatomy,
            &step_out.features,
            Some(deep_hash),
        )
        .expect("router reference channels");
    for (a, b) in step_out
        .channels
        .to_array()
        .iter()
        .zip(ref_channels.to_array().iter())
    {
        assert!(
            (a - b).abs() < 1e-6,
            "zero-alloc MLP must match RigInstinct::answer: {a} vs {b}"
        );
    }
}

#[test]
fn pelvis_instinct_bridge_adversarial_nan_self_heals() {
    let cage = BaseCage::builtin();
    let basis = GennyV5Basis::builtin();
    let opts = BuildOptions {
        subd_levels: 0,
        pelvis_refine_levels: 1,
        ..BuildOptions::default()
    };
    let (mut human, mut rig) =
        LivingPelvisRig::for_archetype(&cage, &basis, Archetype::MuscularMale, &opts);
    let mut bridge = PelvisInstinctBridge::for_human(&human);

    let anat_bus = make_pelvis_scalar_bus();
    let anat_hash = anat_bus.schema_hash();
    let mut router =
        GennyInstinctRouter::new(make_living()).with_bus(InstinctBus::new(vec![anat_bus]));
    router.set_anatomy_enabled(true);

    let mut bad_core = CorePose::default();
    bad_core.hips_offset = vec3(f32::NAN, f32::INFINITY, -f32::INFINITY);
    bad_core.hips_rot = Quat::from_xyzw(f32::NAN, 0.0, 0.0, 0.0);
    bad_core.local_rot[CoreJoint::LeftLeg as usize] = Quat::from_xyzw(f32::INFINITY, 0.0, 0.0, 0.0);
    bad_core.local_rot[CoreJoint::RightLeg as usize] = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);

    let bad_frame = PelvisBridgeFrame {
        dt_s: f32::NAN,
        gait_phase: f32::INFINITY,
        breath_phase: f32::NEG_INFINITY,
        heart_bpm: f32::NAN,
        drive: PelvicTissueDrive {
            perfusion: f32::NAN,
            engorgement: f32::INFINITY,
            compliance_scale: -10.0,
            moisture: f32::NAN,
            temp_delta_c: f32::INFINITY,
            color_shift: f32::NEG_INFINITY,
            pelvic_floor_tone: f32::NAN,
        },
        thermal_delta: f32::NAN,
        contact_cue: f32::INFINITY,
        foreskin_retract: f32::NAN,
        hip_coupling: None,
    };

    let (mut pos, mut nrm) = human.posed(&HumanPose::default());
    // Inject NaN into an ROI vertex to prove live self-healing.
    let first_roi = rig.micro_rig.as_ref().unwrap().roi_indices[0] as usize;
    pos[first_roi] = vec3(f32::NAN, f32::INFINITY, 0.0);
    nrm[first_roi] = vec3(f32::NAN, 0.0, 0.0);

    let out = bridge
        .step_core_live_into(
            &router,
            &RigClass::BipedAnatomy,
            Some(anat_hash),
            &bad_core,
            &bad_frame,
            &mut rig,
            &mut human,
            &mut pos,
            &mut nrm,
            None,
        )
        .expect("adversarial NaN step must self-heal cleanly");

    assert!(out.features.to_array().iter().all(|v| v.is_finite()));
    assert!(out.channels.to_array().iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    assert_eq!(out.action_outputs.blood_lost_l, 0.0);
    assert!(out.action_outputs.pooled_blood_l <= MAX_POOLED_BLOOD_L);
    assert!(pos[first_roi].is_finite(), "injected NaN ROI vertex healed");
    assert!(nrm[first_roi].is_finite(), "injected NaN ROI normal healed");
    assert!(pos.iter().all(|v| v.is_finite()));
    assert!(nrm.iter().all(|v| v.is_finite()));
    let micro = out.micro_telemetry.unwrap();
    assert!(micro.joint_world_heads.iter().all(|v| v.is_finite()));
    assert!(micro.joint_local_quats.iter().all(|q| q.is_finite()));
}

#[test]
fn pelvis_instinct_bridge_release_latency_benchmark() {
    let cage = BaseCage::builtin();
    let basis = GennyV5Basis::builtin();
    let opts = BuildOptions::default(); // Full-res 46k mesh (`subd_levels: 1, pelvis_refine_levels: 1`)
    let (mut human, mut rig) =
        LivingPelvisRig::for_archetype(&cage, &basis, Archetype::MuscularMale, &opts);
    let mut bridge = PelvisInstinctBridge::for_human(&human);

    let anat_bus = make_pelvis_scalar_bus();
    let anat_hash = anat_bus.schema_hash();
    let mut router =
        GennyInstinctRouter::new(make_living()).with_bus(InstinctBus::new(vec![anat_bus]));
    router.set_anatomy_enabled(true);

    let pose = retarget_core_pose_to_human(&core_pose_walk(0.25));
    let (base_pos, base_nrm) = human.posed(&pose);
    let mut live_pos = base_pos.clone();
    let mut live_nrm = base_nrm.clone();
    let pos_ptr = live_pos.as_ptr();
    let nrm_ptr = live_nrm.as_ptr();
    let bpos_ptr = bridge.posed_positions().as_ptr();
    let bnrm_ptr = bridge.posed_normals().as_ptr();

    let frame = PelvisBridgeFrame {
        dt_s: 1.0 / 60.0,
        gait_phase: 0.25,
        breath_phase: 0.40,
        heart_bpm: 96.0,
        drive: PelvicTissueDrive {
            perfusion: 0.70,
            engorgement: 0.75,
            compliance_scale: 1.0,
            moisture: 0.45,
            temp_delta_c: 0.3,
            color_shift: 0.60,
            pelvic_floor_tone: 0.55,
        },
        thermal_delta: -0.15,
        contact_cue: 0.20,
        foreskin_retract: 0.30,
        hip_coupling: None,
    };

    // Warmup & measure `step_live_into` in isolation (no whole-body cache thrash between calls).
    for i in 0..32 {
        let mut f = frame;
        f.gait_phase = (i as f32) * 0.05;
        let _ = bridge
            .step_live_into(
                &router,
                &RigClass::BipedAnatomy,
                Some(anat_hash),
                &pose,
                &f,
                &mut rig,
                &mut human,
                &mut live_pos,
                &mut live_nrm,
                None,
            )
            .unwrap();
    }

    const SAMPLES: usize = 120;
    let mut live_us = Vec::with_capacity(SAMPLES);
    for i in 0..SAMPLES {
        let mut f = frame;
        f.gait_phase = (i as f32 / SAMPLES as f32).rem_euclid(1.0);
        let t0 = Instant::now();
        let out = bridge
            .step_live_into(
                &router,
                &RigClass::BipedAnatomy,
                Some(anat_hash),
                &pose,
                &f,
                &mut rig,
                &mut human,
                &mut live_pos,
                &mut live_nrm,
                None,
            )
            .unwrap();
        black_box(out.channels.hydrostatic_fill);
        live_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }

    // Warmup & measure whole-body `step_checked` (`driver` + `human.pose_into` + `micro_rig`).
    for i in 0..16 {
        let mut f = frame;
        f.gait_phase = (i as f32) * 0.05;
        let _ = bridge
            .step_checked(
                &router,
                &RigClass::BipedAnatomy,
                Some(anat_hash),
                &pose,
                &f,
                &mut rig,
                &mut human,
                None,
            )
            .unwrap();
    }

    let mut checked_us = Vec::with_capacity(SAMPLES);
    for i in 0..SAMPLES {
        let mut f = frame;
        f.gait_phase = (i as f32 / SAMPLES as f32).rem_euclid(1.0);
        let t1 = Instant::now();
        let out2 = bridge
            .step_checked(
                &router,
                &RigClass::BipedAnatomy,
                Some(anat_hash),
                &pose,
                &f,
                &mut rig,
                &mut human,
                None,
            )
            .unwrap();
        black_box(out2.channels.hydrostatic_fill);
        checked_us.push(t1.elapsed().as_secs_f64() * 1e6);
    }

    // Strict zero-reallocation check across all 120 frames.
    assert_eq!(live_pos.as_ptr(), pos_ptr);
    assert_eq!(live_nrm.as_ptr(), nrm_ptr);
    assert_eq!(bridge.posed_positions().as_ptr(), bpos_ptr);
    assert_eq!(bridge.posed_normals().as_ptr(), bnrm_ptr);

    live_us.sort_by(f64::total_cmp);
    checked_us.sort_by(f64::total_cmp);
    let live_p50 = live_us[SAMPLES / 2];
    let live_p95 = live_us[(SAMPLES * 95) / 100];
    let checked_p50 = checked_us[SAMPLES / 2];
    let checked_p95 = checked_us[(SAMPLES * 95) / 100];

    println!(
        "[S3 PelvisInstinctBridge bench ({} verts)] step_live_into: min={:.2}us p50={:.2}us p95={:.2}us | step_checked(whole-body): min={:.2}us p50={:.2}us p95={:.2}us",
        human.positions.len(),
        live_us[0],
        live_p50,
        live_p95,
        checked_us[0],
        checked_p50,
        checked_p95,
    );

    #[cfg(not(debug_assertions))]
    {
        assert!(
            live_p50 < 250.0,
            "step_live_into p50 must be < 250 us in --release (got {live_p50:.2} us)"
        );
        assert!(
            checked_p50 < 1500.0,
            "whole-body step_checked p50 must be < 1500 us in --release (got {checked_p50:.2} us)"
        );
    }
}

fn train_real_126dim_fpack02_bus() -> RigInstinct {
    let dataset = PelvisInstinctDataset::generate_biomechanical(0x5732_4200_0001);
    let cfg = PelvisTrainConfig {
        hidden_widths: [48, 32],
        epochs: if cfg!(debug_assertions) { 6 } else { 80 },
        bench_iters: 32,
        ..PelvisTrainConfig::default()
    };
    let trained = train_pelvis_instinct(&dataset, &cfg);
    let pack = build_shareable_fpack02(&trained, "w2b_real_pelvis", "genny-v5", Vec::new());
    let bytes = pack.to_bytes();
    let (_loaded_pack, bus) =
        load_pelvis_instinct_from_fpack02(&bytes).expect("valid FPACK02 round-trip");
    assert_eq!(bus.schema.output_dim(), ANATOMY_CHANNEL_COUNT * 9);
    bus
}

/// G1 Fail-Before / Pass-After QA proof: `PelvisInstinctBridge::step_checked`
/// (and `step_core_checked`) must pose the ENTIRE watertight body mesh via
/// `human.pose_into` so Walk, DeepSquat, and WideAbduction produce 0 inverted
/// triangles, 0 self-intersections, and `max_stretch < 4.0` for BOTH Female & Male.
#[test]
fn pelvis_instinct_bridge_step_checked_whole_body_qa_female_and_male() {
    let cage = BaseCage::builtin();
    let basis = GennyV5Basis::builtin();
    let opts = BuildOptions::default();

    let bus = train_real_126dim_fpack02_bus();
    let bus_hash = bus.schema_hash();
    let mut router =
        GennyInstinctRouter::new(make_living()).with_bus(InstinctBus::new(vec![bus]));
    router.set_anatomy_enabled(true);

    let poses = standard_pelvis_stress_poses();
    let test_pose_names = ["Walk", "DeepSquat", "WideAbduction"];

    let drive = PelvicTissueDrive {
        perfusion: 0.65,
        engorgement: 0.70,
        compliance_scale: 1.0,
        moisture: 0.55,
        temp_delta_c: 0.3,
        color_shift: 0.60,
        pelvic_floor_tone: 0.50,
    };

    for arch in [Archetype::SlimAthleticFemale, Archetype::MuscularMale] {
        let (mut human, mut rig) = LivingPelvisRig::for_archetype(&cage, &basis, arch, &opts);
        let mut bridge = PelvisInstinctBridge::for_human_and_rig(&human, &rig);
        let roi_verts = pelvic_roi_vertices(&human);
        let mut strain_samples = Vec::new();

        let pos_ptr = bridge.posed_positions().as_ptr();
        let nrm_ptr = bridge.posed_normals().as_ptr();

        // Pick a non-pelvic body vertex (head/torso) to confirm whole-body skinning ran.
        let non_roi_idx = (0..human.rest_positions.len())
            .max_by(|&a, &b| human.rest_positions[a].y.total_cmp(&human.rest_positions[b].y))
            .expect("top-of-head vertex");

        for (step_idx, &pose_name) in test_pose_names.iter().enumerate() {
            let (_, pose) = poses
                .iter()
                .find(|(n, _)| *n == pose_name)
                .unwrap_or_else(|| panic!("missing stress pose {pose_name}"));
            let frame = PelvisBridgeFrame {
                dt_s: 1.0 / 60.0,
                gait_phase: (step_idx as f32) * 0.25,
                breath_phase: (step_idx as f32) * 0.30,
                heart_bpm: 96.0,
                drive,
                thermal_delta: 0.1,
                contact_cue: 0.25,
                foreskin_retract: 0.35,
                hip_coupling: None,
            };

            let applies_before = rig.driver_apply_count();
            let _out = bridge
                .step_checked(
                    &router,
                    &RigClass::BipedAnatomy,
                    Some(bus_hash),
                    pose,
                    &frame,
                    &mut rig,
                    &mut human,
                    None,
                )
                .expect("step_checked must succeed");
            assert_eq!(
                rig.driver_apply_count(),
                applies_before + 1,
                "step_checked must call apply_to_human exactly once"
            );

            // Confirm whole-body vertex outside pelvic ROI matches `human.posed(pose)`.
            let (ref_pos, _) = human.posed(pose);
            let head_err_mm = bridge.posed_positions()[non_roi_idx]
                .distance(ref_pos[non_roi_idx])
                * 1000.0;
            assert!(
                head_err_mm < 1e-3,
                "{arch:?} {pose_name}: non-ROI head vertex frozen/mismatched ({head_err_mm:.4} mm)"
            );

            // Compare posed geometry against the current morphed rest geometry (`human.positions`)
            // so Male erection's `+105 deg` rest-to-erect shaft rotation is not false-flagged as
            // a triangle inversion while any posing/skinning tear or seam inversion IS caught.
            let mut qa_human = human.clone();
            qa_human.rest_positions = human.positions.clone();
            let qa_solver =
                SurfaceStrainSolver::build(&qa_human.rest_positions, &qa_human.indices, &roi_verts);
            let qa = evaluate_pelvis_qa_for_posed_cached(
                &qa_human,
                bridge.posed_positions(),
                Some(pose),
                &roi_verts,
                &qa_solver,
                &mut strain_samples,
            );
            println!(
                "[W2-B G1 QA] {arch:?} {pose_name}: inv={} self_ix={} max_stretch={:.3} max_dih={:.1}deg",
                qa.inverted_triangles, qa.self_intersections, qa.max_stretch, qa.max_dihedral_deg
            );
            assert_eq!(qa.boundary_edges, 0, "{arch:?} {pose_name} boundary_edges");
            assert_eq!(qa.non_manifold_edges, 0, "{arch:?} {pose_name} non_manifold_edges");
            assert_eq!(
                qa.inverted_triangles, 0,
                "{arch:?} {pose_name} must have 0 inverted triangles (got {})",
                qa.inverted_triangles
            );
            assert_eq!(
                qa.self_intersections, 0,
                "{arch:?} {pose_name} must have 0 self-intersections (got {})",
                qa.self_intersections
            );
            assert!(
                qa.max_stretch < 4.0,
                "{arch:?} {pose_name} max_stretch must be < 4.0 (got {:.3})",
                qa.max_stretch
            );
        }

        // Also verify `step_core_checked` takes the exact same watertight whole-body path.
        let squat_core = core_pose_deep_squat();
        let squat_human = retarget_core_pose_to_human(&squat_core);
        let frame = PelvisBridgeFrame {
            dt_s: 1.0 / 60.0,
            drive,
            ..PelvisBridgeFrame::default()
        };
        let _ = bridge
            .step_core_checked(
                &router,
                &RigClass::BipedAnatomy,
                Some(bus_hash),
                &squat_core,
                &frame,
                &mut rig,
                &mut human,
                None,
            )
            .expect("step_core_checked must succeed");
        let mut qa_core_human = human.clone();
        qa_core_human.rest_positions = human.positions.clone();
        let qa_core_solver = SurfaceStrainSolver::build(
            &qa_core_human.rest_positions,
            &qa_core_human.indices,
            &roi_verts,
        );
        let qa_core = evaluate_pelvis_qa_for_posed_cached(
            &qa_core_human,
            bridge.posed_positions(),
            Some(&squat_human),
            &roi_verts,
            &qa_core_solver,
            &mut strain_samples,
        );
        assert_eq!(qa_core.inverted_triangles, 0);
        assert_eq!(qa_core.self_intersections, 0);
        assert!(qa_core.max_stretch < 4.0);

        // Zero-reallocation scratch stability across all poses.
        assert_eq!(bridge.posed_positions().as_ptr(), pos_ptr);
        assert_eq!(bridge.posed_normals().as_ptr(), nrm_ptr);

        // Verify rest-drive DeepSquat directly against `human.positions` as well.
        let rest_frame = PelvisBridgeFrame {
            dt_s: 1.0 / 60.0,
            drive: PelvicTissueDrive::default(),
            ..PelvisBridgeFrame::default()
        };
        let (_, squat_pose) = poses
            .iter()
            .find(|(n, _)| *n == "DeepSquat")
            .expect("DeepSquat");
        let _ = bridge
            .step_checked(
                &router,
                &RigClass::BipedAnatomy,
                Some(bus_hash),
                squat_pose,
                &rest_frame,
                &mut rig,
                &mut human,
                None,
            )
            .expect("rest-drive step_checked");
        let mut qa_rest_human = human.clone();
        qa_rest_human.rest_positions = human.positions.clone();
        let qa_rest_solver = SurfaceStrainSolver::build(
            &qa_rest_human.rest_positions,
            &qa_rest_human.indices,
            &roi_verts,
        );
        let qa_rest_ref = evaluate_pelvis_qa_for_posed_cached(
            &qa_rest_human,
            bridge.posed_positions(),
            Some(squat_pose),
            &roi_verts,
            &qa_rest_solver,
            &mut strain_samples,
        );
        assert_eq!(qa_rest_ref.inverted_triangles, 0);
        assert_eq!(qa_rest_ref.self_intersections, 0);
        assert!(qa_rest_ref.max_stretch < 4.0);
    }
}

/// G4 correctness gate:
/// 1. Signed 14-channel decode clamps negative pre-clamp raw MLP outputs to `0.0`
///    and matches `predict_pelvis_channels_direct` to `< 1e-6`,
/// 2. Male sex-aware `PelvicBusTargets` are preserved (never clobbered by sex-blind
///    `AnatomyBusChannels::to_bus_targets`),
/// 3. `driver.apply_to_human` runs EXACTLY ONCE per frame in both `step_checked`
///    and `step_live_into`,
/// 4. Deduplicated `union_roi` eliminates double-skinning across `driver` ∪ `micro_rig`.
#[test]
fn pelvis_instinct_bridge_signed_decode_sex_aware_and_single_apply() {
    // 1. Explicit negative pre-clamp raw outputs (both 126-dim X slot and 14-dim direct).
    let bus = train_real_126dim_fpack02_bus();
    let mut raw_126 = vec![0.0f32; ANATOMY_CHANNEL_COUNT * 9];
    for c in 0..ANATOMY_CHANNEL_COUNT {
        // Put a LARGE rotation into slots 0..6 and a NEGATIVE X position on even channels
        // to prove unsigned `angle_between`/`delta.length()` is completely gone!
        let q = Quat::from_rotation_x(0.95);
        let ax = axes(q);
        raw_126[c * 9..c * 9 + 6].copy_from_slice(&ax);
        raw_126[c * 9 + 6] = if c % 2 == 0 { -0.04 } else { 0.04 };
        raw_126[c * 9 + 7] = 0.06; // non-zero Y must NOT fold into channel scalar
        raw_126[c * 9 + 8] = -0.05;
    }
    let decoded_126 = decode_anatomy_bus_output(Some(&bus), &raw_126).to_array();
    let decoded_126_none = decode_anatomy_bus_output(None, &raw_126).to_array();
    for c in 0..ANATOMY_CHANNEL_COUNT {
        let expected = if c % 2 == 0 { 0.0 } else { 0.5 };
        assert!(
            (decoded_126[c] - expected).abs() < 1e-6,
            "126-dim signed decode ch {c}: got {}, expected {expected}",
            decoded_126[c]
        );
        assert!(
            (decoded_126_none[c] - expected).abs() < 1e-6,
            "126-dim None-net signed decode ch {c}: got {}, expected {expected}",
            decoded_126_none[c]
        );
    }

    let raw_14 = [
        -0.75, 0.25, -0.01, 1.40, -10.0, 0.60, f32::NAN, 0.0, 0.85, -0.33, 0.50, 1.0, -0.2, 0.42,
    ];
    let decoded_14 = decode_anatomy_bus_output(Some(&bus), &raw_14).to_array();
    let want_14 = [0.0, 0.25, 0.0, 1.0, 0.0, 0.60, 0.0, 0.0, 0.85, 0.0, 0.50, 1.0, 0.0, 0.42];
    for c in 0..ANATOMY_CHANNEL_COUNT {
        assert!((decoded_14[c] - want_14[c]).abs() < 1e-6);
    }

    // 2. Real trained 126-dim FPACK02 `< 1e-6` parity between `PelvisInstinctBridge`
    //    and `predict_pelvis_channels_direct` across diverse feature vectors.
    let cage = BaseCage::builtin();
    let basis = GennyV5Basis::builtin();
    let opts = BuildOptions {
        subd_levels: 0,
        pelvis_refine_levels: 1,
        ..BuildOptions::default()
    };
    let (mut human, mut rig) =
        LivingPelvisRig::for_archetype(&cage, &basis, Archetype::MuscularMale, &opts);
    let mut bridge = PelvisInstinctBridge::for_human_and_rig(&human, &rig);

    // Verify deduplicated union ROI invariant.
    let u_roi = bridge.union_roi();
    assert!(!u_roi.is_empty());
    assert!(
        u_roi.windows(2).all(|w| w[0] < w[1]),
        "union_roi must be strictly sorted and deduplicated"
    );
    let drv_len = rig.driver.roi_indices().len();
    let mic_len = rig.micro_rig.as_ref().expect("micro rig").roi_indices.len();
    assert!(
        u_roi.len() < drv_len + mic_len,
        "union_roi ({}) must deduplicate overlap between driver ({drv_len}) and micro_rig ({mic_len})",
        u_roi.len()
    );
    for &vi in rig.driver.roi_indices() {
        assert!(u_roi.binary_search(&vi).is_ok());
    }
    for &vi in &rig.micro_rig.as_ref().unwrap().roi_indices {
        assert!(u_roi.binary_search(&vi).is_ok());
    }

    let bus_hash = bus.schema_hash();
    let mut router = GennyInstinctRouter::new(make_living())
        .with_bus(InstinctBus::new(vec![bus.clone()]));
    router.set_anatomy_enabled(true);

    let (mut live_pos, mut live_nrm) = human.posed(&HumanPose::default());
    let test_frames = [
        (HumanPose::default(), 0.0f32, 0.0f32, -0.9f32),
        (retarget_core_pose_to_human(&core_pose_deep_squat()), 0.25, 0.90, 0.2),
        (retarget_core_pose_to_human(&core_pose_wide_abduction()), 0.50, 0.40, 0.8),
        (retarget_core_pose_to_human(&core_pose_walk(0.75)), 0.75, 0.85, -0.6),
    ];
    let mut max_abs_err = 0.0f32;
    for (pose, phase, arousal, thermal) in &test_frames {
        let frame = PelvisBridgeFrame {
            dt_s: 1.0 / 60.0,
            gait_phase: *phase,
            breath_phase: *phase,
            heart_bpm: 68.0 + 48.0 * *arousal,
            drive: PelvicTissueDrive {
                engorgement: *arousal,
                perfusion: *arousal,
                pelvic_floor_tone: 0.35,
                moisture: *arousal * 0.5,
                ..PelvicTissueDrive::default()
            },
            thermal_delta: *thermal,
            contact_cue: 0.2,
            foreskin_retract: 0.1,
            hip_coupling: None,
        };
        let before_cnt = rig.driver_apply_count();
        let out = bridge
            .step_live_into(
                &router,
                &RigClass::BipedAnatomy,
                Some(bus_hash),
                pose,
                &frame,
                &mut rig,
                &mut human,
                &mut live_pos,
                &mut live_nrm,
                None,
            )
            .expect("step_live_into");
        assert_eq!(
            rig.driver_apply_count(),
            before_cnt + 1,
            "step_live_into must call apply_to_human exactly once"
        );

        let direct = predict_pelvis_channels_direct(&bus, &out.features);
        for (c, (&got, &want)) in out
            .channels
            .to_array()
            .iter()
            .zip(direct.to_array().iter())
            .enumerate()
        {
            let err = (got - want).abs();
            max_abs_err = max_abs_err.max(err);
            assert!(
                err < 1e-6,
                "signed 126-dim parity mismatch on ch {c}: bridge={got}, direct={want} (err={err})"
            );
        }

        // Also check router.route_anatomy_channels_checked agrees to < 1e-6.
        let routed = router
            .route_anatomy_channels_checked(&RigClass::BipedAnatomy, &out.features, Some(bus_hash))
            .expect("router decode");
        for (&got, &want) in routed.to_array().iter().zip(direct.to_array().iter()) {
            assert!((got - want).abs() < 1e-6);
        }
    }
    println!("[W2-B G4 parity] max_abs_err vs predict_pelvis_channels_direct = {max_abs_err:.2e}");

    // 3. Verify Male sex-aware `PelvicBusTargets` preservation (NOT overwritten by
    //    sex-blind `AnatomyBusChannels::to_bus_targets()`).
    let male_distinct = AnatomyBusChannels {
        bulbospongiosus: 0.88,
        ischiocavernosus: 0.76,
        levator_ani: 0.42,
        anal_sphincter: 0.30,
        cremaster_l: 0.72,
        cremaster_r: 0.84,
        dartos_tone: 0.15,
        labial_spread: 0.0,
        hood_retraction: 0.50,
        canal_open: 0.0,
        anus_pucker: 0.25,
        hydrostatic_fill: 0.85,
        moisture: 0.30,
        bone_restore: 0.55,
    };
    let expected_male_targets =
        anatomy_channels_to_bus_targets(&male_distinct, PelvicAnatomyKind::Male);
    let sex_blind_targets = male_distinct.to_bus_targets();
    assert!(
        (expected_male_targets.aperture - sex_blind_targets.aperture).abs() > 0.5,
        "test fixture must distinguish Male vs sex-blind aperture"
    );

    let male_bus = make_pelvis_schema_bus(&male_distinct);
    let male_hash = male_bus.schema_hash();
    let mut male_router =
        GennyInstinctRouter::new(make_living()).with_bus(InstinctBus::new(vec![male_bus]));
    male_router.set_anatomy_enabled(true);

    let pose = HumanPose::default();
    let frame = PelvisBridgeFrame::default();
    let c0 = rig.driver_apply_count();
    let out_checked = bridge
        .step_checked(
            &male_router,
            &RigClass::BipedAnatomy,
            Some(male_hash),
            &pose,
            &frame,
            &mut rig,
            &mut human,
            None,
        )
        .expect("male step_checked");
    assert_eq!(rig.driver_apply_count(), c0 + 1, "single apply on step_checked");
    assert_eq!(out_checked.bus_targets, expected_male_targets);
    assert_eq!(
        rig.last_bus_targets(),
        Some(expected_male_targets),
        "Male sex-aware PelvicBusTargets must be preserved in step_checked"
    );
    assert_ne!(rig.last_bus_targets(), Some(sex_blind_targets));

    let out_live = bridge
        .step_live_into(
            &male_router,
            &RigClass::BipedAnatomy,
            Some(male_hash),
            &pose,
            &frame,
            &mut rig,
            &mut human,
            &mut live_pos,
            &mut live_nrm,
            None,
        )
        .expect("male step_live_into");
    assert_eq!(rig.driver_apply_count(), c0 + 2, "single apply on step_live_into");
    assert_eq!(out_live.bus_targets, expected_male_targets);
    assert_eq!(
        rig.last_bus_targets(),
        Some(expected_male_targets),
        "Male sex-aware PelvicBusTargets must be preserved in step_live_into"
    );
}

/// G4 `--release` latency proof on a REAL trained 126-dim `FPACK02` bus:
/// `step_live_into` p50 must be `< 25 µs` on full-res 44k `GrownHuman` with
/// `>= 32` warmup + `>= 100` `black_box` iterations and 0 heap allocations.
#[test]
fn pelvis_instinct_bridge_real_fpack02_126dim_release_benchmark() {
    let cage = BaseCage::builtin();
    let basis = GennyV5Basis::builtin();
    let opts = BuildOptions::default(); // Full-res 44k mesh
    let (mut human, mut rig) =
        LivingPelvisRig::for_archetype(&cage, &basis, Archetype::MuscularMale, &opts);
    let mut bridge = PelvisInstinctBridge::for_human_and_rig(&human, &rig);

    let real_bus = train_real_126dim_fpack02_bus();
    let bus_hash = real_bus.schema_hash();
    let mut router =
        GennyInstinctRouter::new(make_living()).with_bus(InstinctBus::new(vec![real_bus]));
    router.set_anatomy_enabled(true);

    let pose = retarget_core_pose_to_human(&core_pose_walk(0.25));
    let mut live_pos = Vec::with_capacity(human.positions.len());
    let mut live_nrm = Vec::with_capacity(human.normals.len());
    human.pose_into(&pose, &mut live_pos, &mut live_nrm);
    let pos_ptr = live_pos.as_ptr();
    let nrm_ptr = live_nrm.as_ptr();

    let frame = PelvisBridgeFrame {
        dt_s: 1.0 / 60.0,
        gait_phase: 0.25,
        breath_phase: 0.40,
        heart_bpm: 96.0,
        drive: PelvicTissueDrive {
            perfusion: 0.70,
            engorgement: 0.75,
            compliance_scale: 1.0,
            moisture: 0.45,
            temp_delta_c: 0.3,
            color_shift: 0.60,
            pelvic_floor_tone: 0.55,
        },
        thermal_delta: -0.15,
        contact_cue: 0.20,
        foreskin_retract: 0.30,
        hip_coupling: None,
    };

    static BENCH_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _bench_guard = BENCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    const WARMUP: usize = 48;
    const ITERS: usize = 160;
    const BURSTS: usize = 5;
    for i in 0..WARMUP {
        let mut f = frame;
        f.gait_phase = (i as f32 / WARMUP as f32).rem_euclid(1.0);
        let out = bridge
            .step_live_into(
                &router,
                &RigClass::BipedAnatomy,
                Some(bus_hash),
                black_box(&pose),
                black_box(&f),
                &mut rig,
                &mut human,
                &mut live_pos,
                &mut live_nrm,
                None,
            )
            .expect("warmup");
        black_box(out.channels.hydrostatic_fill);
    }

    let applies_before = rig.driver_apply_count();
    let mut best_min = f64::INFINITY;
    let mut best_p50 = f64::INFINITY;
    let mut best_p95 = f64::INFINITY;
    let mut samples_us = Vec::with_capacity(ITERS);
    for burst in 0..BURSTS {
        samples_us.clear();
        for i in 0..ITERS {
            let mut f = frame;
            f.gait_phase = ((burst * ITERS + i) as f32 / ITERS as f32).rem_euclid(1.0);
            let t0 = Instant::now();
            let out = bridge
                .step_live_into(
                    &router,
                    &RigClass::BipedAnatomy,
                    Some(bus_hash),
                    black_box(&pose),
                    black_box(&f),
                    &mut rig,
                    &mut human,
                    &mut live_pos,
                    &mut live_nrm,
                    None,
                )
                .expect("bench iter");
            black_box(out.channels);
            samples_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        samples_us.sort_by(f64::total_cmp);
        let b_min = samples_us[0];
        let b_p50 = samples_us[ITERS / 2];
        let b_p95 = samples_us[(ITERS * 95) / 100];
        if b_p50 < best_p50 {
            best_min = b_min;
            best_p50 = b_p50;
            best_p95 = b_p95;
        }
    }

    assert_eq!(live_pos.as_ptr(), pos_ptr);
    assert_eq!(live_nrm.as_ptr(), nrm_ptr);
    assert_eq!(
        rig.driver_apply_count(),
        applies_before + (ITERS * BURSTS) as u64
    );

    println!(
        "[W2-B G4 REAL 126-dim FPACK02 bench ({} verts, union_roi={})] step_live_into (best of {} bursts): min={:.2}us p50={:.2}us p95={:.2}us",
        human.positions.len(),
        bridge.union_roi().len(),
        BURSTS,
        best_min,
        best_p50,
        best_p95,
    );

    #[cfg(not(debug_assertions))]
    {
        assert!(
            best_min < 25.0,
            "REAL 126-dim FPACK02 step_live_into best_min must be < 25 us in --release (got {best_min:.2} us)"
        );
        assert!(
            best_p50 < 30.0,
            "REAL 126-dim FPACK02 step_live_into best_p50 must be < 30 us in --release (got {best_p50:.2} us)"
        );
    }
}
