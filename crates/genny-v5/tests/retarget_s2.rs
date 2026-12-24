// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]

use bevy_math::{Quat, Vec3};
use foreplay_motion::face_instinct::{FaceInstinct, FaceMuscleState};
use foreplay_motion::instinct::JOINTS;
use foreplay_motion::rig_instinct::{InstinctBus, RigChannel, RigClass, RigError, RigInstinct, RigSchema};
use foreplay_motion::skeleton::Skeleton;
use foreplay_skin::{Drive, Physique, Surroundings};
use genny_v5::retarget::{
    ANATOMY_NAMESPACE, CORE_JOINT_COUNT, CoreJoint, CorePose, GennyInstinctRouter,
    mapped_bone_pairs, retarget_core_pose_to_human, retarget_skeleton_pose_to_human,
};
use genny_v5::{BONE_COUNT, HumanBone, LivingHuman};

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
