// SPDX-License-Identifier: GPL-3.0-only

//! Integration tests for `genny-pelvis`.

use bevy_math::{Vec2, Vec3};
use foreplay_anatomy::{AnatomyDna, generate_anatomy};
use foreplay_physiology::{Activity, Bed, Group, Physiology, Subject};
use genny_pelvis::{
    EmptySurfaceProvider, MAX_PELVIS_POOLED_BLOOD_L, PELVIC_BONE_NAMES, PELVIC_LANDMARK_IDS,
    PelvicAnchorFrame, PelvicParameters, PelvicSurfaceMetadata, PelvicSurfaceOutput,
    PelvicSurfaceProvider, PelvicTissueDrive, PelvisPhysiologyConfig, PelvisPhysiologyPlugin,
    PelvisStimulus, PhysiologySnapshot, RegionalPlugin, skin_surface_tuple,
    tissue_mechanics_tuple, to_skin_surface, to_tissue_mechanics,
};

struct StubSurfaceProvider;

impl PelvicSurfaceProvider for StubSurfaceProvider {
    fn id(&self) -> &'static str {
        "test.pelvis.stub"
    }

    fn build(
        &self,
        anchors: &PelvicAnchorFrame,
        params: &PelvicParameters,
        drive: &PelvicTissueDrive,
    ) -> PelvicSurfaceOutput {
        let p = params.sanitized();
        let d = drive.sanitized();
        let origin = anchors.pelvic_floor_center();
        let r = 0.01 * p.scale * (1.0 + 0.25 * d.engorgement);
        let positions = vec![
            origin + Vec3::new(-r, 0.0, 0.0),
            origin + Vec3::new(r, 0.0, 0.0),
            origin + Vec3::new(0.0, 0.0, r),
        ];
        let normals = vec![Vec3::Y; 3];
        let indices = vec![0, 1, 2];
        let uvs = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.5, 1.0),
        ];
        let color_shifts = vec![d.color_shift; 3];
        PelvicSurfaceOutput {
            positions,
            normals,
            indices,
            uvs,
            color_shifts,
            metadata: PelvicSurfaceMetadata {
                provider_id: self.id(),
                region_tag: "pelvis.stub",
                anchor_origin: origin,
                is_empty: false,
                vertex_count: 3,
                triangle_count: 1,
            },
        }
    }
}

#[test]
fn resting_plugin_matches_unplugged_baseline() {
    let who = Subject::default();
    let doing = Activity::rest();
    let mut base = Physiology::new(who);
    let mut plugged = Physiology::new(who);
    let mut pelvis = PelvisPhysiologyPlugin::new();

    assert_eq!(pelvis.id(), "genny.pelvis");
    base.advance(300.0, &doing);
    let drive = plugged
        .advance_with_plugins(300.0, &doing, &mut [&mut pelvis])
        .expect("genny-pelvis emits drive");

    assert_eq!(drive, PelvicTissueDrive::default());
    assert_eq!(plugged.pooled_blood_l(), 0.0);
    assert_eq!(plugged.blood.lost_l, 0.0);
    assert!((base.blood.map - plugged.blood.map).abs() < 1e-5);
    assert!((base.blood.cvp - plugged.blood.cvp).abs() < 1e-5);
    assert!((base.blood.heart_bpm - plugged.blood.heart_bpm).abs() < 1e-5);
    assert!((base.blood.blood_l - plugged.blood.blood_l).abs() < 1e-5);
    assert!((base.breath.ventilation - plugged.breath.ventilation).abs() < 1e-5);
}

#[test]
fn closed_loop_arousal_plateau_and_reversible_detumescence() {
    let who = Subject::default();
    let doing = Activity::rest();
    let mut body = Physiology::new(who);
    body.advance(10.0 * 60.0, &doing);

    let baseline_blood = body.blood.blood_l;
    let baseline_cvp = body.blood.cvp;
    let baseline_hr = body.blood.heart_bpm;
    let baseline_vent = body.breath.ventilation;
    let baseline_other_flow = body.blood.flow[Bed::Other];

    let mut pelvis = PelvisPhysiologyPlugin::new();
    pelvis.set_stimulus(PelvisStimulus {
        arousal: 1.0,
        pelvic_floor_command: 0.4,
        thermal_delta_c: 0.5,
    });

    // Step across the ramp and verify smooth rise (allowing tiny closed-loop
    // baroreflex/sympathetic settling once near plateau).
    let mut prev_engorgement = 0.0;
    let mut last_drive = PelvicTissueDrive::default();
    for step in 0..18 {
        last_drive = body
            .advance_with_plugins(10.0, &doing, &mut [&mut pelvis])
            .expect("drive during arousal");
        let tol = if step < 10 { 0.0 } else { 1e-3 };
        assert!(
            last_drive.engorgement + tol >= prev_engorgement,
            "engorgement should rise smoothly (step {step}): {} < {prev_engorgement}",
            last_drive.engorgement
        );
        prev_engorgement = last_drive.engorgement;
        assert!(
            body.pooled_blood_l() <= MAX_PELVIS_POOLED_BLOOD_L + 1e-6,
            "pooled {} exceeded cap",
            body.pooled_blood_l()
        );
        assert_eq!(body.blood.lost_l, 0.0);
    }

    // Plateau assertions on tissue drive.
    assert!(last_drive.perfusion > 0.70, "perfusion {}", last_drive.perfusion);
    assert!(
        last_drive.engorgement > 0.65,
        "engorgement {}",
        last_drive.engorgement
    );
    assert!(
        last_drive.compliance_scale < 0.80,
        "compliance_scale {}",
        last_drive.compliance_scale
    );
    assert!(last_drive.moisture > 0.60, "moisture {}", last_drive.moisture);
    assert!(
        last_drive.temp_delta_c > 1.0,
        "temp_delta_c {}",
        last_drive.temp_delta_c
    );
    assert!(
        last_drive.color_shift > 0.65,
        "color_shift {}",
        last_drive.color_shift
    );
    assert!(
        last_drive.pelvic_floor_tone > 0.35,
        "pelvic_floor_tone {}",
        last_drive.pelvic_floor_tone
    );

    // Closed-loop cardiovascular & respiratory coupling.
    let pooled_peak = body.pooled_blood_l();
    assert!(pooled_peak > 0.09 && pooled_peak <= MAX_PELVIS_POOLED_BLOOD_L + 1e-6);
    assert!((body.blood.blood_l - (baseline_blood - pooled_peak)).abs() < 1e-4);
    assert_eq!(body.blood.lost_l, 0.0);
    assert!(
        body.blood.cvp < baseline_cvp,
        "cvp {} should drop from {baseline_cvp}",
        body.blood.cvp
    );
    assert!(
        body.blood.heart_bpm > baseline_hr + 4.0,
        "hr {} should rise from {baseline_hr}",
        body.blood.heart_bpm
    );
    assert!(
        body.breath.ventilation > baseline_vent + 0.5,
        "ventilation {} should rise from {baseline_vent}",
        body.breath.ventilation
    );
    assert!(
        body.blood.flow[Bed::Other] > baseline_other_flow + 0.1,
        "Bed::Other flow {} should rise from {baseline_other_flow}",
        body.blood.flow[Bed::Other]
    );
    assert!(body.bracing(Group::Trunk) > 0.2);

    // Detumescence returns cleanly to neutral baseline and exact blood volume.
    pelvis.set_stimulus(PelvisStimulus::default());
    let recovered = body
        .advance_with_plugins(15.0 * 60.0, &doing, &mut [&mut pelvis])
        .expect("drive during recovery");

    assert_eq!(recovered, PelvicTissueDrive::default());
    assert_eq!(body.pooled_blood_l(), 0.0);
    assert_eq!(body.blood.lost_l, 0.0);
    assert!(
        (body.blood.blood_l - baseline_blood).abs() < 1e-5,
        "blood {} did not restore to {baseline_blood}",
        body.blood.blood_l
    );
    assert!((body.blood.cvp - baseline_cvp).abs() < 0.25);
    assert!((body.blood.heart_bpm - baseline_hr).abs() < 2.0);
    assert!((body.breath.ventilation - baseline_vent).abs() < 0.6);
}

#[test]
fn hostile_stimulus_and_snapshot_stay_finite_and_bounded() {
    let mut cfg = PelvisPhysiologyConfig::default();
    cfg.max_pooled_blood_l = 99.0; // must clamp to <= MAX_PELVIS_POOLED_BLOOD_L
    cfg.max_extra_flow_l_min = f32::NAN;
    let mut pelvis = PelvisPhysiologyPlugin::with_config(cfg);
    assert!((pelvis.config().max_pooled_blood_l - MAX_PELVIS_POOLED_BLOOD_L).abs() < 1e-6);

    pelvis.set_stimulus(PelvisStimulus {
        arousal: f32::INFINITY,
        pelvic_floor_command: f32::NAN,
        thermal_delta_c: 500.0,
    });
    assert_eq!(pelvis.stimulus().arousal, 0.0);
    assert_eq!(pelvis.stimulus().pelvic_floor_command, 0.0);
    assert_eq!(pelvis.stimulus().thermal_delta_c, 10.0);

    let hostile_snap = PhysiologySnapshot {
        who: Subject::default(),
        map_mmhg: f32::NAN,
        cvp_mmhg: f32::NEG_INFINITY,
        heart_bpm: 900.0,
        cardiac_output_l_min: -5.0,
        blood_volume_l: f32::INFINITY,
        sympathetic: 5.0,
        vagal: -2.0,
        core_c: f32::NAN,
        sao2: 2.0,
        paco2_mmhg: -10.0,
        lactate_mmol: 99.0,
        ph: 7.4,
        trunk_effort: f32::NAN,
        trunk_capacity: 1.0,
        hip_effort: 4.0,
        hip_capacity: 1.0,
        upright: 1.0,
        fear: f32::NEG_INFINITY,
    };
    let coupling = pelvis.step(0.1, &hostile_snap);
    assert!(coupling.extra_flow_l_min.is_finite());
    assert!(coupling.pooled_blood_l.is_finite() && coupling.pooled_blood_l <= MAX_PELVIS_POOLED_BLOOD_L);
    assert!(coupling.extra_vo2_l_min.is_finite());
    assert!(coupling.sympathetic_delta.is_finite());
    assert!(coupling.vagal_delta.is_finite());
    assert!(coupling.ventilation_drive.is_finite());
    assert!(coupling.pelvic_floor_effort.is_finite());
    let drive = pelvis.tissue_drive().unwrap();
    assert!(drive.compliance_scale > 0.0 && drive.compliance_scale.is_finite());
}

#[test]
fn hypotension_and_hypovolemia_limit_engorgement() {
    let mut normotensive = PelvisPhysiologyPlugin::new();
    let mut hypotensive = PelvisPhysiologyPlugin::new();
    let stim = PelvisStimulus {
        arousal: 1.0,
        pelvic_floor_command: 0.0,
        thermal_delta_c: 0.0,
    };
    normotensive.set_stimulus(stim);
    hypotensive.set_stimulus(stim);

    let normal_snap = PhysiologySnapshot {
        who: Subject::default(),
        map_mmhg: 92.0,
        cvp_mmhg: 3.7,
        heart_bpm: 65.0,
        cardiac_output_l_min: 5.2,
        blood_volume_l: 5.0,
        sympathetic: 0.25,
        vagal: 0.75,
        core_c: 36.9,
        sao2: 0.97,
        paco2_mmhg: 40.0,
        lactate_mmol: 1.0,
        ph: 7.4,
        trunk_effort: 0.0,
        trunk_capacity: 1.0,
        hip_effort: 0.0,
        hip_capacity: 1.0,
        upright: 0.0,
        fear: 0.0,
    };
    let shock_snap = PhysiologySnapshot {
        map_mmhg: 48.0,
        blood_volume_l: 2.3,
        sympathetic: 0.9,
        vagal: 0.1,
        ..normal_snap
    };

    for _ in 0..1200 {
        let _ = normotensive.step(0.1, &normal_snap);
        let _ = hypotensive.step(0.1, &shock_snap);
    }

    assert!(normotensive.engorgement() > 0.75);
    assert!(
        hypotensive.engorgement() < 0.05,
        "engorgement under shock {} should stay severely limited",
        hypotensive.engorgement()
    );
}

#[cfg(feature = "skin")]
#[test]
fn living_body_step_with_genny_pelvis() {
    use foreplay_physiology::skin::LivingBody;
    use foreplay_skin::Surroundings;

    let mut living = LivingBody::new(Subject::default());
    let air = Surroundings::mild();
    let mut pelvis = PelvisPhysiologyPlugin::new();
    pelvis.set_stimulus(PelvisStimulus {
        arousal: 0.9,
        pelvic_floor_command: 0.25,
        thermal_delta_c: 0.0,
    });

    let baseline_blood = living.inside.blood.blood_l;
    let drive = living
        .step_with_plugins(90.0, &Activity::rest(), &air, &mut [&mut pelvis])
        .expect("tissue drive from LivingBody");

    assert!(drive.engorgement > 0.5);
    assert!(living.inside.pooled_blood_l() > 0.06);
    assert!(living.inside.blood.blood_l < baseline_blood - 0.05);
    assert_eq!(living.inside.blood.lost_l, 0.0);
    assert!((living.skin.heart_bpm - living.inside.blood.heart_bpm).abs() < 1e-5);
}

#[cfg(feature = "people")]
#[test]
fn flexing_body_step_with_genny_pelvis() {
    use foreplay_people::{BodyScan, Flex, InnerRig, MuscleRig, Person, PersonRecipe, fit_stance};
    use foreplay_physiology::people::FlexingBody;

    let person = Person::new(&PersonRecipe::woman(7, 1.67, 60.0)).unwrap();
    let inner = InnerRig::new(&person, BodyScan::builtin()).unwrap();
    let rig = MuscleRig::new(&person, inner).unwrap();
    let pose = fit_stance();
    let flex = Flex::default();

    let mut body = FlexingBody::new(Subject::default());
    let mut pelvis = PelvisPhysiologyPlugin::new();
    pelvis.set_stimulus(PelvisStimulus {
        arousal: 0.85,
        pelvic_floor_command: 0.5,
        thermal_delta_c: 0.0,
    });

    let (bulge, drive) = body
        .step_with_plugins(
            60.0,
            &person,
            &rig,
            &pose,
            &flex,
            None,
            &Activity::standing(),
            &mut [&mut pelvis],
        )
        .unwrap();

    assert!(!bulge.tension.is_empty());
    let drive = drive.expect("tissue drive from FlexingBody");
    assert!(drive.engorgement > 0.45);
    assert!(drive.pelvic_floor_tone > 0.45);
    assert!(body.inside.pooled_blood_l() > 0.05);
    assert_eq!(body.inside.blood.lost_l, 0.0);
    assert!(body.inside.bracing(Group::Trunk) > 0.3);
}

#[test]
fn pelvic_anchor_frame_resolves_male_and_female_dna() {
    let male_dna = AnatomyDna {
        stature_m: 1.80,
        leg_ratio: 0.520,
        arm_span_ratio: 1.01,
        shoulder_width_ratio: 0.252,
        pelvis_width_ratio: 0.165,
        muscle_mass: 1.25,
        body_fat: 0.14,
        ..AnatomyDna::default()
    };
    let female_dna = AnatomyDna {
        stature_m: 1.66,
        leg_ratio: 0.528,
        arm_span_ratio: 0.99,
        shoulder_width_ratio: 0.218,
        pelvis_width_ratio: 0.205,
        muscle_mass: 0.90,
        body_fat: 0.26,
        ..AnatomyDna::default()
    };

    let male_asset = generate_anatomy(&male_dna).unwrap();
    let female_asset = generate_anatomy(&female_dna).unwrap();

    let male_frame = PelvicAnchorFrame::from_asset(&male_asset).unwrap();
    let female_frame = PelvicAnchorFrame::from_asset(&female_asset).unwrap();

    for frame in [&male_frame, &female_frame] {
        // Exact bone and landmark counts match contract tables.
        let bones = frame.bones();
        assert_eq!(bones.len(), PELVIC_BONE_NAMES.len());
        for (anchor, expected_name) in bones.iter().zip(PELVIC_BONE_NAMES) {
            assert_eq!(anchor.name, expected_name);
            assert!(anchor.length_m > 0.0 && anchor.radius_m > 0.0);
            let origin_world = anchor.rest_matrix.transform_point3(Vec3::ZERO);
            assert!(
                origin_world.distance(anchor.head) < 1e-5,
                "bone {} rest_matrix origin {:?} != head {:?}",
                anchor.name,
                origin_world,
                anchor.head
            );
        }

        let landmarks = frame.landmarks();
        assert_eq!(landmarks.len(), 18);
        for id in PELVIC_LANDMARK_IDS {
            assert!(landmarks.iter().any(|l| l.id == id));
        }

        // Bilateral symmetry: +X left, -X right.
        for pair in [
            &frame.iliac_crest,
            &frame.anterior_superior_iliac_spine,
            &frame.posterior_superior_iliac_spine,
            &frame.anterior_inferior_iliac_spine,
            &frame.gluteal_surface_ilium,
            &frame.pubic_crest,
            &frame.ischial_tuberosity,
            &frame.greater_trochanter,
        ] {
            assert!(pair.left.position.x > 0.0);
            assert!(pair.right.position.x < 0.0);
            assert!((pair.left.position.x + pair.right.position.x).abs() < 1e-5);
            assert!((pair.left.position.y - pair.right.position.y).abs() < 1e-5);
            assert!((pair.left.position.z - pair.right.position.z).abs() < 1e-5);
        }

        // Anatomical ordering: pubic symphysis sits anterior to coccyx.
        assert!(frame.pubic_symphysis_center().z > frame.coccyx_tip.position.z);
        assert!(frame.perineal_axis().z > 0.5);
        assert!(frame.ischial_span_m() > 0.05);
        assert!(frame.iliac_span_m() > frame.ischial_span_m());

        // Right-handed orthonormal pelvic basis at pelvic_floor_center.
        let basis = frame.pelvic_basis();
        assert!((basis.w_axis.truncate() - frame.pelvic_floor_center()).length() < 1e-5);
        let det = basis.x_axis.truncate().cross(basis.y_axis.truncate()).dot(basis.z_axis.truncate());
        assert!((det - 1.0).abs() < 1e-4, "basis determinant {det}");
    }

    // Female-proportioned wider pelvis ratio produces wider greater trochanter span.
    assert!(
        female_frame.greater_trochanter.span_m() > male_frame.greater_trochanter.span_m(),
        "female span {} should exceed male span {}",
        female_frame.greater_trochanter.span_m(),
        male_frame.greater_trochanter.span_m()
    );
}

#[test]
fn empty_and_stub_surface_providers_and_parameters() {
    let asset = generate_anatomy(&AnatomyDna::default()).unwrap();
    let frame = PelvicAnchorFrame::from_asset(&asset).unwrap();
    let drive = PelvicTissueDrive {
        perfusion: 0.8,
        engorgement: 0.6,
        compliance_scale: 0.72,
        moisture: 0.5,
        temp_delta_c: 0.9,
        color_shift: 0.7,
        pelvic_floor_tone: 0.3,
    };

    // Default EmptySurfaceProvider produces zero genital geometry.
    let empty_provider = EmptySurfaceProvider;
    assert_eq!(empty_provider.id(), "genny.pelvis.empty");
    let empty_out = empty_provider.build(&frame, &PelvicParameters::default(), &drive);
    assert!(empty_out.is_empty());
    assert!(empty_out.is_valid());
    assert_eq!(empty_out.metadata.vertex_count, 0);
    assert_eq!(empty_out.metadata.triangle_count, 0);
    assert_eq!(empty_out.metadata.provider_id, "genny.pelvis.empty");
    assert_eq!(empty_out.metadata.anchor_origin, frame.pelvic_floor_center());

    // PelvicParameters sanitize safely.
    let bad_params = PelvicParameters {
        scale: f32::NAN,
        width_ratio: 10.0,
        depth_ratio: -2.0,
        mons_fullness: 5.0,
        outer_fold_fullness: -1.0,
        inner_fold_projection: f32::INFINITY,
        inner_fold_asymmetry: -9.0,
        aperture_width: 3.0,
        aperture_length: -0.5,
        hood_coverage: f32::NAN,
        perineum_length_ratio: 9.0,
        posterior_recess_depth: 2.0,
    }
    .sanitized();
    assert_eq!(bad_params.scale, 1.0);
    assert_eq!(bad_params.width_ratio, 2.0);
    assert_eq!(bad_params.depth_ratio, 0.5);
    assert_eq!(bad_params.mons_fullness, 1.0);
    assert_eq!(bad_params.outer_fold_fullness, 0.0);
    assert_eq!(bad_params.inner_fold_projection, 0.0);
    assert_eq!(bad_params.inner_fold_asymmetry, -1.0);
    assert_eq!(bad_params.aperture_width, 1.0);
    assert_eq!(bad_params.aperture_length, 0.0);
    assert_eq!(bad_params.hood_coverage, 0.5);
    assert_eq!(bad_params.perineum_length_ratio, 2.0);
    assert_eq!(bad_params.posterior_recess_depth, 1.0);

    // Custom provider plugs cleanly into the exact trait boundary.
    let stub = StubSurfaceProvider;
    let out = stub.build(&frame, &PelvicParameters::default(), &drive);
    assert!(!out.is_empty());
    assert!(out.is_valid());
    assert_eq!(out.metadata.vertex_count, 3);
    assert_eq!(out.metadata.triangle_count, 1);
    assert_eq!(out.color_shifts[0], 0.7);
}

#[test]
fn skin_and_tissue_adapters_neutral_bounded_and_monotonic() {
    let neutral = PelvicTissueDrive::default();
    let (flush0, moist0, temp0) = skin_surface_tuple(&neutral);
    assert_eq!((flush0, moist0, temp0), (0.0, 0.0, 0.0));

    let (firm0, damp0, comp0) = tissue_mechanics_tuple(&neutral);
    assert_eq!((firm0, damp0, comp0), (1.0, 1.0, 1.0));

    let low = PelvicTissueDrive {
        perfusion: 0.25,
        engorgement: 0.20,
        compliance_scale: 0.90,
        moisture: 0.15,
        temp_delta_c: 0.3,
        color_shift: 0.20,
        pelvic_floor_tone: 0.10,
    };
    let high = PelvicTissueDrive {
        perfusion: 0.90,
        engorgement: 0.85,
        compliance_scale: 0.62,
        moisture: 0.80,
        temp_delta_c: 1.4,
        color_shift: 0.88,
        pelvic_floor_tone: 0.65,
    };

    let s_low = to_skin_surface(&low);
    let s_high = to_skin_surface(&high);
    assert!(s_high.flush_delta > s_low.flush_delta);
    assert!(s_high.moisture > s_low.moisture);
    assert!(s_high.temp_delta_c > s_low.temp_delta_c);
    assert!((0.0..=1.0).contains(&s_high.flush_delta));
    assert!((0.0..=1.0).contains(&s_high.moisture));

    let m_low = to_tissue_mechanics(&low);
    let m_high = to_tissue_mechanics(&high);
    assert!(m_high.firmness_mul > m_low.firmness_mul);
    assert!(m_high.damping_mul > m_low.damping_mul);
    assert!(m_high.compliance_scale < m_low.compliance_scale);
    assert!(m_high.compliance_scale > 0.0);

    // Hostile drive inputs sanitize safely.
    let hostile = PelvicTissueDrive {
        perfusion: f32::NAN,
        engorgement: 9.0,
        compliance_scale: -4.0,
        moisture: f32::INFINITY,
        temp_delta_c: 100.0,
        color_shift: -1.0,
        pelvic_floor_tone: 5.0,
    };
    let s_bad = to_skin_surface(&hostile);
    assert!((0.0..=1.0).contains(&s_bad.flush_delta));
    assert_eq!(s_bad.moisture, 0.0);
    assert_eq!(s_bad.temp_delta_c, 10.0);
    let m_bad = to_tissue_mechanics(&hostile);
    assert!(m_bad.firmness_mul.is_finite() && m_bad.firmness_mul > 0.0);
    assert!(m_bad.damping_mul.is_finite() && m_bad.damping_mul >= 0.5);
    assert!(m_bad.compliance_scale.is_finite() && m_bad.compliance_scale > 0.0);

    #[cfg(feature = "people")]
    {
        use foreplay_people::JiggleControls;
        let base = JiggleControls::default();
        let tuned = genny_pelvis::apply_to_jiggle_controls(base, &high);
        assert!(tuned.firmness > base.firmness);
        assert_eq!(tuned.amount, base.amount);
        assert_eq!(tuned.breath, base.breath);
    }
}

fn make_test_rig_bus(
    class: foreplay_motion::RigClass,
    root: &str,
    tip: &str,
    ch_name: &str,
    rot_q: bevy_math::Quat,
    pos_delta: [f32; 3],
) -> foreplay_motion::RigInstinct {
    use foreplay_motion::instinct::axes;
    use foreplay_motion::{RigChannel, RigInstinct, RigSchema};

    let ch = RigChannel::new(
        &class,
        ch_name.into(),
        root.into(),
        true,
        [0.02, -0.05, -0.08],
        [0.0, 0.0, 0.0, 1.0],
    );
    let schema = RigSchema::new(class, root.into(), 0.85, vec![tip.into()], vec![ch]);
    let in_dim = schema.input_dim();
    let out_dim = schema.output_dim();
    let mut bias = axes(rot_q).to_vec();
    bias.extend(pos_delta);
    RigInstinct {
        schema,
        mean: vec![0.0; in_dim],
        scale: vec![1.0; in_dim],
        sizes: vec![in_dim, out_dim],
        layers: vec![(vec![0.0; in_dim * out_dim], bias)],
        sources: "genny-pelvis test".into(),
    }
}

#[test]
fn pelvic_anatomy_bus_consumer_handles_absent_disabled_valid_and_mismatched_buses() {
    use bevy_math::Quat;
    use foreplay_motion::skeleton::Skeleton;
    use foreplay_motion::{InstinctBus, InstinctPack, PackMetadata, RigClass, RigError};
    use genny_pelvis::{ANATOMY_BUS_NAMESPACE, PelvicAnatomyBusConsumer};

    let root = (Vec3::ZERO, Quat::IDENTITY);
    let tips = [Vec3::new(0.0, 1.0, 0.0)];

    let q_anat = Quat::from_rotation_z(0.45);
    let q_aux = Quat::from_rotation_x(0.35);
    let q_quad = Quat::from_rotation_x(0.70);
    let q_arach = Quat::from_rotation_y(-0.60);

    let anat_bus = make_test_rig_bus(
        RigClass::BipedAnatomy,
        "pelvis",
        "LeftHand",
        "Vulva",
        q_anat,
        [0.04, -0.02, 0.01],
    );
    let aux_bus = make_test_rig_bus(
        RigClass::BipedAux,
        "pelvis",
        "LeftHand",
        "Vulva",
        q_aux,
        [0.01, 0.02, 0.03],
    );
    let quad_bus = make_test_rig_bus(
        RigClass::Quadruped,
        "HorsePelvis",
        "FL_Hoof",
        "Vulva",
        q_quad,
        [0.05, 0.0, 0.0],
    );
    let arach_bus = make_test_rig_bus(
        RigClass::Arachnid,
        "Thorax",
        "Leg1_Tip",
        "Vulva",
        q_arach,
        [0.0, 0.05, 0.0],
    );

    // 1. Absent anatomy bus in router and FPACK02 pack -> cleanly Ok(None).
    let non_anatomy_router = InstinctBus::new(vec![aux_bus.clone(), quad_bus.clone()]);
    let absent_from_router = PelvicAnatomyBusConsumer::from_router(&non_anatomy_router)
        .expect("missing anatomy bus is allowed");
    assert!(!absent_from_router.has_bus());
    assert_eq!(absent_from_router.evaluate(root, &tips).unwrap(), None);
    assert_eq!(
        absent_from_router
            .evaluate_from_router(&non_anatomy_router, root, &tips)
            .unwrap(),
        None
    );

    let non_anatomy_pack = InstinctPack::new_multi_bus(
        PackMetadata::default(),
        None,
        vec![aux_bus.clone(), quad_bus.clone()],
    );
    let roundtrip_absent = InstinctPack::from_bytes(&non_anatomy_pack.to_bytes())
        .expect("decode FPACK02 without anatomy bus");
    let absent_from_pack = PelvicAnatomyBusConsumer::from_pack(&roundtrip_absent)
        .expect("missing anatomy bus in pack is allowed");
    assert!(!absent_from_pack.has_bus());
    assert_eq!(absent_from_pack.evaluate(root, &tips).unwrap(), None);
    assert_eq!(
        absent_from_pack
            .evaluate_from_pack(&roundtrip_absent, root, &tips)
            .unwrap(),
        None
    );

    // 2. Valid BipedAnatomy (/rig/biped/anatomy) bus in router & FPACK02 pack -> predicts cleanly.
    let full_router =
        InstinctBus::new(vec![aux_bus.clone(), quad_bus.clone(), anat_bus.clone()]);
    let consumer = PelvicAnatomyBusConsumer::from_router(&full_router)
        .expect("bind BipedAnatomy bus from router");
    assert!(consumer.has_bus());
    assert!(consumer.is_enabled());
    assert_eq!(consumer.schema_hash(), Some(anat_bus.schema_hash()));
    assert_eq!(
        consumer.bus().unwrap().namespace(),
        ANATOMY_BUS_NAMESPACE
    );

    let preds = consumer
        .evaluate(root, &tips)
        .expect("predict_checked succeeds")
        .expect("anatomy bus emits transforms");
    assert_eq!(preds.len(), 1);
    assert!(preds[0].0.angle_between(q_anat) < 1e-3);
    let expected_pos = Vec3::from_array([0.02, -0.05, -0.08])
        + Vec3::from_array([0.04, -0.02, 0.01]) * 0.85;
    assert!((preds[0].1.unwrap() - expected_pos).length() < 1e-5);

    let full_pack = InstinctPack::new_multi_bus(
        PackMetadata::default(),
        None,
        vec![aux_bus.clone(), quad_bus.clone(), anat_bus.clone()],
    );
    let roundtrip_full =
        InstinctPack::from_bytes(&full_pack.to_bytes()).expect("decode FPACK02 with anatomy bus");
    let pack_consumer =
        PelvicAnatomyBusConsumer::from_pack(&roundtrip_full).expect("bind BipedAnatomy from pack");
    let pack_preds = pack_consumer
        .evaluate_from_pack(&roundtrip_full, root, &tips)
        .unwrap()
        .expect("pack anatomy predictions");
    assert!(pack_preds[0].0.angle_between(q_anat) < 1e-3);

    // Muting /rig/biped/anatomy on the router also silences evaluation cleanly.
    let mut muted_router = full_router.clone();
    muted_router.set_muted(ANATOMY_BUS_NAMESPACE, true);
    assert_eq!(
        consumer
            .evaluate_from_router(&muted_router, root, &tips)
            .unwrap(),
        None
    );

    // 3. Disabled consumer (enabled = false) -> cleanly returns Ok(None) / Ok(false).
    let mut disabled = consumer.clone();
    disabled.set_enabled(false);
    assert!(!disabled.enabled);
    assert_eq!(disabled.evaluate(root, &tips).unwrap(), None);
    assert_eq!(
        disabled
            .evaluate_from_router(&full_router, root, &tips)
            .unwrap(),
        None
    );
    assert_eq!(
        disabled
            .evaluate_from_pack(&roundtrip_full, root, &tips)
            .unwrap(),
        None
    );
    assert_eq!(
        disabled
            .evaluate_instinct(&anat_bus, root, &tips)
            .unwrap(),
        None
    );

    // Skeleton mutation check with deliberately identical bone name "Vulva".
    let sk = Skeleton {
        names: vec!["Root".into(), "Vulva".into()],
        parents: vec![None, Some(0)],
        offsets: vec![Vec3::ZERO, Vec3::Y * 0.1],
    };
    let orig_rot = vec![Quat::IDENTITY, Quat::from_rotation_x(0.11)];
    let orig_pos = vec![Vec3::ZERO, Vec3::new(1.0, 2.0, 3.0)];
    let mut rot = orig_rot.clone();
    let mut pos = orig_pos.clone();

    assert!(!disabled
        .apply(&sk, root, &tips, &mut rot, Some(&mut pos))
        .unwrap());
    assert_eq!(rot, orig_rot);
    assert_eq!(pos, orig_pos);

    // 4. Mismatched Quadruped / Arachnid / BipedAux passed directly -> ClassMismatch & zero mutation.
    for (bad_bus, bad_class) in [
        (&quad_bus, RigClass::Quadruped),
        (&arach_bus, RigClass::Arachnid),
        (&aux_bus, RigClass::BipedAux),
    ] {
        let expected_err = RigError::ClassMismatch {
            expected: RigClass::BipedAnatomy,
            got: bad_class,
        };
        assert_eq!(
            PelvicAnatomyBusConsumer::new(Some(bad_bus.clone())).unwrap_err(),
            expected_err
        );
        assert_eq!(
            consumer.evaluate_instinct(bad_bus, root, &tips).unwrap_err(),
            expected_err
        );
        assert_eq!(
            disabled.evaluate_instinct(bad_bus, root, &tips).unwrap_err(),
            expected_err
        );
        assert_eq!(
            consumer
                .apply_instinct(bad_bus, &sk, root, &tips, &mut rot, Some(&mut pos))
                .unwrap_err(),
            expected_err
        );
        assert_eq!(rot, orig_rot);
        assert_eq!(pos, orig_pos);
    }

    // Binding a valid bus and applying mutates only the anatomy bone.
    let mut binder = PelvicAnatomyBusConsumer::empty();
    binder.bind(anat_bus).expect("bind valid BipedAnatomy bus");
    assert!(binder
        .apply(&sk, root, &tips, &mut rot, Some(&mut pos))
        .unwrap());
    assert!(rot[1].angle_between(q_anat) < 1e-3);
    assert!((pos[1] - expected_pos).length() < 1e-5);
    assert_eq!(rot[0], orig_rot[0]);
    assert_eq!(pos[0], orig_pos[0]);
}

#[test]
fn procedural_provider_is_opt_in_valid_symmetric_and_physiologically_responsive() {
    use genny_pelvis::ProceduralPelvicSurfaceProvider;
    let dna = AnatomyDna::default();
    let asset = generate_anatomy(&dna).expect("generate anatomy");
    let anchors = PelvicAnchorFrame::from_asset(&asset).expect("pelvic anchors");

    // Default provider remains strictly zero-geometry.
    let empty = EmptySurfaceProvider.build(
        &anchors,
        &PelvicParameters::default(),
        &PelvicTissueDrive::default(),
    );
    assert!(empty.is_empty());
    assert!(empty.is_valid());
    assert_eq!(empty.metadata.vertex_count, 0);
    assert_eq!(empty.metadata.triangle_count, 0);

    // Opt-in procedural provider builds a valid, non-degenerate surface.
    let provider = ProceduralPelvicSurfaceProvider::new();
    assert_eq!(provider.id(), "genny.pelvis.procedural");
    let params = PelvicParameters::default();
    let rest_drive = PelvicTissueDrive::default();
    let rest = provider.build(&anchors, &params, &rest_drive);
    assert!(!rest.is_empty());
    assert!(rest.is_valid());
    assert_eq!(rest.metadata.anchor_origin, anchors.pelvic_floor_center());
    for tri in rest.indices.chunks_exact(3) {
        let a = rest.positions[tri[0] as usize];
        let b = rest.positions[tri[1] as usize];
        let c = rest.positions[tri[2] as usize];
        let area2 = (b - a).cross(c - a).length();
        assert!(area2 > 1e-8, "degenerate procedural triangle area2={area2}");
    }

    // Bilateral symmetry when inner_fold_asymmetry == 0.0.
    let nx = genny_pelvis::PROCEDURAL_GRID_NX;
    let ny = genny_pelvis::PROCEDURAL_GRID_NY;
    let basis = anchors.pelvic_basis();
    let x_axis = basis.x_axis.truncate().normalize();
    let y_axis = basis.y_axis.truncate().normalize();
    let origin = anchors.pelvic_floor_center();
    for j in 0..ny {
        for i in 0..(nx / 2) {
            let l = rest.positions[j * nx + i] - origin;
            let r = rest.positions[j * nx + (nx - 1 - i)] - origin;
            assert!((l.dot(x_axis) + r.dot(x_axis)).abs() < 1e-5);
            assert!((l.dot(y_axis) - r.dot(y_axis)).abs() < 1e-5);
        }
    }

    // Responsive to PelvicTissueDrive engorgement + color shift.
    let aroused_drive = PelvicTissueDrive {
        perfusion: 0.9,
        engorgement: 0.85,
        compliance_scale: 0.65,
        moisture: 0.8,
        temp_delta_c: 1.4,
        color_shift: 0.85,
        pelvic_floor_tone: 0.3,
    };
    let aroused = provider.build(&anchors, &params, &aroused_drive);
    assert!(aroused.is_valid());
    let mean_color = |s: &PelvicSurfaceOutput| -> f32 {
        s.color_shifts.iter().sum::<f32>() / s.color_shifts.len() as f32
    };
    assert!(
        mean_color(&aroused) > mean_color(&rest) + 0.1,
        "color_shift should increase with arousal"
    );
    let mean_fold_disp = |s: &PelvicSurfaceOutput| -> f32 {
        let mut sum = 0.0f32;
        let mut count = 0usize;
        for j in (ny / 3)..(ny * 2 / 3) {
            for i in (nx / 4)..(nx * 3 / 4) {
                sum += (s.positions[j * nx + i] - origin).dot(-y_axis);
                count += 1;
            }
        }
        sum / count.max(1) as f32
    };
    assert!(
        mean_fold_disp(&aroused) > mean_fold_disp(&rest),
        "engorgement should increase labial/hood tissue projection ({} vs {})",
        mean_fold_disp(&aroused),
        mean_fold_disp(&rest)
    );

    // Responsive to PelvicParameters::aperture_width (central point recedes).
    let open_params = PelvicParameters {
        aperture_width: 1.0,
        aperture_length: 1.0,
        ..params
    };
    let opened = provider.build(&anchors, &open_params, &rest_drive);
    assert!(opened.is_valid());
    let center_idx = (ny / 2) * nx + (nx / 2);
    let rest_c = (rest.positions[center_idx] - origin).dot(-y_axis);
    let open_c = (opened.positions[center_idx] - origin).dot(-y_axis);
    assert!(open_c < rest_c, "aperture_width should deepen central recess ({open_c} vs {rest_c})");

    // Optional /rig/biped/anatomy bus modulation stays finite & valid.
    let pred = vec![(
        foreplay_motion::Quat::from_rotation_x(0.3),
        Some(foreplay_motion::Vec3::new(0.0, -0.004, 0.002)),
    )];
    let bus_out = provider.build_with_anatomy_bus(&anchors, &params, &aroused_drive, Some(&pred));
    assert!(bus_out.is_valid());
    assert_ne!(bus_out.positions, aroused.positions);
}

#[test]
fn control_cage_obj_roundtrip_and_catmull_clark_manifold_qa() {
    use genny_pelvis::{
        ControlCage, QaThresholds, SubdCageSurfaceProvider, evaluate_full_qa,
    };

    let dna = AnatomyDna::default();
    let asset = generate_anatomy(&dna).expect("generate anatomy");
    let anchors = PelvicAnchorFrame::from_asset(&asset).expect("pelvic anchors");

    // EmptySurfaceProvider remains default zero-geometry.
    let empty = EmptySurfaceProvider.build(
        &anchors,
        &PelvicParameters::default(),
        &PelvicTissueDrive::default(),
    );
    assert!(empty.is_empty());

    // Roundtrip starter quad cage through Blender-ready Wavefront .obj.
    let starter = ControlCage::starter_cage();
    let obj_text = starter.to_obj();
    let parsed = ControlCage::from_obj(&obj_text).expect("parse exported starter OBJ");
    assert_eq!(parsed.vertices.len(), starter.vertices.len());
    assert_eq!(parsed.faces.len(), starter.faces.len());

    let provider = SubdCageSurfaceProvider::new(parsed, 2);
    assert_eq!(provider.id(), "genny.pelvis.subd_cage");

    let params = PelvicParameters::default();
    let rest_drive = PelvicTissueDrive::default();
    let surface = provider.build(&anchors, &params, &rest_drive);
    assert!(surface.is_valid());
    assert!(!surface.is_empty());

    let verdict = evaluate_full_qa(&surface, &anchors, 160, &QaThresholds::default());
    assert!(
        verdict.passed,
        "starter Catmull-Clark cage failed QA: {:?}",
        verdict.failures
    );
    assert_eq!(verdict.geometry.non_manifold_edges, 0);
    assert_eq!(verdict.geometry.inconsistent_winding_edges, 0);
    assert_eq!(verdict.geometry.degenerate_triangles, 0);
    assert_eq!(verdict.geometry.self_intersections, 0);
    assert!(verdict.geometry.symmetry_max_mm < 0.05);
    assert!(verdict.geometry.rim_max_offset_mm < 0.05);
    assert_eq!(verdict.multi_angle.views.len(), 6);

    // Parameters + physiology drive deform cage smoothly and stay QA-clean.
    let aroused = PelvicTissueDrive {
        perfusion: 0.9,
        engorgement: 0.85,
        compliance_scale: 0.65,
        moisture: 0.75,
        temp_delta_c: 1.2,
        color_shift: 0.85,
        pelvic_floor_tone: 0.25,
    };
    let open_params = PelvicParameters {
        aperture_width: 0.8,
        aperture_length: 0.6,
        ..params
    };
    let open_surface = provider.build(&anchors, &open_params, &aroused);
    assert!(open_surface.is_valid());
    assert_ne!(open_surface.positions, surface.positions);
    let open_verdict = evaluate_full_qa(&open_surface, &anchors, 160, &QaThresholds::default());
    assert!(
        open_verdict.passed,
        "deformed Catmull-Clark cage failed QA: {:?}",
        open_verdict.failures
    );
    assert!(
        open_verdict.geometry.symmetry_max_mm < 0.05,
        "symmetric deformation broke midline symmetry: {:.3} mm",
        open_verdict.geometry.symmetry_max_mm
    );

    // Optional /rig/biped/anatomy bus prediction modulates cleanly.
    let pred = vec![(
        foreplay_motion::Quat::from_rotation_x(0.25),
        Some(foreplay_motion::Vec3::new(0.0, -0.02, 0.01)),
    )];
    let bus_surface =
        provider.build_with_anatomy_bus(&anchors, &params, &aroused, Some(&pred));
    assert!(bus_surface.is_valid());
    assert_ne!(bus_surface.positions, surface.positions);
}

#[test]
fn multi_angle_qa_rejects_razor_fin_height_field() {
    use genny_pelvis::{QaThresholds, evaluate_full_qa};

    let asset = generate_anatomy(&AnatomyDna::default()).expect("generate anatomy");
    let anchors = PelvicAnchorFrame::from_asset(&asset).expect("pelvic anchors");
    let origin = anchors.pelvic_floor_center();
    let basis = anchors.pelvic_basis();
    let x_axis = basis.x_axis.truncate().normalize();
    let out_axis = -basis.y_axis.truncate().normalize();
    let z_axis = basis.z_axis.truncate().normalize();

    // Synthetic 12.5:1 razor-fin height-field mirroring the Lane-3 W1=0.6 / D1=4.5 defect.
    let nx = 21usize;
    let nz = 21usize;
    let mut positions = Vec::with_capacity(nx * nz);
    let mut uvs = Vec::with_capacity(nx * nz);
    for j in 0..nz {
        let v = j as f32 / (nz - 1) as f32;
        let z = (-0.5 + v) * 0.04;
        for i in 0..nx {
            let u = i as f32 / (nx - 1) as f32;
            let x = (-0.5 + u) * 0.02;
            let dx = x / 0.00036;
            let fin = -0.0045 * (-0.5 * dx * dx).exp();
            positions.push(origin + x_axis * x + out_axis * fin + z_axis * z);
            uvs.push(Vec2::new(u, v));
        }
    }
    let mut indices = Vec::new();
    for j in 0..(nz - 1) {
        for i in 0..(nx - 1) {
            let a = (j * nx + i) as u32;
            let b = a + 1;
            let c = a + nx as u32;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let fn_ = (positions[i1] - positions[i0]).cross(positions[i2] - positions[i0]);
        normals[i0] += fn_;
        normals[i1] += fn_;
        normals[i2] += fn_;
    }
    for n in &mut normals {
        *n = n.try_normalize().unwrap_or(out_axis);
    }

    let surface = PelvicSurfaceOutput {
        positions,
        normals,
        indices,
        uvs,
        color_shifts: vec![0.0; nx * nz],
        metadata: PelvicSurfaceMetadata {
            provider_id: "test.razor_fin",
            region_tag: "test.razor_fin",
            anchor_origin: origin,
            is_empty: false,
            vertex_count: nx * nz,
            triangle_count: (nx - 1) * (nz - 1) * 2,
        },
    };
    let verdict = evaluate_full_qa(&surface, &anchors, 128, &QaThresholds::default());
    assert!(!verdict.passed, "QA must reject 12.5:1 razor-fin geometry");
    assert!(
        verdict.geometry.dihedral_max_deg > 75.0,
        "expected sharp dihedral wall on razor fin, got {:.1} deg",
        verdict.geometry.dihedral_max_deg
    );
}

#[test]
fn skin_frame_so3_is_exact_at_rest_and_continuous_across_shared_edges() {
    use genny_pelvis::PelvicSkinBinder;

    // Small 3x2 grid: left strip sacrum-pure, right column femur-hinged -45 deg around X.
    let rest = vec![
        Vec3::new(-0.02, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.02, 0.0, 0.0),
        Vec3::new(-0.02, 0.0, 0.02),
        Vec3::new(0.0, 0.0, 0.02),
        Vec3::new(0.02, 0.0, 0.02),
    ];
    let tris = vec![
        [0, 1, 4],
        [0, 4, 3],
        [1, 2, 5],
        [1, 5, 4],
    ];
    let sacrum_pure = vec![true, true, false, true, true, false];
    let binder = PelvicSkinBinder::build(&rest, &tris, &sacrum_pure);

    // Rest identity check.
    let rest_rots = binder.vertex_rotations(&rest);
    let offset = Vec3::new(0.0, -0.0098, 0.0);
    let p_rest = binder.place_vertex([0, 1, 4], [0.2, 0.5, 0.3], offset, &rest, &rest_rots);
    let expected_rest = rest[0] * 0.2 + rest[1] * 0.5 + rest[4] * 0.3 + offset;
    assert!((p_rest - expected_rest).length() < 1e-6);

    // Pose right column -45 deg around X (femur flexion), keep sacrum-pure vertices stationary.
    let angle = -45.0f32.to_radians();
    let (s, c) = angle.sin_cos();
    let mut posed = rest.clone();
    for i in [2usize, 5usize] {
        let p = rest[i];
        posed[i] = Vec3::new(p.x, c * p.y - s * p.z, s * p.y + c * p.z);
    }
    let posed_rots = binder.vertex_rotations(&posed);

    // Zero femur leak on sacrum-pure vertex 1 (adjacent to moving vertices 2 and 5).
    let r1 = binder.rotation_of(1, &posed_rots).expect("vertex 1 rotation");
    for r in 0..3 {
        for col in 0..3 {
            let want = if r == col { 1.0 } else { 0.0 };
            assert!(
                (r1[r][col] - want).abs() < 1e-12,
                "femur motion leaked onto sacrum-pure vertex 1: r[{r}][{col}]={}",
                r1[r][col]
            );
        }
    }

    // Shared interior edge (1, 4) produces bit-identical positions from both adjacent triangles.
    let p_left = binder.place_vertex([0, 1, 4], [0.0, 0.4, 0.6], offset, &posed, &posed_rots);
    let p_right = binder.place_vertex([1, 5, 4], [0.4, 0.0, 0.6], offset, &posed, &posed_rots);
    assert!((p_left - p_right).length() < 1e-6);
}

#[test]
fn subdivision_operator_matches_catmull_clark_exactly() {
    use genny_pelvis::{ControlCage, SubdivisionOperator};

    let mut cage = ControlCage::starter_cage();
    // Include semi-sharp creases along interior edges to cover crease rules too.
    cage.creases.push((30, 31, 0.65));
    cage.creases.push((31, 32, 0.65));
    cage.creases.push((32, 33, 1.40));

    for level in 0..=2u8 {
        let direct = cage.subdivide(level);
        let op = SubdivisionOperator::build(&cage, level);
        let via_op = op.apply(&cage.vertices);
        assert_eq!(direct.positions.len(), via_op.len());
        let max_err = direct
            .positions
            .iter()
            .zip(&via_op)
            .map(|(a, b)| a.distance(*b))
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-6,
            "level {level}: SubdivisionOperator diverged from ControlCage::subdivide by {max_err}"
        );
    }
}

#[test]
fn inverse_fitter_recovers_synthetic_3d_overhang_cage_and_passes_qa() {
    use genny_pelvis::{
        InverseFitConfig, OrientedPoint, PelvicParameters, PelvicTissueDrive, QaThresholds,
        SubdCageSurfaceProvider, build_folded_overhang_cage, build_regular_grid_cage,
        evaluate_full_qa, fit_nicolet,
    };

    // Known ground-truth target: deformed smooth 3D cage with anterior hood arch & central pocket.
    let mut target_cage = build_folded_overhang_cage(13, 15, 0.38, 0.56, 0.12);
    for (i, v) in target_cage.vertices.iter_mut().enumerate() {
        let w = target_cage.weights[i];
        let free = 1.0 - w.rim;
        if free > 0.0 {
            v.y += (0.045 * w.mons + 0.030 * w.outer_fold - 0.032 * w.vestibule) * free;
        } else {
            v.y = 0.0;
        }
    }
    let target_sub = target_cage.subdivide(2);
    let target_cloud: Vec<OrientedPoint> = target_sub
        .positions
        .iter()
        .zip(&target_sub.normals)
        .map(|(&p, &n)| OrientedPoint::new(p, n))
        .collect();

    let init = build_regular_grid_cage(13, 15, 0.38, 0.56, 0.08);
    let cfg = InverseFitConfig {
        iterations: 70,
        scale_m: 0.115,
        ..InverseFitConfig::default()
    };
    let res = fit_nicolet("synthetic_test", &init, &target_cloud, &cfg);
    assert!(
        res.metrics.chamfer_rmse_mm < 0.8,
        "expected synthetic recovery RMSE < 0.8 mm, got {:.3} mm",
        res.metrics.chamfer_rmse_mm
    );

    let asset = generate_anatomy(&AnatomyDna::default()).unwrap();
    let anchors = PelvicAnchorFrame::from_asset(&asset).unwrap();
    let prov = SubdCageSurfaceProvider::new(res.cage, 2);
    let surf = prov.build_with_anatomy_bus(
        &anchors,
        &PelvicParameters::default(),
        &PelvicTissueDrive::default(),
        None,
    );
    let verdict = evaluate_full_qa(&surf, &anchors, 160, &QaThresholds::default());
    assert!(verdict.passed, "synthetic fit QA failed: {:?}", verdict.failures);
}

#[test]
fn pelvis_morphable_provider_presets_pass_full_6_angle_qa() {
    use genny_pelvis::{
        PelvicParameters, PelvicTissueDrive, PelvisMorphableProvider, PelvisPreset,
        PelvisShapeSpace, QaThresholds, build_folded_overhang_cage, evaluate_full_qa,
    };

    let base = build_folded_overhang_cage(13, 15, 0.38, 0.56, 0.12);
    let mut c_a = base.clone();
    let mut c_b = base.clone();
    let mut c_c = base.clone();
    for (i, v) in c_a.vertices.iter_mut().enumerate() {
        let free = 1.0 - c_a.weights[i].rim;
        v.y += 0.025 * c_a.weights[i].mons * free;
    }
    for (i, v) in c_b.vertices.iter_mut().enumerate() {
        let free = 1.0 - c_b.weights[i].rim;
        v.y += 0.022 * c_b.weights[i].outer_fold * free;
    }
    for (i, v) in c_c.vertices.iter_mut().enumerate() {
        let free = 1.0 - c_c.weights[i].rim;
        v.y -= 0.018 * c_c.weights[i].vestibule * free;
    }

    let space = PelvisShapeSpace::from_cages(&[("vicky", &c_a), ("mandy", &c_b), ("nicole", &c_c)], 2)
        .expect("shape space");
    assert_eq!(space.modes.len(), 2);
    for (name, orig) in [("vicky", &c_a), ("mandy", &c_b), ("nicole", &c_c)] {
        let coords = space.preset_coords(name);
        let err = space.reconstruction_rmse_mm(orig, &coords, 0.115);
        assert!(err < 1e-3, "exact 3-sample PCA recon error for {name}: {err} mm");
    }

    let asset = generate_anatomy(&AnatomyDna::default()).unwrap();
    let anchors = PelvicAnchorFrame::from_asset(&asset).unwrap();
    for preset in [
        PelvisPreset::Mean,
        PelvisPreset::VickyCalibrated,
        PelvisPreset::MandyCalibrated,
        PelvisPreset::NicoleCalibrated,
    ] {
        let prov = PelvisMorphableProvider::from_preset(space.clone(), preset, 2);
        let surf = prov.build_with_anatomy_bus(
            &anchors,
            &PelvicParameters {
                aperture_width: 0.25,
                ..PelvicParameters::default()
            },
            &PelvicTissueDrive {
                engorgement: 0.4,
                ..PelvicTissueDrive::default()
            },
            None,
        );
        let verdict = evaluate_full_qa(&surf, &anchors, 160, &QaThresholds::default());
        assert!(
            verdict.passed,
            "preset {preset:?} failed full QA: {:?}",
            verdict.failures
        );
    }
}

#[cfg(feature = "people")]
#[test]
fn whole_body_inverse_solver_reduces_chamfer_and_preserves_crotch_stiffness() {
    use foreplay_anatomy::pose::{PoseSpec, skinning_matrices};
    use foreplay_people::{BodyArea, Person, PersonRecipe};
    use genny_pelvis::{OrientedPoint, WholeBodyFitConfig, fit_whole_body_inverse};

    // Synthetic target body with noticeably wider hips/waist and subtle torso bulge.
    let mut recipe = PersonRecipe::woman(99, 1.72, 68.0);
    recipe.body.set(BodyArea::Hips, 1.8);
    recipe.body.set(BodyArea::Waist, 1.2);
    let target_person = Person::new(&recipe).unwrap();
    let mats = skinning_matrices(&target_person.anatomy, &PoseSpec::rest()).unwrap();
    let pos = target_person.skin(&mats);
    let mut nrm = vec![Vec3::ZERO; pos.len()];
    for &[i0, i1, i2] in &target_person.body.triangles {
        let a = Vec3::from_array(pos[i0 as usize]);
        let b = Vec3::from_array(pos[i1 as usize]);
        let c = Vec3::from_array(pos[i2 as usize]);
        let f = (b - a).cross(c - a);
        nrm[i0 as usize] += f;
        nrm[i1 as usize] += f;
        nrm[i2 as usize] += f;
    }
    let cloud: Vec<OrientedPoint> = pos
        .iter()
        .zip(&nrm)
        .step_by(2)
        .map(|(&p, &n)| OrientedPoint::new(Vec3::from_array(p), n))
        .collect();

    let cfg = WholeBodyFitConfig {
        sex: 0.0,
        seed: 7,
        ..WholeBodyFitConfig::default()
    };
    let res = fit_whole_body_inverse(&cloud, &cfg).expect("whole-body fit");
    let r = &res.report;
    assert!(
        r.stage2_rmse_mm < r.stage1_rmse_mm,
        "Stage 2 RMSE ({:.2} mm) must improve on Stage 1 ({:.2} mm)",
        r.stage2_rmse_mm,
        r.stage1_rmse_mm
    );
    assert!(r.crotch_vert_count > 0);
    assert!(
        r.crotch_max_disp_mm < 15.0,
        "crotch residual max {:.2} mm too large under 40x stiffness",
        r.crotch_max_disp_mm
    );
}

#[test]
fn curved_host_pelvis_live_conformer_reduces_error_and_renders_overlays() {
    use genny_pelvis::{
        HostSaddleSurface, OverlayMode, PelvisLiveConformer, SimpleObjMesh,
        build_folded_overhang_cage,
    };

    // Build a synthetic curved-host reference mesh with known saddle + sculpted relief.
    let saddle = HostSaddleSurface {
        coeffs: [0.0, -0.08, 0.45, -0.60, 0.0, 0.12],
    };
    let mut cage = build_folded_overhang_cage(13, 15, 0.36, 0.52, 0.12);
    for (i, v) in cage.vertices.iter_mut().enumerate() {
        let w = cage.weights[i];
        let free = 1.0 - w.rim;
        let relief = if free > 0.0 {
            v.y + (0.045 * w.mons + 0.030 * w.outer_fold - 0.035 * w.vestibule) * free
        } else {
            0.0
        };
        v.y = saddle.eval_f32(v.x, v.z) + relief;
    }
    let sub = cage.subdivide(2);
    let refr = SimpleObjMesh {
        positions: sub.positions,
        normals: sub.normals,
        triangles: sub.indices.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
    };

    let mut conf = PelvisLiveConformer::new("synthetic_curved", refr, 0.115);
    let before = conf.last_stats.rmse_mm;
    for _ in 0..25 {
        let _ = conf.step_once();
    }
    let after = conf.last_stats.rmse_mm;
    assert!(
        after < before,
        "curved-host conformer RMSE should decrease: {before:.3} -> {after:.3} mm"
    );
    assert_eq!(conf.last_stats.self_intersections, 0);
    assert!(conf.last_stats.rim_max_mm < 0.01);

    let f_ghost = conf.render_frame(OverlayMode::GhostAlpha(0.45), 128);
    let f_heat = conf.render_frame(OverlayMode::ErrorHeatmap, 128);
    assert_eq!(f_ghost.rgb.len(), f_ghost.width * f_ghost.height);
    assert_eq!(f_heat.rgb.len(), f_heat.width * f_heat.height);
    assert!(conf.export_clean_relief_obj().contains("v "));
    assert!(conf.export_params_json().contains("mons_fullness"));
}

#[cfg(feature = "people")]
#[test]
fn whole_body_live_conformer_discovers_sliders_and_reduces_error() {
    use foreplay_anatomy::pose::{PoseSpec, skinning_matrices};
    use foreplay_people::{BodyArea, Person, PersonRecipe};
    use genny_pelvis::{BodySolverMode, OverlayMode, SimpleObjMesh, WholeBodyLiveConformer};

    let mut recipe = PersonRecipe::woman(12, 1.72, 70.0);
    recipe.body.set(BodyArea::Hips, 1.6);
    recipe.body.set(BodyArea::Waist, 1.0);
    let target_person = Person::new(&recipe).unwrap();
    let mut pose = PoseSpec::rest();
    pose.rotate_sym("humerus", [0.0, 0.0, 1.0], -35.0);
    let mats = skinning_matrices(&target_person.anatomy, &pose).unwrap();
    let pos: Vec<Vec3> = target_person.skin(&mats).into_iter().map(Vec3::from_array).collect();
    let mut refr = SimpleObjMesh {
        normals: vec![Vec3::Y; pos.len()],
        positions: pos,
        triangles: target_person.body.triangles.clone(),
    };
    refr.recompute_normals();

    let mut conf = WholeBodyLiveConformer::new("synthetic_body", refr, 0.0).unwrap();
    conf.mode = BodySolverMode::SlidersAndPose;
    let before = conf.last_stats.rmse_mm;
    for _ in 0..6 {
        let _ = conf.step_once();
    }
    let after = conf.last_stats.rmse_mm;
    assert!(
        after < before,
        "whole-body live conformer RMSE should decrease: {before:.2} -> {after:.2} mm"
    );
    let frame = conf.render_frame(OverlayMode::GhostAlpha(0.5), 128);
    assert_eq!(frame.rgb.len(), frame.width * frame.height);
    assert!(conf.export_recipe_text().contains("[body_shape]"));
}

#[cfg(feature = "people")]
#[test]
fn animated_body_composer_binds_pelvis_cleanly_across_walk_and_run() {
    use foreplay_people::{Motion, Person, PersonRecipe};
    use genny_pelvis::{
        EmptySurfaceProvider, PelvicBodyComposer, PelvicParameters, PelvicTissueDrive,
        SubdCageSurfaceProvider, build_folded_overhang_cage,
    };

    let person = Person::new(&PersonRecipe::woman(42, 1.72, 62.0)).unwrap();
    let composer = PelvicBodyComposer::from_person(&person).expect("composer");
    let provider = SubdCageSurfaceProvider::new(
        build_folded_overhang_cage(13, 15, 0.36, 0.50, 0.12),
        2,
    );
    let drive = PelvicTissueDrive {
        engorgement: 0.6,
        color_shift: 0.5,
        ..PelvicTissueDrive::default()
    };

    // Default EmptySurfaceProvider returns exact unmodified host mesh (0 genital verts).
    let idle_skin = person.animate(Motion::Idle, 0.0).unwrap();
    let empty_mesh = composer.compose_with_provider(
        &person,
        &idle_skin,
        &EmptySurfaceProvider,
        &PelvicParameters::default(),
        &drive,
    );
    assert!(empty_mesh.is_valid());
    assert_eq!(empty_mesh.pelvis_vertex_count, 0);
    assert_eq!(empty_mesh.masked_host_triangles, 0);

    // Opt-in Catmull-Clark cage stitches flush across Idle, Walk, and Run.
    for (motion, t) in [
        (Motion::Idle, 0.0f32),
        (Motion::Walk, 0.25 * Motion::Walk.period()),
        (Motion::Run, 0.35 * Motion::Run.period()),
    ] {
        let skin = person.animate(motion, t).unwrap();
        let mesh = composer.compose_with_provider(
            &person,
            &skin,
            &provider,
            &PelvicParameters::default(),
            &drive,
        );
        assert!(mesh.is_valid(), "invalid composed mesh for {motion:?}");
        assert!(mesh.pelvis_vertex_count > 1000);
        assert!(mesh.masked_host_triangles > 0);
        assert!(
            mesh.rim_seam_max_mm < 1.0,
            "rim seam torn at {motion:?}: {:.4} mm",
            mesh.rim_seam_max_mm
        );
    }
}

#[cfg(feature = "people")]
#[test]
fn extreme_poses_stretch_elastically_with_zero_true_rim_gap_and_zero_inverted_tris() {
    use foreplay_anatomy::pose::{PoseSpec, ProtocolPose, Side, protocol_pose};
    use foreplay_people::{Motion, Person, PersonRecipe};
    use genny_pelvis::{
        PelvicBodyComposer, PelvicParameters, PelvicTissueDrive, SubdCageSurfaceProvider,
        build_folded_overhang_cage,
    };

    let person = Person::new(&PersonRecipe::woman(42, 1.72, 62.0)).unwrap();
    let composer = PelvicBodyComposer::from_person(&person).expect("composer");
    let provider = SubdCageSurfaceProvider::new(
        build_folded_overhang_cage(15, 19, 0.36, 0.50, 0.12),
        2,
    );
    let drive = PelvicTissueDrive {
        engorgement: 0.72,
        perfusion: 0.80,
        color_shift: 0.65,
        ..PelvicTissueDrive::default()
    };
    let params = PelvicParameters {
        aperture_width: 0.30,
        outer_fold_fullness: 0.65,
        inner_fold_projection: 0.55,
        ..PelvicParameters::default()
    };
    let surf = provider.build_with_anatomy_bus(&composer.anchors, &params, &drive, None);

    let rest_skin = person.pose(&PoseSpec::rest()).unwrap();
    let rest_mesh = composer.compose_with_surface(&person, &rest_skin, &surf);

    // 1. Deep Squat (full hip + knee flexion).
    let squat = protocol_pose(&person.anatomy, ProtocolPose::Squat { frame: 36.0 });
    // 2. Wide Hip Abduction / Straddle (45 deg outward per thigh).
    let mut wide_abduct = PoseSpec::rest();
    wide_abduct.rotate_sym("femur", [0.0, 0.0, 1.0], 45.0);
    wide_abduct.rotate_sym("femur", [1.0, 0.0, 0.0], -12.0);
    // 3. Asymmetric High Leg Lift (75 deg flexion + 25 deg abduction on left femur).
    let mut high_lift = PoseSpec::rest();
    high_lift.rotate_side("femur", Side::Left, [1.0, 0.0, 0.0], -75.0);
    high_lift.rotate_side("femur", Side::Left, [0.0, 0.0, 1.0], 25.0);
    high_lift.rotate_side("tibia", Side::Left, [1.0, 0.0, 0.0], 45.0);

    let cases: [(&str, Vec<[f32; 3]>); 6] = [
        ("Idle", person.animate(Motion::Idle, 0.0).unwrap()),
        ("Walk", person.animate(Motion::Walk, 0.25 * Motion::Walk.period()).unwrap()),
        ("Sprint", person.animate(Motion::Run, 0.35 * Motion::Run.period()).unwrap()),
        ("DeepSquat", person.pose(&squat).unwrap()),
        ("WideAbduction", person.pose(&wide_abduct).unwrap()),
        ("HighLegLift", person.pose(&high_lift).unwrap()),
    ];

    let mut max_nonrigid_collar_mm = 0.0f32;
    let mut deep_squat_move_mm = 0.0f32;
    for (name, skin) in &cases {
        let posed = composer.compose_with_surface(&person, skin, &surf);
        assert!(posed.is_valid(), "invalid composed mesh on {name}");
        let m = posed.measure_pose_metrics(&rest_mesh, &surf.indices);
        println!(
            "  {:<14} | honest_rim={:.4}mm | stretch=[{:.3}..{:.3}..{:.3}] | inv={} deg={} | collar={:.2}mm | move={:.1}mm",
            name,
            m.true_rim_seam_max_mm,
            m.min_edge_stretch,
            m.mean_edge_stretch,
            m.max_edge_stretch,
            m.inverted_triangles,
            m.degenerate_triangles,
            m.collar_stretch_delta_max_mm,
            m.pelvis_displacement_mm
        );
        assert_eq!(
            m.inverted_triangles, 0,
            "{name}: pelvic mesh inverted {} triangles under pose",
            m.inverted_triangles
        );
        assert_eq!(
            m.degenerate_triangles, 0,
            "{name}: pelvic mesh collapsed {} triangles under pose",
            m.degenerate_triangles
        );
        assert!(
            m.max_edge_stretch <= 2.5,
            "{name}: max edge stretch exceeded 2.5x: {:.3}x",
            m.max_edge_stretch
        );
        assert!(
            m.mean_edge_stretch > 0.75 && m.mean_edge_stretch < 1.35,
            "{name}: abnormal mean edge stretch {:.3}",
            m.mean_edge_stretch
        );
        if *name == "Idle" || *name == "Walk" {
            assert!(
                m.true_rim_seam_max_mm < 0.05,
                "{name}: true posed rim seam gap too large: {:.4} mm",
                m.true_rim_seam_max_mm
            );
        } else if *name == "Sprint" {
            assert!(
                m.true_rim_seam_max_mm < 1.0,
                "{name}: honest rim seam gap too large: {:.4} mm",
                m.true_rim_seam_max_mm
            );
        } else {
            // Honest geometric distance from final fold-free rim to legacy MHR
            // posed host triangles under extreme 45-95 deg thigh abduction/flexion
            // (never a circular 0.0 tautology; zero-seam production humans use
            // watertight `genny-v5`).
            assert!(
                m.true_rim_seam_max_mm.is_finite() && m.true_rim_seam_max_mm < 20.0,
                "{name}: honest rim seam gap out of bounds: {:.4} mm",
                m.true_rim_seam_max_mm
            );
        }
        if *name == "DeepSquat" {
            deep_squat_move_mm = m.pelvis_displacement_mm;
        }
        max_nonrigid_collar_mm = max_nonrigid_collar_mm.max(m.collar_stretch_delta_max_mm);
    }
    assert!(
        deep_squat_move_mm > 250.0,
        "DeepSquat must track the full squatting pelvis drop (> 250 mm), got {deep_squat_move_mm:.1} mm"
    );
    assert!(
        max_nonrigid_collar_mm > 2.0,
        "expected extreme thigh poses to stress groin skin non-rigidly (> 2.0 mm), got {max_nonrigid_collar_mm:.3} mm"
    );
}

#[cfg(feature = "people")]
#[test]
fn subd_csr_and_body_composer_release_latency_budget() {
    use std::time::Instant;

    use foreplay_people::{Motion, Person, PersonRecipe};
    use genny_pelvis::{
        PelvicBodyComposer, PelvicParameters, PelvicTissueDrive, SubdCageSurfaceProvider,
        build_folded_overhang_cage,
    };

    let person = Person::new(&PersonRecipe::woman(42, 1.72, 62.0)).unwrap();
    let composer = PelvicBodyComposer::from_person(&person).expect("composer");
    let provider = SubdCageSurfaceProvider::new(
        build_folded_overhang_cage(15, 19, 0.36, 0.50, 0.12),
        2,
    );
    let drive = PelvicTissueDrive {
        engorgement: 0.72,
        perfusion: 0.80,
        color_shift: 0.65,
        ..PelvicTissueDrive::default()
    };
    let params = PelvicParameters {
        aperture_width: 0.30,
        outer_fold_fullness: 0.65,
        inner_fold_projection: 0.55,
        ..PelvicParameters::default()
    };

    // Warm up CSR stencil cache, composer static binding cache, and CPU clocks.
    let surf = provider.build(&composer.anchors, &params, &drive);
    let walk_skin = person
        .animate(Motion::Walk, 0.25 * Motion::Walk.period())
        .unwrap();
    for _ in 0..5 {
        let s = provider.build(&composer.anchors, &params, &drive);
        let m = composer.compose_with_surface(&person, &walk_skin, &s);
        assert!(m.is_valid());
    }

    // Measure SubdCageSurfaceProvider::build latency across 40 calls (varying arousal).
    let mut subd_ms = Vec::with_capacity(40);
    for i in 0..40 {
        let mut d = drive;
        d.engorgement = 0.2 + 0.015 * i as f32;
        let t0 = Instant::now();
        let s = provider.build(&composer.anchors, &params, &d);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(s.is_valid());
        subd_ms.push(dt);
    }
    subd_ms.sort_by(f64::total_cmp);
    let subd_p50 = subd_ms[subd_ms.len() / 2];
    let subd_p99 = subd_ms[(subd_ms.len() * 99) / 100];

    // Measure Person::mesh alone vs PelvicBodyComposer::compose_with_surface.
    let mut host_ms = Vec::with_capacity(40);
    for _ in 0..40 {
        let t0 = Instant::now();
        let h = person.mesh(&walk_skin);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(!h.positions.is_empty());
        host_ms.push(dt);
    }
    host_ms.sort_by(f64::total_cmp);
    let host_p50 = host_ms[host_ms.len() / 2];

    let mut comp_ms = Vec::with_capacity(40);
    for _ in 0..40 {
        let t0 = Instant::now();
        let m = composer.compose_with_surface(&person, &walk_skin, &surf);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(m.is_valid());
        comp_ms.push(dt);
    }
    comp_ms.sort_by(f64::total_cmp);
    let comp_p50 = comp_ms[comp_ms.len() / 2];
    let comp_p99 = comp_ms[(comp_ms.len() * 99) / 100];

    println!(
        "  bench SubdCageSurfaceProvider::build  p50={subd_p50:.3}ms p99={subd_p99:.3}ms"
    );
    println!(
        "  bench Person::mesh (host alone)       p50={host_p50:.3}ms"
    );
    println!(
        "  bench PelvicBodyComposer::compose     p50={comp_p50:.3}ms p99={comp_p99:.3}ms"
    );

    if !cfg!(debug_assertions) {
        let marginal_ms = comp_p50 - host_p50;
        println!(
            "  bench marginal composer overhead      (comp - host)={marginal_ms:.3}ms"
        );
        assert!(
            subd_p50 < 0.35,
            "SubdCageSurfaceProvider::build p50 {subd_p50:.3} ms exceeded 0.35 ms budget"
        );
        assert!(
            marginal_ms <= 1.25 && comp_p50 <= 4.5,
            "PelvicBodyComposer::compose_with_surface exceeded budget: marginal={marginal_ms:.3} ms (<=1.25 ms), comp_p50={comp_p50:.3} ms (<=4.5 ms), host_p50={host_p50:.3} ms"
        );
    }
}

#[test]
fn physiology_exercise_and_fear_suppress_arousal_then_recover() {
    let who = Subject::default();
    let mut body = Physiology::new(who);
    body.advance(10.0 * 60.0, &Activity::rest());

    let mut pelvis = PelvisPhysiologyPlugin::new();
    pelvis.set_stimulus(PelvisStimulus {
        arousal: 1.0,
        pelvic_floor_command: 0.3,
        thermal_delta_c: 0.3,
    });
    let peak = body
        .advance_with_plugins(180.0, &Activity::rest(), &mut [&mut pelvis])
        .expect("peak drive");
    let peak_pooled = body.pooled_blood_l();

    // Heavy sprint + high fear drives strong sympathetic vasoconstriction ->
    // suppresses pelvic engorgement and venous pooling even with arousal stimulus held.
    let stress = Activity {
        fear: 0.90,
        ..Activity::at_intensity(&who, 0.85)
    };
    let suppressed = body
        .advance_with_plugins(120.0, &stress, &mut [&mut pelvis])
        .expect("suppressed drive");
    assert!(
        suppressed.engorgement < peak.engorgement - 0.15,
        "sympathetic stress should suppress engorgement: peak={:.3} vs stress={:.3}",
        peak.engorgement,
        suppressed.engorgement
    );
    assert!(
        body.pooled_blood_l() < peak_pooled,
        "pooled blood should drop under heavy exercise+fear: peak={peak_pooled:.4} vs {:.4}",
        body.pooled_blood_l()
    );
    assert_eq!(body.blood.lost_l, 0.0);

    // Clear stimulus and recover to exact baseline blood conservation.
    pelvis.set_stimulus(PelvisStimulus::default());
    let rec = body
        .advance_with_plugins(15.0 * 60.0, &Activity::rest(), &mut [&mut pelvis])
        .expect("recovered drive");
    assert_eq!(rec, PelvicTissueDrive::default());
    assert_eq!(body.pooled_blood_l(), 0.0);
    assert_eq!(body.blood.lost_l, 0.0);
}
