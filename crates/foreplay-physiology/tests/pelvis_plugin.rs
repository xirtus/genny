// SPDX-License-Identifier: GPL-3.0-only

//! Tests for the regional / pelvis anatomy plugin extension contract.

use foreplay_physiology::{
    Activity, Bed, Group, OrganCoupling, PelvicTissueDrive, Physiology, PhysiologySnapshot,
    RegionalPlugin, Subject,
};

struct NoopPlugin;

impl RegionalPlugin for NoopPlugin {
    fn id(&self) -> &'static str {
        "test.noop"
    }

    fn step(&mut self, _dt: f32, _snap: &PhysiologySnapshot) -> OrganCoupling {
        OrganCoupling::default()
    }
}

struct MockPelvisPlugin {
    active: bool,
    last_snap: Option<PhysiologySnapshot>,
}

impl MockPelvisPlugin {
    fn new(active: bool) -> Self {
        Self {
            active,
            last_snap: None,
        }
    }
}

impl RegionalPlugin for MockPelvisPlugin {
    fn id(&self) -> &'static str {
        "genny.pelvis.mock"
    }

    fn step(&mut self, _dt: f32, snap: &PhysiologySnapshot) -> OrganCoupling {
        self.last_snap = Some(*snap);
        if self.active {
            OrganCoupling {
                extra_flow_l_min: 0.25,
                pooled_blood_l: 0.12,
                extra_vo2_l_min: 0.03,
                sympathetic_delta: 0.20,
                vagal_delta: 0.0,
                ventilation_drive: 0.45,
                pelvic_floor_effort: 0.35,
            }
        } else {
            OrganCoupling::default()
        }
    }

    fn tissue_drive(&self) -> Option<PelvicTissueDrive> {
        if self.active {
            Some(PelvicTissueDrive {
                perfusion: 0.85,
                engorgement: 0.72,
                compliance_scale: 0.65,
                moisture: 0.6,
                temp_delta_c: 0.8,
                color_shift: 0.55,
                pelvic_floor_tone: 0.4,
            })
        } else {
            Some(PelvicTissueDrive::default())
        }
    }
}

struct HostilePlugin;

impl RegionalPlugin for HostilePlugin {
    fn id(&self) -> &'static str {
        "test.hostile"
    }

    fn step(&mut self, _dt: f32, _snap: &PhysiologySnapshot) -> OrganCoupling {
        OrganCoupling {
            extra_flow_l_min: f32::NAN,
            pooled_blood_l: 99.0,
            extra_vo2_l_min: -5.0,
            sympathetic_delta: f32::INFINITY,
            vagal_delta: -9.0,
            ventilation_drive: f32::NEG_INFINITY,
            pelvic_floor_effort: 4.5,
        }
    }

    fn tissue_drive(&self) -> Option<PelvicTissueDrive> {
        Some(PelvicTissueDrive {
            perfusion: 2.0,
            engorgement: -1.0,
            compliance_scale: -3.0,
            moisture: f32::NAN,
            temp_delta_c: 100.0,
            color_shift: f32::INFINITY,
            pelvic_floor_tone: 3.0,
        })
    }
}

#[test]
fn noop_plugin_matches_advance_within_tolerance() {
    let who = Subject::default();
    let mut base = Physiology::new(who);
    let mut plugged = Physiology::new(who);
    let mut noop = NoopPlugin;

    let phases = [
        (300.0, Activity::rest()),
        (180.0, Activity::standing()),
        (240.0, Activity::run(3.0)),
    ];
    for (secs, doing) in phases {
        base.advance(secs, &doing);
        let drive = plugged.advance_with_plugins(secs, &doing, &mut [&mut noop]);
        assert!(drive.is_none());
    }

    assert!((base.blood.map - plugged.blood.map).abs() < 1e-5);
    assert!((base.blood.cvp - plugged.blood.cvp).abs() < 1e-5);
    assert!((base.blood.heart_bpm - plugged.blood.heart_bpm).abs() < 1e-5);
    assert!((base.blood.output - plugged.blood.output).abs() < 1e-5);
    assert!((base.blood.blood_l - plugged.blood.blood_l).abs() < 1e-5);
    assert!((base.pao2 - plugged.pao2).abs() < 1e-5);
    assert!((base.paco2 - plugged.paco2).abs() < 1e-5);
    assert!((base.sao2 - plugged.sao2).abs() < 1e-5);
    assert!((base.lactate_mmol - plugged.lactate_mmol).abs() < 1e-5);
    assert!((base.ph() - plugged.ph()).abs() < 1e-5);
    assert!((base.breath.ventilation - plugged.breath.ventilation).abs() < 1e-5);
    assert!((base.fatigue[Group::Trunk].tired - plugged.fatigue[Group::Trunk].tired).abs() < 1e-5);
    assert_eq!(plugged.pooled_blood_l(), 0.0);
}

#[test]
fn mock_pelvis_plugin_couples_hemodynamics_and_restores_volume() {
    let who = Subject::default();
    let doing = Activity::rest();
    let mut body = Physiology::new(who);
    body.advance(10.0 * 60.0, &doing);

    let baseline_blood = body.blood.blood_l;
    let baseline_cvp = body.blood.cvp;
    let baseline_hr = body.blood.heart_bpm;
    let baseline_vent = body.breath.ventilation;
    let baseline_other_flow = body.blood.flow[Bed::Other];

    let mut pelvis = MockPelvisPlugin::new(true);
    let drive = body
        .advance_with_plugins(120.0, &doing, &mut [&mut pelvis])
        .expect("mock pelvis emits tissue drive");

    // Snapshot captured valid live values.
    let snap = pelvis.last_snap.expect("plugin should receive snapshot");
    assert_eq!(snap.who, who);
    assert!(snap.map_mmhg.is_finite() && snap.sao2 > 0.8);
    assert!((snap.sympathetic + snap.vagal - 1.0).abs() < 1e-5);

    // Tissue drive passed through cleanly.
    assert!((drive.engorgement - 0.72).abs() < 1e-6);
    assert!((drive.compliance_scale - 0.65).abs() < 1e-6);
    assert!((drive.perfusion - 0.85).abs() < 1e-6);

    // Pooled volume is honestly subtracted from central circulation (not lost).
    assert!((body.pooled_blood_l() - 0.12).abs() < 1e-6);
    assert!((body.blood.blood_l - (baseline_blood - 0.12)).abs() < 1e-5);
    assert_eq!(body.blood.lost_l, 0.0);

    // Hemodynamic & respiratory responses.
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
        body.breath.ventilation > baseline_vent + 1.0,
        "ventilation {} should rise from {baseline_vent}",
        body.breath.ventilation
    );
    assert!(
        body.blood.flow[Bed::Other] > baseline_other_flow + 0.1,
        "Bed::Other flow {} should rise from {baseline_other_flow}",
        body.blood.flow[Bed::Other]
    );
    assert!(body.bracing(Group::Trunk) > 0.2);

    // Detumescence returns exact blood volume and settles vitals back.
    pelvis.active = false;
    let neutral = body
        .advance_with_plugins(10.0 * 60.0, &doing, &mut [&mut pelvis])
        .expect("default neutral drive");
    assert_eq!(neutral, PelvicTissueDrive::default());
    assert_eq!(body.pooled_blood_l(), 0.0);
    assert!(
        (body.blood.blood_l - baseline_blood).abs() < 1e-5,
        "blood {} should restore to {baseline_blood}",
        body.blood.blood_l
    );
    assert!((body.blood.cvp - baseline_cvp).abs() < 0.25);
    assert!((body.blood.heart_bpm - baseline_hr).abs() < 2.0);
    assert!((body.breath.ventilation - baseline_vent).abs() < 0.6);
}

#[test]
fn detaching_plugin_with_empty_slice_returns_pooled_blood() {
    let mut body = Physiology::new(Subject::default());
    body.advance(60.0, &Activity::rest());
    let start_blood = body.blood.blood_l;

    let mut pelvis = MockPelvisPlugin::new(true);
    let _ = body.advance_with_plugins(30.0, &Activity::rest(), &mut [&mut pelvis]);
    assert!((body.pooled_blood_l() - 0.12).abs() < 1e-6);

    let drive = body.advance_with_plugins(10.0, &Activity::rest(), &mut []);
    assert!(drive.is_none());
    assert_eq!(body.pooled_blood_l(), 0.0);
    assert!((body.blood.blood_l - start_blood).abs() < 1e-5);
}

#[test]
fn hostile_plugin_values_are_sanitized_and_clamped() {
    let mut body = Physiology::new(Subject::default());
    body.advance(60.0, &Activity::rest());
    let mut hostile = HostilePlugin;
    let drive = body
        .advance_with_plugins(10.0, &Activity::rest(), &mut [&mut hostile])
        .expect("hostile plugin returns drive");

    assert!(body.blood.map.is_finite());
    assert!(body.blood.cvp.is_finite());
    assert!(body.blood.heart_bpm.is_finite());
    assert!(body.blood.blood_l.is_finite());
    assert!(body.breath.ventilation.is_finite());
    assert!(body.vo2_l.is_finite());
    assert!(body.ph().is_finite());
    assert!((0.0..=0.5).contains(&body.pooled_blood_l()));

    assert!((0.0..=1.0).contains(&drive.perfusion));
    assert!((0.0..=1.0).contains(&drive.engorgement));
    assert!(drive.compliance_scale > 0.0 && drive.compliance_scale.is_finite());
    assert!((0.0..=1.0).contains(&drive.moisture));
    assert!((-10.0..=10.0).contains(&drive.temp_delta_c));
    assert!((0.0..=1.0).contains(&drive.color_shift));
    assert!((0.0..=1.0).contains(&drive.pelvic_floor_tone));
}

#[cfg(feature = "skin")]
#[test]
fn living_body_routes_plugins_end_to_end() {
    use foreplay_physiology::skin::LivingBody;
    use foreplay_skin::Surroundings;

    let mut living = LivingBody::new(Subject::default());
    let air = Surroundings::mild();
    let mut pelvis = MockPelvisPlugin::new(true);

    let baseline_blood = living.inside.blood.blood_l;
    let drive = living
        .step_with_plugins(10.0, &Activity::rest(), &air, &mut [&mut pelvis])
        .expect("tissue drive from LivingBody");
    assert!((drive.engorgement - 0.72).abs() < 1e-6);
    assert!((living.inside.pooled_blood_l() - 0.12).abs() < 1e-6);
    assert!(living.inside.blood.blood_l < baseline_blood - 0.11);
    assert!((living.skin.heart_bpm - living.inside.blood.heart_bpm).abs() < 1e-5);
}

#[cfg(feature = "people")]
#[test]
fn flexing_body_routes_plugins_end_to_end() {
    use foreplay_people::{BodyScan, Flex, InnerRig, MuscleRig, Person, PersonRecipe, fit_stance};
    use foreplay_physiology::people::FlexingBody;

    let person = Person::new(&PersonRecipe::man(3, 1.78, 85.0)).unwrap();
    let inner = InnerRig::new(&person, BodyScan::builtin()).unwrap();
    let rig = MuscleRig::new(&person, inner).unwrap();
    let pose = fit_stance();
    let flex = Flex::default();
    let doing = Activity::standing();

    let mut body = FlexingBody::new(Subject::default());
    let mut pelvis = MockPelvisPlugin::new(true);
    let (bulge, drive) = body
        .step_with_plugins(5.0, &person, &rig, &pose, &flex, None, &doing, &mut [&mut pelvis])
        .unwrap();
    assert!(!bulge.tension.is_empty());
    let drive = drive.expect("tissue drive from FlexingBody");
    assert!((drive.engorgement - 0.72).abs() < 1e-6);
    assert!((body.inside.pooled_blood_l() - 0.12).abs() < 1e-6);
    assert!(body.inside.bracing(Group::Trunk) > 0.2);
}
