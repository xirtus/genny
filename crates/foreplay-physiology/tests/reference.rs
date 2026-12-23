// SPDX-License-Identifier: GPL-3.0-only

//! The model against published measurements.
//!
//! Every test here names where its numbers come from and holds the model to a
//! band around them, not to the exact figure: these are group means from
//! different laboratories and different people. A test that starts failing
//! means the model has drifted out of the range real bodies were measured in.

use foreplay_physiology::{Activity, Air, Bed, Fatigue, Group, Physiology, Subject};

fn after(who: Subject, parts: &[(f32, Activity)]) -> Physiology {
    let mut body = Physiology::new(who);
    for (minutes, doing) in parts {
        body.advance(minutes * 60.0, doing);
    }
    body
}

/// Textbook resting values for a healthy adult: output around 5 to 6 L/min,
/// pressure around 90, filling pressure a few mmHg, 40 mmHg of carbon dioxide,
/// nearly full saturation, and only a quarter of the oxygen taken out.
#[test]
fn a_body_at_rest_reads_like_a_textbook() {
    let b = after(Subject::default(), &[(20.0, Activity::rest())]);
    assert!(
        (55.0..78.0).contains(&b.blood.heart_bpm),
        "heart {}",
        b.blood.heart_bpm
    );
    assert!(
        (4.6..6.6).contains(&b.blood.output),
        "output {}",
        b.blood.output
    );
    assert!(
        (82.0..100.0).contains(&b.blood.map),
        "pressure {}",
        b.blood.map
    );
    assert!((0.0..8.0).contains(&b.blood.cvp), "filling {}", b.blood.cvp);
    assert!(
        (60.0..110.0).contains(&b.blood.stroke_ml),
        "stroke {}",
        b.blood.stroke_ml
    );
    assert!(
        (4.0..9.0).contains(&b.breath.moved()),
        "air {}",
        b.breath.moved()
    );
    assert!(
        (9.0..18.0).contains(&b.breath.rate),
        "breaths {}",
        b.breath.rate
    );
    assert!(
        (36.0..44.0).contains(&b.paco2),
        "carbon dioxide {}",
        b.paco2
    );
    assert!((80.0..105.0).contains(&b.pao2), "oxygen {}", b.pao2);
    assert!((0.95..0.99).contains(&b.sao2), "saturation {}", b.sao2);
    assert!((7.35..7.45).contains(&b.ph()), "pH {}", b.ph());
    assert!(
        (0.6..1.6).contains(&b.lactate_mmol),
        "lactate {}",
        b.lactate_mmol
    );
    assert!(
        (0.18..0.32).contains(&b.extraction()),
        "extraction {}",
        b.extraction()
    );
    assert!((0.18..0.33).contains(&b.vo2_l), "oxygen used {}", b.vo2_l);
}

/// Where the blood goes at rest (Joyner & Casey 2015, and the usual reference
/// man): about 0.75 L/min to the brain, 1.0 to 1.6 to the gut and liver, about
/// 1.0 to 1.2 to the kidneys, 0.15 to 0.25 to the heart's own muscle.
#[test]
fn resting_blood_is_shared_out_as_measured() {
    let b = after(Subject::default(), &[(20.0, Activity::rest())]);
    let f = &b.blood.flow;
    assert!(
        (0.55..0.95).contains(&f[Bed::Brain]),
        "brain {}",
        f[Bed::Brain]
    );
    assert!(
        (0.9..1.8).contains(&f[Bed::Splanchnic]),
        "gut {}",
        f[Bed::Splanchnic]
    );
    assert!(
        (0.8..1.4).contains(&f[Bed::Kidneys]),
        "kidneys {}",
        f[Bed::Kidneys]
    );
    assert!(
        (0.15..0.4).contains(&f[Bed::Heart]),
        "heart {}",
        f[Bed::Heart]
    );
    assert!(
        (f.sum() - b.blood.output).abs() < 0.2,
        "the shares must add up to the output"
    );
}

/// A trained man riding, against Mortensen et al. 2008
/// (doi 10.1113/jphysiol.2007.149401; 13 men, 84.7 kg, VO2max 4.7 L/min):
/// at rest output 6.2 L/min; at the top output 26.9, heart 189, pressure 139,
/// filling +5, arterial pH 7.19, lactate 14.0 mmol/L, 82 % of the oxygen taken
/// out, saturation 95.3 %.
#[test]
fn a_hard_ride_matches_the_catheter_study() {
    let who = Subject::trained_man();
    let mut b = after(who, &[(10.0, Activity::rest())]);
    assert!(
        (5.4..7.2).contains(&b.blood.output),
        "resting output {}",
        b.blood.output
    );

    b.advance(8.0 * 60.0, &Activity::at_intensity(&who, 0.6));
    assert!(
        (17.0..24.0).contains(&b.blood.output),
        "output at 60% {}",
        b.blood.output
    );
    assert!(
        (125.0..165.0).contains(&b.blood.heart_bpm),
        "heart at 60% {}",
        b.blood.heart_bpm
    );
    assert!(
        (12.0..19.0).contains(&((b.arterial_o2 - b.venous_o2) / 10.0)),
        "difference at 60%"
    );

    for step in 1u8..=5 {
        b.advance(
            2.0 * 60.0,
            &Activity::at_intensity(&who, 0.6 + 0.08 * f32::from(step)),
        );
    }
    assert!(
        (24.0..30.0).contains(&b.blood.output),
        "top output {}",
        b.blood.output
    );
    assert!(
        (178.0..195.0).contains(&b.blood.heart_bpm),
        "top heart {}",
        b.blood.heart_bpm
    );
    assert!(
        (125.0..155.0).contains(&b.blood.map),
        "top pressure {}",
        b.blood.map
    );
    assert!(
        (125.0..170.0).contains(&b.blood.stroke_ml),
        "top stroke {}",
        b.blood.stroke_ml
    );
    assert!((4.3..5.2).contains(&b.vo2_l), "top oxygen {}", b.vo2_l);
    assert!(
        (0.72..0.88).contains(&b.extraction()),
        "top extraction {}",
        b.extraction()
    );
    assert!((0.92..0.98).contains(&b.sao2), "top saturation {}", b.sao2);
    assert!(
        (30.0..42.0).contains(&b.paco2),
        "top carbon dioxide {}",
        b.paco2
    );
    assert!((7.1..7.33).contains(&b.ph()), "top pH {}", b.ph());
    assert!(
        (9.0..19.0).contains(&b.lactate_mmol),
        "top lactate {}",
        b.lactate_mmol
    );
    assert!(
        (110.0..190.0).contains(&b.breath.moved()),
        "top air {}",
        b.breath.moved()
    );
    // The gut and the kidneys have given up most of theirs.
    assert!(b.blood.flow[Bed::Splanchnic] < 0.55 * b.blood.rest_flow(Bed::Splanchnic));
    assert!(b.blood.flow[Bed::Kidneys] < 0.55 * b.blood.rest_flow(Bed::Kidneys));
    // The brain keeps its own, whatever the competition.
    assert!(b.blood.flow[Bed::Brain] > 0.8 * b.blood.rest_flow(Bed::Brain));
    // Published peaks for working muscle are 250 to 400 mL/min per 100 g
    // (Joyner & Casey 2015); 100 to 250 for a whole-body effort where the
    // heart, not the muscle, is the limit.
    let per_100g = b.muscle_flow_ml_100g(12.0);
    assert!((90.0..320.0).contains(&per_100g), "muscle flow {per_100g}");
}

/// The pulse falls by 15 to 30 beats in the first minute after a hard effort
/// and nearly all the way back within ten (Kannankeril and the recovery
/// literature; trained cyclists dropped 22 to 25 beats at one minute).
#[test]
fn the_pulse_comes_down_after_the_work_stops() {
    let who = Subject::trained_man();
    let mut b = after(
        who,
        &[
            (5.0, Activity::rest()),
            (6.0, Activity::at_intensity(&who, 0.85)),
        ],
    );
    let top = b.blood.heart_bpm;
    b.advance(60.0, &Activity::rest());
    let drop = top - b.blood.heart_bpm;
    assert!(
        (15.0..55.0).contains(&drop),
        "fell {drop} in the first minute"
    );
    b.advance(9.0 * 60.0, &Activity::rest());
    assert!(
        b.blood.heart_bpm < who.heart_rest() + 22.0,
        "ten minutes later {}",
        b.blood.heart_bpm
    );
    // Oxygen is still being used to put the body back together.
    assert!(
        b.vo2_l > b.who.vo2_rest_l() * 1.3,
        "still paying {}",
        b.vo2_l
    );
}

/// Standing up, against 60-degree head-up tilt in healthy adults (stroke
/// volume 103 -> 61 mL by ten minutes, output 7.7 -> 5.2 L/min, pulse up 10 to
/// 20, pressure held).
#[test]
fn standing_up_empties_the_heart_and_quickens_it() {
    let who = Subject::default();
    let mut b = after(who, &[(15.0, Activity::rest())]);
    let (sv, co, hr, map) = (
        b.blood.stroke_ml,
        b.blood.output,
        b.blood.heart_bpm,
        b.blood.map,
    );
    b.advance(10.0 * 60.0, &Activity::standing());
    assert!(
        b.blood.stroke_ml < 0.82 * sv,
        "stroke {} from {sv}",
        b.blood.stroke_ml
    );
    assert!(
        b.blood.stroke_ml > 0.5 * sv,
        "stroke fell too far: {}",
        b.blood.stroke_ml
    );
    assert!(b.blood.output < co, "output {} from {co}", b.blood.output);
    assert!(
        b.blood.heart_bpm > hr + 8.0,
        "pulse {} from {hr}",
        b.blood.heart_bpm
    );
    assert!(
        (b.blood.map - map).abs() < 12.0,
        "pressure {} from {map}",
        b.blood.map
    );
    assert!(
        b.blood.cvp < 1.0,
        "filling pressure should fall: {}",
        b.blood.cvp
    );
    // Lying down again puts it all back.
    b.advance(5.0 * 60.0, &Activity::rest());
    assert!(
        b.blood.stroke_ml > 0.92 * sv,
        "back down {}",
        b.blood.stroke_ml
    );
}

/// Losing a litre, against Cooke et al. 2015
/// (doi 10.1152/japplphysiol.00106.2015; 1 L taken over 15 minutes): filling
/// pressure 5.9 -> 1.2 mmHg, stroke volume -20 %, pulse +8, pressure held.
#[test]
fn a_litre_of_blood_lost_is_compensated() {
    let who = Subject::default();
    let mut b = after(who, &[(15.0, Activity::rest())]);
    let (sv, hr, map, cvp) = (
        b.blood.stroke_ml,
        b.blood.heart_bpm,
        b.blood.map,
        b.blood.cvp,
    );
    b.advance(
        15.0 * 60.0,
        &Activity {
            bleeding_l_s: 1.0 / 900.0,
            ..Activity::rest()
        },
    );
    assert!(
        (0.95..1.05).contains(&b.blood.lost_l),
        "lost {}",
        b.blood.lost_l
    );
    assert!(
        ((cvp - b.blood.cvp) - 4.7).abs() < 2.5,
        "filling fell {}",
        cvp - b.blood.cvp
    );
    let fell = 1.0 - b.blood.stroke_ml / sv;
    assert!((0.1..0.35).contains(&fell), "stroke fell {fell}");
    assert!(
        (4.0..25.0).contains(&(b.blood.heart_bpm - hr)),
        "pulse {}",
        b.blood.heart_bpm - hr
    );
    assert!(
        (b.blood.map - map).abs() < 10.0,
        "pressure held at {}",
        b.blood.map
    );
    assert!(
        b.blood.nerve > 0.4,
        "the reflex should be working: {}",
        b.blood.nerve
    );
}

/// Past about a third of the blood, the defence gives way: the vessels let go,
/// the pulse slows and the pressure falls away (Schiller, Howard & Convertino
/// 2017, doi 10.1177/1535370217694099).
#[test]
fn losing_too_much_blood_ends_in_collapse() {
    let who = Subject::default();
    let mut b = after(who, &[(10.0, Activity::rest())]);
    b.advance(
        20.0 * 60.0,
        &Activity {
            bleeding_l_s: 2.2 / 1200.0,
            ..Activity::rest()
        },
    );
    assert!(
        b.blood.giving_way > 0.5,
        "should be giving way: {}",
        b.blood.giving_way
    );
    assert!(
        b.blood.map < 65.0,
        "pressure should fall away: {}",
        b.blood.map
    );
    assert!(
        b.blood.output < 0.6 * who.cardiac_output_rest_l(),
        "output {}",
        b.blood.output
    );
    // The brain is the last to be given up, and still loses out in the end.
    assert!(b.blood.flow[Bed::Brain] < b.blood.rest_flow(Bed::Brain));
}

/// Thin air. An hour at 3842 m took saturation to 83 to 88 % and the pulse up
/// by about 15 (Dehnert and the hypobaric chamber literature). At the top of
/// Everest, Operation Everest II measured arterial oxygen near 28 mmHg and
/// carbon dioxide near 11 (Sutton et al. 1988).
#[test]
fn thin_air_is_answered_by_breathing_harder() {
    let who = Subject::default();
    let low = after(who, &[(30.0, Activity::rest())]);
    let high = after(who, &[(60.0, Activity::rest().at_altitude(3842.0))]);
    assert!(
        (0.80..0.91).contains(&high.sao2),
        "saturation at 3842 m {}",
        high.sao2
    );
    assert!(
        high.breath.moved() > low.breath.moved() * 1.1,
        "should breathe more"
    );
    let faster = high.blood.heart_bpm - low.blood.heart_bpm;
    assert!((8.0..22.0).contains(&faster), "pulse up by {faster}");
    assert!(
        (26.0..36.0).contains(&high.paco2),
        "carbon dioxide {}",
        high.paco2
    );
    assert!(
        high.ph() > 7.42,
        "the blood should turn alkaline: {}",
        high.ph()
    );

    let top = after(who, &[(60.0, Activity::rest().at_altitude(8800.0))]);
    assert!(
        (18.0..34.0).contains(&top.pao2),
        "oxygen at the summit {}",
        top.pao2
    );
    assert!(
        (6.0..16.0).contains(&top.paco2),
        "carbon dioxide at the summit {}",
        top.paco2
    );
    assert!(top.sao2 < 0.80, "saturation at the summit {}", top.sao2);
    // And what is left to work with is a fraction of what it was.
    let working = after(
        who,
        &[
            (20.0, Activity::rest().at_altitude(8800.0)),
            (6.0, Activity::work(1.0).at_altitude(8800.0)),
        ],
    );
    assert!(
        working.vo2_l < 0.45 * who.vo2_max_l(),
        "work at the summit {}",
        working.vo2_l
    );
}

/// Breathing air, people give in after about 40 to 70 seconds; a few breaths
/// of oxygen first makes it far longer (Parkes 2006,
/// doi 10.1113/expphysiol.2005.031625).
#[test]
fn holding_the_breath_ends_in_a_breath() {
    let hold = |air: Air| {
        let mut b = Physiology::new(Subject::default());
        b.advance(
            5.0 * 60.0,
            &Activity {
                air,
                ..Activity::rest()
            },
        );
        let mut t = 0.0;
        while t < 400.0 && !b.breath.at_breakpoint() {
            b.advance(
                1.0,
                &Activity {
                    hold_breath: 1.0,
                    air,
                    ..Activity::rest()
                },
            );
            t += 1.0;
        }
        (t, b)
    };
    let (seconds, b) = hold(Air::sea_level());
    assert!((35.0..90.0).contains(&seconds), "gave in after {seconds} s");
    assert!(
        b.paco2 > 44.0,
        "carbon dioxide should have risen: {}",
        b.paco2
    );
    assert!(
        b.sao2 > 0.7,
        "nobody holds their breath to unconsciousness: {}",
        b.sao2
    );
    let (with_oxygen, _) = hold(Air {
        oxygen_fraction: 1.0,
        ..Air::sea_level()
    });
    assert!(
        with_oxygen > seconds,
        "breathing oxygen first should help: {with_oxygen} vs {seconds}"
    );
}

/// The fatigue model against the endurance curves it was fitted to
/// (Frey Law & Avin 2010). Holding still at a fifth of what a joint can do
/// lasts minutes; at four fifths, seconds.
#[test]
fn muscle_gives_out_when_the_curves_say_it_should() {
    for g in Group::ALL {
        for effort in [0.2, 0.3, 0.4, 0.5, 0.6] {
            let measured = g.measured_endurance_s(effort);
            let model = Fatigue::default()
                .endurance_s(g, effort, 8000.0)
                .expect("it must give out");
            let ratio = model / measured;
            assert!(
                (0.6..1.7).contains(&ratio),
                "{} at {effort}: {model:.0} s against {measured:.0} s",
                g.name()
            );
        }
        // At the highest efforts the model gives out sooner than the measured
        // curve, by up to a third: the published fit is better at the low end.
        let hardest = Fatigue::default()
            .endurance_s(g, 0.9, 8000.0)
            .expect("it must give out");
        assert!(hardest < 40.0, "{} at 90% lasted {hardest} s", g.name());
    }
}

/// Tiredness in one group does not spread to another, and rest brings it back.
#[test]
fn tired_muscle_comes_back_with_rest() {
    let mut f = Fatigue::default();
    let mut asked = [0.0; foreplay_physiology::GROUPS];
    asked[Group::Elbow as usize] = 0.6;
    for _ in 0..200 {
        f.step(0.5, &asked);
    }
    assert!(
        f[Group::Elbow].tired > 0.3,
        "elbow {}",
        f[Group::Elbow].tired
    );
    assert!(f[Group::Knee].tired < 0.01, "the knee was not working");
    for _ in 0..3600 {
        f.step(1.0, &[0.0; foreplay_physiology::GROUPS]);
    }
    assert!(
        f[Group::Elbow].tired < 0.12,
        "an hour's rest should clear it: {}",
        f[Group::Elbow].tired
    );
}

/// The same work in bigger or smaller steps gives the same body.
#[test]
fn the_step_size_does_not_matter() {
    let run = |dt: f32| {
        let mut b = Physiology::new(Subject::default());
        let doing = Activity::run(3.0);
        let steps = (600.0 / dt) as usize;
        for _ in 0..steps {
            b.step(dt, &doing);
        }
        b
    };
    let (fast, slow) = (run(1.0 / 120.0), run(0.5));
    assert!((fast.blood.heart_bpm - slow.blood.heart_bpm).abs() < 2.0);
    assert!((fast.blood.output - slow.blood.output).abs() < 0.4);
    assert!((fast.paco2 - slow.paco2).abs() < 1.0);
    assert!((fast.lactate_mmol - slow.lactate_mmol).abs() < 0.5);
    assert!((fast.core_c - slow.core_c).abs() < 0.05);
}

/// Hours of anything, in any air, and every number stays somewhere a living
/// body could be.
#[test]
fn nothing_runs_away_over_hours() {
    for altitude in [0.0, 2500.0, 6000.0] {
        for doing in [
            Activity::rest(),
            Activity::standing(),
            Activity::run(4.0),
            Activity::work(1.4),
        ] {
            let doing = doing.at_altitude(altitude);
            let b = after(Subject::default(), &[(180.0, doing)]);
            let note = format!("{altitude} m, cost {}", doing.oxygen_cost);
            assert!(
                (30.0..230.0).contains(&b.blood.heart_bpm),
                "heart: {note} {}",
                b.blood.heart_bpm
            );
            assert!(
                (20.0..200.0).contains(&b.blood.map),
                "pressure: {note} {}",
                b.blood.map
            );
            assert!(
                (0.8..40.0).contains(&b.blood.output),
                "output: {note} {}",
                b.blood.output
            );
            assert!((6.5..7.8).contains(&b.ph()), "pH: {note} {}", b.ph());
            assert!((2.0..700.0).contains(&b.pao2), "oxygen: {note} {}", b.pao2);
            assert!(
                (2.0..90.0).contains(&b.paco2),
                "carbon dioxide: {note} {}",
                b.paco2
            );
            assert!(
                (34.0..42.0).contains(&b.core_c),
                "temperature: {note} {}",
                b.core_c
            );
            assert!(
                b.vo2_l.is_finite() && b.vo2_l < b.who.vo2_max_l() * 1.1,
                "oxygen used: {note}"
            );
            let m = b.motion();
            for x in [m.pulse, m.breath, m.tremor, m.pump, m.pant, m.firmness] {
                assert!((0.0..=1.2).contains(&x), "motion: {note} {m:?}");
            }
        }
    }
}

/// A fitter body does the same work with a slower pulse and more blood a beat.
#[test]
fn fitness_shows_in_the_numbers() {
    let doing = Activity::run(3.0);
    let of = |fitness| {
        after(
            Subject {
                fitness,
                ..Subject::default()
            },
            &[(10.0, doing)],
        )
    };
    let (fit, unfit) = (of(0.9), of(0.15));
    assert!(
        fit.blood.heart_bpm + 12.0 < unfit.blood.heart_bpm,
        "{} vs {}",
        fit.blood.heart_bpm,
        unfit.blood.heart_bpm
    );
    assert!(fit.blood.stroke_ml > unfit.blood.stroke_ml * 1.15);
    assert!(
        fit.lactate_mmol < unfit.lactate_mmol,
        "{} vs {}",
        fit.lactate_mmol,
        unfit.lactate_mmol
    );
}
