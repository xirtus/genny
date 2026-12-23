// SPDX-License-Identifier: GPL-3.0-only

//! Prints what the body does in each of the situations the model is checked
//! against, beside the published values.
//!
//! ```sh
//! cargo run --release -p foreplay-physiology --example physiology_log
//! ```

use foreplay_physiology::{Activity, Bed, Group, Physiology, Subject};

fn line(label: &str, b: &Physiology) {
    println!(
        "{label:<22} HR {:5.0}  SV {:4.0}  CO {:5.1}  MAP {:5.0}  CVP {:5.1}  VO2 {:4.2}  VE {:5.1}  f {:4.0}  SaO2 {:4.1}%  PaO2 {:5.1}  PaCO2 {:4.1}  pH {:5.2}  lac {:5.1}  ext {:3.0}%  core {:4.1}",
        b.blood.heart_bpm,
        b.blood.stroke_ml,
        b.blood.output,
        b.blood.map,
        b.blood.cvp,
        b.vo2_l,
        b.breath.moved(),
        b.breath.rate,
        b.sao2 * 100.0,
        b.pao2,
        b.paco2,
        b.ph(),
        b.lactate_mmol,
        b.extraction() * 100.0,
        b.core_c,
    );
}

fn beds(b: &Physiology) {
    print!("    blood, L/min: ");
    for bed in Bed::ALL {
        print!("{} {:.2}  ", bed.name(), b.blood.flow[bed]);
    }
    println!();
}

fn main() {
    println!(
        "== rested, lying still (expect HR 55-75, CO 5-6.5, MAP 85-100, CVP 2-7, VE 5-8, SaO2 97-99) =="
    );
    let mut body = Physiology::new(Subject::default());
    body.advance(20.0 * 60.0, &Activity::rest());
    line("lying still", &body);
    beds(&body);

    println!(
        "\n== standing up (expect SV -25 to -45%, CO -15 to -30%, HR +10 to +25, MAP held) =="
    );
    let before = (
        body.blood.stroke_ml,
        body.blood.output,
        body.blood.heart_bpm,
        body.blood.map,
    );
    body.advance(10.0 * 60.0, &Activity::standing());
    line("standing 10 min", &body);
    println!(
        "    SV {:+.0}%  CO {:+.0}%  HR {:+.0}  MAP {:+.0}",
        (body.blood.stroke_ml / before.0 - 1.0) * 100.0,
        (body.blood.output / before.1 - 1.0) * 100.0,
        body.blood.heart_bpm - before.2,
        body.blood.map - before.3
    );

    println!(
        "\n== a trained man riding (Mortensen 2008: rest CO 6.2, 60% CO 21 HR 142, max CO 26-28 HR 189 MAP 139 lac 14 pH 7.19 ext 82%) =="
    );
    let mut rider = Physiology::new(Subject::trained_man());
    rider.advance(10.0 * 60.0, &Activity::rest());
    line("rider, rested", &rider);
    let who = Subject::trained_man();
    rider.advance(8.0 * 60.0, &Activity::at_intensity(&who, 0.6));
    line("8 min at 60%", &rider);
    for step in 1u8..=5 {
        rider.advance(
            2.0 * 60.0,
            &Activity::at_intensity(&who, 0.6 + 0.08 * f32::from(step)),
        );
    }
    line("ramp to all out", &rider);
    beds(&rider);
    println!(
        "    working muscle, mL/min/100 g with 12 kg working: {:.0}",
        rider.muscle_flow_ml_100g(12.0)
    );
    rider.advance(60.0, &Activity::rest());
    line("1 min after", &rider);
    rider.advance(9.0 * 60.0, &Activity::rest());
    line("10 min after", &rider);

    println!(
        "\n== losing a litre of blood over 15 min (Cooke 2015: CVP 5.9->1.2, SV -20%, HR +8, MAP held) =="
    );
    let mut hurt = Physiology::new(Subject::default());
    hurt.advance(10.0 * 60.0, &Activity::rest());
    let before = (
        hurt.blood.stroke_ml,
        hurt.blood.cvp,
        hurt.blood.heart_bpm,
        hurt.blood.map,
    );
    hurt.advance(
        15.0 * 60.0,
        &Activity {
            bleeding_l_s: 1.0 / 900.0,
            ..Activity::rest()
        },
    );
    line("after 1.0 L", &hurt);
    println!(
        "    SV {:+.0}%  CVP {:+.1}  HR {:+.0}  MAP {:+.0}",
        (hurt.blood.stroke_ml / before.0 - 1.0) * 100.0,
        hurt.blood.cvp - before.1,
        hurt.blood.heart_bpm - before.2,
        hurt.blood.map - before.3
    );
    hurt.advance(
        10.0 * 60.0,
        &Activity {
            bleeding_l_s: 1.0 / 600.0,
            ..Activity::rest()
        },
    );
    line("and another litre", &hurt);

    println!(
        "\n== thin air (3842 m, an hour: SpO2 ~83-88%, HR +15. Everest II at PIO2 43: PaO2 28, PaCO2 11) =="
    );
    let mut high = Physiology::new(Subject::default());
    high.advance(60.0 * 60.0, &Activity::rest().at_altitude(3842.0));
    line("3842 m, 1 h", &high);
    let mut top = Physiology::new(Subject::default());
    top.advance(60.0 * 60.0, &Activity::rest().at_altitude(8800.0));
    line("8800 m, 1 h", &top);

    println!("\n== holding the breath (expect 40-70 s to the breakpoint on room air) ==");
    let mut held = Physiology::new(Subject::default());
    held.advance(5.0 * 60.0, &Activity::rest());
    let hold = Activity {
        hold_breath: 1.0,
        ..Activity::rest()
    };
    let mut t = 0.0;
    while t < 180.0 && !held.breath.at_breakpoint() {
        held.advance(1.0, &hold);
        t += 1.0;
    }
    println!(
        "    breakpoint at {t:.0} s, PaCO2 {:.0}, SaO2 {:.0}%",
        held.paco2,
        held.sao2 * 100.0
    );

    println!(
        "\n== how long a group can hold an effort, seconds (model vs Frey Law & Avin 2010) =="
    );
    for g in Group::ALL {
        print!("{:<10}", g.name());
        for effort in [0.2, 0.4, 0.6, 0.8] {
            let model = foreplay_physiology::Fatigue::default()
                .endurance_s(g, effort, 4000.0)
                .unwrap_or(f32::NAN);
            print!(
                "  {:.0}% {:>6.0}/{:<6.0}",
                effort * 100.0,
                model,
                g.measured_endurance_s(effort)
            );
        }
        println!();
    }
}
