// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Bodies react to effort and cold the way people do.

use foreplay_skin::{Drive, Physique, SkinRegion, Surroundings, Vitals};

fn after(who: Physique, parts: &[(f32, Drive, f32)]) -> Vitals {
    let mut v = Vitals::new(who);
    for (minutes, drive, air) in parts {
        v.advance(minutes * 60.0, drive, &Surroundings::at(*air));
    }
    v
}

#[test]
fn a_run_shows_and_then_fades() {
    let who = Physique::default();
    let calm = after(who, &[(5.0, Drive::REST, 24.0)]);
    let run = after(who, &[(15.0, Drive::run(3.2), 24.0)]);
    let rested = after(who, &[(15.0, Drive::run(3.2), 24.0), (20.0, Drive::REST, 24.0)]);
    assert!(calm.heart_bpm < 75.0 && calm.breaths_per_min() < 16.0);
    assert!(run.heart_bpm > 150.0 && run.breaths_per_min() > 28.0);
    assert!(run.core_c > calm.core_c + 0.7 && run.core_c < 39.5);
    assert!(run.skin.flush[SkinRegion::Face] > 0.6);
    assert!(run.skin.veins[SkinRegion::Forearms] > 0.7);
    assert!(rested.heart_bpm < 85.0);
    assert!(rested.skin.flush[SkinRegion::Face] < 0.2);
}

#[test]
fn a_sprint_is_paid_for_afterwards() {
    let who = Physique::default();
    let sprint = after(who, &[(1.0, Drive::run(7.0), 20.0)]);
    let soon = after(who, &[(1.0, Drive::run(7.0), 20.0), (0.4, Drive::REST, 20.0)]);
    assert!(sprint.debt > 10.0, "debt {}", sprint.debt);
    // Still panting though the running has stopped.
    assert!(soon.breaths_per_min() > 24.0, "{}", soon.breaths_per_min());
}

#[test]
fn sweat_comes_first_where_people_sweat_most() {
    let v = after(Physique::default(), &[(20.0, Drive::run(3.2), 27.0)]);
    let w = &v.skin.water;
    assert!(w[SkinRegion::Forehead] > w[SkinRegion::UpperArms]);
    assert!(w[SkinRegion::UpperBack] > w[SkinRegion::Thighs]);
    // A hard run costs somewhere between a glass and a large bottle.
    assert!(v.sweat_g > 60.0 && v.sweat_g < 700.0, "{} g", v.sweat_g);
}

#[test]
fn cold_pales_bristles_and_shivers() {
    let v = after(Physique::default(), &[(25.0, Drive::REST, 5.0)]);
    assert!(v.skin.goose[SkinRegion::Forearms] > 0.7);
    assert!(v.skin.flush[SkinRegion::Hands] < -0.3);
    assert!(v.shiver_w > 25.0);
    assert!(v.skin_c[SkinRegion::Hands] < v.skin_c[SkinRegion::Chest] - 3.0);
    assert!((v.core_c - 36.9).abs() < 0.6, "core {}", v.core_c);
}

#[test]
fn fat_keeps_the_cold_out() {
    let lean = Physique { body_fat: 0.10, ..Physique::default() };
    let round = Physique { body_fat: 0.38, ..Physique::default() };
    let day = [(25.0, Drive::REST, 8.0)];
    assert!(after(round, &day).shiver_w < after(lean, &day).shiver_w);
}

#[test]
fn fitness_slows_the_heart() {
    let of = |fitness| after(Physique { fitness, ..Physique::default() }, &[(10.0, Drive::run(2.4), 20.0)]);
    assert!(of(0.9).heart_bpm + 15.0 < of(0.2).heart_bpm);
}

#[test]
fn feelings_reach_the_skin() {
    let feel = |d: Drive| after(Physique::default(), &[(0.5, d, 24.0)]);
    let shy = feel(Drive { embarrassment: 1.0, ..Drive::REST });
    assert!(shy.skin.flush[SkinRegion::Face] > 0.4);
    assert!(shy.skin.flush[SkinRegion::Calves].abs() < 0.2);
    let scared = feel(Drive { fear: 1.0, ..Drive::REST });
    assert!(scared.skin.flush[SkinRegion::Face] < -0.1);
    assert!(scared.heart_bpm > 85.0);
}

#[test]
fn frame_rate_does_not_matter() {
    let run = |hz: f32| {
        let mut v = Vitals::new(Physique::default());
        for _ in 0..(240.0 * hz) as usize {
            v.step(1.0 / hz, &Drive::run(3.0), &Surroundings::mild());
        }
        v
    };
    let (a, b) = (run(120.0), run(20.0));
    assert!((a.heart_bpm - b.heart_bpm).abs() < 1.5);
    assert!((a.core_c - b.core_c).abs() < 0.03);
    assert!((a.skin.water[SkinRegion::Forehead] - b.skin.water[SkinRegion::Forehead]).abs() < 1.0);
}

#[test]
fn hours_in_any_weather_stay_sane() {
    for air in [-30.0, 5.0, 24.0, 48.0] {
        for drive in [Drive::REST, Drive::run(6.0), Drive::work(2.0)] {
            let v = after(Physique::default(), &[(180.0, drive, air)]);
            assert!(v.heart_bpm.is_finite() && (35.0..230.0).contains(&v.heart_bpm), "{air} {}", v.heart_bpm);
            assert!((25.0..45.0).contains(&v.core_c), "{air} core {}", v.core_c);
            let m = v.motion();
            for x in [m.breath, m.tremor, m.pump, m.pant] {
                assert!((0.0..=1.2).contains(&x), "{air} {m:?}");
            }
            for r in SkinRegion::ALL {
                assert!((-1.0..=1.0).contains(&v.skin.flush[r]));
                assert!((0.0..200.0).contains(&v.skin.water[r]), "{air} {r:?} {}", v.skin.water[r]);
            }
        }
    }
}
