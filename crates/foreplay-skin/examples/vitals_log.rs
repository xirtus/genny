// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Prints a body's state through a run and its recovery, then in the cold.
//!
//! `cargo run -p foreplay-skin --example vitals_log`

use foreplay_skin::{Drive, Physique, SkinRegion as R, Surroundings, Vitals};

fn line(label: &str, minute: f32, v: &Vitals) {
    let m = v.motion();
    println!(
        "{label:<8} {minute:>5.1} min | heart {:>3.0} breaths {:>2.0} air {:>3.0} l/min debt {:>4.1} | core {:.2} skin {:.1} hand {:.1} | sweat {:>4.0} g, forehead {:>3.0} back {:>3.0} arm {:>3.0} g/m2 | flush face {:>5.2} arm {:>5.2} | veins {:.2} goose {:.2} shiver {:>3.0} W/m2 tremor {:.2} pump {:.2}",
        v.heart_bpm,
        v.breaths_per_min(),
        v.ventilation,
        v.debt,
        v.core_c,
        v.skin_c.mean(),
        v.skin_c[R::Hands],
        v.sweat_g,
        v.skin.water[R::Forehead],
        v.skin.water[R::UpperBack],
        v.skin.water[R::Forearms],
        v.skin.flush[R::Face],
        v.skin.flush[R::Forearms],
        v.skin.veins[R::Forearms],
        v.skin.goose[R::Forearms],
        v.shiver_w,
        m.tremor,
        m.pump,
    );
}

fn main() {
    let scenes: [(&str, Surroundings, Drive, f32); 6] = [
        ("rest", Surroundings::mild(), Drive::REST, 10.0),
        ("run", Surroundings::mild(), Drive::run(3.2), 15.0),
        ("sprint", Surroundings::mild(), Drive::run(6.5), 1.0),
        ("recover", Surroundings::mild(), Drive::REST, 15.0),
        ("cold 5C", Surroundings::at(5.0), Drive::REST, 30.0),
        ("warm up", Surroundings::at(28.0), Drive::REST, 15.0),
    ];
    let mut v = Vitals::new(Physique::default());
    for (label, air, drive, minutes) in scenes {
        let parts = 5;
        for k in 1..=parts {
            v.advance(minutes * 60.0 / parts as f32, &drive, &air);
            line(label, minutes * k as f32 / parts as f32, &v);
        }
    }
}
