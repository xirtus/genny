// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Every body slider moves its own measurement and leaves the others alone.
//! The breasts lie on the chest, so their two sliders move the chest's depth.

use foreplay_people::{BodyArea, Person, PersonRecipe};

fn bodies() -> [PersonRecipe; 4] {
    let plain = |r: PersonRecipe| PersonRecipe { variety: 0.0, ..r };
    [
        plain(PersonRecipe::woman(3, 1.60, 50.0)),
        plain(PersonRecipe::woman(3, 1.70, 95.0)),
        plain(PersonRecipe::man(3, 1.85, 72.0)),
        plain(PersonRecipe::man(3, 1.76, 110.0)),
    ]
}

#[test]
fn a_slider_moves_only_its_own_measurement() {
    let worst = |recipe: PersonRecipe| {
        let mut worst = (0.0, String::new());
        let k = recipe.height_m / 1.727;
        let before = Person::new(&recipe).unwrap().tape;
        let breasts = [BodyArea::Bust, BodyArea::BustLift];
        for area in BodyArea::ALL {
            if breasts.contains(&area) {
                continue;
            }
            for amount in [-2.0, 2.0] {
                // These stop where the skin would sink into the ribs.
                if amount < 0.0 && area == BodyArea::Chest {
                    continue;
                }
                let mut r = recipe;
                r.body.set(area, amount);
                let after = Person::new(&r).unwrap().tape;
                for a in BodyArea::ALL {
                    if breasts.contains(&a) {
                        continue;
                    }
                    let want = if a == area {
                        amount * a.step_cm() * k
                    } else {
                        0.0
                    };
                    let off = (after.cm(a) - before.cm(a) - want).abs();
                    if off > worst.0 {
                        worst = (off, format!("{area:?} {amount}: {a:?} off by {off} cm"));
                    }
                }
            }
        }
        worst
    };
    std::thread::scope(|s| {
        for t in bodies().map(|r| s.spawn(move || worst(r))) {
            let (off, what) = t.join().unwrap();
            println!("worst: {what}");
            // The measured average and the breasts under the sliders bend the
            // tape a little.
            assert!(off < 0.3, "{what}");
        }
    });
}
