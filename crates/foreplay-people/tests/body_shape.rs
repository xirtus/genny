// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! Every body slider moves its own measurement and leaves the others alone.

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
        for area in BodyArea::ALL {
            for amount in [-2.0, 2.0] {
                // These stop where the skin would sink into the ribs.
                if amount < 0.0 && [BodyArea::Bust, BodyArea::Chest].contains(&area) {
                    continue;
                }
                let mut r = recipe;
                r.body.set(area, amount);
                let after = Person::new(&r).unwrap().tape;
                for a in BodyArea::ALL {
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
            assert!(off < 0.1, "{what}");
        }
    });
}
