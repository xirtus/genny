// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Dresses a person and prints how the clothes sit: `try_on [EDGE] [FRAMES]`.

use foreplay_drape::{Fabric, Style};
use foreplay_people::{Cut, Dressed, Motion, Person, PersonRecipe};
use std::time::Instant;

fn main() {
    let a: Vec<f32> = std::env::args().skip(1).filter_map(|s| s.parse().ok()).collect();
    let edge = a.first().copied().unwrap_or(0.02);
    let frames = a.get(1).copied().unwrap_or(60.0) as usize;
    let p = Person::new(&PersonRecipe::man(1, 1.79, 77.0)).expect("person");
    let mut d = Dressed::new(&p).expect("measures");
    let report = |d: &Dressed, what: &str, t: Instant| {
        println!("{what}: {} points, {:.2} s, {} crossings, stretch {:.3?}", d.cloth.at.len(), t.elapsed().as_secs_f32(), d.cloth.crossings(), d.cloth.stretch());
    };
    for (cut, s, f) in [
        (Cut::Trousers, Style { ease: 0.16, length: 1.0, sleeve: 0.0, flare: 0.04, edge }, Fabric::TWILL),
        (Cut::Shirt, Style { ease: 0.16, length: 0.5, sleeve: 0.4, flare: 0.0, edge }, Fabric::JERSEY),
    ] {
        let t = Instant::now();
        d.put_on(cut, &s, &f);
        report(&d, &format!("{cut:?}"), t);
    }
    let idle = Motion::Idle.pose(&p.anatomy, 0.0);
    let t = Instant::now();
    for k in 0..frames {
        let s = ((k + 1) as f32 / 45.0).min(1.0);
        d.step(&p.pose(&Dressed::towards(&idle, s * s * (3.0 - 2.0 * s))).expect("pose"), 1.0 / 60.0);
        if k % 15 == 14 {
            report(&d, &format!("frame {k}"), t);
        }
    }
}
