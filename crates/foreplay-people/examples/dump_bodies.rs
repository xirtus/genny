// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Writes the mesh, the skinning and an average woman and man in the basis
//! rest pose as plain text, for `scripts/people/cook_body_build.py`.
//!
//! `cargo run --release -p foreplay-people --example dump_bodies -- OUT.txt`

use foreplay_people::{Person, PersonRecipe, basis::Basis};
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: dump_bodies OUT.txt")?;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    let b = Basis::builtin();
    for j in &b.joints {
        writeln!(f, "j {}", j.name)?;
    }
    for t in &b.triangles {
        writeln!(f, "t {} {} {}", t[0], t[1], t[2])?;
    }
    for (j, w) in b.skin_joints.iter().zip(&b.skin_weights) {
        let j = j.map(|x| x.to_string()).join(" ");
        writeln!(f, "w {j} {}", w.map(|x| x.to_string()).join(" "))?;
    }
    for p in &b.base {
        writeln!(f, "b {} {} {}", p[0], p[1], p[2])?;
    }
    for (key, r) in [
        ("f", PersonRecipe::woman(0, 1.66, 60.0)),
        ("m", PersonRecipe::man(0, 1.78, 74.0)),
    ] {
        let p = Person::new(&PersonRecipe { variety: 0.0, ..r })?;
        let (skin, joints) = b.evaluate(&p.body_coefficients, &[0.0; 20]);
        for p in skin {
            writeln!(f, "{key} {} {} {}", p[0], p[1], p[2])?;
        }
        for p in joints {
            writeln!(f, "{key}j {} {} {}", p[0], p[1], p[2])?;
        }
    }
    Ok(())
}
