// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Writes how the skin of an average woman and man moves from the basis rest
//! pose into a standing one with the arms partly lowered, for
//! `scripts/people/cook_body_form.py`.
//!
//! `cargo run --release -p foreplay-people --example dump_form -- OUT.txt SCULPT WOMAN MAN`
//!
//! `SCULPT` is the amount of the present form under it (0 for a first cook,
//! 1 to refine it); `WOMAN` and `MAN` are `ARMS,LEGS,KNEES,ELBOWS,BACK`: how far
//! the arms are lowered from level, the legs moved apart, the knees and
//! elbows bent and the arms swung back, degrees.

use foreplay_anatomy::pose::PoseSpec;
use foreplay_people::{Person, PersonRecipe};
use std::cell::RefCell;
use std::io::Write;

/// Offset of the probes, metres.
const PROBE: f32 = 0.01;

fn probed(p: &[f32; 3]) -> bool {
    p[1] > 0.10 && p[1] < 1.60
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [path, sculpt, woman, man] = &args[..] else {
        return Err("usage: dump_form OUT.txt SCULPT WOMAN MAN".into());
    };
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    for (key, r, arms) in [
        ("f", PersonRecipe::woman(0, 1.727, 65.0), woman),
        ("m", PersonRecipe::man(0, 1.727, 70.0), man),
    ] {
        let mut recipe = PersonRecipe {
            variety: 0.0,
            measured: 0.0,
            sculpt: 0.0,
            ..r
        };
        // With the form on, the same scan body under it.
        let under = Person::new(&recipe)?.body_coefficients[0];
        recipe.sculpt = sculpt.parse()?;
        // Just above 0 the scan body stays as it is, without the breasts and
        // the straighter front that a body without the form gets.
        let under_form = recipe.sculpt > 0.0;
        recipe.sculpt = recipe.sculpt.max(1e-6);
        let (mut low, mut high) = (45.0, 100.0);
        for _ in 0..if under_form { 16 } else { 0 } {
            let mid = 0.5 * (low + high);
            recipe.mass_kg = Some(mid);
            if Person::new(&recipe)?.body_coefficients[0] < under {
                low = mid;
            } else {
                high = mid;
            }
        }
        let mut pose = PoseSpec::rest();
        let turns: Vec<f32> = arms.split(',').map(str::parse).collect::<Result<_, _>>()?;
        let [arms, legs, knees, elbows, back] = turns[..] else {
            return Err("ARMS,LEGS,KNEES,ELBOWS,BACK".into());
        };
        pose.rotate_sym("humerus", [0.0, 0.0, 1.0], -arms);
        pose.rotate_sym("humerus", [1.0, 0.0, 0.0], back);
        for bone in ["ulna", "radius"] {
            pose.rotate_sym(bone, [0.0, 1.0, 0.0], -elbows);
        }
        pose.rotate_sym("femur", [0.0, 0.0, 1.0], legs);
        pose.rotate_sym("tibia", [1.0, 0.0, 0.0], knees);
        pose.rotate_sym("talus", [1.0, 0.0, 0.0], -knees);
        // The skin moves linearly with its rest place: four probes tell how.
        let mut stands = Vec::new();
        let bare = RefCell::new((Vec::new(), Vec::new()));
        for axis in 0..4 {
            let person = Person::sculpted(&recipe, None, &|skin, joints| {
                if axis == 3 {
                    *bare.borrow_mut() = (skin.to_vec(), joints.to_vec());
                } else {
                    // Crown and soles stay: the body is scaled by them.
                    for p in skin.iter_mut().filter(|p| probed(p)) {
                        p[axis] += PROBE;
                    }
                }
            })?;
            stands.push(person.pose(&pose)?);
        }
        let (skin, joints) = bare.into_inner();
        for (i, p) in skin.iter().enumerate() {
            write!(f, "{key} {} {} {}", p[0], p[1], p[2])?;
            let at = stands[3][i];
            for (axis, s) in stands[..3].iter().enumerate() {
                for a in 0..3 {
                    let still = f32::from(u8::from(a == axis));
                    let moved = (s[i][a] - at[a]) / PROBE;
                    write!(f, " {}", if probed(p) { moved } else { still })?;
                }
            }
            writeln!(f, " {} {} {}", at[0], at[1], at[2])?;
        }
        for p in joints {
            writeln!(f, "{key}j {} {} {}", p[0], p[1], p[2])?;
        }
    }
    Ok(())
}
