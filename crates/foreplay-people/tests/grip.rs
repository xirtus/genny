// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Handles of every thickness lie in the palm with the fingers round them,
//! measured on the skin that is drawn.

use bevy_math::Vec3;
use foreplay_anatomy::pose::{PoseSpec, Side};
use foreplay_people::grip::Hand;
use foreplay_people::{Person, PersonRecipe};

/// Room between the handle and the nearest skin of the palm, the thumb and
/// the four fingers, and how deep the deepest skin is in it. Metres.
fn gaps(person: &Person, side: Side, radius: f32, tilt: f32) -> ([f32; 6], f32) {
    let hold = Hand::new(person, side).unwrap().hold(radius, tilt);
    let mut spec = PoseSpec::rest();
    hold.close(&mut spec, 1.0);
    let mesh = person.mesh(&person.pose(&spec).unwrap());
    let asset = &person.anatomy;
    let letter = if side == Side::Left { "L" } else { "R" };
    let name = |i: u32| asset.bone_name(i as usize).unwrap_or_default();
    let carpal = (0..asset.bones().len()).find(|&i| name(i as u32) == format!("carpal_proximal.{letter}")).unwrap();
    let head = asset.bones()[carpal].head;
    let at = Vec3::new(head[0], head[1], head[2]) + hold.at;
    let used: std::collections::HashSet<u32> = mesh.indices.iter().copied().collect();
    let (mut near, mut deep) = ([f32::INFINITY; 6], 0.0f32);
    for (i, p) in mesh.positions.iter().enumerate() {
        let n = name(person.body.bones[mesh.source[i] as usize][0]);
        if !used.contains(&(i as u32)) || !n.ends_with(letter) {
            continue;
        }
        let stem = n.trim_end_matches(".L").trim_end_matches(".R");
        let part = match stem {
            "metacarpal_1" => 1,
            s if s.starts_with("finger_") => s[s.len() - 1..].parse().unwrap(),
            s if s.starts_with("carpal") || s.starts_with("metacarpal") => 0,
            _ => continue,
        };
        let room = (Vec3::from(*p) - at).reject_from_normalized(hold.along).length() - radius;
        near[part] = near[part].min(room);
        deep = deep.max(-room);
    }
    (near, deep)
}

fn people() -> Vec<Person> {
    [PersonRecipe::woman(3, 1.60, 55.0), PersonRecipe::man(5, 1.90, 95.0), PersonRecipe::man(8, 1.75, 70.0)].iter().map(|r| Person::new(r).unwrap()).collect()
}

#[test]
fn every_finger_touches_what_the_hand_holds() {
    for (who, person) in people().iter().enumerate() {
        for side in [Side::Left, Side::Right] {
            for (radius, tilt) in [(0.011, 0.0), (0.0175, 0.3), (0.0175, 0.5), (0.02, 0.0), (0.025, 0.2), (0.03, 0.0)] {
                let (near, deep) = gaps(person, side, radius, tilt);
                let what = format!("person {who}, {side:?} hand, radius {radius}, lean {tilt}: room {near:?}, {deep} deep");
                assert!(near[1..].iter().all(|v| *v < 0.001) && near[0] < 0.008, "{what}");
                assert!(deep < 0.004, "{what}");
            }
        }
    }
}
