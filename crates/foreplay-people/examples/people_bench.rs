use foreplay_people::{Motion, Person};
use std::time::Instant;
fn main() {
    let p = Person::random(3).unwrap();
    let t = Instant::now();
    for i in 0..50 {
        let _ = p.animate(Motion::Walk, i as f32 * 0.03).unwrap();
    }
    println!(
        "animate: {:.2} ms",
        t.elapsed().as_secs_f64() * 1000.0 / 50.0
    );
    let s = p.animate(Motion::Walk, 0.1).unwrap();
    let t = Instant::now();
    for _ in 0..50 {
        let _ = p.mesh(&s);
    }
    println!("mesh: {:.2} ms", t.elapsed().as_secs_f64() * 1000.0 / 50.0);
    let pose = Motion::Walk.pose(&p.anatomy, 0.1);
    let t = Instant::now();
    for _ in 0..50 {
        let _ = p.bone_matrices(&pose).unwrap();
    }
    println!("bones: {:.3} ms", t.elapsed().as_secs_f64() * 1000.0 / 50.0);
}
