# Scanned faces and expressions

Faces learned from real head scans, from Google's [GNM](https://github.com/google/GNM) (Apache-2.0), carried onto
the people mesh. The data ships in the crate (about 7 MB); see [its notes](../../crates/foreplay-people/data/README.md).

```rust
let p = Person::new(&PersonRecipe { scan_face: 1.0, ..PersonRecipe::random(seed) })?; // a face by seed
let q = Person::with_scan_face(&recipe, &numbers)?;                                   // your own 170 numbers
hero.set_scan_expression(ScanExpression::Smile, 0.9);                                 // 21 scanned expressions
```

![Four generated people without and with scanned faces](scan-faces.jpg)
![A muscle-mix smile and the scanned smile](scan-smile.jpg)
![The average woman's and man's face at four body mass indexes](scan-weight.jpg)

The pictures use Persona's skin, eyes and hair from the Foreplay engine, which are not in this repository.

`scan_face` defaults to 0, which keeps every existing person as they were. Scanned faces get fuller or leaner with
body mass. Google's labels cover two sexes and four broad groups, and the scans do not cover the whole world
evenly. There are no age labels.
