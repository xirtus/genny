# Scanned faces and expressions

Faces learned from real head scans, from Google's [GNM](https://github.com/google/GNM) (Apache-2.0), carried onto
the people mesh. The data ships in the crate (about 7 MB); see [its notes](../../crates/foreplay-people/data/README.md).

```rust
let p = Person::new(&PersonRecipe::random_scanned(seed))?;   // a face by seed, with a skin tone that suits it
let m = scan_person("Mina").unwrap().person()?;             // one of the eight named people (SCAN_CAST)
let q = Person::with_scan_face(&recipe, &numbers)?;                                   // your own 170 numbers
ScanFaces::builtin().shape(&mut numbers, &[(ScanFeature::JawWidth, -2.0)]);          // 16 sliders, in standard deviations
hero.set_scan_expression(ScanExpression::Smile, 0.9);                                 // 21 scanned expressions
```

![The eight named people](scan-faces.jpg)
![A muscle-mix smile and the scanned smile](scan-smile.jpg)
![Scanned open smiles, before and after the backs of the lips were moved out of the gap](scan-open-smiles.jpg)
![The average woman's and man's face at four body mass indexes](scan-weight.jpg)

The pictures use Persona's skin, eyes and hair from the Foreplay engine, which are not in this repository.

`scan_face` defaults to 0, which keeps every existing person as they were. Scanned faces get fuller or leaner with
body mass. Google's labels cover two sexes and four broad groups, and the scans do not cover the whole world
evenly. There are no age labels and no skin colours: the usual tone for each group is our own choice.
