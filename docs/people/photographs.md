# Photographs of our people

`foreplay_persona::film` takes a photograph of a Persona head the way a studio camera would: every ray of light is
followed on the processor. Use it for stills and as the yardstick for the game renderer. It takes minutes, not
milliseconds, and it is all our own Rust: no image generator, no scanned skin pictures.

```sh
cargo run --release -p foreplay-persona --example persona_face_portrait -- out.ppm \
    --pssp assets/persona/mhr_lod0_face.pssp --cast "Selene" --long --zoom .86 --size 1080 1350 --film 32
```

`--film` is the number of rays per dot: 16 for a quick look at a small size, 32 for a finished picture (about 20
minutes at 1080 x 1350 on four cores). `--window left,top,right,bottom` (0..1) draws only that part, for close-ups.

What happens to the light:

| Where | What |
|---|---|
| Skin | It goes in, wanders (red about 1.4 mm, green 0.55, blue 0.3) and comes out elsewhere. Oil on top gives two shines, a broad and a tight one |
| Hair, brows, lashes | Each hair scatters it at its surface, through it, and after one bounce inside |
| Down | About 35 fine pale hairs per square centimetre catch the light at the edge of the face |
| Eyes | They mirror the softbox, the lids and the lashes in front of them, and bend light onto the iris |
| Lens | An aperture: sharp at the eyes, softer toward the ears |

`Studio` holds the lights (`Softbox`), the room, the backdrop, the lens opening and the exposure. The grain that is left
after few rays is shared out between neighbours: under the skin in all directions, in hair only along each hair.

# Ideal proportions

`foreplay_persona::face_ideal` measures a face in millimetres (`FaceSizes::of`) and finds the likeliest real head shape
with given sizes and two equal sides (`ideal_face`). It searches the space of real head scans, so nothing is stretched
the way a slider stretches it: the people below are as unusual as an average real person.

`IDEAL_WOMAN` and `IDEAL_MAN` come from published measurements of groups, never of one person: 21 women and 21 men
known for their looks ([doi 10.1093/asjof/ojad046](https://doi.org/10.1093/asjof/ojad046)), attractive women measured in
3D (Galantucci and others), and the Nefertiti bust
([doi 10.1055/s-0042-1759496](https://doi.org/10.1055/s-0042-1759496)). Measured against them, our earlier women have
eyes about 4 mm too long each, short noses and short lower faces: the proportions of a doll.

The cast set "genny" (`face_cast::GENNY`, 41 women and 41 men from 21 to 72 years old, slim to heavy, the regular
people of our games and the default everywhere) is made this way. So are the "characters" (`face_cast::CHARACTERS`, 82
people from 19 to 88 years old, thin to very heavy, with features you remember). They come only when you pick them or
mix them in.
Every earlier set stays available, filed as the "caveman pack". The example
`ideal_faces` prints its numbers and measures every cast member. To make another person, start from any scanned face:

```rust
let start = ScanFaces::builtin().random(seed, 0.0, 0.8);
let face = ideal_face(&start, &IDEAL_WOMAN);          // numbers for Person::with_scan_face
```

![All 82 regular people](genny-set.jpg)

![All 82 characters](genny-characters.jpg)

## As presets

`face_presets` works with these 164 people:

* `preset_words(member)` says where their looks are from, their build and what stands out, such as "European, thin, narrow face, big eyes";
* `mix_cast(base, parts, blend)` blends any number of whole faces, then takes single parts (nose, jaw, ears...) from others;
* `resize(&face, size, millimetres)` changes one of the 19 sizes in `face_ideal::SIZE_NAMES` and keeps the others.

Each takes a few milliseconds, so they keep up with a drag. A person's height and weight are `groom.tall` and `groom.build`; the body follows the face.
