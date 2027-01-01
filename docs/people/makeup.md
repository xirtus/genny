# Makeup

Twenty styles that lie on the skin as layers of pigment, and a person's own reasons for wearing one.

![Photographs: nine people, one of them bare, everyday and in red](makeup.jpg)

```rust
use foreplay_persona::makeup::Style;

face.makeup = Style::named("Classic red").unwrap().on(face.melanin); // blush and nude shades go by the skin
face.makeup.worn = 0.5;      // by lunch: middle of the lips gone, oil through the powder
face.makeup.on_lips = 0.0;   // everything but the lipstick
```

Every layer is worked out from the place on the mean face, so it follows any head and any expression and stays sharp in a
close-up: base, concealer, contour, bronzer and highlighter; blush; shadow on the lid, in the crease, at the corner and
below; liner with a wing; lip liner, lipstick and gloss. Mascara thickens and lengthens the real lash hairs, false lashes
add more, and a pencil fills or redraws the brows. On old skin the base gathers in the fine lines.

| | Styles |
|---|---|
| By day | Barely there, Everyday, Office, Dewy, Sun kissed, Same as always |
| Going out | Classic red, Soft glam, Smoky, Kohl, Sixties, Disco, Glitter, Bride |
| A look of one's own | Pin-up, Goth, Grunge |
| Men | Tidied, Rock kohl, Stage |

Try them in the [face tool](persona-tool.md) under make-up, or in one picture:

```
cargo run --release -p foreplay-persona --example persona_face_portrait -- OUT.ppm --pssp FILE --cast Selene --makeup "Smoky" --worn 0.3
```

## Who wears what: Eris

```rust
if let Some(m) = world.made_up(id, man) {           // foreplay_eris::living::makeup
    let mut on = Style::named(m.style).unwrap().on(face.melanin);
    (on.strength, on.worn) = (m.strength, m.worn);
    face.makeup = on;
    println!("{}: {}", m.style, world.made_up_for(&m)); // "Smoky: is out with Vera Kerr"
}
```

It follows from age, work, money, temper, tiredness, the season and what somebody is getting ready for, plus a habit and a
taste that are theirs for good. Goths are goth at work too; cooks and mill hands wear little on shift; a date is prepared
for an hour ahead; tears spoil it; it is off after a wash and in bed. It only looks: nothing in the world is decided by it,
nothing is stored, and nobody under 18 gets any. The world does not know who is a man, so the game says.

How many wear it follows surveys of real people:

* Never: 16% of American women under 30, 22% to 44, 36% to 64, 26% above ([YouGov 2023](https://yougov.com/en-us/articles/48130-american-women-wear-makeup-poll)).
* An evening out 84%, a date 73%, fewer at work and few at home ([YouGov UK](https://yougov.com/en-gb/articles/22637-one-six-women-wear-makeup-gym)). We read these as shares of those who wear any.
* Men: 0.8% ever wear any (`MEN`). The rule of this project is 1 in 100 at most; a
  [British survey](https://yougov.com/en-gb/articles/22494-one-twenty-british-men-now-wear-makeup) says 1 in 20.

Which style goes with which reason is our own judgement, not a survey's. `tests/makeup.rs` holds the shares over 1,800 people
and the men over 6,000. A week of a town: `cargo run --release -p foreplay-eris --example makeup -- 7 5`.

## In a game

`City::seen` brings it along: `seen.made_up` holds what somebody has on as a woman and as a man, and the game picks by the
body it shows. Then either

* give that person `FaceParams::makeup`, and `finished::Finished` paints skin, lashes and brows; or
* where many share one body, lay `Finished::layer(…)` over the bare face: only the skin that the makeup colours, and the
  lashes. The island does this, twenty looks for five women and five men:

![Five islanders: everyday, smoky, classic red, sixties and goth](makeup-island.jpg)

```
ONLY=none cargo run --release -p foreplay-tessera-scatter --example isla -- --view faces --size 700x700 --samples 2
```

Hair in a game needs its own light. `finished::HAIR_WGSL` has it: hair in the shade still gets some, in its own colour. Drawn
as an ordinary surface it goes black there and mirrors the grey sky. The showcase and the island both use it. `finished::SKIN_WGSL`
is the same for skin: light goes a little way through it, so the edge of a shadow is soft and reddish. The island uses it; the
showcase has living skin of its own.

Lashes are single hairs, 125 above and 62 below each eye, no two alike, longest past the middle of the lid. Mascara joins
neighbours toward their tips, two to five at a time.

## Not yet

* `persona_face.wgsl`, the shader copy of the face, has no makeup. Game people get it in their skin colours, at the
  detail of their mesh, without gloss or glitter.
* The showcase's walkers and drivers do not live in Eris's world, so they stay bare.
