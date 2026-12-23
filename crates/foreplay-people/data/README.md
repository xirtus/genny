# MHR people basis (`mhr_people.fpb`)

Cooked from Meta's [Momentum Human Rig](https://github.com/facebookresearch/MHR) v1 release assets
(`mhr-assets-v1-common.zip` → `rig.npz`, `mhr-assets-v1-lod1.zip` → `lod1.npz`).
Copyright Meta Platforms, Inc. and affiliates, Apache License 2.0 ([LICENSE-MHR.txt](LICENSE-MHR.txt)).

Foreplay's changes: metres, mean body plus the first 20 body identity components (int16, per-component
scale), a linear joint regressor (each joint follows the skin-weighted centroid of its vertices), head
identity components 20–39 and the 72 expression shapes as sparse int16 blocks, 8 skin weights as u8.
No MHR code is run; the cook reads plain arrays only.

| Input | SHA-256 |
| --- | --- |
| `mhr-assets-v1-common.zip` | `e8fa874ccdaa12a87ee830d5aac84581c68bde6dceb919836d75c39671c05724` |
| `mhr-assets-v1-lod1.zip` | `2ce8cb91de90873ec80813a0c587344738496819ba3f09fefbc5393c40dc6e2e` |
| Cooked `mhr_people.fpb` | `8ab5a970f52972772cbbad014dafa251df8054c03752ea1234fac8f8663eb2b7` |

```sh
python3 -I scripts/people/cook_mhr_people.py rig.npz lod1.npz crates/foreplay-people/data/mhr_people.fpb
```

# CC0 sculpted heads (`cc0_heads.bin`)

Offsets that move the MHR mean head onto the realistic female and male heads of Blender Studio's
[Human Base Meshes](https://www.blender.org/download/demo-files/) bundle v1.4.1 (CC0 1.0, realistic
bodies sculpted by Dan Ulrich; licence read from each asset's metadata in the .blend). Only the head's
shape is taken: each sculpt is first matched to the MHR head by move, turn and uniform scale, then the
MHR mesh (its own topology) is wrapped onto it with a stiff-to-soft non-rigid fit (mean error 0.2 mm).
Format `FPHD0001`: u32 count, u32 vertex indices, then female and male f32 xyz offsets (metres).

| Input | SHA-256 |
| --- | --- |
| `human-base-meshes-bundle-v1.4.1.zip` | `811f43accbb31a88266d932f8f5563b2d13586fca0ba2693aad1f5fe582b3515` |
| Fitted `cc0_heads.bin` | `1fbf43075d07c97a87d632d6fb9fab3c28c7e1439ece245b3fe8b7241f31c514` |

```sh
blender -b human_base_meshes_bundle.blend --python scripts/people/export_blender_base_meshes.py -- OUT
python3 -I scripts/people/fit_cc0_heads.py lod1.npz rig.npz OUT crates/foreplay-people/data/cc0_heads.bin
```

# Sculpted bodies (`body_form.fpbf`)

What Blender Studio's realistic woman and man (the same CC0 bundle as the heads above) have that the scan average
lacks: chest, collarbones, waist, back and seat. Our mesh is laid onto each sculpt in the sculpt's own stance and the
difference is kept in our rest pose. Head, hands and feet stay ours, and the groin is smooth.

| Output | SHA-256 |
| --- | --- |
| Cooked `body_form.fpbf` | `a589698b393ebc12f4a6040c432d8a53a25c8434437e9205bdb426fa8dfec627` |

The steps are at the top of `scripts/people/cook_body_form.py`. Stance used, woman then man:
`66,5.2,8,19,6` and `64.5,8.8,8.6,12,1`.

# Athletic man (`athletic_man.fpbody`, `athletic_man.fpwrap`)

`BodyPreset::athletic_man()`: our procedural body fitted and wrapped (`body_fit::fit`, `body_wrap::wrap_person` with our
own head, hands and feet) onto the realistic male of the same CC0 bundle, 2.3 mm away on average. On top of that,
in the same offsets: muscle relief from our own anatomy (stronger on chest and stomach), an even forearm taper, rounder
buttocks and a calf that runs smoothly into the ankle. The groin is smooth.

| Output | SHA-256 |
| --- | --- |
| `athletic_man.fpbody` | `a20c2e324e8d796c6724373e49c1b470be3f8729c95fdc7216ea0367fdc20061` |
| `athletic_man.fpwrap` | `0417b83537ef3adae8c9a3335105985864610bea7a7821ea2c7664502ca49ed4` |

# Muscle and weight (`body_build.fpbb`)

How adult bodies change with muscle and weight, from MakeHuman's macro shapes (CC0 1.0, as shipped in MPFB2 and in
the `anny` 0.6.2 wheel on PyPI), turned into offsets on our mesh. Only the young-adult shapes are read.

| Output | SHA-256 |
| --- | --- |
| Cooked `body_build.fpbb` | `ed5f94a4604b8816e4e3c759e5b92a4eb944c8f5e442d919b0a2f67758afb6b7` |

The steps are at the top of `scripts/people/cook_body_build.py`.

# Body measurements (`src/measured.rs`)

Slider amounts of our own, fitted so that average bodies meet the averages of the 2012 US Army survey ANSUR II
(public domain). No record of the survey is included.

# Scanned faces (`gnm_face.fpgf`)

Cooked from Google's [GNM Head v4](https://github.com/google/GNM) (weights:
[huggingface.co/google/gnm-head-v4](https://huggingface.co/google/gnm-head-v4)), Copyright Google LLC, Apache
License 2.0 ([LICENSE-GNM.txt](LICENSE-GNM.txt)), a head model Google learned from 3D scans.

Foreplay's changes: GNM is fitted to the MHR mean head (0.24 mm rms over the face) and its first 170 identity
shapes are read off at the MHR head vertices, smoothed where the two meshes have no matching point (eyeball
cover, ear folds) and faded out down the neck. The averages of its sampler's 20 expressions are carried over the
same way, plus a closed-lip version of "happy". How body mass changes the face is read
off GNM Body, whose first two shapes are mostly mass and sex (GNM has no weight labels; the BMI is ours, from the
volume of its skin). GNM's teeth, eyes, tongue, skeleton and pose shapes are left out.
Format `FPGF0002`: u32 vertex, identity, average-face and expression counts, u32 vertex indices, f32 `origin`
(the mean head's own coefficients), f32 average faces (female then male; Middle Eastern, Asian, white, black, as
GNM labels them), f32 spread, f32 change per BMI point, f32 average BMI, then f32 scales and int16 shapes (metres) for identity and expressions.

| Input | SHA-256 |
| --- | --- |
| `gnm_head.npz` | `89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44` |
| `gnm_body.npz` | `262c7a3ff1a3b28926b3b251324a58c465eace7a8d1950c9da28f41db3556353` |
| `identity_decoder_model.npz` | `8fea40438bcf168a4e921964900576f45b480fad5bb7bd73601aab6f7b2ea309` |
| `expression_decoder_model.npz` | `c49f8c409bb179ead7765aaea1606eaf3b7d2220064f8bdfe3db4a1b833eec4a` |
| Cooked `gnm_face.fpgf` | `d60e32275e61a001da13aed3790671c068884c3541328fd2f83b899129013888` |

```sh
python3 -I scripts/people/cook_gnm_face.py gnm_head.npz gnm_body.npz GNM/gnm/shape/data \
    crates/foreplay-people/data/mhr_people.fpb crates/foreplay-people/data/gnm_face.fpgf
```

# What is under the skin (`inner_body.fpan`)

Bones, muscles, ligaments, vessels, nerves and organs of one adult man, 897 named parts, cooked from
[BodyParts3D](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/desc.html) release 3.
**BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International**
([LICENSE-BODYPARTS3D.txt](LICENSE-BODYPARTS3D.txt), which also lists our changes). A game or film that shows the
parts has to show that credit. The limb vessels in `src/vessels.rs` are our own and need none.

This is the light version (`--detail 0.15`). Close-ups use the full one (`--detail 1.0`, 28 MB), which is not in the repository.

| Output | SHA-256 |
| --- | --- |
| Cooked `inner_body.fpan` | `9fb2ef9b38c5dae75805c2ed7d6a66404cdcbe4244740d5a934489b840ef81dc` |

```sh
python3 -I scripts/anatomy/cook_bodyparts3d.py PARTS_DIR crates/foreplay-people/data/inner_body.fpan --detail 0.15
```
