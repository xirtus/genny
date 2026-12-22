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
