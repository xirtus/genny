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
