# Google GNM in Foreplay

[GNM](https://github.com/google/GNM) is Google's Apache-2.0 model of human shape, learned from 3D scans. We use it
in two ways.

1. **Shapes on our own people** (`foreplay-people`, no download, about 7 MB): random real faces, any face given as
   170 numbers, and 21 expressions. See [Scanned faces](README.md#how-it-works) and
   [the data notes](../../crates/foreplay-people/data/README.md).
   ![The named people with scanned faces](scan-faces.jpg)
   ![Today's smile and the scanned smile](scan-smile.jpg)
   ![Scanned open smiles before and after the lip seam opened cleanly](scan-open-smiles.jpg)
   ![The average woman's and man's face at four body mass indexes](scan-weight.jpg)
2. **The full model** (`foreplay-gnm`): reads Google's `gnm_head.npz` and `gnm_body.npz` as published and evaluates
   identity, expression and pose in Rust. The files are not in this repo (download them from
   `huggingface.co/google`). `tests/reference.rs` checks the result against Google's own NumPy code on small
   made-up models (`scripts/people/gnm_reference_fixture.py` writes them).

For face motion from video through GNM, see [GNM face capture](../persona/gnm-face-capture.md).

Google states these limits: the head model used two gender and four broad ethnicity labels, and the scans do not
cover the whole world evenly. Our random faces mix the groups.

GNM Body is not carried onto our bodies. Side by side its shapes are no better than the MHR ones we already ship
(also learned from scans), and this first release has no pose correctives. We use it only for how body mass changes
the face. GNM has no age labels.
