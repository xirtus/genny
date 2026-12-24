# Parking Lot — `genny-v5-facial-instinct`

Honest deferrals outside this wave's scope:

- **Separate teeth & tongue geometry:** `GEO-body_female_realistic` has no separate tooth arch or tongue mesh; `TONGUE_*` channels currently drive a subtle oral-floor displacement (`GAP_AUDITOR` noted no separate sub-mesh). Next wave can extract/synthesize upper/lower dental arches and articulated tongue attached to `jaw_hinge`.
- **Reusable zero-alloc `apply_into(&mut PosedFace)` buffer API (`GAP-07`):** Current `FacialMuscleRig::apply()` hits `min ~0.13 ms / p50 ~0.30 ms` in `--release` while allocating per-frame vectors and cloning `eye_indices`; switching to a caller-owned `PosedFace` scratch buffer removes the occasional allocator `p99` spike.
- **Hair strand cards & eyelashes / brows:** Scalp, brow, and lash geometry are deferred to `xirtus/hair` integration.
- **GPU WGSL compute skinning + triplanar MatSynth PBR shader:** Currently rendered via CPU z-buffer proof sheets (`genny_v5_expressions`). Target: `wgpu` compute LBS + dynamic wrinkle-strain normal blend + live sweat/flush uniforms.
- **`GAP-08`, `GAP-12`, `GAP-13` (P2 polish):** Checked `try_apply_positions`/`try_apply_uvs` in `fast_subd.rs`, direct `subdivide_catmull_clark` apples-to-apples bench comparison in `fast_subd_living_s3.rs`, and shared `measure_mouth_seam_y` helper in `cage.rs` (currently mirrored in `face_muscles.rs`).
- **`--arkit-csv` live fine-tuning in CLI:** `genny-v5 train-face-pack --arkit-csv` currently validates paths/files and parses CSV frames cleanly; wiring parsed CSV frames directly into supervised fine-tuning epochs (`train_from_samples`) is queued for the next CLI pass.
- **Pre-existing `foreplay-motion/src/duo.rs:14` doctest:** Fails on untouched `main` (`hug.seconds() < 4.0`); unrelated to this wave.
- **Pre-existing `crates/genny-v5/examples/genny_v5_fit.rs` naming:** Retains benchmark archetype/filename tokens from prior waves (out of scope for this wave; all new wave code is strictly cleanroom-named).
