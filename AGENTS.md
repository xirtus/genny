# Genny Multi-Agent Operating Rules (`AGENTS.md`)

- **License & Cleanroom Boundary:** `crates/genny-v5`, `crates/genny-pelvis`, and `crates/genny-tissue` are `GPL-3.0-only` with `#![forbid(unsafe_code)]`. Never add `GPL-3.0-only` deps to `MPL-2.0` `foreplay-*` crates, and never commit proprietary `.blend`/mesh/texture/trademark assets into git.
- **Single Source of Truth for `foreplay-*`:** Author `foreplay-motion`, `foreplay-people`, `foreplay-physiology`, `foreplay-skin`, and `foreplay-anatomy` in `xirtus/Foreplay` first; sync into `genny` rather than diverging vendored copies.
- **GitHub Push Email (`GH007`):** Always commit with `8495145+xirtus@users.noreply.github.com` (never a private email).
- **Worktree & Build Cache Hygiene:** Run `cargo` in worktrees with ephemeral `CARGO_TARGET_DIR=/tmp/genny-<task>`, remove clean/pushed worktrees (`git worktree remove` + `git worktree prune`), and delete `/tmp/genny-*` caches immediately after merge.
- **Visual & Extreme-Pose Gate:** Never sign off on geometry or rigging from rest-pose unit tests alone. Require multi-angle (`front`, `3/4`, `inferior`, `lateral`) + extreme-pose (`DeepSquat`, `WideAbduction`) visual inspection and `genny_v5 qa-pelvis --fidelity --strict` (`0` inv tris, `0` self-ix).
- **Dead Ends (`GRAVEYARD`):** Do not retry detached MHR groin patching, sparse RBFs, single-valued polar SDFs, coarse Red-Green pelvic patches, or `.fold(fallback, f32::min/max)` silent height clamps.
