# Houdini Apprentice Otto / Otis: clean-room dissection

**Status:** public-documentation research only. No Houdini installation was found or launched, no `.hip`/`.hipnc` file or SideFX geometry was inspected, and no reference renders were produced. This document is original prose; it contains no SideFX code, HDA contents, ML weights, geometry, textures, or captured media.

**Research date:** 2026-12-21 (America/Chicago). **Documentation baseline:** SideFX's live Houdini 22.0 manuals, with the Houdini 21 release notes where they establish what changed. Page titles and release notes identify H22 and H21 respectively. Node IDs and ranges can change between builds.

**Evidence labels used below**

- **[D] documented fact** — directly stated on a cited SideFX documentation page.
- **[I] inference** — a clean-room interpretation or proposed implementation consequence, not a SideFX claim.
- **[U] unknown** — not established by the public pages inspected; do not fill with a guessed value.
- **[P] protocol choice** — a definition belonging to Foreplay's capture protocol, not to Houdini.

## 1. Sources and local check

All links below were fetched on 2026-12-21; the `.md` equivalents of the node pages were also fetched for text inspection. The page header reports `Houdini 22.0` for the live manual, except S25/S26 which are explicitly Houdini 21 material. The manual does **not** print numeric UI defaults for most parameters; its prose gives a few starting values and one stiffness default, called out below.

| ID | SideFX source | Used for |
|---|---|---|
| S1 | [Introduction to muscles and tissues](https://www.sidefx.com/docs/houdini/muscles/overview.html) | five workflow stages, unified pass, layers, attachment meanings |
| S2 | [Otis vs. Vellum](https://www.sidefx.com/docs/houdini/muscles/differences.html) | non-equivalence to legacy Vellum, ports, migration warnings |
| S3 | [Muscle setup](https://www.sidefx.com/docs/houdini/muscles/musclesetup.html) | geometry requirements, ordering, iterative tuning |
| S4 | [Fascia and tissue setup](https://www.sidefx.com/docs/houdini/muscles/fasciatissuesetup.html) | fascia/core vs tissue/shell, layer properties |
| S5 | [Otis configure and simulation workflow](https://www.sidefx.com/docs/houdini/muscles/otissimulation.html) | configure → solver flow, substeps/iterations starting point |
| S6 | [Skin post-processing](https://www.sidefx.com/docs/houdini/muscles/skinpostprocessing.html) | render-skin contract and optional finishing |
| S7 | [Preparing geometry for muscles](https://www.sidefx.com/docs/houdini/muscles/geopreparation.html) | scale, manifoldness, IDs, T-pose, `tissue` group |
| S8 | [Test Geometry: Otto](https://www.sidefx.com/docs/houdini/nodes/sop/testgeometry_otto.html) | built-in outputs, `axialramp`, versions, animation |
| S9 | [Test Geometry: Otto Muscle Transfer](https://www.sidefx.com/docs/houdini/muscles/muscle_muscletransfer.html) | transfer recipe and its optional rig/animation work |
| S10 | [Test Geometry: Otto Muscle and Tissue Simulation](https://www.sidefx.com/docs/houdini/muscles/muscle_ottomuscletissuesim.html) | asserted Otis network order, recipe-specific details |
| S11 | [Otis Muscle and Tissue Simulation](https://www.sidefx.com/docs/houdini/muscles/muscle_otismuscletissuesim.html) | generic-recipe counterpart and switch semantics |
| S12 | [Otis Muscle and Tissue Configure](https://www.sidefx.com/docs/houdini/nodes/sop/otisconfiguremuscleandtissue.html) | constraint toggles, modes, T-pose and cleanup |
| S13 | [Otis Solver](https://www.sidefx.com/docs/houdini/nodes/sop/otissolver.html) | substeps/iterations, collisions, targets, solver limits |
| S14 | [Muscle Constraint Properties Otis](https://www.sidefx.com/docs/houdini/nodes/sop/muscleconstraintpropertiesotis.html) | Muscle Ends, Glue, Muscle-to-Tissue, removed Vellum options |
| S15 | [Muscle Properties Otis](https://www.sidefx.com/docs/houdini/nodes/sop/musclepropertiesotis.html) | stiffness/damping/Fiber Strength/Fiber Scale Range/tendons |
| S16 | [Tissue Properties Otis](https://www.sidefx.com/docs/houdini/nodes/sop/tissuepropertiesotis.html) | core/shell, attachments, sliding, rest scale |
| S17 | [Tissue Solidify Otis](https://www.sidefx.com/docs/houdini/nodes/sop/tissuesolidifyotis.html) | shrink-wrap/core/shell generation and H22 method change |
| S18 | [Skin Deform](https://www.sidefx.com/docs/houdini/nodes/sop/skindeform.html) | mask, skin sliding and muscle blur controls |
| S19 | [Muscle Solidify](https://www.sidefx.com/docs/houdini/nodes/sop/musclesolidify.html) | tetrahedralization and T-pose generation |
| S20 | [Muscle Auto Tension Lines](https://www.sidefx.com/docs/houdini/nodes/sop/muscleautotensionlines.html) | longest-end-to-end line generation |
| S21 | [Muscle Tension Lines Activate](https://www.sidefx.com/docs/houdini/nodes/sop/muscletensionlinesactivate.html) | length-ratio activation and falloff |
| S22 | [Muscle Flex](https://www.sidefx.com/docs/houdini/nodes/sop/muscleflex.html) | `muscletension`, blend, name matching |
| S23 | [Fiber Groom](https://www.sidefx.com/docs/houdini/nodes/sop/fibergroom.html) | `materialW` and axial-ramp initialization |
| S24 | [Muscle ID](https://www.sidefx.com/docs/houdini/nodes/sop/muscleid.html) | `muscle_id` creation/symmetry |
| S25 | [Houdini 21 What's New — Muscles & Character Effects](https://www.sidefx.com/docs/houdini/news/21/muscles.html) | Otis introduction and original feature set |
| S26 | [Houdini 21.0 — Introduction to muscles and tissues](https://www.sidefx.com/docs/houdini21.0/muscles/overview.html) | H21 layer names and five stages |
| S27 | [Houdini Apprentice](https://www.sidefx.com/get/try-houdini/) | Apprentice licensing/format/watermark facts |
| S28 | [Apprentice FAQs](https://www.sidefx.com/faq/apprentice/) | Apprentice restrictions |

Local check (read-only, no launch/install): `/Applications/*Houdini*`, `/Applications/*SideFX*`, `/Applications/*Otto*`, and a depth-2 search of `/Applications` and `$HOME/Applications` returned no match; `command -v houdini hython hbatch` returned nothing. Thus there was **no app/binary inspection**, and REA was not used. S1/S4/S10/S17 etc. are the evidence for the mechanics below.

## 2. Clean-room and licensing boundary

**What is true of Apprentice (D).** SideFX describes Apprentice as free for personal, non-commercial projects; its comparison table lists "Commercial use: NO", a 1920×1080 render limit, render watermark (except `.picnc`), no third-party renderers, no Houdini Engine, and the `.hipnc` scene format [S27]. The FAQ also says Apprentice cannot be used in the same pipeline as commercial Houdini and that its digital assets cannot be used with Houdini Engine [S28]. Those are restrictions on using the tool and its output, not a licence to copy internal implementation.

**Rules for this repository (project policy).**

1. Public docs may be read and paraphrased. Do not copy SideFX manual prose wholesale or import screenshots, tutorials, HDA definitions, Otto textures/geometry, APEX rigs, ML weights, or bundled assets.
2. Keep `.hip`, `.hipnc`, `.hiplc`, `.bgeo*`, caches, texture exports, USD/Alembic exports, and rendered captures **out of the repo**. If a user runs Apprentice for private study, use a private directory outside the workspace and never make those files build inputs.
3. Do not parse or automate `.hipnc`/HDA contents. No Houdini Python, `hython`, batch imports, or headless import scripts are part of this work.
4. The only durable deliverables are the original Markdown and dependency-free Python in this change. Any later Rust solver is an original implementation of the behavioural contract, not a port of SideFX code. Numerical constants must be authored/tuned from Foreplay's own captures and measurements, with the provenance recorded.
5. Apprentice reference images are private evaluation evidence only. They must not be linked from product UI, sold, submitted as Foreplay assets, or treated as licenced training data.

## 3. What Otis is, and what changed

**Otis is a single-pass, layered, tet-based muscle/tissue system** introduced in Houdini 21 [S25][S26]. Its solver is GPU/OpenCL-oriented and described by SideFX as built on Vertex Block Descent (VBD) architecture, with "FEM quality" and a "specialized solver for tetrahedral soft body constraints" [S1][S13]. It does **not** share the legacy Vellum pass structure or parameter ranges: SideFX says migration is not automatic, results differ even with the same geometry/animation/defaults, and Vellum damping/stiffness values do not transfer [S2].

The layers are [S1]:

- **muscles + bones** — collision/animation foundation; core overlaps this space.
- **tissue core** — shrink-wrapped tetrahedral volume around muscles and bones; soft anchors transmit load; touches both bones and muscles.
- **tissue shell (fat)** — tetrahedral volume between core and outer skin; provides secondary motion/sliding/jiggle. Called "tissue solid layer" on some pages; treat "shell" and "solid fat layer" as the same concept.

There are two optional tissue constructions [S1][S4][S17]:

- **Fascia:** core only. Faster, tight/minimal motion, intended for development/troubleshooting. It is nevertheless part of the unified muscle+tissue pass, not a separate muscle-only pass.
- **Tissue:** core + shell. **Fused Shell and Core** shares boundary points; **Separated Shell and Core (Sliding)** makes distinct meshes so shell-to-core sliding constraints can act. In fascia mode shell-layer settings are ignored.

**Official five workflow stages (D):** (1) prepare geometry (muscles, rest/animated bones, render skin); (2) set up muscle simulation settings; (3) choose fascia or tissue; (4) simulate muscle and tissue together; (5) post-process skin to deform it and add sliding [S1][S26]. The task's more concrete five-bucket pipeline is a useful operational expansion of that workflow:

| Task pipeline stage | Concrete Otis content (D unless marked I) |
|---|---|
| 1. Bones | rest/T-pose and animated triangulated bone surfaces, IDs, optional rest/animated skeletons |
| 2. Muscles | `muscle_id` → Muscle Solidify tetrahedra + fibers → physical/constraint properties → tension lines → activation → `muscletension`; no manual per-muscle line drawing required in the new workflow [S3] |
| 3. Tissue Core / fascia | Tissue Solidify shrink-wrapped inner surface + core tets; core physical properties; fascia ends here |
| 4. Tissue Shell / fat | outer-to-inner tetrahedral shell, fused or separated; shell properties and optional shell-to-core sliding |
| 5. Skin post-processing | skin mask, Skin Deform from simulated tissue outer surface, optional Skin Sliding, wrinkles, Delta Mush, sculpt fixes |

**Version caveats (D).** Otis, the Otto SOP, Otis solver/configure/properties/solidify nodes, and fixed-tendon features are marked "Since 21.0" [S8][S13][S25]. In H22, Tissue Solidify's `Method` has three choices: `Fused Shell and Core`, `Separated Shell and Core (Sliding)`, and `Fascia`. H21 had a fourth `Core Only` option; H22's page says it was never a supported Otis workflow and was removed, with a load warning/default `0` for old files [S17]. Otto has a `Version` parameter; use `v1` only for compatibility with files made before Houdini 22 [S8]. Record the exact installed build and Otto version before any capture.

## 4. Node-by-node mechanics

### 4.1 Inputs and bone contract

- Source assets for the recipe are *muscle surfaces, animated bone surfaces, triangulated T-pose bones, rest joints, animated joints, and rest skin* [S10]. The generic recipe similarly exposes muscle surfaces, rest bones, animated bones, rest skin, and animated skin [S11].
- Muscle and bone inputs must be polygon geometry, not packed primitives; models are in **meters (1 Houdini unit = 1 m)**. Muscles are manifold, non-intersecting surfaces. Bone surfaces are triangulated; rest and animated bones must have the same topology. Small holes/crevices should be removed [S3][S7].
- T-pose is the reference for every attachment relation. A point attribute named `tpose` holds rest positions [S7]. Muscle Solidify automatically stores a `tpose` attribute for muscles [S7][S19]; bone T-pose is set independently (Set T-Pose / a T-pose attribute) [S3][S7]. `Muscle Solidify`'s Initialization Frame defaults to `$FSTART` and its T-Pose Attribute defaults to `tpose` [S19].
- Both `muscle_id` and an ID on bones are recommended/used by the recipes. The name is not mandated for bones; e.g. the Otis recipes reuse `muscle_id`. IDs support per-muscle overrides, masks, glue selection and symmetry; IDs commonly carry `L_`, `R_`, `C_` side/interior prefixes [S7][S24].
- The recipe's optional Transfer branch retargets bones/animation to another biped using Muscle Transfer, APEX rebuild, Biped Setup/Retarget and a T-pose blend. It requires source/target proxy skins with matching topology. This is optional for understanding Otto itself [S9].
- `Otis Configure` creates all constraints from the incoming attributes and outputs **simulation geometry** and **constraint geometry**. Both go to the two inputs of Otis Solver. Migration docs explicitly say: muscles → input 1, animated triangulated bones → input 2, tissue → input 3 of Configure; its two outputs → both solver inputs [S2][S12].
- Otis Solver has only two inputs (geometry, constraints), supports only a small constraint subset (Tetrahedral Stretch, Pin, Stitch), and currently **any collision geometry must be pinned simulation geometry** [S13]. Custom external colliders are not a drop-in part of this contract.

### 4.2 Muscles

1. **Identify surfaces.** `Muscle ID` creates/assigns `muscle_id` per connected primitive cluster, can initialize from `path` or an input attribute, supports renaming/symmetry [S3][S24]. A unique ID per muscle is required before tetrahedralizing/targeting properties [S3].
2. **Tetrahedralize surfaces.** `Muscle Solidify` converts each surface piece to tetrahedra, freezes it at the T-pose reference, and writes `tpose`; it can remesh surfaces internally or accept an external Remesh. It exports `maxthickness` (primitive, outer tet layer thickness), `musclethickness` (point, whole-muscle thickness), and warns about tiny/inverted tets in group `tiny_tets` [S19]. It can interpolate surface attributes to the interior; for Otis workflows docs recommend leaving this on [S19].
3. **Set fiber direction.** `Fiber Groom` stores the local fiber direction in point vector `materialW`; if absent it initializes from the muscle's longest axis/axial ramp, after which the user can groom `muscle_id` regions. `axialramp` supplied by Otto improves tendon/end/fiber initialization [S8][S23]. The recipe uses Otto's `axialramp` and a per-muscle override because simpler direction gave better results [S10]. That override is recipe-specific data, not a general rule.
4. **Assign muscle properties.** `Muscle Properties Otis` writes, among others, `solidshapestiffness`, `solidvolumestiffness`, `soliddampingratio`, `solidmassdensity`, `fiberstiffness`, `minfiberscale`, `maxfiberscale`, `tendonmask`, `tendonstiffness` [S15]. Property tabs are processed left-to-right; **Absolute overrides**, while **Relative multiplies** the default or an earlier Absolute value. Disabled checkbox parameters do not apply [S15][S14].
5. **Assign muscle constraints.** `Muscle Constraint Properties Otis` builds masks/attributes for Muscle Ends, Muscle Glue, and Muscle-to-Tissue, plus bone rest settings. Details are in §5.1 [S14].
6. **Create and activate tension lines.** `Muscle Auto Tension Lines` creates one line per `muscle_id` (or grouping attribute) using the longest pair of candidate end points, where candidates exceed `End Mask Threshold` in the specified end mask. The default mask is `muscleendmask`; the Otto recipe substitutes `tensionendmask` [S20][S10]. `Muscle Tension Lines Activate` maps line length ratio into `muscletension` via Active Length Min/Max and optional falloff/ramp/mirroring [S21]. `Muscle Flex` writes the final `muscletension`, can match lines to muscles by name, and its `Blend` fades activation so the solve can start relaxed [S22]. Otto uses a custom `tension_id` to merge rectus-abdominis and oblique pieces into shared lines; this is necessary there because no single bone drives the pieces separately [S10].
7. **Tune in an iterative loop.** Docs recommend: start with Substeps 40 at 24 fps and Iterations 10; observe attachments/tension and muscle activation; adjust constraints, tension/activation, stiffness and damping; repeat on several animations [S3][S5].

**No simple "flex = force".** Docs describe `muscletension` as a multiplier of the fiber effect and `fiberstiffness` as the per-point strength that produces the fiber-scale force. `minfiberscale`/`maxfiberscale` bound the contraction goal; the Fiber Scale Range description says the first value is the target at maximum contraction and the second at full relaxation (e.g. 0.3/0.75 means target 30%/75% of input length), and warns this is inverted relative to the Vellum control [S15][S22]. These are behavioural descriptions, not a disclosed equation.

### 4.3 Tissue Core and Shell

`Tissue Solidify Otis` is the layer generator [S17]:

1. **Exterior remesh** (optional but recommended for shell modes): `Iterations`, `Min Size`, `Max Size`, `Relative Density`, `Gradation`, boundary smoothing. Outside surface should keep enough resolution for muscle attachments; tissue modes use higher resolution than fascia.
2. **Inner surface**: shrink-wrap the exterior onto the supplied interior muscles/bones. Controls include pre-blur (mask required), `Blur Iterations`, `Shrink Wrap Iterations`, `Slope Angle Limit`, `Smoothing`, `Final Detangle`. The docs warn that shrink-wrap creeping too closely into every muscle gap causes problems, especially for sliding tissue. Their wording about which direction of `Slope Angle Limit` gives a tighter wrap is not consistent between the workflow and node pages, so tune it visually and record the value rather than inferring a polarity. Higher shrink-wrap iterations help thick-fat characters.
3. **Thick shell surface**: build a closed surface between exterior and inner surfaces; `Minimum Thickness` pushes the exterior outward where the shell would be too thin; `Shell Tet Squash Ratio` controls shell tet aspect ratio.
4. **Tetrahedralize**:
   - `Fascia`: only inner volume is tet-meshed; the core surface is reversed inward for collision. No shell.
   - `Fused Shell and Core`: inner and outer-to-inner volumes are tet-meshed; shared core/shell boundary points exist. Shell's exterior triangulated surface is retained for collision.
   - `Separated Shell and Core (Sliding)`: separate shell and core meshes so `Shell to Core` sliding constraints can act.
5. **Set tissue properties.** `Tissue Properties Otis` controls core and shell solids, tissue→muscle, tissue→bone, and (for separated layers only) shell→core sliding plus shell/core rest scales. Fused-layer boundary points take **core-layer** properties [S16].

The layer thickness is geometry-driven from the gap between skin and muscles/bones [S1]. If that gap is very thin, shrink rest muscles with Muscle Adjust Volume before solidifying (docs tip) [S1]. In fascia mode, Shell Layer and Shell-to-Core tabs have no effect [S4][S16]. Rest-scale changes require a staged workflow: start `Rest Blend` at 0, fade to 1 over a few frames, and enable `Rest Shape` on the solver; otherwise constraints can snap or collision can fail [S4].

### 4.4 Configure → solve

`Otis Configure Muscle and Tissue` is the junction [S12]. It generates constraints from upstream attributes, combines muscle/tissue/bone geometry, and exposes all the attachment toggles and modes. Its outputs are geometry and constraint geometry; solver consumes both. `Reference Frame` is the pose at which constraints are computed once. `Rest Blend` fades rest-state effects such as `muscletension` during startup. `Deform to Bones on Reference Frame` aligns incoming simulation geometry to the bones at the reference frame; the bones should be in T-pose there.

- `Simulate` enables muscles. To run separate muscle/tissue passes, docs suggest a first Configure with only muscles+bones and a second with tissue where `Simulate` is off, making muscles passive colliders [S5].
- `Enable Muscle End Constraints`, `Muscle Ends Mode` (`Constrain to Input Animation` or `Constrain to Nearest Bone`), `Muscle End Mask Threshold`, and `Enable Muscle Glue Constraints` live here [S12]. `Constrain to Input Animation` requires muscle points to be moving with the bones; `Constrain to Nearest Bone` works with rest muscles.
- `Enable Rigid Group`, `Rigid Points Group`, and `Rigid Points Mode` bind unsimulated boundary tissue to input animation; they are intended for regions such as wrists or jawline [S1][S12].
- `Enable Tissue to Bone Constraints`, `Enable Tissue to Muscle Constraints`, and `Bone Group` can be toggled for debugging [S12]. `Enable Velocity Blending` and its acceleration/velocity ranges optionally seed solver velocity from input bone acceleration [S12].
- `Use Quality Thresholds`, `Min Quality`, `Min Volume Fraction` zero out constraints from bad tets, using FEM Validate quality and relative volume [S12]. `Use Target Shapes` can blend rest lengths to a shape attribute under an activation attribute; it requires solver `Rest Shape` [S12].

**Solver algorithm as publicly described (D):** dynamic DOP or time-independent SOP quasistatic mode; GPU/OpenCL; the configured geometry holds point/tet data and constraint geometry holds constraints [S13]. The solver reports separate `stress`, `volumestress`, and `fiberstress` primitive attributes when `Output Stress Attributes` is on [S13]. Target data can be updated each frame or substep; `Update Constraints from Target` can refresh stiffness/damping, rest shape, `fiberscale`, and velocity blend from the target constraint geometry [S13].

### 4.5 Skin post-processing

The render skin is separate from the tissue simulation mesh. `Skin Deform` takes animated render skin on input 1 and either simulated tissue (preferred for skin output) or animated muscles+bones on input 2, with optional bones on input 3 [S6][S18]. The tissue recipe wires the simulated tissue's outer surface to Skin Deform and a `skinmask` excludes head/hands/feet [S10]. Both inputs need `tpose`; reference frame is the capture start frame [S6]. The map is weighted by a mask attribute.

- **Quasistatic skin sliding** is an iterative post-process, not a dynamic skin simulation: it tries to match rest edge lengths after an initial `Tension` scaling, with optional multi-resolution relaxation and full-resolution relax/slide iterations [S18]. It runs even at rest. A mask limits where deformation acts; outside it, incoming skin animation remains.
- Optional stack in the Otto recipe: `Wrinkle Deformer` (procedural wrinkles; preview through Delta Mush), `Delta Mush` weak over all and strong only at animation/simulation seams, then a masked blend [S10]. `Shot Sculpt` can add manual frame-specific fixes [S6].
- **Absent name:** there is **no documented `Skin Sliding Falloff` parameter** in H22 Skin Deform's parameter inventory (the H21 page likewise has no such control). "falloff" occurs only in the description of `Distance Softness` in the separate **Muscle Blur** group, which is only relevant when input 2 is muscles, not tissue. Per-point strength comes from `Use Mask` + `Mask Attribute`; the sliding controls are the ones in §5.6. Treat "skin sliding falloff" as an undocumented/colloquial concept [S18].

## 5. Exact documented parameter inventory

These tables reproduce the **documented UI labels** and their parameter IDs (the HTML/Markdown anchors), not hidden UI state. "N/S" means the public H22 page inspected does not state a numeric default or range; it does **not** mean zero. Where text gives semantics (e.g. `0` or `1` behaviour) those are included. Every non-N/S fact in these tables is [D] from the node page named in the section.

### 5.1 Muscle Constraint Properties Otis — [S14]

**Assignment plumbing:** `Number of Assignments`, `Group` (`@muscle_id=...` syntax; empty = all muscles), `Property Label`, `Enable All`; each parameter has an enable checkbox. Tabs process low-to-high. `Absolute` is an override; `Relative` is a multiplier of the default or earlier value. `Muscle End Radii Use World Space Distance` chooses computed `musclelength`-relative or world-unit end masks; `Axial Ramp Correction` and `Constrain Surface Points Only` refine masks. Comp-resistance and tangent-stiffness controls from legacy Vellum are explicitly not implemented in Otis.

| Group | Documented parameter names (all [D]) | Established meaning |
|---|---|---|
| **Muscle Ends** | `Stiffness` / `Relative Stiffness`; `Damping` / `Relative Damping`; `Distance Threshold` / `Relative Distance Threshold`; `Rest Length Scale` / `Relative Rest Length Scale` | Stronger/weaker follow of bone targets; damping changes sluggishness, not attachment strength; search radius for target bones; rest distance scale. Radius controls: `Radius 1`, `Radius 2` (end mask as a distance along estimated muscle axis). Numeric defaults/ranges: **N/S**. |
| **Muscle Glue** | `Stiffness` / `Relative Stiffness`; `Damping` / `Relative Damping`; `Distance Threshold` / `Relative Distance Threshold`; `Glue Mask`; `Glue Center Distance Threshold`; `Glue Candidates`; `Radius 1`, `Radius 2` (Glue End Regions) | Glue mask must be nonzero; `Glue Center Distance Threshold` sets mask to 1 within that distance of the yz-plane; candidates restrict which IDs can glue; glue end-radius masks are measured along the muscle axis. `Glue Candidates` accepts `@muscle_id`s and primitive numbers; primitive-number candidates cannot be mirrored. Numeric defaults/ranges: **N/S**. |
| **Muscle to Tissue** | `Mask`, `Relative Mask` | Nonzero values multiply constraint stiffness; zero prevents a constraint. **N/S** numeric default. |
| **Bone Geometry** | `T-Pose` (Initialization Frame / From Attribute), `Initialization Frame`, `T-Pose Attribute`, `Bone ID Attribute` | Chooses rest bone orientations used to build constraints. **N/S** defaults. |

**Mode, not a local knob:** `Muscle Ends Mode` (`Constrain to Input Animation` / `Constrain to Nearest Bone`) and `Muscle End Mask Threshold` are documented on Otis Configure, not in the table above [S12]. Part of S14's prose still mentions the old "Muscle Solver Vellum SOP" for choosing that mode; that is a stale cross-reference, not evidence for a second Otis mode control. The legacy Vellum constraint types (old muscle-to-muscle/muscle-to-bone distance constraints, collision settings, velocity blend) were removed in Otis because the core/tissue combined solve now holds muscles together [S14].

### 5.2 Tissue Properties Otis — [S16]

**Assignment plumbing:** `Group`, `Group Type`, persistence mode (`Assign Values` / `Blend with Mask`), `Mask Attribute`, `Invert Mask`, `Mask Blend`. Every numeric property is wrapped by an `Enable` and has an `Absolute`/`Relative` `Mode` plus a `Relative ...` companion. Those wrappers are not repeated below.

| Group | Documented parameter names (all [D]) | Established meaning / scope |
|---|---|---|
| **Core Layer** | `Shape Stiffness`; `Volume Stiffness`; `Damping Ratio` + `Damping Ratio Exponent`; `Mass Density`; Optional `Fiber Stiffness` | Physical behavior of shrink-wrapped inner tets. Fiber Stiffness requires `materialW` from Tissue Solidify and is directionally anisotropic. |
| **Shell Layer** | Same five property families as Core | Fat/skin-side volume between inner and outer surfaces. Ignored in fascia mode. |
| **Tissue to Muscle** | `Stiffness`; `Damping` + `Tissue to Muscle Damping Exponent`; `Distance Threshold` | Soft attachments from the tissue inner surface (shrink-wrap of muscles) to muscle geometry. **N/S** numeric values. |
| **Tissue to Bone** | `Stiffness`; `Damping` + `Tissue to Bone Damping Exponent`; `Distance Threshold` | Attachments from core layer (surface and interior points) to bones. Docs note internal points can have negative distance, so threshold 0 selects only tissue points inside bones. **N/S** numeric values. |
| **Shell to Core** | `Sliding Rate`, `Sliding Scale Mode` (`No Scaling` / `Scale by Attribute`), `Sliding Attribute`; `Stiffness`; `Damping Ratio` + `Damping Ratio Exponent` | Only when layers are separated. Sliding Rate 1.0 = free sliding; closer to 0 = fixed; attribute values clamp to 0–1. **N/S** numeric defaults. |
| **Shrinkage** | `Shell Rest Scale`, `Core Rest Scale` (+ `Relative Tissue Rest Scale`, `Relative Core Rest Scale`) | <1 shrinks, >1 expands rest size. Use with staged Rest Blend and solver `Rest Shape` [S4]. |

Fused core/shell boundary points use **core** properties; tissue-to-bone is not just a skin-level constraint [S16]. "Bidirectional Tissue to Muscle" is documented as a consequence of the single unified pass: the attachment keeps tissue near muscles and lets muscle contraction/bulge pull tissue, while tissue also pushes back/dampens the muscle [S1]. The actual two-way coupling lives in the solver, not in a second UI toggle. The per-muscle side is modulated by `Muscle to Tissue > Mask` in §5.1; strength/damping/range are in this table. **The exact symmetric force law is [U].**

### 5.3 Otis Configure — [S12]

| Area | Documented controls |
|---|---|
| Reference | `Reference Frame`, `Rest Blend`, `Deform to Bones on Reference Frame` |
| Muscles | `Simulate`; `Enable Muscle End Constraints`, `Muscle End Mask Threshold`, `Muscle Ends Mode` (Input Animation / Nearest Bone); `Enable Muscle Glue Constraints` |
| Target shapes | `Use Target Shapes`, `Num Target Shapes`, `Activation Attribute`, `Shape Attribute` (rest-length blend; requires solver `Rest Shape`) |
| Tissue | `Fascia Collisions`; `Enable Rigid Group`, `Rigid Points Group`, `Rigid Points Mode`; `Enable Tissue to Bone Constraints`, `Bone Group`; `Enable Tissue to Muscle Constraints` |
| Velocity | `Enable Velocity Blending`, `Acceleration Min`, `Acceleration Max`, `Velocity Blend Min`, `Velocity Blend Max` |
| Quality | `Use Quality Thresholds`, `Min Quality`, `Min Volume Fraction` |
| Rest attributes | `Muscle T-Pose Attribute`, `Tissue T-Pose Attribute`, `Bone T-Pose Attribute` |
| Output hygiene | `Clean Up Attributes`, four `Keep ... Attributes` fields, `Clean Up Groups`; visualization toggles/colors (`Always Show Visualizations`, show geometry, four constraint overlays) do not affect physics |

No numeric defaults are printed for these controls in S12.

### 5.4 Otis Solver — [S13]

The manual says most defaults are reasonable and highlights only the two core controls [S5]. It gives **a starting point, not a stated default:** `Substeps` 40 at 24 fps and `Iterations` 10 [S3][S5]. The Otto recipe says its substep count depends on frame rate: 24 fps → 40, 60 fps → 16 [S10]. Those two points imply a constant 960 substeps/second if they are literally rate-scaled [I]; the recipe expression itself is not in the prose, so do not hard-code that inference.

- **Time stepping:** `Time Scale`; `Substeps` splits each frame; `Iterations` is the number of material passes *inside each substep*. More substeps are for fast collisions/large forces; stiffer or finer materials need more iterations. `Import Target Geometry` can run `Each Frame` (interpolate at substeps) or `Each Substep` [S13].
- **Collisions:** `Enable Collisions`, `Ground Plane`, `Ground Origin`, `Ground Normal` (docs default `<0,1,0>`), `Collision Frequency`, `Triangle Group`, `Intersecting Tetrahedra`, `Tetrahedron Group`, `Ignore Collisions with Same Name or Piece`, `Collision Stiffness`, `Adaptive Collision Stiffness`. `Collision Frequency` is a fraction of iterations (example: 20 iterations × 0.25 = 5 collision-detection operations per substep). Triangle Group is required. **N/S** for the other numeric defaults.
- **Forces:** `Gravity`, `Velocity Damping`, `Static Threshold`, `Dynamic Scale`, `Damping Method` (`Constraints and Inertia` or `Constraints Only`). `Constraints Only` damps only along constraint directions and not inertia [S13].
- **Simulation/cache:** `Reset Simulation`, `Cache Simulation`, `Cache Memory (MB)`, `Enable Automatic Resimulation`, `Simulation Type` (`Dynamic` / `Quasistatic`), `Start Frame`, `Intermediate Output`, `Output Base Name`, `Convergence Scale`, `Adaptive Stiffness`, `Double Precision Solve`, `Output Stress Attributes`, `Update Sliding Topology` (`Each Substep` by default, `Each Frame` faster).
- **Targets:** `Target Geometry`, `Target Path`, `Target Constraints`, `Target Constraints Path`, `Quasistatic Targets from Packed Primitives`, `Predictive Quasistatic`, `Damp Final Poses`; Update-Constraints-from-Target toggles `Stiffness and Damping`, `Rest Shape`, `Fiber Scale`, `Velocity Blend`. `Fiber Scale` updates constraints from target `fiberscale` values to emulate contraction.

**Substeps vs. iterations, precisely:** `Substeps` changes how many time slices exist per frame; `Iterations` changes how many solver passes happen in each slice. Collision frequency is separate from both. `Rest Shape` must be enabled for target-shape / rest-length updates; `Fiber Scale` is a separate update toggle. No public formula for the solver's convergence or contact stiffness is given [U].

### 5.5 Muscle Properties Otis and fiber controls — [S15]

| Group / concern | Documented parameters |
|---|---|
| Solid material | `Shape Stiffness` / `Relative Shape Stiffness`; `Volume Stiffness` / `Relative Volume Stiffness`; `Damping Ratio` + `Damping Ratio Exponent` / `Relative Damping Ratio`; `Mass Density` / `Relative Mass Density` |
| Contraction | `Fiber Strength` / `Relative Fiber Strength`; `Fiber Scale Range` / `Relative Fiber Scale Range` |
| Tendon | `Tendon Stiffness` / `Relative Tendon Stiffness`; `Tendon Mass Density Scale` / `Relative Tendon Mass Density Scale`; `Tendon Mask Radius` (two end fields); `Thickness Threshold` |
| Scope | `Number of Assignments`, `Group`, `Property Label`, `Enable All`, `Tendon Radii use World Space Distance`, `Axial Ramp Correction`, tab label options |

**The one explicit compiled default found:** S15 states **Shape Stiffness default 100,000**, a thousand times stiffer than Vellum. It also explicitly says Otis and Vellum parameter ranges/defaults differ significantly. Do not copy Vellum values. Separate `Fiber Damping` is removed (fiber constraints now live inside tet constraints, damped by the overall damping ratio), and `Fiber Volume Scale` is removed because Otis preserves volume better [S15].

**"Fibre contraction stiffness" is not a documented Otis label.** The public mechanism is split: `Fiber Strength` (`fiberstiffness`) controls how strongly contraction squeezes; `muscletension` acts as its activation multiplier; `Fiber Scale Range` (`minfiberscale`, `maxfiberscale`) sets the max-contraction and relaxed length goals; `materialW` is the contraction axis [S15][S22]. Exact equation, units/ranges, and "stiffness" vs "strength" mapping are [U].

### 5.6 Tension, flexion and skin controls

**Muscle Auto Tension Lines [S20]:** `Group`, `Muscle ID Attribute` (default `muscle_id`), `End Mask Attribute` (default `muscleendmask`), `End Mask Threshold`. For each ID it takes the longest line between candidate end points. Otto overrides the mask to `tensionendmask` and merges abdominal/oblique IDs through `tension_id` [S10].

**Muscle Tension Lines Activate [S21]:** `Activation Attribute Name` (default output name `muscletension`), `Number of Groups`, per-group `Enable`, `Group`, `Group Label`, `Active Length Min`/`Max`, `Set Min/Max From Current Length`, `Activate when Extended (Invert Activation)`, `Use Ramp for Falloff`, `Falloff Bias`, `Inactive to Active Falloff`, and mirroring options (`Mirror Activation Settings`, prefixes, bidirectional). **N/S** for numeric defaults; the threshold ratios are scene/pose-specific.

**Muscle Flex [S22]:** `Attribute`, `Blend`, `Include Fiber Scale Range in Blend`, `Match Tension Lines by Name`, `Attribute to Match`, `Detect New`/`Remove Unused`/`Reset All`/`Clear All`, `Manually Animate Flexing`, `Manually Link Lines to Muscles`. Deform helpers are for preview/target animation and do not make the solver consume animated muscle positions unless using `Constrain to Input Animation` [S22]. Blend 0 zeros tension; Blend 1 uses line/manual activation.

**Skin Deform [S18]:** `Reference Frame`, `Use Mask`, `Mask Attribute`. `Skin Sliding`, `Tension`, `Multi Resolution Relaxation`, low-res `Blur Iterations`, `Resolution Percentage`, low-res `Relax Iterations` and `Slide Iterations`, full-res `Relax Iterations` and `Slide Iterations`, `Slide on Full Resolution Skin`. Separate **Muscle Blur** controls (`Blur Muscles`, `Skin Blur Iterations`, `Output Mask Attribute`, `Blur Muscle Transitions`, `Blur by Skin-Muscle Angle`/`Angle`/`Softness`, `Blur by Muscle Distance`/`Distance`/`Distance Softness`, `Mask Blur Iterations`) are relevant only when input 2 is muscles; they are not the skin-sliding system and may behave unexpectedly with tissue input. **N/S** for all numeric defaults.

**Geometry-generation knobs worth preserving in the test harness (not exhaustive UI dumps):**

- Muscle Solidify [S19]: `Max Tet Size`, `Use Local Feature Size`, `Local Feature Scale`, `At Most One Surface Face per Tet`, `T-Pose`, `Initialization Frame`, `T-Pose Attribute`, `Enable Multithreading` (on by default), `Interpolate Point Attributes`, `Point Attribute Method`, `Remesh surfaces`, `Iterations`, `Min Size`, `Max Size`, `Relative Density`, `Gradation`, `Re-Transfer Attributes from Source Mesh`.
- Tissue Solidify [S17]: `Keep Single Biggest Piece`; `Method`; `Smooth Group Boundary`, `Smoothing Iterations`; exterior `Remesh Exterior Surface`, `Iterations`, `Min Size`, `Max Size`, `Relative Density`, `Gradation`; inner `Blur`, `Blur Mask`, `Blur Iterations`, `Shrink Wrap Iterations`, `Slope Angle Limit`, `Smoothing`, `Final Detangle`; shell `Minimum Thickness`, `Shell Tet Squash Ratio`. `Visualization` includes Exterior Remesh, Inner Surface, Thick Shell Surface, Core Tetrahedra, Shell Tetrahedra, Tiny Tetrahedra.

## 6. Topology / layer contract for an independent implementation

This is the minimal contract implied by the docs. Names in backticks are explicitly documented; unnamed intermediate buffers are left unnamed.

| Layer / interface | Representation | Required/observable inputs | Role |
|---|---|---|---|
| Animated bone surfaces | triangulated polygons, same topology as rest | `tpose`; bone ID recommended; `bone_id`/`muscle_id` | collision/animation targets; drive ends/tissue attachments |
| Rest/kinematic skeleton | rest + animated joints | T-pose alignment at `Reference Frame` | target source, not a render layer |
| Muscle surfaces → tets | closed manifold per-muscle surfaces → tetrahedra per `muscle_id` | `muscle_id`, `tpose`, `axialramp` optional, thickness attrs `musclethickness`/`maxthickness` | solid muscle bodies and T-pose reference |
| Muscle material | per-point fields | `materialW`, `solidshapestiffness`, `solidvolumestiffness`, `soliddampingratio`, `solidmassdensity`, `fiberstiffness`, `minfiberscale`, `maxfiberscale`, `tendonmask`, `tendonstiffness` | stiffness/volume/density, fiber direction/contraction, tendon behavior |
| Muscle constraints | masks + constraint-side attributes from Muscle Constraint Properties/Configure | `muscleendmask`, `muscletomuscleglue`, end/search/mask controls, `muscletension` | ends, glue, tissue-muscle coupling, activation |
| Tissue Core | shrink-wrapped inner tetrahedral volume | overlaps muscle/bone space; skin + interior geometry as Solidify context | bridges load; attached to bone/muscle; fascia = this alone |
| Tissue Shell | tets between inner and outer surfaces | exterior surface remesh, minimum thickness, squash ratio; fused or separated | fat/secondary motion; only in Tissue modes |
| Tissue properties / attachments | per-layer closures and distances | tissue→muscle inner-surface attachments; tissue→bone core attachments; optional shell→core sliding | local soft constraints; not a separate simulation pass |
| Configured sim + constraints | two geometry streams | outputs of Otis Configure | input 1/2 of Otis Solver only |
| Render skin | renderer mesh, not the sim volume | animated skin, `tpose`, optional `skinmask`, `tissue` group when used for tissue generation | final deformed surface; skin sliding is post-process |
| Outer tissue surface for skin | simulated tissue boundary, commonly primitive group `tissue_outer_surface` | enough to drive Skin Deform | second input to Skin Deform; the recipe uses it after sim cache |

**Group/attribute cautions (D):** `tissue` is a point group on rest skin that defines which regions become tissue; typical biped exclusions are hands, feet and head [S7]. Skin post-processing mentions retaining only primitive group `tissue_outer_surface`; H22's Tissue Solidify note also names `tissue_core_surface` [S6][S17]. `tiny_tets` is a warning/troubleshooting group from Muscle Solidify [S19], not a simulation constraint. No exact internal tissue-constraint attribute names, volume integration scheme, or unit system for stiffness were found [U].

**Do not carry over from Vellum.** Separate muscle/tissue/skin dynamic passes, old Vellum constraint parameter ranges, old `Fiber Damping`/`Fiber Volume Scale`, external collision object behavior, and old workflow's "one dynamic roll per layer" are not the Otis contract [S1][S2][S14][S15].

## 7. Reproduction checklist and unknowns

**Must be independently implemented and measurable**

1. Rest/T-pose coordinate contract, IDs, triangle/tet topology, thickness/tendon classification, and shrink-wrap layer generation.
2. Fiber field, activation (`muscletension`), contraction goals (`minfiberscale`/`maxfiberscale`), and coupled shape/volume/density/damping response.
3. Ends, glue, tissue-to-muscle (including two-way effect), tissue-to-bone and rigid boundary constraints, plus contact/collision response.
4. Layer coupling: fused boundary uses core properties; separated shell can slide; tissue outer surface drives render skin; fused vs separated vs fascia must be distinguishable.
5. Post-process: masked skin deformation, quasistatic edge-length-matching skin sliding, optional wrinkle/Delta-Mush-like clean-up.
6. Timing semantics: substep vs iteration vs collision-frequency vs target-import frequency, and dynamic vs quasistatic evidence.

**Explicit unknowns — do not silently fill these**

- Exact VBD integration/position projections, stiffness/volume/fiber potential formulas, constraint weighting, contact solver, convergence/termination, damping discretization, internal data layout, GPU precision details. "VBD" and "FEM quality" are orientation, not a specification [S1][S13].
- Numeric defaults/ranges beyond `Shape Stiffness 100,000`, ground normal `<0,1,0>`, and the stated starting values. Their absence from the manual is not a value.
- Exact Skin Sliding algorithm/constraint formulation, its rest-edge weighting, and any so-called "falloff"; no such named control is documented.
- Exact Otto muscle IDs, per-muscle overrides, `axialramp` data, attachment masks, rig controls and weights; these live in Apprentice data and are not copied.
- Exact shrink-wrap algorithm, target-facing/normal treatment in all cases, tet quality metric form, and collision filtering.
- Exact defaults of `Fiber Scale Range` (except directional semantics) and all thresholds for ends/glue/tissue attachments.

## 8. Clean-room implementation candidates and go/no-go probes

Per repository research policy, these are **twelve distinct candidate approaches** explored on paper only; no probe code was added. Each gate is a proposed yes/no test against Foreplay's own capture set, not a SideFX threshold.

| # | Candidate | First cheap probe | Go / no-go gate |
|---|---|---|---|
| 1 | Unified VBD-like tet solver (closest documented family) | one tet + a small two-muscle coupling test | go only if energy/momentum are sane, no inverted tets on held poses, and capture silhouette IoU ≥0.95 / mean boundary error ≤0.75 % frame height |
| 2 | XPBD tetrahedra with substeps/iterations | one tet shear/stretch and stiffness sweep | go if it reproduces volume retention and contraction timing across animation speeds at real-time budget; no-go if tuning cannot reach capture gates |
| 3 | Corotated FEM / Neo-Hookean tets | single-muscle bend and tissue compression | go if volume error and bulge contour pass; no-go if stiff thin tendons force timestep/iteration blow-up |
| 4 | Shape-matching clusters / oriented particles | cluster muscle + subcutaneous layer | go if jiggle lag and bulk silhouette pass; likely no-go if no faithful localized tendon/fiber behavior |
| 5 | Layered mass-spring lattice | fast CPU prototype of ends/glue/tissue | go only for secondary visual proxy; no-go as core if volume collapses or coupling fails measured endpoints |
| 6 | Two-pass legacy-style muscle then tissue then skin | mirror old workflow with generic constraints | compare simplicity vs unified; go only if capture gates are met with lower complexity; the documented Otis behavior is single-pass, so label any mismatch |
| 7 | Thin-shell skin plus low-cost volume proxies | decoupled skin/shell over rigid anatomy | go for a fallback if it passes skin-slide and jiggle metrics; no-go if deep tissue inertia or two-way tissue→muscle damping is lost |
| 8 | Pose-space anatomical bulges / corrective blendshapes | 3 authored poses + bicep bulge curve | go as a non-sim fallback if blind silhouette + muscle contour pass; no-go for novel poses/timing where no trustworthy corrective exists |
| 9 | Learned deformer / neural surrogate trained only on Foreplay-authored data | tiny synthetic dataset, train and hold out poses | go only with independent held-out capture gates and no proprietary-data contamination; no-go if the licence boundary or generalisation is not demonstrable |
| 10 | Rigid bones + analytic radial bulge/tissue springs | minimal bicep curl | fast comparator; no-go as final if silhouette/bulge gates miss; only a baseline, not a valid reproduction |
| 11 | Position-based dynamics with explicit tet-distance/volume constraints | XPBD-like prototype with fixed iteration budget | go if timing and volume match at lower cost than #1/#2; no-go if stiffness is iteration-dependent in captured ranges |
| 12 | Adaptive mesh / GPU hierarchy (coarse solve, local refined tendons and bulges) | coarse/high tet LOD comparison on captured pose set | go if metric error stays within gates while cost falls; no-go if refinement breaks continuity or contacts |

Recommended order: establish a capture baseline first, then prototype #1/#2 and #10 (cheap reference), and use #8/#9 only as explicitly non-simulation baselines. Do not start from a learned or pose-space shortcut and call it Otis parity.

## 9. Source-to-claim notes

- Five-stage pipeline and layer roles: S1, S26. Otis introduction/version: S25. Configure/solver pipeline: S5, S12, S13. Skin workflow: S6, S18. Recipe-specific wiring and starting values: S10, S11.
- This document deliberately does **not** cite blog posts, forum snippets, unpacked HDA contents, screenshots, or search-result summaries. Every claimed SideFX behaviour has a live manual page listed in §1. The independent protocol is in [`visual-ground-truth-protocol.md`](visual-ground-truth-protocol.md).
