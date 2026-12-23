# Genny probe receipts

`genny_anatomy_probe.json` is emitted by
`cargo run -p foreplay-render --example genny_anatomy_probe --offline -- --out docs/genny/receipts/genny_anatomy_probe.json`.

It records real wgpu dispatch on the host adapter, not a CPU-only mock. Hero
GPU-only numbers use `TIMESTAMP_QUERY` brackets around the compute pass; the
probe filters zero ticks and reports the exact valid-frame count. The
encode+submit+wait and crowd numbers are synchronous upper bounds. A missing
timestamp feature or missing Houdini captures remains visible as `null` /
absent data; this probe never creates reference imagery.

The receipt is an engineering snapshot tied to the current machine, driver,
asset DNA, bridge defaults, and schedule. Re-run it after changing any of
those; do not copy its timing into a different hardware claim.
