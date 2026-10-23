# Changelog

## 0.1.0 — 2026-10-22

- Add native 13-variable, five-response quadrotor physics in the source component units.
- Preserve conditional ideal hover duration and return explicit thrust-support labels.
- Add empirical motor, frame, controller, battery, and propeller cost functions with source attribution.
- Add fleet component quantities and economies-of-scale costs without altering physical responses or catalogue scores.
- Add validated caller-provided facet points and inward normals with unchanged plane locations and normal scaling.
- Match local ten-spacing projection allowances and expose an explicit absolute-tolerance option.
- Add optional native convex-hull fitting from caller-provided point arrays using `designopt-regions`.
- Add optional bounded loading of five CSV catalogue facet files through `designopt-io`, with exact header and value checks.
- Add optional timing, counts, boundary origins, physical intermediates, and fleet scaling diagnostics.
- Reject malformed data and unrepresentable derived values without inventing feasible results.
- Add source-formula tests and a native example requiring an explicit caller-owned catalogue folder.
- Add a quadrotor component catalogue as five CSV facet files in `data/quadrotor_catalogues`. No loader uses it by default.
