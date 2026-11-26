# Changelog

## Unreleased

### Frame price constant (result signal)

- **Result signal:** `frame_cost` prices a frame with `2.7722*size^2 + 18.855` (formerly `+ 18.553`, the refit constant
  with two digits exchanged; least squares on the 45 supplier frame rows gives `2.77223905*size^2 + 18.85525296`, and the
  constant keeps the five significant digits of the slope). Every frame costs 0.302 more: a 5-inch frame costs 88.16
  (formerly 87.858). The frame cost column of `drone_individual_design_model` rises by `0.302*N^(1+e)` for `N` aircraft
  and the economies-of-scale exponent `e`. Performance, physical feasibility, and catalogue scores do not change. The
  rustdoc now states that the fit has a squared size term and a constant term, and no linear term. DesignOptPy
  `quadrotor_uav.frame_cost` uses the same constant.

### Bundled quadrotor catalogue

- Add `bundled_quadrotor_catalogues()` and the bundled catalogue `data/quadrotor_catalogues`: the five component facet
  files (40, 6, 10, 26, and 32 facets), byte for byte the DesignOptPy catalogue files, with a `README.md` on their format,
  units, source, and license (MIT OR Apache-2.0). The function embeds the files at compile time, reads no file at
  run time, and needs no feature. Its result equals `load_quadrotor_catalogues` on a folder with the same files. Formerly the
  crate bundled no catalogue, and every evaluation needed caller files. Result signal: none.
- `catalogue_csv_header` and `catalogue_hull_from_csv_records` no longer need the `catalogue-io` feature. They read records,
  not files; their paths and behavior do not change.
- The example `quadrotor_catalogue` takes its folder argument as optional. Without it, the example uses the bundled
  catalogue and prints `Using the bundled quadrotor catalogue.`

### Performance work from the audit of 2026-11-11

These changes implement findings of the read-only performance audit of DesignOptRs. Entries marked "result signal" change a counter, a record, a status, or a seeded result; all other entries keep every output bit-identical.

- Format the component cost error label only when a cost is not positive and finite. Results are unchanged.
- Add `QuadrotorModel` (`new`, `config`, `evaluate`, `evaluate_fleet`), a quadrotor model bound to one configuration, catalogue set, and options. It returns the results of `quadrotor_uav_model_with_options` and `drone_individual_design_model_with_options`, and reuses the catalogue score of a component block that equals the previous row's block or the last block of the previous call. `evaluate_fleet` requires the bound payload and voltage.

### Catalogue rounding allowance grows with the coordinate count

- `CatalogueTolerance::LocalRoundoff` subtracts `max(10, d + 2)` floating-point spacings at the local projection scale, for `d`
  facet coordinates (formerly 10). The factor follows the forward rounding bound of a `d`-term projection. Every quadrotor
  catalogue has at most 8 coordinates, so its labels do not change.

### Quadrotor speed and energy

- Add positive finite configurable battery voltage, defaulting to 24 V, and forward it through fleet configuration.
- Use the minimum of torque-limited speed and Kv*voltage/60 before thrust and hover decisions.
  Compute battery energy from charge times configured voltage.
- Always retain compact torque/voltage/accepted-speed diagnostics.
  Keep detailed timing and catalogue evidence optional.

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
