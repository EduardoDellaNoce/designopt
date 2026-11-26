# Native quadrotor applications

`designopt-applications` evaluates quadrotor physical responses and empirical component costs in native Rust.
The model has 13 design variables, five responses, and fleet quantity rules.
Every evaluation requires five catalogue boundaries: the bundled catalogue (`bundled_quadrotor_catalogues`)
or caller-supplied boundaries. No missing boundary is inferred.

Numerical arrays use `ndarray` 0.17 and `f64`. Each design occupies one matrix row.
The numerical path calls no Python, C, or Fortran solver.

## Design variables and units

Use the source units below. The model converts lengths, charge, and total mass internally.
Payload is additional carried mass in grams. It excludes all listed component masses.

| Column | Variable | Source unit |
| --- | --- | --- |
| 0 | Motor speed constant | revolutions per minute per volt (`rpm/V`) |
| 1 | Motor maximum current | ampere (`A`) |
| 2 | One motor's mass | gram (`g`) |
| 3 | Frame size | inch |
| 4 | Frame mass | g |
| 5 | Electronic speed controller current rating | A |
| 6 | Electronic speed controller mass | g |
| 7 | Battery capacity | milliampere-hour (`mAh`) |
| 8 | Battery maximum discharge current | A |
| 9 | Battery mass | g |
| 10 | Propeller diameter | inch |
| 11 | Propeller pitch | inch |
| 12 | Total mass of four propellers | g |

All 13 values must be strictly positive and finite. Payload must be finite and nonnegative.
The model uses four motors but one controller mass and one four-propeller set mass.
It does not silently substitute four controllers.

`reference_quadrotor_design()` returns the one-row reference design of the quadrotor example.
It supplies no catalogue membership or product-availability evidence.

## Caller-provided catalogue boundaries

Construct `CatalogueHull::from_facets(facet_points, inward_normals)` for each component.
Each finite matrix has one facet per row and one coordinate per component variable.
A facet is a flat boundary face. Its inward normal points toward allowed designs.
The point and normal matrices must have equal nonempty shapes. Every normal must be nonzero.
The constructor keeps the supplied plane locations and normal magnitudes. It does not normalize stored normals.

`QuadrotorCatalogues::new(motor, frame, esc, battery, propeller)` checks coordinate widths `3,2,2,3,3`.
`QuadrotorComponent` provides each component's column range, catalogue file name, and property names.
No missing component receives a default or fabricated boundary.

For each facet, the raw outward deficit is:

```text
raw_deficit = -(query - facet_point) dot inward_normal
```

The returned score is the largest `raw_deficit - allowance` across all supplied facets.
Nonpositive scores satisfy every inequality. Scores can depend on source units and nonunit normal scaling.
They are not generally Euclidean distances.

The default `CatalogueTolerance::LocalRoundoff` subtracts `K = max(10, d + 2)` floating-point spacings at the larger local scale, for `d` facet coordinates:

```text
query_scale = sum(abs(query - facet_point) * abs(normal))
facet_scale = sum(abs(normal) * coordinate_extent(facet_points))
allowance = max(10, d + 2) * spacing(max(query_scale, facet_scale, smallest_positive_normal_float))
```

Local coordinate differences make the allowance independent of common coordinate translation.
`CatalogueTolerance::Absolute(value)` instead uses one finite nonnegative projection allowance.
Zero gives the stored facet planes without a roundoff allowance.

The constructor validates numerical shape and domains. It trusts the caller's inward orientation and boundary completeness.
An intersection of supplied half-spaces does not establish that every contained point is sold or manufacturable.
Catalogue membership remains separate from system performance and hover capability.

### Optional native fitting from catalogue points

`CatalogueHull::from_points(points.view(), &GeometryWorkPolicy::default())` fits a full-dimensional convex hull with `designopt-regions`.
A convex hull is the smallest convex region containing its input points.
The native algorithm starts from an independent simplex, then replaces visible boundary facets as it inserts points.
It checks the final boundary and point containment. Work limits return errors; no box approximation is substituted.
The source points must be finite and span every coordinate direction.
The fitted boundary converts unit-domain normals back to source coordinates and normalizes them in physical coordinates.

Fitting new points is an explicit alternative to loading existing facets.
It does not promise bitwise-identical triangulation, normals, scores, or numerical boundary decisions to a stored source hull.
Use the supplied-facet constructor when preserving existing boundary planes and normal scaling matters.

## System API and response meaning

```text
QuadrotorConfig::new(payload_mass_grams)
quadrotor_uav_model(designs.view(), &config, &catalogues)
quadrotor_uav_model_with_options(designs.view(), &config, &catalogues, &options)
```

`QuadrotorResult` exposes checked arrays through `performance()`, `physical_feasibility()`, and `can_hover()`.
`diagnostics()` returns optional evidence. `into_mapping_response()` supplies the shared core mapping interface.

Performance columns are:

1. Maximum thrust divided by total weight, dimensionless.
2. Conditional ideal hover duration, in minutes.
3. Maximum horizontal speed, in metres per second.
4. Frame-to-propeller collision clearance, in metres. A negative value means geometric overlap.
5. Package size, in inches.

Physical-feasibility columns are signed catalogue scores for motor, frame, controller, battery, and propeller.
The model returns finite responses even when these scores reject a component design.
It does not relabel an outside-catalogue design as numerically unevaluable.

`can_hover()` reports whether maximum thrust is at least total weight.
When false, maximum speed is exactly zero. Hover duration still reports the positive conditional energy estimate.
Treat that duration as achievable only when `can_hover` is true.
The energy formula alone does not establish that installed propulsion can provide the required power and thrust.

### Repeated component blocks

```text
QuadrotorModel::new(config, &catalogues, options)
model.evaluate(designs.view())
model.evaluate_fleet(designs.view(), &fleet)
```

`QuadrotorModel` binds one configuration, one set of catalogues, and fixed options.
It returns the same results as `quadrotor_uav_model_with_options` and `drone_individual_design_model_with_options`.
A catalogue score depends only on the block coordinates, the catalogue, and the tolerance.
The model therefore reuses the score of a component block that equals an earlier block bit for bit.
It compares each block with the block of the previous row, and the first row with the last block of the previous call.
Only the other rows are classified, in one catalogue call per component. The physics still runs for every row.
Searches gain when blocks repeat, for example with a fixed shared design in every row (about 2.3 times faster
in a 300-row batch test with the example catalogues). All-distinct rows cost a few comparisons more per row.
`evaluate_fleet` requires a fleet configuration with the bound payload and voltage.

### Physical algorithm

The implementation keeps these steps visible in `src/quadrotor.rs`:

1. Convert grams to kilograms, inches to metres, and milliampere-hours to coulombs.
2. Add four motor masses, one frame, one controller, one battery, one propeller set, and payload.
3. Compute weight using `9.81 m/s^2` and torque constant `60/(2*pi*kv)`.
4. Limit per-motor current by motor rating, controller rating, and one quarter of battery discharge current.
5. Evaluate the empirical propeller thrust and torque coefficient fits from pitch.
6. Solve torque balance, limit rotational speed by the motor's voltage-based no-load bound, then compute thrust.
7. If thrust supports weight, calculate available horizontal force and balance it against quadratic drag.
8. Divide battery energy by ideal hover power from momentum theory and convert seconds to minutes.
9. Compute collision clearance and package size from the frame geometry.

Air density is fixed at `1.225 kg/m^3` and drag coefficient at `1.1`.
Battery voltage defaults to `24 V`. `QuadrotorConfig::with_battery_voltage` accepts positive finite volts.
`FleetConfig::with_battery_voltage` forwards the same setting without changing cost multipliers.
The empirical frame-area formula is `4.5e-4 * frame_size_inches^2` in square metres.
Using frame size in metres in this fit would change the model. The fit uses inches.
With `q = (pitch_inches-1)/7`, the coefficient fits are `Ct = 0.04+0.03*q` and `Cq = 0.005+0.008*q`.
Torque balance gives `n_torque = sqrt(maximum_torque/(Cq*air_density*diameter_metres^5))` in revolutions per second.
The motor bound is `n_voltage = Kv*voltage/60` in the same units.
The accepted frequency is `n = min(n_torque, n_voltage)`. Thrust and hover decisions use this accepted value.
Battery energy equals charge in coulombs times the configured voltage.
Total thrust is `4*Ct*air_density*n^2*diameter_metres^4`.
When thrust supports weight, horizontal force is `sqrt(max(thrust^2-weight^2, 0))`.
The inclination is `asin(weight/thrust)`. Drag area is the empirical frame area times `1+cos(inclination)`.
Balancing that horizontal force with quadratic drag gives `speed = sqrt(2*force/(air_density*1.1*drag_area))`.
Ideal hover power is `weight^1.5 / sqrt(2 * air_density * total_propeller_disc_area)`.
Collision clearance is `frame_size_metres - diameter_metres`. A negative value means geometric overlap.
Package size is `(sqrt(2) * frame_size_metres + diameter_metres) / 0.0254` in inches.
The model omits motor losses, battery voltage sag, detailed aerodynamics, and flight control.
It is an idealized engineering response model, not a certified flight-performance prediction.

`QuadrotorOptions { keep_diagnostics: true, ..Default::default() }` retains elapsed time, sample count,
boundary origins, facet counts, and per-design masses, currents, torque, thrust, drag, energy, and ideal power.
Compact `speed_diagnostics()` remains available when full diagnostics are disabled.
It retains torque-limited speed, no-load speed bound, whether voltage limits speed, and accepted rotational speed.
`rotational_frequency_per_s` in full diagnostics also means accepted speed.
Finite result checks remain active when optional diagnostics are disabled.

## Empirical costs and fleet API

Each cost function requires its complete positive finite component row, even when its fit uses only the first variable.
Costs keep the monetary units of the cost fits. No currency is invented.

| Function | Single-component cost formula |
| --- | --- |
| `motor_cost` | `159220*kv^-1.3409 + 578.5293*kv^-0.4142` |
| `frame_cost` | `2.7722*size_inches^2 + 18.855` |
| `esc_cost` | `54.4346*exp(0.0177*current_amperes)` |
| `battery_cost` | `0.0255*capacity_mAh + 16.5971` |
| `propeller_cost` | `4.6038*exp(0.1687*diameter_inches)/4` |

```rust
use designopt_applications::battery_cost;
use ndarray::array;
let cost = battery_cost(array![[1000.0, 10.0, 100.0]].view())?;
assert!((cost[0] - 42.0971).abs() < 1e-10);
# Ok::<(), designopt_core::DesignOptError>(())
```

`FleetConfig::new(payload_grams, number_units, economies_of_scale_factor)` validates a positive integer fleet count
and a finite real exponent. Large integer counts use rounded `f64` arithmetic in the quantity conversion.
Component quantities are `4*N, N, N, N, 4*N`. The model uses one controller per aircraft in this scaling.
Each fleet component cost is `single_cost * quantity * quantity^exponent`.
A negative exponent reduces effective unit cost with increasing quantity. Zero removes that adjustment.

`drone_individual_design_model(designs.view(), &fleet_config, &catalogues)` returns five fleet cost columns,
then the five system performance columns. Physical-feasibility scores and hover labels remain separate and unchanged.
Every row represents an alternative design for the configured fleet. This function does not aggregate a heterogeneous fleet.
The `_with_options` variant retains quantity multipliers and the system model's physical diagnostics.

## Optional catalogue folder input

Enable feature `catalogue-io` to use `load_quadrotor_catalogues(folder, &CsvOptions)`.
The caller explicitly supplies a folder with one comma-separated value (CSV) file per component.
`QuadrotorComponent::catalogue_filename` and `property_names` return the names below:

| Component | File name | Properties, in column order |
| --- | --- | --- |
| Motor | `motor_facets.csv` | `kv`, `peak_current_a`, `mass_g` |
| Frame | `frame_facets.csv` | `size_in`, `mass_g` |
| Controller | `esc_facets.csv` | `current_rating_a`, `mass_g` |
| Battery | `battery_facets.csv` | `capacity_mah`, `maximum_discharge_current_a`, `mass_g` |
| Propeller | `propeller_facets.csv` | `diameter_in`, `pitch_in`, `mass_g` |

Each file has one header row, then one row per convex-hull facet.
The header holds `point_<p>` for each property `p`, then `normal_<p>` for each property `p`.
For example, the frame header is `point_size_in,point_mass_g,normal_size_in,normal_mass_g`.
A row holds the facet reference point, then its inward normal, in the units of the design variables.
`catalogue_csv_header(component)` returns the exact header. The loader compares it exactly, including case and order.
The separator is a comma. There is no index column. LF and CRLF line endings both work.

Each value must be a finite decimal number. Blank cells, `NaN`, infinity, and surrounding spaces are errors.
Write each value as the shortest decimal text that converts back to the same binary64 value.
The Rust parser rounds correctly, so this text reproduces the stored `f64` values exactly.
`CatalogueHull::from_facets` then rejects zero normals. The loader does not rescale normals.
Errors name the file, the record number (the header is record 1), and the column.

`CsvOptions` bounds the encoded bytes, records, fields, and field length of each file.
The defaults allow 16 MiB, 100000 records, 4096 fields, and 128 KiB per field.
The returned `LoadedQuadrotorCatalogues` holds immutable boundaries and one `ComponentCatalogueLoadDiagnostics` per file.
Each record holds the file length in bytes, the facet count, and the elapsed time.
`catalogue_hull_from_csv_records(component, &records)` builds one boundary from records that the caller already read.
A missing or unreadable file returns `DesignOptError::Io`. Malformed content returns `DesignOptError::InvalidInput`.

Files are read only during explicit load calls. Evaluation reuses the resulting immutable in-memory boundaries.
Reload explicitly after editing a catalogue file. There is no implicit disk cache or automatic refresh.
The loader reads only the given folder; it has no default folder and no fallback to the bundled catalogue.

## Bundled quadrotor catalogue

`bundled_quadrotor_catalogues()` returns the five catalogue hulls of `data/quadrotor_catalogues`, without any feature.
The five facet files are embedded at compile time, so the call reads no file at run time.
They have the format of the table above, with 40, 6, 10, 26, and 32 facets.
They are the same files as the DesignOptPy catalogue in `designoptpy/examples/application_examples/data/quadrotor_catalogues`.
The result equals `load_quadrotor_catalogues` on a folder that holds the same five files.
`catalogue_csv_header` and `catalogue_hull_from_csv_records` read records, not files, so they also need no feature.

```rust
use designopt_applications::{QuadrotorComponent, bundled_quadrotor_catalogues};
let catalogues = bundled_quadrotor_catalogues()?;
assert_eq!(catalogues.hull(QuadrotorComponent::Motor).facet_count(), 40);
# Ok::<(), designopt_core::DesignOptError>(())
```

[`data/quadrotor_catalogues/README.md`](data/quadrotor_catalogues/README.md) states the units, the source, and the license.
The author compiled the catalogue in October and November 2025 from product specifications listed on getfpv.com and rotorriot.com.
The values are listed values, not measurements. The data uses the MIT OR Apache-2.0 license.
Hull membership does not prove that a sold component has the listed properties.

## Native example and local qualification

From `designoptrs`, run the example with the bundled catalogue, or add a caller-owned catalogue folder:

```text
cargo run -p designopt-applications --features catalogue-io --example quadrotor_catalogue
cargo run -p designopt-applications --features catalogue-io --example quadrotor_catalogue -- <caller-owned-catalogue-folder>
cargo test -p designopt-applications --all-features --tests
cargo test -p designopt-applications --all-features --doc
cargo clippy -p designopt-applications --all-features --all-targets -- -D warnings
```

Without a folder, the example uses the bundled catalogue. It reports conditional hover support and signed catalogue scores.
It does not substitute fabricated catalogue points when data are missing.
Use the existing compiler and paths in `../../PORTING.md` for qualification.
Tests compare model-formula constants, mass/energy scaling, conditional hover behavior, costs, fleet scaling,
caller-facet geometry, native point hulls, invalid inputs, and numerical range errors.
Artificial test boxes are clearly marked test geometry. They are not product catalogue evidence.

`DesignOptError::InvalidInput` reports malformed catalogue data or configuration.
`DesignOptError::Numerical` reports unrepresentable derived values, including required positive values that underflow to zero.
Native point-hull construction can return an explicit evaluation error when complete geometry is unavailable.
File failures return `DesignOptError::Io`.
No failure is converted into a successful feasible row.

## License

All files of this crate use the MIT OR Apache-2.0 license. The license texts are in `LICENSE-MIT` and `LICENSE-APACHE`.
DesignOptPy implements the same quadrotor model in Python.
Third-party dependencies retain their own notices.
The catalogue data in `data/quadrotor_catalogues` uses MIT OR Apache-2.0.
