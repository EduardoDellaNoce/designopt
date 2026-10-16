# Changelog

## Unreleased

- Behavior change: `convex_hull` sets each facet offset to `-max(points @ normal)` with the Qhull normal, so each
  plane passes through the outermost point. Qhull rounds each normal. A point, mostly a nearly coplanar one, could
  therefore lie a few machine epsilons (eps) times the hull extent outside the plane through the facet vertices, and
  `ConvexPolytope` raised `HullConsistencyError: equations must orient every hull point inward`. Now every point
  satisfies every stored inequality exactly, so this check passes by construction.
  `ConvexPolytope` checks the orientation with the stored equations: no point may have a residual
  `x @ normal + offset` above the allowance of the facet-vertex check, `64 * eps` times the largest of
  `|x| @ |normal|`, `|offset|`, and `|normal| @ ptp(points)`. Before, it compared each point with the plane through
  the facet's first vertex, with an allowance of ten floating-point spacings of the local projection scale.
  `ConvexPolytope.classify` places each plane at the stored offset or at the outermost stored point, whichever lies
  farther out, and still measures projections from the facet's first vertex. Every stored point therefore classifies
  inside. Before, each plane passed through the facet's first vertex.
  On 18,912 fixed-seed random sets of two to five dimensions, `convex_hull` rejected 242 before and none now. The sets
  have uniform random coordinates, coordinates rounded to one or two decimals, or rounded coordinates scaled and
  translated by up to 100 times their extent. For sets that both versions accept, none of 1,866,500 uniform random
  query labels changes. Of 2,208,362 queries placed up to 1000 eps times the extent from facets, 40,300 labels change,
  all from outside to inside. Each changed query lies at most 13 eps times the hull extent outside the old hull, or
  182 eps times the extent, about 2 eps times the coordinate magnitude, for translated sets.
  Default box and component SSO runs (seeds 19 and 7) are bit-identical. `ConvexHullRegion` labels of 4,200 random
  queries in 21 fitted regions are unchanged, and their scores change by at most 2.2 eps times the domain width.
  A normalized `ConvexHullRegion.fit` of the thin triangle (-1, 0.7), (0, 0.7001), (1, 0.7) in
  [-2, 2] x [-1.5, 1.5] now returns the triangle of area 1e-4. Before, it raised `GeometryUnavailableError` with
  status `hull-consistency`. The component run with a normalized `ConvexHullRegion` and a `PlanarRegion`, 40 samples,
  6 iterations, and seed 19 now ends with its iteration limit instead of `geometry-unavailable`, with equal measures.
- Behavior change: `designopt-core` requires Matplotlib 3.11 or later (`matplotlib>=3.11,<4`) instead of 3.8.
  Matplotlib before 3.11 cannot draw a three-dimensional polygon collection, such as a surface, with
  `facecolor="none"`.
- Behavior change: `ConvexPolytope` and `convex_hull` raise the new `HullConsistencyError`, a `ValueError`, when a
  facet equation does not pass through its facet vertices or a point lies outside a facet. `convex_hull` also raises
  it when Qhull fails. Before, both raised a plain `ValueError` with the same message. A caller that computes a hull
  from its own points can now report this rounding failure as unavailable geometry instead of invalid input.
  The error type change alone does not change which hulls the checks accept.
- The README now holds the core method explanations and contracts from the removed `docs/core-numerics.md`,
  `docs/contracts.md`, and `docs/api/core.md`: deficit conversion and scoring with a worked example, the
  normalization-factor order, the conversion and scoring policies, `evaluate_samples` output shapes, the mapping
  adapters, derivative tensor shapes and step rules, region search, grids, integration, immutable records,
  staged outputs, and run archives. Statements about removed machinery were not carried over: the plotting
  `resource_policy` limits and the `sort_min_distance` budget diagnostic.
- Behavior change: `Box.measure`, `Box.unit_coordinates`, and `grow_box` use their plain formulas with the side
  length `upper - lower`. The README section "Supported numeric domain" states them. The rescue arithmetic for a side
  length that overflows is removed: the logarithmic measure, the halved unit coordinates, and the split growth
  difference. Outside the domain, a local check now raises `ValueError` that names the quantity: a side length, a
  measure, or a unit coordinate of a nonfixed dimension that is not finite. `points_in_box`, `Box.classify`, and the
  samplers that check box membership raise for such a box too. Before, `Box([-1e308], [1e308])` gave the unit
  coordinate 0.5 for the point 0 and finite growth, and an overflowing measure returned infinity. `Box.lengths`
  still returns an infinite side length, and `Box.interpolate` keeps its convex combination. In-domain results are
  unchanged: on 1,000 random boxes of one to six dimensions, with widths from 1e-6 to 1e6, centers up to 1e6, and
  some fixed dimensions, measures, unit coordinates of inside and outside points, and grown boxes are bit-identical.
  Default box runs and default component runs (`x0**2 <= 1` and `x1**2 <= 0.25` on [-2, 2] x [-1, 1], seeds 19 and
  7, with one component per variable and with one two-variable component) give identical termination, iterations,
  measures, and final geometry. Two-variable component runs with 100 samples and 8 iterations are also identical with
  bounding-box and corner regions for both seeds, and with convex-hull regions for seed 19.
- `convex_hull` no longer rejects a valid hull with a facet vertex at or near the coordinate origin. The check
  that each equation passes through its facet vertices gave each vertex an allowance of 64 machine epsilons times
  that vertex's own magnitude. Qhull computes the facet offset from coordinate differences across the hull, so its
  rounding error grows with the hull extent instead. For example, `convex_hull([[0, 0], [0.1, 0.1], [0.2, 1]])`
  raised `ValueError: equations must agree with their facet vertices`, because the offset of the facet through
  (0, 0) and (0.2, 1) rounds to 2.8e-17 instead of zero. The allowance now also includes the facet magnitude over
  the hull extent, `|normal| @ ptp(points)`. This error ended the two-variable `optimize_components` run with
  `ConvexHullRegion` candidates, 100 samples, 8 iterations, and seed 7; that run now completes with its iteration
  limit. The check only decides whether construction succeeds; every hull it accepted before is unchanged. In
  18,902 random hulls of two to five dimensions, the check rejected 153 before and none now.
- Behavior change: Core numerics have one stated numeric domain: ordinary engineering magnitudes in double precision.
  The README section "Supported numeric domain" states it. The rescue arithmetic for values outside it is removed:
  binary-exponent and exact-fraction sums in `numdiff`, the exponent-scaled ellipsoid radius, the halved deficit
  difference in `measure_to_deficit`, and the exponent-scaled wide-channel decoding in `convert_base10hexcode_to_rgb`.
  Outside the domain, a local check now raises `ValueError` that names the quantity:
  - `gradient`, `hessian`, `gradient_from_function_values`, and `signal_derivative` raise when the step product
    (`h`, `h**2` or `h_i*h_j`, or `h**k`) is not a normal float64 number, before the function is called, and
    when a derivative is not finite. Before, steps such as 1e155 in a Hessian returned rescued values, and a
    derivative outside the float64 range raised `OverflowError`.
  - `Ellipsoid.normalized_radius_squared` and `classify` raise when a squared normalized radius is not finite, for
    example when `x - center` overflows. Before, an overflowing offset gave a rescued radius and an overflowing
    square gave infinity. `Ellipsoid.quadratic_form` raises `ValueError` instead of `OverflowError`.
  - `measure_to_deficit` raises when `measure - limit` overflows. Before, halved operands gave a finite deficit.
  - `convert_base10hexcode_to_rgb` raises for `number_digits` above 255. Before, it returned values near zero.
  The zero-sum constant subtraction and the step representability check stay. In-domain results are unchanged:
  at 1,000 random points with `|x|` from 1e-6 to 1e6, with absolute and relative steps, gradients and Jacobians
  with the stencils `(-1, 0, 1)` and `(0, 1)` and the reuse path are bit-identical. Ellipsoid radii, deficits, and
  colors with up to 255 digits are bit-identical. Other gradient stencils, Hessians, and signal derivatives differ
  by at most 4.3e-16 times the sum of the absolute weighted terms, the rounding scale of the weighted sum.
- Behavior change: Each option and record field has one name. These duplicate spellings are removed:
  `MappingResult.performance_measure` and `.physical_feasibility_measure` (use `performance` and
  `physical_feasibility`); `ContinuousVariableMapping.from_design_spaces(number_of_stencils=...)` (use
  `number_of_free_interpolation_nodes`, whose default is now the literal 1 instead of `None`); the `random_sample`
  backend mapping key `Like` (use `dtype`); the `latin_hypercube_sample` backend mapping key `Smooth` and its
  `"on"`/`"off"` values (use the Boolean `scramble`); `plot_ellipse_2d(rotation_angle=...)`
  (use `theta`); `plot_ellipsoid_3d(rotation_angle=...)` and a three-value positional `alpha` (use `alpha`, `beta`,
  `gamma`); `resolution` of `plot_ellipsoid_3d` and `plot_sphere_3d` (use `number_points`); the plot keys
  `RotationAngle`, `NumberPoints`, `FaceColor`, `EdgeColor`, `FaceAlpha`, `LineWidth`, and `LineStyle` (use the
  Python option or the Matplotlib property); and, for `colormap_viridis` and `colormap_cmocean` interpolation, the
  method `"spline"` (use `"cubic"`), the mapping key `kind` (use `method`), and the extrapolation value `"extrap"`
  (use SciPy's `"extrapolate"`). A removed keyword raises `TypeError`, a removed key or name raises `ValueError`,
  and a removed plot key reaches Matplotlib, which raises `AttributeError`. Each error names the spelling.
  Results are unchanged.
- Behavior change: `ellipse_2d`, `ellipsoid_3d`, `circle_2d`, and `sphere_3d` always return an `Ellipsoid`.
  Before, a parameter vector in the semi-axis or radius position, as in `ellipse_2d(samples, [cx, cy, a, b,
  theta])`, returned normalized squared radii instead. That call now raises `ValueError`.
  Use `ellipse_2d(center, semi_axes, theta).normalized_radius_squared(samples)`.
  Constructed geometry and radii are unchanged.
- Behavior change: `classification_evaluation_metrics` divides plain count sums. For example, precision is TP/(TP + FP),
  with TP and FP the true-positive and false-positive counts.
  The common scaling of the participating counts is removed. The supported domain is ordinary counts.
  A count sum that is not finite, such as 1e308 + 1e308, now raises `ValueError` that names the metric.
  Before, the scaled ratio was returned. Results in the domain are unchanged (relative difference at most 4e-16).
- Add one evaluator and mapping result contract to core. The public functions `coerce_evaluation`
  (`designopt.core.evaluation`) and `coerce_mapping_result` (`designopt.core.mapping`) are exported from `designopt.core`.
  `designopt.core.arrays.as_output_group` holds the shape rule that both apply to each returned output group.
  The point, sso, and surrogate packages use these functions instead of their own copies.
  The README section "Evaluator and mapping results" states the accepted forms and the shape rule.
  `DesignEvaluator` is now runtime-checkable: `isinstance` checks that an object has an `evaluate` attribute.
- Behavior change: An output group returned as an empty vector, such as `[]`, becomes an `(n, 0)` matrix: the group has no columns.
  This applies to `CallableMapping`, separate feasibility functions, `FixedVariableMapping`, `ContinuousVariableMapping`,
  and `SurrogateMapping` predictions. Before, it raised `ValueError` for two or more designs and gave shape `(0, 1)` for an empty batch.
- Behavior change: A mapping result tuple can have one entry, `(performance,)`. Before, it needed two or three entries.
  A mapping result that is an object and not array data, such as a `DesignEvaluation`, raises `TypeError` that names the accepted forms.
  Before, NumPy conversion raised `TypeError` or `ValueError`. Results for previously accepted mapping results are unchanged.
- Behavior change: Remove the module `designopt.core.protocols`. It only re-exported protocols.
  Import `BottomUpMapping`, `DesignEvaluator`, and `FunctionalDesignMapping` from `designopt.core`.
  Import `Predictor` from `designopt.core.mapping` and `ScoreFunction` from `designopt.core.evaluation`.
- Behavior change: `designopt.core.geometry` no longer re-exports grid and labeled-sample region functions.
  Import `DesignSpaceGridData` and `compute_design_space_grid_value` from `designopt.core.grid`.
  Import `boundary_samples`, `closest_points_with_different_labels`, `grow_positive_label_region`,
  `region_limit_line_search`, `select_max_distance`, and `sort_min_distance` from `designopt.core.regions`.
  `dir(designopt.core.geometry)` no longer lists these names.
- Behavior change: Merge `ResourceBudgetPolicy` and `WorkbookReadLimits` into one reader-limit type, `InputLimits`.
  Import it from `designopt.core`. Its module is `designopt.core.input_limits`.
  Remove the module `designopt.core.resources` and the export `designopt.core.io.WorkbookReadLimits`.
  `InputLimits` keeps these fields with unchanged defaults: `maximum_file_bytes`, `maximum_archive_members`,
  `maximum_archive_expanded_bytes`, `maximum_archive_compression_ratio`, `maximum_rows`, `maximum_columns`,
  `maximum_cells`, `maximum_string_length`, `maximum_literal_depth`, and `maximum_literal_elements`.
  `maximum_string_length` replaces `WorkbookReadLimits.maximum_cell_text_length`. Its default stays 1,000,000 characters.
  Workbook text-length errors now name `maximum_string_length`. The fields are keyword-only.
  Remove the fields that no reader enforced: `maximum_sheets`, `maximum_variables`, `maximum_pairs`, `maximum_samples`,
  `maximum_evaluations`, `maximum_figures`, `maximum_output_rows`, `maximum_output_bytes`,
  `maximum_memory_estimate_bytes`, and `maximum_wall_time_seconds`.
  Remove `require_at_most`, `estimate_allocation`, and `WorkbookReadLimits.from_policy`.
  `read_workbook_model_data` and `preflight_workbook_worksheets` accept only `InputLimits`.
  `parse_spreadsheet_value` renames `resource_policy` to `limits`.
  `RunArchive` and `save_diary_files` rename `resource_policy` to `input_limits`.
  `Resource Policy.json` keeps its name and keys and records the remaining fields.
  Results for accepted inputs are unchanged.
- Behavior change: Remove `ResourceBudgetPolicy` governance from numerical and plotting functions.
  These functions do not read untrusted input. File readers keep their limits.
  Remove the `resource_policy` parameter and the policy caps that it enforced.
  `compute_design_space_grid_value`, `gradient`, and `hessian` lose the evaluation and memory-estimate caps.
  `integrate_runge_kutta`, `select_max_distance`, `sort_min_distance`, and `grow_positive_label_region`
  lose the sample, evaluation, and memory-estimate caps.
  `random_sample`, `latin_hypercube_sample`, `full_factorial_sample`, and `point_hit_and_run_sample`
  lose the sample, evaluation, and memory-estimate caps.
  `ContinuousVariableMapping.from_design_spaces`, `prepare_distance_metric`, `colormap_viridis`, and `colormap_cmocean`
  lose the sample and memory-estimate caps.
  `plot_circle_2d`, `plot_ellipse_2d`, `plot_ellipsoid_3d`, and `plot_sphere_3d` lose the sample and memory-estimate caps.
  `save_gif_video_3d_azimuth_rotation` loses the memory-estimate cap for GIF frames.
  The default caps were 2,000,000 samples, 2,000,000 evaluations, and a 512 MiB memory estimate.
  These functions no longer raise `OverflowError` for these caps. Callers must not pass `resource_policy`.
  Method budgets stay, such as `max_iterations`, `n_initial_points`, `number_points`, and `maximum_frame_count`.
  Nearest-distance blocks use a fixed size of 1,024 rows. Block size does not change the distances.
  Results for inputs that were accepted before are unchanged.
- Explain local shell proposals, inferred derivative-step error balance, and failed figure-export window behavior.
  Preserve sampling, derivative, and export defaults.
- Supply workbook loaders for controlled lifecycle checks. Keep default loading and archive admission unchanged.
  Explain numerical test expectations and use explicit tolerances for copied floating-point evidence.

- Explain sign-dependent deficit weights, ray-transition assumptions, growth-distance norms, and linear-constraint scores.
  Correct the functional-design factory help. Document packaged palette inputs and remove its unused private file reader.
- Check workbook conversion and failed archive batches with controlled files. Keep lifecycle, ownership, and serialization checks.

- Explain numerical, mapping, sampling, input, and plotting contracts through their implemented behavior and mathematical assumptions.
  Preserve extension hooks and scientific defaults. Test observable values and ownership with failure-safe resource cleanup.

- Preserve declared configuration value types and report unknown instance state as unverifiable.
  Keep saved evidence independent of live model references.
- Stabilize finite differences, singleton grid spacing, and retained integration work on extreme finite values.
  Validate ellipsoid rotations before constructing geometry. Preserve supplied finite-difference coefficients.
- Limit workbook shared strings and inline text before materialization. Preserve positive integer color widths without overflowing powers.
  Export default Motion JPEG 2000 animations with the intended container format and codec.
- Count known extraction storage before surrogate boundary work. Keep bounded plotting choices explicit.
  Replace incidental formatting assertions with observable numerical and ownership checks.

- Add reusable deficit-conversion and scoring policies and public recursive value snapshots.
  Immutable array records prevent ordinary stored-value changes and compare exact values.
  They remain read-only after serialization, which saves objects as bytes, and restoration.
  Opaque metadata is retained without inspection or copying. Equality requires the same metadata object.
- Require one mapping response row per design and preserve the declared shapes of empty channels.
  Add an interface for consumers of functional designs.
  Require declared output dimensions when an empty batch uses per-row callback evaluation.
  Keep box interpolation finite for extreme finite bounds.
  Reject entry into an already active `RunArchive` and release its logging resources after exit.
- Expose optional derivative evaluation records and `DerivativePolicy`.
  Preserve declared shapes for empty batches and designs with zero dimensions.
  Diagnose unrepresentable perturbations and non-finite distances.
  Validate hit-and-run settings for empty batches and store independent option snapshots.
  Move grid evaluation to `core.grid` with an explicit supplied-function role and dictionary-like option mapping.
  Keep the public grid imports available through the geometry interface.
- Add file export through temporary files, with restoration after handled failures.
  Correct intermediate colors in Paul Tol's nightfall and iridescent palettes.
- Before workbook loading, check actual Extensible Markup Language (XML) cell extents and cached formula results.
  Enforce archive and worksheet limits. Preserve missing numeric values and reject complex model inputs.
  Expose reusable archive validators.
- Restore the independent distribution with the current implementation and tests.
- Establish `designopt.core` as the shared foundation package that can be installed independently.
- Publish the shared array aliases and conversion validators through `designopt.core.arrays`.
