# Changelog

## Unreleased

- Fix `box_volumes` raw-factor validation before broadcasting.
  Reject complex factors and invalid scalar factors even when the box batch is empty.
  Valid volume arithmetic and rounding remain unchanged.

- Performance: convex-hull facet scoring (`ConvexPolytope.classify` and `facet_deficits`,
  `is_in_convex_hull_with_facet_normal`, and hull facet offsets) loops over the coordinates for all facets of a block
  of query rows at once, instead of over facets and coordinates. Blocks hold about 65,536 differences (at least one query row). For
  row-major (C-ordered) query arrays, projections, rounding allowances, and error messages are bit-identical. The
  allowance now stores its products in row-major order before it sums them, so it no longer depends on the memory
  layout of the inputs; before, a column-major query array with 8 or more coordinates used another summation order,
  which could move a query within rounding distance of a facet across the boundary. The `uav_seed_search` example
  runs in about 7.5 s instead of about 26 s. (audit relevance review PERF-01)

- Fix: `clone_configuration` copies each field of a structured array that holds objects by the clone rules of plain
  containers. Before, such an array went through `snapshot_value`, which rebuilt a dictionary subclass in an object
  field as a read-only base mapping; a `CallableMapping` with that parameter then returned 2 instead of 20 after
  cloning. (audit relevance review PY-1)
- Behavior change: `read_workbook_model_data` gives NaN for every complex cell value that a supplied loader returns.
  Before, `numpy.complex64(1 + 2j)` became 1.0 with a `ComplexWarning`, while Python `complex` and
  `numpy.complex128` already gave NaN. (audit relevance review PY-6)

- Behavior change and performance: `DeficitConversionPolicy` validates and prepares every setting at construction. A lower
  limit of `+inf`, an upper limit of `-inf`, and two vector settings with different entry counts now raise `ValueError` when
  the policy is built, with the messages of `measure_to_deficit`; before, they raised at the first `convert`. Without
  `normalize_with_measure`, the automatic factors depend on the limits only, so the policy computes them once. `convert`
  then checks only the measures and their column count. Deficits, factors, and error messages do not change.
  `measure_to_deficit` uses the same prepared settings for one call.
- New: `box_volumes(lower, upper, factors=1.0)` measures many boxes at once, one per row, and equals `box_measure` with unit
  weights bit for bit for each box, also at range limits. Products of up to 512 fractions
  are formed before one binary split, because a power-of-two scale in the normal range leaves every rounding unchanged.
- New: `Box.contains(samples)` returns the inclusive membership of `Box.classify` without violation scores.
  It does not raise for a far point whose unit coordinate overflows.
- Behavior change: `bounding_boxes` tests each face projection with `Box`-style coordinate comparisons only.
  Results do not change; a far sample whose unused violation score is not finite no longer raises.
- Breaking behavior change and new option: `designopt.core.numdiff.gradient` and `hessian` default to relative steps,
  `h * max(abs(x), typical_x)`; the new `typical_x` defaults to 1.0. Before, the absolute default
  step rounded away from about `abs(x) = 1e8` (gradient) or `1e12` (Hessian) and raised `ValueError`. Steps for
  `abs(x) <= 1` do not change. Tradeoff: larger truncation error at large `abs(x)` when curvature does not grow with
  `x`; pass `use_relative_step_size=False` for the old default. (core-numerics:CNUM-01)
- New options: `gradient` and `hessian` take `lower_bound` and `upper_bound` (default `None`). A stencil that crosses
  a bound shifts to the side with more room (ties: upper side) and shrinks, with recomputed weights, so the callback
  never runs outside its domain; equal bounds fix a coordinate. Unbounded results do not change.
  (core-numerics:CNUM-02, point-gradient:PG06)
- Behavior change: `gradient` and `hessian` check the rounded stencil nodes before the callback:
  finite, distinct, and within `max(1e-6 * abs(offset), 32 * spacing(...))` of the nominal offsets. Before, a
  distorted absolute step returned a wrong slope without a signal. The relative default is not affected.
  (core-numerics:CNUM-03)
- Behavior change: `gradient`, `hessian`, `gradient_from_function_values`, and `signal_derivative` divide by the step
  once per derivative order instead of by the step product. Representable derivatives with tiny steps no longer raise
  `ValueError`. Results change at most in the last bit. (core-numerics:CNUM-04)
- Behavior change: `gradient` and `hessian` evaluate every stencil node with a nonzero weight, and each weight vector
  must satisfy its moment equations within `1e-6`. Before, tiny far weights were dropped, which gave a wrong slope for
  the offsets `(0, 1, 1e8)`. Cost: one more row per tiny far weight. The default stencil does not change.
  (core-numerics:CNUM-05)
- Behavior change: `designopt.core.numdiff.gradient` and `hessian` no longer solve and check the weights of the
  requested stencil before fitting. Only the fitted stencils are checked.
  A call whose coordinates are all fixed, or an empty batch, with an unusable requested stencil (for example a Hessian
  with `relative_points=(0, 1)` and equal bounds) now returns zero derivatives instead of raising `ValueError`. The
  inferred default step uses the requested first-derivative weights without a moment check, so it does not change.
  The ill-conditioning `RuntimeWarning` now comes from the
  fitted stencils only, once per distinct stencil and call; an unshifted unusable stencil with a free coordinate still
  raises before the callback. (R2-006, core-numerics:CNUM-02, CNUM-03)
- Documentation: the `signal_derivative` docstring and the core README state the exact coordinate tolerance, the real
  value domain, and the subtraction of the derivative-sample value. (core-numerics:CNUM-06, CNUM-07, CNUM-08)
- Behavior change: `signal_derivative` subtracts the value at the derivative sample before the weighted sum, and the
  generated-weight paths of `gradient` and `hessian` always subtract the first stencil response. Before, the
  subtraction depended on a weight-sum test. Results change at the rounding level. (core-numerics:CNUM-07)
- Documentation: the `gradient` notes state that the base point is evaluated only for a stencil with a nonzero weight
  at offset zero, so a central gradient evaluates `2 * n_dimensions` rows per sample.
  (R2-005, core-numerics:CNUM-02)
- Behavior change: `integrate_runge_kutta` scales each tableau coefficient by `h` before it weights a stage
  derivative, so finite steps no longer overflow in the unscaled sum. Trajectories change in the last
  bit. (core-numerics:CNUM-09)
- New options and class: `low_pass_filter_first_order` and `derivative_with_low_pass_filter` take
  `time_constant_policy` (`"clamp"` default or `"error"`), `initial_value` or `initial_derivative`, `continuation`,
  and `return_state`; `FilterState` records the last sample. Defaults give the former results. (core-geometry:CG-12)
- Behavior change: the low-pass, derivative, and Spencer filters use an overflow-safe operation order and raise `ValueError`
  for a nonfinite output. Before, the low-pass filter formed `2 * tau`, which overflowed, and Spencer smoothing of a
  constant `1e307` returned NaN. Ordinary results change at the rounding level. (core-geometry:CG-13)
- Behavior change: the startup derivative of `derivative_with_low_pass_filter` subtracts the first sample value before
  its fit. Before, `1e15 + [0, 1, 4, 9]` gave `-1/3` instead of 0. (core-geometry:CG-14)
- Behavior change and new option: `ConvexPolytope.classify` returns the largest facet deficit, tolerance included, so
  a nonpositive score means inside; before, an accepted point could score `+0.0707`. Labels do not change. A nonfinite
  facet projection or automatic tolerance raises `ValueError` instead of a NaN score. Projections add coordinates in
  order, so a stored point keeps the projection that placed its plane. Breaking:
  `find_convex_hull_facet_normal_inside` returns a fifth element `facet_offsets`, and
  `is_in_convex_hull_with_facet_normal` accepts `facet_offset=None` (default: no shift). (core-geometry:CG-01)
- Behavior change: `ConvexPolytope.facet_deficits`, `ConvexPolytope.classify`, and
  `is_in_convex_hull_with_facet_normal` with an explicit `tolerance` no longer form or check the automatic rounding
  allowance. Before, they raised `ValueError` when that unused allowance was not finite, for example for facet
  references `2e308` apart or an overflowing `|q - p| @ |n|`, and the message named the projection. Now a finite
  deficit returns its label. With an omitted tolerance, a
  non-finite allowance raises a separate `ValueError` that names the rounding allowance and suggests rescaling or an
  explicit tolerance. The hull extent is computed without an overflow `RuntimeWarning`. `ConvexPolytope` construction
  and `find_convex_hull_facet_normal_inside` skip the unused allowance work; their results do not change. The default
  automatic tolerance does not change. (R2-004, core-geometry:CG-01)
- Behavior change: `find_facet_reference_point_normal` scales each facet edge before its norm and rank test, so valid
  anisotropic facets and edges near `1e200` get a unit normal instead of a degenerate-facet error. Facet and hull
  centers use `sum(x / n)`, which stays finite near the float64 limit. Ordinary results change at the rounding level.
  (core-geometry:CG-02)
- New option and method: `is_in_convex_hull_with_facet_normal` accepts `variant_score_policy` (default
  `DeficitScoringPolicy()`), and `ConvexPolytope.facet_deficits` returns the sample-by-facet deficit matrix.
  Default scores do not change. (core-geometry:CG-03)
- New function: `designopt.core.geometry.box_measure` multiplies side-length ratios by binary fractions and exponents,
  so intermediate products cannot overflow or underflow. `Box.measure` uses it: compensating sides such as
  `[1e-200, 1e-200, 1e200, 1e200]` give 1 instead of 0. Ordinary boxes give bitwise equal measures.
  (core-geometry:CG-04)
- Behavior change: `Box.unit_coordinates` scales opposite-sign dimensions by their largest bound magnitude, and
  `grow_box` grows in unit coordinates of the design space. Boxes whose side length overflows now work. Ordinary
  results change at the rounding level, so seeded SSO results can move by one rounding unit.
  (core-geometry:CG-05)
- Breaking change: `degenerate_distance_policy` is removed from the distance functions. A singular or ill-conditioned
  covariance (reciprocal condition at most `100 * eps`) raises `ValueError`; choose an explicit metric
  such as `"euclidean"`. `V` reaches only `"seuclidean"` and `VI` only `"mahalanobis"`, and `boundary_samples` gains
  `distance_options` for one shared statistic list. Well-conditioned results do not change. (core-geometry:CG-07)
- Behavior change: `region_limit_line_search` raises `ValueError` for a nonfinite face distance, step, or ray point;
  before, a tiny direction returned the step `inf`. Bracketing no longer overflows for large `max_iterations`, and
  bisection stops at a representable bracket. Default results do not change. (core-geometry:CG-08)
- New options: `random_sample` and `latin_hypercube_sample` accept `max_proposals` (a hard total of proposed rows;
  `RuntimeError` when spent), and `HitAndRunOptions` accepts `max_steps` (checked before the chain starts).
  The default `None` sets no limit. (core-geometry:CG-09)
- Breaking change: `designopt.core.regions.grow_positive_label_region` is removed. No maintained code called it.
  Grow candidate regions with their `expanded` methods. (core-geometry:CG-16)
- Breaking change: `designopt.core.geometry.find_triangulation_facets` is removed.
  Count sorted facets with `numpy.unique(..., axis=0, return_counts=True)`. (core-geometry:CG-17)
- New options: `SurrogateMapping` accepts `performance_trusted_range` and `feasibility_trusted_range`, `(2, n)` design
  boxes. Rows outside a box are not predicted and get `+inf` in every measure column; `SurrogateMappingOutput` gains
  the skipped-prediction masks. Before, a model that failed outside its training range stopped the whole evaluation.
  The default predicts every row. (evaluation-mapping:EM-05)
- Fix (behavior change): the `"worst-case"` and `"max"` scorers of `deficit_to_label_score` and `DeficitScoringPolicy`
  divide satisfying margins by their weights, as `measure_to_deficit` does. Before, a heavier satisfied
  requirement looked safer; the margins `[-0.5, -1]` with weights `[2, 1]` now score `-0.25` instead of `-1`.
  Violating rows and the default scores do not change. (evaluation-mapping:EM-01)
- Behavior change: `ContinuousVariableMapping.from_design_spaces` accepts an equal-endpoint domain for one free node,
  at that endpoint; two or more nodes there raise `ValueError`. (evaluation-mapping:EM-04)
- New functions: `designopt.core.plotting.marching_tetrahedra` and `crosses_level` extract a level set of a 3-D grid
  score, exactly on the plane of an affine score. They moved from the private `designopt.surrogate.plotting_geometry`
  module, so SSO plots can use them. Results do not change. (xray-projection:XRP-08)
- Breaking interface change: the count-based `classification_evaluation_metrics` returns nine values. After the
  first five come balanced accuracy, the false-positive and false-negative rates, and the Matthews correlation
  coefficient. Code that unpacks five values must take the first five. (surrogate-learning:SL-21)
- Dependencies: the Pillow requirement is now `pillow>=10.1,<14`, so Pillow 13 is allowed. The workspace lock
  uses Pillow 13.0.0, because Pillow 12.3.0 has published security advisories (fixed in 13.0.0). The lower
  bound is unchanged.
- New function: `designopt.core.validation.validate_integer(value, name, *, minimum=None)` checks one integer
  control, such as a count, a work limit, or a seed, and returns it as a built-in `int`. A Python or NumPy integer is
  valid. A Boolean, a float (also a whole-number float such as `3.0`), text, or `None` raises `TypeError`. An integer
  below `minimum` raises `ValueError`. The core, point, sso, and surrogate packages now call it instead of separate
  private copies whose error types disagreed.
- Behavior change: a count of the wrong type now raises `TypeError` instead of `ValueError` in `random_sample`,
  `latin_hypercube_sample`, `full_factorial_sample`, and `point_hit_and_run_sample` (`n_sample`, `max_iterations`),
  `LatinHypercubeBackendOptions` (`iterations`), `colormap_viridis` and `colormap_cmocean` (`number_levels`),
  `convert_base10hexcode_to_rgb` (`number_digits`), and `plot_circle_2d`, `plot_ellipse_2d`, `plot_ellipsoid_3d`,
  and `plot_sphere_3d` (`number_points`). A value below the minimum still raises `ValueError`. The samplers and
  `LatinHypercubeBackendOptions` now accept NumPy integer counts, such as `np.int64(4)`; before, they raised
  `ValueError`. Error messages state the requirement and the received type or value.
- Behavior change: `is_valid_component_index` and `is_valid_design_box` accept only a Python or NumPy integer as
  `n_dimension`. A whole-number float such as `2.0` or a zero-dimensional array now gives the result `False` with the
  message `n_dimension must be a nonnegative integer`. Before, the predicates accepted it as the equal integer.
- Typing: the array inputs of the geometry plot functions and of `convert_base10hexcode_to_rgb` are annotated
  `numpy.typing.ArrayLike` instead of `object`. Calls are unchanged.
- Import time: `designopt.core.sampling` imports SciPy's quasi-Monte Carlo module, `scipy.stats.qmc`, inside the
  Latin-hypercube sampler at its first call, instead of at module import. Importing the module therefore no longer
  loads `scipy.stats` (about 0.5 s on the development machine). Every import of `designopt.sso` reaches this module
  through `copy_generator`, so it gains the same saving. Samples are unchanged. The core root is unchanged.
- New option: `random_sample`, `latin_hypercube_sample`, and `point_hit_and_run_sample` accept an integer seed or
  `None` for their required keyword `rng`, as well as a NumPy `Generator`. `numpy.random.default_rng` converts the
  value, so one seed gives one reproducible sample and `None` draws fresh operating-system entropy. A supplied
  Generator is used directly, as before, so its draws are unchanged. This is the one random-generator contract of
  every DesignOpt package: the name `rng` and the type `Generator | int | None`.
- New function: `designopt.core.sampling.copy_generator(generator)` returns an independent full copy of a NumPy
  `Generator`: an equal bit state and an equal, separate seed sequence. SciPy quasi-Monte Carlo samplers, such as
  the Latin-hypercube sampler, spawn child generators from the seed sequence, so a replay of their draws needs both
  parts. `copy.deepcopy` keeps the seed sequence only with NumPy 2.0 and later; NumPy 1.26 gives the copy a new
  seed sequence from fresh entropy, so a spawning sampler draws different values from the copy. A generator without
  a seed sequence, such as `Generator(Philox(key=42))` or a legacy-seeded MT19937, gives a copy without one, so a
  spawning sampler fails for the copy as it fails for the source. Another seed source, such as a user-defined
  `ISeedSequence`, raises `TypeError`.
- New option: `measure_to_deficit` and `DeficitConversionPolicy` take `reject_positive_infinity` (default `False`).
  With `True`, every measure of `+inf` gives a deficit of `+inf`, whatever the limits of its column, so
  `DesignEvaluation.model_rejected` reports the design. The default keeps the limit-only rule: `+inf`
  satisfies a lower-only limit and gives `-inf` in a column without active limits. The sso mapping evaluator and the
  surrogate uncertainty validators patched their deficits after the conversion to get the rejection rule; they now
  set this option, with the same labels and scores.
- Behavior change: `CallableMapping` and `SurrogateMapping` are frozen. Assigning a field after construction raises
  `dataclasses.FrozenInstanceError`. Before, an assignment could bypass the construction checks, so `response` checked
  the parameter mode again at every call; it no longer does. `CallableMapping` stores `parameter_mode` and
  `feasibility_parameter_mode` in lower case, so `"Single"` is stored as `"single"`; the calls are unchanged. A frozen
  `CallableMapping` compares by fields and is therefore hashable when every field is hashable. Neither adapter copies
  its functions, models, or parameter objects. When the system function supplies the feasibility group, or no
  feasibility source is configured, `CallableMapping.response` returns the converted system result itself instead of
  an equal copy.
- Removal: `parse_spreadsheet_value` takes only `limits: InputLimits | None`. The keywords `maximum_text_length`,
  `maximum_nesting_depth`, and `maximum_elements` are removed; set `maximum_string_length`, `maximum_literal_depth`,
  and `maximum_literal_elements` of `InputLimits` instead. `None` uses `InputLimits()`, whose values equal the
  removed keyword defaults. Behavior change: limits raised above the defaults now apply as given. Before, the parser
  used the smaller of each `InputLimits` field and the keyword default, so a raised limit stayed capped at 1,000,000
  characters, depth 32, or 100,000 elements.
- Removal: `DerivativePolicy` moved to `designopt.point.differentiation` and is exported from `designopt.point`.
  `designopt.core` and `designopt.core.numdiff` no longer provide it. Only point methods use its relative steps; the
  core `gradient` and `hessian` functions keep their own step controls.
- Removal: `save_print_figure` no longer takes `renderer`, `content_type`, `page_layout`, `paper_position_mode`,
  `eps_level`, `eps_preview`, or `eps_color_space`, and no longer accepts the format `eps-b&w`. Every non-default
  value of these controls raised `ValueError`, because Matplotlib cannot implement it, and the defaults had no
  effect. A removed keyword now raises `TypeError`; `eps-b&w` raises `ValueError` as an unsupported format.
- Documentation: `latin_hypercube_sample` states that SciPy spawns a child generator from the seed sequence of `rng`.
  The bit state of `rng` does not change, so replay needs a full copy of the generator, made with the new
  `copy_generator(rng)`. Before, the docstring said that the call advances the generator.
  `low_pass_filter_first_order` and `derivative_with_low_pass_filter` state that the time-constant clamp replaces a
  smaller requested value and prevents a sign-alternating homogeneous transient (the part of the output set by the
  initial value); the trapezoidal recurrence is stable without it.
  Before, the docstring gave numerical stability as the reason. `ConvexPolytope` states that its construction checks
  are local, so a caller must supply the complete facet set.
- `hessian` compares the weights of each derivative order with that order's own largest weight before it leaves an
  offset out of the evaluation set, as `gradient` already did. Before, the comparison scale had a floor of one. A
  scaled stencil such as `(-1e8, 0, 1e8)` with step `1e-8` therefore lost its center second-derivative weight
  `-2e-16`. For the channels 1, `x**2`, and `1 + x**2` at 0 it returned the curvatures 2, 2, 4 instead of 0, 2, 2.
  An offset is now left out only if the remaining weights still satisfy every moment equation of the stencil within
  rounding; otherwise every offset is evaluated. A moment equation states that the weights differentiate a
  polynomial `x**k` exactly. For example, the stencil `(-1, 0, 1, 1e5)` now keeps its far offset, so with step 1 the
  slope of `x**2` at 0 is 0 instead of `1e-5`. Stencils whose weights are not tiny, such as the default `(-1, 0, 1)`,
  keep the same evaluation points and values.
- `clone_configuration` copies only the exact container types that `capture_configuration` reads: `dict`, `list`,
  `tuple`, `types.MappingProxyType`, the core read-only mapping, and plain `numpy.ndarray`. Each copy keeps its
  concrete type. An object array copies each element by the same rules; before, its dictionaries became the core
  read-only mapping and its lists became tuples, so the clone's capture differed from the original's. Every other
  value is borrowed, including subclasses of these types, sets, and bytearrays. Before,
  `isinstance` checks rebuilt subclasses as base containers. A dictionary subclass that returned ten times its stored
  gain 2 gave the response 20 before cloning and 2 after; a named tuple became a plain tuple without its fields; a
  `MappingProxyType` became the core read-only mapping. X-Ray computes on a cloned domain, so it could compute with a
  changed model and then reject its own result as stale. Sets are no longer converted to frozensets, and bytearrays
  no longer to bytes.
- `create_run_directory`, and therefore `RunArchive` entry and `save_diary_files`, create `RESULTS` and
  `RESULTS/<folder_name>` one level at a time. Each level must be an ordinary directory; a symbolic link or a
  Windows junction raises `ValueError` that names the level before anything is written through it, also when the
  link target is missing. Before, a
  `RESULTS` junction or symbolic link to a folder outside the root received the run directory there. A failed entry
  then raised `RuntimeError: refusing to clean a failed run directory outside RESULTS`, which hid the original error
  and left a stray directory outside the root. A link in the root path itself is still accepted.
- `point_hit_and_run_sample` draws the ray directions of its initial line scans over the free coordinates only, as
  its chain transitions already did. Before, a box with a fixed coordinate gave every scan ray a direction component
  along that coordinate and therefore a zero ray length, so the scan never left its start point. Seeded results for
  boxes without fixed coordinates are unchanged. For a box with fixed coordinates, the scan draws fewer normal
  variates, so later draws of a seeded run change. A box whose coordinates are all fixed raises the same
  `RuntimeError` without scanning, because its only point was already tested.
- `snapshot_value` and the immutable records copy the object fields of a structured NumPy array. Before, a field
  value such as a list stayed shared with the caller's array, so a later change to that list changed the snapshot.
- Behavior change: `RequirementSpace.parse`, `requirement_space_labels`, `RungeKuttaMethod.parse`,
  `integrate_runge_kutta`, and `region_limit_line_search` raise `TypeError` when an option name is not a string,
  such as `3` or `None`. Before, they raised `AttributeError` from `casefold`.
- Typing: `BottomUpMapping.response` and `FunctionalDesignMapping.response` return the new type alias
  `MappingResponse`, and `DesignEvaluator.evaluate` returns the new type alias `EvaluationResponse`. Both are exported
  from `designopt.core`. They name the forms that `coerce_mapping_result` and `coerce_evaluation` accept: the record,
  the tuple, and, for a mapping, a bare performance array. Before, the protocols named only `MappingResult` and
  `DesignEvaluation`, so a type checker rejected adapters that return the documented tuple or array forms. Code that
  reads the result of a protocol-typed object converts it with `coerce_mapping_result` or `coerce_evaluation`. The
  `DesignEvaluator` docstring no longer lists the attribute-object form, which `coerce_evaluation` still accepts.
  Runtime behavior is unchanged.
- Behavior change: `measure_to_deficit`, and therefore `DeficitConversionPolicy.convert`, raises `ValueError` for a
  lower limit of `+inf` or an upper limit of `-inf`. No measure satisfies such a limit, so it is a configuration
  error. Before, the conversion returned positive-infinity deficits, so `DesignEvaluation.model_rejected` labeled
  every design as rejected by the model, and X-Ray cleared the violated requirement of every such row. An absent
  limit remains NaN, `-inf` for a lower limit, or `+inf` for an upper limit.
- Behavior change: the package requires SciPy 1.12 or later (`scipy>=1.12,<2`) instead of 1.11.4. SciPy 1.12 also passes
  the `intermediate_result` record to `differential_evolution` callbacks, so the point SciPy adapters can record
  backend observations without extra objective calls.
- Packaging: the wheel and sdist builds ignore `.gitignore` (`[tool.hatch.build] ignore-vcs = true`). The explicit
  package list defines the build inputs, so a subpackage named like an ignored folder (for example `lib/`) can no
  longer drop out of the archives silently.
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
- Behavior change, partly reverted by core-geometry:CG-04 and CG-05: `Box.measure`, `Box.unit_coordinates`, and
  `grow_box` used their plain formulas with the side length `upper - lower`, and a side length that overflowed raised
  `ValueError`. CG-04 and CG-05 restore range-safe forms: `box_measure` multiplies side-length
  ratios, and unit coordinates and growth scale opposite-sign dimensions. So `Box([-1e308], [1e308])` again gives the
  unit coordinate 0.5 for the point 0, finite growth, and box membership. A measure outside the float64 range still
  raises `ValueError`; before this change, it returned infinity. `Box.lengths` still returns an infinite side length,
  and `Box.interpolate` keeps its convex combination.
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
  - `gradient`, `hessian`, `gradient_from_function_values`, and `signal_derivative` raise when a derivative is not
    finite. Before, steps such as 1e155 in a Hessian returned rescued values, and a derivative outside the float64
    range raised `OverflowError`. Their step check is the stencil-node check of core-numerics:CNUM-03, and they divide
    by each step in turn (core-numerics:CNUM-04); an earlier check of the step product is removed.
  - `Ellipsoid.normalized_radius_squared` and `classify` raise when a squared normalized radius is not finite, for
    example when `x - center` overflows. Before, an overflowing offset gave a rescued radius and an overflowing
    square gave infinity. `Ellipsoid.quadratic_form` raises `ValueError` instead of `OverflowError`.
  - `measure_to_deficit` raises when `measure - limit` overflows. Before, halved operands gave a finite deficit.
  - `convert_base10hexcode_to_rgb` raises for `number_digits` above 255. Before, it returned values near zero.
  The constant subtraction stays; it is unconditional since core-numerics:CNUM-07. In-domain results are unchanged:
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
  Import `boundary_samples`, `closest_points_with_different_labels`, `region_limit_line_search`,
  `select_max_distance`, and `sort_min_distance` from `designopt.core.regions` (`grow_positive_label_region` is
  removed, core-geometry:CG-16).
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
  `integrate_runge_kutta`, `select_max_distance`, and `sort_min_distance` lose the sample, evaluation, and
  memory-estimate caps.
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
