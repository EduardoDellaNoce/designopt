# designopt-sso

This package provides DesignOpt Solution Space Optimization (SSO), product-family design, and Box X-Ray computation.
SSO searches for acceptable design regions using random samples, growth, and trimming.
Product-family design groups variants that can share a verified component design.
Box X-Ray displays two selected variables and sampled requirement results.
Install and version it independently. Use the existing `designopt.sso` Python imports.

After publication, install it with `python -m pip install designopt-sso`.
In the source workspace, use `uv sync --package designopt-sso`.
For the complete package family, including X-Ray and optional workbook and palette support, install `designopt`.

See the [workspace documentation](../../README.md) for development and release procedures.

## Multifidelity layouts and calibration decisions

`MultiFidelityEvaluator` reconciles known child requirement layouts before selecting expensive model rows.
`EvaluationSchema` declares effective performance and physical widths, including any final prediction-validity column.
Indices are zero-based. `None` means an unknown declaration; zero means a known absent response group.
`FastForwardEvaluator.get_channel_schema()` reads model training widths without predicting query rows.
For opaque callables, pass `low_schema` and `high_schema` explicitly.

If only one child has a validity column, the other receives a neutral `-Inf` column.
This keeps column meanings stable for low-only, high-only, mixed, and known empty batches.
An empty declared batch requires no model or decision callback work.
Observed widths and explicit metadata roles must agree with known declarations.
Combined metadata retains ordinary raw deficits separately from validity requirements.
Unused high-fidelity metadata remains `None`.

Pass calibration statuses to `score_threshold_decision` through `performance_calibration_status` and `physical_calibration_status`.
An unavailable threshold without a status disables that group.
`NoErrorsObserved` uses the conservative policy by default and selects every row for high-fidelity evaluation.
An empirical no-error policy requires a separately chosen explicit score interval.
`InsufficientEvidence` also selects every row. `ObservedErrors` requires its calibrated interval.
No observed error does not establish accuracy for untested designs.

## Shared-design searches and work limits

Grouping functions bind `SearchCache` to the region geometry, finder, score, solver, and constraints.
Reuse verified shared designs and failures supported by an infeasibility proof.
A bounded search that finds no design remains unresolved and can be retried.
A cache stores verified results for later reuse.
Reusing a completed solve for the same canonical group or assignment key is memoization.
Stored infeasibility proofs also support pruning larger groups.
A revision signal reports a change to the underlying problem.
If caller-supplied functions or regions change without a revision signal, call `cache.reset()`.
The cache cannot detect internal state changes that have no observable revision.

Common-design refinement and continuous family optimization keep an established feasible candidate when a solver proposal is invalid or worse.
They recompute accepted costs with the objective function.
The best verified design retained so far is the incumbent.
This preserves verified designs instead of treating every solver return as a new valid result.
A shared design, also called a witness, lies inside every region in its group.

Exhaustive box and component family optimizers accept `evaluation_budget`, `result_budget`, and `cancellation_function`.
These limits apply across assignments and components in one operation.
`evaluation_budget` limits assignment subproblems; `result_budget` limits retained assignment results.
`cancellation_function` is a caller-supplied function checked between assignments.
The optimizer checks them between subproblems. They do not limit calls inside a continuous solver.
If a work limit or cancellation function is set, the optimizer can return partial results without generating all assignments first.
Each `ExhaustiveFamilyResult` reports `complete` and `stop_reason` and retains useful verified candidates.
Partial results do not save enough internal search state to resume at the stopping point.

For complete execution, `maximum_schemes` checks the required assignment count before work starts and rejects an excessive count.
For partial execution, it also limits assignments during the operation.
These rules prevent construction of an unexpectedly large complete assignment set.

Draw proposals and keep only points inside the required regions. This is rejection sampling.
Rejection samplers request only the remaining rows and unused proposal allowance.
For both all-feasible and individual-feasible sampling, `maximum_evaluations` limits all generated proposals in the operation.
The count includes fresh rows used to fill padding.
Independent component sampling also accepts `maximum_evaluations_per_component`.
If completing optional padding would exceed a limit, retain less padding.

## Candidate geometry

Before geometry is generated, a bounded candidate classifies designs within its domain or explicit initial proposal envelope.
This envelope is the box used to generate trial points.
An undefined region measure remains unavailable as `None`.
`BoundingBoxRegion.initialize_from_box` generates box geometry and evidence immediately, so its measure is available.
`generate_candidate_space` replaces geometry and retained evidence. `update_candidate_space` adds evidence to the existing definition.
Expansion grows the proposal envelope within the design domain, including an envelope initialized from a point.

Component optimization accepts planar, corner, bounding-box, and convex-hull candidate regions.
Analytical regions support controlled test examples using a caller-supplied score function. They do not support expansion or update operations.
If `consider_sampling_box=False`, the analytical score alone determines membership, including outside the declared bounds.
A read-only outer domain bounds all supported candidate growth.
Retained labels and geometry determine membership within that domain.

Planar membership uses one rounding tolerance for each query row and each plane.
It derives this tolerance from that projection's products.
Changing physical units or adding a distant query row cannot relax another row's plane test.
An explicit `distance_to_plane_tolerance` still uses projected plane coordinates.

`PlanarRegion.convex_hull` reconstructs vertices in unit-box coordinates.
Its `tolerance` applies to normalized planes. Box boundaries use a separate machine-precision tolerance.
`fixed_variables` contains one value per coordinate; NaN marks free coordinates.
Returned vertices contain only those free coordinates.
Before enumerating intersections, reconstruction removes cuts satisfied throughout the proposal box.
This proof prevents irrelevant cuts from exhausting the intersection allowance.
Scaled arithmetic supports finite bounds whose physical width overflows.
If arithmetic cannot preserve a projection, reconstruction reports that limitation.

Use `convex_hull_evidence` to obtain vertices, facets, measure, `complete`, and `status` together.
A completed empty region has empty arrays and zero measure.
Unavailable geometry has `None` arrays and measure, with `work-limit` or `arithmetic-unavailable` status.
Direct `convex_hull` queries raise `GeometryUnavailableError` for these limits.
Argument validation errors remain errors in both methods.

Fitted hulls store physical facet equations, even when `normalize_variables=True` fits in unit-domain coordinates.
Subnormal widths can require unrepresentable physical coefficients.
Such fits raise `GeometryUnavailableError` with `arithmetic-unavailable` status.
Changing the coefficient scale would also change an explicit absolute facet tolerance.

Corner redundancy proofs check cell interiors and boundary faces in an anchor partition.
Membership is constant within each partition piece, so one representative suffices for each piece.
If `redundancy_maximum_cells` is insufficient, the detailed proof retains every cut presented to it.
`redundancy_batch_size` controls the number of representatives processed together.
Planar detailed pruning instead uses bounded linear programs.
Its legacy anchor selector and batch-size control are inactive.
Finite evidence alone cannot certify either kind of geometric redundancy.
Corner `detach_tolerance` is a separate optional anchor-alignment operation.
Positive values can change geometry; the default zero disables alignment.

## Trimming and candidate selection

Each region owns its proposal options and interprets its selected proposal descriptions.
Box and hull regions use planar proposal masks, then refit the merged inside evidence.
They do not store the proposed plane equations as additional cuts.
Planar and corner regions add selected cuts and recompute membership from the combined geometry.
These geometric decisions define membership between sampled rows.

Default component cut ranking first preserves full-product designs that are both acceptable and useful.
It then prioritizes excluded-design removal, followed by component-local removal and retention counts.
A design belongs to the full product only when it belongs to every component region.
These joint counts explain why a locally attractive cut may lose to another component's proposal.

For an exact ranking tie, compare normalized geometry in declared variable order.
The comparison key starts with interleaved lower and upper endpoints.
It then uses sorted distinct convex vertices or merged exposed faces aligned with coordinate axes.
Equivalent redundant descriptions produce the same key. Separators distinguish component boundary descriptions.
If a geometry limit prevents resolving an exact ranking tie, retain the first equally ranked candidate.
`ComponentTrimResult.geometry_tie_evidence` records the unavailable comparison reason.
Box trimming maximizes its configured finite measure and uses the same endpoint rule for exact measure ties.
Ascending and descending score orders preserve input order when scores are equal.
Positive-infinity requirement-rejection scores sort after finite scores ascending and before them descending.
NaN and negative-infinity ordinary ranking scores remain invalid.

Consolidation accepts a sufficiently pure candidate before trimming.
Useful shape rows support intermediate construction.
Leanness means removing geometry unsupported by kept evaluated samples.
Final and per-iteration leanness remove this geometry while preserving jointly viable evaluated rows.
If an iteration rolls back, it retains evidence from the accepted candidate.

## Convergence and stopping

Exploration convergence requires `exploration_purity`, which defaults to 0.95.
It also requires normalized geometry change no greater than `exploration_geometry_tolerance`, which defaults to 0.01.
Purity is the fraction of evaluated designs labeled acceptable.

For convex geometry, change uses symmetric L-infinity Hausdorff distance between the convex sets.
This distance measures the largest normalized coordinate displacement needed to reach the other set in either direction.
It includes cut changes and translations.
Corner geometry compares normalized exposed faces.
If their connections or arrangement change, the comparison conservatively reports change as one.
Coordinates in the comparison representation are rounded to twelve decimals.
Geometry reconstruction defaults to a limit of 100000 partition points, box vertices, or planar intersection candidates.
Stored fitted-hull vertices require no enumeration under that cap.
`GeometryWorkPolicy` also accepts optional `maximum_linear_programs` and `maximum_work_bytes` limits for convex comparisons.
Both default to `None`, which preserves the full comparison.
The byte estimate covers owned numeric arrays and excludes SciPy solver workspace.
Explicit positive configured membership tolerance on fitted hulls or cut planar regions makes nominal-boundary comparison unavailable.
Its status is `membership-tolerance`; default and explicit zero tolerance retain nominal geometry comparisons.
The nominal boundary cannot certify the larger set accepted by a positive tolerance.
An unavailable exploration comparison cannot certify convergence.
The optimizer retains its candidate and records `geometry_evidence` in component iteration records.
It can continue sampling within the remaining iteration and evaluation allowances.
Box-to-box comparison uses analytical endpoint differences and requires no vertex enumeration.
Unsupported analytical or custom comparisons raise an error.

`maximum_function_evaluations` limits evaluated sample rows across exploration and consolidation.
`maximum_exploration_evaluations` and `maximum_consolidation_evaluations` add phase-specific limits.
A complete iteration must fit its remaining allowance. Padding and shape rows are not evaluated.
`maximum_trimming_passes` limits each trimming search.
`maximum_shape_samples` checks constructed shape rows before sampling and defaults to 100000.
These controls do not limit every solver operation or total elapsed time.

Zero growth and zero geometry tolerance are supported.
If purity endpoints would cause division by zero during growth adaptation, set `adaptive_growth=False`.
Growth adaptation uses ratios of observed and target purity or rejected volume.
The endpoint restriction follows from those denominators.

## Results and unavailable data

`BoxTrimResult` reports the selected box and measure, `passes_completed`, `search_complete`, and `residual_exclusions`.
Unpacking it yields the box and measure.
`ComponentTrimResult` reports the corresponding component search data.
`trimming_geometry_evidence` retains proposal or application failures that prevent a complete trimming search.
Arithmetic or uncertifiable membership yields `GEOMETRY_UNAVAILABLE`; exclusively resource-limited evidence yields `WORK_LIMIT`.
The optimizer retains its safe current regions and does not label an incomplete trimming search converged.
Iteration records retain these values when available.
Caller-supplied functions may omit search-work data as `None`.
The returned geometry determines residual exclusions, independently of missing diagnostics from a caller-supplied function.

Termination reasons and sampled purity describe observed work and stopping.
They do not prove feasibility at unsampled designs.
`final_measure` measures the returned geometry after final leanness, independently of the sampled before-and-after history.
Unknown final geometry remains unavailable.
`final_geometry_evidence` separately reports each returned component's boundary reconstruction status.
An unavailable boundary reconstruction can coexist with an available Monte Carlo measure estimate.
Neither a missing comparison nor a missing measure is replaced by numeric zero.
Undefined normalization is `NaN`.
Consolidation growth is `None` in iteration records and `NaN` in numeric metric series.

Planar and corner `estimate_measure` methods return the value, sample count, evaluations, seed, cache status, and estimated standard error.
Uniformly sample the proposal box and scale its volume by the observed inside fraction.
This is Monte Carlo estimation.
Each read-only geometry stores its own reusable estimates.
Reusing an estimate for the same sample-count and seed key is memoization.
Changing the requested sample count or seed refines the estimate independently of the configured scalar `measure` property.
Estimates use a local random generator and default to a 100000-row limit.
They leave the optimizer's or caller's generator unchanged.
The standard error estimates sampling uncertainty. It does not prove feasibility.

## Custom callbacks

A function supplied for the workflow to call is a callback.
A custom evaluated sampler must return the requested number of finite real rows inside the active candidate.
A custom function receives documented inputs and must return results with the documented shapes and values.
A custom trimmer must return a finite nonnegative measure and contained, supported geometry.
Convex containment checks use linear programming with normalized feasibility tolerance 1e-9.
Corner containment checks use an exact bounded cell-and-face partition.
Containment checks between corner and convex results from custom functions are unsupported. Contained component subdomains are supported.

Default shape rows come from retained region definitions.
A caller-supplied shape sampler can also run on the first enabled iteration.
It must respect the active proposal bounds and shape-row limit.
Ordinary ranking scores must be finite. Positive infinity explicitly rejects a model result.
Negative infinity cannot serve as a special marker for an unavailable ranking score.
Projection masks disable ordinary requirements but preserve explicit model rejection.
Projection results retain `model_rejected` flags even when full numeric evidence is omitted.
Rejected rows use the infeasible plot style and have no ordinary requirement violation category.
This keeps unavailable model results separate from finite requirement violations.
