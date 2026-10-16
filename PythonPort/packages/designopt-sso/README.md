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

Evaluators and mappings return the result forms of the [core result contract](../designopt-core/README.md#evaluator-and-mapping-results).
`DesignEvaluator` is the core protocol; `designopt.sso` exports the same object.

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

The evaluator always calls the decision as `decision(samples, low_evaluation)`.
A decision can therefore use the design values as well as the low-fidelity deficits.
`score_threshold_decision(samples, evaluation, ...)` uses only the scores and ignores the sample values.
Bind its options with `functools.partial(score_threshold_decision, performance_threshold=0.15)`.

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
For both all-feasible and individual-feasible sampling, `controls.maximum_evaluations` limits all generated proposals in the operation.
`controls` is a `SamplingControls` record; see [Custom callbacks](#custom-callbacks).
The count includes fresh rows used to fill padding.
Independent component sampling also accepts `maximum_evaluations_per_component`.
If completing optional padding would exceed a limit, retain less padding.

## Candidate geometry

Before geometry is generated, a bounded candidate classifies designs within its domain or explicit initial proposal envelope.
This envelope is the box used to generate trial points.
An undefined region measure remains unavailable as `None`.
`BoundingBoxRegion.initialize_from_box` generates box geometry and evidence immediately, so its measure is available.
`generated` replaces geometry and retained evidence. `update_candidate_space` keeps only the coordinate extrema of the existing evidence, for all and for inside rows, and adds the new samples and cut anchors.
Corner growth keeps the same extrema plus the moved copies of every earlier row. This rule keeps the evidence bounded. Measure estimates draw `measure_estimation_factor` samples per evidence row, so their cost stays bounded too.
Expansion grows the proposal envelope within the design domain, including an envelope initialized from a point.

Component optimization accepts planar, corner, bounding-box, and convex-hull candidate regions.
Analytical regions support controlled test examples using a caller-supplied score function. They do not support expansion or update operations.
If `consider_sampling_box=False`, the analytical score alone determines membership, including outside the declared bounds.
A read-only outer domain bounds all supported candidate growth.
Retained labels and geometry determine membership within that domain.

Planar membership uses one rounding tolerance for each query row and each plane.
A cut has an anchor `a` on its plane and a direction `w = inward_normal / normalization`.
The deficit of a point `x` is `(a - x) @ w - 10*eps*(|a - x| @ |w|)`, where `eps` is the float64 machine epsilon.
A point is inside the cut when the deficit is zero or negative.
The second term covers the rounding error of that pair's differences, products, and sum for up to 19 coordinates.
Changing physical units or adding a distant query row cannot relax another row's plane test.
The anchor itself has deficit zero, so it stays inside its own cut.
The threshold form `a @ w - x @ w` rounds two separate dot products and can exclude the anchor.
An explicit `distance_to_plane_tolerance` replaces the second term and uses projected plane coordinates.

`PlanarRegion.convex_hull` reconstructs vertices in unit-box coordinates.
Its `tolerance` applies to normalized planes. Box boundaries use a separate machine-precision tolerance.
`fixed_variables` contains one value per coordinate; NaN marks free coordinates.
Returned vertices contain only those free coordinates.
Before enumerating intersections, reconstruction removes cuts satisfied throughout the proposal box.
This proof prevents irrelevant cuts from exhausting the intersection allowance.

Use `convex_hull_evidence` to obtain vertices, facets, measure, `complete`, and `status` together.
A completed empty region has empty arrays and zero measure.
Unavailable geometry has `None` arrays and measure, with `work-limit` or `arithmetic-unavailable` status.
Direct `convex_hull` queries raise `GeometryUnavailableError` for these limits.
Argument validation errors remain errors in both methods.

Fitted hulls store physical facet equations, even when `normalize_variables=True` fits in unit-domain coordinates.
The fit divides each unit-domain coefficient by its domain width and multiplies the unit volume by the domain measure.
It does not rescale the result, because a rescaled equation would change an explicit absolute facet tolerance.

### Supported numeric domain

The region, trimming, and sampling formulas support ordinary engineering magnitudes in double precision.
They use their plain form, such as the planar deficit above.
They do not rescale differences, products, ratios, or volumes that leave the float64 range.
Outside the domain, a local check raises an error and never changes a membership label:

- Planar membership, reconstruction, and redundancy checks raise `GeometryUnavailableError` with
  `arithmetic-unavailable` status when a projection or a unit-box coefficient is not finite.
  `convex_hull_evidence` and geometry comparisons report this status instead of a result.
- `PlanarCut` raises `ValueError` when `inward_normal / normalization` is not finite or is zero in every entry.
- `planar_trimming_candidates` and `corner_removal_candidates` raise `TrimmingGeometryUnavailableError`
  when a span, distance, projection, anchor, or cut direction is not finite.
  Component trimming records the proposal as unavailable; it never treats it as a proposal that removes no rows.
- A normalized `ConvexHullRegion.fit` raises `GeometryUnavailableError` with `arithmetic-unavailable` status
  when a physical facet coefficient or the volume is not finite, or when either underflows to zero.
- `sample_set_hit_and_run` with the default chord locator raises `ValueError` when a proposal box side length
  is not finite.

The finite checks cannot detect precision loss in finite results.
For example, `(1e308 - 1) - 1e308` rounds to zero instead of minus one.
Keep coordinates, bounds, and cut anchors at comparable, ordinary magnitudes.

Growth, trimming, and walk directions divide each vector by its largest magnitude before its Euclidean norm.
This step keeps tiny and large finite directions from becoming zero or infinite.
It stays because it also sets the rounding of every in-domain direction; removing it changes in-domain results.
`Box` belongs to `designopt-core`. Its README section "Supported numeric domain" states its signals.
Region operations that use `Box` measures or unit coordinates raise its `ValueError` when a domain side length is not finite.

Corner redundancy proofs check cell interiors and boundary faces in an anchor partition.
Membership is constant within each partition piece, so one representative suffices for each piece.
If `redundancy_maximum_cells` is insufficient, the detailed proof retains every cut presented to it.
`redundancy_batch_size` controls the number of representatives processed together.
Planar detailed pruning instead uses one bounded linear program per cut, so it has no batch-size control.
Finite evidence alone cannot certify either kind of geometric redundancy.
Corner `detach_tolerance` is a separate optional anchor-alignment operation.
Positive values can change geometry; the default zero disables alignment.

## Trimming and candidate selection

Each region owns its proposal options and interprets its selected proposal descriptions.
`CornerTrimmingOptions.use_vectorized_operations` defaults to `False`, so corner regions process one corner at a time.
This reduces coordinate workspace. Both modes retain sample-by-corner distances and removal masks.
The direct `corner_removal_candidates` helper separately defaults to `True`, using sample-by-corner-by-coordinate temporary arrays.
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

Component shape rows supply boundary evidence without new model evaluations.
`ADVANCED` handles each component separately and fills its complement from designs inside the current component regions.
`SIMPLE` combines components' shape coordinates in shared rows.
It separates inside and outside definitions and uses the largest component row count in each group.
Missing local coordinates are sampled uniformly from the proposal box and need not lie inside their region.
ADVANCED can use more rows and sampling work; different completed rows can change the trimmed geometry.
The defaults remain ADVANCED in exploration and SIMPLE in consolidation.
`shape_type` overrides both phases; otherwise `shape_type_exploration` and `shape_type_consolidation` select them separately.

A trimming pass processes one removal order, optionally protecting one viable sample called an anchor.
`SINGLE` tries the requested orders without anchors.
`FULL` also tries each initially inside viable anchor.
Box trimming does not rerun an anchored pass when the unanchored pass for the same order kept that anchor.
Such a pass gives the same box, so it counts as completed and every result is unchanged (see `trim_box`).
`REDUCED` uses different shortcuts for boxes and components.
Box trimming stops when the order results for one anchor choice collectively retain every available anchor.
The initial unanchored group can meet that condition.
Component trimming skips anchors retained by the best order result for the current anchor choice.
That result need not be the globally selected best candidate.
Fewer passes save work but can select different geometry.
FULL covers requested orders and anchors; the cuts within each pass remain greedy.
The defaults remain FULL for boxes and REDUCED for components.

## Convergence and stopping

Both `fixed_exploration_iterations` and `fixed_consolidation_iterations` default to `True`.
They disable convergence stopping for their respective phases.
Other stopping conditions and budgets still apply.
To enable a phase's convergence criterion, set its fixed switch to `False`.

Exploration convergence requires a completed trim and `exploration_purity`, which defaults to 0.95.
A complete comparison must show normalized geometry change no greater than `exploration_geometry_tolerance`, which defaults to 0.01.
Purity is the fraction of evaluated designs labeled acceptable.
Small geometry change alone does not establish convergence.

Consolidation accepts a suitable sample at `consolidation_purity`, which defaults to 1.0.
This can skip trimming even while fixed iteration counts continue.
If `fixed_consolidation_iterations=False`, that acceptance also permits early stopping.
Consolidation has no geometry-change criterion.

Each phase iteration limit comes from one source.
Explicit `maximum_exploration_iterations` and `maximum_consolidation_iterations` are used as given.
Otherwise, `maximum_function_evaluations` allocates each missing phase limit from the evaluation budget.
Without a budget, the total `maximum_iterations` allocates each missing limit.
Its default `None` means a total of 40, so the default run gives twenty iterations to each phase.
An explicit total must equal the sum of two explicit phase limits and must not be smaller than one explicit phase limit.
An explicit total together with an evaluation budget raises `ValueError` unless both phase limits are explicit, because the budget and the total would allocate the same limit.
The hard run-total evaluation cap still applies.

For convex geometry, change uses symmetric L-infinity Hausdorff distance between the convex sets.
This distance measures the largest normalized coordinate displacement needed to reach the other set in either direction.
It includes cut changes and translations.
Corner geometry compares canonical exposed-face arrays in normalized domain coordinates.
If their array shapes or face-axis columns differ, the comparison reports change as one.
Otherwise, it returns the largest difference between corresponding face coordinates. Matching empty arrays return zero.
This representation surrogate does not explicitly test face connectivity or calculate Hausdorff distance.
Matching row counts and axes do not establish matching face connections.
Coordinates in the comparison representation are rounded to twelve decimals.
See the [geometry_change source documentation](src/designopt/sso/regions/geometry.py) for the full comparison contract.
Geometry reconstruction defaults to a limit of 100000 partition points, box vertices, or planar intersection candidates.
Stored fitted-hull vertices require no enumeration under that cap.
`GeometryWorkPolicy` also accepts an optional `maximum_linear_programs` limit for convex comparisons.
It defaults to `None`, which preserves the full comparison.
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
`maximum_sampler_evaluations` caps the candidate-region proposals of each sampler call. It defaults to `None`, no cap.
These controls do not limit every solver operation or total elapsed time.
The optimizers have no memory or row caps beyond these budgets.
Memory and run time follow the sample counts, iteration counts, and retention flags that you choose.
Retention flags such as `save_samples`, `save_spaces`, and `save_trimming_diagnostics` keep one entry per iteration or applied cut.
Their memory grows with the iteration count and the sample size. They default to `False`.

Zero growth and zero geometry tolerance are supported.
If purity endpoints would cause division by zero during growth adaptation, set `adaptive_growth=False`.
Growth adaptation uses ratios of observed and target purity or rejected volume.
The endpoint restriction follows from those denominators.
By default, adaptation starts after the first exploration iteration and uses the preceding iteration's evidence.
It clips purity to [0.001, 0.999], the factor to [0.2, 1.5], then the adapted rate to [0, 0.2].
The corresponding minimum and maximum options control each interval.
If purity reaches one and `do_not_adapt_on_full_purity=True`, the prior rate is retained before these clipping steps.
The rate bounds also do not clip the initial `growth_rate`, which defaults to 0.1.
`target_accepted_fraction` supplies the policy's target purity and defaults to 0.7.
During adaptive exploration, purity below `minimum_purity_reset=0.15` keeps the prior geometry.

The default volume policy estimates accepted added size as `max(Vg * p - Vp, 0)`.
Here Vg is the measured grown size, Vp is the prior size, and p is clipped sampled purity.
Dividing by `Vg - Vp` estimates the acceptable fraction of the added size.
This model treats the prior size as acceptable and uses measured size as a volume proxy.
It interpolates a growth exponent using that fraction, then converts accepted-to-rejected volume ratios into a rate factor.
Zero added size selects a dimension-independent fallback.
The public growth-policy functions explain the formula and the linear and conservative alternatives.
Finite samples and this model do not guarantee search quality or unsampled feasibility.
A custom `growth_adaptation` receives clipped purity, target purity, dimension, and the estimated acceptable fraction of added volume.

## Results and unavailable data

`BoxTrimResult` reports the selected box and measure, `passes_completed`, `search_complete`, and `residual_exclusions`.
Unpacking it yields the box and measure.
`ComponentTrimResult` reports the corresponding component search data.
`trimming_geometry_evidence` retains proposal or application failures that prevent a complete trimming search.
Arithmetic or uncertifiable membership yields `GEOMETRY_UNAVAILABLE`; exclusively budget-limited evidence yields `WORK_LIMIT`.
The optimizer retains its safe current regions and does not label an incomplete trimming search converged.
Iteration records retain these values when available.
Caller-supplied functions may omit search-work data as `None`.
The returned geometry determines residual exclusions, independently of missing diagnostics from a caller-supplied function.

Termination reasons and sampled purity describe observed work and stopping.
They do not prove feasibility at unsampled designs.
`number_good_designs` counts performance-good rows.
`number_acceptable_designs` counts the selected requirement-space rule, which combines performance and physical feasibility.
A requirement space is a named Boolean rule for acceptable and useful labels.
Let G mean good performance and F mean physical feasibility.

| Requirement space | Acceptable | Useful |
| --- | --- | --- |
| Omega0 | G | True |
| Omega1 | G and F | True |
| Omega2 (default) | G | F |
| Omega3 | G or not F | F |

Thus Omega1 can reject a performance-good but physically infeasible row.
Omega3 can label a physically infeasible row acceptable without good performance.
`number_acceptable_and_useful_designs` counts the intersection used to preserve viable evaluated designs.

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
Each strategy kind has one fixed call. The orchestrator passes its caps in a frozen keyword-only `controls` record.

| Strategy | Call | `controls` record and fields | SSO options that set the fields |
| --- | --- | --- | --- |
| `candidate_sampler` | `sampler(regions, layout, number_samples, rng, *, controls)` returns `SamplingResult` | `SamplingControls`: `maximum_evaluations`, `maximum_padding` | `maximum_sampler_evaluations`; `maximum_padding`, or 0 when `use_padding=False` |
| `shape_sampler` | `shape_sampler(regions, layout, sampling_box, shape_type, rng, *, controls)` returns `SamplingResult` without padding rows | `ShapeSamplingControls`: `maximum_shape_samples`, `candidate_sampler`, `candidate_controls` | `maximum_shape_samples`; `candidate_sampler`; `maximum_sampler_evaluations` with no padding |
| component `trimmer` | `trimmer(samples, is_viable, order, regions, layout, *, cut_cost, component_choice, optimal_choice, passes, controls)` | `ComponentTrimmingControls`: `maximum_passes`, `geometry_work`, `retain_diagnostics` | `maximum_trimming_passes`, `geometry_work`, `save_trimming_diagnostics` |
| box `trimmer` | `trimmer(samples, is_viable, order, candidate_box, *, measure, slack, passes, controls)` | `BoxTrimmingControls`: `maximum_passes` | `maximum_trimming_passes` |

A built-in strategy, a wrapped built-in such as a `functools.partial` or a `lambda`, and a custom strategy receive the same record.
The built-ins accept these caps only through `controls`. A custom strategy must honor every field.
With a pass cap, a trimmer must also report `passes_completed` and `search_complete`.
The orchestrator replaces a `controls` value bound with `functools.partial`, so set caps through the SSO options.
Batch callback options, such as `CandidateSpaceSamplingOptions`, cannot set `controls`, a cap, `geometry_work`, `retain_diagnostics`, or `rng`.
They raise `ValueError` that names the key and the SSO option to set.
Because the call does not depend on how a strategy is wrapped, the same configuration gives the same work limits.

Before each candidate-sampler call, component SSO stops with `work-limit` when `number_samples * n_components` exceeds `maximum_evaluations`.
Each component must accept `number_samples` local rows, so separate sampling of each component needs at least that many proposals.
The rule is the same for every sampler. It is conservative for a sampler that proposes complete designs.
`sample_set_hit_and_run` rejects a proposal cap, because its walk budgets limit its work.
Shape completion applies the same pre-check to each component's complement rows and raises `RuntimeError`.
Every shape sampler reports its proposals and batches in its `SamplingResult`. Iteration records add them to `sampler_proposals` and `sampler_batches`.

`CompensationEvaluator` always calls `optimizer(evaluate_b_space, initial_design, lower_bound, upper_bound, scoring=..., noisy_repeats=..., **optimizer_options)`.
A custom optimizer must accept these two keywords. `optimizer_options` cannot contain them.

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
A projection row is model rejected when a deficit is positive infinity or a model-validity column is positive,
such as the prediction-range column of an out-of-range surrogate prediction.
`evaluate_selective_projection` defines the validity columns and the sampler call; X-Ray sessions use the same rule.
Projection results retain `model_rejected` flags even when full numeric evidence is omitted.
Rejected rows use the gray plot category and have no ordinary requirement violation category.
Its default label names both physical infeasibility and model rejection.
A model rejection does not establish physical infeasibility.
This keeps unavailable model results separate from finite requirement violations.
Retained `design_score` arrays preserve positive-infinity rejection scores.
`None` means those scores were not retained.

## Batch sensitivity comparisons

Sensitivity plots group cases by their `reference_id` and require the reference case to be present.
Only finite numeric option values are plotted.
All includes related cases even when several recorded options differ.
Individual includes the reference and cases changing the selected option while all other recorded option values and presence match.
Both compare the last sampled pre-trim measure, last sampled purity, and total evaluated-design count.
All can mix several option effects; Individual controls only the other recorded options.
Interpretation still depends on matching unrecorded problem inputs.
These are comparisons of executed runs, not exact response curves or guarantees about returned geometry.
