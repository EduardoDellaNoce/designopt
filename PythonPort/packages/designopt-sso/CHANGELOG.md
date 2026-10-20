# Changelog

## Unreleased

- Scientific change (owner request): exact ranking ties in box and component trimming keep the
  first tied choice again. A component tie keeps the first tied proposal of a region, the first tied component in
  layout order, and the incumbent pass. A box tie keeps the box that the search found first.
  - Before, a geometry key of each tied trial region decided the tie. For a planar region, the key enumerated the
    plane intersections and ran Qhull. The default cut ranking uses only sample counts, so exact ties are common.
  - Equal rankings mean equal observed sample consequences, so the first-tie rule needs no geometric reconstruction.
    The proposal and pass orders are deterministic, so seeded runs still repeat. Results of runs with tied rankings
    change once.
  - Interface: remove `geometry_key`, the `GeometryComparable.geometry_key` hook,
    `ComponentTrimmingControls.geometry_work`, `ComponentTrimResult.geometry_tie_evidence`, and
    `ComponentIterationRecord.geometry_tie_evidence`. `ComponentSsoOptions.geometry_work` still limits the
    convergence geometry comparisons.
  - In Python the key was not the main trimming cost: 371 keys took 0.9 s of 348 s of trimming in the first two
    iterations of the movable-node probe below. The trial regions of the next entry took the rest.
- Behavior change: component trimming ranks planar proposals, and corner proposals with `detach_tolerance=0`, on
  their removal masks. It no longer builds a trial region for each such proposal.
  - Applying such a proposal removes from the current members exactly the rows of its mask, and the proposals do
    not depend on the cuts already applied. The new region property `exact_proposal_masks` states this; a custom
    region can declare it. A mask and the applied membership can differ only for a row within rounding of the new
    boundary. The pass keeps the membership of the applied region, so its signals stay truthful.
  - Box and hull regions refit their geometry, so their proposals are still ranked on trial copies.
  - `CutDiagnostics` takes `measures`: the pair `(component_measure, total_measure)` or a function that returns it.
    The two measures are read-only properties, computed on first read. The default rankings read only counts, so they
    build no trial region and compute no Monte Carlo measure. A ranking that reads a measure gets the same value as
    before, from the trial copy of that proposal. Retained cut histories hold measured values.
  - If the selected cut cannot be applied, the reason is recorded and the next-ranked component competes. Before, an
    unavailable trial left the ranking, so a peer component won in the same way.
  - Evidence: the movable-node component problem (`36-DoF-3D`, 100 samples, growth 0.004, reduced passes,
    leanness never, seed 4), with its displacement requirement. Planar, first two iterations: trimming took
    164 s and 184 s per iteration before, 1.4 s and 1.6 s after. Planar 10+1 iterations: 25.1 s in total, 17.8 s
    trimming. Planar 40+1: 119 s and 82.9 s. Final regions, evidence rows, and iteration measures of the planar and
    corner two-iteration runs are
    bit-identical to ranking on trial copies. In the first planar iteration, all 12,960 trial memberships equal
    their masks.
- The detailed corner redundancy proof classifies each partition representative against each cut once, in
  batches of `redundancy_batch_size`. It counts the retained cuts that remove each representative and tests the cuts
  in the same order. Results are unchanged. Memory holds one Boolean per representative and cut, at most
  `redundancy_maximum_cells` times the cut count.
  - Before, the proof classified every representative against all other cuts again for each cut.
  - Evidence: 400 seeded random cut sets in one to three dimensions return the same cuts (1,025 removals), in
    18.8 s instead of 223.8 s. Corner movable-node probe, 10+1 iterations: 18.3 s instead of 36.1 s in total, and
    2.7 s instead of 20.0 s for the applied cuts.
- Behavior change: `designopt-sso` requires Matplotlib 3.11 or later (`matplotlib>=3.11,<4`) instead of 3.8.
  Matplotlib before 3.11 cannot draw a three-dimensional polygon collection, such as a surface, with
  `facecolor="none"`.
- Planar detailed redundancy checks reuse their proofs. Results are unchanged.
  - The check keeps a cut only with a non-redundancy witness: a point of the bounds that satisfies every other cut
    and violates this cut. The minimizer of the redundancy linear program is such a witness.
  - A `PlanarRegion` from `updated` keeps the witnesses of its last check as private state. The next check keeps a
    cut directly when its witness still satisfies every other cut, new cuts included. It solves linear programs only
    for new cuts and for cuts whose witness a new cut excludes.
  - In exact arithmetic, a witness keeps exactly the cuts that the linear programs keep. The witness check accepts the
    other cuts within the membership rounding allowance, so a decision can differ only when a linear-program minimum
    lies within rounding of the redundancy threshold.
  - Evidence: two probes with seed 19 and otherwise default options. Case (a): `x0**2 <= 1` and `x1**2 <= 0.25` on
    [-2, 2] x [-1, 1], one two-variable planar component, 10 iterations. Case (b): `x0**2 + x1**2 + x2**2 <= 1` on
    [-2, 2]^3, one three-variable component, 100 samples, 10 iterations. Redundancy linear programs fall from 28,862 to
    11,142 in (a) and from 118,199 to 28,255 in (b). Run time falls from 142 s to 108 s in (a) and from 420 s to
    270 s in (b). All run times in these entries come from concurrent runs of every variant on one shared machine.
    Every result signal and final region of (a), (b), and the 40-iteration default run of (a) is bit-identical. The
    27,355 outputs of the region route probe and the default box and component runs (seeds 19 and 7) are identical.
- Behavior change: `prune_planar_cuts` takes `witnesses` and returns the pair `(cuts, witnesses)`. Each returned witness
  is a design point that proves its cut necessary, or `None`. A supplied witness is checked again before use, so an
  invalid point costs one linear program but cannot keep a redundant cut. Callers unpack the pair.
- Behavior change: component trimming ranks each proposed cut on a trial copy and then applies the selected cut again.
  - `TrimmableCandidateRegion.apply_trimming` takes the keyword `trial`. A planar trial copy skips the detailed
    redundancy check. The box, hull, and corner regions ignore `trial`. A custom region must accept the keyword.
  - A trial copy can keep cuts that are redundant within 1e-10. Such a cut changes membership at most within that
    tolerance, so the selected cut can differ from a search with checked copies only in near-degenerate cases.
  - A pass reports the membership and the cut diagnostics of the applied region, not of the trial copy.
  - Leanness trimming keeps the full check in its trials, because a trial can become the applied region. Its trials
    took less than 0.1 s per iteration in the probes.
  - Evidence, with witness reuse in both variants: redundancy linear programs fall from 11,142 to 187 in (a) and from
    28,255 to 477 in (b). Proposal-box linear programs rise from 14,560 to 14,780 and from 39,042 to 39,684. Run time
    falls from 108 s to 79 s in (a) and from 270 s to 200 s in (b). All recorded results above stay bit-identical.
    The proposal-box linear programs of the trial copies now take most of the remaining trimming time.
- Behavior change: the default `PlanarRegion.check_redundancy_cadence` is 5 instead of 1, so the detailed redundancy
  check runs at every fifth update. `CornerRemovalRegion` keeps its default 10.
  - Between checks, a planar region can keep cuts that later cuts made redundant. Their anchors still join the
    evidence, and growth moves them, so results change from the second iteration on.
  - After witness reuse and trial copies, the detailed checks are a small part of the work: 187 of 14,967 linear
    programs in (a). Cadence 5 removes 81 of them in (a) and 139 in (b). The run time does not improve within the
    measurement noise: 79 s and 81 s in (a), 200 s and 204 s in (b).
  - Measure, precision, and recall with cadence 1 and then 5. Precision and recall compare the region with the
    analytic solution space at 200,000 uniform points. (a): 1.7937, 0.9963, 0.8991 and 1.7941, 0.9962, 0.8993.
    (b): 3.4087, 0.9788, 0.8043 and 3.4062, 0.9788, 0.8043. The 40-iteration default run of (a): 1.7769, 0.9981,
    0.8956 in 408 s and 1.8362, 0.9989, 0.9196 in 385 s. Each case uses one seed, so these values show the size of
    the change, not a general quality ranking.
  - Default box runs and default component runs with one variable per component are unchanged. In one variable,
    parallel pruning leaves at most two opposing cuts, and the detailed check removes neither of them.
- Behavior change: remove `ComponentSsoOptions.maximum_shape_samples` and `ShapeSamplingControls.maximum_shape_samples`
  (default 100,000). This shape-row cap was a memory guard without a documented need. Shape rows grow linearly with
  the boundary evidence rows of the current regions, and the sample and iteration budgets bound those rows.
  - Component SSO no longer rejects a returned shape sample with more rows, and `sample_component_shapes` no longer
    counts rows before sampling. `ShapeSamplingControls` keeps `candidate_sampler` and `candidate_controls`.
  - Batch options drop the `maximum_shape_samples` name. A batch case that sets it raises the unsupported-option
    `ValueError`. Batch callback options no longer reserve this key.
  - `maximum_sampler_evaluations` is unchanged. Runs below the old cap give identical results.
- Behavior change: `all_binary_vectors`, `iter_binary_vectors`, and `iter_commonality_patterns` drop
  `maximum_elements` (default 100,000). It raised `OverflowError` when the Boolean entry count or the row length
  exceeded it. This allocation guard had no documented need. The enumeration budgets `maximum_vectors` and
  `maximum_patterns` remain and bound the row count. Calls below the old cap give identical results.
- Behavior change: a geometry comparison no longer crashes when Qhull cannot build the hull of nearly flat convex
  vertices. `geometry_key`, `geometry_change`, and `geometry_is_subset` raise `GeometryUnavailableError` with status
  `arithmetic-unavailable`. Before, the SciPy `QhullError` escaped.
  - The rank check before the hull uses the NumPy singular-value tolerance. Qhull uses its own roundoff estimate,
    which can be larger. For example, the stored `ConvexHullRegion` vertices (0.5, 0.5 + 2e-15), (0, 0), and (1, 1)
    in [0, 1] x [0, 1] pass the rank check, but Qhull reports a flat initial simplex.
  - `geometry_change_evidence` returns unavailable evidence for such a region. An exact ranking tie in component
    trimming keeps the first equally ranked candidate and records the status in `geometry_tie_evidence`.
    Comparisons that Qhull completes are unchanged.
- Behavior change: a component run no longer crashes when a convex-hull fit fails its facet consistency check.
  - `ConvexHullRegion.fit` raises `GeometryUnavailableError` with the new status `hull-consistency` when Qhull fails,
    or when the facets disagree with the inside evidence by more than the rounding allowance of the core
    `ConvexPolytope` check. Before, the core `ValueError` escaped from trimming and growth.
  - Component trimming records such a refit as an unavailable proposal and keeps the safe regions. A run that then
    reaches its iteration limit reports `geometry-unavailable`.
  - A grown region that cannot be constructed stops the run before sampling. The run keeps the last accepted regions
    and reports `geometry-unavailable`, or `work-limit` for a budget status. This also applies to the planar growth
    arithmetic error, which escaped before.
  - The fit does not relax the rounding allowance, because it also decides default hull membership. A normalized fit
    fails it most often: unit coordinates and the transformed facet offsets round by up to about 1e-16, and a thin
    hull near the coordinate origin has a much smaller allowance. For example, the normalized fit of the triangle
    (-1, 0), (0, 1e-4), (1, 0) in [-2, 2] x [-1.5, 1.5] exceeds it about 60 times.
  - Example: `optimize_components` with `partial(ConvexHullRegion, normalize_variables=True)` and
    `partial(PlanarRegion, growth_direction_type="away-from-center")` on a two-component four-variable problem,
    40 samples, 6 iterations, and seed 19 raised `ValueError: equations must orient every hull point inward` in its
    fourth iteration. It now completes six iterations and ends with its iteration limit. The `convex_hull` facet
    offset correction in `designopt-core` lets every refit of this run pass the check.
  - Evidence: a probe recorded 26,764 fixed-seed outputs of every public route of `designopt.sso.regions`, before and
    after the change. All outputs except the run above are bit-identical. Default box and component runs
    (`x0**2 <= 1` and `x1**2 <= 0.25` on [-2, 2] x [-1, 1], seeds 19 and 7) are bit-identical.
- The Box X-Ray engine keeps one copy of each result and decides freshness in one place. Results are unchanged.
  - Each `ProjectionEvaluation` of a session carries its normalized deficits and the evaluator metadata in
    `evaluator_output`. Before, a parallel `evaluation_data` tuple held them, and every reader joined it by index.
  - `XRaySession` keeps the accepted `XRayProjectionResult` and `XRayOptimizationResult` records instead of copying
    their parts into separate fields. The new `is_current(kind)` decides whether a retained result belongs to the
    current domain identity, revision, and declared inputs. Exports, the session record, and the application use it.
  - `XRayDomain.plan_workload` also checks proposed edits, so one planner replaces three names.
  - The workbook reader checks the archive in one function and drops an unused loader parameter and unused default
    limits. The input limits and the quarter-point default solution box are unchanged.
  - The engine source has 4,564 instead of 6,608 lines.
  - Evidence: a probe recorded 3,994 outputs of every public route with fixed seeds, before and after the change:
    domain records and revisions, work plans, projection and optimization arrays, statuses, session records, NPZ
    archives, CSV tables, error messages, rendered application figures, saved images, and job events. All outputs
    are bit-identical.
- Behavior change: `XRayDomain` drops its `get_*` getters and indexed setters. Read the records directly, and
  replace a record group with a `set_*` method. Build an edited record with `dataclasses.replace`.
  - Removed getters: `get_design_variable_names`, `get_design_variable_display_names`, `get_design_variable_units`,
    `get_design_box`, `get_design_space`, `get_quantities_of_interest_names`,
    `get_quantities_of_interest_display_names`, `get_quantities_of_interest_units`,
    `get_quantities_of_interest_limits`, `get_quantities_of_interest_colors_when_violated`,
    `get_quantities_of_interest_violated_text`, `get_quantities_of_interest_active_status`, `get_design_parameters`,
    `get_design_parameters_comment`, `get_design_parameters_names`, `get_design_parameters_display_names`,
    `get_design_parameters_unit`, `get_plot_desired_pairs`, `is_design_parameters_empty`, and the
    `system_evaluation` alias of `evaluator`.
  - Removed setters: `update_design_box_lower_bounds`, `update_design_box_upper_bounds`,
    `update_design_space_lower_bounds`, `update_design_space_upper_bounds`,
    `update_quantities_of_interest_lower_limits`, `update_quantities_of_interest_upper_limits`,
    `update_quantities_of_interest_active_status`, `update_quantities_of_interest_color_when_violated`,
    `update_design_parameters`, and `update_points_per_figure`. Use `configure(number_samples_per_plot=...)` for
    the last one.
  - Removed `create_work_plan` and `validate_projection_workload`. `plan_workload` takes the proposed records as
    keyword arguments.
  - The domain no longer rejects a measure-limit edit when the evaluator has an `evaluate` method. Such limits are
    display values only, because the evaluator owns its deficit conversion. The application still rejects the edit.
- Behavior change: `XRaySession` stores `projection_result`, `optimization_result`, and
  `optimization_configuration`. `projections` and `optimization` are read-only properties. The fields
  `evaluation_data`, `last_work_plan`, `last_optimization_work_plan`, `projection_rng_state`,
  `projection_evaluation_options`, `projection_configuration`, `optimization_input_configuration`,
  `projection_revision`, `optimization_revision`, `projection_domain_identity`, and `optimization_domain_identity` are
  removed. Read the result records or call `is_current`. `plan_projection_evaluation` is removed; call
  `domain.plan_workload`. `XRayProjectionResult` has no `evaluation_data` field.
- Behavior change: `XRayWorkPlan` drops the aliases `selected_pair_count`, `samples`, `evaluations`, `figures`,
  `memory_bytes`, `export_rows`, and `export_bytes`, and the method `as_mapping`. `XRayOptimizationWorkPlan` drops
  `evaluations`, `memory_bytes`, and `as_mapping`. Read the fields.
- The product-family package `designopt.sso.family` has eight modules, one per concept, instead of 17 fragments:
  `assignments` (counting, enumeration, restriction, filtering, packing), `common_design` (region capabilities,
  `find_common_design`, cached subset queries), `grouping`, `component_optimization`, `assignment_genetic`, `boxes`,
  `search_adapters` (solvers and proposal qualification), and `search_state` (records and cache). The source has
  6,768 lines instead of 8,917. One routine qualifies the solver proposals of the box and the component optimizers;
  one subset-query object replaces the per-function cache, finder, and work-limit plumbing of the grouping and
  optimization functions. One recurrence generates the Stirling rows, and one depth-first generator yields the
  restricted-growth strings. Results, statuses, counts, cache reuse, and the random generator in the cache key are
  unchanged: 333 seeded probes of every public route give bit-identical output, except one error message (below).
- Behavior change: each product-family operation takes its common-design search through one channel.
  - `find_common_design(regions, options=None)` takes one `CommonDesignOptions` record. Its keyword arguments and
    `CommonDesignOptions.bind()` are removed; use `find_common_design(regions, CommonDesignOptions(...))`.
    `CommonDesignOptions` now rejects an invalid `maximum_iterations` when it is constructed. Before, the search
    rejected it, and an empty region list returned `no-regions` first.
  - `clique_compatible_groups`, `exhaustive_score_compatible_groups`, `worst_incompatible_score_groups`,
    `score_compatible_groups`, and `validate_component_commonality` take one `common_design` argument: `None`, a
    `CommonDesignOptions`, or a finder function. It replaces `common_design_finder` and `common_design_options`.
    Another value raises `TypeError`. `score_function_factory` is removed; a finder that builds its score from its
    regions replaces it. `greedy_compatible_groups` is removed; it only returned `assignment` and `designs` of
    `clique_compatible_groups` with default settings.
  - `optimize_component_product_family_exhaustive` and `optimize_component_product_family_metaheuristic` take
    `common_design` in place of `common_design_finder`, `common_design_options`, `commonality_optimizer`, and
    `commonality_optimizer_options`; pass `CommonDesignOptions(score_optimizer=..., score_optimizer_options=...)`.
    The operation's `constraint_function`, `constraint_options`, and `use_variant_score` (now `True` by default
    instead of `None`) apply to the built-in common-design search. Options that set the constraint fields or
    `use_variant_score=False` raise `ValueError`. Before, an operation value overrode the option value, and an
    unset operation value fell back to the option value. Options without their own `rng` still receive the
    operation's generator.
  - The `subproblem_optimization_cache` and `partial_commonality_pattern_cache` parameters and the
    `MetaheuristicFamilyResult` properties of the same names are removed. Use `cache=SearchCache(common_designs=...,
    subproblem_optimizations=...)` and `result.cache`.
  - The errors for an invalid claimed witness now start with "common_design finder" instead of naming the
    removed `common_design_finder` parameter.
- Behavior change: the exhaustive box and component optimizers drop `result_budget`. It stopped at the same count as
  `evaluation_budget`, because every processed assignment is retained; use `evaluation_budget`.
- Behavior change: the modules `assignment_models`, `assignment_enumeration`, `assignment_filtering`,
  `assignment_vectorization`, `component_regions`, `component_feasibility`, `component_search`, `component_grouping`,
  `component_scoring`, `component_results`, and `work` of `designopt.sso.family` are removed. Import public names
  from `designopt.sso.family`. Import `OrderMode` from `designopt.sso.family.assignments`, `ScoreFunction` from
  `designopt.sso.family.common_design`, and `GroupingSampler` from `designopt.sso.family.grouping`.
  The box functions report invalid box arrays with one message.
- The candidate-region code in `designopt.sso.regions` states each shared step once. Results are unchanged.
  - Planar and corner regions label generated, updated, and grown evidence through one step. The step classifies
    every evidence row against the design bounds and the cuts, then marks the shape rows.
  - Region constructors use one check for the design domain and the evidence width, and one check for a stored
    candidate or proposal box. Work limits that accept `None` share one check.
  - `planar_trimming_candidates` and `corner_removal_candidates` validate their settings only through
    `PlanarTrimmingOptions` and `CornerTrimmingOptions`. They share one check of the rows, the target index, and
    the keep mask. Region `propose_trimming` methods pass their option record fields as these settings.
  - The detailed corner redundancy proof and corner containment in `geometry_is_subset` build the anchor partition
    with one function. `prune_planar_cuts` keeps each retained cut with its unit direction and threshold.
  - Removed code without an effect: the unused planar classification helper, the unused `_trim_inputs` re-export,
    checks that repeated an earlier validation, and the unreachable reference-mode branch of planar proposals.
  - Planar and corner regions compute only the tight inside-evidence box that they use as a proposal box, not
    also the relaxed box that they discarded. `CornerRemovalRegion.classify(include_bounding_box=False)` no longer
    computes that box. For a generated three-variable corner region with 200 evidence rows, one-row classification
    takes 0.20 ms instead of 0.79 ms. Component runs show no measurable change, because updated and grown regions
    store their proposal box.
  - Evidence: a seeded probe of every public route gives bit-identical arrays, labels, scores, statuses, and counts.
    It covers box, hull, planar, corner, and analytical regions, proposals, pruning, geometry keys, change, and
    containment, the three samplers, 30 random planar and corner regions, and six seeded component runs. These runs
    use every region type, the hit-and-run sampler, and tutorial 09. Only the two error messages below differ.
- Behavior change: Invalid region settings report specific messages.
  - `planar_trimming_candidates` and `corner_removal_candidates` raise `TypeError` with the name of a switch that is
    not Boolean, for example `normalize_variables must be bool`. A `corners_to_test` that is not a string raises
    `TypeError` instead of `AttributeError`. With several invalid settings, the error reports the first one in the
    field order of the options record.
  - `ConvexHullRegion`, `PlanarRegion`, and `CornerRemovalRegion` report a `sampling_bounds` with a different
    dimension as `sampling_bounds and candidate-region dimensions differ`. They report one outside the domain as
    `sampling_bounds must lie inside candidate-region bounds`. `BoundingBoxRegion` names `box` in the same way.
    A value that is not a `Box` raises `ValueError` instead of `AttributeError`.
- Planar trimming repeats less geometric work. Results are unchanged.
  - `PlanarRegion.classify(include_bounding_box=False)` no longer computes the proposal box. With cuts, that box costs
    2d bounded linear programs for d variables. Growth, generation, and every trial cut of component trimming used
    this query on a temporary region and discarded the box, so each trial cut computed its proposal box twice.
  - `PlanarRegion.convex_hull` solves its plane-intersection systems in stacked NumPy calls of at most 4096 systems,
    not in one call per system. A stacked call applies the same LAPACK and BLAS routine to each system, so the
    vertices are bit-identical. Geometry tie keys of component trimming use this reconstruction.
  - Evidence: these seeded component runs (seed 19) give bit-identical iteration records, termination, final cuts,
    evidence, and measures:
    - one two-variable planar component, `x0**2 <= 1, x1**2 <= 0.25` on [-2, 2] x [-1, 1], with default options
      and with 10 iterations;
    - one three-variable planar component, `x0**2 + x1**2 + x2**2 <= 1` on [-2, 2]^3, with 100 samples and
      10 iterations;
    - two two-variable planar components with 60 samples and 8 iterations, with retained regions and cut diagnostics.

    The new and the old reconstruction also agree bit for bit on 4916 reconstructions from runs of these problems
    and on 1500 random regions.
  - Measured times, with both versions run at the same time on one workstation: the two-variable runs need 24%
    (10 iterations) and 25% (default, 40 iterations) less processor time. The three-variable run needs 43% less.
    In a pair with less load, the 10-iteration runs took 88 s instead of 112 s and 315 s instead of 522 s.
    Most of the remaining time is in the redundancy and proposal-box linear programs of each trial cut. The README
    section "Trimming and candidate selection" states this cost.
- The README now holds the method explanations and result contracts of the removed workspace pages
  `docs/solution-space-optimization.md`, `docs/xray.md`, and the SSO and X-Ray API pages. It opens with the box
  growth-and-trimming method, its equations, and a worked example with an analytic reference. It adds the evaluator
  adapters, compensation, model-work limits, region protocol and scores, hit-and-run limits, batch seeding, product
  families, projections, and the Box X-Ray engine (domain, workbook schema, sessions, exports, and resource limits).
  Statements about removed controls are not carried over: `SsoResourcePolicy`, `ResourceBudgetPolicy`,
  `WorkbookReadLimits` (now core `InputLimits`), `SlicePlotPolicy`, the corner `maximum_work_bytes` limit, and the
  projection `maximum_total_samples`, `maximum_evidence_bytes`, and `maximum_axes` limits.
- Behavior change: SSO operations that use core `Box` measures or unit coordinates raise the `ValueError` of `Box`
  when a domain side length is not finite. Examples are region generation and box membership with such bounds,
  `geometry_change`, the box convergence test, and the normalized A-space path distance of `CompensationEvaluator`.
  Before, halved unit coordinates kept these results finite. The designopt-core CHANGELOG describes the `Box`
  change. A normalized `ConvexHullRegion.fit` still reports a volume that is not finite with
  `GeometryUnavailableError`, because it multiplies the plain side lengths itself.
- Behavior change: Region, trimming, and set-walk arithmetic has one stated numeric domain: ordinary engineering
  magnitudes in double precision. The README section "Supported numeric domain" states it. The rescue arithmetic for
  values outside it is removed: the binary-exponent planar projections and unit-box half-spaces, the logarithmic
  `PlanarCut.direction` fallback, the power-of-two trimming frame of the planar and corner proposals, the half-width
  and logarithmic paths of a normalized `ConvexHullRegion.fit`, and the wide-box chord path of `sample_set_hit_and_run`.
  Outside the domain, a local check now raises an error and does not change a membership label:
  - `PlanarRegion.classify`, `convex_hull`, `sampling_box`, growth, and redundancy pruning raise
    `GeometryUnavailableError` with `arithmetic-unavailable` status when a projection or a unit-box coefficient is not
    finite. Before, scaled arithmetic returned finite values, and an infinite deficit could keep a decisive sign.
    `sampling_box` still falls back to its envelope.
  - `PlanarCut` raises `ValueError` when `inward_normal / normalization` is not finite or is zero in every entry.
    Before, `direction` returned an equivalent unit direction.
  - `planar_trimming_candidates` and `corner_removal_candidates` raise `TrimmingGeometryUnavailableError` when a span,
    distance, projection, anchor, or cut direction is not finite. `planar_cut_candidates` and `corner_cut_candidates`
    raise `ValueError` from the cut record. Before, a common power-of-two scale kept these proposals finite.
  - A normalized `ConvexHullRegion.fit` raises `GeometryUnavailableError` when the physical volume is not finite or
    underflows to zero. Before, logarithms combined the hull fraction and the widths.
  - `sample_set_hit_and_run` with the default chord locator raises `ValueError` when a proposal box side length is not
    finite. Before, the walk used unit coordinates for that box.
  - Planar membership and reconstruction no longer raise `arithmetic-unavailable` when a coordinate subtraction rounds
    away a nonzero operand and the projection then cancels. The pairwise rounding allowance decides membership, and
    reconstruction uses the rounded threshold. This rounding occurs only when one coordinate is smaller than 2**-53
    times the other.
  The finite checks cannot detect precision loss in a finite result, such as `(1e308 - 1) - 1e308 == 0`.
  The largest-magnitude scaling before a direction norm (`unit_directions` and the set-walk direction) stays, because it
  sets the rounding of every in-domain direction. Removing it changed the results of two seeded convex-hull
  component runs.
- Planar membership uses the plain pairwise deficit `(a - x) @ w - 10*eps*(|a - x| @ |w|)` for anchor `a`, direction
  `w`, and point `x`. The pairwise allowance stays: the threshold form `a @ w - x @ w` excluded 40 of 200 cut anchors
  from their own half-spaces in a seeded six-dimensional probe. Trimming proposals, unit-box half-spaces, and growth use
  plain differences and quotients. In-domain results are unchanged. On 10,000 random points in 50 random planar regions
  of one to five dimensions, with coordinate magnitudes from 1e-6 to 1e6, membership labels are identical. Scores differ
  by at most 6e-14 relative, because the matrix product sums the terms in a different order. Default box runs and
  default component runs with planar regions (`x0**2 <= 1` and `x1**2 <= 0.25` on [-2, 2] x [-1, 1], seeds 19 and 7,
  with one component per variable and with one two-variable component) give identical termination, iterations,
  measures, and final geometry. Two-variable component runs with 100 samples and 8 iterations are also identical with
  corner and bounding-box regions for both seeds, and with convex-hull regions for seed 19. `planar_deficits` is about
  28 times faster: 10,000 two-dimensional points and 10 cuts take 1.7 ms instead of 48 ms. `PlanarRegion.classify` is
  6 to 19 times faster on the same probes. The default two-variable planar runs take about 27% less time.
- Behavior change: Each option, method, and record field has one name. These duplicate spellings are removed:
  `generate_candidate_space` on `BoundingBoxRegion`, `ConvexHullRegion`, `CornerRemovalRegion`, and `PlanarRegion`
  (use `generated`; `update_candidate_space` stays, because it merges evidence); `PlanarRegion.get_convex_hull`
  (use `convex_hull`); the `sample_set_hit_and_run` parameters `number_chains` (use `number_candidate_samples`),
  `direction_sampler` (use `sampler`, the name of the other region samplers), `direction_sampler_options` (use
  `sampling_method_options`), and `region_limit_line_search_options` (use `boundary_refinement_steps`);
  `MappingEvaluationOutput.measures` and `.mapping_output` (use `performance_measure` and
  `bottom_up_mapping_output`); `BoxRunMetrics.normalized_measure_after_trim` (use `normalized_measure`); the
  `trimming_order` strings `score_low_to_high`, `score_high_to_low`, `score_both`, and `score` (use `low_to_high`,
  `high_to_low`, and `both`); the product-family `order` values `"byComponentVariants"` and `"byGroups"` (use
  `"by_groups"`); and `plot_intervals(normalize_intervals=...)` (use `normalize`). `plot_intervals` with one box
  now raises `ValueError` for `labels`, which name boxes in the multi-box view; use `variable_labels`. Before,
  `labels` labeled the variables of one box. The metric plots read only the record fields; the fallback attribute
  names that no record has are removed. A removed keyword raises `TypeError` and a removed attribute raises
  `AttributeError`, each naming the spelling. The batch-option translation keeps the CamelCase names:
  it maps `RegionLimitLineSearchOptions` (a one-element list, such as `[8]`) to `boundary_refinement_steps` and
  now also accepts `TrimmingOrder` `score-both`. Results are unchanged.
- Behavior change: Remove the inactive options, which changed nothing: `PlanarRegion.redundancy_batch_size`,
  `PlanarRegion.use_only_other_anchors_in_redundancy_check`,
  `CornerRemovalRegion.use_only_other_anchors_in_redundancy_check`,
  `CornerRemovalRegion.updated(redundancy_tolerance=...)`, and `prune_corner_cuts(tolerance=...)`. The detailed
  redundancy proofs use only geometry: bounded linear programs for planar cuts and an exact partition for corner
  cuts. `CornerRemovalRegion.redundancy_batch_size` stays; it sets the proof batch size. Results are unchanged.
- Behavior change: `maximum_iterations` of `BoxSsoOptions` and `ComponentSsoOptions` is an optional total with
  default `None`. Each phase iteration limit comes from one source. Two explicit phase limits are used as given.
  Otherwise, `maximum_function_evaluations` allocates each missing phase limit, as before. Without a budget, the total
  allocates it; `None` means a total of 40. An explicit total must equal the sum of two explicit phase limits, must
  not be smaller than one explicit phase limit, and cannot be combined with an evaluation budget unless both phase
  limits are explicit. These conflicts raise `ValueError`. Before, explicit phase limits and an evaluation budget
  silently replaced the total: `maximum_iterations=2` with phase limits 8 and 4 ran 12 iterations.
  `maximum_iterations=None` now means the default total instead of raising `ValueError`.
  Runs that set no total, or a total without a conflict, are unchanged; the default gives 20 iterations to each phase.
- Behavior change: Each SSO strategy kind has one fixed call with a keyword-only `controls` record.
  Component SSO calls every candidate sampler as `sampler(regions, layout, number_samples, rng, *, controls)`
  with `SamplingControls(maximum_evaluations, maximum_padding)`. It calls every shape sampler as
  `shape_sampler(regions, layout, sampling_box, shape_type, rng, *, controls)` with
  `ShapeSamplingControls(candidate_sampler, candidate_controls)`. It calls every component
  trimmer with `cut_cost`, `component_choice`, `optimal_choice`, `passes`, and
  `controls=ComponentTrimmingControls(maximum_passes, geometry_work, retain_diagnostics)`. Box SSO calls every box
  trimmer with `measure`, `slack`, `passes`, and `controls=BoxTrimmingControls(maximum_passes)`.
  `designopt.sso` exports the four frozen records. Before, the orchestrators passed caps only to an object that
  unwrapped (through `functools.partial` and `inspect.unwrap`) to `sample_individual_feasible` or
  `sample_component_shapes`, or to a trimmer whose parameter list declared the cap. A wrapped built-in, such as a
  `lambda`, and a custom strategy received no caps and no pre-check. A custom strategy must now accept `controls`
  and honor its fields. A strategy without a `controls` parameter raises `TypeError` at its first call.
  Before, a capped custom trimmer without `maximum_passes` raised `TypeError` before sampling.
  Results of every built-in default route are identical (box and component runs, batch runs, and tutorials compared).
- Behavior change: The built-in strategies accept caps only through `controls`.
  `sample_individual_feasible` and `sample_all_feasible` replace `maximum_evaluations` and `maximum_padding` with
  `controls=SamplingControls(...)`. `sample_set_hit_and_run` accepts `controls` and raises `ValueError` for
  `controls.maximum_evaluations`, because its walk budgets limit its work. `trim_components` replaces
  `maximum_passes`, `geometry_work`, and `retain_diagnostics` with `controls=ComponentTrimmingControls(...)`.
  `trim_box` replaces `maximum_passes` with `controls=BoxTrimmingControls(...)`. `sample_component_shapes` replaces
  `candidate_sampler` and the private `counts` with `controls=ShapeSamplingControls(...)`.
  It now returns a `SamplingResult` with the shape rows, no padding rows, and its proposal work, instead of an array.
  A custom shape sampler must also return a `SamplingResult`. Component SSO adds its reported work to
  `sampler_proposals` and `sampler_batches`. Before, only the built-in shape sampler reported work.
  A shape sampler that returns padding rows raises `ValueError`.
  A cap bound with `functools.partial`, such as `partial(trim_box, maximum_passes=2)`, now raises `TypeError`.
  Before, the smaller of the bound cap and the option applied. Use the SSO options instead.
- Behavior change: New option `ComponentSsoOptions.maximum_sampler_evaluations` (default `None`) caps the proposals of
  each candidate-sampler call and of each call that completes shape rows. It replaces a `maximum_evaluations` bound on
  `sample_individual_feasible`. Before each candidate-sampler call, component SSO stops with `work-limit` when
  `number_samples * n_components` exceeds the cap. This pre-check now applies to every sampler. Before, a `lambda`
  that called `sample_individual_feasible` with the same cap raised `RuntimeError` during sampling instead of
  stopping with `work-limit`. The shape-completion pre-check, which raises `RuntimeError`, also applies to every
  candidate sampler now. The padding cap comes only from `maximum_padding` and `use_padding`.
- Behavior change: Batch callback options, such as `CandidateSpaceSamplingOptions` and `TrimmingOperationOptions`,
  reject the keys `controls`, `maximum_passes`, `maximum_evaluations` (`MaxFunctionEvaluations`),
  `maximum_padding` (`MaxNumberPaddingSamples`), `geometry_work`, `retain_diagnostics`,
  and `rng` (`RandomStream`). The `ValueError` names the key and the option to set: `maximum_trimming_passes`,
  `maximum_sampler_evaluations`, `maximum_padding`, `geometry_work`,
  `save_trimming_diagnostics`, or `random_state`. Before, the callback wrapper used the smaller of a bound cap and the
  workflow cap, intersected geometry policies, combined retention choices, and let a bound `rng` replace the
  workflow generator. The wrapper no longer reads the callback's parameter list. A bound option still replaces a
  workflow keyword of the same name, such as `passes` or `slack`. It no longer replaces a positional argument.
  `maximum_sampler_evaluations` accepts infinity for no cap, as the other evaluation caps do.
- Behavior change: `iter_batch`, `run_batch`, `batch_sso_stochastic_analysis`, and
  `iter_batch_sso_stochastic_analysis` always call `evaluator_factory(case)`. Before, they inspected the factory's
  parameter list and called a zero-argument factory without the case. Remove `ZeroArgumentEvaluatorFactory` and
  `BatchEvaluatorFactory` from `designopt.sso.batch`. Annotate factories with `CaseEvaluatorFactory`.
  Rewrite a zero-argument factory as `lambda _case: factory()`.
- Behavior change: `MultiFidelityEvaluator` always calls `decision(samples, low_evaluation)`. Before, it inspected the
  decision's parameter list and called a decision with fewer than two required positional parameters as
  `decision(low_evaluation)`. `score_threshold_decision` now takes `(samples, evaluation, *, ...)` and ignores the
  sample values, so `functools.partial(score_threshold_decision, performance_threshold=0.15)` is a decision.
  Rewrite a single-argument decision as `lambda samples, evaluation: decision(evaluation)`.
  Selections are unchanged.
- Behavior change: `CompensationEvaluator` always calls
  `optimizer(evaluate_b_space, initial_design, lower_bound, upper_bound, scoring=..., noisy_repeats=..., **optimizer_options)`.
  Before, it passed `scoring` and `noisy_repeats` only to an optimizer that unwrapped through `functools.partial` to
  `scipy_compensation_optimizer`. A `lambda` around the built-in then used the default scoring instead of the
  evaluator's. A custom optimizer must accept the two keywords. `optimizer_options` that contain `scoring` or
  `noisy_repeats` raise `ValueError` when the evaluator is built. Results of the built-in optimizer are unchanged.
- Plot projections and X-Ray session projections use one sampling and classification function.
  `evaluate_selective_projection` documents the sampler call and the model-rejection rule.
- Behavior change: X-Ray projections mark model rejection with the rule of `evaluate_selective_projection`.
  A row is rejected when a deficit is positive infinity, or when a model-validity column is positive.
  Model-validity columns follow the ordinary columns that the metadata entries `raw_performance_deficit`
  and `raw_physical_feasibility_deficit` declare. Before, X-Ray read only the `*_prediction_range_valid` masks
  of `FastForwardEvaluator`. A `MultiFidelityEvaluator` with a range-checked `FastForwardEvaluator` child has no
  such masks, so X-Ray reported an out-of-range prediction as an ordinary violation of a column that is not a
  quantity of interest. Example: for a model trusted on `[0.2, 0.6]^2`, the design `(0.9, 0.9)` had
  `model_rejected=False` and `requirement_violated=2`. Now it has `model_rejected=True` and `requirement_violated=0`.
  The X-Ray application draws such rows in the gray category, and CSV and NPZ exports record the rejection.
  `FastForwardEvaluator` results are unchanged. A range mask without a validity column no longer marks a rejection;
  the built-in evaluators always add the column.
- Behavior change: `evaluate_selective_projection` and `plot_selective_projection` call a custom `sampling_method`
  as `sampling_method(projection_box, number_samples, rng, **sampling_options)`, as X-Ray sessions and region
  samplers do. Before, they passed the generator as the keyword argument `rng=`. A sampler that accepts the
  generator only as a keyword argument must now accept it as the third positional argument.
- `trim_box` no longer reruns an anchored pass that exactly duplicates the unanchored pass with the same removal order.
  A pass is an exact duplicate when that unanchored pass kept the anchor inside its final box.
  The anchored pass would then select the same cuts and box. The skipped pass counts as completed in `passes_completed`
  and toward `maximum_passes`. The selected box, its measure, `search_complete`, `residual_exclusions`, and every
  pass count are identical. A custom `measure` function is called fewer times. In the sphere example, 5,596 of the
  6,798 trimming passes are exact duplicates. The example takes about 5 s instead of about 22 s
  (medians of four paired runs, with identical results).
- Corner `geometry_key` and `geometry_change` build the exposed corner faces with array operations and merge them
  with one sort-and-sweep pass per in-plane coordinate. Before, a pairwise merge restarted after each join and cost
  O(F^3) for F face rows. `geometry_is_subset` builds its corner partition points with array operations.
  Keys, faces, changes, and subset results are identical. For a three-dimensional region with 6, 8, and 10 cuts,
  `geometry_key` takes 7, 10, and 19 ms instead of 17.6, 39.1, and 81.2 s.
- Component trimming keeps the region keys of the current geometry-tie winner and reuses them in the next tie
  comparison. Tie decisions are identical. Only the winner's regions are kept.
- `find_common_design` stores the verified feasibility of its best design so far. Before, each scored row
  classified that design again and called the constraint function for it. Results are identical.
  The constraint function is called fewer times.
- Behavior change: sso uses the core evaluator contract. `designopt.sso.DesignEvaluator` is now the same object as
  `designopt.core.DesignEvaluator`. Its `evaluate` method takes the batch by position and is annotated to return `DesignEvaluation`.
  Remove `designopt.sso.evaluation.coerce_evaluation`. Use `designopt.core.coerce_evaluation`.
  An evaluator result object must expose `performance_deficit`, `physical_feasibility_deficit`, and `metadata`.
  The alias names `performance_deficits`, `physical_feasibility_deficits`, `feasibility_deficit`, `output`, and
  `evaluation_output` are no longer read. Such a result raises `TypeError` that names the accepted forms.
  An object without `metadata` also raises `TypeError`. Before, its metadata was `None`.
  `DesignEvaluation` records, tuples, and objects with the three attribute names give unchanged results.
- Behavior change: `MappingEvaluator` converts the result of a `response` method with `designopt.core.coerce_mapping_result`,
  as `CallableMapping` does for a function. A tuple or a bare performance array from `response` now works.
  Before, it raised `AttributeError`. Another result type, such as `DesignEvaluation`, raises `TypeError`.
  An output group returned as an empty vector gives zero columns, as the core rule states.
- Behavior change: Remove the modules `designopt.sso.family.common`, `designopt.sso.family.components`, and
  `designopt.sso.family.search`. They only re-exported names. Import these names from `designopt.sso.family`.
  Import names that the package root does not export, such as `OrderMode`, `ScoreFunction`, `PatternKey`,
  `FamilyCostFunction`, `VariantConstraint`, `ScalarObjective`, and `InequalityConstraint`, from their owning modules.
  Import `BoolArray`, `FloatArray`, and `IntArray` from `designopt.core.arrays`.
- Behavior change: Objects that `designopt.sso.component` and `designopt.sso.xray` re-export keep the module name
  of their owning private module. Before, these modules changed `__module__` to their own name.
  Class representations, `help`, tracebacks, configuration descriptors, and new pickles now show names such as
  `designopt.sso._component_trimming.ComponentTrimResult` and `designopt.sso._xray_types.DesignVariable`.
  `inspect.getsource` now finds the source of these objects. Before, it raised `OSError`.
  Pickles saved before this change still load, because both public modules still export the names.
- Behavior change: `designopt.sso.xray` no longer exports the private helpers `_theme_colors` and `_worksheet_rows`.
- Behavior change: `planar_cut_candidates` and `planar_trimming_candidates` move to `designopt.sso.regions.planar`.
  `corner_cut_candidates` and `corner_removal_candidates` move to `designopt.sso.regions.corner`.
  `designopt.sso.regions.trimming` keeps only `PlanarTrimmingOptions`, `CornerTrimmingOptions`, and their shared helpers,
  so the four names are no longer importable from it. `designopt.sso` and `designopt.sso.component` still export them.
  This removes the import cycle between the trimming module and the corner and planar modules, and the deferred
  imports inside the proposal functions that the cycle required. Proposal results are unchanged.
- Behavior change: `read_batch_cases(limits=...)`, `batch_sso_stochastic_analysis(input_limits=...)`, and
  `iter_batch_sso_stochastic_analysis(input_limits=...)` accept only `designopt.core.InputLimits` or `None`.
  `InputLimits` replaces `WorkbookReadLimits` and `ResourceBudgetPolicy`.
  Batch literal parsing now always applies the literal depth and element limits of the supplied `InputLimits`.
  Before, it applied them only for a `ResourceBudgetPolicy` and otherwise used the parser defaults.
  The defaults are equal (depth 32, 100,000 elements). Default limits and results are unchanged.
  Text-length limits use `maximum_string_length`, which replaces `maximum_cell_text_length`.
- Behavior change: Remove resource governance from the SSO optimizers, samplers, trimming, family grouping, and plotting.
  These functions do not read untrusted input. Batch file readers and X-Ray keep their limits.
  Remove `SsoResourcePolicy` and the `resources` field of `BoxSsoOptions` and `ComponentSsoOptions`.
  It capped sample, proposal, trimming, and reused rows, trimming candidates, and retained cut diagnostics.
  It also capped a 512 MiB memory estimate. Its default row and candidate caps were 2,000,000.
  Remove the `resources` parameter of `trim_components` and `component_trimming_leanness`.
  Remove the `resource_policy` parameter of `sample_all_feasible`, `sample_individual_feasible`, and `sample_set_hit_and_run`.
  Remove the 256 MiB padding retention limits, `SamplingWorkPlan`, and `SamplingResult.work_plan`.
  Remove `maximum_work_bytes` from `PlanarTrimmingOptions`, `CornerTrimmingOptions`, `planar_trimming_candidates`,
  `corner_removal_candidates`, `GeometryWorkPolicy`, `CliqueSearchOptions`, and `RandomGroupingOptions`.
  The corner default was 256 MiB. Remove `TrimmingWorkPlan`, `GroupingWorkPlan`, and `CliqueGroupingResult.work_plan`.
  Remove `SlicePlotPolicy`, the `allocation_policy` parameter of the slice plotters, and the step-size grid cap.
  Slice plotters classify the grid in fixed batches of 10,000 rows. The batch size does not change membership.
  Remove `maximum_total_samples`, `maximum_evidence_bytes`, and `maximum_axes` from `evaluate_selective_projection`
  and `plot_selective_projection`. Remove the unused `XRayResourceLimits.from_policy` adapter.
  These functions no longer raise `OverflowError`, `RuntimeError`, or `ValueError` for the removed caps.
  The trimming-candidate cap no longer makes a trimming search incomplete. This cause of `work-limit` no longer occurs.
  The operation-total proposal cap no longer stops a component run with `work-limit`.
  A bound sampler `maximum_evaluations` still stops a component run with `work-limit` before sampling.
  A region measure estimate that exceeds its sample budget still stops a component run with `work-limit`.
  Scientific budgets stay: iteration and evaluation budgets, `model_work`, `maximum_trimming_passes`, region `maximum_candidates`,
  sampler `maximum_evaluations` and `maximum_batches`, geometry `maximum_cells` and `maximum_linear_programs`, and family enumeration caps.
  Results of runs that no removed limit stopped are unchanged.
- Box and component runs that end with `invalid-consolidation-sample` without any acceptable sampled design now log
  a warning to check the initial design. An infeasible initial design typically causes this. The status is unchanged.
- Behavior change (approved result change): corner and planar region updates, and corner growth, keep only the coordinate
  extrema of earlier evidence. They add the new samples, moved copies, and cut anchors.
  Before, every earlier row stayed, so evidence and measure cost grew each iteration and runs stopped early with `work-limit`.
  On the separable two-component test, default runs now complete 40 iterations with region lengths near the exact 2 and 1.
  Region shapes differ from earlier releases from about iteration 4. Measure estimates use fewer samples, so they are less precise.
- Behavior change: `optimize_components` ends with `work-limit` when a region measure estimate exceeds its sample budget.
  Before, the error escaped and the run crashed.
  The run keeps the last regions that have a measure. Region estimates now raise `GeometryUnavailableError`
  with status `work-limit` for this case; it is still a `ValueError`.
- Behavior change: an incomplete trim no longer stops a component run; the search continues, as box runs already did.
  When a box or component run then reaches its iteration limit, it reports `work-limit` (or `geometry-unavailable`)
  instead of `iteration-limit`. Before, box runs reported `iteration-limit` once a later trim completed.
- Behavior change: the `maximum_function_evaluations` limit no longer hides an incomplete trim in box and component runs.
  A run with an incomplete trim that then reaches this limit reports `work-limit` (or `geometry-unavailable`) instead of
  `evaluation-limit`. This holds when the budget ends at the last scheduled iteration and when it stops the schedule
  early. Before, these runs reported `evaluation-limit`, although an iteration record showed
  `trimming_search_complete=False`. Specific outcomes take precedence over a general evaluation limit.
  Runs without an incomplete trim are unchanged.

- Correct corner geometry and vectorization help. Explain stable trimming ties, family array layouts, solver-option precedence, and growth clipping.
- Label gray projection points as physically infeasible or model rejected. Model rejection does not establish physical infeasibility.
- Use real workbook fixtures and controlled reader-close checks. Explain partition, deficit, search-miss, and retained-buffer expectations.
  Match floating-point evidence with explicit tolerances.

- Explain fixed-phase convergence switches, growth adaptation and rollback, shape sampling, trimming breadth, and retained learning data.
  Document normalization, compensation warm starts and early satisfactory completion, and candidate-wise trimming callbacks.
  State adjusted region-score meanings, tolerance scopes, trimming endpoints, finite-walk limits, and local family-search guarantees.
- Keep common-design result budgets in iteration units when model-row limits stop a search.
  Count actual multi-variant singleton fallback queries. Preserve the existing selection and caching policies.
- Report the current component measure during iteration progress. Clarify projection diagnostic colors and matched batch-start conditions.
  Preserve rendering, requirement-space definitions, phase defaults, and random-generator precedence.

- Construct default X-Ray solution bounds through stable quarter-point interpolation on wide finite domains.
  Preserve the central-half default and explicitly supplied bounds.
- Keep admission, callback binding, and trimming decisions visible. Remove unused private forwarding layers and arguments.
  Explain region refitting, family certificates, work limits, and unavailable evidence. Keep tests independent of sampling details.

- Qualify family membership independently of engineering constraints. Apply equality and inequality tolerances once.
  Keep the public constraint columns and positive engineering rejection signals unchanged.
- Add an optional assignment-state cap and prune impossible required-member branches.
  Reuse prepared assignment inputs independently of per-search geometry caches. Validate custom sampler rows before conversion.
- Distinguish empty regions and unavailable tolerance-expanded geometry. Admit configured exact geometry work before allocation.
- Attribute shared physical model work once across composite evaluators. Pass bound sampler limits through native sampling routes.
  Preserve partial-scoring policy.
- Add batch iterators with explicit metrics-only retention. Keep aggregate batches and complete traces as the defaults.
  Preserve matched random starts, complete option preflight, and live progress. Attach case identifiers to failures.
- Load public SSO symbols when requested. Preserve the existing distribution and public entry points.
  Reject stale X-Ray selections and validate paired projection outputs before committing them.

- Resolve equal finite box measures with retained exclusion and viability evidence.
  Fixed coordinates can make different boxes have the same zero volume.
- Mask fixed coordinates in set sampling. Preserve proposal budgets and remove redundant output clipping.
- Validate prediction and training column correspondence and compensation base schemas.
- Prioritize witnessed family edges while retaining unresolved edges for later search.
- Normalize planar reconstruction to unit-box coordinates and preserve small domains.
  Remove box-redundant cuts before counting intersections.
  Keep unavailable geometry separate from a completed empty region and from convergence evidence.
- Preserve explicit model rejection through inactive projection masks and family solver adapters.
  Retain separate rejection flags and ordinary requirement categories.
- Detect changes in declared X-Ray model configuration through producing-input snapshots.
  Report verified, unverifiable, changed, and missing input evidence separately.
- Preserve declared multifidelity requirement widths before row selection, including high-only validity roles and empty batches.
  Keep neutral `-Inf` padding and combined raw deficits separate from model-validity requirements.
  Treat unavailable calibration thresholds through explicit conservative or empirical policies.
- Let blank batch cells inherit the fixed policy. Preserve literal limits and reject missing identifiers.
  Read comma-separated values (CSV) and Excel workbook (XLSX) data under one row-and-cell limit, including headers.
  Check workbooks through their public programming interfaces before reading their contents.
- Preserve configured functions' parameter lists. Apply the smaller of configured function limits and caller limits.
  Retain diagnostic history only when requested. Copy generic batch records into read-only values.
- Compute projection margins from active requirements and give inactive requirements neutral values.
  Share scoring checks. Classify slice rows in bounded batches.
  If figure processing fails, close the full metric figure set created by the operation.
- Reject contradictory padding schedules before work starts. Enforce their maximum values.
  Use Python integer arithmetic for maximum evaluation counts for each phase and preserve consistent stopping reasons.
- Share read-only deficit-scoring settings across solution space optimization (SSO) workflows and threshold decisions.
  Keep deficit-derived labels independent of ranking scores.
- Preserve trimming limits for configured built-in Python functions. Rank component results by final population counts.
  Keep compact work summaries when history is omitted.
- Limit actual model rows in composite evaluators independently of logical design-row limits.
  Copy FastForward numeric configuration. Preserve compensation domain and requirement column-layout rules.
  Reuse repeatable model evaluations within the operation that owns them.
- Store projection records independently of plotting.
  Box X-Ray copies option and scalar state and checks numeric memory plans for each named output array before work starts.
  Expose raw conversion and physical limits.
  Record whether each result array still matches its producing inputs, optimizer options, outcomes, random number generator (RNG) state, and work plans.
- Restore independent distribution with the current implementation and tests.
- Establish `designopt.sso`, including product-family design and the reusable X-Ray engine.
- Split `designopt.sso.regions` into modules for individual region types.
  Keep public functions, options, and results at the package root.
