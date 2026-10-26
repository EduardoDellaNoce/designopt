# Changelog

## Unreleased

- Enforce the exact `trial_membership` shortcut contract before ranking and after selected full application.
  Reject non-Boolean or misaligned masks and selected membership disagreements with `ValueError`.
  Reuse the existing final classification without new provider calls. Keep proposal-mask rounding rules unchanged.

- Performance: sampled cut-region measure estimates calculate the native envelope volume once per request.
  Sampling, cache keys, confidence intervals, and classification counts are unchanged.
  Custom `Box` subclasses retain their separate measure-property reads.

- Geometry tests now compare four region measures with analytic values. Earlier Boolean expressions accepted any nonzero measure.

- Behavior change: box SSO records the trimming stages apart, as component SSO does.
  `IterationTimings.trimming_order` holds the removal order, `trim` the order check, the trimming function, and the checks
  of its result, and `leanness` the iteration leanness pass; the measurement of the lean box adds to `measure`. Before, box
  SSO counted all of these in `trim` and left `trimming_order` and `leanness` at zero. `total` does not change.
- Performance: `MappingEvaluator` keeps one checked `DeficitConversionPolicy` per response group, built at construction,
  and `FastForwardEvaluator` builds its base `MappingEvaluator` once. An evaluation then checks only the returned measures;
  before, each evaluation validated and expanded the limits, factors, and weights again and recomputed the automatic
  factors. Invalid settings still fail at construction, also for a changed copy from `dataclasses.replace`. A one-row
  evaluation ran 356 -> 211 microseconds; point optimizers make one such call per design. A vector `weight` that
  `weight_lower_limit` and `weight_upper_limit` both override no longer sets the provisional measure width, so it no longer
  raises a spurious length error at construction. Deficits and factors do not change.
- Performance: an anchored `trim_box` pass starts at the order position at which the unanchored pass with the same order
  excluded its anchor. Before that position, both passes select the same cuts (see the `trim_box` Notes), so the pass
  starts from the recorded box and the samples that were still inside. Before, only an anchored pass whose unanchored pass
  kept the anchor to the end was skipped. Selected boxes, measures, pass counts, completeness, residual counts, and errors
  do not change. A custom measure receives a subsequence of its former calls, with the same arguments in the same order;
  as for the skipped duplicate passes, this requires a measure that returns the same value for the same inputs. With
  shared sample rows, the two-variable car-crash settings ran 0.57 -> 0.35 s and the 15-variable brachistochrone settings
  1.55 -> 1.02 s; the trimming of the `solution_space_sphere` example ran 5.4 -> 2.6 s.
- New: `TrimmingTimings` reports the wall-clock seconds of the three steps of a component trimming search: the regions
  propose cuts (`propose`), the search ranks the proposals (`rank`), and it applies the selected cuts (`apply`).
  `ComponentTrimResult.timings` and `ComponentIterationRecord.trimming_timings` hold them, or `None` for a custom trimmer
  and an iteration without trimming. They show which step limits a slow `trim` time.
- Performance: `trim_box` builds all boundary moves of one removal sample as arrays. The built-in `box_measure_volume` measures
  them with one `box_volumes` call; another measure is called once per allowed move, in ranking order. Results, errors, and
  custom-measure calls do not change. Tradeoff: with 2 or 3 variables the array setup costs more than it saves, so the two-variable car-crash
  settings ran 0.36 -> 0.57 s; with 5 variables the search ran 1.5 times faster and with 15 variables 3.5 to 4 times faster
  (15-variable brachistochrone settings: 5.8 -> 1.5 s).
- Behavior change: `trim_box` converts every accepted `slack` with `float(slack)`, so its type no longer changes the interpolation.
  For example, a `float32` slack no longer rounds the interpolation term to single precision, a `Fraction` slack no longer
  forms `1 - slack` exactly before rounding, and a `float64` slack no longer raises there under `np.errstate(under="raise")`.
- New: `BoundingBoxRegion.trial_membership(samples, is_inside)` returns the exact membership of a mixed-label trimming trial, and
  a built-in box trial copy holds that box. A mixed-label update keeps a prior inside row only inside the box of the new inside
  rows, so that box is the refit unless a repeated outside row overrides a face row; that case falls back to the full merge.
  Component trimming ranks a box proposal on this membership and builds a trial copy only when a ranking reads a measure. Before,
  every proposal merged and deduplicated all retained evidence. A 15-variable component SSO with five box components ran
  619 -> 25 s with identical regions.
- Performance: the region samplers read each sampling box once per call, planar proposals check their cuts together, and
  box-level membership tests use `Box.contains`. Results do not change.
- Performance: box-region evidence merges restrict prior inside evidence with the fitted box alone, through the new
  private `_fitted_membership` of box and hull regions. Before, the merge built a complete preliminary region, with its
  evidence record and face-support rows, and classified the prior rows with violation scores. Hull regions keep the
  complete fit. A box trial copy, `apply_trimming(..., trial=True)`, now holds the fitted box with `definition=None`:
  its membership and measure equal the full refit, and component trimming still applies the selected proposal in
  full. `box_measure_volume` leaves the weight validation to `box_measure`, which already performs it, so box
  trimming validates the weights of each candidate cut once. Both box shortcuts apply only to the built-in class;
  subclasses keep the complete fit and their own `classify`. Regions, evidence, and results do not change. A weight
  that does not broadcast now raises the `box_measure` message. A far prior row whose unused violation score is not
  finite, such as `1e300` for a fitted box of width `1e-300`, no longer raises `ValueError` in the merge; membership
  needs no score. In 4-D benchmarks, component trimming and the
  component workflow ran about 1.8 times faster, and box SSO about 1.2 times faster.
- Performance: `BoundingBoxRegion.fit` tests the face projections and the domain containment with inclusive coordinate
  comparisons only. Before, it called `Box.classify`, which also computes normalized
  violation scores that the fit discarded. The nearest face rows come from a linear minimum instead of a stable sort;
  the first row still wins an exact tie. Boolean labels skip the binary-value check. Regions, evidence, and results do
  not change. A far evidence row whose unused score is not finite no longer raises `ValueError` in the fit, because
  the fit needs no score. In a 4-D component benchmark with two 2-D box regions, trimming took about half the time.
- Documentation (R3-06): the `plot_candidate_space_3d` docstring states that the drawn surface is exact for an affine
  score when the score preprocessing keeps the affine values, and that for any score each vertex lies within one grid
  step of a membership change in each coordinate, also on the cut edges where the boundary meets an envelope face.
  The exception is the zero-score replacement: an accepted zero score becomes `-numpy.spacing(max(1, max |score|))`,
  so a neighbor score near that spacing or smaller can move an affine crossing by up to one grid step, for example for
  an affine score whose values are all far below one. The `plot_candidate_space_2d` docstring and the README state the
  same exception. No behavior change.
- Behavior change and breaking change (candidate-regions:CR01): a region initialized from a box is that box until
  evidence arrives. `ConvexHullRegion`, `PlanarRegion`, and `CornerRemovalRegion` report the exact box measure;
  before, `None`. A pending hull grows by box faces, and its first fit uses the box corners as prior inside evidence,
  so consistent labels no longer shrink it. `expanded` of an uninitialized region returns it unchanged; before, it
  became the domain. A first pending-hull fit above 16 variables raises `GeometryUnavailableError` (`work-limit`).
  `optimize_components` raises `ValueError` for a zero-width seed interval with `growth_rate=0`.
  A pending planar or corner region honors `classify(include_bounding_box=False)` and returns domain membership;
  before, it applied the box even then, so a pending `[0.4, 0.6]` region in `[0, 1]` rejected `x = 0.2`.
- Breaking change: a planar or corner region is the domain, an envelope box, and its cuts. `generated` gains
  `envelope`, and it raises `ValueError` without an envelope or an inside row; before, it fell back to the domain.
  Evidence labels include the envelope, updates keep it, and a pending-region update follows the general rule
  (retained-cut anchors and pruning). Reason: negative evidence cannot define or enlarge a region.
  Seeded component runs can change from the first trimming. `PlanarRegion.classify` and `membership_box` use this
  envelope, not the cut-tightened `sampling_box`; before, the tightened box, which
  follows the configured `tolerance`, rejected `x = 0.45` for envelope `[0, 1]`, cut `x >= 0.5`, and
  `distance_to_plane_tolerance=0.1`. `PlanarRegion.updated` (and so `update_candidate_space` and `apply_trimming`)
  stores this envelope, `membership_box`, as the new `sampling_bounds`; an interim rule stored the cut-tightened
  `sampling_box`, which bounded linear programs compute and
  widen by `10 * eps` in unit coordinates. Membership is "domain AND envelope AND half-spaces" with no solver rounding
  inside it, so `exact_proposal_masks` is exact; labels change only for rows within the linear-program rounding of
  the tightened box (R2-038). `sampling_box` is recomputed from the kept envelope and the cuts at its first use and
  still sets proposals, measure samples, growth, and plots. Product-family searches can intersect a larger planar
  membership box. Classification solves no linear program; the planar proposal box (up to 2d linear programs) is
  computed at its first use. (candidate-regions:CR03)
- Behavior change: planar and corner growth move only in-domain evidence rows, along their rays up to the first domain
  face; before, clipping bent the directions and moved outside rows in. Corner growth without inside evidence keeps
  the anchors. The envelope still grows by `grow_box`. (candidate-regions:CR04)
- Behavior change: planar `plane-direction` growth moves each anchor along the unit normal in unit-domain coordinates,
  so each plane moves by exactly `growth_rate`; before, 0.0774 instead of 0.1 in one anisotropic case. Grown regions
  change when the normalization is not proportional to the domain widths. (candidate-regions:CR05)
- Behavior change and new option: `planar_trimming_candidates` gains `membership_tolerance`. The proposal `tolerance`
  only selects eligible rows, and the masks replay the applied membership, so ranked masks equal the applied cuts;
  before, a tolerance shifted the anchor and the masks disagreed. With a positive tolerance,
  `PlanarRegion.sampling_box` uses the tolerance-shifted cuts. Defaults change only for rows within rounding of a
  plane. (candidate-regions:CR06)
- Breaking change and default change: `prune_planar_cuts` loses `parallel_tolerance` and `digit_rounding`, and
  `redundancy_tolerance` becomes `redundancy_margin` (default `1e-6`, on the keep side); only bitwise-equal unit
  normals group without a linear program. Before, near-parallel grouping could accept points the unpruned region
  rejects. `PlanarRegion.redundancy_digit_rounding_tolerance` is removed. The detailed check runs only in updates that
  add cuts, evidence keeps only retained-cut anchors, and growth with `check_redundant_trimming_growth=True` applies
  only the equal-normal rule. `check_redundancy_cadence` defaults to 1 instead of 5. Tradeoff: more
  linear programs per update; set a larger cadence to save solves. (candidate-regions:CR07)
- Behavior change: `CornerRemovalRegion.updated` runs the exact partition proof (`_detailed_corner_prune`) only at a
  cadence opportunity of an update that adds cuts. Before, an evidence refresh without cuts, such as the refresh
  before component trimming, also ran it. Pruning now runs, and counts toward `check_redundancy_cadence`, only when the
  combined cuts number at least two, as for planar regions. `expanded` with
  `check_redundant_trimming_growth` applies only the dominance rule (`prune_corner_cuts`) and counts one pruning event;
  before, it also ran the partition proof and did not count. Reason: one schedule for both cut representations;
  only new cuts can make retained cuts redundant at an update. Tradeoff: membership is unchanged at
  each pruning, but a covered cut can stay longer, keep moving at growth, and keep adding its anchor to the evidence,
  so seeded corner-region SSO trajectories change. (R2-039, candidate-regions out-of-scope observation 0)
- Breaking change: `CornerRemovalRegion.redundancy_batch_size` and the `batch_size` argument of
  `_detailed_corner_prune` are removed. The proof classifies the representatives in fixed internal batches of 16384.
  The batch changes only time and memory, not the retained cuts. (R2-039)
- Breaking change and new option: `MeasureEstimate` gains `accepted_count`, `confidence_level`, `fraction_interval`,
  and `measure_interval` (Wilson score interval); `estimate_measure` gains `confidence_level=0.95` and
  loses `maximum_evaluations`. Before, zero or full hits reported a zero standard error. A region without cuts returns
  its exact envelope measure without sampling. The 100,000-sample cap is removed. Tradeoff: large regions cost more
  membership evaluations. (candidate-regions:CR08)
- New options and default change: `GeometryWorkPolicy` gains `precision_digits=12` and
  `maximum_combinations=1_000_000`; every description rounds, box endpoints included. A hull before its first fit and
  an uncut planar region compare as boxes, and `geometry_is_subset` accepts the container object itself without a
  proof. `PlanarRegion.convex_hull` defaults to `maximum_candidates=1_000_000` instead of 100,000. Tradeoff: more
  reconstruction work before a work limit. (candidate-regions:CR10)
- Behavior change: `PlanarRegion.convex_hull` and `convex_hull_evidence` reconstruct the envelope box of a pending
  region. Before, they returned the undefined result. (candidate-regions:CR11)
- Behavior change: `AnalyticalRegion.classify` raises `ValueError` for a NaN, complex, or nonnumeric score. Before, a
  NaN labeled the row outside. Reason: a failed callback must not become a membership claim. (candidate-regions:CR12)
- Behavior change: `planar_trimming_candidates` and `corner_removal_candidates` return zero proposals for an all-false
  `is_keep`; before, they raised `ValueError`. Component SSO results do not change. (candidate-regions:CR15)
- Behavior change: `CornerRemovalRegion.updated` aligns anchors with `detach_tolerance` only in updates that add cuts,
  uses the spans before the update, and stores the aligned retained anchors. Results with the default
  `detach_tolerance=0` change only through the retained anchors. (candidate-regions:CR16)
- Behavior change: `ConvexHullRegion.classify` takes the score from `ConvexPolytope.classify`, which now includes the
  facet tolerance. Labels do not change; inferred-tolerance scores shift by the rounding tolerance.
  (core-geometry:CG-01)
- New options: `ConvexHullRegion` gains `compute_variant_score` and `variant_score_policy`, and `PlanarRegion` gains
  `variant_score_policy`. Defaults do not
  change. (core-geometry:CG-03)
- Behavior change and new option: `box_measure_volume` uses the range-safe `box_measure`, so compensating sides give a
  finite volume and `fraction_useful=0` gives 0 instead of NaN. Weighted volumes change at about `1e-15` relative. New
  `reference_box` gives a dimensionless relative volume. (core-geometry:CG-04)
- Breaking change: `CompensationEvaluator.a_space_degenerate_distance_policy` is removed. A degenerate pooled A-space
  metric raises `ValueError`; choose an explicit `a_space_distance_metric`. (core-geometry:CG-07)
- Interface change (breaking, no alias): `FastForwardEvaluator` replaces
  `treat_designs_outside_prediction_range_as_bad` and `empty_prediction_range_policy` with `performance_trusted_range`
  and `physical_trusted_range`, forwarded to `SurrogateMapping`. An out-of-range row is not predicted, gets `+inf`,
  and still goes to high fidelity. `raw_performance_deficit` and `raw_physical_feasibility_deficit` are removed. The
  default (no screening) does not change. (evaluation-mapping:EM-05)
- Behavior change (default): `CompensationEvaluator` ranks nearby witnesses in unit A-space coordinates when
  `a_space_normalize_dimensions=True` (default); before, physical units dominated. A fixed A-space dimension adds no
  distance. A missing `V` or `VI` comes from the stored witnesses of each A row, and a singular estimate raises
  `ValueError`. With unequal A scales, selected designs and work counts can change.
  (evaluation-mapping:EM-13)
- Behavior change (default): `CompensationEvaluator` tries the B-space center start last, after the additional starts,
  and computes it as `lower / 2 + upper / 2`. Under the first-satisfying stop, a satisfying additional start now wins
  over the center. (evaluation-mapping:EM-14)
- Behavior change (default): `CompensationEvaluator.maximum_cached_designs` defaults to `None` (keep every witness)
  instead of 1024, accepts 0, and applies once when the store persists. During a call, every accepted row stays;
  repeatable mode removes repeated rows before the cap. Tradeoff: more thorough start sets, with memory and distance
  work that grow with the stored rows. (evaluation-mapping:EM-15)
- Interface change (breaking, no alias): `CompensationEvaluator.verify_optimizer_evaluation` is removed, so every
  optimizer-returned design is verified. Before, `False` could return deficits that the base evaluator never produced.
  The default behavior does not change. (evaluation-mapping:EM-16)
- Interface change (breaking, no alias): `MeasureDeficitOptions.normalize_with_measure` is removed, so evaluators and
  the X-Ray domain always use limit-based factors. Before, a batch-dependent scale gave the same design different
  deficits for other batches or chunk sizes. Pass explicit `normalization_factor` values when the limits give no
  scale. The default does not change. (evaluation-mapping:EM-03)
- Behavior change: `MappingEvaluator` and `FastForwardEvaluator` convert a zero-row measure batch of each response
  group with its limits, normalization factor, and weights at construction, with a provisional width (the largest
  entry count of a vector setting, or 1). An invalid setting, for example a lower limit of `+inf`, an upper limit of
  `-inf`, reversed finite limits, a zero normalization factor, a nonpositive weight, or vector settings of different
  lengths, now raises `ValueError` before any mapping work. Before, each of these raised only at the first
  `evaluate`, after the mapping batch ran. Valid configurations do not change; `evaluate` still checks the width that
  the mapping returns. Reason: a configuration error must fail before model work, which can be an expensive
  simulation; the conversion function itself checks the settings.
  (R2-009, evaluation-mapping:EM-02)
- Breaking change: evaluation caps never set iteration limits. Missing phase limits come only from
  `maximum_iterations` (`None`: 20 + 20). Before, a cap without phase limits was split between the phases, so a
  10,000-row cap ran 50 + 50 iterations. A run reports a cap status (`evaluation-limit`,
  `exploration-evaluation-limit`, or `consolidation-evaluation-limit`, see R2-052 below) only when that cap refused a
  batch or was exhausted. Tradeoff: with a total cap and no phase caps,
  exploration can spend the whole cap and leave no consolidation; set `maximum_exploration_evaluations` to reserve
  it. Default runs do not change. (sso-search:SSO-01)
- Breaking change and default change: one SSO run-status vocabulary and priority.
  `SsoTerminationReason.CONVERGED` is replaced by `EXPLORATION_CONVERGED` (`"exploration-converged"`) and
  `CONSOLIDATION_COMPLETE` (`"consolidation-complete"`), and `EXPLORATION_EVALUATION_LIMIT`
  (`"exploration-evaluation-limit"`) and `CONSOLIDATION_EVALUATION_LIMIT` (`"consolidation-evaluation-limit"`) are
  new; `EVALUATION_LIMIT` now names only the total cap `maximum_function_evaluations`. `optimize_box` and
  `optimize_components` record the stopping facts of a run (which cap refused a batch, exploration convergence, the
  purity of the last evaluated consolidation batch, an invalid consolidation sample, work stops, and incomplete trims)
  and classify them after the loops with one priority order: `not-run`,
  `no-valid-sample`, `consolidation-complete`, `exploration-converged` (without a consolidation phase), `work-limit`
  or `geometry-unavailable`, `evaluation-limit`, `consolidation-evaluation-limit` (with a consolidation phase),
  `exploration-evaluation-limit` (without one), and `iteration-limit`. `BoxOptimizationResult` and
  `ComponentOptimizationResult` gain `termination_reasons`, every triggered reason in that order;
  `termination_reason` is its first entry. The private `_reconcile_termination` becomes
  `_classify_termination`. Before, Python reported `converged` for both exploration convergence and consolidation
  purity convergence, merged the three cap statuses into `evaluation-limit`, reported `evaluation-limit`,
  `work-limit`, or `geometry-unavailable` for a run that evaluated no batch, let an unavailable final leanness replace
  a convergence status, and kept no secondary reasons. Reason: the new names state what the run established; a
  consolidation purity certificate is not a convergence of the geometry, and the stopping cap is a distinct fact
  when three caps exist. Default change: `consolidation-complete` holds whenever the last evaluated consolidation
  batch met `consolidation_purity`, also with fixed consolidation iterations. A default run (no caps,
  fixed iterations, `consolidation_purity=1`) therefore reports `consolidation-complete` when its last consolidation
  batch is fully acceptable, and `iteration-limit` otherwise; the round-2 decision text claimed that default
  statuses do not change, which holds only for runs whose last consolidation batch is not pure. A run whose first
  batch a cap or a work limit refuses reports `not-run`, with the stopping cause second in `termination_reasons`.
  Search decisions and returned regions do not change. (R2-052, related sso-search:SSO-01)
- Behavior change and new record: each exploration batch updates the growth rate once, after its rollback decision.
  A rollback multiplies the rate by `min(0.5, minimum_growth_factor)`, also at purity one, and the
  initial rate is clipped to its bounds. New `GrowthRateUpdate` and the record fields `growth_rate_update` and
  `growth_rate_after_rollback`; the volume adaptation functions lose their NaN fallback. Tradeoff: every rollback
  multiplies the next rate by 0.2 by default, so runs grow more cautiously but no longer repeat a rejected growth
  step. (sso-search:SSO-02)
- Behavior change: box growth adaptation compares normalized geometric volumes, independent of
  `BoxSsoOptions.measure`. Before, the default measure multiplied by the useful fraction, which counted the purity
  evidence twice. Default box runs change when boxes contain non-useful rows. (sso-search:SSO-03)
- Behavior change: a consolidation batch that meets `consolidation_purity` skips trimming but still runs leanness
  under `LeannessPolicy.ALWAYS`, and its component rows join the reused evidence. Tradeoff: one more
  leanness pass per pure batch, so regions shrink earlier in consolidation. (sso-search:SSO-04)
- Behavior change: `make_box_lean` skips a boundary move that cannot exclude the removal row (a tie with the closest
  kept coordinate, or no kept row on that side). Before, such a move could collapse an interval to
  zero width. The guard compares with the nearest inside row, so after a move has excluded the removal row, a later
  move of the same row is skipped when that nearest row is kept; that face can stay beyond the kept rows.
  (sso-search:SSO-05)
- Behavior change: `TrimmingPasses.REDUCED` uses one coverage rule for boxes and components: each
  group's best pass covers its retained anchors. Box runs default to `FULL` and do not change; a direct
  `trim_box(..., passes="reduced")` can evaluate fewer passes. (sso-search:SSO-06)
- Behavior change: under `LeannessPolicy.ALWAYS`, component SSO applies leanness also after a trimming search that
  stopped at `maximum_trimming_passes`, as box SSO does. The default `None` does not change runs.
  (sso-search:SSO-07)
- Behavior change and new fields: the `VolumeInsideViable` criterion ranks the sample estimate of the retained
  viable volume; before, region measures that ignore viable rows. New `CutDiagnostics.viable_volume` and
  `ComponentTrimResult.viable_volume`. No default criteria list uses it. (sso-search:SSO-08)
- Behavior change: an anchored component trimming pass relaxes the anchor when no cut can keep it, as a
  fallback; before, such proposals were discarded, and the observed unacceptable row could stay inside. Default
  component runs can keep fewer excluded and fewer viable rows. (sso-search:SSO-09)
- New function: `estimate_solution_space_purity` and `SolutionSpacePurityEstimate` validate a region with independent
  uniform draws and a 95 percent Wilson interval. A NaN deficit raises `ValueError`; `+inf` rejects the
  design. (sso-search:SSO-11)
- New option: `BoxSsoOptions.geometry_change`, an exploration convergence metric,
  recorded in `BoxIterationRecord.geometry_change`. `None` keeps the largest normalized endpoint change.
  (sso-search:SSO-14)
- New option: `CommonSsoOptions.save_geometry_change` (bool, default `False`) computes and records the exploration
  boundary comparison of every accepted exploration batch, also with `fixed_exploration_iterations=True` and, in
  component runs, for batches that cannot converge. Box runs record it in `BoxIterationRecord.geometry_change` and
  component runs in `ComponentIterationRecord.geometry_evidence`. The extra comparisons change no decision.
  Reason: AGENTS.md asks high-level algorithms to keep
  optional diagnostics; the change history under fixed iterations shows how the region settles and helps to choose
  `exploration_geometry_tolerance`. Tradeoff: none by default; with the flag, component comparisons can solve linear
  programs or build corner partitions, so a run can take longer. (R2-055, related sso-search:SSO-14)
- New option: `case_limits` (`BatchCaseLimits`) of `batch_sso_stochastic_analysis` caps the sample counts, iteration
  limits, and evaluation cap of every case with one sample factor; `CaseLimitsWarning`
  names changed or equalized cases, and `BatchSsoRun` gains `executed_options`. Tradeoff: a limited study is cheaper
  and can give lower-quality regions. (sso-search:SSO-15)
- Breaking change: `SsoTerminationReason.INVALID_SAMPLE` becomes `NO_VALID_SAMPLE` (`"no-valid-sample"`). It is
  reported, at its status priority, when the returned region keeps no acceptable and useful row of the latest
  evidence (`has_useful_retained_evidence`). Before, such runs reported a limit or convergence. The check needs no
  model evaluation. (sso-search:SSO-16)
- Documentation: `choose_component_trim_result` states that every supplied pass takes part, also a pass without
  sampled rows. (sso-search:SSO-18)
- Breaking change: the enumeration caps `maximum_schemes`, `maximum_vectors`, `maximum_patterns`,
  `DEFAULT_MAXIMUM_SCHEMES`, and `DEFAULT_MAXIMUM_PATTERNS` are removed, so complete requests such as B(10)
  assignments run instead of raising `OverflowError`. `restricted_assignment_schemes` replaces `maximum_states` with
  `evaluation_budget` (entered search states) and returns `RestrictedAssignmentEnumeration` with `complete` and
  `stop_reason`. Cost risk: a very large request runs long; estimate it with `bell_number`. (product-family:PF01)
- Behavior change: `common_bounds` and every witness check intersect the declared `bounds` of each region with its
  membership box. Before, a witness could lie outside a member's design space. Reason `"disjoint-bounds"` and
  certificate `"empty-bound-intersection"` replace `"disjoint-membership-boxes"`. (product-family:PF03)
- Behavior change (default) and new options: `find_common_design` uses one local SLSQP solve
  (`scipy_bounded_optimizer`) on the membership-signed cumulative score; before, SciPy differential
  evolution with a penalty. New `membership_residual_function` and `membership_residual_options`. Removed:
  `ConstraintPenaltyPolicy`, `constraint_penalty`, `maximum_iterations`, `rng`, and `CommonDesignResult.budget`.
  Tradeoff: much cheaper, but a local solve can miss a witness of a nonconvex intersection; pass a global
  `score_optimizer` to restore that search. Seeded results change. (product-family:PF04)
- Behavior change (default) and new options: `CommonDesignOptions` gains `existing_sample_ranking` (`"worst-case"`
  default) and `initial_design`. Without a verified retained row, the search starts from the first pooled row.
  Before, retained rows were ranked by the cumulative score, so the returned witness and the start can change.
  (product-family:PF05)
- Behavior change: only the retained rows, the start, and the proposal are verified; a point that the solver only
  visited is no longer returned as a witness. (product-family:PF06)
- Behavior change: depth-level clique search runs at most about `n**2` searches per pass instead of
  `2**(k - 1)`; all policies share one ranking rule. Auto mode for 9 to 30 variants can return different groupings.
  (product-family:PF07)
- New options: `random_compatible_groups` gains `constraint_function`, `constraint_options`, and `sample_ranking`
  (`"worst-case"` default), which also breaks ties. No default change. (product-family:PF08)
- Breaking change: `assignment_schemes_from_commonality` is removed; use `restricted_assignment_schemes` with the
  allowed masks. (product-family:PF09)
- Breaking change: `worst_incompatible_score_groups`, `ScoreGroupingMethod`, `score_compatible_groups`, and
  `exhaustive_score_compatible_groups` are removed; use `clique_compatible_groups` with repeat search.
  (product-family:PF10)
- Breaking change and new option: per-group constraint functions return inequalities only, and the new
  `family_constraint_function` returns inequality and equality residuals of the complete packed design.
  `BoundedOptimizer` and `scipy_bounded_optimizer` take `equality_constraint`. Before, equalities became nonsmooth
  `abs(equality) - 1e-8` inequalities. (product-family:PF11)
- Behavior change and new option: `feasibility_tolerance=1e-6` is the one allowance of every
  stage, and bounds are exact. Before, cost verification accepted `1e-10` outside the bounds and `1e-8` residuals, and
  the common-design stage required zero. Tradeoff: claimed feasibility is "within `1e-6` absolute".
  (product-family:PF12)
- Behavior change: candidate selection ignores the reported cost; the proposal must strictly lower the recomputed cost
  of the verified start, and a raw `+inf` cost reaches the solver. New `SubproblemEvidence` records in
  `SubproblemResult.evidence` and `CommonDesignResult.evidence`. (product-family:PF13)
- Behavior change and new option: in `optimize_component_product_family_exhaustive`, a group whose witness search
  missed starts at its bound midpoint and is cost-solved; before, the assignment was unavailable. Tradeoff: more cost
  solves. The box optimizer gains `initial_designs_by_component`. (product-family:PF14)
- Breaking change: `SearchCache` and every `cache` parameter and field are removed; a private memo reuses answers
  within one call. New `subset_results` and `assignment_results` list the conclusive answers. Tradeoff: repeated calls
  repeat their work. (product-family:PF15)
- Breaking change: work budgets use one stop reason, `"evaluation-budget"`.
  `CliqueSearchOptions.maximum_common_design_evaluations` becomes `evaluation_budget`, and `maximum_pattern_checks`,
  `RandomGroupingOptions.maximum_classification_cells`, and `CommonDesignOptions.maximum_evaluations` are removed.
  `validate_component_commonality` gains `evaluation_budget` and the fields `unresolved_patterns`, `complete`, and
  `stop_reason`. (product-family:PF17)
- Breaking change (no alias): `CliqueGroupingResult.termination_reason` is renamed `stop_reason`, and a complete clique
  or random grouping reports `"completed"` instead of `"complete"`. `ExhaustiveFamilyResult.stop_reason` is
  `"completed"` after a complete run of `optimize_box_product_family_exhaustive` or
  `optimize_component_product_family_exhaustive` instead of `None`. Both fields have the type
  `Literal["completed", "evaluation-budget", "cancelled"]` and the default `"completed"`. `complete` is true exactly
  for `"completed"`. Reason: one completion vocabulary for one concept; `None` is an
  unavailable value, not a status, so callers had to treat it as a special case. The four family records
  (`CliqueGroupingResult`, `ExhaustiveFamilyResult`, `CommonalityValidationResult`,
  `RestrictedAssignmentEnumeration`) now share the field name `stop_reason`.
  `AssignmentGeneticOutput.termination_reason` reports the genetic stop rule, a different concept, and stays.
  (R2-057, related product-family:PF01)
- Behavior change: `optimize_component_product_family_exhaustive` and `optimize_component_product_family_metaheuristic`
  raise `ValueError` when `common_design` is a `CommonDesignOptions` whose `feasibility_tolerance` differs from both
  the default `1e-6` and the family `feasibility_tolerance`. Before, the family value silently replaced the option
  value. The default value counts as unset, because a dataclass field cannot record whether the caller set it;
  `CommonDesignOptions()` with a family tolerance of `1e-3` still inherits `1e-3`. Reason: one family run must decide
  feasibility with one tolerance, and a silent replacement hid a caller setting. Default calls do not change. (R2-058, related
  product-family:PF12 and product-family:PF11)
- Documentation: the `sample_ranking` docstring of `random_compatible_groups` and the README state that
  `"cumulative"` uses the fixed default cumulative score (unit weights, the negative geometric mean of the member
  margins). (R2-060, related
  product-family:PF08)
- Documentation: the README states that a NaN physical residual raises in every constraint channel, and
  that a failed singleton is searched once before `clique_compatible_groups` raises `ValueError`, also at an exhausted
  budget. (R2-059, R2-056)
- Behavior change and breaking change: X-Ray projection records keep the raw deficit of an inactive quantity; the
  activation decides only labels, scores, and violation indices. New `XRayDomain.limit_evaluator()`;
  `XRayDomain.active_qoi_limits` is removed. Before, records and exports showed `-inf` for an inactive quantity.
  Labels and optimization results do not change. (xray-projection:XRP-01)
- Breaking change: `physical_feasibility_active` is removed from the selective projections and their records, so a
  positive physical deficit always gives `is_feasible=False`. Before, a mask could report a physically violating row
  as feasible. (xray-projection:XRP-02)
- Behavior change: a projection evaluated in several batches keeps the complete metadata of each batch in
  `batch_metadata`; the several-batch `bottom_up_mapping_output` tuple is removed. Before, fields such as a prediction
  deviation were lost. Cost: more retained memory. (xray-projection:XRP-04)
- Behavior change and breaking change: the candidate-space plotters place boundaries at the zero level of the
  label-consistent signed score (1-D linear crossing, 2-D filled contour, 3-D marching tetrahedra).
  Before, binary labels displaced boundaries by up to one cell. A custom region must return `score`, and the 2-D and
  3-D return types change. The 3-D default plot is faster. (xray-projection:XRP-08)
- New protocol member and breaking change: `CandidateRegion.plot_envelope` gives the box that the plotters grid, with
  `ceil(1 / step_size)` equal segments; a custom region must provide it. Before, every plot covered the whole domain,
  so evidence-backed regions now get a finer spacing at the same cost. (xray-projection:XRP-09)
- Behavior change: `plot_candidate_space_1d`, `_2d`, `_3d`, and `plot_region` require `step_size` in `(0, 1]` and raise
  `ValueError("step_size must lie in (0, 1]")` for a value that is not finite, not positive, or above one. Before, any
  finite positive value was accepted, and a step of one or more drew one segment. Reason: `step_size` is a fraction
  of the plotted interval, whose domain is `(0, 1]`; a value above one has no meaning beyond one
  segment and most likely is a step in physical units. The grid nodes are unchanged for every value in `(0, 1]`.
  (R2-062, related xray-projection:XRP-09)
- New options: `plot_candidate_space_1d`, `plot_candidate_space_2d`, `plot_candidate_space_3d`, and `plot_region`
  gain the keyword-only options `maximum_grid_points` (default 2,000,000; `None` removes the cap) and
  `membership_batch_size` (default 10,000; `None` classifies every grid node in one query). Before the envelope and
  the grid exist, a slice whose queried nodes `(ceil(1 / step_size) + 1) ** k` exceed `maximum_grid_points` raises
  `ValueError` that names `maximum_grid_points` and `step_size`. The outside layer of the contour or surface step is
  not queried and does not count. Before, Python had no grid cap and used a fixed internal batch of 10,000 rows.
  Reason: the owner kept a grid cap and a membership batch size after Q2, and the round-1 P1/P2 scope amendment makes
  Python adopt that cap; the batch option replaces a hidden constant with a documented
  control. Tradeoff of the new default: a two-dimensional step below 1/1413 (about 0.00071) or a three-dimensional
  step below 1/124 (about 0.0081) now raises before allocation; pass `maximum_grid_points=None` for the previous
  unbounded behavior. The default steps (0.001 and 0.01) stay admitted. The batch size changes only time and memory,
  not the drawn region. (R2-063, related xray-projection:XRP-09)
- New option and default change: `evaluate_selective_projection` and `plot_selective_projection` accept
  `maximum_total_samples` (default 2,000,000; `None` removes the cap), checked before sampling. A standalone
  projection above the cap now fails. (xray-projection:XRP-11)
- Breaking change: X-Ray admission uses only the fixed total of 2,000,000 projection samples. `XRayResourceLimits`
  loses its count, memory, row, and byte fields, `XRayWorkPlan.validate()` takes no argument, and
  `XRayOptimizationWorkPlan.validate` is removed. Before, for example 528 pairs or a CSV export above 200 MiB were
  rejected. Default change: such workloads run when they fit in memory. (xray-projection:XRP-11)
- Behavior change: `XRayDomain` construction, `configure(number_samples_per_plot=...)`, `set_design_variables`,
  `set_quantities_of_interest`, and `set_plot_desired_pairs` no longer check the 2,000,000 total-sample rule. A
  configuration above it is stored; the projection request (`XRaySession.compute_projections`,
  `evaluate_projections`, the application job submission, or an explicit `XRayDomain.plan_workload()`) rejects it
  with `ValueError` before any sample or evaluator row. Before, such a configuration raised at construction or at the
  edit and kept the previous configuration, so, for example, a 38-variable model with the default 703 pairs could not
  be constructed at the automatic 3,000 samples per plot. Reason: the rule is an admission rule for projection work,
  so it applies when the projections are computed; a valid configuration that is too
  large to project at once must stay editable in any order, for example more samples first and fewer pairs next. No
  work is lost, because the request still fails before sampling. (R2-061, related xray-projection:XRP-11)
- Breaking change: the `XRayDomain.plan_workload` keyword arguments `variables`, `quantities`, and `pairs` are removed.
  `plan_workload(number_samples=None)` plans the stored configuration. Before, the `set_*` methods passed their
  proposed records to it. Reason: no edit checks the total-sample rule any more, so the proposals have no caller.
  (R2-061)
- Breaking change: `XRayWorkPlan` loses `memory_estimate_bytes`, `export_row_count` (always equal to `sample_count`),
  `export_byte_estimate`, and `temporary_numeric_bytes`; `XRayOptimizationWorkPlan` loses `memory_estimate_bytes`, so
  `hard_deadline_enforced` is now its fifth field. The session record (`projection_work_plan`,
  `optimization_work_plan`) and the archive member `optimization_work_plan_json` no longer contain these keys. The
  exact counts stay: pairs, samples per pair, sample and evaluator rows, figures, the numeric channel layout, the
  retained numeric bytes, the phase iteration limits, and the largest batch. Before, the plans carried heuristic
  multiples of the row counts that no limit read since XRP-11. Reason: policy P2 and the XRP-11 resolution removed
  every byte, memory, and output guard; an estimate without a consumer is not a measured diagnostic. A request larger
  than the available memory raises `MemoryError`. (R2-070, related xray-projection:XRP-11)
- Documentation: `XRayResourceLimits.maximum_sheets` (16) and `maximum_theme_bytes` (1 MiB) stay, together with
  `designopt.core.InputLimits` for the workbook reader. They are input-security validation of an untrusted file
  parsed with OpenPyXL and `defusedxml`, not resource caps on the work. The docstring and the README record this
  decision: the limits guard the parser, not the projection work. (R2-070 resolution)
- Behavior change: integer controls use the core rule `designopt.core.validation.validate_integer`. A Boolean, a
  float, text, or another non-integer raises `TypeError` instead of `ValueError`. An integer below the minimum raises
  `ValueError`. The rule applies to the region fields `measure_samples`, `check_redundancy_cadence`,
  `measure_estimation_factor`, and `redundancy_maximum_cells`; to `estimate_measure`
  (`number_samples` and `seed`); to
  `PlanarTrimmingOptions` and `CornerTrimmingOptions` (`maximum_candidates`) and the trimming target index; to
  `SamplingControls`; to the region samplers (`number_samples`, `maximum_batches`,
  `maximum_evaluations_per_component`); to `sample_set_hit_and_run` (`number_samples`, `number_candidate_samples`,
  `steps_per_sample`, `maximum_direction_attempts`, `boundary_refinement_steps`); to the `maximum_cells` cap of the
  geometry comparisons and corner redundancy proofs; and to the family enumeration counts (`n_elements`,
  `n_variants`, `n_ones`) and work limit (`evaluation_budget`). The private copies `_positive_integer`, `_integer`, and `_optional_count`
  of `designopt.sso.regions.base` and `_validate_nonnegative_integer` of `designopt.sso.family.assignments` are
  removed.
- Behavior change: the optional work limits above, `SamplingControls`, the trimming `maximum_candidates`, the
  region-sampler counts and caps, and the `sample_set_hit_and_run` counts and walk limits now accept NumPy integers
  and use them as built-in `int` values. Before, these controls rejected NumPy integers with `ValueError`.
- Behavior change: `sample_set_hit_and_run` names the invalid walk limit in its error, for example
  `boundary_refinement_steps must be a positive integer; received 0`. Before, every walk limit gave the message
  `walk limits must be positive`.
- Behavior change: the Box X-Ray counts (`number_samples_per_plot`, `monitor`, `maximum_number_of_plots_per_row`,
  the workload `number_samples`, and `maximum_evaluation_batch_size`) still accept a whole-number real such as
  `5000.0` from a workbook. A Boolean, or a value that is neither an integer nor a real number, now raises
  `TypeError` instead of `ValueError`. A fractional, nonfinite, or nonpositive value still raises `ValueError`.
- Typing: these array inputs are annotated `numpy.typing.ArrayLike` instead of `object`: the `samples`,
  `is_inside`, `is_keep`, and `fixed_variables` inputs of the built-in candidate regions and of the
  `CandidateRegion` protocol; the inputs of the planar and corner proposal functions; `group_boxes`,
  `optimize_box_product_family_exhaustive`, `component_product_family_constraints`,
  `optimize_component_product_family_exhaustive` (`assignment_bounds`, `initial_designs`), `canonicalize_assignment_with_arrays`, `increase_binary_cardinality`;
  and `XRayDomain.physical_lower`, `XRayDomain.physical_upper`, and `XRayDomain.set_solution_box`. Calls are
  unchanged.
- Interface change (no alias): the package root `designopt.sso` imports every listed name when it is imported.
  This is an eager import. The lazy-loading hooks (the module-level `__getattr__` and `__dir__` and the
  `_EXPORT_MODULES` map) are removed. One literal `__all__` lists the root names; strict type checking reads it.
  Plots and the Box X-Ray engine are no longer root names, and importing the root does not import Matplotlib:
  - import `plot_box`, `plot_intervals`, `plot_box_metrics`, `plot_component_metrics`, `plot_component_evolution`,
    `plot_candidate_space_1d`, `plot_candidate_space_2d`, `plot_candidate_space_3d`, `plot_region`,
    `plot_projection`, `plot_selective_projection`, `evaluate_selective_projection`, and
    `SelectiveProjectionPlotResult` from `designopt.sso.plotting`;
  - import `plot_batch_box_metrics`, `plot_batch_component_metrics`, and
    `plot_sso_comparison_box_component_metrics` from `designopt.sso.batch_plotting`;
  - import `XRayDomain`, `XRaySession`, `XRayResourceLimits`, `XRayWorkPlan`, `XRayOptimizationWorkPlan`,
    `XRayProjectionResult`, `XRayOptimizationResult`, `XRayEvaluationCancelledError`, `DesignVariable`,
    `DesignParameter`, `QuantityOfInterest`, and `parse_xray_workbook` from `designopt.sso.xray`.
- Interface change (no alias): each core object has one import path, in `designopt.core`. The root no longer lists
  `Box` and `grow_box` (import them from `designopt.core.geometry`) or `DesignEvaluation`, `DesignEvaluator`,
  `RequirementSpace`, `deficit_to_label_score`, and `measure_to_deficit` (import them from `designopt.core`).
  `designopt.sso.models` no longer re-exports `Box`, `DesignEvaluation`, `RequirementSpace`, `FloatArray`,
  `BoolArray`, and `IntArray`; `designopt.sso.evaluation` no longer re-exports `deficit_to_label_score`,
  `measure_to_deficit`, and `requirement_space_labels`; `designopt.sso.box` no longer re-exports `grow_box`.
- Removal (no alias): the re-export module `designopt.sso.component` is deleted. Import the component names from
  `designopt.sso`. The root now also lists `choose_component_trim_result` and the strategy types `CutCostStrategy`,
  `ComponentChoiceStrategy`, `OptimalComponentChoiceStrategy`, and `SelectionCriterion`, which before only that
  module listed. `corner_cut_candidates` stays in `designopt.sso.regions.corner`. The component progress logger keeps
  its name, `designopt.sso.component`. A pickle that names `designopt.sso.component` no longer loads and raises
  `ModuleNotFoundError`; a pickle that names the owning module, such as `designopt.sso._component_trimming`, still
  loads.
- Interface change (no alias): public types no longer live in underscore modules. `_work.py` is renamed
  `model_work.py` (`ModelWorkPolicy`, `ModelWorkSummary`, `ModelWorkLimitError`), and `_geometry_policy.py` is
  renamed `geometry_policy.py` (`GeometryWorkPolicy`, `GeometryEvidence`, `GeometryUnavailableError`). The root and
  `designopt.sso.regions` still list the names that they listed before.
- Import time (fresh processes, median of 9 paired runs on the development machine, where
  `import numpy, scipy.optimize` takes 0.84 s). The comparison root is a lazy (PEP 562) root rebuilt over the current
  modules, so only the root design differs; it is not the exact earlier root. `import designopt.sso` takes 1.03 s,
  against 0.005 s for the lazy root. The typical import
  `from designopt.sso import BoxSsoOptions, MappingEvaluator, optimize_box` takes 1.02 s, against 0.98 s. Requesting
  every root name takes 1.01 s, against 1.52 s, because the root no longer loads Matplotlib. The X-Ray application
  start (`import designopt.xray`) takes 1.49 s with either root. Python imports a package before its submodules, so an
  import of any submodule, such as `designopt.sso.xray`, now also imports every root owner, including
  `designopt.sso.batch`. That import does not load `scipy.stats`, because `designopt.core.sampling` now imports it
  only inside the Latin-hypercube sampler. Medians of cases that do the same work differ by up to about 0.07 s
  between runs.
- Interface change (no alias): `CommonSsoOptions.logging_level` uses the standard Python `logging` severities, with
  the value rule of `designopt.surrogate`. It accepts an integer severity, such as `logging.INFO` (20), a
  case-insensitive standard level name (`"debug"`, `"info"`, `"warning"`, `"error"`, `"critical"`), `"off"`, or
  `None`. The former names `"all"` and `"trace"` now raise `ValueError`. `None` is new and equals `"off"`.
  Behavior change: an integer is now a standard severity, not the former index 1--7. Before, `logging_level=4` meant
  `info`; now it is severity 4, below DEBUG (10), so the run also writes the DEBUG label-count records. Before,
  `logging_level=logging.INFO` (20) raised `ValueError`. The default `"info"` and the records that each standard name
  selects are unchanged. The batch option `LoggingLevel` follows the same rule, except for `None`:
  `batch_sso_stochastic_analysis`, `iter_batch_sso_stochastic_analysis`, and `sso_stochastic_options` treat a `None`
  option value as blank, which keeps the inherited or default value, so use `"off"` there and in batch tables to
  disable records. `CommonSsoOptions.allows_logging` takes a standard integer severity, such as `logging.WARNING`,
  instead of a former level name.
- Documentation: the library adds no log handlers, which follows the `logging` convention for libraries. By default,
  Python displays only WARNING and higher records. Call `logging.basicConfig(level=logging.INFO)` to display the
  per-iteration progress records. The examples `solution_space_sphere.py`, `tutorial_02_box_solution_space.py`, and
  `tutorial_09_component_solution_space.py` now do this in their `__main__` block.
- Removal (no alias): `CommonSsoOptions.random_state` and the method `CommonSsoOptions.random_generator` are
  removed, with the precedence rule between them and the `rng` keyword. The `rng` keyword of `optimize_box` and
  `optimize_components` is the only source of randomness of a run. The batch option `RandomStream` (Python
  `random_stream`) and the callback-option spelling `random_state` are removed with it; a batch case or table can no
  longer set its own generator.
- Interface change (no alias): `run_batch`, `iter_batch`, `batch_sso_stochastic_analysis`, and
  `iter_batch_sso_stochastic_analysis` rename `seed` to `rng`. The batch builds one starting generator with
  `numpy.random.default_rng(rng)` and gives every case a full copy of it, made with
  `designopt.core.sampling.copy_generator`. Before, a batch `seed` overrode each case `random_state`, and each case
  state could differ. Behavior change: the full copy also keeps the seed sequence, so samplers that spawn child
  generators, such as Latin-hypercube sampling, now draw the same values in every case and in every batch run with
  the same integer `rng`; before, each case copy had a new seed sequence from fresh operating-system entropy, so
  these draws differed between cases and between runs. Draws from the bit state are unchanged.
- New option: every SSO function with an `rng` parameter accepts an integer seed as well as a `Generator` or `None`,
  converted by `numpy.random.default_rng`: `optimize_box`, `optimize_components`, `trimming_order`,
  `plot_selective_projection`, `evaluate_selective_projection`, the X-Ray session methods, the family grouping and
  component optimizers, `genetic_assignment_metaheuristic`, and `CommonDesignOptions.rng`. A supplied Generator gives the
  same draws as before.
- Interface (no alias): `XRayDomain.configure` accepts option field names only, such as `number_samples_per_plot`.
  A CamelCase option name, such as `NumberOfSamplesPerPlot`, raises `ValueError`. The workbook reader keeps the
  CamelCase option-name table, so workbook `Other Options` descriptions still accept field names and CamelCase names.
- Interface (no alias): `plot_box` drops the `YValue` spelling of `y_value`. A `YValue` keyword now reaches
  Matplotlib, which rejects it.
- Interface (no alias): `plot_selective_projection` always returns a `SelectiveProjectionPlotResult` with the figure,
  the axes, the projection records, the initial generator state, and the effective options. The `return_result`
  option and the `(figure, projections)` pair are removed; read `result.figure` and `result.projections`.
- New option: `plot_candidate_space_1d`, `plot_candidate_space_2d`, and `plot_candidate_space_3d` take
  `dimensions`, the axis order of the displayed coordinates. `plot_region` passes its `dimensions` through this
  keyword. Before, it passed a private `_dimensions` value inside the Matplotlib keyword arguments.
- Behavior change (limits): `XRayResourceLimits` accepts any positive finite value directly. The confirmation phrase
  (`TRUSTED_ADVANCED_CONFIRMATION`, `with_trusted_advanced_override`), the trusted-destination binding
  (`validate_output_destination`), and the mandatory absolute caps are removed. The domain-size, computation,
  output, memory-estimate, wall-time, sheet-count, and theme-size limits keep their defaults and checks.
- Behavior change (limits): the workbook file, archive, worksheet, and literal limits move from `XRayResourceLimits`
  to the shared `designopt.core.InputLimits`, passed as `parse_xray_workbook(..., input_limits=...)`. The ten fields
  `maximum_workbook_bytes`, `maximum_archive_members`, `maximum_archive_expanded_bytes`,
  `maximum_archive_compression_ratio`, `maximum_worksheet_rows`, `maximum_worksheet_columns`,
  `maximum_worksheet_cells`, `maximum_string_length`, `maximum_literal_depth`, and `maximum_literal_elements` are
  removed from `XRayResourceLimits`. The default worksheet caps rise to the shared values: 200,000 rows instead of
  50,000, 1,024 columns instead of 128, and 5,000,000 cells instead of 1,000,000. The file, archive, text, and literal
  defaults are unchanged. A workbook between the old and new caps is now read instead of rejected.
- Efficiency: `XRaySession.export_results_table` counts the encoded bytes while it writes, so each row is formatted
  once instead of twice. The count is exact, as before. Above `maximum_output_bytes` the export stops and removes
  its temporary file; the error now reports the bytes counted when it stopped, not the full table size.
- Behavior change (figures): `plot_sso_comparison_box_component_metrics` drops `close_after_saving`. Its figures are
  unmanaged `Figure` objects that pyplot never registers, so the option closed nothing. In `plot_batch_box_metrics`
  and `plot_batch_component_metrics`, `close_after_saving` stays: it closes the per-run pyplot figures of
  `plot_box_metrics` and `plot_component_metrics`. Its documentation now says so.
- Internal: the projection core module `_xray_evaluator` is renamed `_projection`, because
  `evaluate_selective_projection` and the X-Ray session both use it.

- Correctness fix (result signal): Box X-Ray sessions apply the domain's `marker_colors_criterion` when they compute
  `requirement_violated`. Before, a session always used `"worst"`, while the session record reported the configured
  criterion. `"random"` draws one violated requirement from the sampling generator after the samples of each pair,
  so seeded `"random"` results change. `None` computes with `"worst"`. `XRayProjectionResult.evaluation_options`
  records the criterion that a result used.
- Behavior change: `plot_projection` draws model-rejected rows as their own category, crosses in the
  new `rejected_color` (default `"C4"`, purple), styled by `bad_options`. The gray category holds only physically
  infeasible rows and is labeled `"physically infeasible"`. Before, rejected rows joined the gray category labeled
  "physically infeasible or model rejected". New options: `requirement_labels` names the requirement categories, and
  `plot_solution_box=False` omits the box outline. A caller `color`, `facecolor`, or `facecolors` option now replaces
  the default category color; before, `color` raised `ValueError` and `facecolors` was ignored. A requirement color
  given as one red-green-blue (RGB) triple colors a three-row category correctly; before, Matplotlib mapped the three
  numbers onto its colormap. An empty `requirement_colors` sequence raises `ValueError`.
- Correctness fix: `MarkerSize` in X-Ray plot options is a marker diameter in points. The sample-class options
  (`plot_options_good`, `plot_options_bad`, `plot_options_physically_infeasible`) store the scatter marker area
  `s = MarkerSize**2`; before, they stored `s = MarkerSize`, so a 10-point marker had the area 10 instead of 100. The
  line options (`plot_options_intervals`, `plot_options_box`, `draggable_line_options`) store `markersize`,
  `markerfacecolor`, and `markeredgecolor`; before, they received the scatter names, and `plot_options_box` with
  `MarkerSize` made the application fail at construction. A nonpositive `MarkerSize` raises `ValueError`.
- Correctness fix: direct assignment to an `XRayDomain` option field runs the checks of `configure`. Before,
  `domain.marker_colors_criterion = "bogus"`, `domain.monitor = -3`, or `domain.patch_alpha = 7` was stored.
- Correctness fix: workbook theme fills read Excel theme colors 0 to 3 as light 1, dark 1, light 2, and dark 2.
  Before, they used the scheme order dark 1, light 1, dark 2, light 2, so theme color 0 (white) became black. A scheme
  entry without a valid color keeps its position, so it cannot shift later colors.
- Behavior change: `XRaySession.export_results_table` and `export_npz` raise `FileExistsError` when the destination
  exists, before they write anything. Before, they replaced an existing file silently.
- Correctness fix: `plot_intervals` raises `ValueError` (or `TypeError` for nonnumeric values) for an input that is
  neither one valid box nor a nonempty sequence of valid boxes. Before, an invalid box array drew nothing and
  returned no artists.
- Correctness fix (result signal): the sample-count view of `plot_box_metrics` and `plot_component_metrics` plots
  the acceptable-and-useful (or good) count only when the metrics record it. Before, a missing series was replaced by
  `evaluations * purity`, which is the acceptable count, under the acceptable-and-useful label.
- Interface: `XRaySession` uses identity equality and hashing and supports weak references. Equality of two sessions
  compared their fields before; a registry can now hold a session by a weak reference.
- Correctness fix: `growth_rate_adaptation_linear` takes the `GrowthAdaptationStrategy` call `(purity, target_purity,
  dimension, acceptable_fraction_of_increase)` and ignores the last two arguments. Before, it took two arguments, so
  `growth_adaptation=growth_rate_adaptation_linear`, and the batch option `GrowthAdaptationFactorFunction` with it,
  raised `TypeError` at the second exploration iteration. Direct callers pass the two extra arguments.
- Correctness fix: component SSO applies the configured final leanness (`ALWAYS` or `END_ONLY`) after every stop
  reason, as box SSO does. Before, a `work-limit` or `geometry-unavailable` stop skipped it, so the returned regions
  kept geometry that no useful sample supports: an `END_ONLY` run on [0, 1], whose rows above 0.6 are not useful,
  returned [0, 1] instead of [0, 0.69] after a model-row stop. Results change for such stops. An unavailable final
  leanness no longer replaces an earlier `work-limit` or `geometry-unavailable` reason; the last record keeps its
  evidence.
- Correctness fix (result signal): each model-work operation keeps its own row ledger. An operation is an optimizer
  run, one `evaluate()` call of a composite evaluator, or one `evaluate(..., model_work=...)` call. A model row counts
  in every enclosing operation. Before, all nested operations shared the outermost counter: an optimizer run inside
  an evaluator call ignored its own `model_work` cap and reported 0 rows, and the `model_work` in the metadata of a
  `MultiFidelityEvaluator` or `CompensationEvaluator` call inside a run reported the run's cumulative rows (8 rows for
  a 4-row call). Interface (no alias): `evaluate` drops its private `_work_budget` and `_channel` keywords.
- Correctness fix (result signal): Box X-Ray optimization counts each model row once. The quantity-of-interest mask
  adapter that the X-Ray domain puts around its evaluator now declares itself a composite evaluator, so only the rows
  of the wrapped model count. Before, both the adapter call and the model call counted the same rows: a 4-row batch
  reported 8 model rows, and `ModelWorkPolicy(4)` stopped the run with `work-limit` before the model ran.
- Behavior change: the `model_work` cap of `MultiFidelityEvaluator` and `CompensationEvaluator` limits each
  `evaluate()` call. Before, a nested evaluator cap became a permanent cap of the enclosing run:
  `MultiFidelityEvaluator(..., model_work=ModelWorkPolicy(8))` stopped `optimize_box` with 4-row batches after two
  iterations. Now such a run completes; `CommonSsoOptions.model_work` limits the whole run, including the rows of
  nested calls. The `summary` of `ModelWorkLimitError` describes the operation whose cap rejected the batch.
- Behavior change: `MultiFidelityEvaluator` sends every row with a `+inf` low-fidelity deficit to
  high fidelity, whatever the decision returns, and `is_uncertain` includes these rows. `+inf` rejects a row without
  a usable estimate. Before, such a row kept `+inf` unless the decision selected it. Results change for these rows,
  and the rule can add high-fidelity model rows beyond the rows that the decision selects.
- Breaking: remove the declared-schema and validity-column
  subsystem. Removed: the module `designopt.sso.evaluation_schema` and the export `EvaluationSchema`; the
  `low_schema` and `high_schema` fields and `get_channel_schema()` of `MultiFidelityEvaluator`; `get_channel_schema()`
  of `FastForwardEvaluator` and `CompensationEvaluator`; the `MultiFidelityOutput` fields
  `performance_validity_column`, `physical_validity_column`, `raw_performance_deficit`, and
  `raw_physical_feasibility_deficit`; and the `FastForwardEvaluationOutput` properties `performance_validity_column`
  and `physical_validity_column`.
  - `FastForwardEvaluator` with `treat_designs_outside_prediction_range_as_bad=True` gives an out-of-range row `+inf`
    in every deficit column of its group instead of appending a validity column, so the deficit width equals the
    number of predicted quantities. The raw deficits and the range masks stay in the metadata. An out-of-range row is
    now model rejected, and inside `MultiFidelityEvaluator` it reaches high fidelity.
  - Without range checking, `FastForwardEvaluator` no longer compares the prediction width with the training width.
    With range checking, a mismatch still raises `ValueError`.
  - An empty `MultiFidelityEvaluator` batch calls the low-fidelity evaluator with zero rows. An empty
    `CompensationEvaluator` batch takes its widths from `requirement_widths` or an earlier call only.
  - Projections and Box X-Ray mark a row model rejected only by a `+inf` deficit. Active masks have one entry per
    deficit column. Box X-Ray CSV headings name deficit columns beyond the quantities `performance_<index>` instead of
    `model_validity_<index>`.
- Behavior change: a `SamplingLimitError` during candidate sampling or shape completion ends a component run with
  `work-limit`. The run keeps the last accepted regions and the records of the completed iterations, and it charges the
  attempted proposals. The new `ComponentOptimizationResult.sampler_proposals` and `sampler_batches` report the
  sampler work of the whole run, including the stopped iteration, which has no record. Before, the error reached the
  caller and discarded the completed work. The shape-completion pre-check raises `SamplingLimitError` instead of a
  plain `RuntimeError`, and a `SamplingLimitError` from `sample_component_shapes` counts the work of the earlier
  components of that call.
- Behavior change: the pass chooser `choose_component_trim_result` accepts `NumberInsideExclude`
  (fewest excluded rows inside the product) and defaults to the criteria `NumberInsideViable`,
  `NumberInsideExclude`, `NumberInsideNotExclude`. `trim_components` with `optimal_choice=None` uses the same function,
  so one rule selects the pass. Each per-pass `ComponentTrimResult` reports `residual_exclusions`. Every pass and
  every cut diagnostic counts exclusions against the rows listed in any removal order, so passes with
  different orders are compared on the same rows. Before, the batch chooser rejected `NumberInsideExclude` and
  defaulted to two criteria, and each pass counted only the rows of its own order. Changed results: batch runs with
  `TrimmingOptimalChoiceOptions` can select a different pass, and so can `trim_components` calls whose order columns
  list different rows. Default runs are unchanged, because the built-in orders list the same rejected rows in every
  column.
- Removal (no alias): `component_trimming_cost`, `component_trimming_component_choice`, and
  `component_trimming_optimal_choice`. These mask selectors had no caller and duplicated the
  diagnostic strategies `preserve_viable_cut_cost`, `balanced_component_choice`, and `choose_component_trim_result`,
  onto which batch options map these names.
- Removal (no alias): the grouped retention switches `save_samples`, `save_labels`, and `save_spaces`, and the record
  field `labels`. Each duplicated data that an individual flag stores. Use `save_evaluated_samples`; the label flags
  `save_design_score`, `save_is_good_performance`, `save_is_physically_feasible`, `save_is_acceptable`, and
  `save_is_useful`; and the box and region snapshot flags. `save_evaluation` stays: it retains the complete
  evaluation, the only record of the raw deficits, and also fills `evaluation_output`. Batch `SaveIterationAllData`
  sets the individual flags.
- Interface: `designopt.sso` exports `SsoTerminationReason`, `BoxIterationRecord`, `ComponentIterationRecord`,
  `IterationTimings`, and `sso_stochastic_options`.
- Documentation fixes: the default `scipy_compensation_optimizer` method is `"SLSQP"`;
  `CompensationOptimizationStep.score` is one score of the design; `ComponentTrimmingControls` carries no geometry
  work limit; the multifidelity and compensation evaluators document their per-call `model_work`.
- Component SSO uses one leanness function for the per-iteration and the final pass, inlines its convergence check,
  and validates sampler results once. Results are unchanged.
- Correctness fix (result signal): product-family infeasibility certificates use membership boxes. A membership box is
  a box outside which a region's `classify` accepts no design; the new read-only `RegionQuery.membership_box` returns
  it, or `None` when the region gives none. `common_bounds`, the common-design search box, and the witness bounds of
  every group intersect the membership boxes with the declared `bounds`; product-family:PF03 states this rule, its
  certificate names, and the reason for keeping the declared bounds.
  - Membership boxes: `BoundingBoxRegion` the fitted `box` (else `bounds`); `PlanarRegion` its envelope and
    `CornerRemovalRegion` its `sampling_box`, which is its envelope (candidate-regions:CR03); a fitted
    `ConvexHullRegion` its `bounds`, because the facet tolerance accepts points far outside the vertex box (the wedge
    (0, 0), (1, 0.01), (1, -0.01) with tolerance 1e-3 accepts (-0.05, 0)); an unfitted hull its `sampling_box`;
    `AnalyticalRegion` its `sampling_box`, or `None` with `consider_sampling_box=False`.
  - `all_inclusive_bounds`, the proposal envelope of random grouping, now joins the `sampling_box` of each region
    (else its membership box, else its bounds). Random grouping of small boxes in a large 5-D domain now completes
    instead of raising `RuntimeError`.
  - Changed results: component-family optimization receives the tighter membership-box block bounds, so seeded results
    change.
- Interface (no alias): the product-family region protocols merge into `RegionQuery` (`bounds`, `membership_box`,
  `classify`). `FamilyRegionQuery`, `ScoredFamilyRegionQuery`, and the family `CandidateRegion` alias are removed; the
  `lower_bounds`/`upper_bounds`/`contains` adapter form and its normalized-distance score are gone. A family adapter
  now implements `RegionQuery`, and its `classify` must return a `RegionClassification`. The family result record
  `OptimizationResult` is renamed `SubproblemResult`, so it no longer shares its name with the point-optimization
  result.
- Performance: the common-design search validates its regions once per search instead of once per score row, and
  classifies each row once: the default score and the membership labels come from the same classification. The
  incumbent keeps the feasibility computed when its row was scored, so known designs are not classified and checked
  against the constraints again. Results are unchanged for repeatable region and constraint functions.
- Correctness fix: `group_boxes` reports the exact intersection of each group's boxes. Before, a later coordinate
  could drop the box that set an earlier lower bound, so the reported box was a smaller box around the stabbing point.
  For A = [0, 3] x [2, 3], B = [2, 3] x [0, 1], C = A, the group {A, C} now shares [0, 3] x [2, 3] instead of
  [2, 3] x [2, 3]. The grouping itself is unchanged.
- Correctness fix: `sample_set_hit_and_run` rejects a custom `selection_strategy` result that is not an exact integer
  index vector. Before, `[0.9, 1.9]` was cast silently to the rows `[0, 1]`.
- Behavior change: rejection samplers that reach `maximum_evaluations`, `maximum_evaluations_per_component`, or
  `maximum_batches` before they fill the sample raise the new `SamplingLimitError` (a `RuntimeError`, exported from
  `designopt.sso.regions`). It keeps `attempted_count`, `batches`, `accepted_count`, `requested_count`, the exhausted
  `limit`, and the stopped `component`. Cancellation still raises a plain `RuntimeError`.
- Behavior change: the proposal unit of the samplers is one component-region membership test. `sample_all_feasible`
  tests each complete design against all `k` component regions, so it reports `attempted_count = k * n` and its
  `maximum_evaluations` cap admits `k` units per complete design. Before, it counted complete designs, unlike
  `sample_individual_feasible`.
- Behavior change: a `SearchDiagnostics` snapshot in a completed product-family result is read-only. Assigning to or
  deleting a field raises `dataclasses.FrozenInstanceError`.
- Interface: remove parameters without effect. `PlanarRegion.updated` no longer takes `parallel_tolerance`: its cheap
  pass always compared directions by decimal rounding.
- Behavior change: `corner_removal_candidates` defaults to `use_vectorized_operations=False`, as
  `CornerTrimmingOptions` does. Both modes give the same masks and cuts; the default now uses the smaller workspace.
- The hull error for a box with too many corners names its fixed limit of 100,000 corner points instead of a
  nonexistent `maximum_candidates` argument. Since candidate-regions:CR01, the first fit of a pending hull raises it.
- Behavior change: the batch-table reader applies the literal limits of its `InputLimits` (`maximum_string_length`,
  `maximum_literal_depth`, and `maximum_literal_elements`) as given, also when they are raised above the defaults.
  Before, the core literal parser capped them at 1,000,000 characters, depth 32, and 100,000 elements. X-Ray workbook
  parsing is unchanged; it now passes its literal limits to the parser as one `InputLimits` object.
- Behavior change: the package requires SciPy 1.12 or later (`scipy>=1.12,<2`) instead of 1.11.4. SciPy 1.12 also passes
  the `intermediate_result` record to `differential_evolution` callbacks, so the point SciPy adapters can record
  backend observations without extra objective calls.
- Packaging: the wheel and sdist builds ignore `.gitignore` (`[tool.hatch.build] ignore-vcs = true`). The explicit
  package list defines the build inputs, so a subpackage named like an ignored folder (for example `lib/`) can no
  longer drop out of the archives silently.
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
  batches (since R2-039 a fixed internal batch of 16384 rows; before, `redundancy_batch_size`). It counts the retained cuts that remove each representative and tests the cuts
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
- Behavior change, reverted by candidate-regions:CR07 (the default is 1 again): the default
  `PlanarRegion.check_redundancy_cadence` was 5 instead of 1, so the detailed redundancy check ran at every fifth
  update. `CornerRemovalRegion` keeps its default 10. The evidence below records that intermediate change.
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
  exceeded it. This allocation guard had no documented need. Calls below the old cap give identical results.
  (product-family:PF01 later also removes the enumeration budgets `maximum_vectors` and `maximum_patterns`.)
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
  - `XRayDomain.plan_workload` also checked proposed edits, so one planner replaced three names. R2-061 later
    removed the proposal arguments, because edits no longer check the total-sample rule.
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
  - Removed `create_work_plan` and `validate_projection_workload`. `plan_workload` plans the stored configuration
    (R2-061 removed its proposed-record keyword arguments).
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
  - `clique_compatible_groups` and `validate_component_commonality` take one `common_design` argument: `None`, a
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
    unset operation value fell back to the option value.
  - The `subproblem_optimization_cache` and `partial_commonality_pattern_cache` parameters and the
    `MetaheuristicFamilyResult` properties of the same names are removed (product-family:PF15 removes the shared
    cache that replaced them).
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
  cuts. `CornerRemovalRegion.redundancy_batch_size` stayed here as the proof batch size; R2-039 removed it later.
  Results are unchanged.
- Behavior change: `maximum_iterations` of `BoxSsoOptions` and `ComponentSsoOptions` is an optional total with
  default `None`. Each phase iteration limit comes from one source. Two explicit phase limits run as given, and one
  explicit limit leaves `max(0, total - explicit limit)` to the other phase; otherwise, the total allocates each
  missing phase limit, and `None` means a total of 40. This is the precedence rule ("a
  nonempty phase setting takes precedence over its generic setting"); `phase_iterations()` returns the executed
  limits. Evaluation caps take no part (sso-search:SSO-01). A contradictory total is not reported; read
  `phase_iterations()` to see what runs. An interim rule raised `ValueError` when the total differed from the sum of
  two explicit phase limits or was smaller than one explicit limit; the parent override of the round-2 decision
  removed it, so these options are accepted again (R2-053). `maximum_iterations=None` now means the default
  total instead of raising `ValueError`. Runs that set no total are unchanged; the default gives 20 iterations to each
  phase.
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
- Behavior change: sso uses the core evaluator contract, `designopt.core.DesignEvaluator`; import it from
  `designopt.core` (see the core-import entry above). Its `evaluate` method takes the batch by position and is annotated to return `DesignEvaluation`.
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
- Behavior change: Objects that `designopt.sso.xray` and the former `designopt.sso.component` re-export keep the
  module name of their owning private module. Before, these modules changed `__module__` to their own name.
  Class representations, `help`, tracebacks, configuration descriptors, and new pickles now show names such as
  `designopt.sso._component_trimming.ComponentTrimResult` and `designopt.sso._xray_types.DesignVariable`.
  `inspect.getsource` now finds the source of these objects. Before, it raised `OSError`.
  Pickles saved before this change that name `designopt.sso.xray` still load, because that module still exports the
  names. Pickles that name `designopt.sso.component` no longer load, because that module is deleted (see the removal
  entry above).
- Behavior change: `designopt.sso.xray` no longer exports the private helpers `_theme_colors` and `_worksheet_rows`.
- Behavior change: `planar_cut_candidates` and `planar_trimming_candidates` move to `designopt.sso.regions.planar`.
  `corner_cut_candidates` and `corner_removal_candidates` move to `designopt.sso.regions.corner`.
  `designopt.sso.regions.trimming` keeps only `PlanarTrimmingOptions`, `CornerTrimmingOptions`, and their shared helpers,
  so the four names are no longer importable from it. `designopt.sso` exports `planar_cut_candidates`,
  `planar_trimming_candidates`, and `corner_removal_candidates`; import `corner_cut_candidates` from
  `designopt.sso.regions.corner`.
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
  and `plot_selective_projection` (xray-projection:XRP-11 restores `maximum_total_samples` with the default
  2,000,000). Remove the unused `XRayResourceLimits.from_policy` adapter.
  These functions no longer raise `OverflowError`, `RuntimeError`, or `ValueError` for the removed caps.
  The trimming-candidate cap no longer makes a trimming search incomplete. This cause of `work-limit` no longer occurs.
  The operation-total proposal cap no longer stops a component run with `work-limit`.
  A bound sampler `maximum_evaluations` still stops a component run with `work-limit` before sampling.
  A region measure that raises `GeometryUnavailableError` with status `work-limit` still stops a component run with
  `work-limit`; built-in measure estimates have no sample cap since candidate-regions:CR08.
  Scientific budgets stay: iteration and evaluation budgets, `model_work`, `maximum_trimming_passes`, region `maximum_candidates`,
  sampler `maximum_evaluations` and `maximum_batches`, geometry `maximum_cells` and `maximum_linear_programs`, and the
  family `evaluation_budget`.
  Results of runs that no removed limit stopped are unchanged.
- Box and component runs that end with `no-valid-sample` (named `invalid-consolidation-sample` before
  sso-search:SSO-16) without any acceptable sampled design now log a warning to check the initial design. An infeasible initial design typically causes this. The status is unchanged.
- Behavior change (approved result change): corner and planar region updates, and corner growth, keep only the coordinate
  extrema of earlier evidence. They add the new samples, moved copies, and cut anchors.
  Before, every earlier row stayed, so evidence and measure cost grew each iteration and runs stopped early with `work-limit`.
  On the separable two-component test, default runs now complete 40 iterations with region lengths near the exact 2 and 1.
  Region shapes differ from earlier releases from about iteration 4. Measure estimates use fewer samples, so they are less precise.
- Behavior change: `optimize_components` ends with `work-limit` when a region measure raises
  `GeometryUnavailableError` with status `work-limit`, which is still a `ValueError`. Before, the error escaped and
  the run crashed. The run keeps the last regions that have a measure. Built-in planar and corner estimates have no
  sample budget since candidate-regions:CR08, so they no longer raise this error.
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
