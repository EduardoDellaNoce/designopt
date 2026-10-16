# Solution space optimization application programming interface (API)

The `designopt.sso` namespace, the shared import-name family, provides box and component solution space optimization (SSO), batch studies, product-family design, and the Box X-Ray engine.
See [Box X-Ray](xray.md) for its workflow.

## Design evaluators

Each optimizer consumes the `DesignEvaluator` protocol.
A protocol specifies the methods and input/result rules that an evaluator must provide.
`MappingEvaluator` adapts a `designopt.core` mapping and requirement space to that protocol.
An adapter presents an existing implementation through another interface.
Structural typing accepts any evaluator with the required interface, without requiring inheritance from a shared implementation.
Three further adapters share the same contract:

- `FastForwardEvaluator` substitutes a trained surrogate for the mapping;
- `MultiFidelityEvaluator` runs a fast evaluator and sends uncertain samples to an expensive evaluator.
  The evaluator always calls the decision callable, a function or object invoked like a function, as `decision(samples, low_evaluation)`.
  Therefore, escalation can depend on design values as well as deficits.
  `score_threshold_decision(samples, evaluation, ...)` supplies the deficit-only policy and ignores the sample values.
- `CompensationEvaluator` splits variables into fixed A-space variables and optimized B-space variables.
  For each A-space sample, run an inner optimization, using `scipy_compensation_optimizer` by default. Full-design bounds, a full-design
  `b_space_initial_design`, and an optional full-design `component_index` are
  split by the same mask, and are read back as `a_space_lower_bound`,
  `a_space_upper_bound`, `a_space_initial_design`, and
  `a_space_component_index` for a downstream component SSO run in A-space.

All four return a `DesignEvaluation` containing sample-major
`performance_deficit`, `physical_feasibility_deficit`, and optional `metadata`.
Performance and physical satisfaction labels come from their respective deficits.
The selected requirement space combines those labels into acceptance and usefulness.
The retained `score` comes from independent performance scoring; Omega does not change it.
A zero-column channel means that category has no requirements.
Sample-major arrays have one sample per row. A channel groups responses of one category.
`RequirementSpace` and `requirement_space_labels` produce separate acceptable and useful labels.
`good` means that all performance requirements are satisfied.
`feasible` means that all physical requirements are satisfied.
A requirement is satisfied when its deficit is at or below zero.
A zero-column category is satisfied for every row.
`CommonSsoOptions` defaults to `RequirementSpace.OMEGA_2` for both box and component optimization.

| Requirement space | Acceptable label | Useful label |
| --- | --- | --- |
| Omega-0 (`OMEGA_0`) | `good` | Every row |
| Omega-1 (`OMEGA_1`) | `good AND feasible` | Every row |
| Omega-2 (`OMEGA_2`), the default | `good` | `feasible` |
| Omega-3 (`OMEGA_3`) | `good OR NOT feasible` | `feasible` |

Acceptance controls sampled purity and which designs cause trimming.
Usefulness controls the useful-sample fraction in the default region measure.
The labels therefore answer different questions.
Under Omega-0, physical requirements affect neither label.
Under Omega-1, a physical violation is unacceptable and can cause trimming.
Under Omega-2, performance acceptance is independent of physical feasibility.
A performance-good, physically infeasible row counts toward purity but does not count as useful.
Under Omega-3, physically infeasible rows are acceptable but remain not useful.
They do not cause rejection solely because they cannot satisfy physical requirements.
A physically feasible row must still satisfy performance requirements to be acceptable.

These rules let the optimizer treat excluded physical designs differently from poor-performing feasible designs.
Choose the convention that matches the scientific meaning of the requirements.
Neither label proves that unsampled designs satisfy them.
Read the [core evaluation reference](api/modules/designopt/core/evaluation.md) for the Boolean rules and deficit contracts.

`CommonSsoOptions.performance_scoring` and `physical_scoring` accept immutable
`designopt.core.DeficitScoringPolicy` values. The same policies can be passed to
`label_evaluation` and `score_threshold_decision`; box and component retained
scores follow the effective policy. Immutable policy values cannot be changed after creation. Weights, named good/bad scorers, and scorer
options change ranking. Boolean satisfaction still comes from deficits at or
below zero, including when a callback deliberately changes a score's sign.

Compensation returns selected evidence from the starts and solver results examined for each A-space row.
A satisfactory, physically feasible start can end that row's search when `skip_optimization_if_feasible` is enabled.
A successful solver start can also end the search before every available start is tried.
`maximum_optimizations` caps solver starts separately for each input A row.
Fewer starts can reduce model work and change the compensation found.
A returned violating design does not prove that no satisfactory compensation exists.
The default optimizer is a local search, so it does not certify a global optimum.

`precomputed_optimal_sample` supplies nearby B-space starting coordinates.
The evaluator combines those coordinates with the current A row and evaluates that full design again.
A nearby prior solution does not prove current requirement satisfaction.
Smooth changes in compensation can make these starting guesses useful; sharp changes can make them poor guesses.
The separate `model_work` policy bounds physical model work across the operation.
Read the [evaluator reference](api/modules/designopt/sso/evaluation.md) for shortcut, cache, and limit settings.

Full-design compensation bounds also constrain caller-fixed A coordinates.
Outside A rows are rejected before any base model work, with both A-only and
enabled full-design inputs. B-only bounds declare no A domain. Empty
compensation batches perform no model work and preserve declared
`requirement_widths=(performance_width, physical_width)` or widths observed on
a prior nonempty call; an unknown response-column layout raises `ValueError` naming
`requirement_widths`. Deterministic compensation calls produce repeatable results for the same inputs.
They reuse their saved evaluations of identical B designs during solver work and final verification.
This is memoization: the evaluator caches a result for reuse when the same B design is requested again. Set
`noisy_repeats=True` explicitly to request fresh repeated work.

`FastForwardEvaluator` snapshots numeric limits, defaults, and option arrays,
including after pickle restoration. Its fitted models remain the same caller-supplied objects,
so later deliberate model refitting remains observable.

## Box solution spaces

Purity is the fraction of sampled designs acceptable under the selected requirement space.
A region measure scores its size using the selected measure function.
The default box measure multiplies interval-length products by the fraction of samples labelled useful.
This factor discounts geometry with fewer useful samples. Neither metric proves that every contained design is acceptable.

`optimize_box(evaluator, initial_box, design_space, options=BoxSsoOptions())`
grows a box outward from a feasible seed and trims it back whenever sampling
finds unacceptable designs, alternating exploration and consolidation phases
until the schedule in `CommonSsoOptions` is exhausted. `BoxSsoOptions` adds
box-specific controls: the growth-rate adaptation strategy
(`growth_rate_adaptation_linear`, `_volume`, `_volume_conservative`, or a
custom `GrowthAdaptationStrategy`), the trimming measure (`box_measure_volume`
or `box_measure_minimum_length`), and the trimming passes
(`TrimmingPasses`). `trim_box`, `sample_box`, `make_box_lean`, and
`trimming_order` are the individual operations `optimize_box` composes;
`trimming_order` defaults to `TrimmingOrderMode.BOTH`, the
`OrderPreference='score'` two-direction search.
The ascending and descending score orders use independent stable sorts.
When scores tie, both orders retain the input sample order.
`postprocess_box` and
`plot_box_metrics` summarize a `BoxOptimizationResult` (purity, measure,
growth rate, and cumulative evaluations/time per iteration).

### Phase stopping and growth

Both box and component optimization default to fixed phase iteration schedules.
`fixed_exploration_iterations=True` disables exploration early convergence.
`fixed_consolidation_iterations=True` disables consolidation early convergence.
Work limits, invalid evaluations, and caller stops can still end a run.
Set the corresponding flag to `False` to enable its convergence criterion.
`maximum_exploration_iterations` and `maximum_consolidation_iterations` limit their respective phase allocations.
The optional total `maximum_iterations` (default `None`, a total of 40) or the evaluation budget allocates a missing phase limit.
A total that disagrees with explicit phase limits, or that competes with the evaluation budget, raises `ValueError`.

Exploration convergence requires successful trimming, `exploration_purity`, and sufficiently small normalized geometry change.
The default exploration purity is `0.95`.
Component comparisons also require complete geometry evidence for every component.
Unavailable evidence cannot establish convergence.
For two corner-removal regions, geometry change compares canonical exposed-face arrays in normalized domain coordinates.
Canonicalization rounds coordinates to twelve decimal places.
If array shapes or face-axis columns differ, the reported change is one.
Otherwise, change is the largest corresponding face-coordinate difference; matching empty arrays give zero.
The face representation supplies a proxy for geometry change.
It does not explicitly test connectivity or calculate Hausdorff distance.
Hausdorff distance measures the largest distance from either set to its nearest point in the other set.
Read the [geometry reference](api/modules/designopt/sso/regions/geometry.md) for the comparison rules.
Consolidation uses `consolidation_purity`, default `1.0`, without the exploration geometry-change criterion.
An already-pure consolidation sample can avoid trimming.
This separates evidence of stable exploration geometry from evidence of consolidation purity.
Read the [SSO options reference](api/modules/designopt/sso/models.md) for thresholds and schedule rules.

`adaptive_growth=True` adjusts the exploration growth rate after sampled work.
The default initial `growth_rate` is `0.1`. An initial rate must be finite and nonnegative.
The default adapted-rate clipping interval is `[0.0, 0.2]`.
This interval does not clip the initial rate.
Adaptation clips sampled purity, then the growth factor, then the resulting growth rate to their separate configured intervals.
Clipping replaces an out-of-range value with the nearest interval endpoint.
`target_accepted_fraction`, default `0.7`, guides the built-in growth adaptation.
With `do_not_adapt_on_full_purity=True`, full sampled purity retains the preceding rate before any adaptation or clipping.
That retained rate can therefore lie outside the adapted-rate interval.
During adaptive exploration, purity below `minimum_purity_reset`, default `0.15`, restores the preceding geometry.
This rollback protects the retained candidate from a growth step with insufficient acceptance evidence.
Adapted-rate bounds limit subsequent adapted expansion; the purity and factor bounds limit adaptation sensitivity.
Changing these controls can change both work and the final sampled solution space.

### Trimming search breadth

A trimming anchor is a viable sample that a pass protects.
Each pass tests the supplied removal orders under its anchor choice.

| `TrimmingPasses` | Search behavior |
| --- | --- |
| `SINGLE` | Try unanchored passes only. |
| `FULL` | Try unanchored passes and each initially viable anchor. |
| `REDUCED` | Try unanchored passes, then reduce further anchor work using retained-anchor evidence. |

Box optimization defaults to `FULL`. Component optimization defaults to `REDUCED`.
For boxes, reduced search combines retained anchors across removal orders for one anchor choice.
It can stop when that union contains every available anchor.
The initial unanchored choice can also meet this condition.
For components, reduced search skips anchors retained by the best order pass for the current anchor.
That pass need not be the globally selected best result.
Reduced or single search saves work by omitting candidates that full search can examine.
The omitted candidates can change the selected geometry; a cheaper policy does not promise identical quality.
Explicit pass caps retain available evidence and report incomplete work.
Read the [box](api/modules/designopt/sso/box.md) and [component trimming](api/modules/designopt/sso/component.md) references for the distinct policies.

## Component solution spaces

`optimize_components(evaluator, initial_design, design_space, component_layout, options=ComponentSsoOptions())`
finds one independently shaped candidate region per component instead of a
single box. Each candidate region owns its geometric trimming proposals,
updates, initialization, and immutable trimming options. `ComponentSsoOptions`
accepts caller-supplied `trimmer`, `optimal_choice`, and `cut_cost` strategies,
following the `ComponentTrimmingStrategy`, `OptimalComponentChoiceStrategy`, and
`CutCostStrategy` protocols. `balanced_component_choice` and
`preserve_viable_cut_cost` are the built-in strategies; `trim_components`
composes them into one trimming pass. `postprocess_components` mirrors
`postprocess_box` for `ComponentOptimizationResult`.

Each strategy kind has one fixed call with a keyword-only `controls` record.
The orchestrator passes `SamplingControls` to candidate samplers, `ShapeSamplingControls` to shape samplers,
`ComponentTrimmingControls` to component trimmers, and `BoxTrimmingControls` to box trimmers.
Built-in, wrapped, and custom strategies receive the same record and must honor it.
Set the caps through the SSO options. The package README section
[Custom callbacks](../packages/designopt-sso/README.md#custom-callbacks) states the calls and fields.

`shape_type_exploration` defaults to `ShapeType.ADVANCED`.
`shape_type_consolidation` defaults to `ShapeType.SIMPLE`.
The shape policy controls how component boundary evidence becomes full-design samples.

| Shape policy | Constructed evidence |
| --- | --- |
| `SIMPLE` | Align shape coordinates from several components in shared rows. Fill missing coordinates from the sampling box. |
| `ADVANCED` | Insert each component's shape coordinates separately into sampled feasible full-design complements. |

Advanced construction can require more rows and more complement-sampling work.
It gives separate component evidence under feasible complements.
Simple construction combines component evidence in fewer shared rows but can use different completions.
These choices can change observed rejection and selected geometry.
They are scientific sampling choices, not interchangeable calculation implementations.
Read the [component options reference](api/modules/designopt/sso/models.md) before changing the phase defaults.

`minimum_padding` and `maximum_padding` count total full-design padding rows.
Scalars and repeat-last schedules must satisfy minimum <= maximum at every resolved index.
If the schedules cross, construction rejects them before sampling or evaluation.
The maximum is a hard retained/supplemented padding bound. The reported `padding_ratio` is used padding divided by the sum of evaluated rows and used padding.
Component result choice compares final full-product viable and nonexcluded
population counts, separately from the optional history of individual cuts.

The required fourth argument is a `ComponentLayout` mapping each component's
local coordinates into the full design. For a three-variable design with the
first two variables in one component and the last in another:

```python
from functools import partial

from designopt.sso import ComponentSsoOptions, optimize_components
from designopt.sso.regions import (
    ComponentLayout,
    CornerRemovalRegion,
    PlanarRegion,
    PlanarTrimmingOptions,
)

layout = ComponentLayout(([0, 1], [2]), dimension=3)
result = optimize_components(
    evaluator,
    initial_design,
    design_space,
    layout,
    options=ComponentSsoOptions(
        candidate_factories=(
            partial(PlanarRegion, trimming_options=PlanarTrimmingOptions(trimming_slack=0.25)),
            CornerRemovalRegion,
        ),
    ),
)
```

Indices are zero based, disjoint, and complete for optimization.
Zero-based indices start at 0. Disjoint component lists share no index; complete lists cover all variables.
The initial design may be a full-design point or
box, or one candidate region per component. `candidate_factories` accepts one
factory for every component or a tuple containing one factory per component.
A factory is a function that creates a region object.
Each factory receives that component's full domain `Box`; the returned region
then initializes its geometry through `initialize_from_box(initial_box)`.
Omitting factories uses `PlanarRegion`. Supplied prebuilt candidate regions
retain their own shape and configuration.

## Candidate-region geometry

`designopt.sso.regions` implements the region protocol shared by box and
component optimization: `BoundingBoxRegion`, `ConvexHullRegion`,
`CornerRemovalRegion`, and `PlanarRegion`. The minimal `CandidateRegion`
protocol exposes design and sampling bounds, measure, retained `definition`
evidence, membership classification, and expansion. Component SSO additionally
requires `initialize_from_box(initial_box)`,
`propose_trimming(local_samples, remove_index, is_keep)`, and
`apply_trimming(samples, is_inside, information)` through the
`TrimmableCandidateRegion` protocol. Proposals return a Boolean removal matrix
with one row per supplied sample and one column per option; `True` marks a row
removed by that option. Each column has one region-specific payload, the data needed to apply that proposal.
The optimizer ranks proposals and passes the resulting inside-membership mask
and a sequence of selected payloads back to the same region.
The mask marks which samples remain inside. A custom region
implements these methods to choose its own geometry.

The vector-valued trimming criteria rank only candidates still tied after earlier criteria.
A custom local, component, or pass criterion must return one finite cost per active candidate.
These vector selector costs are minimized. Each selector uses its own documented input layout.
They differ from scalar diagnostic strategy ranks, where larger values are preferred.
An ineligible mask restricts selection while an eligible candidate exists.
If every candidate is ineligible, selection ranks all candidates in their existing order.
A returned index therefore does not certify eligibility in that fallback case.
Region leanness first tests individual safe cuts, then tests their combined update.
If the combined geometry is unavailable or unsafe, it can keep only the first safe trial.
Individually safe cuts do not prove that their combination preserves kept samples.
Read the [component trimming reference](api/modules/designopt/sso/component.md) for active-subset shapes and ordered criteria.

`PlanarTrimmingOptions` configures reference designs, geometric slack,
normalization, keep-only slack protection, and tolerance. `CornerTrimmingOptions`
configures corners to test, geometric slack, normalization, keep-only protection,
and the vectorized calculation implementation, which processes arrays of samples together.
`CornerTrimmingOptions` and `CornerRemovalRegion` default to `use_vectorized_operations=False`, processing one corner at a time.
Direct `corner_removal_candidates` calls default to `True`, using arrays with sample, corner, and coordinate axes.
Both paths retain sample-by-corner distances and removal masks. Vectorization adds larger coordinate workspace.
Supply these records through each region's
`trimming_options`. With `trimming_slack=1`, an anchor can remain at the rejected target.
The planar or corner boundary retains that target, so the proposal need not remove it.
Protection by keep evidence can also limit displacement and retain a target.
Inspect the proposal's removal mask before interpreting the trim as successful exclusion.
Read the [geometric trimming reference](api/modules/designopt/sso/regions/trimming.md) for endpoints and protection rules.

`BoundingBoxRegion` and `ConvexHullRegion` use planar
trimming options for proposals and apply the resulting membership to their own
representations. Redundancy and growth settings also remain on their owning
regions. `AnalyticalRegion` implements queries for demonstrations, rejects
update and expansion, and does not implement the trimming lifecycle. Component
SSO rejects it as an unsupported optimization candidate before evaluation.

Corner enumeration also has built-in work-budget options: `maximum_candidates`
can cap the proposed orthants, and `maximum_work_bytes` defaults to 256 mebibytes (MiB).
An orthant selects a positive or negative coordinate direction for each variable relative to a reference point.
The work preflight checks estimated work before both scalar and vectorized distance evaluation.
Use `corners_to_test="away"` when a single orthant proposal is appropriate.

### Membership and ranking scores

A region's membership mask says which designs lie inside its fitted geometry and declared bounds.
Its score ranks designs; it is not a universal physical distance.
Planar and corner scores normally take the maximum cut deficit.
They combine it with the selected box score through another maximum.
With `include_bounding_box=True`, the default, this is the region's sampling box.
With `False`, this is the declared outer bounds.
With `compute_variant_score=True`, inside rows use a negative geometric mean of margins.
Outside rows use the Euclidean norm of positive violations.
The maximum with the selected box score still applies.
Changing this score mode preserves membership but can change ranking.

Hull scores subtract the explicit classification tolerance and clamp accepted positive roundoff residuals to zero.
They also include the outer-box score.
A facet projection has physical-distance units only when its stored normal has unit length.
Normals transformed from normalized fitting need not have unit physical length.
Read the [hull](api/modules/designopt/sso/regions/convex_hull.md),
[planar](api/modules/designopt/sso/regions/planar.md), and
[corner](api/modules/designopt/sso/regions/corner.md) references for their distinct scores and tolerances.

`sampling_box_slack`, default `0`, changes proposal bounds separately from fitted membership.
For a bounding-box region, zero uses its current candidate box.
One uses an evidence-derived box enlarged to contain that candidate.
For a hull, zero uses the tight inside-evidence box; one uses the evidence-derived box.
Its faces use projected outside evidence when available, otherwise observed extrema, and remain clipped to the outer bounds.
This is a relaxed evidence box. Slack one need not reach the full declared domain.
Without definition evidence, interpolation uses the outer bounds as its far endpoint.
An uninitialized bounding-box region uses the outer bounds directly.
Changing proposal bounds can change sampling work and observed trimming evidence without changing current fitted membership.

For `CornerCut`, a true direction removes points strictly above the anchor in every corresponding coordinate.
A false direction removes points strictly below it.
Equality with an anchor coordinate retains the point.
These coordinate-wise conditions define the removed orthant.

`sample_all_feasible`, `sample_individual_feasible`, and
`sample_set_hit_and_run` generate points inside a region;
`prune_corner_cuts` and `prune_planar_cuts` remove redundant cut candidates.
Hit-and-run defaults to ten times the requested sample count in chains per component.
`steps_per_sample=3` requests up to three transitions, not three guaranteed moves.
Failed attempts end a chain at its current point, which can repeat an unchanged seed.
The default locator uses eight bisection steps when an outside box ray needs shortening.
Its retained chord is approximate and assumes one connected membership interval, as in a convex region.
It does not enumerate disconnected line intervals.
Every proposal is checked for membership, but finite walks and selection do not guarantee independent uniform output.
The default maximum-distance selection greedily maximizes nearest distance to seeds and earlier selected rows.
It uses pooled-range normalized Euclidean distance.
The direction callback receives a centered `[-1, 1]` box in each coordinate.
More chains or transitions increase work and can change coverage; they do not provide a sampling certificate.
Read the [region sampling reference](api/modules/designopt/sso/regions/sampling.md) for counts, selectors, and stopping limits.
Generating a concrete region replaces its definition; updating it adds new
evidence while retaining the existing definition. Full component products are
classified and trimmed using the complete design's labels.
Before ranking proposals, component trimming refreshes evidence from all local
sample rows when doing so preserves their observed memberships and the declared
domain. An empty removal order can therefore return a new evidence snapshot;
the supplied immutable regions remain unchanged.

Logical sample-evaluation budgets count newly evaluated SSO designs across
both phases and admit only complete scheduled batches. `ModelWorkPolicy`
separately caps actual leaf-model rows, the samples passed to the underlying models.
These include multifidelity low/high rows
and compensation initial, solver, and verification trials. Pass it through
the common options' `model_work`, directly to either composite evaluator, or
to `evaluate(..., model_work=...)`. A run shares its counter across iterations;
`result.model_work` always provides small actual-work totals independently of
large metadata retention. A standalone rejected call raises
`ModelWorkLimitError` with a completed-work summary. Composite evaluators
advertise `CompositeDesignEvaluator`: they set `model_work_is_composite=True`
and route all actual leaf calls through `evaluate`.
Logical evaluation counts refer to requested designs. Model-work counts include the underlying trials needed for those designs.

`maximum_trimming_passes` reaches every trimmer, built-in, wrapped, or custom, as
`controls.maximum_passes`. With a cap, the trimmer must return valid `passes_completed` and
`search_complete` evidence; invalid evidence raises `ValueError`.
If a resource cap prevents complete trimming, the run reports `WORK_LIMIT`.
This reason applies even when the retained partial geometry contains no rejected sample.
Convergence, invalid-sample, and incomplete-work reasons keep their precedence over final logical-budget
classification in both workflows.

If component proposal arithmetic cannot preserve finite geometry, the run keeps available safe work and stops further iterations.
It reports `GEOMETRY_UNAVAILABLE` and retains reasons in `trimming_geometry_evidence`.
The unavailable cut could still improve the region, so this stop cannot certify convergence.
This arithmetic limitation differs from resource exhaustion.

`SsoResourcePolicy` adapts the computational fields of `ResourceBudgetPolicy`
and bounds dense arrays created by this implementation, sampler proposals, assembled trimming
rows, reused rows, candidate-cut work, and retained diagnostics. Candidate
counts distinguish proposals from completed candidate work; sampler counters
retain each sampler's documented proposal-row units. Caller-supplied functions and objects
manage their internal arrays and must report truthful work. Set
`save_trimming_diagnostics=True` to retain bounded component cut history;
small sampler/candidate/completion counters are always retained. Existing
optional arrays remain `None` when disabled. Geometry comparison work uses
the separate scoped `GeometryWorkPolicy`.

The candidate limit covers main component trimming and built-in leanness
for one iteration, including final leanness using the remaining iteration
allowance. Exhaustion preserves the safe geometry and reports `WORK_LIMIT`;
small iteration counters include leanness work.


A bounded run can return a verified partial incumbent, the best design or region found so far, with its termination reason. See the [execution contracts](contracts.md).

## Name-value options

`designopt.sso.batch.sso_stochastic_options('box' | 'component', options)`
accepts either CamelCase name-value pairs (including nested `*Options` payload
mappings that configure callback closures such as the trimming orderer) or
Python keyword arguments, and returns a validated `BoxSsoOptions` or
`ComponentSsoOptions`. `CandidateSpaceFactories` maps to `candidate_factories`;
configure geometry in the returned objects, for example with `functools.partial`
and `PlanarTrimmingOptions`. Cross-component ranking, ordering, pass selection,
sampling, and leanness options remain on the optimizer. This is the primary
name-value entry point; Python code should prefer constructing the typed
dataclasses directly. Dataclasses store named, typed option fields.

## Batch analysis and product families

`run_batch(cases, runner, ...)` runs `BatchCase` option variants with a caller-supplied runner.
Its generic iterator clones one baseline generator for each case and passes it as `rng`.
Case options, including any `random_state`, are ordinary keyword options forwarded to that runner.
The returned `BatchResult` contains per-case `BatchRun` records.

`batch_sso_stochastic_analysis` and `iter_batch_sso_stochastic_analysis` prepare box or component SSO studies.
For these SSO entry points, a non-`None` batch seed overrides each prepared case's `random_state`.
Without that seed, an explicit case state controls that case.
Cases without an explicit state clone one common baseline state.
These studies return `BatchSsoResult` or streamed SSO case records.
Matching initial states controls starting randomness; different algorithms can consume different later draws.
It therefore does not guarantee identical samples or trajectories.

Sensitivity mode `All` includes related numeric-option cases even when other recorded options also differ.
Mode `Individual` keeps the reference and cases where only the selected option differs.
It holds the other recorded option presence and values fixed.
The plots compare final sampled measure, evaluations, and purity.
`All` can show associations across several changes; it does not isolate one option's causal effect.
Read the [batch](api/modules/designopt/sso/batch.md) and [batch plotting](api/modules/designopt/sso/batch_plotting.md) references for grouping rules.
`read_batch_cases` reads cases from comma-separated values (CSV) or Excel tables.
Excel workbook formats `XLSX` and `XLSM` require the `io` extra, a named optional dependency set.
XLSX stores ordinary workbooks. XLSM stores macro-enabled workbooks; reading them does not execute macros. `plot_batch_box_metrics`,
`plot_batch_component_metrics`, and `plot_sso_comparison_box_component_metrics`
visualize the resulting comparisons.

`designopt.sso.family` groups boxes, intervals, or components across a
product family: `box_commonality`/`group_boxes` and
`interval_commonality`/`group_intervals` for box families;
`find_common_design`, `clique_compatible_groups`, `greedy_compatible_groups`,
and `random_compatible_groups` for component-assignment search; and
`genetic_assignment_metaheuristic` plus the exhaustive
`optimize_*_product_family_exhaustive` functions for the assignment search
itself. `all_assignment_schemes`, `restricted_assignment_schemes`, and
`bell_number` expose the underlying combinatorics. For prefix consumption or
large search spaces, `iter_assignment_schemes`, `iter_binary_vectors`, and
`iter_commonality_patterns` preserve the eager APIs' deterministic ordering
while yielding one independent result at a time.
The eager functions create all results together. The iterator functions produce results as requested. Their finite stream
budgets raise before yielding an item beyond the limit; pass `None` only for a
trusted, explicitly unbounded traversal.

Common-design search records `SearchOutcome.FEASIBLE`, `CERTIFIED_INFEASIBLE`, or `SEARCH_MISS` on `CommonDesignResult`.
A bounded search miss means no feasible design was found; it does not prove none exists.
Therefore, never cache a miss as an infeasible requirement group or use it to prune larger requirement groups.
A cache stores previous results. Pruning removes a search branch on the basis of earlier evidence. The
legacy `feasible` Boolean remains convenient for successful-result checks, but
callers deciding whether to prune or stop must inspect `outcome`.

`CommonDesignOptions.maximum_evaluations` and its cancellation control bound
actual score rows across known-design checks, optimizer work, and final
scoring. A bounded search retains an available feasible incumbent and reports
its search outcome without certifying an incomplete search as infeasible.
With no supplied score optimizer, `find_common_design` forwards `score_optimizer_options` to SciPy differential evolution.
Supplied `maxiter`, `polish`, and `seed` values override the automatic generation limit, polishing, and generator-derived seed.
Those automatic defaults are `maximum_iterations`, `True`, and a seed drawn from the configured random generator.
With a supplied score optimizer, the mapping passes directly to that solver without these automatic defaults.
`CommonDesignResult.budget` records the `maximum_iterations` argument even when `maxiter` overrides the effective generation cap.
For example, `maximum_iterations=100` with `score_optimizer_options={"maxiter": 2}` reports `budget=100` with a two-generation cap.
Its `evaluations` field reports actual score rows. The stopping reason identifies an evaluation-row cap separately.
These meanings remain distinct when a work limit ends the search.

Exhaustive family optimization processes the requested discrete assignment schemes.
Its `complete` flag describes that traversal, not a global continuous optimum or a proof for every scheme.
A bounded common-design search miss can prevent continuous optimization for an assignment.
The default SLSQP continuous solver is local.
The `best` result selects eligible finite witnesses and raises when none are available.

Valid commonality patterns permit sharing by the listed nonsingleton subsets; they do not require that sharing.
Explicitly invalid patterns reject sharing by their subsets.
With the default `unspecified_are_invalid=True`, every nonsingleton subset in an assignment group must be listed as valid.
With `False`, unlisted subsets do not restrict sharing; explicitly invalid subsets still reject it.
Missing singleton rows alone do not reject singletons, but explicitly invalid singleton rows do.
An empty pattern matrix returns no assignment schemes.
These rules apply to both generated and supplied candidates.
The genetic assignment trace starts with the initial population at index zero.
Later entries retain the cumulative best evaluated cost, even when the current population loses its previous best.
This distinction matters when `elite_count=0`.

Clique grouping offers several candidate searches.
`AUTO` uses repeat search through eight original variants, depth-level search through thirty, and pure backtracking above thirty.
Repeat search tests pairwise-eligible remaining subsets from largest to smallest.
Depth-level search tests largest-to-smallest seed-preserving subsets of one greedy clique.
Pure backtracking tests that clique, then repeatedly removes its last-added member.
Restricted candidate searches save work but can produce more groups.
No mode certifies a globally minimum group cover, and finite common-design searches can miss feasible subsets.
`SearchDiagnostics.singleton_fallbacks` counts completed clique-selection passes that query a singleton while several variants remain.
It counts once per such pass, including cached queries.
An interrupted query and a lone remaining variant do not increment it.
This is a grouping-decision counter, not a count of new physical evaluations.
Read the [family reference](api/modules/designopt/sso/family.md) for outcomes, filters, and search controls.


Assignment enumeration and exhaustive product-family entry points default to
100,000-scheme and 100,000-pattern work limits. A trusted caller may pass an
explicit alternative (including the documented unlimited override), but
should estimate the Bell-number/combinatorial workload before doing so.
The Bell number counts ways to group items into disjoint, nonempty sets.

CSV, general workbook, and batch inputs accept a `WorkbookReadLimits` policy.
Its defaults cap one file at 50 MiB and one worksheet at 200,000 rows, 1,024
columns, 5,000,000 cells, and 1,000,000 characters per text cell before broad
creation of large in-memory arrays. XLSX inputs also check ZIP member count, declared expanded
bytes, per-member compression ratio, and encryption before workbook parsing.
Callers coordinating multiple workflows may supply a shared
`ResourceBudgetPolicy`; readers adapt it to their narrower immutable policy.
`parse_spreadsheet_value` separately defaults to 1,000,000
input characters, 32 levels of nesting, and 100,000 produced elements without executing input expressions; it never calls `eval`. `CompensationEvaluator` caps its
all-start A-space path expansion at 256 initial points by default. Treat larger
overrides as trusted-workload configuration rather than as a way to make
untrusted files safe.

## Visualization

`plot_box`, `plot_candidate_space_1d`/`_2d`/`_3d`,
`plot_intervals`, `plot_component_evolution`, and `plot_component_metrics`
render solution spaces and their optimization histories. `plot_projection`
and `evaluate_selective_projection`/`plot_selective_projection` evaluate and
plot two-variable slices through a higher-dimensional design space; the
latter pair is also what `designopt.sso.xray` builds its interactive
projections on top of. Projection records retain raw measures, deficits,
active masks, evaluator metadata, and labels. `plot_selective_projection`
accepts an explicit grid or caller-owned figure/axes; `return_result=True`
adds axes, option provenance, and the generator's initial state.
Option provenance records the settings used to create the projection.
Return types depend on the plotting entry point.
`plot_region` returns the selected renderer's Matplotlib artists, the drawing objects.
Metric plotters return figures.
`plot_selective_projection` returns a figure and projection records; `return_result=True` returns its richer result record.

Region slices approximate membership on a finite grid.
One-dimensional slices detect sampled transitions. Two-dimensional slices contour binary membership at `0.5`.
Three-dimensional slices draw occupied cells from classified cell centers.
Features narrower than the grid spacing can be missed.
A smaller `step_size` increases resolution, evaluation work, and allocated arrays.
For standalone slices, finite `fixed_variables` entries fix coordinates and NaN entries select free coordinates.
The dispatcher's `dimensions` shortcut fixes omitted coordinates at bounding-box midpoints by default.
Read the [plotting reference](api/modules/designopt/sso/plotting.md) for slice and return contracts.

Projection colors show independent performance, physical-feasibility, and model-rejection diagnostics.
They are not the selected Omega acceptance set.
For the same sample rows, changing Omega does not change these projection masks or performance scores.
Use the recorded diagnostic channels and the requirement-space rules to interpret the projection.

For component evolution with sample points, retain the evidence before optimization:

```python
from designopt.sso import ComponentSsoOptions, optimize_components, plot_component_evolution

result = optimize_components(
    evaluator,
    initial_design,
    design_space,
    layout,
    options=ComponentSsoOptions(
        save_spaces=True,
        save_evaluated_samples=True,
        save_is_acceptable=True,
    ),
)
figures = plot_component_evolution(result)
```

This plot supports one to three coordinates per component.
Saved spaces provide the before/after geometry. Saved samples and acceptable labels identify the plotted evidence.
For geometry-only evolution, retain `save_spaces=True` and pass `plot_evaluated_points=False` to the plotter.
The sample and label flags can then remain false.
The compact defaults omit this evidence and cannot reconstruct it after the run.
Retaining geometry and samples increases storage. Close generated figures after inspection or export.

`trimming_order(order_preference=...)` accepts a Python callback returning one
or more validated zero-based permutation columns. Latin-hypercube sampling in
`designopt.core` accepts an independent-design `iterations` budget and ranks
the candidates by maximin or correlation quality.

## Extension points

Every strategy protocol (`BoxTrimmingStrategy`, `ComponentTrimmingStrategy`,
`ComponentSamplingStrategy`, `ComponentShapeStrategy`, `GrowthAdaptationStrategy`,
`TrimmingOrderStrategy`, `CandidateRegionFactory`) accepts a plain callable
matching its signature, the required parameters and result.
`functools.partial` binds extra configuration onto a
strategy callable or candidate-region factory, creating a callable with those arguments already selected. Custom geometric proposal and
application behavior belongs to a candidate region's capability methods.

Custom component factories provide the trimming lifecycle and the
`GeometryComparable` methods `geometry_key(*, policy)`,
`geometry_change(other, *, policy)`, and
`is_geometry_subset_of(other, *, policy)`. The shared geometry policy defaults
to a maximum of 100,000 comparison cells.
