# Solution-space optimization application programming interface (API)

The `designopt.sso` namespace, the shared import-name family, provides box and component solution-space optimization (SSO), batch studies, product-family design, and the Box X-Ray engine.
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
  A caller-supplied decision callable, a function or object invoked like a function, receives the design sample and low-fidelity `DesignEvaluation`.
  Therefore, escalation can depend on design values as well as deficits.
  `score_threshold_decision` supplies the deficit-only policy.
  A single-argument decision callable receiving only the evaluation is also accepted.
- `CompensationEvaluator` splits variables into fixed A-space variables and optimized B-space variables.
  For each A-space sample, run an inner optimization, using `scipy_compensation_optimizer` by default. Full-design bounds, a full-design
  `b_space_initial_design`, and an optional full-design `component_index` are
  split by the same mask, and are read back as `a_space_lower_bound`,
  `a_space_upper_bound`, `a_space_initial_design`, and
  `a_space_component_index` for a downstream component SSO run in A-space.

All four return a `DesignEvaluation` containing sample-major
`performance_deficit`, `physical_feasibility_deficit`, and optional `metadata`.
Labels and scores are derived from those deficits by the selected requirement
space; a zero-column channel means that category has no requirements.
Sample-major arrays have one sample per row. A channel groups responses of one category.
`RequirementSpace` (Omega-0 through Omega-3) and
`requirement_space_labels` control which combination of performance and
physical-feasibility results counts as acceptable and useful.

`CommonSsoOptions.performance_scoring` and `physical_scoring` accept immutable
`designopt.core.DeficitScoringPolicy` values. The same policies can be passed to
`label_evaluation` and `score_threshold_decision`; box and component retained
scores follow the effective policy. Immutable policy values cannot be changed after creation. Weights, named good/bad scorers, and scorer
options change ranking. Boolean satisfaction still comes from deficits at or
below zero, including when a callback deliberately changes a score's sign.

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
`OrderPreference='score'` two-direction search. `postprocess_box` and
`plot_box_metrics` summarize a `BoxOptimizationResult` (purity, measure,
growth rate, and cumulative evaluations/time per iteration).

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

`PlanarTrimmingOptions` configures reference designs, geometric slack,
normalization, keep-only slack protection, and tolerance. `CornerTrimmingOptions`
configures corners to test, geometric slack, normalization, keep-only protection,
and the vectorized calculation implementation, which processes arrays of samples together. Supply these records through each region's
`trimming_options`. `BoundingBoxRegion` and `ConvexHullRegion` use planar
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

`sample_all_feasible`, `sample_individual_feasible`, and
`sample_set_hit_and_run` generate points inside a region;
`prune_corner_cuts` and `prune_planar_cuts` remove redundant cut candidates.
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

`maximum_trimming_passes` applies to implicit, explicitly supplied, and bound
built-in trimmers. Bound settings may tighten the limit. A capped custom
trimmer must declare `maximum_passes` and return valid `passes_completed` and
`search_complete` evidence; unsupported strategies reject at preflight.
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

`run_batch(cases, runner, ...)` runs `BatchCase` option variants with a shared runner, typically `optimize_box` or `optimize_components`.
Reset the random seed for each case to compare option effects without unrelated sampling variation.
Return a `BatchResult` containing per-case `BatchRun` or `BatchSsoResult` records.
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
Option provenance records the settings used to create the projection. All plotting
functions accept Python keyword options and return Matplotlib artists, the drawing objects, rather
than mutating global figure state.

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
