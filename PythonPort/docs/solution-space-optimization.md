# Solution-space optimization API

The `designopt.sso` namespace provides box and component solution-space
optimization, batch parameter studies, product-family design, and the Box
X-Ray computation engine. For X-Ray specifically, see [Box X-Ray](xray.md).

## Design evaluators

Every optimizer is driven by a `DesignEvaluator`, not a bare system function.
`MappingEvaluator` wraps a `designopt.core` mapping and a requirement space
into that protocol. Three further adapters share the same contract:

- `FastForwardEvaluator` substitutes a trained surrogate for the mapping;
- `MultiFidelityEvaluator` runs a fast evaluator and escalates uncertain
  samples to an expensive one, using an injected decision callable that
  receives the design sample and the low-fidelity `DesignEvaluation`, so
  escalation may depend on the designs
  themselves and not only on their deficits; `score_threshold_decision`
  supplies the deficit-only policy, and a single-argument decision callable
  taking just the evaluation remains accepted;
- `CompensationEvaluator` splits variables into a fixed A-space and an
  optimized B-space, running an inner optimization (`scipy_compensation_optimizer`
  by default) for every A-space sample. Full-design bounds, a full-design
  `b_space_initial_design`, and an optional full-design `component_index` are
  split by the same mask, and are read back as `a_space_lower_bound`,
  `a_space_upper_bound`, `a_space_initial_design`, and
  `a_space_component_index` for a downstream component SSO run in A-space.

All four return a `DesignEvaluation` containing sample-major
`performance_deficit`, `physical_feasibility_deficit`, and optional `metadata`.
Labels and scores are derived from those deficits by the selected requirement
space; a zero-column channel means that category has no requirements.
`RequirementSpace` (Omega-0 through Omega-3) and
`requirement_space_labels` control which combination of performance and
physical-feasibility results counts as acceptable and useful.

## Box solution spaces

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
exposes injectable `trimmer`, `optimal_choice`, and `cut_cost` strategies,
following the `ComponentTrimmingStrategy`, `OptimalComponentChoiceStrategy`, and
`CutCostStrategy` protocols. `balanced_component_choice` and
`preserve_viable_cut_cost` are the built-in strategies; `trim_components`
composes them into one trimming pass. `postprocess_components` mirrors
`postprocess_box` for `ComponentOptimizationResult`.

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

Indices are zero based, disjoint, and complete for optimization. The initial
design may be a full-design point or
box, or one candidate region per component. `candidate_factories` accepts one
factory for every component or a tuple containing one factory per component.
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
removed by that option. Each column has one region-specific payload. The
orchestrator ranks proposals and passes the resulting inside-membership mask
and a sequence of selected payloads back to the same region. A custom region
implements these methods to choose its own geometry.

`PlanarTrimmingOptions` configures reference designs, geometric slack,
normalization, keep-only slack protection, and tolerance. `CornerTrimmingOptions`
configures corners to test, geometric slack, normalization, keep-only protection,
and the vectorized backend. Supply these records through each region's
`trimming_options`. `BoundingBoxRegion` and `ConvexHullRegion` use planar
trimming options for proposals and apply the resulting membership to their own
representations. Redundancy and growth settings also remain on their owning
regions. `AnalyticalRegion` implements queries for demonstrations, rejects
update and expansion, and does not implement the trimming lifecycle. Component
SSO rejects it as an unsupported optimization candidate before evaluation.

Corner enumeration also has native work-budget options: `maximum_candidates`
can cap the proposed orthants, and `maximum_work_bytes` defaults to 256 MiB.
The work preflight applies to both scalar and vectorized distance evaluation.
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

Iteration limits, evaluator-row limits, per-operation sample limits, and
retained-history controls are separate budgets. Evaluator-row accounting
includes both phases, initialization, and fallback work. Disabled optional
histories remain `None`; a bounded run can return a truthful partial incumbent
with its termination reason. See the [execution contracts](contracts.md).

## Name-value options

`designopt.sso.batch.sso_stochastic_options('box' | 'component', options)`
accepts either CamelCase name-value pairs (including nested `*Options` payload
mappings that configure callback closures such as the trimming orderer) or
Python keyword arguments, and returns a validated `BoxSsoOptions` or
`ComponentSsoOptions`. `CandidateSpaceFactories` maps to `candidate_factories`;
configure geometry in the returned objects, for example with `functools.partial`
and `PlanarTrimmingOptions`. Cross-component ranking, ordering, pass selection,
sampling, and leanness options remain on the optimizer. This is the primary
name-value entry point; native code should prefer constructing the typed
dataclasses directly.

## Batch analysis and product families

`run_batch(cases, runner, ...)` executes a sequence of `BatchCase` option
variants against a shared runner (typically `optimize_box` or
`optimize_components`), resetting the random seed per case so option effects
are comparable without unrelated sampling variation, and returns a
`BatchResult` of per-case `BatchRun`/`BatchSsoResult` records.
`read_batch_cases` parses cases from a CSV or Excel table (`XLSX`/`XLSM`
requires the `io` extra). `plot_batch_box_metrics`,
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
while yielding one independently owned result at a time. Their finite stream
budgets raise before yielding an item beyond the limit; pass `None` only for a
trusted, explicitly unbounded traversal.

Common-design search reports `SearchOutcome.FEASIBLE`,
`CERTIFIED_INFEASIBLE`, or `SEARCH_MISS` on `CommonDesignResult`. A bounded
search miss is not proof that a common design does not exist and is never
cached as an infeasible subset or used for monotonic superset pruning. The
legacy `feasible` Boolean remains convenient for successful-result checks, but
callers deciding whether to prune or stop must inspect `outcome`.

Assignment enumeration and exhaustive product-family entry points default to
reviewable 100,000-scheme/pattern work limits. A trusted caller may pass an
explicit alternative (including the documented unlimited override), but
should estimate the Bell-number/combinatorial workload before doing so.

CSV, general workbook, and batch inputs accept a `WorkbookReadLimits` policy.
Its defaults cap one file at 50 MiB and one worksheet at 200,000 rows, 1,024
columns, 5,000,000 cells, and 1,000,000 characters per text cell before broad
materialization. XLSX inputs also preflight ZIP member count, declared expanded
bytes, per-member compression ratio, and encryption before workbook parsing.
Callers coordinating multiple workflows may supply a shared
`ResourceBudgetPolicy`; readers adapt it to their narrower immutable policy.
`parse_spreadsheet_value` separately defaults to 1,000,000
input characters, 32 levels of nesting, and 100,000 produced elements while
remaining inert (it never calls `eval`). `CompensationEvaluator` caps its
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
adds axes, option provenance, and the generator's initial state. All plotting
functions accept Python keyword options and return Matplotlib artists rather
than mutating global figure state.

`trimming_order(order_preference=...)` accepts a native callback returning one
or more validated zero-based permutation columns. Latin-hypercube sampling in
`designopt.core` accepts an independent-design `iterations` budget and ranks
the candidates by maximin or correlation quality.

## Extension points

Every strategy protocol (`BoxTrimmingStrategy`, `ComponentTrimmingStrategy`,
`ComponentSamplingStrategy`, `ComponentShapeStrategy`, `GrowthAdaptationStrategy`,
`TrimmingOrderStrategy`, `CandidateRegionFactory`) accepts a plain callable
matching its signature. `functools.partial` binds extra configuration onto a
strategy callable or candidate-region factory. Custom geometric proposal and
application behavior belongs to a candidate region's capability methods.
