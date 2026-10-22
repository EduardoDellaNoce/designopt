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
`DesignEvaluator` is the core protocol. Import it, `DesignEvaluation`, `RequirementSpace`, and the other shared result records from `designopt.core`, and `Box` from `designopt.core.geometry`.
`designopt.sso` does not repeat these core names, so each object has one import path.

Importing `designopt.sso` imports every listed name directly. This is an eager import, and it does not import Matplotlib.
Python imports a package before its submodules, so an import of any `designopt.sso` submodule, such as `designopt.sso.xray`, also runs this eager import.
Import plots from `designopt.sso.plotting` and `designopt.sso.batch_plotting`, and the Box X-Ray engine from `designopt.sso.xray`.
`ModelWorkPolicy` and its records are defined in `designopt.sso.model_work`, and `GeometryWorkPolicy` in `designopt.sso.geometry_policy`; the package root also lists them.

## Method: grow and trim a box of acceptable designs

`optimize_box(evaluator, initial_box, design_space, options=BoxSsoOptions(), rng=rng)` returns a `BoxOptimizationResult`.
Its `candidate_box` is a box of designs that the sampled evidence labels acceptable.
The initial box can be one feasible design. The `design_space` box bounds all growth.
The `rng` keyword is the only source of randomness: a NumPy `Generator`, an integer seed, or `None`, converted once by `numpy.random.default_rng`.
The options hold no random state. The result records `initial_rng_state`, the generator state before the first draw, so a run can be replayed.
The other SSO entry points with an `rng` parameter accept the same three forms, for example `optimize_components`, the batch runners, the product-family searches, and the X-Ray session methods.
The samplers and strategy callbacks that a run calls with its own generator require a Generator: `sample_all_feasible`, `sample_individual_feasible`, `sample_set_hit_and_run`, `uniform_grouping_sampler`, and the protocol callbacks.

Each iteration performs these steps:

1. In the exploration phase, grow the candidate box. Each face of variable `j` moves outward by `g * (U_j - L_j)`.
   Here `g` is the growth rate and `[L_j, U_j]` is the design-space interval. The result is clipped to the design space.
2. Draw `number_samples` designs uniformly inside the candidate box and evaluate their requirement deficits.
3. Label each row acceptable and useful under the selected requirement space (see below).
4. Trim the box: move faces until the rejected rows are outside, while protecting viable rows.
5. In exploration, adapt the growth rate from the observed purity.

The consolidation phase repeats steps 2 to 4 without growth, so trimming can make the sampled box pure.
By default, each phase runs a fixed number of iterations (see [Convergence and stopping](#convergence-and-stopping)).
Purity is the fraction of evaluated rows that are acceptable: `p = n_acceptable / n`.
The default box measure is `mu(B) = f_useful * prod_j (u_j - l_j)`, where `f_useful = n_useful / n`.
Trimming selects the candidate box with the largest measure.
A new face lies between the nearest viable coordinate `v` and the removed coordinate `r`, at `v + s * (r - v)`.
The slack `s` is `trimming_slack`, default 0.5.

Theory: growth moves the boundary toward unexplored designs, and trimming removes the sampled evidence of violation.
Alternating them approximates the largest acceptable box near the seed.
The search uses only finite samples. It cannot prove that every design inside the returned box is acceptable.

### Worked example

The requirement is `x1**2 + x2**2 <= 1`.
The largest centered square inside the unit disk has half-width `1/sqrt(2)`, about 0.707, and area 2.

```python
import numpy as np

from designopt.core.geometry import Box
from designopt.sso import BoxSsoOptions, MappingEvaluator, optimize_box

evaluator = MappingEvaluator(
    lambda designs: np.sum(designs**2, axis=1, keepdims=True),
    performance_upper=1.0,
)
result = optimize_box(
    evaluator,
    np.zeros(2),
    Box(np.array([-1.5, -1.5]), np.array([1.5, 1.5])),
    options=BoxSsoOptions(number_samples=100),
    rng=np.random.default_rng(7),
)
box = result.candidate_box
check = np.random.default_rng(99).uniform(box.lower, box.upper, size=(10_000, 2))
print(result.termination_reason.value, round(result.final_measure, 2))  # iteration-limit 2.09
print(np.mean(np.sum(check**2, axis=1) <= 1.0))  # 0.999
```

The returned area is close to the analytic value 2.
It is slightly larger, because 100 samples per iteration rarely fall in the thin violating corners.
The independent check estimates that 99.9% of the box satisfies the requirement.
Always validate a returned region with separate samples before relying on it.
[Tutorial 02](../../examples/tutorials/tutorial_02_box_solution_space.py) runs a similar search with retained samples.

### Component solution spaces

`optimize_components(evaluator, initial_design, design_space, component_layout, options=ComponentSsoOptions())` returns one region per component.
A component is a group of design variables that one team or part owns.
The full design is acceptable only if it lies in every component region; the set of such designs is the Cartesian product of the regions.
`ComponentLayout` maps each component's local coordinates to zero-based full-design indices.
Component lists must be disjoint and must cover every variable.

```python
from functools import partial

from designopt.sso import ComponentSsoOptions
from designopt.sso.regions import (
    ComponentLayout,
    CornerRemovalRegion,
    PlanarRegion,
    PlanarTrimmingOptions,
)

layout = ComponentLayout(([0, 1], [2]), dimension=3)
options = ComponentSsoOptions(
    candidate_factories=(
        partial(PlanarRegion, trimming_options=PlanarTrimmingOptions(trimming_slack=0.25)),
        CornerRemovalRegion,
    ),
)
```

Pass `layout` and `options` to `optimize_components`.
The initial design can be a full-design point, a box, or one candidate region per component.
`candidate_factories` takes one factory for all components or a tuple with one factory per component.
Each factory receives the component's domain `Box`. The returned region then runs `initialize_from_box(initial_box)`.
Without factories, each component uses `PlanarRegion`. Prebuilt regions keep their own shape and configuration.
Each region owns its trimming options; bind them with `functools.partial`, as above.
[Tutorial 09](../../examples/tutorials/tutorial_09_component_solution_space.py) runs a complete component search.

## Evaluators and requirement spaces

Each optimizer consumes the `DesignEvaluator` protocol: an object with `evaluate(samples)` that returns deficits.
A deficit at or below zero satisfies a requirement. A positive deficit violates it.
These adapters implement the protocol:

- `MappingEvaluator` converts the raw measures of a core mapping into deficits with inclusive limits.
  Its default limits are `(-inf, 0]`. `MeasureDeficitOptions` sets normalization and weights for each group.
- `FastForwardEvaluator` replaces the mapping with fitted surrogate models.
  Without a model, it repeats a configured default deficit row.
  `treat_designs_outside_prediction_range_as_bad=True` rejects a prediction outside the box of training designs that satisfy the limits.
  Such a row gets `+inf` in every deficit column of its group; the metadata keeps the raw predicted deficits and the in-range masks.
  When no training row satisfies the limits, `empty_prediction_range_policy="error"` raises; `"reject_all"` rejects every prediction.
  The box screens prediction range; it does not certify accuracy.
- `MultiFidelityEvaluator` evaluates a fast model and sends selected rows to an expensive model.
- `CompensationEvaluator` optimizes compensating variables for each fixed design.

A requirement space is a named Boolean rule for acceptable and useful labels.
Let G mean good performance: every performance deficit is at or below zero.
Let F mean physical feasibility: every physical deficit is at or below zero. A group with zero columns is satisfied.

| Requirement space | Acceptable | Useful |
| --- | --- | --- |
| Omega0 | G | True |
| Omega1 | G and F | True |
| Omega2 (default) | G | F |
| Omega3 | G or not F | F |

Acceptance controls purity and which rows cause trimming. Usefulness controls the useful fraction in the box measure.
Omega1 can reject a performance-good but physically infeasible row.
Under Omega2, such a row counts toward purity but is not useful.
Omega3 labels a physically infeasible row acceptable, so its performance cannot force trimming; the row stays not useful.
Choose the rule that matches the scientific meaning of the requirements.

`CommonSsoOptions.performance_scoring` and `physical_scoring` take a core `DeficitScoringPolicy`.
The same policies work in `label_evaluation` and `score_threshold_decision`.
Scorer weights and options change the ranking of rows. Labels still come from the deficit signs, even if a custom score changes its sign.

### Multifidelity selection and calibration decisions

`MultiFidelityEvaluator` evaluates every row with the low-fidelity model, then replaces the selected rows with high-fidelity results.
Both models must return the same number of columns in each requirement group.
A row is selected when the decision selects it or when any of its low-fidelity deficits is `+inf`.
`+inf` is the rejection signal of an evaluator: the row has no usable estimate, for example outside the trusted range of a `FastForwardEvaluator`.
Such a row gives no evidence about the system, so the high-fidelity model decides it.
This rule can add high-fidelity model rows beyond the rows that the decision selects.
`MultiFidelityOutput.is_uncertain` marks every row that high fidelity evaluated.
An empty batch calls the low-fidelity model with zero rows and calls neither the decision nor the high-fidelity model.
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

### Compensation

`CompensationEvaluator` splits the design with a Boolean `a_space_mask`.
A-space variables are fixed choices that the caller supplies. B-space variables are optimized for each A-space row.
For each A row, the evaluator builds B starts from nearby cached designs, the current sample, the given start, and the B-space center.
By default, it stops at the first start that satisfies performance and physical requirements.
Otherwise, it runs at most `maximum_optimizations` solver starts and stops at the first satisfying result.
The default solver, `scipy_compensation_optimizer`, is a local search.
A returned violation means the search found no satisfying compensation; it does not prove that none exists.

`precomputed_optimal_sample` supplies nearby B coordinates as warm starts.
The evaluator evaluates each reused B design again at the current A row; proximity does not prove satisfaction.
Within one A row, identical B designs reuse their saved evaluation, which is memoization.
`noisy_repeats=True` requests fresh evaluations of repeated starts.
Full-design bounds also constrain the A coordinates, and outside A rows are rejected before model work.
Full-design `b_space_initial_design` and `component_index` are split by the same mask.
`a_space_lower_bound`, `a_space_upper_bound`, `a_space_initial_design`, and `a_space_component_index` then configure a component SSO run in A space.
Empty batches keep the declared `requirement_widths=(performance_width, physical_width)` or the widths of an earlier call.
An unknown width raises `ValueError` that names `requirement_widths`.
`maximum_a_space_path_starts` caps the path starting rows at 256 by default.

`CompensationEvaluator` always calls `optimizer(evaluate_b_space, initial_design, lower_bound, upper_bound, scoring=..., noisy_repeats=..., **optimizer_options)`.
A custom optimizer must accept these two keywords. `optimizer_options` cannot contain them.

### Model work

Logical SSO budgets count requested designs. A composite evaluator can run several model rows for one requested design.
`ModelWorkPolicy(maximum_rows=...)` caps the actual model rows of one operation.
These rows include low- and high-fidelity rows and the initial, solver, and verification trials of compensation.
An operation is an optimizer run, one `evaluate()` call of a composite evaluator, or one `evaluate(..., model_work=...)` call.
Each operation counts its own rows, and every model row also counts in each enclosing operation.
Each cap limits only its own operation:

- `CommonSsoOptions.model_work` limits the whole run, including the rows of nested evaluator calls.
- The `model_work` of a `MultiFidelityEvaluator` or `CompensationEvaluator` limits each of its `evaluate()` calls. Inside a run, every call starts its own count.
- `evaluate(..., model_work=...)` limits that call.

For example, `MultiFidelityEvaluator(..., model_work=ModelWorkPolicy(8))` in a run with 4-row batches uses at most 8 rows in each call, so its cap never stops the run; only `CommonSsoOptions.model_work` limits the whole run.
An optimizer run inside an evaluator call keeps its own cap and reports its own rows, and the enclosing call counts them as well.
`result.model_work` is a `ModelWorkSummary` with total, low, high, and base row counts. In the metadata of a composite evaluator, it counts the rows of that call.
A rejected call raises `ModelWorkLimitError`, whose `summary` holds the completed work of the operation whose cap rejected the batch. An optimizer catches it and stops with `work-limit`.
A composite evaluator implements `CompositeDesignEvaluator`: it sets `model_work_is_composite=True` and routes every model call through `evaluate`.
The default `maximum_rows=None` sets no cap.

## Candidate geometry

The `designopt.sso.regions` regions are `BoundingBoxRegion`, `ConvexHullRegion`, `CornerRemovalRegion`, `PlanarRegion`, and `AnalyticalRegion`.
The `CandidateRegion` protocol provides `bounds`, `sampling_box`, `membership_box`, `measure`, `definition`, `classify`, and `expanded`.
`definition` is the retained evidence: samples and their membership labels.
`membership_box` is a box outside which `classify` accepts no point, or `None` when the region gives no such box.
Product-family searches use it to prove that regions share no design; component optimization does not read it.
The declared domain `bounds` and the proposal box `sampling_box` cannot give that proof, because a region can accept points outside them.

| Region | `membership_box` | Reason |
| --- | --- | --- |
| `BoundingBoxRegion` | fitted `box`, else `bounds` | Classification is the exact inclusive box test. |
| `PlanarRegion`, `CornerRemovalRegion` | `sampling_box` | The default `classify(include_bounding_box=True)` requires it. |
| `ConvexHullRegion`, fitted | `bounds` | The facet tolerance can accept points far outside the vertex box. |
| `ConvexHullRegion`, unfitted | `sampling_box` | Classification is the inclusive test of the proposal box. |
| `AnalyticalRegion` | `sampling_box`, or `None` with `consider_sampling_box=False` | Without the box test, the score alone decides, also outside `bounds`. |

For a fitted hull, the facet tolerance acts near a sharp vertex over a long distance.
The triangle (0, 0), (1, 0.01), (1, -0.01) with `classification_tolerance=1e-3` accepts (-0.05, 0), 50 times the tolerance outside its vertex box.
Component SSO also requires the `TrimmableCandidateRegion` methods `initialize_from_box`, `propose_trimming`, and `apply_trimming`.
`propose_trimming(samples, remove_index, is_keep)` returns a Boolean removal mask with one row per sample and one column per proposal.
Each column has an opaque description. The optimizer applies each proposal to a trial copy with `apply_trimming(samples, is_inside, descriptions, trial=True)` and ranks the copies.
It then applies the selected proposal again with `trial=False`.
A trial copy can skip work that changes membership at most within the region's own tolerance. Planar regions skip their detailed redundancy check; the other built-in regions ignore `trial`.
A custom region implements these methods to choose its own geometry.
Component SSO checks these capabilities before any evaluator work.

Before geometry is generated, a bounded candidate classifies designs within its domain or explicit initial proposal envelope.
This envelope is the box used to generate trial points.
An undefined region measure remains unavailable as `None`.
`BoundingBoxRegion.initialize_from_box` generates box geometry and evidence immediately, so its measure is available.
`generated` replaces geometry and retained evidence. `update_candidate_space` keeps only the coordinate extrema of the existing evidence, for all and for inside rows, and adds the new samples and cut anchors.
Corner growth keeps the same extrema plus the moved copies of every earlier row. This rule keeps the evidence bounded. Measure estimates draw `measure_estimation_factor` samples per evidence row, so their cost stays bounded too.
Expansion grows the proposal envelope within the design domain, including an envelope initialized from a point.

Component optimization accepts planar, corner, bounding-box, and convex-hull candidate regions.
Analytical regions support controlled test examples using a caller-supplied score function. They do not support expansion, update, or trimming operations.
If `consider_sampling_box=False`, the analytical score alone determines membership, including outside the declared bounds.
Such a region has no membership box.
A read-only outer domain bounds all supported candidate growth.
Retained labels and geometry determine membership within that domain.

`sampling_box_slack`, default 0, sets the proposal box of bounding-box and hull regions. It does not change fitted membership.
Zero uses the tight box around inside evidence. One uses the relaxed evidence box, which need not reach the full domain.
Without evidence, one uses the outer bounds. A different proposal box can change sampling work and later trimming evidence.

A `CornerCut` with direction `True` removes points strictly above its anchor in that coordinate; `False` removes points strictly below.
A point is removed only when every coordinate condition holds. A point equal to an anchor coordinate stays.
This set is an open orthant: one direction from the anchor on every axis.

### Membership and ranking scores

`classify` returns a membership mask and one ranking score per row. The mask decides membership; the score only ranks.
Planar and corner scores take the largest cut deficit, then the maximum with a box score.
With `include_bounding_box=True`, the default, that box is the tight evidence box. With `False`, it is the outer bounds.
With `compute_variant_score=True`, inside rows use the negative geometric mean of the cut margins.
Outside rows then use the Euclidean norm of positive cut deficits. This mode changes ranking, not membership.
Hull scores subtract an explicit `classification_tolerance` and clamp accepted positive roundoff to zero.
A facet projection is a physical distance only when its stored normal has unit length.
Normals of a hull fitted in normalized coordinates need not have unit physical length.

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
Qhull computes the facets in floating-point arithmetic. The facets must agree with the hull points within the rounding
allowance of the core `ConvexPolytope` check, in the fit coordinates and in the stored physical coordinates.
For nearly degenerate inside evidence, the rounding error can exceed this allowance. A normalized fit adds the rounding
of its coordinate transformation. The same allowance decides default membership, so the fit does not relax it.
`ConvexHullRegion.fit` then raises `GeometryUnavailableError` with `hull-consistency` status: the evidence is valid,
but its hull is unavailable. Component trimming records such a refit as an unavailable proposal.

Corner redundancy proofs check cell interiors and boundary faces in an anchor partition.
Membership is constant within each partition piece, so one representative suffices for each piece.
If `redundancy_maximum_cells` is insufficient, the detailed proof retains every cut presented to it.
`redundancy_batch_size` controls the number of representatives processed together.
Planar detailed pruning instead keeps a cut only with a non-redundancy witness: a point of the bounds that satisfies every other cut and violates this one.
A bounded linear program finds such a witness or shows that none exists, so planar pruning has no batch-size control.
`prune_planar_cuts` returns the witnesses, and a planar region keeps them. A later check solves linear programs only for new cuts and for cuts whose witness a new cut excludes.
Finite evidence alone cannot certify either kind of geometric redundancy.
Corner `detach_tolerance` is a separate optional anchor-alignment operation.
Positive values can change geometry; the default zero disables alignment.

### Sampling inside regions

Draw proposals and keep only points inside the required regions. This is rejection sampling.
`sample_all_feasible` and `sample_individual_feasible` use it.
Rejection samplers request only the remaining rows and unused proposal allowance.
For both samplers, `controls.maximum_evaluations` limits all generated proposals in the operation.
`controls` is a `SamplingControls` record; see [Custom callbacks](#custom-callbacks).
One proposal unit is one component-region membership test.
A complete design of `sample_all_feasible` is tested against all `k` component regions, so `n` such proposals report `attempted_count = k * n`.
`sample_individual_feasible` tests each local row against one region, and the count includes fresh rows used to fill padding.
Independent component sampling also accepts `maximum_evaluations_per_component`.
If completing optional padding would exceed a limit, retain less padding.
A rejection sampler that reaches `maximum_evaluations`, `maximum_evaluations_per_component`, or `maximum_batches` before it fills the sample raises `SamplingLimitError` from `designopt.sso.regions`.
This `RuntimeError` keeps the completed work: `attempted_count`, `batches`, `accepted_count`, `requested_count`, the exhausted `limit`, and the stopped `component` of independent sampling.
Cancellation raises a plain `RuntimeError`.

`sample_set_hit_and_run` walks random chords inside each component region.
A chord is the segment of a random line that lies inside the region. This walk is a Markov chain.
It runs `10 * number_samples` chains per component by default, each with up to `steps_per_sample=3` transitions.
Failed attempts end a chain at its current point, which can repeat an unchanged seed.
The default chord locator shortens an outside ray with eight bisection steps.
It assumes one connected membership interval along the ray, as in a convex region.
The default selection then greedily maximizes the nearest distance to seeds and earlier selections, in range-normalized Euclidean distance.
The direction sampler receives a centered `[-1, 1]` box in each coordinate.
Finite walks and greedy selection do not produce independent uniform samples.
More chains or transitions add work and can change coverage; they do not certify it.
The sampler rejects a `controls.maximum_evaluations` cap, because its walk budgets limit its work.

## Trimming and candidate selection

Each region owns its proposal options and interprets its selected proposal descriptions.
`PlanarTrimmingOptions` sets reference designs, `trimming_slack`, normalization, keep-only slack protection, and tolerance.
`CornerTrimmingOptions` sets `corners_to_test` (`"all"` or `"away"`), slack, normalization, keep-only protection, and `use_vectorized_operations`.
Both accept `maximum_candidates`, which rejects proposals above that count. Its default `None` sets no cap.
With `trimming_slack=1`, the new boundary can stay at the rejected target, so a proposal need not remove it.
Keep-row protection can also limit displacement. Inspect the removal mask before you treat a trim as an exclusion.
`CornerTrimmingOptions.use_vectorized_operations` and the direct `corner_removal_candidates` helper default to `False`, so they process one corner at a time.
This reduces coordinate workspace. `True` uses sample-by-corner-by-coordinate temporary arrays.
Both modes give the same masks and cuts and retain sample-by-corner distances and removal masks.
Box and hull regions use planar proposal masks, then refit the merged inside evidence.
They do not store the proposed plane equations as additional cuts.
Planar and corner regions add selected cuts and recompute membership from the combined geometry.
These geometric decisions define membership between sampled rows.

The trimming order sets the sequence in which rejected rows are removed.
`trimming_order` defaults to `TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING`.
It tries an ascending and a descending score order, each from an independent stable sort.

Default component cut ranking first preserves full-product designs that are both acceptable and useful.
It then prioritizes excluded-design removal, followed by component-local removal and retention counts.
A design belongs to the full product only when it belongs to every component region.
These joint counts explain why a locally attractive cut may lose to another component's proposal.
`choose_component_trim_result` selects the best complete pass with default criteria, compared in order:
most viable rows inside the product, fewest excluded rows inside, and most nonexcluded rows inside.
An excluded row is a row listed in any removal order, so passes with different orders are compared on the same rows.
`trim_components` uses it when `optimal_choice` is `None`, and batch `TrimmingOptimalChoiceOptions` configure it, so both routes select the same pass.
`designopt.sso` exports `choose_component_trim_result`, `balanced_component_choice`, and `preserve_viable_cut_cost`, and the protocols
`CutCostStrategy`, `ComponentChoiceStrategy`, and `OptimalComponentChoiceStrategy` that a custom strategy implements.
Its `selection_criteria` also accept `VolumeInsideViable` and custom cost functions.

An exact ranking tie keeps the first tied choice: the first proposal in the region's proposal order, the first component in layout order, and the incumbent pass.
Equal rankings mean equal observed sample consequences, so this first-tie rule needs no geometric reconstruction.
The proposal and pass orders are deterministic for given inputs, so the choice is repeatable.
Box trimming maximizes its configured finite measure, then prefers fewer retained requested exclusions and more viable rows.
A remaining box tie keeps the box that the search found first.
Ascending and descending score orders preserve input order when scores are equal.
Positive-infinity requirement-rejection scores sort after finite scores ascending and before them descending.
NaN and negative-infinity ordinary ranking scores remain invalid.

Planar regions, and corner regions with `detach_tolerance=0`, have exact proposal masks (`exact_proposal_masks`).
Applying such a proposal removes from the current members exactly the rows of its mask, and the proposals do not depend on the cuts already applied.
Component trimming therefore ranks these proposals on their masks and applies only the selected cut.
A mask and the applied membership can differ only for a row within rounding of the new boundary; the pass keeps the applied membership.
If the selected cut cannot be applied, the next-ranked component competes.
Box and hull regions refit their geometry to the kept rows, so component trimming applies each of their proposals to a separate trial copy before it ranks the proposal.
A cut's region measures (`CutDiagnostics.component_measure` and `total_measure`) are computed only when a ranking reads them.
The default rankings use only sample counts, so mask ranking builds no trial region and computes no Monte Carlo measure.
A ranking that reads a measure builds the trial copy of that proposal.
Let a component have d variables and m cuts.
A planar trial copy skips the detailed redundancy check, so it can keep cuts that are redundant within 1e-10.
Such cuts change membership at most within that tolerance, so the ranking matches fully checked copies except in near-degenerate cases.
Each planar trial copy solves 2d bounded linear programs for its proposal box.
The selected cut is applied with the detailed check that `check_redundancy_cadence` schedules.
The default `check_redundancy_cadence=5` runs that check at every fifth update.
The check reuses the stored witnesses, so it usually solves linear programs only for the new cut and the cuts whose witness it excludes.
Trimming time grows with the rejected rows, the proposals for each row, and the retained cuts.

Consolidation accepts a sufficiently pure candidate before trimming.
Useful shape rows support intermediate construction.
Leanness means removing geometry unsupported by kept evaluated samples.
Final and per-iteration leanness remove this geometry while preserving jointly viable evaluated rows.
Leanness first tests individual safe cuts, then their combined update; if the combination is unsafe, it can keep only the first safe cut.
If an iteration rolls back, it retains evidence from the accepted candidate.

Component shape rows supply boundary evidence without new model evaluations.
`ADVANCED` handles each component separately and fills its complement from designs inside the current component regions.
`SIMPLE` combines components' shape coordinates in shared rows.
It separates inside and outside definitions and uses the largest component row count in each group.
Missing local coordinates are sampled uniformly from the proposal box and need not lie inside their region.
ADVANCED can use more rows and sampling work; different completed rows can change the trimmed geometry.
The defaults remain ADVANCED in exploration and SIMPLE in consolidation.
`shape_type` overrides both phases; otherwise `shape_type_exploration` and `shape_type_consolidation` select them separately.
`minimum_padding` and `maximum_padding` count full-design padding rows. A schedule with minimum above maximum raises before sampling.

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
Small geometry change alone does not establish convergence.
Component comparisons need complete geometry evidence for every component; unavailable evidence cannot establish convergence.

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
`GeometryWorkPolicy` limits this work. Its `maximum_cells`, default 100000, caps partition points, box vertices, or planar intersection candidates.
Stored fitted-hull vertices require no enumeration under that cap.
Its optional `maximum_linear_programs` limits convex comparisons. It defaults to `None`, which preserves the full comparison.
Pass the policy as `ComponentSsoOptions.geometry_work`.
Custom component regions supply the `GeometryComparable` methods `geometry_change(other, *, policy)` and `is_geometry_subset_of(other, *, policy)`.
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
Shape rows have no separate cap. Their count grows linearly with the boundary evidence rows of the current regions.
`maximum_sampler_evaluations` caps the candidate-region proposals of each sampler call. It defaults to `None`, no cap.
These controls do not limit every solver operation or total elapsed time.
The optimizers have no memory or row caps beyond these budgets.
Memory and run time follow the sample counts, iteration counts, and retention flags that you choose.
Retention flags such as `save_evaluated_samples`, `save_candidate_regions_after_trim`, and `save_trimming_diagnostics` keep one entry per iteration or applied cut.
Each flag retains one record field. `save_evaluation` retains the complete evaluation, the only record of the raw deficits, and also fills `evaluation_output`.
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
Changing these controls can change both work and the final sampled solution space.

The default volume policy estimates accepted added size as `max(Vg * p - Vp, 0)`.
Here Vg is the measured grown size, Vp is the prior size, and p is clipped sampled purity.
Dividing by `Vg - Vp` estimates the acceptable fraction of the added size.
This model treats the prior size as acceptable and uses measured size as a volume proxy.
It interpolates a growth exponent using that fraction, then converts accepted-to-rejected volume ratios into a rate factor.
Zero added size selects a dimension-independent fallback.
The public growth-policy functions explain the formula and the linear and conservative alternatives.
All three have the `GrowthAdaptationStrategy` call, so each can serve as `growth_adaptation`; the linear policy ignores the dimension and the added-volume fraction.
Finite samples and this model do not guarantee search quality or unsampled feasibility.
A custom `growth_adaptation` receives clipped purity, target purity, dimension, and the estimated acceptable fraction of added volume.

## Results and unavailable data

`termination_reason` is an `SsoTerminationReason`: `iteration-limit`, `evaluation-limit`, `converged`, `work-limit`,
`geometry-unavailable`, `invalid-consolidation-sample`, or `not-run`.
`designopt.sso` exports `SsoTerminationReason`, the iteration records `BoxIterationRecord` and `ComponentIterationRecord`, and their `IterationTimings`.
`BoxTrimResult` reports the selected box and measure, `passes_completed`, `search_complete`, and `residual_exclusions`.
Unpacking it yields the box and measure.
`ComponentTrimResult` reports the corresponding component search data.
`trimming_geometry_evidence` retains proposal or application failures that prevent a complete trimming search.
Evidence with any status except `work-limit` yields `GEOMETRY_UNAVAILABLE`.
Exclusively budget-limited evidence yields `WORK_LIMIT`.
The unavailable cut could still improve the region, so `GEOMETRY_UNAVAILABLE` cannot certify convergence.
The optimizer retains its safe current regions and does not label an incomplete trimming search converged.
A component run stops before sampling when it cannot construct or measure a grown region.
It keeps the last accepted regions and reports `work-limit` for a budget status and `geometry-unavailable` otherwise.
A component run also stops with `work-limit` when a rejection sampler raises `SamplingLimitError` while it draws candidate rows or completes shape rows.
The run keeps the last accepted regions and the records of the completed iterations.
The stopped iteration has no record; its model rows still count in `model_work`, and its proposals in `ComponentOptimizationResult.sampler_proposals`.
Configured final leanness (`ALWAYS` or `END_ONLY`) applies after every stop reason, in box and component SSO alike.
Iteration records retain these values when available.
Caller-supplied functions may omit search-work data as `None`.
The returned geometry determines residual exclusions, independently of missing diagnostics from a caller-supplied function.

Termination reasons and sampled purity describe observed work and stopping.
They do not prove feasibility at unsampled designs.
`number_good_designs` counts performance-good rows.
`number_acceptable_designs` counts rows acceptable under the selected requirement space.
`number_acceptable_and_useful_designs` counts the intersection used to preserve viable evaluated designs.
`postprocess_box` and `postprocess_components` convert a result into per-iteration metric series.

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
The scalar `measure` property draws `measure_samples` rows when set.
Otherwise it draws `measure_estimation_factor` rows per evidence row, at most 100,000, so a region with more than 10,000 evidence rows still has a measure.
Below that bound, the property and `estimate_measure()` give the same estimate.

### Progress logging

While a run works, it writes progress records to the `designopt.sso.box` or `designopt.sso.component` logger of the Python `logging` module.
These are logger names. Both are children of the `designopt.sso` logger, so one handler on `designopt.sso` receives both.
Each iteration writes its label counts at DEBUG after it labels its sample, and its purity and measure at INFO after it records the iteration.
An iteration that a limit stops before it is recorded writes no INFO record.
WARNING records report three conditions:

- an iteration keeps the prior geometry because its sample is unsuitable for trimming;
- a run ends with an invalid sample after no iteration found an acceptable design;
- in component runs only, a candidate or shape sampler raises `SamplingLimitError`. The sampler-cap check before sampling stops a component run without a record.

A severity is the importance number of a record, such as `logging.INFO` (20).
`logging_level` is a severity threshold: the run writes a record only when its severity is at least this value.
The option accepts a standard integer severity, a case-insensitive standard level name such as `"debug"` or `"warning"`, `"off"`, or `None`, with the value rule of `designopt.surrogate`.
`None` and `"off"` disable every record, including warnings. The default is `"info"`.
`batch_sso_stochastic_analysis`, `iter_batch_sso_stochastic_analysis`, and `sso_stochastic_options` treat a `None` option value as blank: it keeps the inherited or default value, as for every option there.
The generic `run_batch` and `iter_batch` pass fixed options to the runner unchanged and treat only a `None` case value as blank.
Use `"off"`, not `None`, to disable records through these typed functions or a batch table.
The threshold only selects records; it does not change any search decision or result.
The library adds no log handlers, so the application decides what is displayed.
By default, Python displays only WARNING and higher records.
Call `logging.basicConfig(level=logging.INFO)` to display the progress records, as the box and component examples do in their `__main__` blocks.

## Custom callbacks

A function supplied for the workflow to call is a callback.
Every strategy protocol accepts a plain callable with the documented call, for example `GrowthAdaptationStrategy`, `TrimmingOrderStrategy`, and `CandidateRegionFactory`.
Use `functools.partial` to bind configuration to a strategy or region factory.
Each strategy kind has one fixed call. The orchestrator passes its caps in a frozen keyword-only `controls` record.

| Strategy | Call | `controls` record and fields | SSO options that set the fields |
| --- | --- | --- | --- |
| `candidate_sampler` | `sampler(regions, layout, number_samples, rng, *, controls)` returns `SamplingResult` | `SamplingControls`: `maximum_evaluations`, `maximum_padding` | `maximum_sampler_evaluations`; `maximum_padding`, or 0 when `use_padding=False` |
| `shape_sampler` | `shape_sampler(regions, layout, sampling_box, shape_type, rng, *, controls)` returns `SamplingResult` without padding rows | `ShapeSamplingControls`: `candidate_sampler`, `candidate_controls` | `candidate_sampler`; `maximum_sampler_evaluations` with no padding |
| component `trimmer` | `trimmer(samples, is_viable, order, regions, layout, *, cut_cost, component_choice, optimal_choice, passes, controls)` | `ComponentTrimmingControls`: `maximum_passes`, `retain_diagnostics` | `maximum_trimming_passes`, `save_trimming_diagnostics` |
| box `trimmer` | `trimmer(samples, is_viable, order, candidate_box, *, measure, slack, passes, controls)` | `BoxTrimmingControls`: `maximum_passes` | `maximum_trimming_passes` |

A built-in strategy, a wrapped built-in such as a `functools.partial` or a `lambda`, and a custom strategy receive the same record.
The built-ins accept these caps only through `controls`. A custom strategy must honor every field.
With a pass cap, a trimmer must also report `passes_completed` and `search_complete`.
The orchestrator replaces a `controls` value bound with `functools.partial`, so set caps through the SSO options.
Batch callback options, such as `CandidateSpaceSamplingOptions`, cannot set `controls`, a cap, `geometry_work`, `retain_diagnostics`, or `rng`.
They raise `ValueError` that names the key and the SSO option or call argument to set.
Because the call does not depend on how a strategy is wrapped, the same configuration gives the same work limits.

Before each candidate-sampler call, component SSO stops with `work-limit` when `number_samples * n_components` exceeds `maximum_evaluations`.
Each component must accept `number_samples` local rows, and each accepted complete design passed one membership test per component.
Both rejection samplers therefore need at least that many proposals. The rule is the same for every sampler.
Shape completion applies the same pre-check to each component's complement rows and raises `SamplingLimitError`.
Component SSO catches this error from either sampling site, charges the attempted proposals, and stops with `work-limit`.
Every shape sampler reports its proposals and batches in its `SamplingResult`. Iteration records add them to `sampler_proposals` and `sampler_batches`.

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
Retained `design_score` arrays preserve positive-infinity rejection scores.
`None` means those scores were not retained.

## Batch studies

`run_batch(cases, runner, ...)` runs `BatchCase` option variants with a caller-supplied runner.
It calls `runner(evaluator=..., rng=..., **options)` once per case. Nonblank case options override `fixed_options`.
Every case receives a full copy of one starting generator, built from the batch argument `rng`, so all cases start from the same random state.
The copy, made with `designopt.core.sampling.copy_generator`, holds the bit state and the seed sequence, so samplers that spawn child generators, such as Latin-hypercube sampling, also start equal.
A generator without a seed sequence, such as `Generator(Philox(key=42))`, gives copies without one, so a spawning sampler fails in every case, as it fails for that generator.
Giving compared cases the same random stream is called common random numbers.
Matching starts control the initial sampling variation; different algorithms can still consume different later draws.
`rng` is a NumPy `Generator`, an integer seed, or `None`. An integer seed reproduces the starts across invocations, and a supplied Generator does not advance.

`designopt.sso.batch.batch_sso_stochastic_analysis` and `iter_batch_sso_stochastic_analysis` run box or component SSO studies.
A `component_layout` selects component SSO; otherwise the study runs box SSO.
They use the same `rng` argument and the same full copies, so every case starts from one state.
The SSO options hold no random state, so a case cannot set its own generator.
The iterator yields one case at a time, so you can keep only metrics for long studies.

`read_batch_cases` reads cases from comma-separated values (CSV), `XLSX`, or macro-enabled `XLSM` tables. Reading `XLSM` runs no macros.
Workbook formats require the `io` extra.
The table needs the exact headers `ID` and `ReferenceID`; other columns name options.
An empty option cell inherits the fixed run option. An `Inf` cell selects no cap for an evaluation or trimming-pass limit.
`read_batch_cases(..., limits=...)` and the study functions' `input_limits=` take a core `InputLimits` object.
The [core README](../designopt-core/README.md) describes these untrusted-input limits.
`sso_stochastic_options("box" | "component", options)`, exported from `designopt.sso`, accepts the same table names.
It returns a validated `BoxSsoOptions` or `ComponentSsoOptions`. New Python code can construct these classes directly.

Sensitivity plots group cases by their `reference_id` and require the reference case to be present.
Only finite numeric option values are plotted.
All includes related cases even when several recorded options differ.
Individual includes the reference and cases changing the selected option while all other recorded option values and presence match.
Both compare the last sampled pre-trim measure, last sampled purity, and total evaluated-design count.
All can mix several option effects; Individual controls only the other recorded options.
Interpretation still depends on matching unrecorded problem inputs.
These are comparisons of executed runs, not exact response curves or guarantees about returned geometry.

## Product families

A product family is a set of variants that can share some component designs.
An assignment gives each variant a group label. The variants of one group share one component design.
A shared design must lie in the solution space of every member.
Each accepted group therefore needs a witness: one design verified inside every member region.
For boxes, the shared space is the exact box intersection, so no search is necessary.
`group_boxes` reports that exact intersection for every greedy group. Greedy endpoints used as lower bounds can understate the shared box.
For general regions, `find_common_design` searches for a witness.
It intersects the region membership boxes, checks known designs and retained inside samples, and then minimizes a cumulative region score inside the intersection box.
Every witness lies in every membership box, so an empty intersection proves that no witness exists.
A region whose `membership_box` is `None` constrains no coordinate.
A search whose regions all lack a membership box has no finite search box and raises `ValueError`.
Family functions accept any `RegionQuery`: an object with a `Box` `bounds`, a `membership_box`, and `classify`, which returns a `RegionClassification`.
The built-in regions qualify, and so can a small adapter without sampling or trimming.
The number of assignments of `n` variants is the Bell number `bell_number(n)`, for example 115,975 for ten variants.
The example [`product_family_design.py`](../../examples/simple_examples/product_family_design.py) optimizes three interval variants and states the analytic optimum.

`designopt.sso.family` has one module per concept. Import every name from the package.

| Module | Content |
| --- | --- |
| `assignments` | Count, enumerate, restrict, filter, canonicalize, and pack assignments |
| `common_design` | `find_common_design`, `CommonDesignOptions`, and the membership-box intersection `common_bounds` |
| `grouping` | `clique_compatible_groups`, `exhaustive_score_compatible_groups`, `worst_incompatible_score_groups`, `random_compatible_groups`, and `validate_component_commonality` |
| `component_optimization` | Exhaustive and metaheuristic optimization of component assignments and their shared designs |
| `assignment_genetic` | `genetic_assignment_metaheuristic`, the integer genetic algorithm over assignments |
| `boxes` | Interval and box commonality, greedy grouping, and `optimize_box_product_family_exhaustive` |
| `search_adapters` | `scipy_bounded_optimizer` and the qualification of solver proposals |
| `search_state` | Result records such as `CommonDesignResult` and `SubproblemResult`, `SearchOutcome`, and `SearchCache` |

`iter_assignment_schemes`, `iter_binary_vectors`, and `iter_commonality_patterns` yield results one at a time in the order of the eager functions.

Common-design search records a `SearchOutcome` on `CommonDesignResult`:

| Outcome | Meaning |
| --- | --- |
| `FEASIBLE` | A verified witness exists. |
| `CERTIFIED_INFEASIBLE` | A proof shows that no witness exists. Larger groups that contain this group are also infeasible. |
| `SEARCH_MISS` | A bounded search found no witness. This proves nothing. |

Adding variants cannot create a witness for a certified infeasible group, so only a certificate supports pruning larger groups.
Never cache a search miss as infeasible. The `feasible` property simplifies success checks; inspect `outcome` before you prune or stop.

`CommonDesignOptions.maximum_evaluations` and `cancellation` bound actual score rows across known-design checks, optimizer work, and final scoring.
A bounded search keeps an available feasible witness and does not report an incomplete search as infeasible.
Without a supplied score optimizer, `find_common_design` uses SciPy differential evolution.
It starts from the incumbent, the best design found so far, or else the box midpoint: this start design `x0` replaces one member of the initial population.
Supplied `maxiter`, `polish`, `seed`, and `x0` in `score_optimizer_options` override the defaults `maximum_iterations`, `True`, a seed drawn from the generator, and that start design.
A supplied score optimizer receives the mapping directly, without these defaults.
`CommonDesignResult.budget` records the generation limit in effect: `maxiter` when supplied, else `maximum_iterations`.
For example, `maximum_iterations=100` with `{"maxiter": 2}` reports `budget=2`.
It is `None` when a supplied score optimizer owns its budget or `check_score_optimization=False`.
`evaluations` reports actual score rows, and the stopping reason identifies an evaluation-row cap separately.
Product-family results keep a read-only snapshot of the `SearchDiagnostics` counters; assigning to or deleting a field raises `dataclasses.FrozenInstanceError`.

Every grouping and component-optimization function takes the common-design search through one `common_design` argument.
`None` selects `find_common_design` with default options. The grouping functions seed this default search with their `rng`.
A `CommonDesignOptions` record selects `find_common_design` with those options and their own `rng`.
A function with the `CommonDesignFinder` signature replaces the search. The workflow still verifies every witness that it claims.
The component optimizers define `constraint_function`, `constraint_options`, and `use_variant_score` for the whole family problem.
Their built-in common-design search inherits these values. Options that set the constraint fields or `use_variant_score=False` therefore raise `ValueError`.
Options without their own `rng` receive the optimizer's generator.

Grouping functions bind `SearchCache` to the region geometry, finder, score, solver, and constraints.
Reuse verified shared designs and failures supported by an infeasibility proof.
A bounded search that finds no design remains unresolved and can be retried.
A cache stores verified results for later reuse.
Reusing a completed solve for the same canonical group or assignment key is memoization.
Stored infeasibility proofs also support pruning larger groups.
A revision signal reports a change to the underlying problem.
If caller-supplied functions or regions change without a revision signal, call `cache.reset()`.
The cache cannot detect internal state changes that have no observable revision.
Pass a `SearchCache` as `cache` to reuse answers across calls.
To keep the answers in your own mappings, build `SearchCache(common_designs=..., subproblem_optimizations=...)`.

Common-design refinement and continuous family optimization keep an established feasible candidate when a solver proposal is invalid or worse.
They recompute accepted costs with the objective function.
The best verified design retained so far is the incumbent.
This preserves verified designs instead of treating every solver return as a new valid result.

Clique grouping has several candidate searches. `AUTO` selects one by the input variant count.
It uses repeat search through eight variants, depth-level search through thirty, and pure backtracking above thirty.
Repeat search tests pairwise-eligible remaining subsets from largest to smallest.
Depth-level search tests seed-preserving subsets of one greedy clique; pure backtracking removes that clique's last member repeatedly.
Restricted searches save work but can produce more groups. No mode certifies a globally minimum group cover.
`SearchDiagnostics.singleton_fallbacks` counts completed clique-selection passes that query a singleton while several variants remain.
It counts grouping decisions, not new physical evaluations.

Valid commonality patterns permit sharing by the listed nonsingleton subsets; they do not require that sharing.
Explicitly invalid patterns reject sharing by their subsets.
With the default `unspecified_are_invalid=True`, every nonsingleton subset in an assignment group must be listed as valid.
With `False`, unlisted subsets do not restrict sharing; explicitly invalid subsets still reject it.
An empty pattern matrix returns no assignment schemes.
The genetic assignment trace starts with the initial population at index zero.
Later entries keep the cumulative best evaluated cost, even when the population loses its best member with `elite_count=0`.

Exhaustive box and component family optimizers accept `evaluation_budget` and `cancellation_function`.
`evaluation_budget` limits the processed assignments across all components of one operation.
Every processed assignment is retained, including cache hits and unavailable assignments.
`cancellation_function` is a caller-supplied function checked between assignments.
The optimizer checks them between subproblems. They do not limit calls inside a continuous solver.
If a work limit or cancellation function is set, the optimizer can return partial results without generating all assignments first.
Each `ExhaustiveFamilyResult` reports `complete` and `stop_reason` and retains useful verified candidates.
`complete` means that the requested assignment traversal finished.
It does not certify a global continuous optimum, because a search miss can skip an assignment and the default SLSQP solver is local.
`best` selects among eligible finite witnesses and raises when none exists.
Partial results do not save enough internal search state to resume at the stopping point.

For complete execution, `maximum_schemes` checks the required assignment count before work starts and rejects an excessive count.
For partial execution, it also limits assignments during the operation.
`maximum_schemes` and `maximum_patterns` default to 100,000. `None` removes the limit; estimate the Bell-number workload first.
These rules prevent construction of an unexpectedly large complete assignment set.

## Projections and plots

`evaluate_selective_projection` evaluates two-variable projections.
For each pair, it samples those two coordinates over the design space and the other coordinates inside the solution box.
Each point is one sampled full design. Other completions of the same two coordinates can have different labels.
Projection records keep raw measures, deficits, active masks, evaluator metadata, and labels.
Their memory grows with `number_samples` times the number of pairs.
`retain_full_evidence=False` keeps only the projected coordinates, labels, and violation diagnostics; the raw channels are then unavailable.
`plot_selective_projection` draws them and returns a `SelectiveProjectionPlotResult`: the figure, its axes, the records, the effective options, and the generator's initial state.

Projection colors show performance, physical feasibility, and model rejection separately. They are not the Omega acceptance set.
For the same rows, changing Omega does not change these masks or performance scores.
Disabled requirements receive the neutral deficit negative infinity, but explicit rejection stays active.
A projection row is model rejected when any of its deficits is positive infinity, such as an out-of-range surrogate prediction.
`evaluate_selective_projection` defines this rule and the sampler call; X-Ray sessions use the same rule.
Projection results retain `model_rejected` flags even when full numeric evidence is omitted.
`plot_projection` draws four categories: physically infeasible rows (gray circles), rows of each violated requirement (crosses in the requirement color), model-rejected rows (crosses in `rejected_color`, purple by default), and good rows (green dots).
Rejected rows have no ordinary requirement violation category.
A model rejection does not establish physical infeasibility; a row is gray only when its physical-feasibility label is false.
This keeps unavailable model results separate from finite requirement violations.
`requirement_labels` names the requirement categories, and `plot_solution_box=False` omits the box outline for a caller that draws its own bound lines.

`plot_region` and the `plot_candidate_space_*` functions draw region slices on a finite grid.
A slice fixes the omitted coordinates. Two-dimensional slices contour the membership mask at 0.5.
Features narrower than the grid spacing can be missed. A smaller `step_size` adds resolution, evaluations, and memory.
In `fixed_variables`, NaN marks a displayed coordinate. With `dimensions`, omitted coordinates default to box midpoints.
`dimensions` also sets the axis order; the `plot_candidate_space_*` functions accept it for the NaN coordinates of `fixed_variables`.

`plot_component_evolution` needs evidence that the compact defaults do not keep.
Set `save_candidate_regions_before_trim=True` and `save_candidate_regions_after_trim=True` before the run for geometry. Also set `save_evaluated_samples=True` and `save_is_acceptable=True` to plot sample points.
The plot supports one to three coordinates per component. Close generated figures after use.
Metric plotters return figures and close only figures that they created when a step fails. No plotter calls `show`.
The batch comparison and sensitivity views are unmanaged `Figure` objects: pyplot does not register them, so they need no closing.
The per-run views of `plot_batch_box_metrics` and `plot_batch_component_metrics` are pyplot figures; their `close_after_saving` closes them after saving.

## Box X-Ray engine

Box X-Ray evaluates two-variable projections against quantity-of-interest (QOI) limits.
A quantity of interest is a model output that has acceptance limits.
`designopt.sso.xray` holds the engine. It runs without a display.
The [designopt-xray application](../../apps/designopt-xray/README.md) adds the interactive window.
Projections use the `evaluate_selective_projection` sampling and classification above, with 3,000 samples per plot by default.

### Domain configuration

`XRayDomain` holds design variables (`DesignVariable`), quantities of interest (`QuantityOfInterest`), constant parameters (`DesignParameter`),
the design space, the solution box, and the evaluator.
`configure(**options)` accepts option field names, such as `number_samples_per_plot`, and validates the complete proposal before it stores anything.
A CamelCase option name, such as `NumberOfSamplesPerPlot`, raises `ValueError`; only the workbook reader translates CamelCase names.
Read the records directly: `variables`, `quantities_of_interest`, `parameters`, and `desired_pairs`.
`design_space`, `solution_box`, and `active_qoi_limits` give them as boxes and arrays.
`set_design_variables`, `set_quantities_of_interest`, `set_system_parameters`, `set_plot_desired_pairs`, and `set_solution_box` replace one record group.
To edit one field, build the record with `dataclasses.replace` and pass the complete group:

```python
from dataclasses import replace

first, *others = domain.quantities_of_interest
domain.set_quantities_of_interest([replace(first, active=False), *others])
```

`with_solution_box` returns a modified copy.
Option mappings are stored as read-only copies. Replace them with `configure(sampling_options=...)` or `configure(optimization_options=...)`.
A direct assignment to an option field, such as `domain.patch_alpha = 0.5`, runs the same value checks as `configure`; a rejected value raises and changes nothing.
Plot option names are converted for the Matplotlib object that draws them.
The plot option `MarkerSize` is a marker diameter in points: the sample classes (drawn with `scatter`) store the marker area `s = MarkerSize**2`, and the line groups (intervals, box, draggable lines) keep the diameter as `markersize`.
`marker_colors_criterion` selects the violated requirement that colors each bad sample: `"worst"` (largest deficit, the default) or `"random"` (drawn from the sampling generator). `None` computes with `"worst"`, and the application draws every bad sample in one color.
Each accepted change of a computation input increments the domain revision.
A display-only quantity edit, such as a color or a violation text, keeps the revision.
A domain identity and its revision bind each result to its inputs.

An evaluator that returns raw measures lets the domain convert them with the QOI limits and `performance_deficit_options`.
`physical_lower` and `physical_upper` set the physical limits, default `(-inf, 0]`.
An evaluator with an `evaluate` method returns normalized deficits and owns its conversion.
Its QOI limits are then display values only, and the application rejects edits of them.
A model can declare its result-affecting inputs with `configuration_snapshot() -> (inputs, is_complete)` and `clone_configuration() -> model`.
X-Ray uses these declarations to detect stale results. It does not inspect other model attributes, so hidden state stays unverifiable.

### Workbook schema

`parse_xray_workbook(path, evaluator=..., input_limits=...)` reads a five-sheet Excel workbook and returns `(XRayDomain, XRaySession)`.
It needs the `io` extra and no Excel installation. Put column headers in the first row of each sheet.
`input_limits` is the `designopt.core.InputLimits` object that every DesignOpt reader uses; `None` selects its defaults.

| Worksheet | Required columns |
| --- | --- |
| Design Variables | Variable Name; Display Name; Description; Unit; Design Space Lower Bound; Design Space Upper Bound; Solution Box Lower Bound; Solution Box Upper Bound |
| Constant Parameters | Variable Name; Display Name; Description; Unit; Value |
| Quantities of Interest | Variable Name; Display Name; Description; Unit; Critical Lower Value; Critical Upper Value; Text when violated; Color of points where violated |
| Desired Plots | Design Variable x-axis; Design Variable y-axis |
| Other Options | Description; Value |

Header matching ignores capitalization, spaces, and punctuation. Fully blank rows are skipped.
At least one variable is required. The other sheets can contain only headers.
Numbers can be literals or numeric text with comma decimal separators. Formula cells need cached results, so recalculate and save first.
Design-space bounds must be finite and ordered.
A blank solution lower or upper bound selects the one-quarter or three-quarter point of the design interval.
A blank quantity limit removes that side of the inclusive requirement.
Each desired plot row names the horizontal and then the vertical variable. Without rows, every pair is plotted.
Option descriptions accept `XRayDomain` field names or public CamelCase option names. Values use bounded literal parsing, which executes nothing.

Quantity colors use this precedence:

1. An explicit color name, hexadecimal color, or red-green-blue (RGB) triple in `Color of points where violated`. RGB components lie in `[0, 1]`.
2. A packed Excel color in the optional `Color of points where violated background` column.
3. The color cell's fill, including its theme and tint. Excel theme colors 0 to 3 are light 1, dark 1, light 2, and dark 2, in that order.
4. Red when no usable color is available.

The source checkout includes `PythonPort/examples/application_examples/data/XRayInputCarCrash.xlsx` as a complete example.
Installable package archives exclude it.

### Sessions, freshness, and exports

`XRaySession` holds the runtime state of one domain. Sessions compare by identity.
`evaluate_projections(rng=...)` computes the configured projections.
It assigns each bad row the violated requirement that the domain's `marker_colors_criterion` selects, and the result records that criterion in `evaluation_options`.
`optimize(rng=...)` runs box SSO on the active quantities and updates the solution box.
`compute_projections` and `compute_optimization` return isolated results; `commit_result` validates their domain identity, revision, and declared inputs before it applies them.
The session keeps the accepted records as `projection_result` and `optimization_result`; `projections` and `optimization` read them.
Each `ProjectionEvaluation` carries its samples, labels, deficits, and the evaluator metadata in `evaluator_output`.
That metadata holds the raw measures and the other named numeric channels; the `*_measure` fields stay `None`, so the measures are stored once.
`reset_for_new_domain` and `bind_domain` clear results that belong to another domain and keep the save directory.

Results also keep their declared producing inputs.
`is_current(kind)` is true while a retained result belongs to the current identity, revision, and declared inputs.
`result_configuration_status(kind)` separates known input changes, verified matches, unverifiable matches, and unavailable records.
A changed model coefficient makes a result stale even if the revision did not change. Counter updates alone do not.
`discard_optimization()` removes optimization evidence and keeps manual bound edits and current projections.
`session_record()` returns a portable record with the effective options, termination fields, random-state input, and work plans.

`export_results_table` writes a CSV table and requires current projections.
`export_npz` writes a compressed NumPy archive and rejects stale optimization evidence.
Both preserve `model_rejected` flags. Exports check exact row counts before they write.
The archive checks a conservative byte bound before it writes. The table counts its encoded bytes while it writes, in one pass, and stops above `maximum_output_bytes`.
An export never replaces an existing file: an existing destination raises `FileExistsError` before anything is written.
They write a temporary file and then rename it to the destination.
CSV headings that start with formula characters receive an apostrophe prefix, so spreadsheet programs do not run them.

### Resource limits and trust

Every domain owns an `XRayResourceLimits` policy. It is checked before sample arrays are allocated, before the evaluator runs, and before exports are written.
The workbook reader takes its file, archive, worksheet, and literal limits from `designopt.core.InputLimits`, as every DesignOpt reader does.

| Scope | Owner | Default limits |
| --- | --- | --- |
| Domain size | `XRayResourceLimits` | 128 variables, 256 quantities, 512 projection pairs, 512 figures |
| Computation | `XRayResourceLimits` | 250,000 samples per plot; 2,000,000 projection samples and 2,000,000 evaluator rows per request; 512 MiB estimated memory; 3,600 s background-job deadline |
| Output | `XRayResourceLimits` | 2,000,000 table rows and 200 MiB per export |
| Workbook structure | `XRayResourceLimits` | 16 sheets, 1 MiB theme |
| Workbook file and archive | `InputLimits` | 50 MiB file, 2,048 archive members, 200 MiB expanded, compression ratio 200 |
| Worksheet and literals | `InputLimits` | 200,000 rows, 1,024 columns, 5,000,000 cells; 1,000,000 characters, depth 32, and 100,000 elements per literal |

Every limit is a positive finite number. Pass a larger value directly, for example `XRayResourceLimits(maximum_pairs=2_000)`, when you know the size of the workload.
`None` and environment variables cannot disable a limit.
`XRayDomain.plan_workload()` returns an `XRayWorkPlan` with pairs, samples, evaluations, figures, memory, and output estimates.
The `set_*` methods pass their proposed records to it, so a rejected edit changes nothing.
`XRaySession.plan_optimization()` returns an `XRayOptimizationWorkPlan` with phase schedules, evaluator rows, and optimizer memory.
Its `hard_deadline_enforced` is `False`: the in-process worker cannot stop a running evaluator.
Memory allocated inside an evaluator is outside these estimates.

The workbook reader opens files read-only with OpenPyXL. It checks the ZIP container first and rejects encryption and duplicate members.
It parses theme XML with `defusedxml`. These checks limit resources; they do not sandbox code.
An evaluator is ordinary Python code that runs with the permissions of the current process. Use trusted workbooks and evaluator modules.

## Supported numeric domain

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
  [Results and unavailable data](#results-and-unavailable-data) states the resulting termination reason.
- A normalized `ConvexHullRegion.fit` raises `GeometryUnavailableError` with `arithmetic-unavailable` status
  when a physical facet coefficient or the volume is not finite, or when either underflows to zero.
- Geometry changes and containment checks raise `GeometryUnavailableError` with `arithmetic-unavailable`
  status when Qhull cannot build the hull of nearly flat convex vertices.
  `geometry_change_evidence` records this status instead of a result.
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
