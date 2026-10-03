# Sso API

## Solution-space optimization

Batch tables use exact `ID` and `ReferenceID` headers. Required IDs are checked
before string conversion and stripped of surrounding whitespace; numeric IDs use
decimal text. CSV and XLSX row and cell budgets both include the header. Empty
option cells inherit the fixed run policy. In typed SSO batches, an explicit
`Inf`/`Infinity` cell selects an unlimited evaluation or trimming-pass cap, where
the corresponding option supports `None`; a blank cell never resets a fixed cap.

Pass `ResourceBudgetPolicy` to `read_batch_cases(..., limits=...)` or
`batch_sso_stochastic_analysis(..., input_limits=...)` to bound literal text,
nesting, and produced elements as well as table bytes, rows, columns and cells.
`WorkbookReadLimits` supplies only table/archive controls. XLSX readers preflight
actual worksheet coordinates before OpenPyXL creates read-only rows and enforce
produced cell limits while streaming. Missing or understated dimensions do not
truncate data. Public reusable primitives live in `designopt.core.io`:
`preflight_workbook_worksheets`, `iter_bounded_worksheet_rows`,
`validate_workbook_archive`, and `validate_archive_members`.

Configured native callbacks retain their original signature. Bound
`maximum_passes`, `resources`, and `geometry_work` policies intersect with caller
hard limits; the tighter cap applies. Bound `retain_diagnostics` cannot enable
history when the orchestration call disabled it.

Selective projections retain raw deficit evidence and mask disabled performance
and physical requirements with neutral negative infinity. Active-only margins
therefore keep their negative score; all inactive requirements receive the
neutral good score `-1`. `performance_scoring` and `physical_scoring` accept shared
`DeficitScoringPolicy` objects, and requirement labels remain deficit-derived.
`ProjectionEvaluation` is the neutral result record in `designopt.sso.models`.

Projection computation and plotting share a work preflight before automatic pair
materialization, sampling, evaluation or figure creation. `maximum_total_samples`
and `maximum_evidence_bytes` bound computation; plotting additionally enforces
`maximum_axes` (default 256), including unused cells in an explicit axes grid.
Use explicit `desired_pairs` for targeted high-dimensional views.

Candidate slice functions and `plot_region` accept `allocation_policy=SlicePlotPolicy(...)`.
The policy bounds classified cells, edge grids, full-dimensional design embeddings,
classification masks and estimated rendering buffers before materialization, using
Python integer products in every one-, two- and three-dimensional path.
Classification is chunked according to `classification_batch_size` (default
10,000). The conservative default allocation cap is 256 MiB; callback and
Matplotlib internal allocations remain outside that estimate.

Metric plotters transfer ownership of their complete figure suite only after
rendering, formatting and saving succeed. Any failure closes figures owned by
that call, including successful earlier batch views, while preserving caller
figures and axes. `close_after_saving` closes returned figures after successful
saves; no plotter calls `show`.

::: designopt.sso
    options:
      show_root_heading: true
      members_order: source
      filters:
        - "!^DesignEvaluation$"

## Product-family design

Commonality and assignment models for grouping boxes and components across a
product family; not re-exported from the `designopt.sso` package root.

`designopt.sso.family.CandidateRegion` and
`designopt.sso.family.components.CandidateRegion` name the same family input
contract: `RegionQuery | FamilyRegionQuery`. Native candidate regions supply
`bounds` and `classify(designs)` through `RegionQuery`. A family-only adapter
can instead supply `lower_bounds`, `upper_bounds`, and `contains(designs)`;
its membership mask has one Boolean value per sample row. Family membership
queries do not require sampling or trimming methods.

`ScoredFamilyRegionQuery` additionally supplies classification scores for
ranking. A plain `FamilyRegionQuery` uses its membership mask and bound-based
scores. Bounds are an outer envelope: family algorithms verify a common design
against every grouped region, and the envelope alone does not certify that
arbitrary points lie in the intersection.

::: designopt.sso.family.component_regions.CandidateRegion
    options:
      show_root_heading: true

::: designopt.sso.family
    options:
      show_root_heading: true
      members_order: source

::: designopt.sso.batch
    options:
      show_root_heading: true
      members_order: source
      members:
        - BatchEvaluatorFactory
        - CaseEvaluatorFactory
        - ZeroArgumentEvaluatorFactory

::: designopt.sso.component
    options:
      show_root_heading: true
      members_order: source
      members:
        - ComponentChoiceStrategy
        - CutCostStrategy
        - OptimalComponentChoiceStrategy
        - choose_component_trim_result
        - corner_cut_candidates

::: designopt.sso.models
    options:
      show_root_heading: true
      members_order: source
      members:
        - BoxIterationRecord
        - BoxTrimmingStrategy
        - CandidateRegionFactory
        - ComponentIterationRecord
        - ComponentSamplingStrategy
        - ComponentShapeStrategy
        - ComponentTrimmingStrategy
        - GrowthAdaptationStrategy
        - IterationTimings
        - SsoIterationRecord
        - TrimmingOrderStrategy

::: designopt.sso.regions
    options:
      show_root_heading: true
      members_order: source
      members:
        - SamplingMethod
        - all_corner_directions

