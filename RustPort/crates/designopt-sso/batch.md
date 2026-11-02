# Native batch analysis

`designopt_sso::batch` runs typed comparison cases and summarizes their numerical evidence.
All execution remains in Rust.
It does not invoke Python or another external runtime.

## Typed cases and validation

`BatchCase<O>` contains a unique case identifier, an optional reference identifier, and typed effective options.
For example, `BatchCase<BoxSsoOptions>` selects the native box options type.
Construct typed options directly, or resolve table configurations with the preparation functions below.
Execution uses typed options after preparation.

`validate_batch_cases` checks every identifier, reference target, and options record before any runner call.
An empty batch is valid.
A nonempty reference must identify a case in the same batch.
Option failures preserve their numerical error category and include the source case identifier.

`iter_batch` receives the cases, a baseline random generator, an options validator, and a mutable runner closure.
The runner receives one case and a mutable clone of the baseline generator.
It can capture a shared evaluator or create a fresh evaluator for each case.
The iterator retains no completed result collection.
Each advancement runs one case and yields `BatchRun<O,T>`.

A runner failure yields `BatchFailure` and ends the stream.
The failure retains its case identifier and original `DesignOptError` source.
Already yielded results remain with the caller.
`run_batch` instead collects all completed results and returns the first failure.
Use streaming when partial completed records or bounded result retention matter.

## Common random numbers

Every case starts from the same complete baseline generator state.
This method is called common random numbers.
Matched starts reduce uncontrolled initial sampling differences in algorithm comparisons.
Algorithms that consume different numbers of draws can diverge later.

The generator's `Clone` implementation must copy independent state.
The standard `ChaCha8Rng` implementation satisfies this requirement.
Custom generators with shared mutable clone state do not satisfy the batch contract.
The caller's independently cloned baseline does not advance.
Pass a seeded generator to reproduce native starts across invocations.
Native seeds do not reproduce NumPy's generator sequences.

Shared evaluator state can still affect later cases.
Create isolated evaluators inside the generic runner when comparisons require evaluator-state independence.
The generic runner places no universal thread-safety requirement on evaluators or callbacks.

## Native SSO streams

`iter_batch_box` runs native box solution space optimization (SSO) cases.
It validates every `BoxSsoOptions` record before model work.
It also checks the shared initial box against the domain before the first run.
`iter_batch_components` runs `ComponentSsoOptions` cases with one native component layout and initial region collection.
It validates every options record first.
The component optimizer checks the common geometry before sampling.

Both streams retain final owned geometry and scientific metrics.
Both streams accept a final optional `case_limits: Option<&BatchCaseLimits>` argument.
Pass `None` to preserve the declared execution settings.
`retain_optimization_results=true` also retains the complete native result.
Explicit false releases that result after metrics are calculated.
This option changes evidence storage only.
It does not change optimizer options, random draws, work budgets, or search thoroughness.

The generic `iter_batch` can run custom native workflows or create an evaluator for each case.
Collect either SSO stream when all results are needed together.
Process and release each yielded record when only summaries are needed.

## Common case limits and executed options

`BatchCaseLimits` applies optional common limits to every case before model work.
`sample_count` must be positive. Iteration and function-evaluation caps can be zero.
Every declared case is validated before limits apply.
Phase schedules and iteration allocations are resolved before capping them.
This prevents an evaluation cap from changing the intended phase allocation.

Sample limits use one factor across all cases and both phases:

```text
factor = min(1, sample_count / largest_resolved_phase_sample_count)
new_count = max(1, floor(old_count * factor))
```

The common factor preserves relative sample counts before integer rounding.
A limit of 20 scales phase counts 80 and 20 to 20 and 5.
`maximum_iterations` caps each resolved phase independently.
`maximum_function_evaluations` caps each case's total model row budget independently.
Caps restrict existing limits; they do not enlarge smaller declared limits.

`prepare_box_case_limits` and `prepare_component_case_limits` return executed options and change diagnostics.
`iter_batch_box` and `iter_batch_components` return `BatchRuns`, which iterates the runs and holds the same `limit_diagnostics`.
Two equalized cases execute equal settings, so their comparison says nothing about the declared difference.
Case identifiers compare exactly, so `A` and `a` are two cases.
Diagnostics name changed cases and distinct resolved cases made equal by the limits.
The Python boundary emits `CaseLimitsWarning` for those conditions.
Equalized cases cannot show the effect of declared differences removed by the cap.

`BatchBoxRun.executed_options` and `BatchComponentRun.executed_options` retain the settings that ran.
`BatchRun.case.options` continues to describe the declared case.
Executed options remain available when the full optimization result is released.
Python returns `[{case: ..., result: {solution_space, metrics, optimization_result, executed_options}}]`.

## Scientific metrics

`postprocess_box` preserves actual evaluator rows, evaluator calls, completed iterations, and the optimizer's termination reason.
It also preserves `termination_reasons` and `has_useful_retained_evidence` from the optimizer.
These fields distinguish stopping decisions from retained useful evidence.
These scalar totals remain available when optimizer history was disabled.
Optional retained iteration metrics hold the series of the Python package: label counts, growth rates, configured measures, interval sizes, change ratios, stage times, and cumulative counts and times.
Pre-trim sampled purity is not a final-box feasibility certificate.

Iteration measures are normalized by the configured measure of the domain, `BoxOptimizationResult::domain_measure`. One measure function in both terms cancels its units.
Interval sizes are normalized by the domain side lengths.
A change ratio divides by the previous iteration. The first iteration has a zero predecessor, so its ratio is infinity for a positive value and NaN for a zero value.

The final configured measure remains separate from ambient geometric box volume, which is normalized by domain volume.
A zero-volume domain gives an unavailable normalized value.
Fixed coordinates can produce a true zero volume.
Positive-volume underflow and volume overflow keep the completed run, and the metric is `None`. They do not become false zero measurements.
Missing history is `None`, not a fabricated empty scientific trace or numerical zero.

`postprocess_components` adds total and normalized measures, change ratios, padding counts and share, and shape counts per iteration.
It preserves final component measurement diagnostics.
It also preserves all termination reasons and the useful-evidence flag.
These include the original exactness and statistical uncertainty fields.
An estimated measure remains an estimate.
The summary also preserves unavailable-geometry status, sampler proposal counts, and actual model work.
Optional iteration metrics retain per-component pre-trim and post-trim measurements.
Its `final_measure` is `Some(value)` after successful measurement and `None` when measurement was unavailable.
An initial measurement work limit preserves the initial regions and evaluates no model rows.
It reports primary `NotRun` and retains `WorkLimit` in `termination_reasons`.
Batch metrics preserve its unavailable measure and empty component-measure list in both result-retention modes.
Unavailable measure is not numeric zero. The original termination and geometry status remain available for interpretation.
Each `MeasureEstimate.value` and `standard_error` is optional.
Pending or unavailable geometry retains `None` for undefined values.

## Frozen dynamic regions and metadata

Component batch solutions retain owned `Region` clones.
Dynamic clones share a frozen snapshot; mutable provider operations run on detached working copies.
Releasing a full optimization trace therefore does not turn the retained final geometry into a live callback alias.
Missing capabilities, failed snapshots, and callback failures retain their numerical error signals.

`component_solution_metadata` exports retained regions as data only.
`BatchComponentRun::solution_metadata` applies it to one run's retained solution.
Dynamic descriptors preserve their `MetadataOnly` or `RequiresRegistry { key, version }` restoration declaration.
The export holds data only. It contains no executable code and promises no portable restoration.
Registry dependence does not promise that the geometry can be restored.
Batch decoding does not fabricate executable providers or invoke callback names from metadata.
An explicit region registry controls restoration and can reject insufficient or unavailable geometry data.

## Descriptive and paired statistics

`descriptive_statistics` accepts optional finite scalar observations.
`None` represents unavailable evidence and increments the missing count.
NaN or infinity returns an input error.
The function never silently discards invalid numerical values.

The mean uses all available observations.
The sample variance centers observations at the first finite observation before applying Welford's online recurrence.
This preserves small spreads around a large constant offset, even when the returned absolute mean needs rounding.
The recurrence accumulates the central sum of squared deviations divided by a shared squared scale.
Increasing that scale rescales the stored sum.
The final calculation divides by `n-1` before restoring the squared scale.
An overflowing unnormalized central sum therefore does not prevent a representable sample variance.
Its standard error is `sqrt(sample_variance)/sqrt(n)`.
Taking the square root before division avoids prematurely underflowing a small positive variance divided by `n`.
No observations give unavailable mean, minimum, maximum, variance, and standard error.
One observation gives a mean but no sample variance or standard error.
Unrepresentable centered differences, means, or sample variance return a numerical error.
A positive variance that underflows to zero also returns a numerical error.
Constant observations still return a true zero sample variance when at least two observations exist.

`paired_difference_statistics` accepts matched `(case, reference)` observations.
It summarizes `case-reference` for each available pair.
A missing member makes the pair unavailable.
Keeping pairs intact preserves covariance reduction from common random numbers.
The reported standard error describes repeated independent pairs.
The function does not claim that different option cases are independent replicates.
It does not infer confidence coverage from finite SSO evidence.

## Native configuration tables

`read_batch_cases` accepts CSV, XLSX, and XLSM paths with explicit `BatchTableOptions` limits.
It uses the native `designopt-io` readers and shared bounded spreadsheet literal parser.
It never evaluates expressions, workbook formulas, or function names.
The exact `ID` and `ReferenceID` headers are required and must be unique.
IDs are trimmed. Blank IDs, duplicate IDs, and unknown reference targets reject.
Workbook selection uses an exact optional sheet name, or the first sheet in workbook order.
CSV row widths must match the header. Missing workbook tail cells are blank.

`BatchOptionValue` retains numbers, Booleans, text, numeric matrix shape, and nested rectangular cell arrays.
Raw blank cells and whitespace-only CSV text become `Blank`.
They inherit the fixed option. A quoted empty string remains actual empty text.
Examples of data literals include `true`, `0.25`, `[2 4; 6 8]`, and `{'Full',[1 2]}`.
Text, nesting, and scalar-element work obey the shared `LiteralLimits`.
Table byte, row, column, worksheet, and cell limits remain separately configurable in the native IO options.

`prepare_box_batch_cases` and `prepare_component_batch_cases` apply case values over caller-supplied fixed options.
Start from `BoxSsoOptions::default()` or `ComponentSsoOptions::default()`, then set fixed policies before preparation.
Blank cells preserve these fixed values; numeric zero remains an explicit value.
`Inf` on an evaluation, pass, proposal, batch, or batch-size cap means no limit, as in Python. `[]` clears another optional field.
All completed option records are checked before the functions return run-ready cases.
Configuration errors identify the source case.

An SSO table has one schema: the CamelCase public option names, compared exactly, such as `RequirementSpacesType`, `MaxEvaluations`, and `NumberSamplesPerIteration`.
One translation in `batch.rs` maps these columns to the Rust fields, so one table runs in Python and Rust.
An unknown column is an error. Rust field names are for options built in code.
Name-value cells set nested controls, such as `{'PassesCriterion','reduced','MaximumPasses',4}` in `TrimmingOperationOptions`.
`TrimmingOrderOptions` takes `OrderPreference`, and `CandidateSpaceSamplingOptions` takes `MaxIterations`, `MaxFunctionEvaluations`, and `MaximumRefillBatchSize`.
`SaveIterationData` takes `all` or a cell of names. `all` selects every array except `GeometryChange`, which requests extra comparison work.
Policy strings use the Serde names, such as `Omega2`, `full`, `never`, or `score-ascending`. Requirement spaces are exactly `Omega0` to `Omega3`.
A shape-type column selects shape rows, and a false `UseShapeSamples` column removes them.
Component sample and padding schedules accept scalar counts or row/column count vectors.
Their last entry repeats under the component workflow's normal schedule rules.

A column that holds a function, such as `MeasureFunction` or `TrimmingOperationFunction`, has no text form in Rust, and so is an error here. `GrowthAdaptationFactorFunction` takes the name `linear`, `volume`, or `volume-conservative`.
`LoggingLevel` is an error too, because this crate has no logger.

For example, this CSV sets case-specific sample counts and retains a fixed growth rate in the reference case:

```csv
ID,ReferenceID,NumberSamplesPerIteration,GrowthRate,TrimmingOperationOptions
reference,,100,,"{'Slack',0.25}"
comparison,reference,200,0.05,
```

`prepare_batch_cases` supplies the same inheritance and validation behavior for caller-owned option types.
Its `apply` callback can resolve a known function registry or bind typed solver settings.
Configured executable functions remain caller-owned Rust values; table text does not execute them.

`write_batch_cases` exports literal configurations through native CSV or XLSX writers.
Input identifiers must already be trimmed.
It writes the union of column names in sorted order and uses blanks for absent options.
Its literal formatter checks shared depth, scalar, and byte limits before opening an output destination.
This export preserves configuration meanings. It does not preserve workbook formatting or formulas.

## Current limits

The module does not resolve executable callbacks from arbitrary text.
Plotting and measured-result workbook export use their respective native components.
It does not create independent repeated-run seeds automatically.
Supply each replicate's explicit baseline generator and retain its pairing when comparing repeated runs.
The behavior fixtures are in `tests/batch_behavior.rs` and `tests/batch_tables.rs`.
