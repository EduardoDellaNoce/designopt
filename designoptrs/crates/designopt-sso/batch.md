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
The native SSO runners also need a generator type that owns its state (`'static`), because each run records its
`ChaCha8Rng` start state in `initial_rng_state`.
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

## Parallel collecting runners

Three collecting runners can run the cases on several threads:
`run_batch_parallel` (generic), `run_batch_box_parallel`, and `run_batch_components_parallel`.
Each takes `workers: WorkerCount` from `designopt_core::parallel`. Use `WorkerCount::ONE` for the serial loop.
With one worker, the cases run on the calling thread in input order, and the batch stops at the first failure.
With more workers, several cases run at the same time.
Each runner returns every completed run in case order, or the first case failure in case order.
`run_batch_parallel` returns the answer of `run_batch`.
The SSO runners return `CollectedBatchRuns`, which holds the same `limit_diagnostics` as `BatchRuns`.

The runners take models that threads can share.
The generic runner takes an `Fn + Sync` runner.
The SSO runners take an evaluator factory, `Fn() -> E + Sync`, and call it once for each case.
Each case then owns its evaluator and its clone of the baseline generator.
No case reads the state of another case, so the thread schedule changes no value, label, status, or counter.
The runs equal those of the streams when each new evaluator answers as the shared evaluator of the stream does.
This holds for a deterministic evaluator that keeps no state between cases.
An evaluator with state across cases gives other results, because each case starts with a new instance.
A compensation evaluator with `append_new_closest` is an example.
Elapsed times and stage timings can change, because the threads compete for processors.
After a failure, cases above the failed case can also have run. Their outputs are dropped.
Memory holds the runs of all cases at the same time.

`run_batch_components_parallel` has two limits.
A dynamic initial region is an input error, because its provider can hold callbacks that run only on their owner thread.
Every run is metrics-only: it holds the final regions, the metrics, and the executed options,
and `optimization_result` is `None`.
Use `iter_batch_components` for dynamic regions and for complete results.

The Python and bridge batch functions take Python or host callbacks, which run on the calling thread only.
They therefore use the serial streams.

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
Optional retained iteration metrics hold the series of DesignOptPy: label counts, growth rates, configured measures, interval sizes, change ratios, stage times, and cumulative counts and times.
Pre-trim sampled purity is not a final-box feasibility certificate.

Iteration measures are normalized by the configured measure of the domain, `BoxOptimizationResult::domain_measure`. One measure function in both terms cancels its units.
Interval sizes are normalized by the domain side lengths.
A change ratio divides by the previous iteration. The first iteration has a zero predecessor. A ratio is undefined when the predecessor is zero, NaN, or infinite, or when the quotient is not finite: box metrics then hold NaN and component metrics `None`, as DesignOptPy holds NaN. So the first ratio is always undefined, and no ratio is infinite.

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
Box and component iteration metrics carry the same `IterationTimings` stage times, with the DesignOptPy stage names.
The metrics copy the record timings unchanged, so a stage that did not run stays `None`; `cumulative_seconds` sums the always measured `total`.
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
Keeping pairs intact keeps the covariance reduction that common random numbers can give.
The variance of a difference is `var(a) + var(b) - 2 cov(a, b)`.
It is smaller than the sum of the two variances only when the paired outcomes have positive covariance.
A shared random state does not guarantee this: outcomes that respond to the shared draws in opposite directions
have negative covariance, and their difference varies more than either outcome.
The reported standard error describes repeated independent pairs.
The function does not claim that different option cases are independent replicates.
It does not infer confidence coverage from finite SSO evidence.

## Native configuration tables

`read_batch_cases` reads delimited text and workbooks with explicit `BatchTableOptions` limits.
The file suffix, compared without letter case, selects the reader:

| Suffix | Reader | Delimiter when `BatchTableOptions::delimiter` is `None` |
| --- | --- | --- |
| `.csv` | delimited text | comma |
| `.tsv` | delimited text | tab |
| `.txt`, `.dat` | delimited text | detected from the header line |
| `.xlsx`, `.xlsm`, `.xltx`, `.xltm` | Office Open XML workbook | not applicable |
| `.ods` | OpenDocument workbook | not applicable |

Every other suffix fails with a message that names the conversion: save a legacy `.xls` or binary `.xlsb` workbook as `.xlsx`.
`.xltx` and `.xltm` are Excel templates in the archive format of `.xlsx` and `.xlsm`. Reading `.xlsm` and `.xltm` runs no macros.
An `.ods` table passes the bounded OpenDocument preflight of `designopt-io` first. Its error results are error cells and fail.
`BatchTableOptions::delimiter` replaces the suffix rule for every delimited-text suffix. With a workbook suffix it is an input error.
It must be one ASCII byte other than a double quote, a carriage return, a line feed, or NUL.
`csv.delimiter` must stay at its default comma, so that a delimiter set there is never ignored silently.

Detection (`.txt` and `.dat` without `delimiter`) skips a UTF-8 byte order mark and reads the header line, the bytes before the first carriage return or line feed.
It counts tab, semicolon, comma, and vertical bar outside double-quoted text, where a double quote toggles the quoted state.
The largest count wins, and a tie selects the earlier one in that order. A header without any of them fails.
A space is never a delimiter: a matrix literal such as `[1 2]` holds spaces, and a space-separated table cannot hold a blank cell.
The rule reads only the header, which holds names, so a comma inside a matrix literal of a data row cannot change the choice.
Every valid table has the headers `id` and `reference_id`, so its header holds at least one delimiter.
DesignOptPy applies the same rule with the same messages. After the delimiter is known, every delimited table follows the CSV rules below.

It uses the native `designopt-io` readers and shared bounded spreadsheet literal parser.
It never evaluates expressions, workbook formulas, or function names.
The exact `id` and `reference_id` headers are required. All headers must be unique and nonblank.
Identifiers are trimmed and compare exactly. Blank identifiers, duplicate identifiers, and unknown reference targets reject.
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
`[]` sets an optional field to `None` and replaces a fixed value. It fails for a field that does not admit `None`.
For example, `maximum_iterations` `[]` selects the automatic allocation, and box `exploration_samples` `[]` means no phase schedule.
`growth_adaptation` `[]` is the one exception: it selects the default `volume` policy, as `None` does in DesignOptPy.
`Inf` means no limit only on `maximum_function_evaluations`, `maximum_exploration_evaluations`,
`maximum_consolidation_evaluations`, `maximum_trimming_passes`, `maximum_sampler_evaluations`,
and the key `maximum_refill_batch_size` of `candidate_sampler_options`.
DesignOptPy reads these caps the same way. `Inf` on any other option, `-Inf`, and `NaN` are errors.
All completed option records are checked before the functions return run-ready cases.
Configuration errors identify the source case and the column.

`prepare_box_options` applies one configuration over fixed box options and validates the result.
`prepare_box_batch_cases` calls it for each case.
The X-Ray `optimization_options` cell also calls it, through `name_value_configuration`, which turns a name-value cell
into a configuration. So a box column name and its value mean the same in a box table and in that cell.

### Column names

A column name is an option name of DesignOptPy, such as `requirement_space`, `maximum_function_evaluations`, or `number_samples`.
Names compare exactly: case-sensitive, without trimming, and without spelling variants. Each option has one name.
The reader checks every column name before it reads a value, including columns whose cells are all blank.
A column that the selected workflow does not implement is an error. A component-only column on a box table is an error too.
Column order has no effect on the result.

Both workflows accept the growth, purity, iteration, and evaluation columns:
`requirement_space`, `apply_leanness`, `number_samples`, `exploration_samples`, `consolidation_samples`,
`growth_rate`, `adaptive_growth`, `do_not_adapt_on_full_purity`, `minimum_growth_rate`, `maximum_growth_rate`,
`minimum_purity_for_adaptation`, `maximum_purity_for_adaptation`, `minimum_growth_factor`, `maximum_growth_factor`,
`target_accepted_fraction`, `minimum_purity_reset`, `exploration_geometry_tolerance`, `exploration_purity`,
`consolidation_purity`, `maximum_iterations`, `maximum_exploration_iterations`, `maximum_consolidation_iterations`,
`maximum_function_evaluations`, `maximum_exploration_evaluations`, `maximum_consolidation_evaluations`,
`fixed_exploration_iterations`, `fixed_consolidation_iterations`, `trimming_passes`, `maximum_trimming_passes`,
`trimming_order`, `leanness_order`, `save_geometry_change`, `save_evaluated_samples`, `save_evaluation`, `save_design_score`,
`save_is_good_performance`, `save_is_physically_feasible`, `save_is_acceptable`, `save_is_useful`, and `save_evaluation_metadata`.
`growth_adaptation` takes the exact, case-sensitive text `linear`, `volume`, or `volume-conservative`.
DesignOptPy maps these names to `growth_rate_adaptation_linear`, `growth_rate_adaptation_volume`, and
`growth_rate_adaptation_volume_conservative`, the same three policies. Other text, such as `Volume`, fails.
`growth_adaptation_options` is a name-value cell, such as `{'minimum_growth_exponent',2}`. Its only key,
`minimum_growth_exponent`, is a finite positive number that sets the field of the same name: the lower endpoint `m` of the
exponent `n - (n - m) * f` of the two volume policies. Another key fails with `unknown growth_adaptation option: <name>`.
When the case selects `linear`, from the case or from the fixed options, the key fails with
`minimum_growth_exponent needs the volume or volume-conservative policy`. `{}` sets nothing, and a blank cell inherits.
DesignOptPy binds the same key to the selected policy and finds a wrong key or `linear` only at the first growth update.
This reader finds them before the first case runs. The accepted values are the same.

`number_samples` is a scalar or a schedule vector, with the meaning of DesignOptPy `CommonSsoOptions.number_samples`.
A scalar is a finite whole number of at least 1. A vector is a numeric matrix with one row or one column,
such as `[2 4]`, `[2;4]`, or `[5]`, or a one-row cell of numbers, such as `{2,4}`, with entries of the same kind.
The zero-based iteration of a phase indexes the vector, and the last entry repeats.
The value applies to each phase whose own schedule (`exploration_samples` or `consolidation_samples`) is absent
after the case is merged over the fixed options.
Box cases copy the vector into each empty phase schedule and set `number_samples` to its first entry.
Component cases store the vector in `sample_schedule` and set `number_samples` to its first entry.
A component scalar also clears a fixed `sample_schedule`, so the scalar applies as in DesignOptPy.
`[]` fails, because `number_samples` has no unset value. So do a matrix with several rows and columns, a cell with several rows,
text, a Boolean, and any entry that is 0, negative, fractional, `Inf`, or `NaN`.

Box tables also accept `trimming_slack` (a real number in `[0, 1]`), `save_candidate_box_before_trim`, and `save_candidate_box_after_trim`.

Component tables also accept these columns:

| Column | Rust field | Meaning |
| --- | --- | --- |
| `minimum_padding`, `maximum_padding` | `minimum_padding_schedule`, `maximum_padding_schedule` | Padding schedule: scalar or vector. The scalar `minimum_padding` and `maximum_padding` fields have no column. `[]` means no limit, as `None` does in DesignOptPy: it also sets the scalar field to 0 (minimum) or `None` (maximum). |
| `use_padding` | `use_padding` | Use padding rows in trimming. |
| `use_shape_samples_exploration`, `use_shape_samples_consolidation` | `shape_exploration`, `shape_consolidation` | True turns the shape rows of the phase on, and false turns them off. |
| `shape_type`, `shape_type_exploration`, `shape_type_consolidation` | `shape_exploration`, `shape_consolidation` | `advanced` or `simple`. Applies only while the rows are on. |
| `shape_samples_useful_exploration`, `shape_samples_useful_consolidation`, `reuse_previous_samples` | same names | Booleans. |
| `maximum_sampler_evaluations` | `sampling.maximum_evaluations` | Proposal cap of the component sampler: a positive integer, or `Inf` or `[]` for no limit. `0` fails. |
| `candidate_sampler_options` | `sampling.maximum_batches`, `sampling.maximum_refill_batch_size` | Name-value cell with only the keys `maximum_batches` and `maximum_refill_batch_size`. See [Values](#values). |
| `save_trimming_diagnostics` | `trimming.retain_diagnostics` | Keep trimming diagnostics. |
| `defer_leanness_updates` | `trimming.defer_leanness_updates` | Boolean. True combines the leanness cuts of exact-mask components in one update; the default false applies one update per exclusion. |
| `save_padding_samples` | `retain_padding_samples` | Keep padding rows. |
| `save_candidate_regions_before_trim`, `save_candidate_regions_after_trim` | `retain_regions` | Keep candidate regions. |
| `save_sampling_box_before_trim`, `save_sampling_box_after_trim` | none | Accepted only as false or blank. |

### Shape columns

For each phase, the case is merged over the fixed options first.
A true `use_shape_samples_<phase>` turns the shape rows of that phase on, and a false one turns them off.
If that column is blank, the rows keep the on or off state of the fixed options. A type column never turns rows on or off.
While the rows are on, the type of the phase is `shape_type` when it is given (nonblank and not `[]`),
else `shape_type_<phase>` when it is given, else the fixed type, else the default of the phase
(`advanced` in exploration and `simple` in consolidation). Column order has no effect.
This is the DesignOptPy rule.
In a Rust record, `shape_<phase>` is `None` when the rows are off, and `Some(type)` otherwise.
This gives one representation limit. When the fixed options remove the rows and the case sets
`use_shape_samples_<phase>` true without a type, DesignOptRs uses the phase default, because the record holds no type
for a removed phase. DesignOptPy uses its fixed type, which is the same default unless an API caller set another type.
Files read with default fixed options give the same result in both readers.

### Save columns

Each `save_*` column is one Boolean: the literal `true` or `false` in any letter case, or a Boolean workbook cell.
Numbers are not Booleans. There is no shortcut for all arrays.
Rust records keep some arrays together, so several columns can set one Rust field.
The box field `save_labels` holds `save_design_score`, `save_is_good_performance`, `save_is_physically_feasible`,
`save_is_acceptable`, and `save_is_useful`. The component field `retain_evaluations` holds these five and `save_evaluation`.
For such a group, the field is true when at least one nonblank column of the group is true in the case.
It is false when every nonblank column of the group is false, and it inherits the fixed value when all are blank.
So Rust can keep more arrays than one column requests, and one false column with no true partner clears the whole group.
`save_evaluation_metadata` sets the field of the same name in box and component options. The records then keep the
evaluator metadata of each batch in `evaluation_metadata`, shared with the evaluation and not serialized.
`save_sampling_box_before_trim` and `save_sampling_box_after_trim` name arrays that Rust results do not hold.
These two columns accept false or blank. True is an error that names the column.

### Values

Enumerated values compare exactly. `requirement_space` is `Omega0`, `Omega1`, `Omega2`, or `Omega3`.
`apply_leanness` is `always`, `end-only`, or `never`. `trimming_passes` is `single`, `reduced`, or `full`.
`trimming_order` is `score-ascending`, `score-descending`, `score-ascending-then-descending`, or `random`.
`leanness_order` is `score-ascending` (default), `score-descending`, or `random`. It sets `leanness_order` of box options
and `trimming.leanness_order` of component options. Leanness takes one order, so `score-ascending-then-descending` fails
with `leanness_order must give one order: score-ascending, score-descending, or random`.
Component sample and padding schedules accept scalar counts or row/column count vectors.
Their last entry repeats under the component workflow's normal schedule rules.
A name-value cell accepts one row of alternating names and values, `{'maximum_batches',5,'maximum_refill_batch_size',100}`,
or rows of two entries, `{'maximum_batches',5;'maximum_refill_batch_size',100}`. A later repeated name replaces the earlier one.
Inside `candidate_sampler_options`, both readers check the two keys when they prepare the options, before the first case runs:

- `maximum_batches` is the proposal batch count per component (default 1000). It must be a finite whole number of at least 1.
  `Inf`, `[]`, 0, a negative or fractional value, and `NaN` fail. DesignOptPy has no unlimited batch count,
  and a rejection sampler without a batch cap need not end when the region is empty.
- `maximum_refill_batch_size` is a finite whole number of at least 1, or `Inf` or `[]` for no cap.
  No cap is `sampling.maximum_refill_batch_size` `None`: one batch holds the requested row count.
  0, a negative or fractional value, `-Inf`, and `NaN` fail.

DesignOptPy also accepts columns that hold functions, their `<function>_options` cells, and `logging_level`.
Text cannot name a function, and DesignOptRs has no per-run logging option, so these columns are errors here.
`growth_adaptation_options` is the one exception: it sets a typed field of the built-in volume policies.
A native run writes its progress records through the `log` facade, and the application selects them
(see "Progress records" in `README.md`). The `logging_level` error names this reason.

For example, this CSV sets case-specific sample counts and retains a fixed growth rate in the reference case:

```csv
id,reference_id,number_samples,growth_rate,trimming_slack
reference,,100,,0.25
comparison,reference,200,0.05,
```

`prepare_batch_cases` supplies the same inheritance and validation behavior for caller-owned option types.
Its `apply` callback can resolve a known function registry or bind typed solver settings.
Configured executable functions remain caller-owned Rust values; table text does not execute them.

`write_batch_cases` exports literal configurations through native CSV or XLSX writers.
A `.csv` table is always comma-separated. `BatchTableOptions::delimiter` applies only to reading, so `Some` is an input error.
A non-default `csv.delimiter` is an input error too. Neither creates a file.
Input identifiers must already be trimmed.
It writes the union of column names in sorted order and uses blanks for absent options.
Its literal formatter checks shared depth, scalar, and byte limits before opening an output destination.
This export preserves configuration meanings. It does not preserve workbook formatting or formulas.

## Comparison data for figures

The figure-free functions of `batch` prepare what the batch figures draw. They run no model, draw no random number,
and return `Ok` when the data was prepared, not when a run converged.

`batch_box_metric_series(cases, metrics, case_ids)` and `batch_component_metric_series(cases, metrics, box_run,
normalization, case_ids)` return one `BatchMetricSeries` per selected case, in case order: the measure before trimming,
the sample purity, and the cumulative evaluations (as `f64`) of every retained iteration. `MetricAvailability` holds one
finite-value mask per series, so a NaN or infinite value is missing evidence, never a zero. `BatchSeriesStatus` is
`available` (some iteration has three finite values), `processed-unavailable` (iterations exist, none complete), or
`unavailable` (`history` is `None` or empty; the vectors are then empty). `run_status` is the hyphenated termination
reason, such as `iteration-limit`. `case_ids: None` selects every case; `Some(ids)` selects exact IDs, keeps the case
order, and rejects an empty list (`case_ids must name at least one case; pass None to select every case`) and unknown
IDs (`unknown case_ids: <id>, <id>`). The count check (`cases and metrics must have equal length`) and the exact ID
check (`cases must have unique IDs`) run on the full batch first. A `reference_id` that names no case is accepted.

`BoxMeasureNormalization { stage, comparison }` divides every component measure, and the box series (ID `box`), by one
box measure: `comparison` when given, else the last measure before trimming of the box run
(`BoxMeasureStage::LastSampledBeforeTrim`, `last_sampled_before_trim`, the default) or its `final_measure`
(`FinalReturned`, `final_returned`). Without box run and `comparison`, the measures stay raw and `normalization` is
`None`. The purity is never divided. The errors are those of DesignOptPy `plot_batch_component_metrics`:
`final returned box measure is unavailable; supply box_result`, `box_result has no retained measure history; supply
box_measure_comparison`, `final returned box measure is unavailable; supply box_measure_comparison`, and
`box_measure_comparison must be finite and positive`.

`sensitivity_selections(cases, values)` returns the one-option-at-a-time selections of declared cases. A group is a
`reference_id` that equals a case ID exactly. For each group and each option name with a finite numeric reference
value, `related_indices` holds the reference and the group cases with a finite numeric value, and `individual_indices`
holds the reference and the cases that differ from it in this option alone. Both are sorted by value, stable for ties.
A selection exists only with two or more individual runs, because the related runs alone mix the effects of every
option that they change. `OptionValues::Declared` reads the case options. `OptionValues::ExecutedBox(&executed)` and
`ExecutedComponent(&executed)` read the executed options of the runs (`BatchBoxRun::executed_options`,
`BatchComponentRun::executed_options`), one per case: a name that the column table holds (a field, `number_samples`,
`growth_adaptation`, or a save group) has its executed value in every case and `value_source = executed`.
`maximum_iterations` reads the sum of `phase_iterations()`, the two phase limits read its entries, the phase schedules
read the resolved schedule (one entry reads as its number), `number_samples` reads the common schedule when the two are
equal, and every other held name reads the record value, so `growth_rate` stays the requested rate before clipping;
a component count schedule, such as `minimum_padding`, reads as its count or its entries, as the DesignOptPy `Schedule`.
Any other name keeps its declared value and `value_source = declared`. Executed values attribute an effect only to
settings that ran: two cases that the case limits equalized give no selection for the equalized option.

Known differences from DesignOptPy `sensitivity_selections`:

1. A `save_*` label column is one grouped field in DesignOptRs and one field per flag in DesignOptPy, so two cases that
   declare different flags of one group can match in Rust and differ in Python.
2. A box `number_samples` vector together with an explicit phase schedule that differs from it keeps only the first entry
   in the Rust record, so Rust reads that first entry where Python reads a non-numeric tuple.
3. `BatchConfiguration` is a `BTreeMap`, so the names of one case come in sorted order; the union order of the names,
   and thus the order of the selections, can differ from the column order that DesignOptPy keeps.
4. DesignOptPy compares values through NumPy, so a declared `true` equals `1`; Rust compares variants, so
   `Boolean(true)` and `Number(1.0)` differ.
5. Some DesignOptPy record fields are not held in DesignOptRs: the shape columns (`use_shape_samples_exploration`,
   `use_shape_samples_consolidation`, `shape_type`, `shape_type_exploration`, `shape_type_consolidation`),
   `save_sampling_box_before_trim`, `save_sampling_box_after_trim`, and names without a Rust column, such as a component
   `measure_options`. Such a name reads its declared presence and value. It is never numeric, so it forms no selection,
   but it can change the individual group: when one case declares a default value, such as
   `use_shape_samples_exploration = true`, and its reference does not, DesignOptPy holds equal executed values, while
   DesignOptRs sees a missing name, so the case is not an individual run.

The DesignOptPy reference vectors are in `tests/data/reference-vectors` (`G042-*`, `G043-*`), and
`tests/batch_comparison_data.rs` checks them.

## Current limits

The module does not resolve executable callbacks from arbitrary text.
Plotting and measured-result workbook export use their respective native components.
The batch figures are drawn by `designopt_plotting::batch` from plain records, and `designopt_examples::batch_figures`
connects the batch cases and runs with them through the comparison data above.
The plotting route of run metrics is `designopt_plotting::sso_metric_views`, fed by the adapters of
`designopt_examples::sso_figures`.
It does not create independent repeated-run seeds automatically.
Supply each replicate's explicit baseline generator and retain its pairing when comparing repeated runs.
Tutorial 10 (`tutorial_10_independent_replicates` of `designopt-examples`) shows the pattern: one seed per replicate, `seed + i`.
The behavior fixtures are in `tests/batch_behavior.rs`, `tests/batch_tables.rs`, and `tests/batch_parallel_runners.rs`.
