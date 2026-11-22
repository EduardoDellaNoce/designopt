# XRay projection and evidence contract

## Stored-source projection rows

`XRayConfig::sample_data` selects owned observations instead of a model.
The evaluator ID must then be empty. A live domain cannot switch source modes.
`XRaySampleData` keeps finite design coordinates and non-NaN direct measures in named column order.
`XRayDomain::from_samples` binds missing names, aligns existing names, and clears model identity.
Full configuration provenance includes every retained observation.

Stored panels select rows inside the design space and inside the solution box on hidden coordinates.
`source_indices` preserves original row provenance, including duplicate observations.
`source_mode` is `stored`, `samples_per_pair` is zero, and `per_pair_counts` gives exact panel sizes.
Stored projections run no sampler or evaluator. Their work counts remain zero.
One stored request validates the stored arrays once and selects the rows of each pair once.
The work plan and the panels share these row lists.
A stored panel holds only its source row indices (`PanelRows::Stored`).
The deficits and labels of every stored row exist once, in one `StoredEvaluation` that all panels share.
The designs and raw measures are read from the shared `XRaySampleData`.
So no panel copies a stored row, and a narrowed box copies none either.
The row methods of `Projection` read stored and model panels with the same panel row index.
Empty panels are valid. `Projection::arrays` gives them zero-row matrices with their declared widths.
Stored rows bypass the model-sampling work cap. Available memory still limits retained arrays.
Session schema version 5 writes the observations once, in the session configuration,
the shared deficits and labels once, as `stored_evaluation`, and the source indices of each panel.
`validate_projections` checks the shared evaluation once against the observations,
and the source indices of each panel against the eligible rows of its pair.
These observations establish no response between their design rows.

An XRay configuration stores valid records and positive scalar work settings.
It can store more projection work than one request can admit.
Changing samples and pairs in either order remains valid.

`XRayConfig::plan_workload` checks one projection request.
The fixed limit is 2,000,000 samples, summed over all selected pairs.
The request rejects an excess before sampling or model evaluation.
`XRayWorker::start` checks this limit before it creates a worker.
Optimization does not apply the projection limit.

## Projection fields and activation

A `Projection` holds `pair`, `performance_active`, and `rows`.
`rows` is `PanelRows::Sampled(PanelArrays)` for a model panel, or `PanelRows::Stored(StoredRows)` for a stored panel.
The raw normalized deficits of a model panel are `PanelArrays::performance_deficit` and `physical_deficit`.
The raw deficits of a stored panel are the rows of the shared `StoredEvaluation` that its source indices select.
`Projection::performance_deficit_row` and `physical_deficit_row` read one row of either kind.
`Projection::arrays` gives the arrays of either kind as `PanelArrays`; for a stored panel they are a copy.
The raw deficits preserve the finite margin of an inactive performance requirement.
`performance_active` declares the performance columns used for labels, scores, and markers.
Every physical deficit always determines physical feasibility.
The `active` field of a physical quantity does not disable its requirement.
The graphical editor exposes activation only for performance quantities.

Classification uses effective performance deficits.
An inactive finite deficit becomes negative infinity in them.
Positive infinity stays a model-rejection signal, including in an inactive column.
Physical deficits are never masked.
This keeps numerical margins separate from classification decisions.
With every performance quantity active, the effective deficits are the raw deficits.
The steps copy the deficit matrices as follows:
- A model run moves both raw matrices into its labeling step and back into the panel.
  It copies no matrix when every performance quantity is active.
  With an inactive quantity, it copies only the performance matrix, to mask it.
- The evaluation of the stored rows, and its check in `validate_projections`, copy no matrix when every
  performance quantity is active. With an inactive quantity, they copy both matrices once.
- A relabel, and the check of a model panel in `validate_projections`, copy both matrices once.

The optimizer receives the same performance mask inside its evaluator adapter.
It does not need a second model evaluation.
Native marker indices remain zero-based `Option<usize>` values.
`None` means no ordinary violation or a model-rejected row.

## Shared arrays

Every row-aligned array of a model panel (`PanelArrays`) is a shared, read-only value (`Arc`).
A clone of a projection copies pointers, not rows.
A pair that reuses the samples of its transposed pair shares all arrays of that pair.
A pair that a reusing run copies from an earlier run shares all arrays of that run.
A relabel shares the samples, raw measures, numeric channels, and batch metadata of its model run.
Stored panels share one `StoredEvaluation` and, for equal eligible rows, one index list.
`Arc::make_mut` gives a private copy to change.
The serialized form of a model panel writes the values, so sharing does not change a session file.
`validate_projections` checks the arrays of a shared model panel once.
It still checks the pair, the row count, and the sample bounds of every model panel.
`retained_numeric_bytes` counts each panel row, so it can exceed the memory of shared arrays.

## Reuse after a box-bound edit

`compute_projections_reusing` handles an edit of box bounds only.
A pair samples its two shown variables over the design space and the other variables over the solution box.
A pair that shows every edited variable therefore has an unchanged sampling box.
Its retained projection is a valid draw for the current inputs, and the run copies it.
The other pairs draw from the seeded stream in pair order and call the sampler and the model.
`reusable_pairs` names the copied pairs, or the reason that no pair is copied:
stored observations, another domain, a relabeled result, a changed declared input or batch size,
an edit of any input other than the box bounds, or no box-bound edit.
The model receives the whole configuration, so it could read the box bounds.
A call of `compute_projections_reusing` declares that the model responses do not depend on them.
No registry flag and no check confirm it.

`ProjectionResult::reused` lists, for each earlier run that drew copied pairs, the pairs,
its seed, and its numerical configuration. A pair copied twice keeps the run that drew it.
`sampling`, `evaluation_batches`, and `work_plan.evaluation_count` count only the evaluated pairs.
`validate_projections` checks that each recorded run differs from the result
only in the box bounds of the two variables that its pair shows.
A copied pair draws nothing from the stream, so a seeded result differs from a full recomputation.
A stateful custom sampler gets one call per evaluated pair.
Relabeled results are not reused, and results with copied pairs are not relabeled.
A result without copied pairs writes no `reused` field.

## Relabel without a model call

`relabel_projections` computes the labels of retained model projections again for the current inputs.
It calls neither the sampler nor the model.
`RelabelScope::Labels` admits edits of performance activation, the requirement space, the marker criterion,
and the optimization options.
The engine applies activation after the model call, so the retained raw deficits stay valid.
`RelabelScope::LabelsAndLimits` also admits limit edits.
It converts the deficits of a group with changed limits again from the retained raw measures.
This needs an evaluator whose raw measures do not depend on the limits,
and whose deficits equal the limit conversion of `MeasuresEvaluator`.
`EvaluatorRegistry::declare_limit_independent_measures` records this property for a compiled model.
`relabel_scope` names the reason when no relabel applies:
a bound, pair, parameter, sampler, or batch-size edit, a changed declared input, or stored observations.

A relabeled `ProjectionResult` keeps the samples, seed, work plan, sampling diagnostics,
and `evaluation_batches` of its model run.
Its `relabel` record names that run and its elapsed time.
`elapsed_seconds` is the relabel time.
With the Worst marker criterion, the labels equal those of a model run that draws the same samples.
The Random criterion draws its markers from the marker stream of the relabel seed (stream 1 of its ChaCha8 generator),
as a model run draws them from the marker stream of its seed.
So a relabel with the seed of the model run and unchanged effective deficits gives the markers of that run
when the run copied no pair.
`validate_projections` checks that the recorded model run differs only in the inputs of the recorded scope.
A result without a relabel writes no `relabel` field, so other session files keep their form.

## Counts and retained evidence

`XRayWorkPlan` stores exact pairs, rows, and panel counts.
The first evaluator batch supplies `numeric_channel_layout`.
Every later batch and pair must have the same layout and dtype.
`retained_numeric_bytes` equals rows times the sum of `column_count * element_bytes` over retained channels.
It counts retained deficits, retained raw measures, and extra numeric channels.
It does not count samples, labels, arbitrary metadata, or allocation overhead.
This value is an exact channel-byte count, not a process-memory estimate.

`NumericChannel` stores row-major bytes with the original real dtype.
Boolean, integer, float32, and float64 representations remain distinct.
Integer channels never pass through float64 during batching.
Both optional raw-measure channels remain native float64 matrices.

`chunk_lengths` aligns each retained batch with its sample rows.
`batch_metadata` retains every evaluator metadata payload in batch order.
The Python binding returns a one-batch payload unchanged, apart from copied known numeric channels.
For several batches, `evaluator_output` contains `chunk_lengths`, `batch_metadata`, and joined extra channels.
Known normalization factors broadcast to sample rows.
Known prediction-range masks use one column.
Known numeric copies are read-only in Python.
Unknown payload fields remain caller-owned, as in the target Python contract.

Python declarations preserve the payload type through `XRayEvaluation[MetadataT]`.
Projection, evaluator, result, and evidence declarations carry the same type parameter.
Session, registry, worker, and checked-result wrappers accept this type parameter at runtime.
Their runtime classes stay unchanged when parameterized.
Numeric channel and portable JSON declarations use separate types.

`EvaluatorMetadata` separates an in-memory payload from its portable declaration.
The numerical crate stores a language-owned payload without calling that language.
Portable serialization stores availability and portable values only.
It never pickles or reconstructs an opaque object.
After portable restoration, `retained_payload_present` can be true while `retained` is unavailable.
The Python binding reports this distinction explicitly.

## Optimization work plans

`OptimizationWorkPlan` records phase iteration limits and the largest scheduled batch.
Phase and total evaluation caps bound its planned row count.
They do not reduce the iteration limits.
The planned rows are an upper bound.
Whole-batch admission can leave part of a cap unused.
Actual completed iterations and model-work counts remain separate result fields.

Schedule counting sums the explicit prefix and multiplies its repeated tail.
It does not expand a long repeated schedule.
Retained evaluation diagnostics remain supported.

## Input and output policies

`XRayResourceLimits` contains the cooperative job deadline only.
The default is 3,600 seconds.
A running evaluator call cannot be interrupted.

`SessionInputLimits` independently bounds untrusted session JSON.
Its default `maximum_bytes` is 200 MiB.
`from_session_json` and `read_session` take this policy as their third native argument.
Python callers pass `input_limits={"maximum_bytes": ...}` when needed.
Workbook readers keep `WorkbookLimits`.
Diagnostic readers take `ArchiveLimits`.
These input-security policies do not limit exports.

Portable session schema 5 stores the primary deficits, activation, channel layout, and batch evidence of model panels.
It stores stored panels as source indices, as described above. Other session schemas are rejected.
Removed resource-limit keys and duplicate raw-deficit fields have no aliases.

CSV output formats one row at a time into its destination buffer.
XRay CSV, session, SVG, and diagnostic exports impose no study output-byte cap.
Allocation and file failures still propagate.
An existing file is never replaced by the native exclusive-file writer.
Bundle export fills an owned staging directory and publishes it through one rename.
A writer failure removes the owned staging directory.
Native GUI pagination keeps complete panels accessible and imposes no per-panel sample cap.

## Qualification status

The alignment implementation was prepared as a source-only batch.
Root owns compilation, tests, package qualification, and performance execution.
Source review alone does not establish target parity.
