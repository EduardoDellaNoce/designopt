# Native Box X-Ray

This crate inspects design requirements with sampled or stored two-variable projections.
The numerical engine accepts Rust closures and core `DesignEvaluator` implementations.
It requires no Python interpreter or Python numerical package.
The optional graphical user interface (GUI) uses egui/eframe.
Box solution space optimization (SSO) grows and trims sampled boxes.
Native exports include comma-separated values (CSV), Scalable Vector Graphics (SVG),
and JavaScript Object Notation (JSON).

Each projection samples its two displayed coordinates across the outer design space.
It samples every other coordinate inside the selected solution box.
This exposes how hidden design choices affect the displayed requirements.
Finite samples provide evidence. They do not certify an entire continuous box.

## Stored observations without a model

`XRaySampleData::new` copies finite design coordinates and aligned direct response matrices.
Performance needs at least one column. Physical measures can have zero columns.
Measures may contain signed infinity, but never NaN. Positive infinity marks a rejected response.
The conversion gives every positive-infinite measure a deficit of positive infinity, also in a quantity without an upper limit.
A rejected row is never good, never physically feasible, and never valid.
Optional unique variable and quantity names bind columns to configuration records.
`XRayDomain::from_samples(configuration, data)` aligns those names and clears the model identity.
`XRayDomain::from_stored_data(data, &StoredDataOptions::default())` builds the whole domain from the data.
The design space is each observed range plus 2 percent of the range at each end.
A constant column gets the half-width `max(|value|, 1) / 2`. Each bound is clipped to the finite float range.
The solution box equals the design space. Quantity limits are infinite, so no requirement applies until the caller sets one.
Missing names become `x1`, `x2`, ... and `q1`, `q2`, .... Quantity colors come from the Okabe-Ito palette `OKABE_ITO`.
`StoredDataOptions` overrides the bounds, limits, colors, and projection pairs.
Reordering records later reorders columns by name. A stored domain cannot bind an evaluator or sampler.
Its source mode cannot change after construction.
Physical columns retain their declared record order. Changing their names or order requires a new domain.

`stored_evaluation` converts the direct measures using the current inclusive limits.
The native conversion uses the same unit-weight, limit-based policy as `MeasuresEvaluator`.
`compute_stored_projections` selects existing rows rather than generating designs.
Each panel keeps rows inside the design space whose hidden coordinates lie inside the solution box.
Panel counts can differ or equal zero. Duplicate observations stay separate and keep their original order.
`Projection::source_indices` identifies each selected source row.
A stored panel holds only these indices (`PanelRows::Stored`). The deficits and labels of every stored row are
computed once, into one `StoredEvaluation` that all panels of the result share, and the designs and raw measures
are read from the shared `XRaySampleData`. So a result keeps one copy of the stored rows, however many panels
show them. The row methods of `Projection` (`len`, `coordinate`, `sample_row`, the deficit and measure rows,
and `row_labels`) read stored and model panels alike. `Projection::arrays` copies the rows of a stored panel
into the arrays that a model panel owns (`PanelArrays`).
The work plan reports `source_mode=stored`, exact `per_pair_counts`, and zero evaluator rows.
Sampler calls, returned sampler rows, and evaluator batches are zero.
The model-sampling cap does not limit existing observations.
Native worker projection jobs need no registered model or sampler in this mode.

`trim_stored_box` starts at the extent of observed valid rows inside the design space.
Valid means good performance and physical feasibility, regardless of an intermediate requirement-space setting.
It uses the existing greedy box trimmer and returns actual retained valid and other row counts.
The options come from `XRayConfig::optimization_options` when they are `Some`.
When they are `None`, the stored-search default is reduced passes with a 200-pass cap.
A workbook `optimization_options` name-value cell can be partial: its unset keys keep these defaults.
When every row in the valid-row extent is valid, the trimmer does not run and the result reports zero passes.
This explicit policy limits work and can select a smaller box than a longer search.
Supplied options control trimming only. Growth and sample schedules do not run.
The result does not certify any unobserved design. It changes no live domain bounds.
The caller can install `candidate_box` separately with `set_solution_box`.
Model `compute_optimization` rejects stored mode and names this distinct operation.

`trim_stored_box_with` and `compute_stored_trim_with` take `StoredTrimCallbacks`: a custom box `measure`, a custom
exclusion `ordering`, and a custom `trimmer`, the strategies that DesignOptPy holds in `BoxSsoOptions.measure`,
`.trimming_orderer`, and `.trimmer`. A missing callback selects the built-in strategy, so `trim_stored_box` and
`compute_stored_trim` are these functions with empty callbacks. The ordering receives the scores of the invalid trim
rows and returns complete local permutations of them (the `BoxOrdering` contract). The trimmer receives the trim
rows, their valid flags, the orders, the initial box, the trim options, and the measure, custom or built-in. Without
an invalid trim row, a custom strategy does not run, and the selected measure is `measure(initial_box, 1)`.
After a custom trimmer, the result is checked in the order of DesignOptPy: the pass count within the pass cap
(`capped trimmer must report passes_completed within the pass cap`), then containment in the initial box
(`stored trimmer candidate must be contained within the valid-row extent`), then a finite nonnegative measure
(`stored trimmer measure must be finite and nonnegative`). A custom measure runs on the calling thread, so a custom
measure with the built-in trimmer and more than one trimming worker fails before any trim work. With a custom measure
or trimmer, `compute_stored_trim_with` checks the job clock only between the stages, not at each trimming pass.
No model or sampler runs.

Portable sessions use schema version 5. They write the observations once, in the session configuration, the
shared deficits and labels once, and the source indices of each panel.
Native stored-session command-line execution requires `--headless`; `--optimize` performs observed-only trimming.
The optional native GUI also opens stored sources. It shows a read-only `Stored rows: N` line, and the class table of each plot counts its rows.
It names the response `Stored response` and the rejected category `Rejected row`.
Update Plot selects and labels the stored rows. The GUI Optimize command runs `trim_stored_box` with the stored defaults, without a model, and installs its box.
A native worker `JobKind::Optimization` job returns `JobResult::StoredTrim`. `XRaySession::commit_stored_trim` installs the box.
`compute_stored_trim` checks the job clock between the trimming stages, so Cancel and the deadline stop a stored trim at its next stage.
A trim that ends after the deadline returns `DeadlineExceeded` and installs no box. One trimmer stage cannot be interrupted.

The workbook reader accepts an optional `Stored Samples` sheet when the evaluator ID is blank.
Its design and performance headers match record names exactly, including case and punctuation.
`physical_feasibility_columns` in `Other Options` names the additional stored columns of physical measures.
Its value is one name, such as `'mass'` or `mass`, or a one-row or one-column cell of names, such as `{'mass','cost'}`.
A blank value, `[]`, and `{}` mean no physical columns. Each name must match a `Stored Samples` header exactly.
Missing measures fail instead of becoming satisfying evidence.
`read_xray_workbook_with_samples` reads a file and uses explicit replacement data. It leaves the Stored Samples sheet unread.
A large or malformed stored sheet cannot block the replacement, and its physical-column option is not parsed.
The file-level preflight still counts every worksheet entry (XLSX) or every sheet (ODS), so the byte and total cell limits apply to the whole file.
`configuration_from_workbook_with_samples` does the same for a workbook that the caller already read.
`has_stored_samples` tells whether a workbook needs a model. The command line uses it, so a stored workbook runs without `--evaluator`.
`read_xray_workbook_choosing_evaluator` passes `has_stored_samples` of the workbook to a caller function that returns the evaluator ID.
The command line and the window use it, so a workbook open reads, bounds, and parses the file once, for its values and its cell fills.

The Rust Python binding exposes `XRaySampleData` and
`XRayDomain.from_samples(sample_data, configuration_json)`.
The JSON supplies explicit names, boxes, direct-measure limits, and physical column records.
`XRaySession(domain).compute_projections()` requires no evaluator for stored mode.
Both the domain and session expose `trim_stored_box` with copied result fields.
The returned `XRayEvaluation` exposes copied deficits and optional direct measures for inspection.

## Run the compiled demo

Use the compiler and environment settings in [PORTING.md](../../PORTING.md).
Run these commands from `designoptrs`:

```powershell
cargo run -p designopt-xray --features gui -- --demo --seed 4
cargo run -p designopt-xray -- --demo --headless --samples 100 --seed 4
cargo run -p designopt-xray -- --demo --headless --sampler latin-hypercube --samples 100 --seed 4
cargo run -p designopt-xray -- --demo --headless --optimize --output xray-study
cargo run -p designopt-xray --features gui -- --demo --render-check --samples 100
cargo run -p designopt-xray -- --demo --headless --optimize --retain-diagnostics --diagnostic-archive optimization.xray.zip
```

The command without `--headless` or `--render-check` opens an interactive native window when the GUI feature is enabled.
The other commands create no window.
`--render-check` computes and tessellates actual egui paint commands without a display.
The demo evaluates squared radius and coordinate sum for three design variables.
The `radius_scale` parameter changes the radius measure.
The registry contains the actual compiled `demo.sphere` evaluator, version `1`.
Use `--list-evaluators` to inspect the compiled registry.

Use `--workbook FILE --evaluator REGISTERED_ID` to read workbook configuration.
Use `--session FILE` to restore a saved native session.
Use `--write-workbook NEW_FILE` to save configuration.
Use `--output NEW_FOLDER` to export a headless result.
Existing export files and folders are not overwritten.
`--max-seconds` sets a cooperative per-calculation time limit.
`--workers N` sets the threads for the model evaluation over projection pairs and for the plot meshes of the window.
The default is one thread. See [Threads for model pairs and plot meshes](#threads-for-model-pairs-and-plot-meshes).

The examples crate provides the shipped crash workbook and its compiled crash evaluator:

```powershell
cargo run -p designopt-examples --bin application_crash_workbook
cargo run -p designopt-examples --features gui --bin application_crash_workbook -- --gui
```

A plain run computes without a native window. It saves the X-Ray bundle into a new run folder and opens its SVG figure index.
With `--gui`, the native window opens instead of the index.
The launcher evaluates all ten declared variable pairs.
Its default workbook requests 1000 samples per pair.
The interactive command opens a native window only when requested.
The X-Ray crate does not depend on the examples crate.

## Use the engine with Rust measures

Rows contain designs. Columns contain variables or quantities in declared order.
All numerical arrays use `ndarray` 0.17 and `f64`.

```rust
use designopt_xray::{
    DesignVariable, QuantityOfInterest, XRayConfig, XRayDomain, XRaySession,
    MeasuresEvaluator, MeasureResponse, JobControl, compute_projections,
};
use ndarray::{Array2, ArrayView2};

fn main() -> designopt_xray::Result<()> {
    let variables = vec![
        DesignVariable::new("x", -1.0, 1.0, -0.3, 0.3)?,
        DesignVariable::new("y", -1.0, 1.0, -0.3, 0.3)?,
    ];
    let quantities = vec![
        QuantityOfInterest::new("squared_radius", f64::NEG_INFINITY, 0.5)?,
    ];
    let config = XRayConfig::new(variables, quantities, "my.compiled.model")?;
    let domain = XRayDomain::new(config)?;
    let mut model = MeasuresEvaluator {
        evaluator: |samples: ArrayView2<'_, f64>, _parameters: &[f64]| {
            let values = Array2::from_shape_fn((samples.nrows(), 1), |(r, _)| {
                samples.row(r).iter().map(|x| x * x).sum()
            });
            Ok(MeasureResponse::performance_only(values))
        },
    };
    let control = JobControl::new(60.0)?;
    let result = compute_projections(&domain, &mut model, 4, &control)?;
    let mut session = XRaySession::new(domain);
    session.commit_projections(result)?;
    assert!(session.projections_current());
    Ok(())
}
```

`MeasuresEvaluator` passes finite constant parameters in configuration order.
It converts raw response measures using inclusive lower and upper quantity limits.
For each active side, it calculates the normalized distance past that limit.
The larger side deficit becomes the quantity deficit.
Nonpositive deficits satisfy the requirement. Positive deficits violate it.
Limit-based normalization stays independent of evaluation batch size.

`DeficitEvaluator { evaluator }` adapts an existing core evaluator without raw measures.
That evaluator owns its measure limits and conversion policy.
Changing X-Ray quantity limits does not change a deficit evaluator's numerical conversion.
Quantity activation still applies in the X-Ray engine.

Implement `XRayEvaluator` directly for custom models that need complete configuration access.
A matching mutable closure also implements that trait.
Return `XRayEvaluation`, with core deficits and optional aligned raw-measure channels.
Optional channels must keep their presence and column schema across every batch and pair.
`NumericChannel` retains Boolean, integer, `f32`, or `f64` dtype with exact row-major bytes.
In-memory metadata preserves complete per-batch payloads, chunk lengths, and batch metadata.
Portable records declare availability and portable inputs. They do not pickle or reconstruct opaque payloads.
Synchronous engine models need neither `Send` nor `Sync`.
Python evaluator/result/session/registry/worker wrappers carry the caller's metadata type parameter.
This typing preserves payload identity; portable serialization still stores declarations and availability only.

## Labels and requirement colors

Performance and physical-feasibility deficits remain separate.
The selected SSO `RequirementSpace` supplies acceptable and useful labels.
The default is `Omega2`: performance controls acceptance; physical feasibility controls usefulness.
Positive infinity in either deficit group marks model rejection.
Negative infinity disables an ordinary requirement.
`performance_active` changes only performance labels, scores, and requirement markers.
Every physical deficit remains mandatory. Positive-infinity rejection remains decisive.
Primary deficit matrices preserve raw normalized margins; duplicate raw-deficit fields were removed.

`MeasuresEvaluator`, stored observations, and the limit relabel convert raw measures to deficits with the limits of
each quantity and the options `performance_deficit_options` and `physical_deficit_options` (`MeasureDeficitOptions`,
the DesignOptPy record). For each active side, the directional deficit is `d = (lower - m) / scale` or
`d = (m - upper) / scale`; a side weight `w` gives `d / w` when `d <= 0` and `w * d` when `d > 0`, and the larger side
is the deficit. `normalization_factor` fixes the scale; a `None` entry (NaN in DesignOptPy) selects the automatic scale:
the first positive finite candidate of the limit span, the absolute upper limit, and the absolute lower limit,
otherwise 1. `weight` applies to both sides, and `weight_lower_limit` and `weight_upper_limit` replace it on their
side. Each vector holds one entry or one entry per quantity of its group; factors and weights must be finite and
positive, and `XRayConfig::validate` names the field of an invalid entry. The defaults (automatic scales, unit
weights) keep the earlier deficits. Every scale comes from the configuration, never from a batch, so a design has the
same deficit for every batch size. The options are numerical inputs: a change makes projections stale, and a relabel
does not cover it. A custom `XRayEvaluator` that returns deficits owns its conversion and ignores both options.

The default marker selects the largest violated active performance deficit.
Ties select the first declared quantity.
`MarkerCriterion::Random` selects a violated quantity with a separate marker stream of the run seed: stream 1 of its
ChaCha8 generator, while stream 0 draws the samples. So the samples do not depend on the marker criterion, and the
markers do not depend on the worker count. Model projections (serial and parallel), stored projections, and relabels
use the same marker stream.
`marker_criterion` `None` computes exactly as `Some(Worst)`, and the window then merges every violated-requirement class
into one class "Bad design" with the shared bad color (`designopt_plotting::style::BAD_COLOR`) and the diamond marker;
the marker-rule sentence of the legend and the class tables is left out. A switch between `None` and `Some(Worst)` keeps
evidence current, and the window shows the new classes without a new computation. The SVG export draws that layer in
the same bad color; as every `BAD_COLOR` layer of the SVG figures, it shows crosses, while the window draws diamonds.
The workbook cannot hold `None`: `configuration_workbook` leaves the `marker_colors_criterion` row out, so the workbook
reads back as `worst`.
GUI and SVG categories use green for valid designs, gray for physical infeasibility, and amber for model rejection.
In the GUI, valid designs are dots, physically infeasible rows are rings, and rejected rows are crosses.
Each violated requirement has its own open marker: cross, plus, triangle, square, or diamond, in this order, and then again. The shape repeats the information of the color, so the plots stay readable without color.
The categories are independent layers, drawn in the order infeasible, violated, rejected, valid, as in Python.
A physically infeasible row that also violates a requirement shows both marks.
A row with a physical response of positive infinity is both infeasible and rejected.
Ordinary violations use the corresponding quantity's configured RGB color.
Good performance uses green.
Display categories do not replace the separately retained requirement-space labels.

## Select projection sampling

`XRayConfig::projection_sampling` records a compiled policy ID, version, and JSON object of numerical options.
The default is `uniform`, version `1`, with empty options.
`latin-hypercube`, version `1`, stratifies each free coordinate into equal-width intervals.
Its `scramble` option defaults to true. False uses each interval midpoint.
Fixed hidden coordinates keep their exact solution value.
These built-in policies do not call a model or predictor.

Use `compute_projections_with_sampler` to supply any native `ProjectionSampler`.
The sampler receives the mixed projection/solution box, count, random generator, declared options, and cooperative control.
A matching mutable callback can return `Array2<f64>` directly.
The engine rejects a wrong row count, wrong width, nonfinite coordinate, or out-of-box coordinate before model evaluation.
The sampler must declare its actual policy and numerical options in `projection_sampling`.
Changing that declaration invalidates earlier numerical evidence.

`ProjectionResult::sampling` and `JobProgress::sampling` count returned sampler calls and sample rows.
`SamplingOutcome::prediction_work` optionally reports actual completed predictor rows and batches inside the policy.
Plain matrix callbacks leave this information unavailable. Built-in policies report known zero predictor work.
The engine never infers predictor work from the number of returned samples.
Custom policies own allocations and work inside their callbacks. Long policies must check the supplied `JobControl`.
The engine also checks cancellation and elapsed time immediately after each sampler return.

For native background work, register custom policies in `EvaluatorRegistry::samplers`.
`ProjectionSamplerRegistry::register` creates independent policy instances from copied numerical options.
`register_with_inputs` also supplies frozen declared collaborator inputs to its factory.
The GUI Settings tab selects these registered policies and edits their JSON options.
The command-line demo accepts `--sampler ID` and `--sampler-options JSON` for its compiled policies.

## Configuration and session freshness

`XRayDomain` owns a validated configuration, identity, and revision.
Edit `domain.config().clone()`, then call `replace_config`.
Every replacement validates before changing the domain.
Only a numerical change increments the revision.
Numerical inputs include variable names and bounds, quantities and activation, constants, pairs, sampling, and solver options. The deadline and the evaluation batch size are work settings and are not numerical inputs.
Display names, descriptions, units, violation colors and text, monitor selection, and grid columns preserve numerical currentness.
Evaluators must treat these display fields as presentation metadata.
`set_solution_box` checks dimension and containment before installing new bounds.
Fixed solution coordinates are valid. Outer design intervals require positive finite width.
Use `XRayConfig::with_pairs` to select a bounded pair subset in a larger domain.

Computations copy their declared configuration and return complete results.
They do not change the live session.
`commit_projections` and `commit_optimization` reject different identities or changed declared inputs.
Failed computations and rejected commits preserve earlier evidence.
Numerical edits leave earlier evidence inspectable as historical data.
Display-only edits preserve accepted projections, optimization evidence, and cached selection without new model work.
Rendering and exports use current display metadata. Producing numerical evidence and its original metadata stay unchanged.
Check `projections_current()` and `optimization_current()` before using retained evidence.

`select_nearest` requires current projections and coordinates inside the displayed intervals.
It divides coordinate differences by the corresponding design-space width.
This avoids favoring a coordinate because its physical unit has larger numerical values.
Selection copies full design values and cached quantities. It never evaluates the model.
Replacing projections clears selection.
`discard_optimization` removes obsolete optimization evidence and preserves the edited box.

Configuration stamps describe declared inputs. They cannot verify hidden model state.
Use an explicit evaluator version and declare all numerical inputs in the configuration.
`ConfigurationStamp::configuration` retains full producing metadata (`XRayConfig::stamp_configuration`).
`numerical_configuration` and the optional collaborator declarations control numerical stamp comparisons.
Both texts are shared, read-only strings (`Arc<str>`). Their serialized form is plain JSON text.
In both texts, stored observations appear as their `ObservationDigest` record, not as values:
the row count, the three column counts, and the SHA-256 digest of the exact bits of every stored value.
The digest comes from `designopt_core::Sha256` (FIPS 180-4), whose test checks it against published test vectors.
Equal digests identify equal observations: an accidental collision has a probability of about `2^-256` per pair of data sets, which is negligible.
The digest is not a signature. Session import computes it again from the imported observations, so a stamp cannot claim other rows than the file holds.
`XRayDomain::new` computes the digest once. Clones of the observations share it, so a stamp, a bound edit, and a commit check of stored data serialize no stored value.
With 50,000 rows of 8 columns, the digest takes about 30 ms once in a release build, and a stamp after a bound edit takes 0.07 ms instead of about 75 ms.
A debug build of the crate computes the digest without optimization, which takes about 0.8 s for the same data.
Sessions and complete configuration files still hold every stored value.
A session with stored observations and retained evidence that was saved before stamps held the digest does not match its stamps.
Its import fails: a projection record is an inconsistent record (`XRayError::InvalidInput`), and optimization evidence is stale (`XRayError::StaleResult`).
A domain serializes both configuration texts at most once per installed configuration, at its first stamp, and later stamps share them.
A clone of a domain, such as the snapshot of a background job, shares these texts too, so the window does not serialize again what the job serialized.
`XRayDomain::stamp_matches` gives the result of `stamp()? == *stamp` without building a stamp.
A stamp of another revision cannot match, so the check then needs no texts. The freshness checks and the commits of `XRaySession`, and the stale checks of the jobs, use it.
Clones of `XRaySampleData` share their observations. A configuration edit therefore copies no stored row, and the
revision check compares numerical texts that hold the kept digest. A bound edit with stored observations therefore copies and
serializes no stored row. When the edit keeps the shared observations, its validation compares only their names and widths:
the installed configuration passed the value scan, and the values cannot change. With 50,000 stored rows, a bound edit takes less than a hundredth of the time of a version that serialized every row.
Do not compare full display JSON to decide numerical freshness.
Native ChaCha8 seeds replay native draws for fixed versions and inputs.
They do not reproduce NumPy random draws.

## Declare evaluator inputs

An optional `InputProvider` observes result-affecting evaluator values without a domain assignment.
Bind it with `domain.set_evaluator_input_provider(Some(provider))`.
It returns an owned `InputSnapshot { version, inputs, complete }`.
`inputs` is a JSON object. `complete` records the author's explicit completeness claim.
Declare coefficients and other numerical settings. Exclude runtime counters, caches, and timing.
Signed zero remains distinct because it can change numerical responses.
The engine captures declarations before computation and checks them during and after work.
Commit and current exports compare them again. A changed offset therefore makes evidence stale without changing the domain revision.

`projections_configuration_status` and `optimization_configuration_status` distinguish missing evidence, known changes, and verification availability.
Matching undeclared closures can remain current, but `provenance_verifiable` stays false.
Incomplete declarations also remain unverifiable. A declaration does not inspect or certify hidden executable state.
Custom samplers can bind a separate observer with `set_sampler_input_provider`.
Overall verification requires complete observable declarations for the evaluator and any custom sampler.

Use `EvaluatorRegistry::register_with_inputs` for independent model snapshots.
The live observer reports current source values. Its factory receives the copied `InputSnapshot` and must build from those values.
Call `registry.bind_domain(&mut domain)` before computing.
`domain.snapshot()` freezes declared values while preserving identity and numerical revision.
`registry.create_for_domain(&snapshot)` constructs the model from that frozen declaration.
A later source edit cannot change that independently constructed response.
Ordinary `Clone` copies domain configuration and preserves live observer references.
Background jobs freeze collaborators with input-aware factories. Shared collaborators keep live observers to detect numerical mutations.

## Background work and cancellation

`EvaluatorRegistry` maps explicit ID/version pairs to compiled Rust factories.
Register a factory that creates an independent model instance for each job.
Factories require `Send + Sync`; their produced worker models require `Send`.
No module-name string, workbook, or session file loads executable model source.
To use another model in a desktop launcher, compile and register it in that launcher.
Pass the registry and session to `gui::run_native`.

`XRayWorker` owns at most one job.
Each job computes against a copied domain and returns a complete result.
The GUI disables input-changing controls during model work.
External edits still make a late result stale, so its commit fails.
Progress counts completed model rows, projection pairs, and SSO iterations.
Sampling progress reports sampler calls and separately available predictor work.
It does not infer progress inside model code or trimming passes.

Use `XRayWorker::poll_completion()` to collect final work without a live-progress polling race.
It returns `Option<JobCompletion>`. `None` means idle or unfinished.
`JobCompletion::result` contains the original `Result<JobResult>`.
Its separate `progress: Result<JobProgress>` preserves completed work even when the calculation fails or is cancelled.
The worker captures elapsed time before returning. Delayed polling does not increase that final elapsed time.
Collection joins the finished worker before releasing ownership.
A progress-lock failure remains a separate error. An uncaught shutdown panic makes final progress unavailable.
Progress errors do not fabricate zero counts or replace the job result.
Uncaught shutdown panics preserve the existing worker-error result.
`poll()` keeps its existing result-only behavior and consumes the same completion.
After either collection method, `progress()` returns `None` because the worker is idle.

Cancellation and time limits are cooperative.
Projection checks occur between batches and pairs, including after each model call.
Sampler and declared-input observer returns also pass elapsed-time checks before any subsequent model call.
SSO checks occur through its evaluator adapter and iteration callback.
Stored trim checks occur between its stages and after the trimmer. No check occurs inside a trimming pass.
No check can interrupt model code already running.
A model call that never returns can keep a worker active indefinitely.
Closing the application requests cancellation and detaches the worker without waiting.
The operating system ends remaining process threads when the application exits.
No partial, cancelled, or over-deadline candidate is committed.

`JobControl::with_progress_observer` attaches a caller function that receives a copy of the progress counts after each change of them.
It runs on the calculation thread, before the next check. So an observer that cancels the control stops the calculation at that check.

## Threads for model pairs and plot meshes

Both thread options are off by default. One thread runs the serial loops, and every output stays as before.

`compute_projections_in_parallel` evaluates the drawn pairs of a model projection on several threads.
It takes the model instance of the first thread, a factory for one more instance per further thread, and a `WorkerCount`.
It draws with the built-in sampler, as `compute_projections` does.
With one worker, it is `compute_projections`. With more workers, it runs three phases:

1. The calling thread draws the samples of every drawn pair, in pair order, from stream 0 of the seed.
2. Worker threads evaluate the pairs. Each pair is one work item with its own model instance.
   Each worker checks cancellation, the deadline, and the declared inputs before every batch.
   After a pair fails, every pair with a higher index stops before it borrows a model instance and before its next batch.
   Every pair with a lower index runs to its end.
3. The calling thread replays the pairs in pair order: it joins the batches, labels the pairs with the marker stream,
   and reports the progress.
   Between two changes of the progress counts, it checks cancellation and the deadline wherever the serial loop checks them.

After its samples exist, a pair depends on no other pair. So, with independent model instances, the samples, labels,
markers, records, and progress counts equal those of one thread, also at the first error.
Work of later pairs that ran before an error is not counted.
The Random marker criterion draws from stream 1 of the seed and never advances the sample stream.
Both streams keep their serial order, so the result is the same for both marker criteria and every worker count.
The model instances must not share hidden state, depend on earlier calls, or cancel the job control.
The progress counts advance only in phase 3, so a progress bar stays still while the workers evaluate.
The gain is largest for a model that dominates the run: the time falls by up to the number of threads or drawn pairs.
A cheap model gains little.

A cancellation or a deadline that phase 3 sees stops it at the same pair and batch as one thread, with the same error and progress counts.
A caller sees only the progress that phase 3 reports. For example, a progress observer that cancels after the first completed pair
stops both runs before the second pair, with the counts of that one pair.
A stop during phases 1 or 2, before any progress is reported, stops phase 3 at its first check, as one thread stops before its first pair.
The work that the workers did for pairs after the stop is not counted.

Two cases keep the serial loop for every thread count:

- A live evaluator or sampler input observer. It is caller code that runs before every batch.
  On worker threads it would run at the same time as other calls and out of pair order.
- A custom sampler. It receives the job control, so it can cancel the run or use up the deadline.
  Phase 1 draws all samples before the first model call, so that stop would come before the evaluation of the earlier pairs.
  The serial loop evaluates those pairs first. A custom sampler therefore runs only through `compute_projections_with_sampler`.

`XRayWorker::set_workers` selects this function for later model projection jobs with a built-in sampler; the registry factory makes the extra instances.
A job with a custom sampler, and optimization, relabel, reusing, and stored-data jobs, stay serial.
The Python binding keeps one thread, because its models are Python callables.

`XRayApp::set_mesh_workers` builds the changed sample meshes of one frame on several threads.
A frame rebuilds the meshes after a change of the evidence, the plot size, the colors, the hidden classes,
the marker style, or the emphasized class. A resize drag therefore rebuilds every mesh in each frame.
Each mesh is a pure function of its inputs and has its own tessellator, so the drawn frame is the same for every thread count.
A frame that rebuilds fewer than 4,000 samples stays on the window thread.
`XRayApp::set_model_workers` forwards to `XRayWorker::set_workers`, and `gui::run_native` takes one count for both.

`relabel_projections` computes the labels of retained model projections again without a model call.
`relabel_scope` tells whether the edits since the retained result admit it.
Activation, requirement-space, marker-criterion, and optimization-option edits need no declaration.
Limit edits need `RelabelScope::LabelsAndLimits`. It converts the retained raw measures again.
`EvaluatorRegistry::declare_limit_independent_measures` marks a compiled model whose raw measures
do not depend on the limits. The demo and crash models declare it.
`XRayWorker::start_relabel` runs a relabel as a job of kind `JobKind::Relabel`.
The result keeps the samples, seed, and evaluation counts of its model run, and `relabel` names that run.
In the window, Update Plot relabels only when the option in the Quantities of Interest tab is on.
The option is off by default. A bound, pair, or parameter edit always draws new samples, except for the reuse below.

`compute_projections_reusing` handles an edit of box bounds only. A pair samples its two shown variables over the
design space and every other variable over the solution box. So a pair that shows every edited variable has the same
sampling box as before, and its retained projection is a valid draw for the current inputs. The function copies these
pairs from the retained result and draws and evaluates only the other pairs. `reusable_pairs` tells which pairs it
copies, or why the edits admit no copy. The model receives the whole configuration, so it could read the box bounds.
A call of this function is the declaration that the model responses do not depend on them; nothing checks it.
`ProjectionResult::reused` names the copied pairs and, for each, the seed and the numerical configuration of the run
that drew it. The sampler calls, the evaluator batches, and the evaluation count describe only the evaluated pairs.
A copied pair draws nothing from the seeded stream, so the evaluated pairs take other values than in a full update,
and a seeded result differs from a full recomputation. A stateful custom sampler gets one call per evaluated pair.
Relabeled results are not reused, and results with copied pairs are not relabeled.
`XRayWorker::start_reusing` runs such a job serially. In the window, Update Plot keeps the projections whose sampling
box did not change only when the option in the Design Variables tab is on. The option is off by default.

## Native controls

The left side holds the tabs. The right side shows the projections. The lower row holds the commands and shows the outcome of the last operation.
The left side is resizable. All tabs share one width, about one third of the window at the start, so a tab change never moves the plots. A drag on the panel edge resizes it for every tab.
A panel too narrow for 13-point tab names shows the tabs in two columns.
Content that is wider than the side scrolls inside it, so a tab never widens the side.
**Hide inputs** (`I`) hides the left side, so the plots can use the whole width. **Show inputs** shows it again.
Square plots in a wide panel would otherwise keep their column count and leave wide margins, so Hide inputs also turns on **Auto columns** while you have made no column choice in the session. A click on Auto columns or a change of **Max per row** is such a choice, and Hide inputs then keeps it. Show inputs turns the automatic Auto columns off again, and the hint line says so while it applies.

| Tab | Content |
| --- | --- |
| Design Variables | **Undo** and **Redo**, then one panel per variable: four fields and a range slider. One header row names the field columns: design-space lower, box lower, box upper, and design-space upper. The box fields are wider and hold blue text, the color of the box in the plots; `draggable_lines_color` replaces the blue. For a model source, a checkbox above the panels makes Update Plot keep the projections whose sampling box did not change after a box-bound edit (off by default). |
| System Parameters | The model summary, then one row per constant parameter. Stored data has no parameters, so this tab is disabled there. |
| Quantities of Interest | One panel per performance quantity: its violation text, active status, limits, and violation color. One header row names the columns. Physical feasibility quantities follow; they always apply. |
| Values from Plot | The classification of the selected sample, **Copy sample**, its full design, each response with its configured limits and requirement state, its response, and its physical feasibility. A response without a raw measure shows its dimensionless deficit, labelled `(deficit)` and without a unit. The decimal points of each column line up. A click on a value copies its exact text, and `Copied` shows beside it. **Classes in this projection** counts the samples that the plot of the selected projection shows as each legend class, with the share of all samples and a bar in the class color. A row under the pointer emphasizes its class in the plots, as a legend row does. |
| Post-processing | The optimization result first: its stopping reason with a visible explanation of what the reason implies, its work counts, the box before the optimization beside the box that it found, **Discard optimization result**, and the diagnostic archive. The box table rounds to four significant digits; a click on an interval copies its exact bounds. Then the results folder with **Save figures and data**, the configuration file to open, and a separate new workbook file for **Save inputs as workbook**. |
| Settings | The run options of the native application: model, sampler, batch size, time limit, monitor, projection pairs, and optimization work. The projection pairs form a check matrix of the variables, with **All pairs** and **None**. **Plot order and axes** moves a pair in the plot order and swaps its axes. **Apply** validates the settings together, and **Apply and update plot** also starts an update. A marker shows unapplied changes, and **Revert** discards them. These controls stay above the scrolled settings. |

The tabs form a fixed grid of equal buttons. Every tab keeps its position, so all tab names stay visible at every panel width and in every mode.
A long tab shows **Go to** links when its content is taller than the panel. A link opens its section and scrolls it into view.
Each path field has a **Browse…** button. It opens a file browser inside the window, which lists one folder at a time.
The browser has breadcrumb buttons, a folder field, and named places. It lists folders first, in natural order, so `run-9` comes before `run-10`. Typed letters select a matching entry, Up and Down select an entry, Enter opens or chooses it, Backspace opens the parent folder, and Escape closes the browser.
A long folder path shows its start and its end around an ellipsis while the folder field has no focus. The focused field holds the whole path.
A save never overwrites a file: an existing name makes the save fail, and the status field says so.

A field with a long exact value also states its four-digit form on hover.
While a job runs, the tab fields, sliders, and check boxes are locked. They keep their values readable, have a gray fill, and say on hover why they are locked.
A note with a lock icon at the top of the tab says how to stop the job.

The lower row holds these controls:

- **Update Plot** evaluates the current inputs. It has the accent color when no samples are shown or when the inputs changed.
- **Optimize** runs native box SSO, or the trim of stored rows for a stored source, and then updates the projections of its new box.
- **Cancel** requests that a running job stops. It has the accent color while a job runs.
- The status field shows the outcome of the last operation. The application opens no outcome dialogs.
  A caption beside the message names its kind: `Last operation`, `Running`, `Warning`, `Invalid input`, or `Error`.
  The status text of an error starts with `Error:`, and the text of a warning starts with `Warning:`. A rejected input also carries `Invalid Input:`.
  The field shows these prefixes as the caption, in red for an error and in dark orange for a warning.
  An outcome with details has two parts: the outcome line, and smaller gray details below it.
  For an optimization, the outcome line states the stopping reason and what it implies, for example `Convergence was not established.` in the warning color, and the caption and stripe of the field turn amber with the caption `Not converged`. The caption is underlined as a link; a click on it opens the optimization result in Post-processing. The Post-processing result then also carries a `Not converged` mark.
  While a job runs, the field shows its progress: evaluated model rows with their percentage and completed projections for a plot update, with an estimate of the remaining time, and the completed iterations out of the most iterations for an optimization.
  **History** lists the earlier status messages with their age, and its label counts them.
- A short notice states whether the shown samples match the current inputs. Stored data says `Rows match the current inputs`.
  Its hover text holds the complete notice. A click on the notice or on **Details**, or Enter while it has the focus, keeps that explanation open until **Close**.
  The window compares the inputs at most ten times per second while they change. The edited-field marks, the class-table note,
  the Values from Plot hint, the optimization state in Post-processing, and the enablement of **Save figures and data** use the
  last comparison. Selection, Save, and commits compare again themselves. A window edit takes effect at the next frame.
  A declared collaborator input can change without an event. With such a live input observer, the idle window compares every
  0.5 s, so these marks follow such a change at most 0.5 s later. Without one, the idle window draws no periodic frame.
- **Samples per projection** sets the samples of each projection. While a job runs, its label says that it holds the requested count. A stored source shows `Stored rows: N` instead.

Above the projections, a header names the source of the shown samples. It holds the display controls.
They change only the display, so they also apply while a job runs, and every sample stays drawn and counted:

- **Fit all** and **Larger plots** (`L`) choose the plot size. Fit all fits every plot in the panel.
  Larger plots fill the panel width and the grid scrolls by rows. The column controls differ between the two:
- With Fit all, **Max per row** sets the maximum column count, and the window chooses the count up to it that gives the
  largest plots. When it shows fewer columns, `(N shown)` follows the field. Max per row is the workbook option
  `maximum_number_of_plots_per_row`.
- With Fit all, **Auto columns** chooses the column count that gives the largest plots and ignores the maximum. Its hover text states the arrangement that it gives in the current panel. The header then shows the chosen count in place of the field. A second click restores the maximum.
- With Larger plots, **Plots per row** sets the exact column count, so fewer plots per row give larger plots. Its
  **Auto columns** chooses the count at which two whole rows fill the visible height, and the field shows that count.
  A plot keeps at least 220 points of width while the panel is that wide, so a narrow panel holds fewer plots per row; `(N fit)` then follows the
  field. This count belongs to the window session and does not change Max per row.
- **Dense markers** draws smaller and lighter markers, so dense regions show their mixture.
- **Display** sets the plot text size, the marker size and opacity, and the white outline of good dots.
  The outline is automatic by default: it is on for at most 5000 samples per projection, because it adds drawing work for every dot.

Below the header, one line shows a hint for the plot gestures of the current tab.
It names the sample classes that the plots hide, and the class that the legend emphasizes.
When the height limits the plots and a wide margin stays free, the line names **Auto columns** and **Larger plots**, and a gray dashed line marks those two buttons. Solid blue stays the mark of a selection or the keyboard focus. The suggestion ends for the session once you use either control.
While a job runs, or while the samples describe earlier inputs, that line holds a banner instead. The banner of a plot update names its requested samples per projection. **Update Plot** stays in the command row below the plots.
The line keeps its height in every state, so the plots do not move when a banner or a button in the line appears.

The projections use a grid of square tiles with a separate legend, so the legend covers no sample.
With Fit all, the grid uses the column count that gives the largest tiles, up to `maximum_number_of_plots_per_row`.
Auto columns lifts that maximum.
With Larger plots, the grid uses the chosen plots per row, or the automatic count, and ignores that maximum.
A grid that does not fit the panel scrolls, and it draws every sample without subsampling.
Each plot keeps its markers as one cached triangle mesh, and egui copies every vertex of the shown meshes in each frame.
A dot, the white disk of an opaque outlined dot, and the white disk of an emphasized marker are therefore drawn as
egui draws a small filled circle: one square that shows a prerasterized disc of the font atlas, with 4 vertices.
A feathered polygon needs 16 or 32 vertices. The window asks egui to tessellate one circle of each radius and keeps
that square, so the plots match egui's own small circles. Only the edge pixels differ from the polygon.
A circle larger than the atlas discs (about 6.7 pixels radius), a translucent outlined dot, and every other marker keep their polygons.
With 27,000 shown outlined good dots, a frame needs about 6 times fewer vertices and draws about 2.5 times faster.
In the normal view, a tile keeps at least 220 points of width while the panel is that wide, so narrow windows reduce
the column count. The matrix view keeps its fixed column count, so its tiles can be narrower.

Settings, **Projection pairs**, chooses the view:

- **Normal** plots the checked pairs in the plot order of the list.
- **Matrix** plots every ordered pair, one row per design variable. Row `i` holds variable `i` on the vertical axis of every plot, against each other variable on the horizontal axis, in variable order. With `n` variables the view has `n` rows of `n - 1` plots. The column count is fixed, so the header shows `Matrix view: n - 1 per row` in place of Auto columns and Max per row. The checked pairs stay for a return to the normal view.

`projection_view` in the configuration, or `initial_view` (`normal` or `matrix`) in `Other Options`, selects the view at the start. The default is `normal`.

**Reuse samples of equivalent pairs** shares one sample set between two pairs of the same two variables in the swapped axis order, so one plot is the transpose of the other. A pair list cannot repeat a pair in the same order. Both pairs sample their hidden coordinates in the same box and both displayed coordinates in the design space, so one sample set is a valid draw for both. The later pair copies the samples and the evaluations of the first and swaps its axes, so it costs no model evaluation: the matrix view of `n` variables evaluates `n (n - 1) / 2` pairs instead of `n (n - 1)`. The random draws of the later pairs then differ from a run without reuse. `reuse_samples_of_equivalent_pairs`, or `reuse_transposed_pair_samples` in `Other Options`, sets it; the default is on. Stored observations evaluate nothing, so it does not apply to them.
The legend uses the free cells of the last grid row. Fit all compares three legend places and takes the one that gives the largest plots while every plot stays in view: a grid cell, a column beside the grid, or a band below the grid, whose class rows, keys, and explanation stand side by side, with the explanation in two columns and **Hide** beside the title. The band suits a wide panel with free height, for example with hidden inputs.
Larger plots keep the legend in a fixed column beside the scrolled grid. Below the legend, **All projections** lists every projection with its count; a click scrolls that projection into view, and gray rows mark the projections in view.
A tile has no title: its axis labels name its two variables. Its class table holds the counts.
Larger tiles draw markers up to a quarter larger, and small tiles draw them slightly smaller.

The bar icon left of the enlarge icon opens a pinned table of the plotted classes of that projection with counts, shares, and bars; its rows emphasize their classes like legend rows.
The table stands beside its tile inside the plot panel, so the plot stays visible. It closes when its tile leaves the view, for example when another projection is enlarged; a frame marks that tile, and the table states when the shown samples come from earlier inputs. **Close**, `Escape`, or a click elsewhere closes it. A table opened from the keyboard gives the focus to its first class row, and closing it returns the focus to its button.
A hovered tile names the action of its icons left of them.
The corner icon of a tile enlarges that projection. An enlarged projection has larger markers and labels and light grid lines.
**Previous** and **Next**, or the left and right arrow keys, step through the projections. The same icon or **Show all projections** returns to the grid.
Below its legend, the enlarged view lists **All projections** with their counts; a click on a row enlarges that projection.

The legend lists only the classes that some projection shows, each with a check box and the marker shape of the class.
Good or valid designs are filled dots, physically infeasible designs are rings, and rejected evaluations are crosses in their own color.
Each violated requirement has its own color and one of five open shapes: cross, plus, triangle, square, and diamond. An open shape leaves a dot under it visible.
A bad sample with several violated performance requirements shows one performance marker: by default the requirement with the largest normalized deficit, or a random one when `marker_criterion` is `Random`. With `marker_criterion` `None`, every bad sample shows one common class, "Bad design", a diamond in the shared bad color.
A physically infeasible sample shows its ring and, when it also violates a performance requirement or is rejected, that marker too. Such a sample counts in two classes, so class shares can add up to more than 100 %; the class tables then say so. Each deficit is divided by the scale of its requirement, so quantities with different units compare.
The legend then shows the box lines, the selection marks, and an explanation in labelled lines: axes, other variables, counts, markers, evidence, and classes.
When the explanation does not fit, the legend keeps a short form: which samples a plot shows, the evidence caution, the marker rule, and the class gestures. **How to read these plots** opens the full explanation.
**Hide**, beside the legend title, collapses the legend, and **Show legend** on the hint line shows it again.

- A click on a class in the legend hides or shows its markers. The counts and the labels do not change.
- A class row under the pointer or with the keyboard focus emphasizes that class.
  A white veil fades the other samples in every plot, the box tint stays, and the emphasized class is drawn again above the veil.
  The emphasized markers sit on white disks, so a rare class stays easy to find. Nothing is removed, and the class tables keep their counts.
- `Ctrl+click` on a class row keeps its emphasis after the pointer leaves the legend. **Clear emphasis** on the hint line ends it, and so does hiding that class.

Each projection holds two kinds of box lines:

- A black casing and thin black dashed extensions show the box of the shown samples.
- The current box has solid blue edges, thin blue dashed extensions, and a light blue tint under the samples. You can drag its lines. A hollow handle marks the middle of each edge that is long enough to hold one.

The two kinds separate when you move a bound. This shows that the samples do not describe the current box.
Where the two boxes coincide, the black casing shows on both sides of the blue edge.

### Display options in the window

`XRayConfig::display` holds the portable keys of the workbook style rows (see "Native exports and workbooks").
Each unset key keeps the native style above, so a workbook without style rows keeps the native look.
A set key replaces the native value of its element. The keys use the Matplotlib units: a point is 1/72 inch, and a
GUI point of the window is 1/96 inch at 100 % scale, so every size key is multiplied by 4/3. The Display menu marker
scale, marker opacity, and text scale still multiply the result. The options change no sample, label, count, or
result, so the shown samples stay current.

| Option | Element of the window | Rule |
| --- | --- | --- |
| `plot_options_valid` | good or valid dots | Each set key replaces the native value: shape (`marker`), extent `sqrt(s) * 4/3` (`s`), fill (`facecolors`), edge color (`edgecolors`), edge width `linewidths * 4/3`, and opacity (`alpha`). |
| `plot_options_physically_infeasible` | physically infeasible rings | As above. The native ring is an unfilled circle. |
| `plot_options_bad` | every violated-requirement class and the rejected class | `marker` replaces the per-requirement shapes and the rejected cross; `facecolors` replaces the requirement colors as fill. `edgecolors`, `s`, `linewidths`, and `alpha` as above. |
| `plot_options_intervals` | the thin black dashed extensions of the box of the shown samples | `color`, width `linewidth * 4/3`, `linestyle` (`none` hides them), and `alpha`. |
| `plot_options_box` | the black casing of that box | the same keys. |
| `draggable_lines_color` | the current box: lines, edges, handles, box fields, and slider ranges | replaces the native blue in these elements only. The blue accent of buttons, status text, and selection marks stays. |
| `draggable_line_options` | the current box lines and edges | width `linewidth * 4/3` replaces the base widths (a line under the pointer or in a drag keeps its native extra width); `linestyle` sets the extensions; `color` replaces `draggable_lines_color` in the plots; `alpha`. |
| `patch_relative_width` | grab tolerance of a bound line | `w` gives the tolerance `max(w * (upper - lower), 6 GUI points)`, with the design-space length of the line's variable converted to GUI points on the plot axis. The minimum keeps a thin line usable on small plots, as the pixel minimum of DesignOptPy does. Without it, the native 6 GUI points. |
| `patch_alpha`, `patch_options` | selection patches | When either is set, a band surrounds each bound line: fill `facecolor` (default the color of the current box lines) at opacity `patch_alpha` (default 0.01, the DesignOptPy default), and edge `edgecolor` with width `linewidth * 4/3` (default no edge). Its half-width is `w * (upper - lower)` without the minimum, as in DesignOptPy, or 6 GUI points without `patch_relative_width`, so the band shows the grab area. Without either option, no band is drawn. |
| `axis_labels_options` | axis labels | `fontsize * 4/3` (times the text scale) and `color` replace the native label size and color. The styled projection export draws `fontsize * 100/72` pixels without the text scale. |
| `legend_options` | legend class rows | `fontsize * 4/3` (times the text scale) replaces the native size. The styled projection export draws `fontsize * 100/72` pixels without the text scale. |

Shapes: `o` circle, `s` square, `^` upward triangle, `v` downward triangle, `D` diamond, `X` filled diagonal cross,
`P` filled upright cross (two filled bars), and the thin strokes `x` and `+`. A thin stroke has the color `edgecolors`,
else `facecolors`, else the class color. A shape keeps the native fill and edge of its class unless `facecolors` or
`edgecolors` replace them, so a violated class with `marker` `D` draws an open diamond in the requirement color.
The legend and the class tables draw each class with the look of the plots. A dot with a style key is a polygon, not
the prerasterized disc of a native dot, and the white outline of the Display menu applies only to native dots.
The bundle and `export_svg` keep their fixed SVG style. `projection_style(config)` carries the keys that the SVG
projection figure can draw into the styled export, and it rejects the other set keys (see "Native exports and
workbooks").

Editing rules:

- A field applies its value on Enter, on Tab, or when you click elsewhere. Escape discards the text.
- Fields show the shortest decimal text that converts back to exactly the same number, so a field never rounds a value.
  Each column of fields uses one font size, the largest that shows every digit of the column.
- A box bound outside its allowed interval moves to the nearest end of that interval. The status reports `Input adjusted` as a warning.
- A design-space bound that excludes part of the box also moves the box bound.
- Rejected text returns to the accepted value. The status reports `Invalid Input` as an error, names the field, and states the value that stays.
  A red frame marks the field, and a one-line note in the title row of its panel states the reason. The hover text of the note and the status field hold the whole message.
  The mark stays until the field takes the focus or another status replaces the error.
- Each slider track spans the design space of its variable, so moving one handle does not move the other handle.
  The slider ticks are those of the plot axes.
- A press on a box line or a slider handle grabs it. The line or handle follows the pointer from the first move, also a
  move of one point. Every plot, slider, and field shows the new bound in the frame of the move.
  A box line keeps its distance to the pointer from the press, so a press without a move does not change the bound.
  A release ends the drag. When the plots move during a drag, for example when `I` hides the inputs or the window size
  changes, the line returns under the pointer in the next frame and the drag goes on.
- Field edits, moved sliders, dragged lines, and requirement toggles do not evaluate the model. They leave the retained samples historical until **Update Plot**.
- A violation color, the display controls, and the plots per row change the display only, so current samples stay current.
- **Undo** (`Ctrl+Z`) restores the bounds before the last bound edit or optimization. One slider or line drag is one step. **Redo** (`Ctrl+Y` or `Ctrl+Shift+Z`) applies the step again. Undo evaluates no model, so the samples become historical until **Update Plot**.

Open **Values from Plot**, then click a projection to inspect the nearest sample.
On the other tabs, `Ctrl+click` selects a sample and opens **Values from Plot**. A plain press can only start a line drag, so one gesture has one meaning.
A black ring with a white halo and ticks on both axes mark the selected sample in its projection. A frame and a `Selected` badge mark that projection. A hollow diamond marks the position of the same design in the other projections; those projections did not evaluate it.
Selection requires samples that describe the current inputs. After an input edit, a click shows a warning in the status field until **Update Plot** replaces the samples.
The pointer shape shows when a press would grab a line, and the line under the pointer becomes thicker.

Keyboard shortcuts are `U` for update, `O` for optimization, `S` for export, `I` for the input tabs, and `L` for the plot size, without modifier keys.
`Escape` requests cancellation while a job runs. Without a job, it closes an open class table or a pinned explanation. The buttons show their keys.
A text field that has the focus receives letter keys first, so typing never starts a command.

Hovering and dragging stay fast with many samples, because the window converts the sample markers to triangles once.
It repeats this only when the evidence, the plot size, a color, the markers, or the hidden classes change.
The emphasized class has its own kept triangles, so the first frame of an emphasis builds them and later frames reuse them.
A tab change that changes the panel width moves the kept triangles of every plot once, so that one frame takes longer. Later frames reuse the moved triangles.

`monitor` is a one-based native monitor ordinal.
The interactive launcher orders monitors by primary status, desktop position, and native identifier.
It uses the final available monitor when the requested ordinal exceeds the monitor count.
The launcher requests window placement inside that monitor, then requests maximization.
The desktop manager can override these requests.
Enumeration failures remain visible and leave the window at its operating-system position.
Headless calculations and rendering never enumerate displays or request window placement.

## Native exports and workbooks

`export_csv` writes full sample designs, all labels, scores, raw normalized primary deficits, and available raw measures.

`XRaySession::results_workbook()` encodes the current projections as the XLSX results workbook of DesignOptPy
`XRaySession.export_results_workbook`, and `export_results_workbook(path)` writes it to a new file; an existing file
returns `Io` and stays unchanged. Sheet `Results` holds one row per projection row with the columns `projection`,
`x_variable`, `y_variable`, one column per design variable, `measure_<q>` when raw performance measures are retained,
`deficit_<q>`, `classification` (`Rejected`, `PhysicallyInfeasible`, `Bad`, or `Valid`), `is_good_performance`,
`is_physically_feasible`, `is_valid`, and `model_rejected`. Rows continue on `Results 2`, `Results 3`, and so on
after 1,048,575 data rows, each with the header row. The last sheet, `Columns`, gives each column its `kind`,
`source` name, zero-based `index`, and `unit`. A nonfinite number is the text `inf`, `-inf`, or `nan`, because an
XLSX numeric cell cannot hold it. Names and units are text cells after the apostrophe rule of `export_csv`. A table
wider than 16,384 columns, a name with a control character, and a name cell longer than 32,767 characters fail
before any file is written, with the messages of DesignOptPy. The cell table and the archive stay in memory, about
twice the table; DesignOptPy streams its rows. The window and `export_bundle` write `results.csv` and do not write
this workbook.
`export_svg` writes one projection with category colors and a solution rectangle.
`XRaySession::projection_svg_with_style(index, style, options)` draws one projection with a
`designopt_plotting::ProjectionStyle`: physically infeasible rings, one marker layer per violated performance
quantity, model-rejected plus signs, valid dots, interval guides, and the solution box, as the DesignOptPy X-Ray app
draws them. `projection_style(config)` gives the style of the configuration: the `violation_color` and
`violation_text` of each performance quantity in configuration order. With `marker_criterion` `None`, it gives one
class "Bad design" in `designopt_plotting::style::BAD_COLOR`, and `projection_svg_with_style` draws every violated row
in that class, as the DesignOptPy X-Ray app merges the classes. The display options of `XRayConfig::display` then
replace the layer defaults, key by key. Sizes use the Matplotlib point (1/72 inch), as in the window, and every size
of the style is in points. The figure draws 100 pixels per inch, so a width of `w` points draws `w * 100/72` pixels.
The default guides are 1.2 points wide and the default box 1.8 points on a 3.6-point white under-stroke, as in
DesignOptPy.

- `plot_options_valid`, `plot_options_bad`, and `plot_options_physically_infeasible` style the valid, the
  requirement and model-rejected, and the physically infeasible layers: `marker` sets the shape; `s` sets the marker
  area in square points, which then does not shrink with the row count; `linewidths` sets the outline width in
  points, which is also the stroke width of a `+` or `x`; `alpha` sets the opacity of the marks.
- `facecolors` with a color draws a filled mark of that color; `edgecolors` can then be `none` (no outline, also
  with `linewidths`) or the same color. `facecolors` `none` draws an open mark, in the color of `edgecolors` when
  that key has one; with `edgecolors` `none` too, the class draws no visible mark. An open mark or a `+` or `x`
  mark with `linewidths` zero draws nothing, in the plot and in the legend key, as in Matplotlib.
- A `+` or `x` has no face area, so Matplotlib draws it in its face color and ignores `edgecolors`. `facecolors`
  `none` therefore draws no `+` or `x`, also with an `edgecolors` color; `facecolors` with a color draws them in that
  color with `linewidths`, also with `edgecolors` `none`. Without `facecolors`, they take the class color. The legend
  text and the counts of a hidden class stay.
- `plot_options_intervals` and `plot_options_box` style the interval guides and the solution box: `color`,
  `linewidth` in points, `linestyle` (solid, or the Matplotlib dash patterns of `--`, `-.`, and `:`), and `alpha`. A
  `linestyle` of `none` or a zero `linewidth` hides those lines.
- `axis_labels_options` sets the size (`fontsize`, points) and the `color` of the two axis labels, and
  `legend_options` sets the size (`fontsize`, points) of the legend entries; a legend row is 1.5 times the entry
  size high. The export applies no Display text scale of the window. Unset, the axis labels keep 15 pixels and the
  legend entries 14 pixels.

The default display options keep the style of the classes alone. A set key that the figure cannot draw is an
`InvalidInput` error that names the key, so the styled export never differs from the requested style without a
signal. These keys are an `edgecolors` without `facecolors` and an `edgecolors` color that differs from the
`facecolors` color (the figure draws each mark in one color), and the keys of the current box
(`draggable_lines_color`, `draggable_line_options`) and of the selection patches (`patch_relative_width`,
`patch_alpha`, `patch_options`), which the export does not draw. Reset such a key to its default to draw a styled
projection of the configuration.
The default export of `projection_svg`, `export_svg`, and the bundle keeps its output.
`export_session` writes versioned JSON configuration and current evidence.
The current portable session schema is version `5`. Other schemas are rejected.
A stored session writes its observations once, in the session configuration; the projection record omits them
from its own configuration and holds the deficits and labels of every stored row once, as `stored_evaluation`.
It separates producing numerical declarations from current display metadata and includes explicit freshness status.
Restoration retains input declarations as data and does not attach a live observer or evaluator.
It therefore remains unverifiable until the corresponding live declaration is bound.
A different caller-selected deadline changes no number, so restored evidence stays current. The reader does not rewrite its producing inputs.
Signed infinite numerical signals use `"+Infinity"` and `"-Infinity"` strings in JSON.
JSON never silently changes these signals into null.
Portable optimization evidence includes actual counts, termination, options, timing, and optional iteration metrics.
Detailed optional native SSO arrays remain in `OptimizationResult::diagnostics` during the live session.
The portable JSON omits these detailed arrays.
Use `diagnostic_archive`, `diagnostic_archive_bytes`, or `export_diagnostics` to retain those actual native arrays separately.
The native archive stores exact floating-point bit patterns through `designopt-io`.
It preserves initial and candidate geometry, requested samples, deficits, labels, box snapshots, and trimming evidence.
Typed metadata preserves producing inputs, accepted inputs, current inputs, options, counts, timing, and termination.
Producing and accepted input stamps include optional evaluator and sampler declarations.
Unavailable optional fields use `MetadataValue::Missing` and never become zero-filled arrays.
Retained empty arrays preserve their exact shapes, including zero-column requirement groups.
Historical diagnostic evidence remains exportable and is explicitly marked historical.
`read_diagnostic_archive` reloads data for inspection under independent `ArchiveLimits` input controls.
It does not restore an evaluator, install evidence into a session, or promise exact execution continuation.
A session restored from portable JSON cannot fabricate the detailed arrays that JSON omitted.
Diagnostic archives have a 16 MiB manifest cap and use the configured output/memory byte budgets.
The GUI has a separate diagnostic archive path and export button.
`export_bundle` writes CSV, JSON, and one SVG per pair into a new folder.
It removes files from a failed bundle operation. X-Ray no longer imposes an encoded-output byte cap.
It checks freshness once per bundle, in `bundle_evidence`, which copies the evidence.
The copy shares the projection arrays, so it costs no pass over the rows.
`BundleEvidence::write` formats and writes the files, and any thread can call it.
The window saves this way on a separate thread, so it keeps drawing frames during a save.
`Save completed` appears when that thread ends; a write failure appears as an error.
Edits during the write do not change the written files. One save runs at a time.
Closing the window waits for a running save to end.
Current projections are required for tables and SVG.
Combined sessions also require any retained optimization evidence to be current.

The native workbook adapter reads XLSX and OpenDocument (`.ods`) workbooks, as DesignOptPy does. The file suffix
selects the format: `.ods` in any letter case is an OpenDocument spreadsheet, and every other path is an Office Open
XML workbook. An `.ods` file passes the bounded OpenDocument preflight of `designopt-io` first, which checks every
sheet, because the parser builds every sheet when it opens the file. The window file browser lists `.xlsx`, `.ods`,
and `.json` files for an input; it saves workbooks as `.xlsx`, because the writer writes XLSX only.
It reads these shared sheets:

- `Design Variables`.
- `Constant Parameters`.
- `Quantities of Interest`.
- `Desired Plots`.
- `Other Options`.

The shared header schema is the same as in the DesignOptPy Box X-Ray workbook documentation.
Sheet names are exact. Column headings match after removing case, spaces, and punctuation.
Pair rows retain their order and axis orientation, including reversed pairs.
An empty pair table selects all unordered pairs.

The numeric sheets read the design-space and solution bounds, the parameter values, the critical values, and the
`Stored Samples` cells with one rule, the same as in DesignOptPy:

- A blank cell or white-space text is not given. A numeric cell gives its value. A numeric NaN cell fails.
  Boolean, error, and date cells fail.
- Text is trimmed, each comma becomes a period, and the result must be one number token of the shared spreadsheet
  literal grammar: an optional sign, ASCII digits with an optional decimal point, and an optional `e`, `E`, `d`, or `D`
  exponent, or `inf`, `infinity`, or `nan` in any ASCII letter case. So `INF` and `1d3` are numbers.
- The token `nan` is not given, as a blank cell is. A decimal that overflows to infinity, such as `1e999`, fails.
  Other text fails, for example `1_000`, `0x10`, or `1.000,5`. A comma is always a decimal separator, so `1,000` is 1.
- Design-space bounds and parameter values must be given and finite. A blank critical value disables that side.
  A `Stored Samples` cell that is not given is a missing measure and fails. `+Inf` text marks a rejected response.
- A blank solution bound is the one-quarter (lower) or three-quarter (upper) point of the design interval.
  The reader computes it with `DesignBox::interpolate`, the box interpolation rule that DesignOptPy also uses,
  so both readers give bit-identical default bounds. For the interval [0.3, 0.9], the defaults are 0.45 and 0.75.

A violation color text follows the color rules of DesignOptPy. The text is trimmed and read with the shared spreadsheet
literal grammar first; a malformed literal fails. A numeric matrix with three entries in [0, 1] in one row or one column,
such as `[1 0 0]` or `[1;0;0]`, is the RGB triple. Any other value sends the trimmed text to these rules, in order:

1. An optional `#`, then a nonzero multiple of three hexadecimal digits in any letter case: each channel takes one third
   of the digits, and its value is `int(digits, 16) / (16^width - 1)`. So `abc`, `bad`, `123456`, and `#123456789` are
   hexadecimal colors.
2. `C` followed by ASCII digits: color `n mod 10` of the default Matplotlib cycle, the ten Tableau colors. Rule 1 runs
   first, so `C13` is the hexadecimal color (204, 17, 51), while `C3` is the cycle color (214, 39, 40).
3. `none` in any ASCII letter case fails with `the color 'none' draws nothing; choose a visible color`. DesignOptPy
   rejects it with the same message.
4. A name of the Matplotlib 3.11.1 color table: the CSS4 names, the base codes, the `tab:` names, and the `xkcd:` names,
   with both `gray` and `grey`. A text of more than one character ignores letter case, so `Red` and `XKCD:Sky Blue`
   are names. A one-character text must be one of the lowercase codes `b`, `c`, `g`, `k`, `m`, `r`, `w`, and `y`,
   so `R` fails. `y`, `c`, and `m` use 0.75 per channel, so `y` is (191, 191, 0); `g` and `green` give 128 in the
   green channel.
5. `#` followed by four or eight hexadecimal digits (`#rgba`, `#rrggbbaa`): the RGB part. The opacity is ignored.
6. A decimal number text in [0, 1], such as `0.25`: that gray level.

Each channel is `round(255 * value)`. Any other text fails, for example a bare or parenthesized triple such as
`0.5 0.5 0.5`, a quoted name such as `'red'`, or `{1,0,0}`. Two limits remain: `C<n>` always uses the default Matplotlib
cycle, while DesignOptPy reads the active Matplotlib style; and a gray level uses the Rust number parser, which rejects
digit separators such as `0.2_5` and non-ASCII digits, which Python accepts.

The optional `Active` column of `Quantities of Interest` uses the Boolean rule of the Other Options below.
A blank cell keeps the quantity active.

Native workbooks add `Native Configuration` for additional native settings.
That sheet gives only the native settings: `retain_raw_measures`, the sampler ID and version of `projection_sampling`,
the physical quantity names of a model source, the optimization fields without a workbook key (the performance scoring
policy, the performance weights, and `retain_history`), and `limits`. The shared Other Options take their values only
from the `Other Options` sheet: also the evaluation batch size, the display options, the sampler options, and the
physical quantity limits. A blank or absent shared row gives the default, as in DesignOptPy, also when the native sheet
holds another value. So a workbook without `physical_lower` and `physical_upper` rows has the limits `(-inf, 0]`.
The same rule applies to `requirement_space`, which only the `optimization_options` cell sets.
`configuration_workbook` writes the Other Options rows `monitor`, `maximum_number_of_plots_per_row`, `number_samples_per_plot`,
`marker_colors_criterion`, `initial_view`, and `reuse_transposed_pair_samples`. It then writes `optimization_options` when
the configuration holds optimization options or a requirement space other than `Omega2`, and then
`maximum_evaluation_batch_size`. Then come `sampling_options` when the sampler holds options, each display option that is
set (a style row holds only its set keys), and `physical_lower` and `physical_upper` when physical quantities exist.
`physical_feasibility_columns` comes last for stored data. Every written name is a DesignOptPy name, and every row reads
back to the same value. A physical limit is one number when every physical quantity has the same value of that limit,
as for the defaults, and a one-row matrix such as `[-1 -2]` otherwise; an infinite limit is the text `-inf`.
A `sampling_options` value without a spreadsheet literal that reads back to the same JSON value fails, naming its key:
an object, an empty array, an array with a non-number, a whole float such as `2.0` (it reads back as the integer 2),
or an integer above 2^53.
The caller always supplies the compiled evaluator ID and version explicitly.

The `Description` column of `Other Options` holds the option name. Names compare exactly: case-sensitive and without trimming.
The reader first reads every value with the shared spreadsheet literal grammar of `designopt_io::literals`, as DesignOptPy does.
Numeric and Boolean cells keep their value. A blank cell, white-space text, `[]`, and `[ ]` set nothing.
Then each option checks its value with the DesignOptPy rule:

| Name | Field | Value |
| --- | --- | --- |
| `number_samples_per_plot` | `samples_per_pair` | Positive integer. A quoted empty text `''` selects the automatic count 3000. |
| `monitor` | `monitor` | Positive one-based integer. |
| `maximum_number_of_plots_per_row` | `maximum_number_of_plots_per_row` | Positive integer. |
| `marker_colors_criterion` | `marker_criterion` | `worst` or `random` under the choice-name rule of `designopt_core::choice_names`, with optional surrounding white space and quotes. |
| `initial_view` | `projection_view` | `normal` or `matrix` under the choice-name rule of `designopt_core::choice_names`, with optional surrounding white space and quotes. Empty text gives `normal`. |
| `reuse_transposed_pair_samples` | `reuse_samples_of_equivalent_pairs` | Boolean: a Boolean cell, the number 0 or 1, or the text `true` or `false` in any ASCII letter case, also quoted. |
| `physical_feasibility_columns` | `physical_quantities` | One name, or a one-row or one-column cell of names. Needs the `Stored Samples` sheet. |
| `optimization_options` | `optimization_options` | Name-value cell with box batch-table column names, over the source defaults. |
| `maximum_evaluation_batch_size` | `batch_size` | Positive integer: the most rows of one model call. Default 10000. |
| `sampling_options` | `projection_sampling.options` | Name-value cell, converted to a JSON object (see below). The sampler then checks it: the uniform sampler accepts no options. |
| `plot_options_valid` | `display.plot_options_valid` | Style cell with the marker keys `marker`, `s`, `facecolors`, `edgecolors`, `linewidths`, `alpha`. |
| `plot_options_bad` | `display.plot_options_bad` | Style cell with the marker keys. |
| `plot_options_physically_infeasible` | `display.plot_options_physically_infeasible` | Style cell with the marker keys. |
| `plot_options_intervals` | `display.plot_options_intervals` | Style cell with the line keys `color`, `linewidth`, `linestyle`, `alpha`. |
| `plot_options_box` | `display.plot_options_box` | Style cell with the line keys. |
| `axis_labels_options` | `display.axis_labels_options` | Style cell with the text keys `fontsize`, `color`. |
| `legend_options` | `display.legend_options` | Style cell with the legend key `fontsize`. |
| `draggable_lines_color` | `display.draggable_lines_color` | One color (see below), not `none`. |
| `draggable_line_options` | `display.draggable_line_options` | Style cell with the line keys. |
| `patch_relative_width` | `display.patch_relative_width` | Finite positive real number. |
| `patch_alpha` | `display.patch_alpha` | Real number in [0, 1]. |
| `patch_options` | `display.patch_options` | Style cell with the patch keys `facecolor`, `edgecolor`, `linewidth`. |
| `physical_lower` | lower limit of each `physical_quantities` record | Real scalar, or a one-row or one-column numeric matrix without NaN, such as `[-1 -2]`. |
| `physical_upper` | upper limit of each `physical_quantities` record | As `physical_lower`. |
| `retain_raw_measures` | `retain_raw_measures` | Boolean. Native only. |

The count options (`number_samples_per_plot`, `monitor`, `maximum_number_of_plots_per_row`, and
`maximum_evaluation_batch_size`) and the real options (`patch_relative_width`, `patch_alpha`, `physical_lower`, and
`physical_upper`) use the decimal-comma rule of the numeric sheets: a text cell that does not start with `[` and is one
number token after each comma becomes a period gives that number. So `2,0` is 2, and `1,5` fails because a count is a
whole number. A text that starts with `[` stays a matrix, in which a comma separates entries.
Text with unbalanced quotes, such as `'worst"`, is not a quoted text, so it fails.

`physical_feasibility_columns` holds one text value, such as `'mass'` or `mass`, or a cell with one row, such as
`{'mass','cost'}`, or with one entry per row, such as `{'mass';'cost'}`. Quotes are removed, and unquoted text keeps its
original white space. `{}` means no names. A number, a Boolean, a numeric matrix, a nontext entry, a nested container,
a cell with several rows and columns, an empty name, and a repeated name fail. The JSON list `["mass","cost"]` fails,
because the grammar reads it as a malformed numeric matrix. The reader parses the value only when it reads the
`Stored Samples` sheet. `configuration_workbook` writes a one-row cell, such as `{'mass','cost'}`, or `{}`.

`optimization_options` is a name-value cell: one row of alternating names and values, such as
`{'trimming_slack',0.25,'maximum_trimming_passes',Inf}`, or rows of two entries, such as
`{'trimming_slack',0.25;'maximum_trimming_passes',Inf}`. A later repeated name replaces the earlier one. `{}` gives no keys.
The names are the box batch-table columns of `designopt_sso::batch` (see `crates/designopt-sso/batch.md`), compared exactly,
and the values follow the batch-table cell rules. For example, `number_samples` takes a scalar or a schedule vector,
`Inf` means no limit on the caps, and `[]` sets an optional field to `None`.
The reader applies the cell with `designopt_sso::batch::prepare_box_options`, the function that box tables use.
`requirement_space` (`Omega0` to `Omega3`) sets `XRayConfig::requirement_space`, the rule that labels samples acceptable
and useful. The box optimization uses these labels, and the projection CSV export writes them as two columns.
The plot categories do not use them. Without the key, the requirement space is `Omega2`.
The choice matters only with physical feasibility requirements: without them, the four rules give the same labels.
A key that is not a box column fails, as do the DesignOptPy-only box options. A JSON object fails.
Unset keys keep the defaults of the source: `BoxSsoOptions::default()` for a model, and reduced passes with a 200-pass cap
for stored observations, as fixed values that the cell can replace, for example with `[]` or `Inf` for no pass cap.
`configuration_workbook` writes the cell with rows of two entries, one per portable column, in name order.
A configuration without optimization options but with another requirement space gets a cell with its effective options,
so the options read back as `Some` with the same values.

`physical_lower` and `physical_upper` apply after the physical quantities are known: the `physical_feasibility_columns`
of a stored source, or the physical quantity records of the `Native Configuration` sheet. One entry sets that limit of
every physical quantity, and a scalar without physical quantities has no effect. Otherwise the row needs one entry per
physical quantity, in their order; another count fails, for example
`physical_lower has 2 entries; the configuration has 1 physical feasibility quantity`. The quantity check then rejects
a lower limit above its upper limit, a lower limit of `+inf`, and an upper limit of `-inf`. DesignOptPy accepts the
two restrictive infinities; this reader does not.

`sampling_options` is a name-value cell in the two forms of `optimization_options`. Each value becomes JSON with the
rules of the DesignOptPy batch reader: a finite whole number with magnitude at most 2^53 is a JSON integer, another
finite number a JSON float, text a string, and a Boolean a Boolean. A numeric matrix with one row or one column is an
array of its converted entries, a matrix with several rows and columns an array of row arrays, and `[]` is `null`.
A one-row cell is an array of its converted entries, and a cell with several rows an array of row arrays.
A nonfinite number fails, because strict JSON has no form for it. DesignOptPy passes the options to a Python sampler as
Python objects instead, so there a whole number of any size stays an `int`, a matrix stays an array, and an infinity
stays a float.

The style rows hold name-value cells in the same two forms, such as `{'marker','D';'s',25}`. `{}` gives the native
style. DesignOptPy passes these keys to Matplotlib unchanged. The native window is not Matplotlib, so this reader reads
only the portable keys of each group and fails for any other key, naming it:
`workbook option 'plot_options_valid' key 'zorder' has no native X-Ray implementation; the native keys are marker, s, facecolors, edgecolors, linewidths, alpha`.
A rejected key is truthful: the window cannot honor it. The key rules are:

- `marker`: one of the codes `o`, `s`, `^`, `v`, `D`, `x`, `+`, `X`, and `P`, in exact letter case, so `d` and `.` fail.
- `s` (marker area in square points) and `fontsize` (points): finite positive numbers.
- `linewidths` and `linewidth` (points): finite nonnegative numbers. `alpha`: a number in [0, 1].
- `linestyle`: `-`, `--`, `-.`, `:`, or `none`, or the Matplotlib spellings `solid`, `dashed`, `dashdot`, `dotted`,
  `None`, `''`, and `' '`. `none` hides the lines.
- `color`, `facecolors`, `edgecolors`, `facecolor`, and `edgecolor`: color text with the violation color rules, or a
  one-row numeric literal of three entries in [0, 1], such as `[1 0 0]`. The paint keys `facecolors`, `edgecolors`,
  `facecolor`, and `edgecolor` also accept `none` in any ASCII letter case: no paint. A one-column literal such as
  `[1;0;0]` fails, because DesignOptPy passes that three-by-one matrix to Matplotlib, which rejects it.

The first 24 names are shared with the DesignOptPy workbook reader, with the same value rules except the portable-key
rule above. `retain_raw_measures` is native only.
Any other name fails, even with a blank value, because the reader cannot honor it; `batch_size` is such a name.
A repeated name fails too.
A row whose name cell is empty or only white space is ignored. A blank value, `[]`, or `[ ]` keeps the default.
Only for `retain_raw_measures` is the default the value of the `Native Configuration` sheet when it exists.
`read_xray_workbook` reads a blank `Color of points where violated` cell from its fill, including `rgb`, `indexed`, and tinted `theme` colors. An OpenDocument cell gives the background color of its cell style chain (`fo:background-color`), without a theme or tint. A cell without a fill gives red, as in DesignOptPy.
The value-tree route `configuration_from_workbook` has no fills, so a blank color is red. The reader does not import
Python literals, and it reads only the portable keys of the plotting options.
It reads cached formula results and never calculates workbook formulas.

The file readers `read_xray_workbook`, `read_xray_workbook_choosing_evaluator`, and `read_xray_workbook_with_samples`
record the identity of the file in `XRayConfig::source_workbook`, a `SourceWorkbook` with four fields, as DesignOptPy
records it: `path` (the canonical absolute path, without a Windows `\\?\` prefix), `size_bytes`, `modified_utc`
(`YYYY-MM-DDTHH:MM:SS.fffffffffZ` with exact nanoseconds, or `None` before 1970 or after 9999-12-31), and `sha256` (64
lowercase hexadecimal digits of the file bytes). The record is provenance, the origin of the imported values. A path,
a size, and a time do not identify content, so the digest identifies the bytes that the reader read. The reader
computes the record after the bounded workbook read, from a second chunked read of the file. The record is not a
numerical input: `numerical_configuration` leaves it out, so it never makes evidence stale, and an edit keeps it. A
value tree read with `configuration_from_workbook` has `None`. The session JSON writes it inside `configuration`, and
the schema version stays 5; a session without the field reads back with `None`.
`ConfigurationSource` provides an extension interface for other configuration loaders.

## Work limits and qualification

`XRayResourceLimits` contains only a positive finite cooperative deadline, defaulting to 3,600 seconds.
It does not cap variables, quantities, pairs, retained arrays, evaluations, output bytes, or rendering samples.
A running callback cannot be interrupted. Deadlines remain cooperative; the constant work-plan flag is removed.
Configuration can remain editable above the request limit.
A projection request admits at most 2,000,000 samples in total across selected pairs.
Background submission checks this bound before starting a worker.

Projection plans report exact pair, sample, evaluation, and figure counts.
They also expose numeric channel layout and retained channel bytes.
Optimization plans cap scheduled row upper bounds independently of iteration limits and retain the largest uncapped batch.
These reports describe library-owned numeric storage; they do not cap callback allocations.

Portable-session readers use independent `SessionInputLimits`, defaulting to 200 MiB of untrusted JSON.
Native readers receive that input policy separately; Python readers use `input_limits`.
Diagnostic archives use `ArchiveLimits`. Workbook readers retain their own archive, sheet, cell, and text limits.
Removed execution/output caps have no compatibility aliases.

The crate uses full native SSO trimming defaults.
Reducing iteration, sampling, or trimming limits can reduce solution quality.
The engine retains truthful solver termination and completed-work counts.
It does not interpret every returned candidate as convergence or certification.

Behavior checks live in `tests/`.
The crash workbook in `tests/data` is a copy of the DesignOptPy example workbook.
This copy keeps native component qualification independent of the Python source tree.
Use `cargo test -p designopt-xray --features gui` to include headless egui qualification.
Use `cargo test -p designopt-xray --no-default-features` for the engine-only build.
Automated checks create no native window.
This implementation does not claim complete parity with the DesignOptPy application.

Toolkit API references are [eframe 0.33.3 App](https://docs.rs/eframe/0.33.3/eframe/trait.App.html)
and [egui 0.33.3 Context](https://docs.rs/egui/0.33.3/egui/struct.Context.html).
Monitor enumeration uses [display-info 0.5.9](https://docs.rs/display-info/0.5.9/display_info/struct.DisplayInfo.html).
