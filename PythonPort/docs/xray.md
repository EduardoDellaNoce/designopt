# Box X-Ray

Box X-Ray evaluates and displays two-variable projections against quantity-of-interest (QOI) limits.
Use these projections to inspect a design box and drag its bounds interactively.
The reusable `designopt.sso.xray` engine also runs without a display.
The separate `designopt-xray` application under `apps/` provides the interactive Matplotlib controller.
Computation remains in the engine, so the frontend can be replaced independently.
The frontend contains the user interface. The engine performs the calculations. For the
solution spaces X-Ray projects, see
[Solution space optimization](solution-space-optimization.md).

## Domain configuration

`XRayDomain` holds design variables (`DesignVariable`), quantities of
interest with acceptable limits (`QuantityOfInterest`), constant system
parameters (`DesignParameter`), the design space and solution box, and the
evaluator bound to the problem. It exposes configuration properties with
CamelCase aliases through `configure(**options)`, plus focused setters
(`set_design_variables`, `set_quantities_of_interest`,
`set_system_parameters`, `set_solution_box`, `set_plot_desired_pairs`) and
matching `update_*` and `get_*` pairs for incremental edits from a graphical user interface (GUI) or script. `with_solution_box` returns a modified copy without mutating the
original domain.

A domain can be built directly from the dataclasses, records with named typed fields, or parsed from a
five-sheet Excel workbook with `parse_xray_workbook(path, evaluator=...)`,
which returns a `(XRayDomain, XRaySession)` pair. Workbook parsing handles comma-decimal locales and resolves theme and tint colors through OpenPyXL.
It does not require Windows Component Object Model (COM) automation.

Sampler and optimization option mappings store independent copies of their values and nested containers,
including name/value input forms. A mapping associates names with values.
Their public mappings and nested containers are read-only, so callers cannot change them in place.
Use `configure(sampling_options=...)` or
`configure(optimization_options=...)` to replace them. A replacement increments
the domain revision, a counter for configuration changes.

Model objects can optionally declare configuration through
`configuration_snapshot() -> (inputs, is_complete)` and
`clone_configuration() -> model`.
The declaration includes coefficients, thresholds, and other result-affecting inputs.
It excludes counters and caches that only record evaluation work.
The clone must preserve the exact model class and its evaluation behavior.
Unknown collaborators remain borrowed references and their hidden state remains unverifiable.
Box X-Ray does not inspect arbitrary public model properties to infer configuration.

For `CallableMapping` and `MappingEvaluator`, exact base-class declarations include their
callbacks, parameters, limits, and conversion options.
Unhandled subclasses retain their original evaluation implementation.
Their inherited declaration remains incomplete until they declare their additional inputs.
Hidden state inside caller-supplied evaluator/sampler callbacks remains unverifiable.
These borrowed objects remain under the caller's control.

For raw mappings, `performance_deficit_options` and `physical_deficit_options`
accept `MeasureDeficitOptions` with independent normalization and directional
weights. `physical_lower` and `physical_upper` configure inclusive physical
requirements, defaulting to `(-inf, 0]`. QOI edits rebuild the domain-owned raw
performance conversion. A preconfigured evaluator returning normalized deficits owns its conversion and physical limits.
Domain raw-measure controls do not override them.
Numeric QOI limit edits are unavailable in this mode.

Every domain owns an `XRayResourceLimits` policy. Defaults cap a request at
128 variables, 256 quantities, 512 projection pairs, 250,000 samples per
plot, and 2,000,000 samples across one projection evaluation (including the
corresponding evaluator rows).
Figures, estimated memory, wall time, export rows, and export bytes are also
bounded. `XRayDomain.plan_workload()` returns an immutable `XRayWorkPlan`
covering pairs, samples, evaluations, figures, memory, and export estimates
before allocating any sample array. An immutable plan cannot be changed after creation.
Workbook input
is additionally bounded by compressed and expanded bytes, archive member and
compression-ratio limits, worksheet rows/columns/cells, and theme Extensible Markup Language (XML) bytes.
The ZIP preflight checks the archive before parsing and also rejects encryption, duplicate members, excess sheets,
and oversized declared worksheet dimensions before OpenPyXL opens the file.
The read-only row iterator enforces the same limits against actual content.
Workbook option and color literals inherit the shared text, nesting, and
element limits. `XRaySession.plan_optimization()` returns a separate immutable
`XRayOptimizationWorkPlan` covering both phase schedules, total evaluator
rows, the largest batch, and optimizer-owned retained/temporary memory.
Arbitrary memory allocated inside a caller's evaluator is outside that
ownership boundary.
Projection plans are refined from the first validated chunk before numeric
retention or aggregation. Deficits, named raw measures, normalization factors,
prediction-validity channels and their dtypes each contribute to retained and
temporary byte estimates. A channel is a group of response columns.
A dtype specifies each array element's storage type. The refined channel layout and plans are retained
with the completed result; opaque auxiliary callback metadata is excluded because its internal storage size is unknown.
`evaluate_projections` validates the declared workload before sampling and
admits response channels from the first validated evaluator chunk before
retaining or aggregating them. A shared `ResourceBudgetPolicy`
can only tighten the X-Ray defaults. Raising a default requires `with_trusted_advanced_override` and its exact acknowledgement.
If output limits also rise, supply an explicit destination.
Mandatory absolute caps still apply.
Limits cannot be disabled with `None` or an environment variable.

## Workbook schema

`parse_xray_workbook` requires these five worksheet names exactly.
Put column headers in each sheet's first row.
All listed columns are required, even when their display metadata cells are blank.

| Worksheet | Required columns |
| --- | --- |
| Design Variables | Variable Name; Display Name; Description; Unit; Design Space Lower Bound; Design Space Upper Bound; Solution Box Lower Bound; Solution Box Upper Bound |
| Constant Parameters | Variable Name; Display Name; Description; Unit; Value |
| Quantities of Interest | Variable Name; Display Name; Description; Unit; Critical Lower Value; Critical Upper Value; Text when violated; Color of points where violated |
| Desired Plots | Design Variable x-axis; Design Variable y-axis |
| Other Options | Description; Value |

Header matching retains lowercase ASCII letters and digits.
It ignores capitalization, spaces, and punctuation. Normalized headers must be unique.
The parser skips fully blank rows and preserves other row order.
Variable rows define design columns. Parameter rows define the constant parameter vector.
Quantity rows define performance columns.
At least one variable is required. The other sheets can contain only their headers.

Populated variable and quantity rows require names.
Populated parameter rows require names and finite values.
Blank display names use the corresponding name.
Blank descriptions, units, and violation text become empty text.
Use bounds with the same units as their coordinate or raw performance measure.
Numbers can be literal values or numeric text, including comma decimal separators.
Numeric formula cells require usable cached results. Recalculate and save formulas before parsing.

Design-space bounds must be finite and ordered.
A blank solution lower bound selects the one-quarter point of that interval.
A blank solution upper bound selects its three-quarter point.
Together, these defaults select the central half interval.
Supplied solution bounds must remain inside the design interval.
A blank quantity lower or upper bound removes that side of its inclusive requirement.
The parser uses negative or positive infinity for these absent limits.
Imported quantities are active. Infinite limits preserve any requirement on the other side.

Each desired plot row names two distinct design variables.
The first name selects the horizontal axis. The second selects the vertical axis.
Row order and orientation are preserved. Reversed pairs define distinct projections.
With no pair rows, the domain selects every two-variable combination.

Option descriptions accept `XRayDomain` field names or its accepted CamelCase option names.
Nonempty values use bounded literal parsing, which reads stored values without executing expressions.
A blank value selects that field's domain default.
Rows with blank descriptions are ignored. Repeated normalized option names are rejected.
Omitted options use new-domain defaults or retain supplied-domain configuration.

Quantity colors use this precedence:

1. An explicit color name, hexadecimal color, or RGB triple in `Color of points where violated`.
2. A packed Excel color in the optional `Color of points where violated background` column.
3. The color cell's fill, including its theme and tint.
4. Red when no usable color is available.

RGB means red, green, and blue. Each RGB component must lie in `[0, 1]`.
The complete development workbook is
`PythonPort/examples/application_examples/data/XRayInputCarCrash.xlsx` in a source checkout.
Its five sheets demonstrate the required schema.
Development workbooks are excluded from installable package archives.

## Sessions and projections

`XRaySession` holds the runtime state for one domain: evaluated projections
and retained optimization results. Pass a NumPy generator explicitly to
`evaluate_projections(rng=...)`, which
computes the configured two-variable projections (`get_plot_desired_pairs`,
or every pairwise combination when unset) with the same sampling and
classification contracts, the input/result rules, as the selective-projection helper, and
`optimize(rng=...)` runs box solution space optimization against the active
quantities of interest to update the solution box.
`reset_for_new_domain(domain=...)` clears domain-dependent caches, revisions,
results while retaining the save directory. `bind_domain`
clears evidence when the domain identity changes. Domain identity and revision
bind a computed result to the configuration it describes. `export_npz` and `export_results_table` write evaluated projections and a per-sample results table without the GUI.

Completed results also retain their declared producing inputs.
Commitment and export reject changes to declared model coefficients even when the domain
revision did not change.
`session.result_configuration_status()` separates known input changes, matching verified
inputs, matching unverifiable inputs, and unavailable producing input records.
Runtime counter updates alone do not make results stale.
The portable session record includes separate projection and optimization freshness fields.
These fields distinguish unknown provenance from a known change.
Projection results retain `model_rejected` flags separately from physical feasibility and ordinary QOI violations.
An explicit positive-infinity deficit still rejects a sample when its ordinary QOI requirement is inactive.
A positive model-validity column also rejects a sample, for example an out-of-range prediction of a
range-checked surrogate inside a `MultiFidelityEvaluator`.
Rejected samples use the infeasible display style and have no ordinary violation category.
CSV and NPZ exports preserve these flags, so rejected samples remain identifiable after export.
The outputs use compressed NumPy archives (NPZ) and comma-separated values (CSV), respectively.
Exports enforce exact retained row counts and conservative byte estimates
before opening a destination, then write temporary CSV/NPZ files and atomically replace the destinations.
Atomic replacement makes a file's new bytes visible together.
Freshness applies to channels actually serialized, meaning converted into file bytes: a current projection CSV
can be written while retained optimization is stale, whereas a combined NPZ
rejects stale optimization. `discard_optimization()` removes that evidence
without changing manually edited bounds or current samples. Session archives
record configured defaults separately from effective completed optimization
options, Python termination/outcome fields, random number generator (RNG) input state and admitted work
plans. Unsupported callback state is tagged rather than advertised as replayable.

## Interactive application

```python
from designopt.xray import create_xray_gui

controller = create_xray_gui(
    domain,
    session,
    rng=rng,
    show=False,
    synchronous_initial=True,
)
controller.show()
```

`create_xray_gui` builds an `XRayController` with Matplotlib sliders, buttons, checkboxes, and
click-and-drag bound editing on each projection axes.
The factory, a function that creates the controller, defaults to `show=True`.
Synchronous work finishes before the call returns. Asynchronous work finishes later in a background worker.
With `synchronous_initial=None`, shown
controllers submit their initial projection work asynchronously; `show=False`
constructs a headless controller with synchronous initial evaluation. Set
`synchronous_initial` explicitly to choose either behavior. The controller
owns its generator: each background submission advances it to allocate a
child seed for an independent worker generator. Synchronous operations use
and advance the supplied generator directly.

For asynchronous operation inspect `controller.ready`, `active_job`, and
`last_error`. A supported GUI canvas polls and applies completed work through
its timer. Headless callers must call `controller.poll_jobs()` to apply job
messages and observe completion or failure. Synchronous engine/session methods
return their result or propagate model exceptions. Controller `refresh()`, `optimize()`, and `save_safely()` capture recoverable failures in `last_error`.
`save()` propagates write and validation errors. Headless controller callers should
check `controller.last_error` after synchronous work and `controller.ready`
before consuming projections. GUI buttons and exact-editor Apply callbacks
submit model work and report failures through controller state. Destination-only
and color-only edits redraw cached data without evaluating the model.

Projection and optimization jobs run against isolated session snapshots on a
single background worker. A worker runs model calculations separately from GUI updates.
Cooperative cancellation is checked between
projections and bounded evaluation chunks. A chunk is a limited batch of samples.
Cancellation therefore depends on reaching these checks. A supervising deadline releases the controller and permanently
discards a late result. Arbitrary third-party evaluator code cannot be forcibly terminated safely inside a Python thread.
Therefore, a timed-out callback can continue in isolation until it returns.
The application discards its result and does not wait for it during shutdown. The service rejects new jobs while that
timed-out callback still owns its only worker, preventing queued jobs from
timing out before they start.
`controller.job_service.worker_diagnostics()` exposes `closed`,
`residual_callbacks`, `timed_out_callbacks`, and `interpreter_exit_may_wait`.
Closing the controller releases its owned GUI resources and rejects late results.
It cannot terminate a running Python thread. An unfinished callback
can therefore keep the interpreter alive after the window closes.
Accordingly, `XRayOptimizationWorkPlan.hard_deadline_enforced` is false for the
current in-process application worker. A release policy requiring termination
of untrusted or indefinitely blocked callbacks must fail closed until a
separately reviewed, killable worker-process protocol exists.
The engine's `compute_projections` and `compute_optimization` produce isolated
results; `commit_result` validates their identity/revision before applying
them, and `session_record` exports retained state. The typed
`XRayProjectionResult` and `XRayOptimizationResult` carry that evidence.
`XRayController.optimize()` and `.save(directory)` mirror the session's
`optimize` and export methods while additionally writing one Portable Network Graphics (PNG) image at 300 dots per inch (DPI) by default per projection axes plus the combined figure. The `designopt-xray` console
script (`designopt-xray workbook.xlsx --evaluator module:function`) parses a
workbook, binds an importable evaluator reference, and opens the window
directly from the command line; `--seed` makes the projection sampling
reproducible.

The frontend owns a typed `XRayViewState` for figures, axes, widgets, artists
and editor navigation. Artists are Matplotlib drawing objects.
The frontend creates and releases these user-interface resources; the engine retains none of their handles.
`XRayRenderPolicy`, optionally passed to `create_xray_gui`, independently
admits panel count, physical dimensions, current/export DPI and raster buffers
before canvas creation or export. A raster buffer stores image pixels in memory.
Its raster estimate also respects the domain
memory cap. The default grid allows at most 64 panels; select fewer domain
pairs for larger problems. PNG output estimates and axis crops are checked
before serialization. These bounds cover raster buffers and conservative copies,
not allocations inside operating-system windows or the selected plotting implementation. The editor explicitly shows
its native manager even when pyplot interactive mode is off; headless canvases
continue to construct editors without native-window warnings.

Click a projection sample to inspect its full design and cached quantities.
The status shows the clicked pair's display names and coordinates first, including configured units.
It then shows up to two named quantities. Raw measures include their configured physical units.
Normalized deficits are identified as dimensionless because their conversion removes physical units.
The status reports counts of omitted design values and quantities.
`session.selected_values` and `session.selected_quantities` retain every selected column.
Selection callbacks receive independent copies of the complete design row.

After optimization and manual box edits, refresh the projections.
Before saving a combined archive, use **Discard opt.** to remove obsolete optimizer evidence. The action
preserves the edited box and its current projections.

The evaluator reference imports and executes user-provided Python code with
the permissions of the current process. Workbooks and evaluator modules must
therefore come from trusted sources. Workbook parsing uses read-only OpenPyXL,
checks the Excel workbook (XLSX) ZIP container and parses theme Extensible Markup Language (XML) with `defusedxml`.
These defenses do not sandbox callbacks.
A sandbox would restrict executable code's access to the computer; these file checks do not provide that restriction. CSV exports prefix formula-like text
(`=`, `+`, `-`, `@`, tab, or carriage return) so spreadsheet applications do
not execute it as a formula by default.

In a full source checkout, `PythonPort/examples/application_examples/xray_session.py` provides a
runnable workbook walkthrough of
both the session application programming interface (API) without a display and the GUI export path.
Running it directly (`uv run python examples/application_examples/xray_session.py`) writes the combined projections figure and one PNG per axes under `RESULTS/XRay/`. The example and workbook
are development assets and are not included in either installable package archive.

## Known substitutions

The draggable-bound hit-test uses the domain's `PatchRelativeWidth`; arbitrary
`PatchOptions` remain accepted for compatibility but are not all interpreted
by the Matplotlib frontend. Export produces
PNG images and an `.npz` archive. `export_results_table` writes the results
table as CSV.
