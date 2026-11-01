# designopt-xray

This application displays and edits Box X-Ray projections in an interactive Matplotlib window.
A projection shows two selected design variables and sampled requirement results.
The `designopt.sso.xray` engine configures the domain, computes projections, stores session state, and reads Excel workbooks.
The application provides figures, controls, and background model calculations.
The controller coordinates window actions with engine state.
Widgets are controls such as sliders, buttons, and text fields.

From `PythonPort`, run `uv sync --locked --package designopt-xray --no-dev`.
This installs the application, workbook support, and the Solution Space Optimization (SSO) engine.
Before these projects are published to an index, install all three local projects together with pip:
`./packages/designopt-core`, `./packages/designopt-sso`, and `./apps/designopt-xray`.
The `designopt` distribution also includes this application.
Before installing by package name from an index, verify the account that published the package and inspect its published files.
The application can be released separately from the engine.
The [designopt-sso README](../../packages/designopt-sso/README.md#box-x-ray-engine) explains the engine:
domain configuration, the workbook schema, sessions, result freshness, exports, and resource limits.

## Create a small interactive study

This example evaluates the squared distance from the origin for two design variables.
An upper limit of 0.5 accepts points inside the corresponding disk.

```python
import numpy as np

from designopt.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain
from designopt.xray import create_xray_gui


def measures(samples):
    return np.sum(samples**2, axis=1)[:, None]


domain = XRayDomain(
    measures,
    (
        DesignVariable("x", -1.0, 1.0, -0.5, 0.5),
        DesignVariable("y", -1.0, 1.0, -0.5, 0.5),
    ),
    (QuantityOfInterest("squared_radius", upper=0.5),),
    number_samples_per_plot=100,
)
controller = create_xray_gui(domain, rng=4)
```

Rows are designs; the returned column is a raw measure.
The domain converts its limit violation into a normalized deficit.
Deficits at or below zero satisfy the requirement. Positive deficits violate it.
Projected variables span the design space. Other variables, when present, are sampled inside the solution box.
Samples provide evidence; they do not prove that every unsampled design satisfies the requirements.
Close the controller with `controller.close()` after programmatic use.

## Inspect stored design rows

Pass an `XRaySampleData` record through `XRayDomain.sample_data` to use existing measurements.
The record holds design samples, performance measures, and optional physical feasibility measures.
It replaces the evaluator. Column names bind the stored arrays to variable and quantity records.
Changing their order therefore keeps each stored column attached to its name.

The window shows **Data points: N** instead of a sample-count setting.
Each panel shows the rows whose other coordinates lie inside the solution box.
Its title states the number of shown rows, including **0 points** for an empty panel.
Panels can contain different numbers of rows.
**Update plot** selects and labels the stored rows again under the current limits.
It draws no new samples and calls no model.
Editor changes, requirement toggles, and moved bounds remain historical until that action in both modes.
Selected rows use **Stored response** and the legend uses **rejected row**.
A positive infinite measure marks an explicit rejection. NaN remains an input error.

**Optimize** trims a box on stored evidence without growth or new model evaluations.
The outcome states how many valid and other rows remain.
Remaining nonvalid rows or a stopped trimming search produce a warning.
Regions without rows remain untested; this box does not prove validity between rows.
An optional **Stored Samples** workbook sheet opens the same mode without `--evaluator`.
The engine README describes its columns and data-construction helpers.

Installation provides the `designopt-xray` console command, equivalent to `python -m designopt.xray`.
It reads a Box X-Ray workbook, loads the optional evaluator selected by `--evaluator`, and opens the window.
Omit `--evaluator` when the workbook contains stored samples.
The evaluator reference has the form `MODULE:ATTRIBUTE` and must be importable in the running environment.
`MODULE` identifies the Python module. `ATTRIBUTE` names its evaluator function or object.

```shell
designopt-xray XRayInputCarCrash.xlsx --evaluator my_models:car_crash_evaluator
```

Set `--seed` to make projection sampling reproducible.
If you omit it, the application creates an unseeded random generator, as the library does.

## Evaluation and background jobs

By default, `create_xray_gui(..., show=True)` submits initial work to a background worker.
With `show=False`, it computes the initial projections synchronously, completing them before the function returns.
Use `synchronous_initial` to override this choice.
Inspect `controller.ready`, `active_job`, and `last_error` for completion and failure information.
Interactive canvases poll jobs automatically.
Asynchronous calculations continue after the function returns.
A worker thread executes model code independently within the same Python process.
For asynchronous use without a display, call `controller.poll_jobs()` to read worker messages and apply complete results.
Projection progress counts completed design-variable pairs.
Optimization uses one work unit, completed only when computation returns.
Its progress fraction does not report intermediate iterations or evaluated rows.

`rng` is a NumPy `Generator`, an integer seed, or `None`; the controller converts it once with `numpy.random.default_rng`.
Every model computation, synchronous or in the background, draws one child seed from that random number generator (RNG).
The computation then uses a new generator from that seed, which isolates its draws from later controller work.
A seed initializes a generator; its state records the current position in the sequence of random draws.
Because both paths derive their generator the same way, one seed gives the same samples with and without a display.

Each job evaluates a copied session on one background worker. The live session changes only when the controller commits the result.
Projection jobs check cancellation between variable pairs and evaluation batches.
An optimization job cannot stop inside the optimizer; cancellation discards its result after the optimizer returns.
The domain's `XRayResourceLimits.maximum_wall_time_seconds`, default 3,600 s, sets the job deadline.
After the deadline, the same checks stop a projection job, and the controller reports a timeout.
An optimization reports the timeout when the optimizer returns. A result that arrives after the deadline is discarded.
No check can interrupt model code that is running, so a model call that never returns keeps the job active.
Therefore `XRayOptimizationWorkPlan.hard_deadline_enforced` is `False` for this in-process worker.
`controller.close()` waits for the worker at most until the job deadline; a window close event does not wait.
A model call that is still running can delay Python process exit, because Python cannot stop a thread from outside.
A session accepts a new controller only after the worker of its earlier controller has returned, also after that window closed.
Until then, `create_xray_gui` with the same session raises `RuntimeError` and changes nothing, so the model never runs in two threads at once.

Model work runs one computation at a time.
While a background job runs, the controls that change model inputs are disabled.
The public methods `set_solution_box`, `set_design_space`, `set_qoi_limits`, `set_qoi_active`, `set_parameter`,
`refresh()` with evaluation, and `optimize()` raise `RuntimeError` and change nothing.
The job evaluates a copy of the earlier inputs with the same model object, so a second evaluation would call that model from two threads.

Synchronous engine methods return their result or raise the model error.
Controller `refresh()`, `optimize()`, and `save_safely()` store a recoverable failure in `last_error` instead.
Every outcome appears in the status area. Errors have an `Error:` prefix and red text.
Warnings have a `Warning:` prefix and dark orange text. Ordinary outcomes use black text.
The application opens no outcome dialogs, including when the window is hidden.
After a failed evaluation, the window keeps showing the earlier projections, which the session also keeps.
`ready` ignores `last_error`: it reports whether the retained projections are current and drawn completely.
A render stamp records which projection result the figure shows; every redraw invalidates it first and sets it only when every retained projection has its own axes and the canvas finished drawing.
The redraw draws the canvas at once, not at the next idle event, because Matplotlib parses texts such as legend labels only while it draws.
The axes come from `desired_pairs` at construction, so after a pair edit the figure cannot show the new projections; create a new controller for changed pairs.
`save()` raises write and validation errors, and also `ValueError` when the figure does not show the retained projection result, for example after a rendering failure.
The saved images and the numeric files therefore always describe the same samples.
After synchronous controller work without a display, check `controller.last_error`, then `controller.ready`, before you use projections.

The `--evaluator` target imports and executes Python with the current process's permissions.
Use a trusted workbook and evaluator module.

## Editing and selecting designs

**Edit** opens paginated fields for outer bounds, solution bounds, scalar parameters, quantity-of-interest limits and colors, sample count, and output directory.
A quantity of interest (QoI) is a model output used to describe or classify a design.
**Apply** validates the complete row and restores values that are rejected.
Exact numeric fields retain 17-digit precision.
Raw-measure callables and response methods permit quantity-limit edits.
An `evaluate` method supplies normalized deficits and controls its own conversion limits.
The controller therefore rejects measure-limit edits for that interface.
Solution-bound sliders display at most six variables on the current page.

The main keyboard shortcuts are E (edit), U (update), O (optimize), S (save), Escape (cancel), and Left/Right (QoI or variable pages).
In an editor, use Tab/Shift+Tab to move between fields.
Use Ctrl+Enter to apply a row.
Use Alt+D/Q/P/O to select an editor.
Use Escape to close the editor.

Click a projection sample to inspect its full design and cached quantities.
The status shows the clicked pair's display names and coordinates, with units, then up to two named quantities.
Raw measures show their configured units. Normalized deficits are dimensionless, because their conversion removes physical units.
The status also counts the omitted design values and quantities.
It shows the selected design's **Model response** separately from its **Physical feasibility**.
Model response is `available`, `rejected`, or `unavailable` when rejection evidence is absent.
A positive infinite deficit means that the model rejected the design.
Physical feasibility is `feasible` when every physical deficit is at or below zero, and `infeasible` otherwise.
It is `not required` for zero physical deficit columns, and `unavailable` for a model rejection or missing evidence.
Nearest-sample selection uses cached quantities and does not evaluate the model again.
Selection divides coordinate differences by each variable's design-space length before measuring distance.
This prevents a variable with larger units from dominating the nearest-sample choice.
`runtime.selected_values` exposes complete selected designs.
`runtime.selected_quantities` exposes their raw and effective quantity arrays.
The returned design and each observer's design are independent copies.
Selection requires current projection evidence and no active model job.
Replacing projections clears the previous selected design and its quantities.
Before replacement, an input edit makes both the retained projections and selection historical.
`runtime.result_configuration_status("projection")` reports their input freshness.
A persistent notice states whether inputs changed since the last plot update.
After a change, it directs the user to **Update plot**. Unchanged opaque models carry a warning that hidden model changes cannot be checked.
The notice stays separate from the last operation's outcome.

Numeric editor changes redraw cached geometry and leave the retained evidence historical.
Press **Update plot** to compute projections from the edited inputs.
In model mode, the window keeps an edit of the samples per plot, or of the pairs, that exceeds the 2,000,000 total-sample rule.
Update plot then rejects the work before any sample is drawn, and the status area and `last_error` show the error.
Reduce the pairs or the samples per plot and evaluate again.
Moving a range slider or dragging a bound redraws boundaries without evaluating the model.
Toggling a requirement also waits for Update plot.
Use **Update plot** to replace its historical samples after moving the bounds.
Changes to the output destination require no model evaluation.
A window keeps the model or stored-data source mode that it opened with.
Open a new controller to change source mode. A rejected mode change leaves input edits unapplied.
After optimization, editing, and refresh, use **Discard optimization result** to remove obsolete optimization evidence.
This preserves the edited box and current projections.
Its pointer hint explains this before use. If no result exists, the status reports `Nothing discarded` as a warning.
Projection table exports require current projections.
Combined archives also require any retained optimization result to be current.

## Figures and exports

The window draws each projection with `designopt.sso.plotting.plot_projection`, so it shows the sample categories of the library plots.
Axis labels use 12 points from the first draw, unless `axis_labels_options` overrides the size.
The categories are physically infeasible samples, each violated requirement in its quantity color, model-rejected samples, and valid samples.
A valid design is good and physically feasible. A good design meets every performance requirement.
The valid category legend reads "Good design" when the problem has no physical feasibility requirement.
The domain plot options style them; model-rejected samples use `plot_options_bad`.
The requirement colors come from the violation indices that the session computed with `marker_colors_criterion`.
A redraw therefore never recolors samples. With `marker_colors_criterion=None`, every bad sample has one common color.

`XRayController.save` creates a timestamped folder containing:

- `projections.png`, the combined projection figure.
- One Portable Network Graphics (PNG) image per projection axes, at 300 dots per inch (dpi) by default.
- `results.csv`, a comma-separated values (CSV) table with one row per sample.
  Its classification is `Valid`, `Bad`, `PhysicallyInfeasible`, or `Rejected`.
  A heading that starts with a formula character, such as `=`, `+`, `-`, or `@`, receives an apostrophe prefix.
  Spreadsheet programs then show it as text and do not run it as a formula.
- `data.npz`, a NumPy archive with bounds, projection samples, labels, deficits, and any retained box-optimization result.

Use `designopt.sso.xray.XRaySession.export_npz` and `export_results_table` for numeric exports without the graphical user interface (GUI).
A full repository checkout includes `PythonPort/examples/application_examples/xray_session.py` with workbook and export examples.
The application distribution does not include those scripts or workbooks.

The controller keeps its figures, widgets, and editor navigation as its own attributes, such as `figure`, `axes`, `sliders`, `buttons`, `qoi_checkboxes`, `editor_figure`, and `editors`.
`figure` raises `RuntimeError` after `close()`; the other handles are then empty or `None`.
Complete design and requirement editor rows are constructed and validated without widgets.
The controller installs accepted records and chooses whether to submit new model work.
An export-folder context owns staged files, renames them into the destination when every writer finished, and removes failures.
The controller retains figure rendering and selection of scientific output files.
It creates and closes these windows. This responsibility is resource ownership.
Pass `XRayRenderPolicy` to `create_xray_gui` to set the panel sizes and the window and export resolutions in dots per inch (dpi).
The policy validates each canvas size and resolution before drawing or saving; save checks every export image before it writes the first file.
`last_render_plan` records the bytes of one raster buffer of the window canvas. A raster buffer stores image pixels before display or export.
No panel, raster, memory, or byte limit applies.
Model projection requests admit at most 2,000,000 total samples; stored-data requests have no row cap.
A canvas or export that does not fit in memory raises the Matplotlib error or `MemoryError`.

## Window design and exports

This application uses Matplotlib sliders, buttons, checkboxes, and click-and-drag bound lines.
The bound hit test uses the domain's `patch_relative_width`.
`patch_options` supplies Matplotlib properties for the bound highlight patches.
This application saves PNG images, a CSV table, and an NPZ archive.
It has no workbook writer, so the table is a CSV file.
The workbook reader keeps limits on untrusted input files: `XRayResourceLimits.maximum_sheets` (16) and `maximum_theme_bytes` (1 MiB), and the shared `designopt.core.InputLimits`.
It applies them before it reads worksheet data.
These limits are input-security validation of the OpenPyXL and `defusedxml` parsing, not resource caps on the work.
To accept a larger workbook or a longer job, pass a larger `XRayResourceLimits` or `InputLimits` value directly. No confirmation text or trusted destination is required.
The [engine resource limits](../../packages/designopt-sso/README.md#resource-limits-and-trust) list every limit and its default.

## Engine results and recorded evidence

The controller computes results through the engine's `compute_projections` and `compute_optimization`.
It applies them with `commit_result`, which rejects a result from another domain, revision, or declared model input.
A direct domain edit during a job makes its result obsolete; the controller discards that result and reports it in the status.
Changing the bound domain clears old samples so they cannot be used with a different domain.
Before combining results, projection batches validate every raw measure and deficit array.
Each array's column count and element type must agree across batches. Each row belongs to one design sample.
This required column-and-type layout is the output schema.

Session NPZ exports preserve raw measures, deficits, normalization and range metadata, and a versioned JavaScript Object Notation (JSON) record.
The record separates resolved operation inputs, completion details, effective work plans, and initial random number generator (RNG) states from domain defaults.
The recorded inputs and producing configuration describe how results arose. This is provenance.
It cannot verify hidden state inside caller-supplied model functions.
