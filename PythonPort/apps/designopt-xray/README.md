# designopt-xray

This application displays and edits Box X-Ray projections in an interactive window.
A projection shows two selected design variables and sampled requirement results.
The window uses Qt for its controls and Matplotlib for its projections.

Division of work:

- The `designopt.sso.xray` engine configures the domain, computes projections, stores session state, and reads Excel workbooks.
- The application provides the window, controls, and background model calculations.
- The controller coordinates window actions with engine state.
- Widgets are controls such as sliders, buttons, and text fields.

## Install

From `PythonPort`, run `uv sync --locked --package designopt-xray --no-dev`.
This installs the application, workbook support, and the Solution Space Optimization (SSO) engine.
Before these projects are published to an index, install all three local projects together with pip:
`./packages/designopt-core`, `./packages/designopt-sso`, and `./apps/designopt-xray`.
The `designopt` distribution also includes this application.
Before installing by package name from an index, verify the account that published the package and inspect its published files.

The window needs `PySide6-Essentials`, the Qt library for Python, which is available under the GNU Lesser General Public License (LGPL) version 3.
On a minimal Linux system, Qt also needs the system library `libEGL`, even for a hidden window.
On Linux without a display, the application selects Qt's `offscreen` platform, which draws into memory.

The application can be released separately from the engine.
The [designopt-sso README](../../packages/designopt-sso/README.md#box-x-ray-engine) explains the engine.
It covers domain configuration, the workbook schema, sessions, result freshness, exports, and resource limits.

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

Each row of `samples` is one design. The returned column is a raw measure.
The domain converts its limit violation into a normalized deficit.
A deficit at or below zero satisfies the requirement. A positive deficit violates it.
Projected variables span the design space.
Other variables, when present, are sampled inside the solution box.
Samples provide evidence. They do not prove that every unsampled design satisfies the requirements.
Call `controller.close()` after programmatic use.

## Inspect stored design rows

Pass an `XRaySampleData` record through `XRayDomain.sample_data` to use existing measurements.
The record holds design samples, performance measures, and optional physical feasibility measures.
It replaces the evaluator.
Column names bind the stored arrays to variable and quantity records.
Changing the column order therefore keeps each stored column attached to its name.

What the window shows in this mode:

- It shows **Data points: N** instead of a sample-count setting.
- Each panel shows the rows whose other coordinates lie inside the solution box.
  Panels can contain different numbers of rows.
- The panel title states the number of shown rows, including **0 points** for an empty panel.
- Selected rows use **Stored response**, and the legend uses **rejected row**.
- A positive infinite measure marks an explicit rejection. NaN remains an input error.

**Update Plot** selects and labels the stored rows again under the current limits.
It draws no new samples and calls no model.
In both modes, field edits, requirement toggles, and moved bounds remain historical until **Update Plot**.

**Optimize** trims a box on stored evidence.
It adds no growth step and makes no new model evaluation.
The outcome states how many valid and other rows remain.
Remaining nonvalid rows or a stopped trimming search produce a warning.
Regions without rows remain untested. The box does not prove validity between rows.

An optional **Stored Samples** workbook sheet opens the same mode without `--evaluator`.
The engine README describes its columns and data-construction helpers.

## Command line

Installation provides the `designopt-xray` console command, equivalent to `python -m designopt.xray`.
The command reads a Box X-Ray workbook, loads the optional evaluator selected by `--evaluator`, and opens the window.
Omit `--evaluator` when the workbook contains stored samples.
The evaluator reference has the form `MODULE:ATTRIBUTE`.
It must be importable in the running environment.
`MODULE` identifies the Python module. `ATTRIBUTE` names its evaluator function or object.

```shell
designopt-xray XRayInputCarCrash.xlsx --evaluator my_models:car_crash_evaluator
```

The option `--seed` makes projection sampling reproducible.
Without it, the application creates an unseeded random generator, as the library does.

## Evaluation and background jobs

### Start-up and completion

- By default, `create_xray_gui(..., show=True)` submits the initial work to a background worker.
- With `show=False`, it computes the initial projections synchronously. They are complete before the function returns.
- The argument `synchronous_initial` overrides this choice.
- `controller.ready`, `active_job`, and `last_error` report completion and failure.
- A running Qt event loop polls jobs automatically.
- Asynchronous calculations continue after the function returns.
  A worker thread runs model code independently within the same Python process.
- Without a running event loop, call `controller.poll_jobs()` to read worker messages and apply complete results.
- Projection progress counts completed design-variable pairs.
  An optimization is one work unit and completes only when the computation returns.
  Its progress fraction does not report intermediate iterations or evaluated rows.

### Random numbers

`rng` is a NumPy `Generator`, an integer seed, or `None`.
The controller converts it once with `numpy.random.default_rng`.
Every model computation, synchronous or in the background, draws one child seed from this random number generator (RNG).
The computation then uses a new generator from that seed.
This isolates its draws from later controller work.
A seed initializes a generator. The generator state records the current position in the sequence of random draws.
Both paths derive their generator in the same way, so one seed gives the same samples with and without a display.

### Isolation, deadline, and cancellation

- Each job evaluates a copied session on one background worker.
  The live session changes only when the controller commits the result.
- Projection jobs check cancellation between variable pairs and evaluation batches.
- An optimization job cannot stop inside the optimizer.
  Cancellation discards its result after the optimizer returns.
- `XRayResourceLimits.maximum_wall_time_seconds` of the domain sets the job deadline.
  The default is 3,600 s.
- After the deadline, the same checks stop a projection job, and the controller reports a timeout.
  An optimization reports the timeout when the optimizer returns.
  A result that arrives after the deadline is discarded.
- No check can interrupt model code that is running, so a model call that never returns keeps the job active.
- `controller.close()` waits for the worker at most until the job deadline.
  A window close event does not wait.
- A model call that is still running can delay Python process exit, because Python cannot stop a thread from outside.
- A session accepts a new controller only after the worker of its earlier controller has returned.
  This also holds after the window closed.
  Until then, `create_xray_gui` with the same session raises `RuntimeError` and changes nothing.
  The model therefore never runs in two threads at once.

### One computation at a time

Model work runs one computation at a time.
While a background job runs, the controls that change model inputs are disabled.
These public methods raise `RuntimeError` and change nothing:

- `set_solution_box`, `set_design_space`, `set_qoi_limits`, `set_qoi_active`, and `set_parameter`;
- `refresh()` with evaluation;
- `optimize()`.

The job evaluates a copy of the earlier inputs with the same model object.
A second evaluation would call that model from two threads.

### Errors and status

- Synchronous engine methods return their result or raise the model error.
- Controller `refresh()`, `optimize()`, and `save_safely()` store a recoverable failure in `last_error` instead.
- Every outcome appears in the status area.
  Errors have an `Error:` prefix and red text.
  Warnings have a `Warning:` prefix and dark orange text.
  Ordinary outcomes use black text.
- The application opens no outcome dialogs, including when the window is hidden.
- After a failed evaluation, the window keeps showing the earlier projections.
  The session also keeps them.
- `ready` ignores `last_error`.
  It reports whether the retained projections are current and drawn completely.
- After synchronous controller work without a display, check `controller.last_error`, then `controller.ready`, before you use projections.

### Render stamp and saving

- A render stamp records which projection result the figure shows.
  Every redraw invalidates the stamp first.
  The redraw sets it only when every retained projection has its own axes and the canvas finished drawing.
- The redraw draws the canvas at once, not at the next idle event.
  Matplotlib parses texts such as legend labels only while it draws.
- The axes come from `desired_pairs` at construction.
  After a pair edit, the figure cannot show the new projections.
  Create a new controller for changed pairs.
- `save()` raises write and validation errors.
  It also raises `ValueError` when the figure does not show the retained projection result, for example after a rendering failure.
  The saved images and the numeric files therefore always describe the same samples.

The `--evaluator` target imports and executes Python with the permissions of the current process.
Use only a trusted workbook and evaluator module.

## The window

The left side holds five tabs. The right side shows the projections. The lower row shows the outcome of the last operation and the commands.

| Tab | Content |
| --- | --- |
| Design Variable | One panel per variable: four fields and a range slider. From left to right, the fields are space lower, box lower, box upper, and space upper. Red text marks the design-space bounds. |
| System Parameters | One row per constant parameter. The tab appears only for a function evaluator, which is the only evaluator that receives the parameters. |
| Quantities of Interest | One panel per quantity of interest (QoI), a model output that describes or classifies a design: active status, lower and upper limits, and violation color. |
| Values from Plot | The full design and the quantities of the selected sample, its model response, and its physical feasibility. |
| PostProcessing | The save path, **Save Figure and Data**, and **Discard Optimization Result**. |

The lower row holds these controls:

- The status field shows the outcome of the last operation. The application opens no outcome dialogs.
- **Update Plot** evaluates the current inputs. **Optimize** optimizes the box.
- **Cancel** requests that a running background job stops. It is available only during a job.
- A notice states whether the inputs changed since the last plot update.
- **Points per Figure** sets the samples of each projection. An empty field selects the automatic count.

The projections use a grid of square tiles with a separate legend tile, so the legend covers no sample.
The grid scrolls when its tiles do not fit the panel.
The legend lists only the classes that some projection shows.

Each projection holds two kinds of box lines:

- The black dashed lines and the solid black box show the box of the shown samples.
- The blue dashed lines show the current box. You can drag them.

The two kinds separate when you move a bound. This shows that the samples do not describe the current box.

### Editing values

- A field applies its value when you press Enter or leave the field.
- Fields show the shortest decimal text that converts back to exactly the same number, so a field never rounds a value.
- A box bound outside its allowed interval moves to the nearest end of that interval. The status reports `Input adjusted` as a warning.
- A design-space bound that excludes part of the box also moves the box bound.
- Rejected text returns to the accepted value. The status reports `Invalid Input` as an error.
- A pointer that rests on a control shows its explanation.
- Raw-measure callables and response methods permit quantity-limit edits.
  An `evaluate` method supplies normalized deficits and controls its own conversion limits, so the limit fields are then disabled.

Dragging a blue line and moving a slider handle redraw only the box lines, so these actions stay fast with many samples.
The pointer shape shows when a press would grab a line.

Main keyboard shortcuts:

| Key | Action |
| --- | --- |
| U | Update Plot |
| O | Optimize |
| S | Save |
| Escape | Cancel |

A text field that has the focus receives letter keys first, so typing never starts a command.

### Inspect a sample

Open the **Values from Plot** tab, then click a projection to inspect the nearest sample.
On the other tabs, a press on a projection can only start a bound drag, so one press has one meaning.

The tab shows:

- all design values, with units;
- all quantity values, with units for raw measures;
- the **Model response** of the selected design, separate from its **Physical feasibility**.

Rules for the displayed values:

- Raw measures use their configured units.
  Normalized deficits are dimensionless, because their conversion removes physical units. Their values therefore carry the prefix `Deficit (dimensionless):`.
- Model response is `available` or `rejected`.
  It is `unavailable` when rejection evidence is absent.
  A positive infinite deficit means that the model rejected the design.
- Physical feasibility is `feasible` when every physical deficit is at or below zero. Otherwise it is `infeasible`.
  It is `not required` when no physical deficit column exists.
  It is `unavailable` for a model rejection or missing evidence.

Nearest-sample selection:

- It uses cached quantities and does not evaluate the model again.
- It divides coordinate differences by the design-space length of each variable before it measures distance.
  A variable with larger units therefore cannot dominate the choice.
- It requires current projection evidence and no active model job.
- Replacing projections clears the previous selected design and its quantities.
- `runtime.selected_values` exposes complete selected designs.
  `runtime.selected_quantities` exposes their raw and effective quantity arrays.
  The returned design and the design of each observer are independent copies.

### Freshness of results

- Before a replacement, an input edit makes both the retained projections and the selection historical.
- `runtime.result_configuration_status("projection")` reports the input freshness of the projections.
- A persistent notice states whether inputs changed since the last plot update.
  After a change, it directs the user to **Update Plot**.
  An unchanged opaque model carries a warning that hidden model changes cannot be checked.
  The notice stays separate from the outcome of the last operation.

### Editing, updating, and discarding

- Field edits, moved sliders, dragged bounds, and requirement toggles do not evaluate the model.
  They leave the retained evidence historical.
  Press **Update Plot** to compute projections from the edited inputs.
- In model mode, the window keeps an edit of the samples per plot, or of the pairs, that exceeds the 2,000,000 total-sample rule.
  **Update Plot** then rejects the work before any sample is drawn.
  The status area and `last_error` show the error.
  Reduce the pairs or the samples per plot, and evaluate again.
- Changes to the save path and to violation colors require no model evaluation.
- A window keeps the model or stored-data source mode that it opened with.
  Open a new controller to change the source mode.
  A rejected mode change leaves input edits unapplied.
- After optimization, editing, and refresh, **Discard optimization result** removes obsolete optimization evidence.
  It keeps the edited box and the current projections.
  Its tooltip explains this before use.
  If no result exists, the status reports `Nothing discarded` as a warning.
- Projection table exports require current projections.
  Combined archives also require any retained optimization result to be current.

## Figures and exports

The window draws each projection with `designopt.sso.plotting.plot_projection`, so it shows the sample categories of the library plots.
Axis labels use 12 points from the first draw, unless `axis_labels_options` overrides the size.

The sample categories are:

- physically infeasible samples;
- samples that violate a requirement, each in its quantity color;
- model-rejected samples;
- valid samples.

A valid design is good and physically feasible.
A good design meets every performance requirement.
The legend of the valid category reads "Good design" when the problem has no physical feasibility requirement.
The domain plot options style the categories. Model-rejected samples use `plot_options_bad`.
The requirement colors come from the violation indices that the session computed with `marker_colors_criterion`.
A redraw therefore never recolors samples.
With `marker_colors_criterion=None`, every bad sample has one common color.

`XRayController.save` creates a timestamped folder containing:

- `projections.png`, the combined projection figure with its legend tile.
- One Portable Network Graphics (PNG) image per projection axes, at 300 dots per inch (dpi) by default.
- `results.csv`, a comma-separated values (CSV) table with one row per sample.
  Its classification is `Valid`, `Bad`, `PhysicallyInfeasible`, or `Rejected`.
  A heading that starts with a formula character, such as `=`, `+`, `-`, or `@`, receives an apostrophe prefix.
  Spreadsheet programs then show it as text and do not run it as a formula.
- `data.npz`, a NumPy archive with bounds, projection samples, labels, deficits, and any retained box-optimization result.

Use `designopt.sso.xray.XRaySession.export_npz` and `export_results_table` for numeric exports without the graphical user interface (GUI).
A full repository checkout includes `PythonPort/examples/application_examples/xray_session.py` with workbook and export examples.
The application distribution does not include those scripts or workbooks.

### Controller structure

- The controller keeps the `window`, the `figure`, the projection `axes`, and the `legend_axes`.
  `window` and `figure` raise `RuntimeError` after `close()`. The other handles are then empty or `None`.
- `XRayWindow` holds the Qt controls and reports each edit through a signal. It contains no model logic.
- The controller validates each edit, installs accepted records, and chooses whether to submit new model work.
- An export-folder context owns staged files.
  It renames them into the destination when every writer finished, and it removes failures.
- The controller retains figure rendering and the selection of scientific output files.
  It creates and closes the window. This responsibility is resource ownership.

### Render policy and limits

- Pass `XRayRenderPolicy` as `render_policy` to `create_xray_gui` to set the tile size of a hidden window.
  It also sets the window and export resolutions in dots per inch (dpi).
  A shown window sets its canvas size from the available space.
- The policy validates each canvas size and resolution before drawing or saving.
  `save` checks every export image before it writes the first file.
- `last_render_plan` records the bytes of one raster buffer of the window canvas.
  A raster buffer stores image pixels before display or export.
- No panel, raster, memory, or byte limit applies.
- Model projection requests admit at most 2,000,000 total samples. Stored-data requests have no row cap.
- A canvas or export that does not fit in memory raises the Matplotlib error or `MemoryError`.

## Window design and input limits

- The window uses Qt controls and one Matplotlib canvas.
- The application evaluates on a background worker, so the window stays responsive. **Cancel** and the keyboard shortcuts control the worker.
- Fields show the shortest text that reads back as the exact stored number.
- The slider and a dragged line update the box and its fields while they move.
- The bound hit test uses the `patch_relative_width` option of the domain, with a minimum of 5 pixels, so a thin line stays usable on small axes.
  `patch_options` supplies Matplotlib properties for the bound highlight patches.
- A save writes PNG images, a CSV table, and an NPZ archive.
  The table uses CSV because the application has no workbook writer.
- The workbook reader limits untrusted input files.
  The limits are `XRayResourceLimits.maximum_sheets` (16), `maximum_theme_bytes` (1 MiB), and the shared `designopt.core.InputLimits`.
  The reader applies them before it reads worksheet data.
  They validate the input for the OpenPyXL and `defusedxml` parsing for security. They are not resource caps on the work.
- To accept a larger workbook or a longer job, pass a larger `XRayResourceLimits` or `InputLimits` value directly.
  No confirmation text or trusted destination is required.

The [engine resource limits](../../packages/designopt-sso/README.md#resource-limits-and-trust) list every limit and its default.

## Engine results and recorded evidence

The controller computes results through the engine functions `compute_projections` and `compute_optimization`.
It applies them with `commit_result`.
`commit_result` rejects a result from another domain, revision, or declared model input.
A direct domain edit during a job makes its result obsolete.
The controller then discards that result and reports it in the status.
Changing the bound domain clears old samples, so they cannot be used with a different domain.

Before combining results, projection batches validate every raw measure and deficit array.
Each array must agree across batches in its column count and element type.
Each row belongs to one design sample.
This required column-and-type layout is the output schema.

Session NPZ exports preserve these items:

- raw measures and deficits;
- normalization and range metadata;
- a versioned JavaScript Object Notation (JSON) record.

The record separates resolved operation inputs, completion details, effective work plans, and initial random number generator (RNG) states from domain defaults.
The recorded inputs and producing configuration describe how results arose. This is provenance.
Provenance cannot verify hidden state inside caller-supplied model functions.
