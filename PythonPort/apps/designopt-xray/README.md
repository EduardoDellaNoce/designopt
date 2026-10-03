# designopt-xray

The interactive X-Ray application shell. It keeps the completed Matplotlib controller and delegates
domain configuration, projection computation, session state, and Excel parsing to `designopt.sso.xray`.

From `PythonPort`, run `uv sync --locked --package designopt-xray --no-dev`
to install the app with core workbook support and the SSO engine. With pip,
pass `./packages/designopt-core`, `./packages/designopt-sso`, and
`./apps/designopt-xray` together before these projects are published to an index.
The `designopt` umbrella also includes this application. Verify registry
ownership and published artifacts before using a name-only index install.
The frontend can be released independently of the engine.

```python
from designopt.xray import create_xray_gui
```

Installing the distribution also provides the `designopt-xray` console script,
equivalent to `python -m designopt.xray`. It parses a Box X-Ray workbook, binds
the evaluator named by `--evaluator` (a `MODULE:ATTRIBUTE` import reference that
must be importable from the running environment), and opens the interactive
window:

```shell
designopt-xray XRayInputCarCrash.xlsx --evaluator my_models:car_crash_evaluator
```

`--seed` makes the projection generator reproducible; omitting it draws a fresh
unseeded generator, matching the library convention.

`XRayController.save` writes a timestamped folder with the combined
`projections.png`, one PNG per projection axes (300 dpi by default), a `results.csv`
per-sample table with a Good/Bad classification column, and a `data.npz`
archive (bounds, per-projection samples/labels/deficits, and any retained
box-optimization result) -- see `designopt.sso.xray.XRaySession.export_npz`
and `export_results_table` for the headless, GUI-free equivalents. For a
runnable workbook walkthrough of both, a full repository checkout
contains `PythonPort/examples/application_examples/xray_session.py`; examples and workbooks are not
included in this application artifact.

Workbook resource caps and projection-work preflight come from
`designopt.sso.xray.XRayResourceLimits`; `XRayWorkPlan` previews pairs,
evaluations, figures, memory, and output estimates before allocation, while
`XRayOptimizationWorkPlan` previews phase schedules, evaluator rows, and
optimizer-owned memory. Worker
deadlines discard late isolated results but cannot forcibly terminate arbitrary
Python callback code; new jobs are rejected until a timed-out callback returns.
The `--evaluator` target imports and executes Python code
with the current process's permissions, so both the workbook and evaluator
module must be trusted.


`create_xray_gui(..., show=True)` starts initial work asynchronously by default.
With `show=False` it completes the initial projection synchronously. Override
this with `synchronous_initial`; inspect `controller.ready`, `active_job` and
`last_error`. Interactive canvases poll automatically; headless asynchronous
callers use `controller.poll_jobs()`. Synchronous sampling advances the supplied
RNG. Background submission advances it once to reserve a child seed, then uses
an independent worker generator.

Edit opens paginated exact fields for outer/solution bounds, scalar parameters,
QoI limits/colors and sample count/output directory. Apply validates a whole row
and restores rejected values. Main keyboard shortcuts are E (edit), U (update),
O (optimize), S (save), Escape (cancel), and Left/Right (QoI/variable pages).
The editor supports Tab/Shift+Tab field navigation, Ctrl+Enter to apply a row,
Alt+D/Q/P/O to choose an editor and Escape to close. Exact fields retain
17-digit numeric precision. Nearest selection uses cached quantities without
reevaluation; complete designs and raw/effective quantity arrays are exposed
through `runtime.selected_values` and `runtime.selected_quantities`.

Numeric editor changes redraw cached geometry and submit model work to the
worker; destination-only changes require no evaluation. After optimizing,
editing and refreshing, use **Discard opt.** to remove obsolete optimizer
evidence while preserving the edited box and current projections. Projection
CSV exports require current projections; combined archives also require any
retained optimization to be current.

The controller owns figures, widgets and editor navigation in `XRayViewState`.
`XRayRenderPolicy`, accepted by `create_xray_gui`, admits panel count, physical
size, DPI and raster buffers before drawing or saving. It applies alongside
the domain's numerical resource policy.

The engine facade provides `compute_projections`, `compute_optimization`,
`commit_result` and serializable `session_record` without the application.
Results bind domain identity plus revision; changing the bound domain clears
old samples. Projection chunks validate every raw and deficit channel before
aggregation; per-call limits remain independent from total work/evidence caps.
General projection rendering can retain only projected coordinates, labels and
scores with raw arrays explicitly unavailable. Session NPZ exports preserve raw
measures, deficits, normalization/range metadata and a versioned JSON record.
That record includes resolved operation inputs, completion details, effective
work plans and initial RNG states separately from domain defaults.
This is partial native evidence; callback hidden state is unverifiable.

`controller.job_service.worker_diagnostics()` reports surviving and timed-out
callbacks independently from supervisory job completion. Closing a window can
leave a running Python callback, which can delay interpreter exit. Its late
result is discarded; diagnostics clear when it finishes. A killable process
worker is outside this thread-worker contract.
