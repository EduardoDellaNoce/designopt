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
`projections.png`, one 300 dpi PNG per projection axes, a `results.csv`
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
