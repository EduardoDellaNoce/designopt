# designopt-xray

The interactive X-Ray application shell. It keeps the completed Matplotlib controller and delegates
domain configuration, projection computation, session state, and Excel parsing to `designopt.sso.xray`.

Install with `pip install designopt-xray`. This app deliberately owns no X-Ray
computation, which keeps the frontend replaceable independently of the engine.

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
runnable workbook walkthrough of both, see
`examples/xray_session.py`.
