# Changelog

## Unreleased

First-release summary. No version of `designopt-xray` has been released yet.
This application displays and edits Box X-Ray projections in an interactive Matplotlib window.
The `designopt.sso.xray` engine of `designopt-sso` performs the calculations. Import the application through `designopt.xray`.

- Stored-data sessions: show a read-only total row count, per-panel counts, stored-response labels,
  and truthful trimming outcomes without sampling or model calls. The Output editor omits sample count.
  Workbooks with stored rows need no `--evaluator` argument.
- Input edits in the exact editor, requirement toggles, and bound drags now wait for **Update plot** in both source modes.
  Display-only changes still reuse current evidence. Axis labels default to 12 points from the first draw.
- A window rejects source-mode changes before applying any input edit. A new window can use the other source mode.

- Entry points: `create_xray_gui(domain, rng=...)` returns an `XRayController`.
  The console command `designopt-xray WORKBOOK --evaluator MODULE:ATTRIBUTE` reads a Box X-Ray workbook and opens the window.
  `python -m designopt.xray` is equivalent. `--seed` makes projection sampling reproducible.
- Background jobs: one worker thread evaluates a copied session. The live session changes only when the controller commits the result.
  Projection jobs check cancellation and the job deadline between variable pairs and evaluation batches.
- Controls: sliders, buttons, checkboxes, click-and-drag bound lines, paginated editors, and keyboard shortcuts.
  Clicking a projection sample shows its full design and cached quantities without a new evaluation.
  Model response and physical feasibility have separate labels. Model rejection leaves physical feasibility unavailable.
  Replacing samples clears the selected design and its displayed values.
- Status: every outcome appears in the status area. Errors start with `Error:` and use red text.
  Warnings start with `Warning:` and use dark orange text, so severity remains readable without color.
  A separate persistent notice describes input changes since the last plot update and the limits of checking hidden model state.
  Discard optimization result explains what it preserves and warns when no optimization result exists.
- Names: the accepted category uses `plot_options_valid` and `valid_options`, and retained evaluator details use `evaluation_metadata`.
  A valid design meets performance and physical feasibility requirements. Exports classify it as `Valid`.
- Exports: `XRayController.save` writes the combined figure, one PNG image per projection, a CSV table, and an NPZ archive
  to a new timestamped folder. The images and the numeric files always describe the same samples.
- Rendering: `XRayRenderPolicy` sets the panel sizes and the window and export resolutions. `XRayRenderPlan` records one raster buffer size.
- Requirements: Python 3.12 to 3.14, `designopt-core[io]`, `designopt-sso`, NumPy, and Matplotlib 3.11 or later.
- Limits: the in-process worker cannot interrupt model code that is running, so a hard deadline is not enforced.
  A projection request admits at most 2,000,000 total samples. A canvas or export that does not fit in memory raises an error.
  The `--evaluator` target runs with the permissions of the current process. Use trusted workbooks and evaluator modules.

The [README](README.md) states the controller behavior, the exports, and the input limits.
