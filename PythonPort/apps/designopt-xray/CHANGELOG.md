# Changelog

## Unreleased

First-release summary. No version of `designopt-xray` has been released yet.
This application displays and edits Box X-Ray projections in an interactive Matplotlib window.
The `designopt.sso.xray` engine of `designopt-sso` performs the calculations. Import the application through `designopt.xray`.

- Entry points: `create_xray_gui(domain, rng=...)` returns an `XRayController`.
  The console command `designopt-xray WORKBOOK --evaluator MODULE:ATTRIBUTE` reads a Box X-Ray workbook and opens the window.
  `python -m designopt.xray` is equivalent. `--seed` makes projection sampling reproducible.
- Background jobs: one worker thread evaluates a copied session. The live session changes only when the controller commits the result.
  Projection jobs check cancellation and the job deadline between variable pairs and evaluation batches.
- Controls: sliders, buttons, checkboxes, click-and-drag bound lines, paginated editors, and keyboard shortcuts.
  Clicking a projection sample shows its full design and cached quantities without a new evaluation.
- Exports: `XRayController.save` writes the combined figure, one PNG image per projection, a CSV table, and an NPZ archive
  to a new timestamped folder. The images and the numeric files always describe the same samples.
- Rendering: `XRayRenderPolicy` sets the panel sizes and the window and export resolutions. `XRayRenderPlan` records one raster buffer size.
- Requirements: Python 3.12 to 3.14, `designopt-core[io]`, `designopt-sso`, NumPy, and Matplotlib 3.11 or later.
- Limits: the in-process worker cannot interrupt model code that is running, so a hard deadline is not enforced.
  A projection request admits at most 2,000,000 total samples. A canvas or export that does not fit in memory raises an error.
  The `--evaluator` target runs with the permissions of the current process. Use trusted workbooks and evaluator modules.

The [README](README.md) states the controller behavior, the exports, and the input limits.
