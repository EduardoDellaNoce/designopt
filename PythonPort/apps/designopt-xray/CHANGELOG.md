# Changelog

## Unreleased

First-release summary. No version of `designopt-xray` has been released yet.
This application displays and edits Box X-Ray projections in an interactive Qt window with Matplotlib projections.
The `designopt.sso.xray` engine of `designopt-sso` performs the calculations. Import the application through `designopt.xray`.

- Window: a Qt window replaces the Matplotlib widgets and the separate editor window.
  Tabs hold design variables, system parameters, quantities of interest, selected values, and postprocessing.
  The projections use square tiles and one separate legend tile. Moving a window no longer redraws the canvas.
  A bound drag redraws only the box lines, so it stays fast with many samples.
  `XRayRenderPolicy.panel_inches` replaces the three earlier panel and control sizes.
  `XRayController.window` and `legend_axes` replace the widget attributes `sliders`, `buttons`, `qoi_checkboxes`, `editor_figure`, and `editors`, and `open_editor` is removed.
- Axis labels: TeX-style subscripts and superscripts render. An underscore inside a word, as in `energy_balance`, stays literal.
- Box lines: the black dashed lines and the solid black box show the box of the shown samples, and the blue dashed lines show the current box.
- Stored-data sessions: show a read-only total row count, per-panel counts, stored-response labels,
  and truthful trimming outcomes without sampling or model calls. The window has no sample-count field then.
  Workbooks with stored rows need no `--evaluator` argument.
- Field edits, requirement toggles, and bound drags now wait for **Update Plot** in both source modes.
  Display-only changes still reuse current evidence. Axis labels default to 12 points from the first draw.
- A window rejects source-mode changes before applying any input edit. A new window can use the other source mode.

- Entry points: `create_xray_gui(domain, rng=...)` returns an `XRayController`.
  The console command `designopt-xray WORKBOOK --evaluator MODULE:ATTRIBUTE` reads a Box X-Ray workbook and opens the window.
  `python -m designopt.xray` is equivalent. `--seed` makes projection sampling reproducible.
- Background jobs: one worker thread evaluates a copied session. The live session changes only when the controller commits the result.
  Projection jobs check cancellation and the job deadline between variable pairs and evaluation batches.
- Controls: range sliders, text fields, checkboxes, color buttons, click-and-drag bound lines, and keyboard shortcuts.
  On the Values from Plot tab, clicking a projection shows the full design and cached quantities of the nearest sample without a new evaluation.
  Model response and physical feasibility have separate labels. Model rejection leaves physical feasibility unavailable.
  Replacing samples clears the selected design and its displayed values.
- Status: every outcome appears in the status area. Errors start with `Error:` and use red text.
  Warnings start with `Warning:` and use dark orange text, so severity remains readable without color.
  A separate persistent notice describes input changes since the last plot update and the limits of checking hidden model state.
  Discard Optimization Result explains what it preserves in its tooltip and warns when no optimization result exists.
- Names: the accepted category uses `plot_options_valid` and `valid_options`, and retained evaluator details use `evaluation_metadata`.
  A valid design meets performance and physical feasibility requirements. Exports classify it as `Valid`.
- Exports: `XRayController.save` writes the combined figure, one PNG image per projection, a CSV table, and an NPZ archive
  to a new timestamped folder. The images and the numeric files always describe the same samples.
- Rendering: `XRayRenderPolicy` sets the panel sizes and the window and export resolutions. `XRayRenderPlan` records one raster buffer size.
- Requirements: Python 3.12 to 3.14, `designopt-core[io]`, `designopt-sso`, NumPy, Matplotlib 3.11 or later, and PySide6-Essentials 6.10 or later.
- Limits: the in-process worker cannot interrupt model code that is running, so a hard deadline is not enforced.
  A projection request admits at most 2,000,000 total samples. A canvas or export that does not fit in memory raises an error.
  The `--evaluator` target runs with the permissions of the current process. Use trusted workbooks and evaluator modules.

The [README](README.md) states the controller behavior, the exports, and the input limits.
