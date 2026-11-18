# Changelog

## Unreleased

- Projection look: the projections follow the shared DesignOptPy figure style.
  - Valid (good) samples are green filled circles, physically infeasible samples are red open rings, and
    model-rejected (or stored rejected) samples are dark gray open squares; before, they were gray filled circles and
    purple crosses. One common bad class, now named **Bad design**, and a requirement without a color use the shared red.
  - Each violated requirement has a filled shape with a darker edge: an upward triangle, a square, a downward triangle, a
    diamond, a cross, then a plus. Before, the thin x, +, and three-armed strokes merged into dots on a small or dense
    projection. The Quantities tab shows the same filled shapes.
  - The classes have about the same visual weight, and the Small marker size also thins the marker edges. **Auto** chooses
    Small markers when the markers would cover half of the plot area (before: all of it).
  - A projection with many samples draws its classes in up to 16 interleaved layers, so in a crowded region each
    class shows about in proportion to its sample count. Before, the valid class, drawn last, covered the others.
    Inside one layer, the valid samples lie lowest, so a region with bad designs never looks good. Every layer lies
    below the box outlines. A class with a configured `zorder`, or with a property per sample, stays in one piece.
  - The guides at the sample-box bounds are gray dotted lines behind the samples. The black box of the last plot update
    is thinner, and the dashed current box has no white gaps, so two equal boxes read as one dashed line.
  - The text of the projections and of a saved legend uses Computer Modern. The saved legend has no frame, its font is at
    most the axis-label size, its markers have one readable size also for dense projections, and every legend text
    starts with a capital letter, for example **Physically infeasible**. An entry shows the ring around a requirement
    shape of a sample that is infeasible and also bad. Its last line, smaller and gray, states what each projection
    samples and which violated requirement a bad sample shows. A saved figure shows current evidence, so its two box
    outlines lie on each other; its legend shows them once, as **Solution box of the shown samples**. The window legend
    strip also shows the combined mark, and the window explanation names the violated requirement that a bad sample
    shows. When the projections fit in one row, a saved figure puts the legend beside
    them, and a saved matrix puts it in a column at the right, instead of in a row of its own.
  - The domain plot options still override each of these defaults, one property at a time: a configured color, line
    width (also as `lw` or `linewidths`), marker, size, or `zorder` replaces only its own default.
- **Breaking:** the distribution and its console command are `designoptpy-xray`, and the import namespace is
  `designoptpy.xray`. Before, they were `designopt-xray` and `designopt.xray`. No alias keeps the old names.
- **Breaking:** plot option keys reach Matplotlib unchanged, so the window uses the exact Matplotlib keyword names of the
  domain plot options, such as `s`, `facecolors`, `markersize`, and `fontsize`. Before, the engine converted CamelCase keys
  and squared a `MarkerSize` diameter into a scatter area. The window also tests `marker` and the edge and width keys of
  `plot_options_valid` and `plot_options_bad` by their exact names.
- **Breaking:** the workbook option names are the exact `XRayDomain` field names, such as `initial_view` and
  `reuse_transposed_pair_samples`. The [SSO changelog](../../packages/designoptpy-sso/CHANGELOG.md) states the workbook rules.

First-release summary. No version of `designoptpy-xray` has been released yet.
This application displays and edits Box X-Ray projections in an interactive Qt window with Matplotlib projections.
The `designoptpy.sso.xray` engine of `designoptpy-sso` performs the calculations. Import the application through `designoptpy.xray`.

- Window: a Qt window replaces the Matplotlib widgets and the separate editor window.
  Tabs (Variables, Parameters, Quantities, Inspect, Export) hold design variables, system parameters, quantities of interest, the selected sample, and the export settings.
  Each tab has a fixed header with an explanation and the column headings. A splitter sets the width of the tabs and the projections.
  The projections use square tiles. A legend strip of Qt widgets above them stays visible while the grid scrolls; a saved figure holds the legend as a tile.
  The grid chooses its columns from the panel size, up to `maximum_number_of_plots_per_row`, which was the fixed column count before.
  **1 per row** to **N per row** fix the count, where N is the smaller of the projection count and `maximum_number_of_plots_per_row`. Header choices set the layout, the marker size (with an **Auto** size), and a single-projection view
  that fills the panel width. The header wraps on a narrow panel. **« Hide Tabs (T)** and **» Show Tabs (T)** collapse the tabs, and a narrow window starts with them hidden.
  **Show explanations** hides the explanations of the whole window.
  Moving a window no longer redraws the canvas.
  A bound drag redraws only the box lines of the projections that show the moved variable, so it stays fast with many samples.
- Matrix view: a **Matrix view** layout shows every ordered pair of design variables, with variable i on the vertical axis of row i.
  It evaluates the missing pairs in a background job, or opens without new samples when the shown projections hold every pair or its transpose.
  Another layout returns to the earlier projections. A save exports the matrix figure, with the legend in a column at its right.
  The domain option `initial_view`, with the same name in the workbook, can start the window in the matrix view.
  The status counts the projections that show the samples of their transposed pair.
- Readability: labeled design-space and solution-box rows, rendered subscripts in the controls, descriptions on the pages,
  SI tick prefixes shared by the axes and the sliders, a dashed current box over the wider black box of the last plot update,
  a marker shape per violated requirement, good-design dots with a darker edge, a gray band outside the design space,
  and **Show descriptions** and **Show sliders** for a compact Variables page.
  Labels and slider ticks stay readable while a job locks the controls. A shortened number keeps its exponent, and a shortened path keeps its end.
- Feedback: a colored notice above the projections states whether the plot shows the current inputs, with Revert Box inside it after bound edits.
  An edit followed by its reverse, for example with ↶ or Revert Box, returns the notice to "Inputs unchanged" and makes Save available again.
  Changed bound fields have an amber background and a dashed border, and a ↶ button restores the bounds of a row.
  A rejected field has a red border and an error symbol, and the status names the field and its kept value until the mark goes.
  Save is disabled, with the reason, while a save cannot succeed; the S key then states the reason. A pale layer dims the plots during a job.
  After a plot update, the status counts the valid samples inside the box. It reports durations.
- Optimization outcome: the status states the termination reason in plain words, the iteration count, the duration, and the box volume before and after.
  A model optimization that stops without convergence, for example at the iteration limit, is now a warning. Before, its status was neutral.
- Inspect: the selected sample is circled in every projection. The tab shows its class, whether each quantity meets its limits,
  and decimal-aligned values. Clear Selection and Ctrl+arrow keys select without a mouse.
  A moved bound keeps selection available until **Update Plot**, because a bound decides only where samples are drawn.
  Before, any input edit blocked selection. An edit of a parameter, a limit, or a requirement still blocks it.
- Keyboard: the range sliders accept Tab, the arrow keys, Page Up, Page Down, Home, and End. T hides or shows the tabs, and I opens Inspect.
  After keyboard use, the focused control has a 2-pixel blue ring. The focus waits on Cancel during a job.
  A bound field's context menu reverts that bound to its value at the last plot update.
  `XRayRenderPolicy.panel_inches` replaces the three earlier panel and control sizes.
  `XRayController.window` and `legend_axes` replace the widget attributes `sliders`, `buttons`, `qoi_checkboxes`, `editor_figure`, and `editors`, and `open_editor` is removed.
- Axis labels: TeX-style subscripts and superscripts render. An underscore inside a word, as in `energy_balance`, stays literal.
- Box lines: the solid black box shows the solution box at the last plot update, and the dashed box shows the current box.
- Stored-data sessions: show a read-only total row count, per-panel counts, stored-response labels,
  and truthful trimming outcomes without sampling or model calls. The window has no sample-count field then.
  Workbooks with stored rows need no `--evaluator` argument.
- Field edits, requirement toggles, and bound drags now wait for **Update Plot** in both source modes.
  Display-only changes still reuse current evidence. Axis labels default to 12 points from the first draw.
- A window rejects source-mode changes before applying any input edit. A new window can use the other source mode.

- Entry points: `create_xray_gui(domain, rng=...)` returns an `XRayController`.
  The console command `designoptpy-xray WORKBOOK --evaluator MODULE:ATTRIBUTE` reads a Box X-Ray workbook and opens the window.
  `python -m designoptpy.xray` is equivalent. `--seed` makes projection sampling reproducible.
- Background jobs: one worker thread evaluates a copied session. The live session changes only when the controller commits the result.
  Projection jobs check cancellation and the job deadline between variable pairs and evaluation batches.
- Controls: range sliders, text fields, checkboxes, color buttons, click-and-drag bound lines, and keyboard shortcuts.
  On the Inspect tab, clicking a projection shows the full design and cached quantities of the nearest sample without a new evaluation.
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
  A save no longer fails with "the export render does not have the expected pixel size" when the export size lies a rounding error
  below a whole pixel; the check now rounds as Matplotlib does.
- Rendering: `XRayRenderPolicy` sets the panel sizes and the window and export resolutions. `XRayRenderPlan` records one raster buffer size.
- Requirements: Python 3.12 to 3.14, `designoptpy-core[io]`, `designoptpy-sso`, NumPy, Matplotlib 3.11 or later, and PySide6-Essentials 6.10 or later.
- Limits: the in-process worker cannot interrupt model code that is running, so a hard deadline is not enforced.
  A projection request admits at most 2,000,000 total samples. A canvas or export that does not fit in memory raises an error.
  The `--evaluator` target runs with the permissions of the current process. Use trusted workbooks and evaluator modules.

The [README](README.md) states the controller behavior, the exports, and the input limits.

### Performance work from the audit of 2026-11-11

These entries come from the performance audit of 2026-11-11 and its update of 2026-11-13.

- One edit event, such as one pointer move of a bound drag, and one redraw now capture the inputs once and compare them once
  with each retained result. Before, the status message, the notice, the Export tab, and the Save state each captured
  and compared again, two to four times per event. The statuses do not change, because the event changes no input
  after its edit. A declared collaborator edit that bypasses the domain setters is seen at the next event.
  Commits, saves, and export checks still capture the inputs directly.
- A cancelled or timed-out optimization job now stops before its next evaluator batch. Before, the optimizer ran all
  its remaining iterations, and the job discarded the proposal afterwards. The final event type stays the same; only its
  time changes. A request during the trimming or the final steps of one iteration takes effect at the next batch or at
  the end. The window then unlocks earlier, and a closed window no longer waits for the rest of the optimization.
- After a background optimization, the controller moves the box overlays of the shown samples and starts the projection
  job, instead of rebuilding the whole figure first. The projection job redraws the figure with the new samples, as
  before. With 15 projections of 500 samples, the step between the two jobs takes 4 ms instead of 1.7 s.
- A stored-data session retains each observation once: every panel holds only the indices of its rows into one shared
  evaluation (`StoredProjectionEvaluation` of `designoptpy-sso`). The window draws a stored panel from one copy of its
  rows. The saved `data.npz` of a stored-data session uses session schema version 3: the observations and their labels are
  written once as `stored_<name>` members, and each panel as its dimensions and source row indices. The drawn points,
  classes, and counts do not change.
- Add the Update Options menu beside Samples per projection, for a model source. Its first choice, "Reuse unchanged
  projections after a bound edit", sets `XRayDomain.reuse_unchanged_projections` (default off). With it, Update Plot after
  a bound edit copies each projection whose sampling box did not change and evaluates only the other pairs; the status
  states how many projections keep the samples of the last update. The worker of a projection job now holds the retained
  projection result of the session, an immutable record, so that it can copy these pairs.
- Add the Relabel command beside Update Plot, for a model source. After a limit edit or an Apply limits toggle, it labels
  the shown samples again without a model run (`XRaySession.compute_relabeled_projections`), on the controller thread.
  The samples and the model evaluation counts stay those of the last update, and the status states this. Any other edit
  leaves the plot unchanged with a warning that Update Plot draws new samples. Update Plot does not change.
- Add the Update Options choice "Evaluate all projections in shared batches", which sets
  `XRayDomain.batch_across_pairs` (default off): Update Plot then evaluates the samples of all projections in batches that
  span projections, so a model with a notable cost per call gets fewer calls.
- The **Save** button and the S key now write the files on the background worker. Before, the window wrote every file
  before it processed the next event. Now the window renders the figure, and an export job encodes the PNG images and
  writes `results.csv` and `data.npz` from the rendered pixels and a copy of the session. The controls stay locked and
  the progress row counts the written files. `Saved to ...` and a write error in `last_error` now appear when the job
  ends, not when the click returns. Cancel cannot stop a save, and `close()` waits until its files are written.
  The job checks freshness and writes the session record against one capture of the declared inputs, taken at the
  click, so an edit of a declared model input during the write cannot reject the save or change its record, also for a
  model without `clone_configuration`, which the session copy shares.
  `XRayController.save()` stays synchronous and writes the same files. For the car-crash example (10 projections of
  1,000 samples at 300 dpi), the window is blocked for 2.2 s instead of 4.7 s; with 10,000 samples per projection,
  for 2.5 s instead of 7.6 s. The total work does not change.
- The single-projection view now sizes its canvas for one tile and shows only the chosen projection. Before, the canvas
  stacked every projection at the panel size in one column, and the view scrolled to the chosen one, so the pixel
  buffer, the kept background, and each full draw grew with the number of projections. The shown projection, its size,
  the Save state, and the saved files do not change. Tradeoff: ◀, ▶, and the mouse wheel now draw the next projection
  instead of scrolling to it. For the car-crash example (10 projections, a 919 by 591 pixel panel), the canvas holds
  0.54 instead of 5.6 megapixels, a full draw takes 0.07 s instead of 0.69 s, and a step takes 0.1 s instead of 5 ms.
  In its matrix view (20 projections), the canvas holds 0.54 instead of 11.1 megapixels, and a full draw takes 0.08 s
  instead of 1.3 s.
- New option `initial_evaluation` of `create_xray_gui` and `XRayController` (default True, the present behavior). False
  builds the window without the initial projections and submits no job, so a script that optimizes next skips one
  projection evaluation and one figure draw whose result the optimization replaces. The skipped evaluation still draws
  its child seed from `rng`, so seeded results do not change. The two X-Ray examples use it when `optimize` is true:
  the car-crash run with export calls the model on 14,000 instead of 24,000 rows, and its controller construction takes
  1.5 s instead of 2.0 s. Their seeded boxes and projections stay the same.
