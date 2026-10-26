# Changelog

## Unreleased

- Performance: building or rebuilding the window controls requests one figure draw instead of one per range
  slider. Under a noninteractive canvas (Agg), a 6-variable window builds in 1.4 s instead of 2.6 s, and a control
  rebuild takes 0.55 s instead of 2.8 s. Rendered output and slider callbacks do not change. (audit relevance review
  PERF-03)

- Performance: `XRayController.save` renders the figure once at `export_dpi`. It writes that render as
  `projections.png` and crops each `plot_axis_x-*_y-*.png` image from it. Before, `projections.png` and every
  projection image rendered the whole figure again. In the `xray_session` example (10 projections at 300 dpi),
  the images took 8.2 s before; the whole save, with the table and the archive, now takes 3.0 s.
  `projections.png` is byte-identical. The crops keep their file names and sizes, but their pixels differ slightly:
  a crop starts at the nearest export pixel, while a `bbox_inches` render started at the exact fractional
  position. Anti-aliased markers and lines therefore change (mean channel difference about 4/255; about 12 % of the
  pixels change). A crop now holds exactly the pixels of the figure render. A projection whose tight bounding box
  extends outside the figure, for example a long axis label at the figure edge, keeps its own `bbox_inches` render,
  as before; so does `projections.png` under the Matplotlib setting `savefig.bbox="tight"`.
- Behavior change: the nearest-sample selection no longer records `raw_performance_deficit` and
  `raw_physical_feasibility_deficit`, because `FastForwardEvaluator` no longer predicts out-of-range rows. Measures
  and effective deficits stay. (evaluation-mapping:EM-05)
- Breaking change: `XRayRenderPolicy.plan` no longer takes `memory_limit`, `save()` no longer estimates or limits the
  export bytes, and the staged export has no combined byte check. Reason: the engine removed its memory and output
  limits, so a workload that fits in memory runs. The panel and raster limits are removed too (R2-070, below).
  (xray-projection:XRP-11)
- Breaking change: `XRayRenderPolicy` loses `maximum_panels` (default 64) and `maximum_raster_bytes` (default 256 MiB).
  `XRayRenderPolicy.plan` loses `current_raster_bytes` and no longer computes the peak estimate of three buffers plus
  the current canvas; `XRayRenderPlan` loses `memory_estimate_bytes`. `plan` validates the panel count, the
  dimensions, and the resolution, and records the panels, the size, the dpi, and the exact bytes of one red, green,
  blue, and alpha (RGBA) buffer in `raster_bytes`. Before, a window with more than 64 panels, or a canvas or export
  whose peak estimate exceeded 256 MiB, raised `ValueError`; for example, 65 pairs of 3,000 samples, which the
  2,000,000-sample rule admits, could not render. Reason: a pixel estimate is not a measured diagnostic, and the
  caps rejected such work even when it fits in memory. Tradeoff: a large window or export now allocates
  its buffers; a failing allocation raises the Matplotlib error or `MemoryError` instead of an early `ValueError`.
  (R2-070, related xray-projection:XRP-11)
- Behavior change: `XRayController.save` validates the size of every export image once, before it writes the first
  file; the per-image save step no longer repeats the check. Opening the exact-configuration editor no longer runs a
  render plan, because its fixed 11 x 5.5-inch window at the validated `render_dpi` cannot fail a size check. (R2-070)
- Behavior change: because the domain now accepts a configuration above the 2,000,000-sample rule,
  `XRayJobService.submit_projection_evaluation` rejects it with `ValueError` before it queues a job, and the controller
  shows that error in its status area and in `last_error`. Reduce the pairs or the samples
  per plot and evaluate again. (R2-061, related xray-projection:XRP-11)
- Documentation: the README records the workbook input limits (`maximum_sheets`, `maximum_theme_bytes`, and
  `designopt.core.InputLimits`) as input-security validation, not resource caps on the work. (R2-070 resolution)
- Documentation and callers: the README example and the tests import `DesignVariable`, `QuantityOfInterest`,
  `XRayDomain`, and the other X-Ray names from `designopt.sso.xray`, `DesignEvaluation` from `designopt.core`, and
  `Box` from `designopt.core.geometry`, because `designopt.sso` no longer lists them. The job service imports
  `RequirementSpace` from `designopt.core`, its only import path. The application already imported the engine from
  `designopt.sso.xray`; its behavior does not change. Its start now also imports the eager `designopt.sso` root.
  The start time does not change measurably: `import designopt.xray` takes 1.49 s with the eager root and with a
  lazy root rebuilt over the current modules (median of 9 fresh-process runs on the development machine).
- New option: `create_xray_gui(rng=...)` and `XRayController(rng=...)` accept an integer seed as well as a NumPy
  `Generator` or `None`; construction converts the value once with `numpy.random.default_rng`. The controller field
  `rng` keeps the supplied value, and its default is now `None` (a fresh generator, as before). The console command
  passes `--seed` to `create_xray_gui` unchanged, so the same seed gives the same samples as before.
- Interface (no alias): `XRayViewState` is removed. `XRayController` keeps its window state as its own attributes:
  `axes`, `sliders`, `buttons`, `qoi_checkboxes`, `editor_figure`, `editors`, and `last_error` are fields, and
  `figure` raises `RuntimeError` before construction finishes and after `close()`. `controller.view` and the
  write-only `controls`, `draggable_vertical_lines`, and `draggable_horizontal_lines` dictionaries are removed.
- Behavior change (limits): `save()` and the editor `Output` row no longer check a trusted destination, because
  `XRayResourceLimits` no longer has one. The job deadline stays; the output byte estimate and the combined byte
  check of the staged export are removed by xray-projection:XRP-11 (above).

- Correctness fix (result signal): a new controller for a session raises `RuntimeError` while the worker of an
  earlier controller of that session still runs the model, also after that window was closed. Construction raises
  before it closes or rebinds anything. Before, replacing a controller or reopening one after a native window close
  started a second model call while the earlier worker was still inside the same model object. The session registry
  holds sessions by weak references, so a dropped session releases its entry.
- Correctness fix (result signal): the figure and the exported numbers always describe the same samples. A failed
  evaluation keeps the earlier projections drawn, as the session keeps them, and shows the error in the status line.
  Every redraw invalidates a render stamp first and sets it, with the projection result that it shows, only when every
  retained projection has its own axes and the canvas finished drawing. `ready` and `save()` require a stamp for the
  session's current projection result, so a rendering failure, or a `desired_pairs` edit that the construction-time
  axes cannot show, makes `ready` False and `save()` raise `ValueError` before it writes anything. `refresh()` stores
  such a failure in `last_error`. `refresh()` now draws the canvas at once instead of at the next idle event, because
  Matplotlib parses texts such as legend labels only while it draws; an interactive window that completes a
  background job can therefore draw twice. `ready` no longer depends on `last_error`, and it compares the producing
  inputs once. Before, a failed refresh drew no samples while `save()` exported the retained rows, and a failed save
  made `ready` False and blocked sample selection. `refresh()` returns the drawn records, which are the retained ones
  after a failed evaluation.
- Behavior change (reproducibility): synchronous `refresh()` and `optimize()` draw one child seed from the controller
  generator, as background jobs do, so the same seed gives the same samples with and without a display. Seeded
  synchronous results change.
- Behavior change: the window draws each projection with `designopt.sso.plotting.plot_projection`, so the window and
  the library plots classify rows by one rule. The window draws the requirement indices that the session computed
  with `marker_colors_criterion`; a redraw no longer draws new random colors from the controller generator, and the
  `"random"` criterion now takes effect. Model-rejected samples are their own category (purple crosses, styled by
  `plot_options_bad`) instead of joining the gray physically infeasible samples. A physically infeasible sample with
  a violated requirement now also shows its violation marker. The default markers are those of `plot_projection`
  (gray circles of area 24, crosses of area 24, green dots of area 18) instead of area 9 for every class.
- Packaging: the wheel and sdist builds ignore `.gitignore` (`[tool.hatch.build] ignore-vcs = true`). The explicit
  package list defines the build inputs, so a subpackage named like an ignored folder (for example `lib/`) can no
  longer drop out of the archives silently.
- Behavior change: `designopt-xray` requires Matplotlib 3.11 or later (`matplotlib>=3.11,<4`) instead of 3.8.
  Matplotlib before 3.11 cannot draw a three-dimensional polygon collection, such as a surface, with
  `facecolor="none"`.
- Behavior change: the job deadline `maximum_wall_time_seconds` is a stop condition of the cooperative checks, not a
  timer thread. After the deadline, a projection job stops at its next check between batches or pairs and reports
  `XRayJobTimedOut`. An optimization reports the timeout when the optimizer returns. Before, a timer reported the
  timeout at the deadline while the model kept running, and new jobs were rejected until the model returned. Now the
  job stays active until the worker stops, and the worker is then free for the next job. The timeout status says that
  the result was discarded. `close()` waits for the worker at most until the deadline. `XRayJobService` takes a
  `clock` instead of `timer_factory`. `worker_diagnostics`, `XRayWorkerDiagnostics`, and `wait_for_worker` are
  removed, because a final job event now means that the worker stopped. The aliases `XRayProjectionJobResult` and
  `XRayOptimizationJobResult` are removed; use `XRayProjectionResult` and `XRayOptimizationResult`.
- Behavior change: while a background job runs, `set_solution_box`, `set_design_space`, `set_qoi_limits`,
  `set_qoi_active`, `set_parameter`, `refresh()` with evaluation, and `optimize()` raise `RuntimeError` and change
  nothing. Before, they evaluated the model on the controller thread while the worker used the same model object, and
  the job result was then discarded. `set_qoi_active` raises `TypeError` for an `active` value that is not Boolean.
  A non-finite parameter value in the editor reports the parameter record message.
- All background work starts through one controller method. A completed job result is checked against the identity
  and revision that its record holds. Plots, exports, and keyboard shortcuts are unchanged: the engine probe compared
  rendered figures, saved images, archives, tables, and job events bit for bit. The application source has 3,320
  instead of 3,579 lines.
- The README now holds the application contracts of the removed workspace page `docs/xray.md`: job cancellation and
  deadlines, controller error handling, selection status, and the window design. It links
  the designopt-sso README for the engine. The old page said that most `patch_options` are not interpreted; the
  controller applies them to the bound highlight patches.
- Document the required workbook sheet schema and optional-cell defaults.
- Report clicked-pair coordinates and named quantities with their units in selection status.
  Preserve selection data and explain controlled workbook and application test collaborators.

- Document quantity-limit refusal for evaluators that own normalized deficits and the six-variable slider page.
  Explain controller and projection workflows, evidence units, and supported learning paths without changing GUI behavior.
- Test export failures with controlled filesystem inputs and separate independent input-validation concerns.

- Explain job deadlines, actual worker return, cancellation, editor ownership, and render estimates in the application help.
  Preserve application behavior. Test seeded projections and numerical styles without fixing random draws or display formatting.

- Preserve identity hashing and weak callback ownership under the supported Matplotlib minimum.
  Retire controllers and clear obsolete selections when a replacement projection is committed.
- Return independent selections only when their producing configuration is current.
  Reject malformed samplers, paired response dtype changes, negative indices, and duplicate variable pairs before work.
- Validate automatic sample counts before allocation. Keep automatic and explicit resource policies separate.
- Move editor-record construction and staged export ownership into small helpers.
  Keep widget decisions, model work, and callback timing visible in the application entry point.

- Retire an earlier controller before reusing shared session state.
  Retained callbacks from the retired controller cannot change replacement bounds.
- Exact-editor **Apply** submits model work to the service that runs model calculations on a worker thread. Style and destination edits preserve cached evidence.
- Editor windows are displayed explicitly. Obsolete optimization evidence can be discarded while retaining manual bounds and current projections.
- Figures, widgets, and plot objects now belong to the application record that stores figures and controls. Separate limits validate panel count, physical size, dots per inch (dpi), memory for stored image pixels, and export work.
- Failures during calculations that finish before the controller method returns and recovery are documented. Engine exports retain information about their source and execution.
- The Matplotlib X-Ray application is separate from the reusable `designopt.sso` engine.
- The application provides the `designopt-xray` command and the `python -m designopt.xray` module command.
- The application import package uses the shared `designopt.xray` import name.
- Early consolidation used `designopt[io]` as an intermediate dependency.
  The current application depends on `designopt-core[io]` and `designopt-sso`.
