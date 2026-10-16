# Changelog

## Unreleased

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
