# Changelog

## Unreleased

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

- Preserve identity hashing and weak callback ownership under the supported Matplotlib 3.8 minimum.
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
