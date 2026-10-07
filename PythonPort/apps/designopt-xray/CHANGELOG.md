# Changelog

## Unreleased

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
- The application depends on the consolidated `designopt[io]` library.
