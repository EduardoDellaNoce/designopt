# Changelog

## Unreleased

- Exact-editor Apply runs model work through the background job service; styling and destination edits preserve cached evidence.
- Added explicit editor window display and discard of obsolete optimization while preserving manual bounds and current projections.
- Moved figure/widget/artist ownership to typed frontend view state and added independent panel, physical-size, DPI, raster-memory and export admission.
- Clarified synchronous controller failure/recovery contracts and retained engine export provenance.

- Separated the completed Matplotlib X-Ray application from the reusable `designopt.sso` engine.
- Added the `designopt-xray` console script and `python -m designopt.xray` entry point.
- Moved the application import package into the shared `designopt.xray` namespace.
- Updated the application to depend on the consolidated `designopt[io]` library.
