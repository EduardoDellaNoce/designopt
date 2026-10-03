# Changelog

## Unreleased

- Exact-editor **Apply** submits model work to the background job service. Style and destination edits preserve cached evidence.
- Editor windows are displayed explicitly. Obsolete optimization evidence can be discarded while retaining manual bounds and current projections.
- Figures, widgets, and plot objects now belong to the typed application view state. Separate limits validate panel count, physical size, dots per inch (dpi), raster memory, and export work.
- Synchronous controller failures and recovery are documented. Engine exports retain information about their source and execution.
- The Matplotlib X-Ray application is separate from the reusable `designopt.sso` engine.
- The application provides the `designopt-xray` command and the `python -m designopt.xray` entry point.
- The application import package uses the shared `designopt.xray` namespace.
- The application depends on the consolidated `designopt[io]` library.
