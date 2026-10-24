# Changes

## Unreleased

### Candidate slices and display controls

- Add candidate-region slice planning and detached one-, two-, and three-dimensional geometry.
  Default to two million queried nodes and 10,000-row classification batches, with explicit uncapped options.
- Keep membership labels authoritative and document score interpolation, saddle decisions, zero-score shifts,
  fixed envelopes, and the limits of boundary-vertex evidence.
- Remove the fixed 8,192-pixel image upper bound while retaining 240-by-200 layout minima.

## 0.1.0 - 2026-10-22

- Add labeled explicit-coordinate diagnostic curves, scatter layers, envelopes, and phase/target references.
- Add inspectable bounded 1D crossings, 2D contours, and 3D isosurfaces from sampled numerical fields.
- Add native orthographic spatial scenes, ellipses, and ellipsoid/sphere meshes.
- Add bounded panel grids and paired-data scatter matrices with independent clipping.
- Add truss diagnostic overlays with area-dependent widths, response color keys, and member labels.
- Add scalar color keys for sampled heatmaps, with explicit scalar names and units.
- Document interpolation, missing-cell handling, depth-sort limits, and numerical-evidence ownership.

- Add native SVG export for samples, intervals, boxes, objective history, and sampled scalar grids.
- Add population objective projections, surrogate diagnostics, and generic truss projections.
- Add explicit category colors and solution rectangle overlays for X-Ray clients.
- Report finite plotted items and omitted nonfinite items without silent subsampling.
- Add `history_xy_svg` with explicit coordinates and increasing or nondecreasing ordering policies.
- Preserve actual history spacing and coordinate ranges across missing values, with counted line gaps.
- Keep the separate `history_svg` record-index behavior unchanged.
