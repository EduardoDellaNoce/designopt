# Changes

## Unreleased

### Figure appearance (light theme and shared color roles)

- Result signal (appearance): every SVG figure now has a white background, dark text, and a
  Computer-Modern-like serif font stack, instead of the dark theme. Colors follow the color roles
  of DesignOptPy (Paul Tol "bright"): green only for good designs, red crosses only for bad
  designs, blue/cyan/yellow/purple for series, greys for references.
- Add the public `style` module: `GOOD_COLOR`, `BAD_COLOR`, `ITEM_COLORS`, `BLUE`, `CYAN`,
  `YELLOW`, `PURPLE`, `NEUTRAL_COLOR`, `PHASE_COLOR`, `FONT_FAMILY`, `item_color`, `darker_color`,
  `is_light_color`, `sequential_color`, and `diverging_color`.
- Interface change: `Series2d` gains `dashed: bool` (dashed = "before" or alternative state).
- Add `Scene3d::legend` with `SceneLegendEntry` and `SceneSymbol`; `isosurface_scene` and
  `candidate_slice_scene` fill it.
- Add `CandidateSliceData::envelope` and `CandidateSliceData::fixed_variables`;
  `candidate_slice_svg` spans and frames the queried envelope and names fixed coordinates.
- Layout: legends above the axes; nice ticks without e-notation and a shared ×10^k factor;
  4 % axis margins; color keys with nice ticks and min/max labels, stepped for integer keys.
- Equal-scale figures (truss, ellipse, surrogate, 3D scenes, and spatial views whose axis labels
  share a unit such as "(mm)") share one tick step and shrink their height to wide content;
  `PlotOptions::height` is an upper bound for them.
- Result signal (SVG text): the count note now names its items, for example
  `samples shown: N; omitted as nonfinite: M`. `SvgPlot::plotted` and `skipped` do not change.
- `heatmap_svg` and `truss_svg` draw a color key; missing heatmap cells are hatched and counted
  in the legend. `truss_svg` draws the undeformed members dashed when a displacement is given.
- `scatter_svg` shows a legend with the count per label. Rows colored `BAD_COLOR` in
  `scatter_svg_colored*` and scene points in `BAD_COLOR` are crosses.
- `surrogate_svg` uses one shared range and scale (identity line at 45 degrees).
- `population_svg` colors ranks dark (rank 0, drawn last) to light; up to eight ranks get
  one marker shape each.
- `boxes_svg` colors more than four boxes by input row, with a key.
- `intervals_svg` labels every row when space allows, shortens figures with few rows, and marks a
  missing row "interval unavailable".
- History plots and `diagnostic_svg` mark unavailable values with a triangle on the horizontal axis.
- `diagnostic_svg` labels reference lines directly, and gives several dense curves sparse markers.
- `contour_svg` and `isosurface_scene` order levels on a sequential ramp; contours carry inline
  level labels. Add `ContourData::omitted_cells`; `contour_svg` hatches these cells grey.
- `diagnostic_svg` (curves with an increasing x order) and the history plots mark an unavailable
  value with a triangle on the horizontal axis, in the series color when there are several series.
  `AsProvided` curves keep using missing records as plain line breaks.
- 3D scene labels that would overlap an earlier label are left out and counted in a note; result
  signal: `SvgPlot::plotted` of `scene3d_svg` no longer counts these left-out labels.
- Diverging keys with asymmetric limits (for example truss `response_limits = (-1, 3)`) keep zero
  grey and each sign on its own arm.
- `svg_grid` accepts panels from 100 pixels high, because fitted figures can be shorter than
  `PlotOptions::height`.
- `scatter_matrix_svg` uses one range per variable, so the panels of a matrix row or column align.
- A finite record between two missing records gets a small marker in dense histories and curves.
- `contour_svg` rejects nonfinite or reversed `omitted_cells`, and automatic axes include them.
- Tick generation ends for axes near the limit of floating-point resolution (for example
  `[1e16, 1e16 + 4]`) and for subnormal equal-scale spans.
- `Scene3d::legend` is available from Python (`Scene3d(legend=...)`, `definition["legend"]`).
- `scatter_matrix_svg` aligns panels as a matrix (row = vertical variable, column = horizontal
  variable) with outer labels only, one left margin, and one count note; panels are at least
  280 by 240 pixels.
- 3D scenes: no meaningless tick labels, an orientation triad in the left margin, Lambert
  shading, dashed references first and labels last; `truss_diagnostic_svg` member widths have a
  1.5 px display floor.

### Run folders, figure index, and default viewer

- Add the standard-library `output` module for programs that save and show their figures.
  `create_run_folder` and `create_run_folder_at` create `PARENT/NAME/YYYY-MM-DD_HH-MM-SS` in UTC,
  with the `_001`, `_002` collision suffixes of DesignOptPy.
  `write_gallery_index` writes `index.html` with every SVG file below a folder through relative links,
  in light and dark colors. `open_in_default_viewer` starts the default program without waiting and
  returns an error instead of panicking.
- Plot functions still open no window. The README states the new, explicit viewer exception.
- Change the `export_gallery` and `scientific_gallery` examples: a plain run now saves into
  `RESULTS/<example>/<timestamp>` below the current folder, writes `index.html`, and opens it.
  `--output DIRECTORY` sets the parent folder and `--no-show` skips the viewer.
  The former positional output-directory argument is removed.

### Performance work from the audit of 2026-11-11

These changes implement findings of the read-only performance audit of DesignOptRs. Entries marked "result signal" change a counter, a record, a status, or a seeded result; all other entries keep every output bit-identical.

- Merge consecutive fully accepted cells of one grid row into one rectangle of two triangles in 2D candidate slices. The filled area does not change. Result signal: `CandidateSliceData::filled_triangles` and the SVG plotted count change. The default disc slice falls from about 1.0 million to about 8,000 triangles, and its SVG from about 97 MB to 0.8 MB.
- Skip voxels whose corners all lie on one side of a level in `isosurfaces_3d`, and remove the per-tetrahedron heap allocations. Output is bit-identical.
- Format each contour level label once per segment in `contour_svg`. Output is unchanged.

- Document that staged SVG files retain owner-only permissions (0600) on Unix.
  Replacement does not preserve the previous destination's permissions.
- Add `CandidatePlotOptions::coarse_grid_stride` (default `None`, which classifies every grid node). `Some(s)` selects coarse-to-fine classification: label every s-th node and the last, refine the cells with a label change plus one cell of margin, and fill the other nodes from their coarse cell. Tradeoff: a hole, island or thin feature inside cells with equal corner labels is missed. `query_count` and `classification_batches` report the smaller actual work (for example 73,892 instead of 1,002,001 queries for a disk at the default 2D step with s = 8).

### SVG file publication

- Write SVG files through a unique temporary sibling and publish completed bytes with `tempfile`.
  Handled write or publication failures preserve the previous destination. Temporary files are removed on drop.
- Keep the existing parent-directory requirement and add no fixed output-size cap.
  Replacement changes the directory entry, including symbolic links; linked targets remain unchanged.
  This does not provide crash durability or coordinate concurrent writers.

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
