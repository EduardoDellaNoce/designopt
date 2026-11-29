# Changes

## Unreleased

### Far-out coordinates stay near the canvas

- Every figure now keeps its drawn coordinates near the canvas. A data value far outside explicit or fitted axis
  limits mapped to a pixel coordinate far outside the figure, for example y = -3.3e11 px for the measure ratio 1.93e10
  of the first iterations of a 36-coordinate box run in `MeasureRatioPurity` (the main panel spans 0 to 10.85). The
  clip path hid that part, but `resvg` and `tiny-skia` compute in 32-bit floats: they gave up the dashes of such a
  line ("path dashing failed") and then panicked, so `FigureExporter::write_png` stopped the program. Now an element
  with a coordinate more than twice the larger figure side outside the canvas is clipped to the band one figure side
  around the canvas (Sutherland-Hodgman clipping). Visible lines keep their exact geometry, fills keep their area, and
  dashed lines keep their dash phase (a turn on the band edge restores the stroked length modulo the dash period).
  Markers and texts that cannot reach the band are removed. A figure without such a coordinate is byte-identical; a
  changed path is written with absolute `M`, `L`, and `Z` commands and three decimals. The pass costs one scan of the
  document: 17 ms for a 5.4 MB truss scene of 119,956 items in one release-build measurement. Each crossing of a
  segment with a band edge is computed in double-double arithmetic (about 106 significant bits: error-free two-sum and
  Dekker's two-product), because in 64-bit floats the terms of far endpoints cancel: the line y = 3x from (-1e20,
  -3e20) to (1e22, 3e22) would miss the canvas. For endpoints up to about 1e28 px, also far apart on opposite sides of
  the canvas, the visible part lies within 0.01 px of the exact line (measured: at most 4e-5 px up to 1e28); beyond
  that, the output stays finite and bounded, but its position is best effort. No written number is infinite or NaN: a
  dash correction that cannot be computed is left out. Result signal: none (`plotted` and `skipped` keep their values;
  only the SVG text of such figures changes).
- `FigureExporter::write_png` returns `Io("render PNG file {path}: the renderer panicked: {message}")` when `resvg`
  or `tiny-skia` panics, and writes no file, instead of letting the panic stop the caller. The clipping above removes
  the known cause; the error covers documents from elsewhere and other renderer defects. The panic hook still prints
  the panic message to standard error.

### Equal-scale figures keep their requested size

- A figure with one screen scale on both axes (3D views such as `scene3d_svg` and `truss_diagnostic_svg`, `truss_svg`,
  `ellipse_svg`, two-coordinate `convex_hull_svg`, `surrogate_svg`, spatial views with one unit or
  `PlotOptions::equal_aspect`, and the equal-scale panels of the composed views) is now saved at exactly
  `PlotOptions::width` x `PlotOptions::height` pixels, so it keeps its shape. Wide content keeps its scale (the width
  of the data area sets it): its lower data area is centered between the bands above and below it, with equal empty
  bands above and below. The tick labels and axis labels move with the data area; the title, method note, and legend
  stay at the top, and the count note at the bottom. Before, the canvas shrank the figure height to the content, so
  `height` was only an upper bound: a square 480 x 480 side view of a flat box was saved at 480 x 252, and with both
  ranges explicit the figure kept at least 200 pixels with blank space below the axes. Tall content is unchanged
  (centered between the margins). A figure whose content fills the requested size keeps its exact SVG. Only figures
  that cap the height of their data area (`intervals_svg` with few rows, the one-variable `candidate_slice_svg`, the
  panels of `box_history_svg`) stay lower than `height`.
- Grids: equal-scale panels of one requested size now fill their cells, so the panels of a `svg_grid` row end at one
  height, and the population stage views and the learning-progress slice grids take the requested panel height for
  each row. A row whose panels were all lowered (or, with both ranges explicit, raised to the old 200-pixel minimum)
  gets the requested panel height, so such a composed figure can change its height. In the examples, the 36-coordinate spatial truss figures of
  `application_truss_movable_node_optimization` (7 of 8 views) go from 2560 x 1795 to 2560 x 1920 pixels, and 15 of the
  18 product tiles of the three 840 x 1414 solution-space grids of `application_uav_product_family` (motor, battery,
  propeller) go from 420 x 444 to 420 x 460; the grid sizes do not change, and the count notes of a grid row now line
  up. The other figures of both runs keep their exact SVG (the run-time figures differ from run to run anyway). The
  frames of a camera turn keep one size, the requested size. Result signal: none (counts and notes do not change).

### The largest PNG scale within the raster limits

- Add `png_fitting_scale(size, scale)`, compiled in every build: `scale` when the PNG copy of a figure of `size` holds
  the raster limits (each side at most 16384 pixels, the area at most 16,777,216 pixels), else the largest multiple of
  0.01 below `scale` whose copy holds them. A 2560 x 1795 figure at scale 2 would need 18,380,800 pixels and gets 1.91
  (4890 x 3429 pixels). The result can be below 1 for a very large figure. Errors (`InvalidInput`): the scale error of
  `png_raster_size`, and `a {w}x{h} figure has no PNG copy within the raster limits at a scale of at least 0.01` for a
  zero side or a figure far larger than any figure of this crate.
- Add `SvgPlot::size()`, the figure size from the root `width` and `height` attributes. `FigureExporter::write_png`
  reads the size with it, so its error for a text that does not start with an `<svg ` element now reads `the plot is
  not a generated SVG document` (was `a PNG copy needs a generated SVG document`). `write_png` still writes exactly the
  requested scale and rejects a copy beyond the limits. Result signal: none; every figure and every PNG copy that
  `write_png` accepted stay the same.

### A 3D view laid out again keeps its figure size

- A 3D view that is laid out again with a smaller box, so that its axis names fit, now keeps the figure size of its
  first layout. Before, the canvas trimmed the empty bands above and below the smaller box, so the saved figure got
  lower than its shape: the square 480 x 480 propeller assignment views of the UAV product family example were saved
  at 480 x 449 and 480 x 470, and the product tiles of its 3D solution-space grids (420 x 444 in the first layout) at
  420 x 321 to 420 x 420 (the all-products tile of the propeller at 420 x 405 instead of 420 x 460). They now keep
  their first-layout sizes. The data area
  of the new layout now keeps the height of the first data area, and the box with the rooms for its text is centered
  in it; the scale and the text placement relative to the box do not change. The data area grows only when the text
  needs more height than a first data area that wide content made lower than its room, and at most to that room; the
  figure keeps its requested size (see "Equal-scale figures keep their requested size"). Views whose text fits keep their first layout and their exact SVG. Result signal: none (counts and notes
  do not change).

### GIF frames build on several threads

- `animation::write_gif` and `azimuth_rotation_gif` (feature `gif-export`) build, rasterize, and quantize the frames on
  several threads and write them in frame order. The new field `GifOptions::workers` sets the thread count (default
  `WorkerCount::available()`, every thread that the system reports; `WorkerCount::ONE` keeps the frame-by-frame loop
  on the calling thread). The new method `GifWriter::write_frames(count, render)` does this work for a writer;
  `write_gif` uses it. The threads take one batch of 4 frames per thread; the calling thread writes the batch, and
  the next batch starts. The written file is byte-identical for every thread count, because each frame depends only
  on its index and the renderer and the NeuQuant quantizer are deterministic. Memory holds one batch of quantized
  frames and one frame in work per thread: it grows with the thread count, not with the frame count. An export that
  fails returns the error of the first failing frame in frame order, as before; with several threads, `render` can
  run for later frames of the same batch first. Measured: the four 150-frame GIF turns of region figures in a release
  run of the movable-node truss study took 34 to 45 s each on 12 threads instead of 128 to 212 s one frame after the
  other, with byte-identical files, on a computer shared with other work (see the `designopt-examples` changelog).
  Result signal: none.
- **Breaking:** the `render` closure of `write_gif` must be `Fn(usize) -> Result<SvgPlot> + Sync` (was `FnMut`). A
  renderer that changes its own state, or that cannot be shared between threads, writes its frames through
  `GifWriter::write_frame`. A `GifOptions` literal without `..GifOptions::default()` must name `workers`.

### Room for the axis names beside a 3D box

- `scene3d_svg` and the other 3D views keep the box tick labels and axis names beside the box inside the figure. The
  room for this text came only from the text heights (58 pixels beside the box at the default sizes), but beside the
  box the text is horizontal and needs its width: in the square 480 x 480 propeller views of the UAV product family
  example, the axis name "Mass of four [g]" began about 35 pixels left of the figure edge, and in the 420-pixel panels
  of its solution-spaces grids, "Mass [g]" and "Mass of four [g]" were cut off too. The view now measures the drawn
  text with the crate's text width estimate. When the text comes closer than 8 pixels to the left or right figure
  edge, or passes the data area toward a color key, the view is laid out again: the box shrinks to the width that the
  widest data area keeps after the text on both sides, with 58 and 16 pixels of room below and above it, and the
  figure keeps its size (see "A 3D view laid out again keeps its figure size"). The new layout is drawn at exactly the scale chosen from the measured text, and that
  scale is never larger than the scale of the first layout: the box never grows, and an edge that was too short for
  ticks and a name (under 40 pixels) does not get them back. The text of the new layout is measured and checked
  again, up to three new layouts. The camera azimuth decides which edge carries each name, so the check covers both
  sides.
- When the names do not fit beside a box of 80 pixels of width, the new layout writes them more compactly, in the
  first of these stages that fits: each name with a space on two lines, broken at the space that keeps the wider line
  narrowest ("Mass of" over "four [g]"); then also the name of an axis that runs mostly vertically on the screen turned
  to read upward along its edge, like the label of a vertical 2D axis; then the same names with a box below 80 pixels,
  down to the width at which an axis would lose its ticks and name. Before, the box kept 80 pixels and long names on
  one line passed the figure edge or crossed the color key, for example in 480 x 480 and 420 x 460 truss diagnostics
  seen from the side (elevation 0). Two-line and turned names appear only in views that are laid out again.
- The box text fits only when it also lies between the top and the bottom of the figure and no axis name crosses a
  tick label of any axis or another axis name. Each text line is measured as a box: the width from the text width
  estimate, the height of one font size, turned with a turned name. An axis name whose box would cross one moves
  outward, away from the box, in 2-pixel steps until it keeps 4 pixels clear (at most 200 pixels); a name that crosses
  nothing keeps its place. The rooms below and above the box of a new layout hold the measured text (at least 58 and
  16 pixels at the default sizes, 77 below with two-line names). Before, a turned name could cover the tick labels of
  another axis (a turned "Pitch [inch]" over the tick "100" of the vertical axis in a 420 x 460 view at azimuth 55,
  elevation 45) or leave the figure at the top (a turned "Mass of all four propellers [g]" in a 480 x 480 view at
  azimuth 270, elevation 70), and the name of a floor axis that runs mostly vertically on the screen could sit on the
  tick labels of the vertical axis, for example at azimuth 60, elevation 45. With names as
  long as "Mass of all four propellers [g]" and the default text sizes, every name now lies inside the 480 x 480,
  420 x 460, 420 x 360, and 640 x 396 figures at the tested camera angles, with and without a color key, and crosses
  no tick label and no other name. A view whose first layout has a crossing name changes: the name moves.
- The edge that carries the ticks and name of an axis no longer depends on rounding: edges whose screen places differ
  by less than 1e-6 pixel tie, and the edge nearest the viewer wins, the one that a slightly higher or slightly turned
  camera would show; an edge at 45 degrees on the screen counts as horizontal also when rounding makes one side
  longer. Before, rounding could pick another edge in views such as azimuth 90 degrees, where two edges lie on one
  screen line, and in a side view (elevation 0) the names of both floor axes could sit on each other, because the
  tied edges that won put both names on one side. Result signal: none.
  A view whose text fits keeps its layout byte for byte; of the figures of `application_uav_product_family`, only
  the propeller assignment views and the motor, battery, and propeller solution-spaces grids change. Explicit
  `x_limits` or `y_limits` and the frames of `azimuth_rotation_frame` and `azimuth_rotation_gif` keep the first
  layout, so a frame of one turn keeps the scale of the others. Result signal: none (counts, notes, and colors do
  not change).

### Staged figure files retry a short Windows refusal

- `SvgPlot::write`, the PNG export, the GIF export, and `write_frame_sequence` (its backup move, its publication, and
  its restore) rename their staged file or folder through `designopt_core::retry_staged_rename` and
  `designopt_core::rename_staged`. On Windows, a rename that fails with the access-denied error or the sharing
  violation, for example while a virus scanner or the search indexer holds a new frame file open, is tried again for
  up to 1.91 s. Before, one such refusal made the export fail: a release run of `population_progress_views` once stopped
  with "publish ... genetic_algorithm_progress: Access is denied. (os error 5)". Other systems and other errors keep the
  single rename. The error text of a failed publication is unchanged. Limit: a refusal that lasts longer still fails,
  about 2 s later than before. Result signal: none.

### Golden-ratio figure shapes (breaking for struct literals of `ProgressPlotOptions`)

- Add `style::GOLDEN_RATIO` (1.6180339887), `style::FigureShape` (`Landscape`, the default, `Square`, `Portrait`;
  `as_str` and `from_name` with the DesignOptPy names `"landscape"`, `"square"`, `"portrait"`), and
  `style::figure_size(shape, column)`, the counterpart of DesignOptPy `figure_size(shape, column)`: landscape 640 x 396
  (`Full`) and 453 x 280 (`Single`) pixels, square 480 x 480 and 453 x 453, portrait 525 x 850 and 453 x 733. Add
  `PlotOptions::with_shape(shape, column)`, the default options at the size of a shape.
- `PlotOptions::default()` is now the full-width landscape size, 640 x 396 pixels (was 640 x 480). Every figure that
  takes the default size draws in a frame about 18 % lower, so its data area is shorter; the text sizes keep their
  pixel values. A 3D view or an equal-scale view should take the square size (`PlotOptions::with_shape`). Result
  signal: none (counts, notes, and colors do not change).
- The SSO metric, comparison, and batch comparison views with one or two rows of one panel each are golden landscape
  figures: 640 x 396 pixels at `Full` and 453 x 280 at `Single`, with the title, legend, and notes inside the frame
  (the legend no longer grows the figure). The data rows share the rest in proportion to their natural heights, and
  the view is built again at those heights, so the line-end names and annotations that a view spreads by pixel
  distances stay apart. A row keeps at least 60 pixels; when the text needs more room, the figure grows instead.
  `IntervalBounds` with three or more variables, `TotalTimeElapsed` (a height per stage bar), the views with more
  rows, and the views with side-by-side panels keep their row heights. The line-end names of the comparison history
  and ratio views now use the drawn row height also in a single column. Result signal: none.
- The line-end names of the SSO comparison views, of `IntervalSizeNormalized` and `ComponentMeasures`, and of the
  batch evaluation view stay inside their panel: they keep 14 pixels apart, a stack that would pass the panel top
  moves down, and one that would pass the panel bottom moves up. A golden frame reserves the height of each name
  stack in its row, under the rule of the 60-pixel floor: when the stack needs more than the frame gives, the figure
  grows and the rows keep their proportions (for example, 30 interval names give a 640 x 643 `IntervalSizeNormalized`
  view, and eight comparison runs that end at purity 1 a 640 x 466 `MeasureRatioPurity` view). A view that keeps its
  row heights (three or more rows, such as a ratio view with an axis-break strip) grows only a row that is shorter
  than its stack, to the stack height, and the figure grows by the difference. A stack that fits draws as before. On a
  logarithmic measure axis the distances are now measured in the drawn coordinate. Before, the names were spread
  only upward, so in the fitted frame eight runs that end close together put names above the image, and a tall
  stack put names below it. Result signal: none.
- A figure with a fixed height (the region-evolution and projection figures and the golden views) now scales every
  panel row in proportion to reach that height; before, only the first row changed. The one-row figures draw as
  before.
- `ProgressPlotOptions` draws its map and volume figures square: `width` and `height` default to 480 x 480 pixels
  (were 640 x 690). Add `ProgressPlotOptions::slice_width` (default 640, at least 240; error `slice_width must be at
  least 240`), the width of a slice figure, which `width` set before, so the slice grids keep their width.
  **Breaking:** struct literals need the field.
- Document the PNG copy at scale 2 (200 pixels per 100 SVG pixels, the 200 DPI raster resolution of DesignOptPy), and
  the difference to the reloadable `<name>.pickle.gz` figure files of DesignOptPy: DesignOptRs offers SVG files, frame
  sequences with a slider, GIF rotations, and the UAV `--redraw` instead.

### Smaller 3D surface figures: compact face syntax and back-face culling (breaking for struct literals)

- The scene renderer writes the shared style of a translucent surface once on its group (`fill` and `stroke` set to
  `currentColor`, the seam stroke, and the line join); each face writes only its shaded `color` and its vertices, rounded
  to 0.1 pixel and written as one move and two relative steps (`M1255.7,860.9l-1.8,-1.3 0.1,0.7z`). Opaque faces use the
  same path form with their full style. A vertex moves by at most 0.05 pixel, and shared vertices stay shared.
- Add `Triangle3d::closed_surface` and `CandidateSliceData::closed_surface`. `candidate_slice` sets the slice mark only
  when its returned 3D faces form a closed surface: every edge belongs to exactly two faces, which traverse it in opposite
  directions. The check is exact and runs after the map to physical coordinates: the crossing triangles in grid-edge
  identity (the sorted pair of grid nodes of each crossing) must form a closed surface, and no face dropped as a repeat
  of a returned face may have area and wind against it (a face is flat only when its vertices share two coordinates
  exactly, a comparison that holds at any coordinate scale). So a planar sheet, 1D or 2D slices, and a region one grid layer
  thin whose two sides round to one plane stay unmarked.
  `candidate_slice_scene`, `truss_structure_scene`, `component_evolution_scene`, and the 3D truss figure copy the mark to
  their triangles. Every other scene builder sets false. `isosurfaces_3d` now orders every triangle so that its normal
  `(p1 - p0) × (p2 - p0)` points toward the values above the level, which is outward for the region below the level. It
  decides the order exactly from the case orientation of each tetrahedron (the sign of the determinant of its integer
  corner offsets, corners below the level first), so the order holds for any finite axes and crossing fractions. Only
  the vertex order changes: the crossing coordinates, the triangle count, and the primitive-limit errors stay as before.
- Back-face culling: a translucent marked face whose outward normal points away from the viewer is not written, because
  a nearer front face of the same closed surface always covers it. The written faces of a closed surface take a
  0.8-pixel seam stroke instead of 0.4, so no triangle seam shows; the silhouette grows by 0.2 pixel. Open surfaces,
  unmarked faces, and opaque faces keep both sides. About half of the faces of a closed surface are culled (48218 of
  119880 in a measured movable-node study figure). With both changes, that static figure takes 5.4 MB instead of 16.8 MB,
  and it renders faster. The picture does not change visibly: rendered with resvg at 2560 by 1795 pixels, 538 of the
  4.6 million pixels of the drawing changed by more than 8 of 255 levels (at most 33), at surface silhouettes.
- Result signal: counts keep their meaning and only gain a count. `plotted` still counts every surface triangle. Add
  `SvgPlot::hidden_back_faces` (the culled faces; zero for figures without closed surfaces, summed by `svg_grid`). The
  scene count note adds them in parentheses, "119880 surface triangles (48218 hidden back faces not drawn)"; a figure
  with its own count note, such as the truss figures, appends "; hidden back faces not drawn: N". **Breaking:** struct
  literals of `SvgPlot`, `Triangle3d`, and `CandidateSliceData` need the new field.

### One matching rule for choice names

- The `from_name` functions of the figure choices (formats, interpreters, length units, figure columns, marker shapes,
  line patterns, history lines and renderers, palettes, layouts, stages, phases, and the other view choices) and
  `ColorChoice::Name` match under the choice-name rule of `designopt_core::choice_names`: a user-supplied name
  matches a valid name when both are equal after the ASCII letters `A` to `Z` are lowered and `_` is read as `-`;
  nothing else changes. Before, `from_name` compared exactly, and color names folded ASCII letter case only. Result
  signal: none. Every name that was accepted before selects the same choice and gives the same result; the rule only
  accepts more spellings.

### Truthful labels of the Bayesian progress views under modeled feasibility (P60; breaking for struct literals)

- Add `BayesianScoreKind` (`Acquisition`, the default, `FeasibilityWeighted`, `Feasibility`; `as_str` and `from_name` with
  the names of `designopt_point::bayesian::BayesianAcquisitionKind`) and the fields
  `BayesianAcquisitionPanel::acquisition_kind` and `BayesianHistoryRecord::acquisition_kind`. `Acquisition` keeps every
  text and mark. A frame of another kind names its score with the DesignOptPy texts (`EI × PF`, `acquisition: expected
  improvement (EI) × probability of feasibility (PF)`, `probability of` / `feasibility`, `acquisition: probability of
  feasibility (PF); no feasible observation yet`, the second line `of the previous models; dotted line: selected design`,
  and the zero-note name); the initial frame keeps its texts. Add `BayesianHistory::acquisition_series`; the history
  view draws one series per present kind with circles, diamonds, or squares, joins no two kinds, and names the
  `largest` / `search score`, the scores of the present kinds, and one legend entry per kind. **Breaking:** struct
  literals of the two records need the field. Result signal: none for runs without modeled feasibility.

### Contour overlay figure

- Add `contour_overlay_svg(layers, series, &PlotOptions)` with `ContourLayer { label, contour, color, pattern, line_width }`:
  contour segments of sampled fields drawn as labeled polylines beneath labeled `Series2d` curves and scatters, which
  follow the `diagnostic_svg` rules, on shared linear axes. The legend lists the labeled layers, then the series.
  The layer lines and their legend keys keep the exact layer color; a light color is not darkened, as DesignOptPy draws
  its contour lines.
  `plotted` and `skipped` count the series records only, because a contour segment is derived geometry, not a record;
  the segment endpoints, omitted cells, and series records together must fit `max_points`. It rejects a line width
  outside `(0, 32]`, nonfinite segments, more than 64 layers and series, and a scale that is not linear. One screen
  scale follows `PlotOptions::equal_aspect` or the shared-unit rule of the spatial views. The point-optimization
  lessons of `designopt-examples` draw their search paths with it. No binding exposes it yet.
  `diagnostic_svg` and `contour_svg` draw as before. Result signal: none.
- `style::FIELD_LINE_COLOR` (`#A3AEBA`, the grey of the dashboard contour lines and the DesignOptPy
  `FIELD_LINE_COLOR`) is now public, so a lesson can key its objective contours with it.
### Truss figures with solution-space layers

- Add `TrussRegionLayer { label, color, opacity, boxes, slices }`, `truss_structure_with_regions_svg(data, style,
  layers, options)`, and `truss_structure_scene(data, style, layers)`. A layer holds, per movable node, a box or a
  precomputed region slice in the coordinates of that node. The 2D figure draws the slices (filled triangles inside one
  translucent group) and the box outlines (2.8 pixels) after the wall and below the trusses; the 3D figure adds slice
  triangles without edge lines and twelve edges per box. Each labeled layer adds one legend entry. `plotted` adds the
  slice triangles and the box outlines, and the count note ends with "; region layers: k". Invalid layers (incomplete
  movable rows, the good or bad color, an opacity outside [0, 1], counts other than one per movable node, nonfinite
  geometry, too many primitives) are input errors before drawing. `truss_structure_scene` returns the scene for other
  cameras, such as the frames of `azimuth_rotation_frame`; it rejects `show_supports`. The DesignOptPy movable-node
  truss figure draws the same layers.
- `truss_structure_svg` now delegates to `truss_structure_with_regions_svg` with no layer. Its signature and output do
  not change. Result signal: none.
- The Python interface (the `designoptrs` package) does not expose the three new items; no binding package follows
  this wave.
### Component product mesh

- Add `component_product_mesh(xy_samples, xy_inside, z_samples, z_inside)` and `ComponentProductMesh`: the display
  surface of an xy component region times a z component interval, built from the definition samples of the two
  candidate regions. It extrudes the accepted xy samples between the smallest and the largest accepted z value and
  closes a solid with the outward triangles of a prism over their monotone-chain convex hull (bottom cap, top cap,
  side walls). `projection_defined` keeps one independent flag per component, `has_definition()` derives from it,
  and `product_dimension` reports a point, line, plane, or solid (0 to 3), or `None` without a definition or after
  an overflowed orientation value (coordinates above about `1e153`). The orientation test has no tolerance. A sample
  matrix with the wrong column count or a nonfinite value, and a label count that differs from the row count, are
  input errors. DesignOptPy `designoptpy.sso.plotting.component_product_mesh` gives the same output (tested against
  its reference vectors, exactly). The surface is a sample envelope for display: it does not certify that a design
  inside it is good, and for a nonconvex region it can cover more than the region.
### Saved figure formats and PNG copies

- Add `FigureFormat` (`Svg`, the default, `Png`, `Pdf`; `ALL`, `as_str`, `from_name` with the exact DesignOptPy names
  `svg`, `png`, and `pdf`, and `is_available`). It is always compiled, so run options can parse the names in every
  build. `is_available` is true for SVG, true for PNG with the feature `figure-export`, and false for PDF.
- Add the optional feature `figure-export` (`["dep:resvg"]`, the `resvg` 0.50 entry of `gif-export`; no new crate and
  no lock change) and `FigureExporter` (`new`, `font_faces`, `write_png`; `Debug` prints the font-face count):
  `write_png(&plot, path, scale)` rasterizes an SVG figure on white at `scale` raster pixels per SVG pixel (finite in
  `(0, 8]`, else "png scale must be finite in (0, 8]"), with the raster limits of the GIF frames, and publishes the
  PNG through a temporary sibling and a rename. Parse, encoding, and file failures are `Io` errors that name the path.
  Text uses the system fonts, loaded once per exporter.
- No PDF writer: no released `svg2pdf` reads the `usvg` 0.50 tree of `resvg` 0.50 (the newest, 0.13, reads `usvg`
  0.45), and a second rendering stack would load a second font database and could lay out the text of the PNG and
  the PDF of one figure differently. `FigureFormat::Pdf` stays a known name that no build writes. DesignOptPy writes
  PDF copies.
- Add `png_raster_size(size, scale)`, compiled in every build: the raster size `[ceil(width * scale),
  ceil(height * scale)]` of a PNG copy, or the `InvalidInput` error of `write_png` for a scale outside `(0, 8]` or a
  copy beyond the raster limits (each side at most 16384, the area at most 16,777,216 pixels). `write_png` checks
  each figure with it. Add `svg_grid_size(panel, panels, columns, title_font_size)`, the size of the figure that
  `svg_grid_with_title` composes, with its errors; `svg_grid_with_title` takes its size from it. Together they let a
  program reject a figure size before a long computation draws the figure. Result signal: none; every figure, size,
  and message stays the same.
- The test `figure_export` runs only with the feature (`required-features`), as the GIF tests do:
  `cargo test -p designopt-plotting --features figure-export`. Result signal: none; the default build does not change.

### Truss figure field names

- **Breaking.** `TrussData` fields take the DesignOptPy names: `nodes` -> `node_positions`, `members` -> `connectivity`,
  `areas` -> `cross_section_areas`, `responses` -> `element_response`, and `displacement` -> `node_displacements`.
  `TrussPlotOptions` fields: `min_line_width` -> `minimum_linewidth`, `max_line_width` -> `maximum_linewidth`, and
  `member_numbers` -> `show_bar_numbers`. No alias. `TrussDeformationOptions` already used the new names. Results do not change.

### Geometry overlays, histograms, and titled grids

- Add `overlay_svg(layers, &OverlayOptions, &PlotOptions)` with `OverlayLayer`, `OverlayGeometry` (`Polygon`,
  `Polyline`, `Markers`), and `OverlayOptions { integer_x_ticks }`: layers of 2D geometry on shared linear axes in input
  order, with a legend entry per labeled layer (also for a layer without points) and dashes that scale with the line
  width. It rejects a fill opacity outside `[0, 1]`, a width or marker size outside `(0, 32]`, more than 64 labeled
  layers, more points than `max_points`, and a scale that is not linear. A polygon with a nonfinite vertex is omitted
  whole and counted in `skipped`.
- Add `histogram_counts(values, bins)` and `histogram_svg(values, bins, markers, &PlotOptions)` with `HistogramBins`
  (`Auto`, `Equal(k)`, `Integers`), `HistogramCounts`, and `HistogramMarker`: the bin edges and counts of
  `numpy.histogram` (tested against reference vectors written with NumPy) and their bar figure with labeled vertical
  marker lines, or the note `No finite results` without a finite value. `Integers` rejects a value that is not an
  integer ("integer bins need integer values") or a magnitude of 2^52 or more, where the half-integer edges are not
  exact. Equal-width edges that coincide in floating point are an input error, as in `numpy.histogram` (for example
  one value at 1e16 in one bin, where `v - 0.5` and `v + 0.5` round to `v`), so no bin has zero width.
- Add `svg_grid_with_title(plots, columns, title, title_font_size)`: the `svg_grid` composition with a title centered
  above it, at `title_font_size` pixels (finite and positive, else "font sizes must be finite and positive") in a band
  of `title_font_size + 16` pixels. Pass 18, the default title size of `PlotOptions`, for panels with the default text
  sizes, or the title size of panels that scale their text. `svg_grid` delegates with an empty title and 18, so its
  output does not change. Result signal: none.

### Evolution series legends and projection figure styles

- Visible change: a series legend of `component_evolution_svg` and `component_evolution_scene`
  (`EvolutionLegend::states` is `Some`) names the region before trimming with one key, "region before trimming". The
  grown state of exploration iterations and the before-trim state of consolidation iterations share it, at the
  place of the first of them, with the style of the first of them that the panel draws. Before, a series that holds
  both phases listed "region after growth\n(before trimming)" and "region before trimming" as two keys for one
  region. A separate figure keeps "region after growth\n(before trimming)" in exploration. DesignOptPy names the
  series key the same way.
- Visible change: a one-coordinate legend of `component_evolution_svg` lists only the sample classes, also in a
  series, because the rows of the panel name the region states. Before, it also listed the region keys.
- Add `component_evolution_legend_height(panel, legend, options)`: the height in pixels of the legend rows of
  `component_evolution_svg`, title lines included, from the layout code of the renderer; zero without a legend. A
  figure that is higher by this value keeps the data height of the same figure without a legend. It returns the
  input errors of `component_evolution_svg`. Result signal: none.
- Visible change: a plus or cross of `projection_svg` takes the face paint, as Matplotlib draws these markers in the
  face color only. With `MarkerOptions::filled` `Some(false)` (no face), it draws nothing, in the plot and in the
  legend key, also when the layer has a color; the legend text and the counts stay. Otherwise it draws in the layer
  color with `edge_width` or the layer width. Before, it drew its strokes in the layer color as the outline of an
  open mark. The open default layers keep visible strokes when a caller sets only `shape`.
- Add `MarkerOptions::outline: Option<bool>` (default `None`, no change). `Some(false)` draws no outline around a
  fillable shape for any `edge_width`, as the Matplotlib `edgecolors="none"`; `Some(true)` draws an outline in the
  layer color, of `edge_width` or the layer width, also around a filled shape. Stroke shapes ignore it.
- **Breaking:** `LineOptions::width` is now in points, as `MarkerOptions::area` and `edge_width` already are;
  `projection_svg` draws `width * 100/72` pixels. Visible change: the default guides are 1.2 points (1.67 pixels,
  before 1.2 pixels), the default solution box 1.8 points (2.5 pixels, before 1.8) on a 3.6-point (5-pixel, before
  3.6) white under-stroke, and a replaced box style 2 points (2.78 pixels, before 2), the DesignOptPy widths at the
  100 pixels per inch of the figure. Dash lengths stay multiples of the drawn width.
- Add `TextOptions { font_size, color }` and `LegendOptions { font_size }`, and the fields
  `ProjectionStyle::axis_label_options` (the DesignOptPy keyword) and `ProjectionStyle::legend_options` (default
  all `None`, no change: the axis labels keep 15/16 of `PlotOptions::label_font_size` and the legend entries
  `PlotOptions::legend_font_size`). A set size in points draws `font_size * 100/72` pixels in place of the
  `PlotOptions` size: the axis-label size and color apply to both axis labels, and the legend size applies to the
  entry texts, with legend rows 1.5 times that size high. A size that is not finite and positive is an input error
  ("font sizes must be finite and positive").

### Batch figures

- Add the module `batch`: `batch_comparison_svgs(runs, box_run, scale, options)` draws
  `PerformanceComparison-Evaluations`, `PerformanceComparison-Cost` (only with more than one distinct total), and
  `PerformanceComparisonFinal` of the drawn runs of an SSO batch (`BatchFigureRun`, the P20 `SsoRunHistory`) and an
  optional box run; `batch_sensitivity_svg(view, scale, options)` draws one one-option sensitivity view
  (`SensitivityView`, `SensitivityPoint`) with `option <name> (executed)` or `(declared)` on its axis.
  `BatchMeasureScale` (`default`, `relative`) holds the measure divisor, labels, notes, and guide, and
  `BatchViewOptions` the width class and record cap. The views follow DesignOptPy `plot_batch_box_metrics` and
  `plot_batch_component_metrics`: reference, box, colored, and context roles, open markers below purity 1, the
  non-dominated front with every exactly tied run, the purity-1 front, the axis break and logarithmic rules of the SSO
  comparison views, and one clipping tolerance (relative `1e-9`, absolute `1e-12`) for the line and the marks of a
  clipped growth rate. The README lists the adaptations.
- Add `batch::export_component(name)`, the portable export folder name of DesignOptPy `_export_component`; it hashes
  long names with `designopt_core::sha256_hex`. Add `batch::identifier(text)`, the figure text of a case ID.
- The SSO comparison views now share their history scale rule (`history_scale`) with the batch views. Result signal:
  none; every SSO comparison view keeps its output, except one fix: a logarithmic history axis whose upper limit
  (1.3 times the largest value) would exceed the largest `f64` value now ends at the largest value. Before, the
  infinite limit gave a default range of one decade, which hid the values above it although they counted as plotted.
- The logarithmic axes of the batch views compute their margin from a difference of logarithms, so two values whose
  ratio exceeds the `f64` range (for example `1e-200` and `1e200`) keep their places on the axis. A widened limit that
  no positive finite `f64` holds stays at the extreme value of its side.

### SSO, evolution, box, and projection figures

- Add `sso_metric_views(history, options)`, the single-run views of an SSO run history (`TotalMeasure`,
  `IntervalSizeNormalized` or `ComponentMeasures`, `IntervalBounds`, `GrowthRate`, `NumberLabelSamplePoints`,
  `TotalMeasureRelativeChange`, `NormalizedMeasureSample`, `PaddingRatio`, `TimeElapsed`, `CumulativeTimeElapsed`,
  `TotalTimeElapsed`), with the skip rules of DesignOptPy `plot_box_metrics` and `plot_component_metrics`.
  `SsoMetricOptions` holds `target_accepted_fraction` (checked against the run's own target), `reference_measure`,
  `reference_label`, `column`, and `max_points`. A run without iterations gives no view.
- Add the plain input types `SsoRunHistory`, `SsoRunKind`, `SsoPhase`, `GrowthTarget`, `SsoStage`, `StageTimeSeries`,
  `SsoBoxBounds`, the stage tables `BOX_TIME_STAGES` and `COMPONENT_TIME_STAGES`, and `NamedPlot { name, plot }`.
  The box table names the trimming-order and leanness stages, which box runs time; DesignOptPy adds them to its box
  table in the same wave. A misaligned series or a stage or field of the other run kind is an input error.
- Add `sso_comparison_views(box_runs, component_runs, options)`, the nine comparison views of DesignOptPy
  `plot_sso_comparison_box_component_metrics`, with per-run style fields (`SsoComparisonRun`), method blocks above
  four runs, the logarithmic-scale rule, the axis break of start peaks (the NumPy linear percentile, so break values
  agree), open end markers, and `ComparisonFinal`. `SsoComparisonOptions` holds `column` and `max_points`. When no
  run has an iteration, it returns no view after its validation. A logarithmic axis starts below the smallest
  positive value, so a run that starts at zero keeps its positive values on the axis. The grey band of the other
  method follows the drawn line segments of its runs and leaves an iteration open that none of them records.
- A dense (more than 40 iterations) step area of the single-run views ends at an unavailable value, so the fill
  leaves a gap there instead of joining its neighbors.
- Add `style::FigureColumn` (`Full`, 640 pixels; `Single`, 453 pixels with heights scaled by 453/640) and
  `style::MarkerShape` with 15 named glyphs (`as_str`, `from_name`). Every filled glyph of one radius encloses the area
  of the circle of that radius.
- Add `component_evolution_svg` and `component_evolution_scene`, the region-state evolution figures of one component
  and iteration (`EvolutionPanel`, `EvolutionRegion`, `RegionState`, `RegionStyle`, `EvolutionSampleClass`,
  `EvolutionLegend`). They draw supplied slices and classes only. Two coordinates draw a square data area over the
  panel limits; the scene of three coordinates sets `axis_limits` to the panel limits, so its box spans the
  design-space ranges, and `title` to the panel title. The scene legend writes each line of the legend title as one
  entry, so a title with line breaks fits a narrow panel. `RegionState::label` gives the legend label of a state.
  The labels of the grown region and of the samples excluded by another component, and the merged keys of a single
  figure, take two lines, as DesignOptPy breaks them, so no legend line leaves a series panel (305 pixels for two
  coordinates, 380 for three).
- A line break in a legend label starts a new line of that entry in every figure legend and scene legend. The
  legend row grows by one row per line, and the key sits at the middle of the lines. Labels without a line break and
  abbreviated labels keep their current output.
- Interface change: `Scene3d` gains `axis_limits: Option<[[f64; 2]; 3]>`, a finite, ordered range per coordinate
  that the box axes of `scene3d_svg` cover together with the data. `None` (the default) keeps the current output;
  other limits are an input error ("scene axis limits must be finite and ordered").
- Interface change: `Scene3d` gains `title: String`, which `scene3d_svg` writes as the plot title. Empty (the default)
  keeps the current output. A scene title together with a nonempty `PlotOptions::title` is an input error ("set the
  plot title in Scene3d::title or in PlotOptions::title, not both"), because a figure has one title line.
- Add `box_scene(lower, upper, dimensions, style)` and `BoxSceneStyle`, the twelve edges and, with an opacity above
  zero, the six faces of a three-dimensional box, as DesignOptPy `plot_box` draws them.
- Add `projection_svg(data, style, options)` with `ProjectionData`, `ProjectionStyle`, `MarkerOptions`, and
  `LineOptions`: the layered projection figure of DesignOptPy `plot_projection` with requirement palettes and labels,
  rejected color, marker and line overrides, interval guides, and the solution box. The legend counts the rows of
  each layer.
- `MarkerOptions` has `area` (the scatter size `s` in square points; it replaces the density-scaled layer area),
  `edge_width` (the outline width in points, without the 0.6 pixel minimum of the default; a filled shape then draws
  an outline in its own color), and `opacity`. `LineOptions` has `opacity`. Each opacity lies in `[0, 1]` and also
  fades the legend key. Unset fields keep the current output; invalid values are input errors. An open shape or a
  stroke shape (plus, cross) with an `edge_width` of zero draws nothing, in the plot and in the legend key, as
  Matplotlib draws a mark without face color and line width; it draws no white shape over the marks below it. The
  legend text and the `plotted` and `skipped` counts stay.
- Number text of the SSO views: three significant digits, and values from 999.5 to below 10 000 as whole numbers
  (`1230`, `1000`), never in e notation.
- Documentation: the open-triangle mark of a missing value holds for the generic history and curve figures; the SSO,
  evolution, and projection views use an open upward triangle as a data marker and draw no gap mark. The crate
  documents the logarithmic axes and the axis break of the SSO views.
- Result signal: none. Existing figures keep their output.
- Add `serde_json` (with `float_roundtrip`) as a development dependency for the reference-vector tests.

### Population stage views and Bayesian progress frames

- Add `population_stage_svg(history, frame, contour, options, plot)` and `population_stage_data`,
  the stage views of differential evolution, genetic algorithms, and particle swarms (a port of the
  DesignOptPy `plot_population_progress` stage figures). Records borrow the arrays of a result
  (`PopulationStageHistory`, `PopulationStageRecord`); `PopulationStageOptions` holds the variable
  names, bound or observed limits, grid, legends, particle-swarm grid sizes, and `selected_pairs`
  (`Option<Vec<[usize; 2]>>`, the DesignOptPy name and validation message). The views trace one
  decision with rings and links, join at most `MAX_CONNECTED_GROUPS` decisions per panel, count
  survivors in the legend and stacked designs in a note (`STACK_TOLERANCE`), and zoom a converged
  population in the static view. `frame: Some(k)` gives animation frames of one size, with absent
  legend entries faded. `population_stage_data` returns the drawn geometry for inspection. Result
  signal: none; these are new figures.
- Add `bayesian_frame_svg(frame, options, plot)`, one progress frame of a one-variable Bayesian optimization (the
  DesignOptPy `plot_bayesian_progress_1d` frame): `BayesianFrame` (grid, mean, standard deviation, objective
  `BayesianCurve`, earlier and new designs), `BayesianAcquisitionPanel` (name, abbreviation, values, and an optional
  `AcquisitionZeroTest`), and `BayesianFigureOptions::include_legend` (default true). The upper panel shades the 95 %
  band `mean ± 1.96 σ`; the lower panel draws the acquisition of the previous model on `[0, 1.05 max]`, or a note when
  the frame is the initial one or the acquisition is at most `1e-12` times the scale of the zero test.
  The initial and the iteration frames of one `PlotOptions` have one size. Omitted (nonfinite) curve points and
  designs do not set the vertical range, and a band edge that overflows to an infinity is an input error.
  `BayesianFrame::interval_95`, `BayesianAcquisitionPanel::is_numerically_zero`, and `upper_limit` return the drawn
  decisions. Result signal: none; this is a new figure.
- Add `bayesian_history_svg(history, options, plot)`, the scalar history of a Bayesian run of any dimension (the
  DesignOptPy `plot_bayesian_history` view), from a `BayesianHistory` (`initial_objective_value: Option<f64>`,
  `BayesianHistoryRecord` values with `iteration`, `objective_value`, and `predicted_improvement`, and
  `n_iterations`). The upper panel draws the best objective as a step line, on the logarithmic axis of
  `AxisScale::Log` exactly when `BayesianHistory::objective_axis_is_logarithmic` holds (the DesignOptPy wide-range
  rule); the lower panel draws the largest acquisition value of each record from 0 upward, or the note `no retained
  acquisition iteration`. Lines join only neighbors one iteration apart with finite values
  (`BayesianHistory::segments`), so retention gaps break both lines, and a record without candidate scores breaks only
  the acquisition line. The title names the retained and completed iteration counts. `objective_points` and
  `acquisition_points` return the drawn points. The view chooses its own scales, so a `plot.x_scale` or `plot.y_scale`
  that is not linear is an input error. It needs no model. Result signal: none; this is a new figure.
- The rustdoc of `bayesian_frame_svg` and `population_stage_svg` now names the input error for a `plot.x_scale` or
  `plot.y_scale` that is not linear, which both figures already returned.
- Add the internal marker shapes plus and star and an open marker drawing (outline, width, dash) for
  the stage views. Existing figures are unchanged.
- Add `serde_json` (with `float_roundtrip`) as a dev-dependency, so the tests read the reference
  vectors of DesignOptPy in `tests/data/reference-vectors` (source note in
  `tests/data/SOURCE-LICENSE.txt`).

### Point-optimization result views

- Add `point_optimization_results_svg(data, style, options) -> PointResultFigure`, the result dashboard of one
  point-optimization run (port of DesignOptPy `plot_point_optimization_results`). It takes plain data
  (`PointResultData` with `PointHistoryData`, an optional `LandscapeData` of a two-variable result, and an optional
  `GradientArrow`) and `PointResultPlotOptions` (DesignOptPy names and defaults; `SubplotStructure` and `ContourLevels`
  with `as_str` and `from_name` for the layout). Panels, in DesignOptPy order: design and objective histories, optional
  normalized and per-variable panels, the objective contour (cell-wise field at quantile levels with a banded key that names
  quantiles only when the quantile rule set the levels, constraint boundaries, hatched infeasible region, path, and
  schematic gradient arrow), and the surface. `PointResultFigure::panels` lists the drawn `ResultPanel` values; the counts
  sum the panel counts. The function calls no model.
- Add `pareto_archive_svg(data, style, options)`, the Pareto archive view (port of DesignOptPy
  `plot_point_multiobjective_optimization_results`): the archive front sorted stably by the first objective, rings for final
  members that equal no archive row, the archive designs in the same first-objective colors with a color key, and the
  panel heading with the projection, the fitted-axes note, and the magnification of a narrow axis. With
  `use_design_space_as_axis_limits`, an infinite bound of a displayed design coordinate is an input error.
- The `show_*` switches hide supplied data, as in DesignOptPy: `show_contour` and `show_surface` hide the landscape
  objective, `show_constraints: false` hides the residual matrices, and `show_population: false` hides the population.
  Hidden data is checked, but it is not drawn or counted.
- Interface change: `PointResultPlotOptions::line_type` and `ParetoArchivePlotOptions::line_type` change from
  `HistoryLine` to `HistoryRenderer` (default `Line`, which draws as `HistoryLine::Straight` did), so the views take the
  six DesignOptPy renderers `line`, `stairs`, `stem`, `semilogx`, `semilogy`, and `loglog`. Write `HistoryRenderer::Line`
  for `HistoryLine::Straight` and `HistoryRenderer::Stairs` for `HistoryLine::Step`.
- The dashboard and the Pareto view adopt the logarithmic axes and the stem line of `designopt-plotting`. The renderer
  sets the scales of the history panels and of the Pareto objective panel only; the contour, surface, and design panels
  keep linear axes, as in DesignOptPy. With `line` or `stairs`, the dashboard objective panel takes a logarithmic axis
  by `AxisScale::log_if_wide` (the DesignOptPy rule); the linear-axis note "positive values span more than two decades;
  a linear axis compresses late progress" is gone. A record that a logarithmic axis cannot place (the initial row at
  iteration 0, or a value at or below zero) is omitted, counted in `skipped`, and named in the count note, where
  Matplotlib clips it at a false height. A fixed range with a limit at or below zero (the normalized range, display
  limits, the shared difference range) gives way to the automatic logarithmic range. Both views now reject a caller
  `PlotOptions::x_scale` or `y_scale` that is not linear, because each panel chooses its own scale. Result signal: with
  the default `line` renderer, a positive objective history that spans more than two decades now has a logarithmic
  axis instead of the note; the counts of the other existing figures are unchanged.
- Interface change: `PointResultPlotOptions` gains `pairwise_projections` (default false), `selected_pairs` (default
  `None`), and `maximum_history_ticks` (default `None`), and `ResultPanel` gains `Pairwise([usize; 2])` (`as_str`
  `"pairwise"`); an exhaustive `match` on `ResultPanel` needs the new arm. The defaults draw the dashboard as before.
  `pairwise_projections` adds one projection panel per pair (`selected_pairs` in its order and orientation, or every
  `[i, j]` with `i < j`) after the per-variable panels: the recorded path with start and final markers and the designs
  colored by their recorded scalar on one shared range, with a key "recorded {scalar_name}" per panel. A constant scalar
  widens that range by 0.5 on each side, or by 10 % of its magnitude where 0.5 rounds away (from about `4.5e15`), so the
  key keeps a span. Messages:
  "selected_pairs requires pairwise_projections", "pairwise projections require at least two design variables", and the
  shared "selected_pairs must contain distinct valid zero-based coordinate pairs" (also for an empty selection). The
  population stage views and the dashboard now call one crate-private pair check. `maximum_history_ticks: Some(m)`
  (`m >= 2`, else "maximum_history_ticks must be at least two") places the iteration ticks of every history panel at
  retained iteration numbers, the DesignOptPy `_history_ticks` rule (both ends kept, halves rounded up), drawn without
  thinning; a tick at 0 has no position on a logarithmic iteration axis. DesignOptPy counterparts: the keywords of
  `plot_point_optimization_results` with the same names. Result signal: none with the defaults.
- Add `design_variable_summaries_svg(history, style, options) -> Vec<SvgPlot>` with `DesignHistoryData` (iterations,
  designs, and bounds) and `DesignVariableSummaryPlotOptions` (`design_variable_names`, `use_design_space_as_axis_limits`
  default true, `line_type`, `maximum_history_ticks`): one figure per design variable with the value, final-minus-current,
  and normalized histories stacked on one iteration axis, the value and difference panels on one shared range (port of
  DesignOptPy `plot_point_design_variable_summaries`). With `PlotOptions::title`, the first panel has the title and the
  two lower panels keep an empty band of its height, so the value and difference panels keep one screen scale and tick
  set. Result signal: none; this is a new figure.
- Add `scalarized_objectives_svg(data, style, options)` with `ScalarizedObjectiveData` (iterations, raw objective rows,
  recorded scalars) and `ScalarizedObjectivePlotOptions` (`objective_value_names`, `scalar_name` default
  `"scalar objective"`, `line_type`, `fit_objective_axis_limits` default false): the raw objective columns of a scalarized
  run (port of DesignOptPy `plot_point_scalarized_objective_results`). A `k` by `k` matrix of raw histories and projections
  colored by the recorded scalar (one key per projection on one shared range, widened for a constant scalar as in the
  dashboard pairwise panels), the final-minus-current panels ("final value unavailable" without a final value), and the
  normalized columns. `+inf` is an unavailable value (a gap); NaN, `-inf`, a
  finite magnitude above `1e307` (the DesignOptPy limit, which keeps the differences finite), fewer than two or more than
  seven columns (the 64-panel grid limit), and a name count other than the column count are input errors. Normalization
  uses an exact power-of-two pre-scaling (scaled normalization), so wide and sub-normal ranges keep their values. A
  projection marks only designs with a finite recorded scalar and two available values, its end markers included.
  Result signal: none; this is a new figure.
- Add `serde_json` (with `float_roundtrip`) as a dev-dependency for the reference vectors in
  `tests/data/reference-vectors`, generated from DesignOptPy and listed in `tests/data/SOURCE-LICENSE.txt`.
- Result signal: none for the existing figures. The new style constants and the banded color key are crate-private.

### Optimization progress views and animation

- Add the public module `animation`. `write_frame_sequence(parent, name, frame_count, options, render)` renders
  and writes numbered SVG frames (`frame_0000.svg`, zero-based, at least four digits) and a manifest
  (`FRAME_MANIFEST_FILE`, schema `FRAME_SEQUENCE_SCHEMA`) one frame at a time, stages them in a temporary sibling
  folder, and replaces an earlier folder as one set. `AnimationOptions` sets the frame rate (default 5), the first
  frame (default last), the written frames (ascending), the slider label, and the title. Frames of different sizes,
  invalid options, and an unportable folder name are input errors before or during the export; a failed export keeps
  the earlier frames. DesignOptPy counterpart: `AnimationOptions` and `AnimationController`.
- Add the optional Cargo feature `gif-export` with the optional dependencies `resvg` 0.50.0 (without its default
  `raster-images` feature) and `gif` 0.14.2. It adds `GifWriter::{create, write_frame, finish}` and `write_gif`, which
  render each SVG frame with the system fonts, quantize it to 256 colors, and write it at once, with `GifOptions`
  (`frame_delay_milliseconds`, `loop_count` 0 = forever, `comment`, `scale`, `quantization_speed`) and a
  `GifSummary` that reports the stored delay and the font faces. The default delay is
  `round_ties_even(1000 / fps)` ms stored as `floor(ms / 10)` hundredths (the DesignOptPy rule); a resolved delay
  above 655350 ms is an input error. Default builds have no new dependency.
- Interface change: `output::write_gallery_index` shows a frame-sequence folder as one figure with a slider and a
  play button (inline script, no external resource), and shows GIF files like SVG files. It returns `None` only when
  no SVG file, no GIF file, and no frame sequence exists. An invalid manifest is an input error. The module reads
  manifests with `serde_json`, which is now a dependency of the crate, as is `serde`.
- Add `gradient_progress_svg` with `GradientProgressData`, `GradientStep`, and `GradientProgressOptions`: the local
  view of one gradient step with the gradient and search-direction arrows (by default as long as the step), beside
  the accepted path in the whole design space, for two or three variables, one frame per step. DesignOptPy
  counterpart: `plot_point_gradient_progress`.
- Add `line_search_progress_svg` with `LineSearchTrace`, `LineSearchTrial`, and `LineSearchSelection`
  (`accepted`, `criterion-unmet`, `no-motion-fallback`, with `as_str` and `from_name`): the trials of one line
  search by phase, the selected step, and an optional caller-evaluated curve at `LineSearchTrace::curve_step_sizes`,
  one frame per trial. DesignOptPy counterpart: `plot_point_line_search_progress`.
- Add `constraint_progress_svg` with `ConstraintProgressData`, `ConstraintRecord`, `ConstraintSlice`, and
  `ConstraintProgressOptions`: the design path with feasibility markers, constraint boundaries, the infeasible
  region, and a schematic reference arrow, beside the objective and the largest-violation histories; other variable
  counts draw the two history panels with the off-scale start rule. DesignOptPy counterpart:
  `plot_constraint_optimization_progress`. The objective panels draw a wide positive history (at least two finite
  values, all positive, the largest more than 100 times the smallest) on a base-10 logarithmic axis; in the
  history-only view a finite start at or below zero keeps the axis linear, and the off-scale start rule applies to a
  linear axis only. The violation panel draws a wide range of violations (the largest positive violation above 100
  times the threshold: the shared tolerance when positive, else the smallest positive violation) on a symmetric
  logarithmic axis, linear up to the threshold, on `[0, 30 max(top, tolerance)]`, with the note "scale: linear up to
  {t}," / "logarithmic above". A violation-axis limit beyond the floating-point range is the input error "the
  violation axis limit exceeds the floating-point range".
- Add `objective_progress_svg` with `ObjectiveProgressData`, `PairContour`, and `ObjectiveProgressOptions`, and
  `objective_progress_pairs`: coordinate-pair panels (a triangular matrix for three to six variables) with the
  path, iteration colors, populations, and a step arrow, beside the objective history. DesignOptPy counterpart:
  `plot_objective_value_progress_nd`. `ObjectiveProgressOptions::line_type` is a `HistoryRenderer` with the six
  DesignOptPy renderers (default `Line`): `Line` and `Stairs` draw a wide positive history on a logarithmic objective
  axis, `Stem` draws stems from zero over a baseline at zero on linear axes, and `SemilogX`, `SemilogY`, and `LogLog`
  draw straight segments on fixed logarithmic axes. A row that a logarithmic axis cannot place (iteration 0 on a
  logarithmic iteration axis, an objective at or below zero on a logarithmic objective axis) is omitted from the
  objective panel and counted in `skipped`; the count note names it. The earlier unreleased form of the field, a
  `HistoryLine`, accepted `Stem` and drew straight segments without notice; the renderer type removes that input
  without effect. `objective_progress_pairs` stores only the pairs that `panel_budget` keeps, so its memory does not
  grow with the square of the dimension. `objective_progress_svg` checks its bound of 63 pairs from the pair counts,
  before it reads the data or stores a pair, so a figure with too many pairs is rejected without that cost.
- Add `population_progress_svg` with `PopulationProgressData`, `PopulationFrame`, and `PopulationProgressOptions`,
  `population_matrix_pairs`, and `POPULATION_MATRIX_VARIABLES` (6): the current population (open grey circles) and
  the next population (filled blue circles) of each retained generation in every pair of the lower-triangle matrix of
  the first six variables, or of `selected_variables` in their order. DesignOptPy counterpart:
  `plot_population_progress` with `stage="none"` and `selected_variables`. The data takes the initial population,
  whose row count sets the marker area and which enters the observed limits. A selection of more than 11 variables
  (55 panels) is an input error that is checked before any data is read; DesignOptPy has no such bound. The static view
  zooms each variable to its designs with the rule of the stage views (edge glyphs, a caption of title lines), and
  frames keep the design limits. The stage views and this view share one zoom rule, one edge-glyph drawing, and one
  marker-area rule. Result signal: none for the stage views.
- Add `design_limits(lower, upper, history, use_design_space_limits)`, the finite display limits of one design
  coordinate with the DesignOptPy rule for infinite bounds and constant histories. Limits that would leave the
  floating-point range (equal bounds at `f64::MAX`, for example) give an input error.
- The progress views choose the scale of each panel themselves, with the DesignOptPy rules and from the whole record,
  so every frame keeps one scale and one size. A `PlotOptions::x_scale` or `y_scale` that is not linear is the input
  error "this plot draws linear axes only: set x_scale and y_scale to linear", before any drawing.
- Every frame of a progress view and its static view have one SVG size; only a zoomed static population view is taller,
  by its caption lines. Data groups carry a role class (for example `feasible-design`), so tests and readers find marks
  without colors.
- The progress views hatch omitted background cells in a group of class `objective-unavailable` and add the legend entry
  "objective unavailable" to the legend that names the background, as DesignOptPy does.
- Add `objective_landscape(fixed_design, first, second, x_limits, y_limits, lower, upper, options, objective)`,
  `LandscapeGrid`, `LandscapeOptions`, and `check_landscape_budget` (DesignOptPy `objective_landscape` and
  `LandscapeGrid`): the evaluation of a caller batch closure on the grid of a two-coordinate slice, with the NumPy node
  placement clipped to the bounds, a cap on the grid points of a view (default 1,000,000; `None` removes it) checked
  before the first call, and a batch size (default one call per grid) that changes no value. Limits whose span
  `high - low` exceeds the floating-point range are an input error before the first call. `+inf` marks an
  unavailable value and stays in the raw values; NaN, `-inf`, and a landscape without a finite value are input errors.
  `LandscapeGrid::quantile_levels` gives the DesignOptPy quantile levels, `contours` the background of the progress
  views (cells with an unavailable corner omitted, repeated nodes merged), and `unavailable_points` the count of
  unavailable values.
- Add `LandscapeGrid::data()`: a prepared landscape feeds the point-result dashboard without a copy.
- Interface change: `point_optimization_results_svg` accepts `+inf` landscape objective values as unavailable values;
  it finds the cells with an unavailable corner from the corner values, so a cell of large finite values stays shaded
  even when the sum of its corners overflows. It leaves those cells unshaded, hatches them in a group of class
  `objective-unavailable`, labels them "objective unavailable", and leaves a hole in the surface. NaN and `-inf` still
  return an input error, now "objective landscape
  values must not be NaN or negative infinity; positive infinity marks an unavailable value", and an objective without
  a finite value returns "objective landscape has no finite value". Residual matrices stay finite. Result signal: the
  surface count omits the triangles of unavailable cells.
- The method note of a figure starts a new line at each "\n". Result signal: none for existing figures.
- Add the Cargo example `point_progress_gallery` and the development dependency `designopt-point`, which the
  example and the README doctests use to convert real solver results. The example runs three solvers, adds a seeded
  differential-evolution run for the population view, and evaluates its backgrounds once with `objective_landscape`;
  it needs the development dependencies `rand` and `rand_chacha`. Add the reference vectors of these views under
  `tests/data/reference-vectors` with their source note.

### Surrogate figures and training progress (P26)

- Add `surrogate_sections_svg(training_designs, training_measures, predict, options)` with
  `SectionPlotOptions` and `SectionPrediction`, the counterpart of DesignOptPy `plot_surrogate_sections`.
  It draws one-variable sections of a model through the mean of its training designs: one panel per
  selected measure and design variable, with the predicted mean, the band of the mean ±2 standard
  deviations when the prediction has deviations, the projected training data, a note with the largest
  band half-width per measure, and one count note. The model is a prediction closure, so the crate
  still depends only on `designopt-core`. The function calls the closure once per selected variable
  with `interpolation_points` rows (default 100) and checks every option before the first call.
  `plotted` counts the training points over all panels. Result signal: none for existing functions.
- Add `serde_json` as a dev-dependency for the reference-vector test `tests/surrogate_views.rs`.
  The source note `tests/data/SOURCE-LICENSE.txt` lists the copied file.
- Add `cross_validation_svg(data, options)` with `CrossValidationData`, `RegressionMetricsView`,
  `CrossValidationPanels` (`"pooled"`, `"per-fold"`; `as_str`, exact `from_name`), and
  `CrossValidationPlotOptions`, the counterpart of DesignOptPy `plot_cross_validation_predictions`. It draws the
  observed against the held-out predicted values with the identity line: one panel per measure, or one panel per
  measure and fold with the metrics of that fold in its title (`fold <k>: R² = ..., RMSE = ...`; `unavailable` for a
  nonfinite value or a missing fold record). All panels of one measure share one range; optional residual panels
  share one symmetric range. Spans and residuals are computed so that finite values near the `f64` limit give no
  infinite span; an overflowing residual is omitted and counted. The per-fold layout needs at least one row and,
  with metric titles, one metric record per fold. `plotted` counts every drawn marker over all panels, and
  `max_points` bounds that count.
  Result signal: none for existing functions.
- Add `classifier_training_svg(samples, labels, support_vectors, options)` and
  `classifier_training_scene(samples, labels, support_vectors)` with `ClassLabels` (Boolean, numeric, or text
  labels and an optional positive class), the counterparts of DesignOptPy `plot_classifier_training_data_2d` and
  `_3d`. The rows of the positive class form the accepted group (green circles or points) and all other rows the
  rejected group (red crosses); support vectors get grey rings in 2D and grey disks under the class markers in a
  scene. The default class is `true`, the largest numeric label, or the last text label in code-point order. The
  legend texts name the classes (`accepted (label: <p>)`, `rejected (label: <o>)`, `rejected (other labels)`,
  `rejected (no other label)`, `accepted (no label)`), with the DesignOptPy texts and errors. The 2D figure
  rejects axis scales that are not linear. `plotted` counts the training rows. Result signal: none for existing
  functions.
- Add `top_down_iteration_progress_svg(history, options)` with `ProgressHistory`, `ProgressRound`,
  `ProgressSnapshot` (training data and a prediction closure), `ProgressPlotOptions`, `PlotDomain` (`"training"`,
  `"design_space"`; `as_str`, exact `from_name`), and `ProgressFigure`, the counterpart of DesignOptPy
  `plot_top_down_iteration_progress`. It draws one figure per selected measure and round: the predicted limit
  contours and the hatched violation region of the model before the update (two design variables), slice maps or
  limit isosurfaces (three), or, for a round without a model snapshot, an observation-only figure of the initial
  designs and the designs of earlier rounds (`ProgressFigure::model_available` false; DesignOptPy warns with
  `MissingModelSnapshotWarning`). The default selection holds the rounds that evaluated a design or keep a
  snapshot. `maximum_figures` (default 512) bounds the figures of a call, and every input is checked before the
  first prediction. Each grid is predicted once per round in batches of at most `prediction_batch_size` rows
  (default 10000; `None` is one call per grid), and each batch must have one finite row per query row and one
  column per measure. Cost: `interpolation_points²` predicted rows per map or slice, `isosurface_points³` per
  volume. `slices` is at most 64; a grid has at most one million nodes. `max_points` bounds the drawn designs of
  one figure (in a slice figure, those that its slabs hold). Result signal: none for existing
  functions.
- Make the 2D marching-squares fill of `candidate_slice` a crate-private helper, so the progress maps reuse it.
  The progress maps fill the region where the signed distance from a limit is negative; a grid node at the limit
  is a crossing of the fill boundary itself, at every magnitude of the distances. The candidate fill keeps its
  replacement of accepted zero scores. Result signal: none.

### Palettes, figure text, axis scales, and rotation frames

- Add the `palettes` module: the IBM, Okabe-Ito, and 18 Paul Tol palettes with zero-based, name, and
  cyclic Tol selection, as in DesignOptPy. `color_palette_ibm`, `color_palette_okabe_ito`, and
  `color_palette_tol` return byte rows (the DesignOptPy values times 255); `TolPalette` has `as_str`,
  exact `from_name`, and `colors`. Unknown names and out-of-range IBM and Okabe-Ito indices are input errors.
- Add `azimuth_rotation_frame` with `AzimuthRotationOptions` (`validate`, `frame_count`) and `AzimuthRotationFrame`:
  frame `k` of one full azimuth turn of a `Scene3d` at constant elevation, with one scale and size for every frame
  and the DesignOptPy frame schedule (no repeated end frame; frame count rounded half to even). `camera_position`
  together with `initial_azimuth` or `elevation` is an input error, because the angles would have no effect.
  `scene3d_svg` is unchanged.
- `diagnostic_svg` honors `PlotOptions::equal_aspect`: `Some(true)` draws one screen scale on both axes. `None`,
  the default, keeps independent scales, so no current figure changes. Before, the option had no effect on
  `diagnostic_svg`.
- Add `AxisScale` (`Linear`, `Log`, `SymmetricLog { linear_threshold }`) and the `PlotOptions` fields `x_scale` and
  `y_scale` (default `Linear`: no visible change). `history_svg`, `history_xy_svg`, and `diagnostic_svg` draw base-10
  logarithmic and symmetric logarithmic axes (the Matplotlib `log` and `symlog` scales with the DesignOptPy
  `linscale` 0.6); the other plot functions reject them. Every finite value has a finite position on a symmetric
  logarithmic axis, also when `|v| / t` exceeds the `f64` range. A value that a logarithmic axis cannot show is omitted,
  counted in `skipped`, and named in the count note. `PlotOptions::validate` rejects a symmetric logarithmic
  threshold that is not finite and positive, logarithmic limits at or below zero, and `equal_aspect: Some(true)`
  with a scale that is not linear. Result signal: `skipped` and the count note also count values that a
  logarithmic axis cannot show; with the default linear axes, no count changes.
- The figures of the other sections of this release that take `PlotOptions` draw linear axes only and follow the
  same rule. `projection_svg` and `component_evolution_svg` check `x_scale` and `y_scale` before they draw.
  `population_stage_svg`, `bayesian_frame_svg`, and the optimization progress views pass both scales to their panel
  canvases, which reject a scale that is not linear. Result signal: none.
- Add `HistoryLine::Stem` and `HistoryLine::as_str` and `from_name` (`line`, `stairs`, `stem`). A stem history
  draws one stem from zero per record over a baseline at zero; a logarithmic vertical axis is an input error.
- Add `HistoryRenderer`, the six DesignOptPy history renderers, and `AxisScale::log_if_wide`, the DesignOptPy
  rule for wide positive values.
- Add `serde_json` (with `float_roundtrip`) as a dev-dependency, so the tests read the DesignOptPy reference
  vectors in `tests/data/reference-vectors` bit for bit. `tests/data/SOURCE-LICENSE.txt` lists their sources.
- Add `PlotOptions` text sizes `text_font_size`, `axes_font_size`, `label_font_size`, `title_font_size`, and
  `legend_font_size` (defaults 12, 14, 16, 18, and 14 pixels: no visible change) and `interpreter`
  (`TextInterpreter::Tex` default, `None` shows carets literally), with the category names of DesignOptPy
  `format_figure_text`. Every renderer that takes `PlotOptions` draws these sizes; texts at another size keep their
  ratio to their category, and layout bands grow with their text (in a full `scatter_matrix_svg`, the band above
  the data areas holds the histogram captions). Text sizes that cannot fit are an input error before any SVG is
  written: the "figure is too small" or "figure is too narrow" error of a figure, or its 32768-pixel limit per side.
  `PlotOptions::validate` rejects a size that is not finite and positive ("font sizes must be finite and
  positive"). `sso_metric_views`, `sso_comparison_views`, the batch views `batch_comparison_svgs` and
  `batch_sensitivity_svg`, `surrogate_sections_svg`, `cross_validation_svg`, and `top_down_iteration_progress_svg`
  draw the default sizes. The member numbers of `truss_diagnostic_svg`
  (`TrussTextStyle::fontsize: None`) and the scene labels follow `text_font_size`.
- Add `LengthUnit` (`px`, `pt`, `in`, `cm`, `mm`) and `PlotOptions::set_figure_size` (physical size at 96 pixels per
  inch, rounded to whole pixels; sizes under 240 by 200 pixels are an input error).
- Legend entry texts carry an explicit `font-size` (the legend size); before, they took the 14-pixel size of the
  root group. The SSO multi-panel frame writes the size of its panel titles too. Result signal: none.
- The SSO multi-panel frame (`projection_svg`, `component_evolution_svg`, `sso_metric_views`, and
  `sso_comparison_views`) returns the input error "figure is too small for its text sizes: increase the width or
  reduce the text sizes" when its margins would put a data area outside the figure width, or when the layout is not
  finite or taller than 4294967295 pixels. Before, it returned an SVG with the data area outside the figure or with
  nonfinite coordinates.
- Add `azimuth_rotation_gif` (feature `gif-export`): writes one full azimuth turn as a looping GIF through
  `animation::write_gif`, one frame at a time, without a frame-count limit; by default the frame delay is
  `round(1000 / frames_per_second)` milliseconds, stored in hundredths, as in DesignOptPy. `GifOptions` gives an
  explicit delay, the loop count, and the comment. The rotation and plot options are checked before any file work,
  and a failed export keeps the previous file. The README rotation example now writes the frames with
  `animation::write_frame_sequence`, so the run-folder index plays them with a slider.
- Visible change: a `ColorCategory` or `SceneLegendEntry` with an empty label gets no legend entry, as series and
  boxes already did. The same holds for an empty Bayesian curve, mean, or earlier-design label and for a projection
  layer with an empty label. The samples and marks stay drawn.

### Truss figures and component panels

- Interface change: `TrussPlotOptions` gains four fields. A struct literal that lists every field must add them or
  end with `..TrussPlotOptions::default()`.
- Add `TrussLineStyle { color, linewidth, linestyle }` and the `TrussPlotOptions` fields `truss_options`,
  `undeformed_options`, and `deformed_options` (default: every field `None`, no change). For each field, the layer
  option wins over `truss_options`, which wins over the layer default. The displayed truss defaults to `BLUE` (or the
  response colors), area-scaled widths, and solid lines; with a displacement, the undeformed reference defaults to
  `PHASE_COLOR`, 1.2 pixels, and dashed lines. `deformed_options` is used only with a displacement.
  With responses, members with a finite response keep their response colors, and the style color applies only to
  the reference. An explicit width replaces the area-scaled widths of its layer and, on the displayed truss, removes
  the area keys. The legend keys copy the effective styles. In a 3D scene the pattern also sets the draw order:
  dashed segments are references, drawn before the data. DesignOptPy `plot_truss_deformation` has the same option
  names and precedence.
- Add `TrussTextStyle { fontsize, color, bbox }` and `TrussPlotOptions::bar_number_options` (default 12 pixels,
  `NEUTRAL_COLOR`, white chip; no change). It styles the member numbers in 2D and in 3D scenes. Without the chip,
  the text has no box and no halo. The 3D label overlap test uses the styled font size.
- Validation: a style line width outside (0,32] is an input error ("truss line width must lie in (0,32]"), and a
  member-number font size outside (0,64] is an input error ("truss label font size must lie in (0,64]").
- Add `LinePattern::as_str` and `LinePattern::from_name` with the exact names `"solid"`, `"dashed"`, and `"dotted"`
  (no case folding, no aliases), the names that the Python interface shares.
- Result signal: none. `TrussPlotOptions::default()` draws the same SVG text as before; `plotted`, `skipped`, and
  the count notes do not change.
- Add `truss_structure_svg(data, style, options)`, `TrussStructureData`, `TrussDeformationOptions`, and
  `TrussStructureOptions`, the port of DesignOptPy `plot_truss_structure` (and of `plot_truss_samples` and
  `plot_truss_wall` through its inputs and switches). It draws the initial, optimized, and sampled trusses of a
  movable-node truss with their magnified deformed copies (default scale 25, widths up to 4.2 pixels), the illustrative
  support wall (`show_wall`, on), the load arrows (`show_loads`, on), the support triangles (`show_supports`, off), and a
  legend (`show_legend`, off); `show_axes` (off) keeps the axes. Designs fill the NaN coordinates of the base in
  row-major order. The wall, supports, and loads sit at the optimized, else the initial, else the first sampled
  geometry. Tradeoffs: the sample colors are cyan, yellow, and purple, which leave out blue (the optimized truss) and
  red and green (bad and good designs); the arrows are dark grey with lengths in proportion to the loads, because a
  load is an input; an arrow that would lie along a bar pulls instead of pushes, so the bar does not hide it; the wall
  extent follows the supported nodes, so it fits trusses of any size; a camera is an input error for a plane truss,
  whose wall, support, and load rules in a 3D view are not defined. Every input is checked before drawing, including
  the nothing-to-draw rule, linear axis scales, displacements of trusses that are not drawn, and `max_points`. Style
  fields that the drawing does not use (`deformed_options` without displacements, `bar_number_options` without
  `show_bar_numbers`) are not checked, as in DesignOptPy. Each truss keeps its own member-number style, also in 3D.
  `plotted` counts the displayed member segments.
- The crate-private scene renderer gains support triangles (depth-sorted with the node markers), a switch for the box
  axes, and one optional text style per label; the defaults draw no supports, keep the box axes, and give every label
  the shared style. Result signal: none; every existing figure draws the same SVG text as before.
- Add `component_boxes_svg(lower, upper, component_indices, variable_names, style, options)`,
  `component_regions_svg(slices, variable_names, style, options)`, and `ComponentPlotOptions { overlay, columns, titles,
  camera }`, the ports of DesignOptPy `plot_component_boxes` and `plot_component_regions`. They draw the box or the
  precomputed candidate slice of each component (for example of each truss element or movable node) in the
  component's own variables: one panel per component composed with `svg_grid` (default), or one overlay of components
  with one coordinate count, two or three. Box panels are interval rows, blue 2-pixel outlines, or the twelve edges of
  `box_scene`; region panels are `candidate_slice_svg` or the scene of `candidate_slice_scene` at opacity 0.25. Axis
  names come from the variable names, or "x1", "x2", .... Tradeoffs: the component indices are explicit, so a box whose
  width is not a multiple of a block size is an input error instead of a silent truncation; zero components are an
  input error, because a figure without panels has no content; `columns` and `titles` with an overlay, and a camera
  without a three-coordinate component, are input errors, because they would have no effect. Every layout check runs
  before the first panel. Tiles sum the panel counts; an overlay counts boxes or region triangles.

### Convex hull figures

- Add `convex_hull_svg(points, facet_indices, options)`, which draws supplied hull facets in one or two
  coordinates: a segment at `y = 0` between the smallest and the largest indexed value (vertical range
  `[-1, 1]` unless `y_limits` is given), or one separate segment per edge on one scale. The line is 1.8
  pixels wide in the first item color. `plotted` counts the facets.
- Add `convex_hull_scene(points, facet_indices)`, which turns supplied triangular facets in three
  coordinates into a `Scene3d` with one triangle per facet at opacity 0.15. Render it with `scene3d_svg`.
- Both figures draw the supplied geometry only. They reject nonfinite points, an empty facet list, a facet
  width other than the coordinate count, and an index outside the points.

### Figure appearance, second pass

- Interface change: `PlotOptions` gains `color_label` (names the color key of `heatmap_svg` and
  `truss_svg`; empty keeps "cell value" and "member value") and `equal_aspect: Option<bool>`
  (`None` keeps the rule of each function; `Some` overrides the shared-unit rule of the spatial
  views and the one-scale default of `surrogate_svg`).
- Interface change: `heatmap_with_colorbar_svg` is removed. Use `heatmap_svg` with
  `PlotOptions::color_label`.
- Result signal (colors): `heatmap_svg` uses the diverging map (blue negative, grey zero, ochre
  positive) for values of both signs, as `truss_svg` does. One-signed values keep the blue ramp.
  Abutting cells overlap by 0.6 pixels instead of a stroke, so no seam grid shows.
- Interface change: `scatter_svg_colored` and `scatter_svg_colored_with_boxes` take
  `categories: &[ColorCategory]`. Named categories give a legend with finite-sample counts and one
  marker shape per category. A row color without a name is an input error when names are given.
- Interface change: `BoxOverlay` gains `label`; a labeled rectangle gets a legend entry.
- Interface change: `history_xy_svg` takes `line: HistoryLine` (`Straight` or `Step`). A step
  line holds each value until the next record, for best-so-far histories, and names its rule in
  a note.
- 3D scenes draw the data bounding box with tick values and axis names on three edges, instead of
  the unlabeled orientation triad. A surface legend key copies the mean opacity of its triangles.
  The note on left-out overlapping labels sits at the lower right of the figure.
- `scatter_matrix_svg` shows a histogram of each variable, with its name, on the diagonal of the
  full matrix.
- `candidate_slice_svg` names fixed coordinates one-based ("variable 3 = 1.2").
- Result signal (default size): `PlotOptions::default()` is 640 by 480 pixels (was 900 by 600).
  The 14-pixel text then has the text-to-width ratio of the Matplotlib defaults, so it stays
  readable when a figure is scaled to one column. Dense lines are 1.3 pixels (was 1.1).
- Result signal (indices): `intervals_svg` rows and the `boxes_svg` order key are one-based.
- Add `box_history_svg`: the lower and upper bound of each variable of a box sequence against the
  iteration or another coordinate, one stacked panel per variable.
- Add `surrogate_residual_svg`: residual against observation with ±1 standard deviation bars.
  `surrogate_svg` and `surrogate_residual_svg` state the root-mean-square error, the mean
  residual (bias), and the share of observations within one standard deviation.
- `contour_svg`: signed levels use the diverging map and dashed negative levels; one inline label
  per connected curve, on a white chip. Truss member numbers in 3D scenes also sit on chips.
- 3D scenes: translucent surfaces drawn as whole groups (no seams), smooth shading, count notes
  that name points, segments, surface triangles, and labels, point legend counts, plan-view note,
  shorter color keys. `candidate_slice_scene` adds the queried envelope as dashed box edges.
- `scatter_svg` legend reads "good design (n)" and "bad design (m)". Scatter matrices give
  same-unit variables one range and square panels. `boxes_svg` sequences show outlines only, with
  the last box filled. `population_svg` keeps rank 0 as diamonds with many ranks; integer keys
  are stepped up to 24 classes. Symmetric diverging keys mark the data minimum and maximum.
- Missing values are marked by an open triangle; light line colors are drawn in a darker shade;
  powers such as "m^3" in titles and labels are superscripts.
- Result signal (layout): `truss_diagnostic_svg` draws a plane truss (two-column nodes, no
  camera) on Cartesian axes named by `PlotOptions::x_label` and `y_label`, as `truss_svg` does,
  instead of a 3D plan view. Unequal areas get two width keys; members without a response are
  drawn as thin dotted (2D) or dashed (3D) grey lines and counted in the legend.
- Color keys always label both ends; data extremes inside the key are added as "min"/"max" marks.
- Contour segments are joined into polylines, so dashed negative levels show their dashes.
- Index axes (box numbers, record numbers) have integer ticks; 3D box axes label at least three
  values; long method notes wrap at their "; " separators.
- `truss_svg` draws node markers for up to 40 nodes only. Candidate notes name fixed
  coordinates "x3 = 1.3"; the queried envelope is dashed in 1D, 2D, and 3D.
- Interface change: `Line3d::dashed` is replaced by `Line3d::pattern` (`LinePattern::Solid`,
  `Dashed`, or `Dotted`); `SceneSymbol` gains `DottedLine`. A truss member without a response is
  dotted in 2D and 3D.
- Interface change: `candidate_slice_svg(data, variable_names, options)` names fixed coordinates
  with units ("x3 = 1.3 mm"); an empty slice keeps "x3 = 1.3".
- Add `BoxOverlay::dashed` and `TrussPlotOptions::area_label`. `contour_svg` names its quantity
  from `PlotOptions::color_label` in a note.
- Result signal (colors): the diverging map is blue below zero, the mid grey
  `style::SIGNED_ZERO_COLOR` (#949494, 3:1 contrast on white, the grey of DesignOptPy's signed map)
  at zero, and ochre above. Its CIELAB lightness falls linearly from 61 at zero to 26 at both ends, so
  equal magnitudes of opposite sign have equal lightness; the blue arm has DesignOptPy's anchors.
- 3D box axes leave out tick labels at corners shared by two labeled edges. Isosurfaces with
  several levels carry direct level labels; their ramp stops short of navy.
- Rank 0 is a diamond in every population figure. Truss diagnostic notes read
  "members shown: N; response unavailable: K". Scatter-matrix notes count scatter panels and
  histograms; histogram titles read "histogram of x1 (mm)".
- 3D tick labels: labels inside the edges first, then corner labels where they fit. Segments sort
  by their midpoint depth. Key ends: data extremes are labeled "min"/"max" also at the key ends.
- `population_svg` outlines every rank marker (and the rank key) in a darker shade of its color.
  Scatter-matrix histograms have a count axis on their right edge, outside the bars; the first
  row names its variable. Candidate legends say the boundary is interpolated between grid points.
- Interface change: `scatter_matrix_svg(samples, names, good, box_bounds, lower_triangle_only,
  options)` classifies samples (green circles, red crosses) and draws a projected box in every pair
  panel, with a legend above the matrix.
- 3D ticks: coarser steps instead of dropped labels, one step for all axes when each keeps three
  ticks, one label per shared corner; hidden reference edges at 40 % opacity; nodes above their
  members. Nested isosurfaces are named "inner"/"outer".
- `svg_grid` keeps panel sizes and aligns panels to the top of their cells. `box_history_svg`
  marks each box for up to ten boxes, labels ticks on the bottom panel only, and fits its height.
  Long key titles wrap; key labels keep 20 pixels apart.
- Classified scatter matrices with a box ring the samples inside the box in all variables, count
  them in the legend, and note that a box projection also holds samples outside the box. Matrix
  rows are compact: only the bottom row keeps the band of the horizontal axis label.
- `box_history_svg` marks an unavailable bound pair by an open triangle below the axis and draws
  lower bounds as circles, upper bounds as squares. 3D axes draw
  tick marks only for labeled ticks and keep zero first.
- Color keys print a value once: a data extreme that prints like the key end labels that end
  ("max 0.884"). Other data extremes inside the key get a dark mark across the bar and their
  label ("min −1.75") on the left of the bar, so tick labels on the right stay evenly spaced
  and leave out only those that would touch an end label.
- `truss_diagnostic_svg` in 3D draws members without a response heavier (2.2 pixels).
- Result signal (3D drawing order): only dashed segments are references (drawn first, and at 40 %
  opacity behind the data-box center). Dotted segments are data without a value and sort like
  solid segments.
- Scatter matrices label horizontal ticks on the bottom row only, so upper rows are shorter and
  every pair panel of same-unit variables keeps one scale. Inside-the-box rings are near-black,
  thin, and drawn above all markers.
- `box_history_svg` names the interval, the bound markers, and unavailable bound pairs (with their
  count) in a legend above the panels, instead of a subtitle.
- Text-width estimates take the wider of Computer Modern and Times New Roman per character, so
  text fits with either font; with Times, figures leave about 10 % spare room around text.
- Add `surrogate_calibration_svg`: the share of observations inside their Gaussian central
  interval against the nominal coverage (5 % to 99 %), with the identity line and the sampling
  band of a calibrated model (±2 binomial standard errors).
- Surrogate notes give the error and the mean residual with one number of decimals and say
  "(68 % if calibrated and Gaussian)". A wrapped note drops its "; " separator at the break.
- The fourth series marker is a downward triangle, so it differs from the open upward triangle
  of unavailable values. Full scatter matrices label the vertical values of their first row on
  its first scatter panel.
- `surrogate_calibration_svg` draws the exact empirical coverage curve (a step of 1/n at each
  observation's nominal coverage erf(s/√2)) with diamonds at 50 %, 68.3 %, and 95 %; the band is
  named an approximate pointwise sampling band.
- Equal-scale figures with explicit `x_limits` and `y_limits` shrink and center their data area,
  so both axes keep one scale.
- Only several dense curves get sparse markers; a short reference line no longer counts.
- `box_history_svg` marks a bound pair of zero width by a diamond, counted in the legend.
- Legend markers of scatter, population, surrogate, and scatter-matrix figures copy the size
  and opacity of the plotted markers, so dense figures show their keys as they draw the marks.
- `surrogate_calibration_svg` states the observed shares at 50 %, 68.3 %, and 95 % in the
  legend entry of its diamonds; its note names undercoverage and overcoverage without a single
  cause (bias, interval width, and non-Gaussian errors all move the curve).
- Legend markers copy the plotted markers exactly; markers smaller than 3.5 pixels show as a
  row of three in the key, so the key stays legible. 3D scene point keys copy the median
  point radius.
- When an equal-scale axis has more than six crowded tick labels (closer than 2.5 label
  widths), both axes label only the multiples of the next 1-2-5 step ("0, 1, 2" instead of
  "0.0, 0.5, 1.0, …"), together and only when each keeps both end ticks and at least three
  labels; ticks and grid lines stay. Scatter-matrix panels take one tick count on both axes,
  so a variable has the same ticks as a row and as a column. `box_history_svg` lists the bound
  marks before the interval in its legend.
- 3D scenes that keep physical lengths take the finest shared step (1, 2, 2.5, 5 sequence) that
  gives every axis at least three non-touching labels; without one, each axis keeps its own
  step. Candidate legends read "classifier-accepted region (interpolated boundary)" in 1D, 2D,
  and 3D; the 1D and 2D notes count the classified grid points and name the fixed coordinates.
- Shaded bands (`Band2d`) draw without their faint 0.6-pixel edge, so they match their legend
  swatch.
- Fixes: the calibration mark at 68.3 % uses z = 1 exactly; the calibration view and
  `box_history_svg` give their generated records an internal limit, so valid inputs within
  `max_points` render; the root-mean-square error is computed with scaling (no underflow or
  overflow); contour endpoints are matched relative to a common origin; a constant scatter-matrix
  column shows one bar; matrix class counts include samples drawn in any panel; explicit
  `x_limits` of `box_history_svg` are not padded; equal-scale figures with both limits explicit
  keep one scale without size floors on the data area (the figure stays at least 200 pixels
  tall; a data area under one pixel is an input error); the root-mean-square error and mean
  residual are formed in units of the largest value, so no subtraction overflows; tick-label
  thinning matches ticks relative to the step. Key
  tick labels keep about 1.7 text heights from the end labels and one text line from each
  other; zero is placed first on a diverging key. Histogram count axes, 3D scene labels, and truss
  member numbers use 12-pixel text (was 11). The calibration legend pairs nominal and observed
  coverage ("nominal → observed: 50 → 39 %, …").
- Equal-scale axes prefer a shared tick step that gives each axis at least three labeled ticks
  (down to 28 pixels apart). Tall color keys get denser ticks when the labels
  fit (about one per 40 pixels). `box_history_svg` lists the upper bound before the lower bound.
- Legends that need several rows balance their rows. Series of one color mark unavailable values
  in grey. Scatter-matrix panels label vertical ticks in the first column only.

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
