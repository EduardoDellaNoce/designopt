# Native numerical SVG plots

`designopt-plotting` returns self-contained scalable vector graphics (SVG) text.
Plot functions do not open windows, call a browser, or start another language runtime.
Only `output::open_in_default_viewer` starts another program, and only when a caller asks for it.
Inputs use `f64` values and `ndarray` 0.17 views.

Numerical rendering functions accept `&PlotOptions` and return `designopt_core::Result<SvgPlot>`.
Geometry extraction functions return inspectable numerical data before rendering.
`SvgPlot { svg, plotted, skipped }` contains the document and numerical item counts.
Use `plot.write(path)` to save it. The destination directory must already exist.
The writer completes a unique temporary file beside the destination, then replaces the destination directory entry.
Handled write or publication failures preserve the previous destination. Temporary files are removed on drop.
There is no fixed output-size cap. File-system capacity and supported path operations still apply.
Replacement changes the directory entry: an existing symbolic link is replaced, and its target remains unchanged.
This single-file publication does not provide crash durability or coordinate concurrent writers.
On Unix, the published file keeps the temporary file's owner-only mode (0600).
Replacement does not preserve the previous destination's permissions.
Counts describe emitted finite data, including data outside explicit axes.
Explicit axes clip the data group. They do not change the input data.
`skipped` counts omitted nonfinite items. Invalid dimensions and limits return errors.
Every figure ends with a grey count note that names its items, for example
`samples shown: 2000; omitted as nonfinite: 0`.

## Figure style

Figures have a white background, dark text, and the font stack `'CMU Serif', 'Latin Modern Roman',
'Computer Modern', 'Times New Roman', serif`. A viewer without a Computer Modern font uses Times New
Roman or its default serif font. The public `style` module holds the shared color roles of
DesignOptRs and DesignOptPy, from Paul Tol's colorblind-safe "bright" palette:

| Name | Color | Meaning |
| --- | --- | --- |
| `GOOD_COLOR` | green `#228833` | Good, accepted, or feasible designs, and only those. |
| `BAD_COLOR` | red `#EE6677` | Bad, rejected, or infeasible designs, and only those. Markers in this color are crosses. |
| `ITEM_COLORS` | blue, cyan, yellow, purple | Series that only need to be told apart (`item_color(i)`). |
| `NEUTRAL_COLOR` | dark grey `#444444` | References and annotations. |
| `PHASE_COLOR` | light grey `#BBBBBB` | Shading and undeformed reference geometry. |

`sequential_color` maps an ordered quantity to a light-to-dark blue ramp; `diverging_color` maps a
signed quantity to blue (negative), the mid grey `SIGNED_ZERO_COLOR` (#949494, zero), and ochre
(positive), with equal lightness for equal magnitudes of either sign. Neither contains green or red.
A diverging key keeps zero grey also for asymmetric limits such as [-1, 3]: each sign has its own arm.
`darker_color` and `is_light_color` give outlines for the light colors.

Layout rules:

- The title, an optional method note, and the legend sit above the data area, so a legend never
  covers data. A legend that leaves less than 60 pixels of data height returns an error.
- Ticks are 1, 2, or 5 times a power of ten. Values from 10^-3 to below 10^5 are written plainly;
  others share one ×10^k factor at the axis end. Minus signs are typographic.
- Automatic axes add 4 % on each side, so markers at the extremes stay whole. Heatmaps and interval
  rows keep their exact extent.
- Equal-area markers (circle, square, diamond, triangle) tell series apart without color. Dense
  data (more than 40 records per series) use thinner lines; several dense curves get about eight
  staggered markers each; dense scatter uses smaller translucent markers. A finite record between
  two missing records always gets a small marker, because it has no line segment.
- In a history or a curve with an increasing x order, a value with a finite coordinate and a missing
  response is marked by an open triangle on the horizontal axis, outside the data area, and counted in the
  legend. Curves with `CoordinateOrder::AsProvided` and scatters can use such records as line breaks.
- Figures with one screen scale on both axes (`truss_svg`, `ellipse_svg`, `convex_hull_svg` with two
  coordinates, `surrogate_svg`, 3D scenes, and spatial views whose two axis labels end with the same unit in parentheses, such as
  "(mm)", or set by `PlotOptions::equal_aspect`) share one tick step. Wide content makes such a figure shorter than `height`; tall content
  is centered at the full `width`. Thus `height` is an upper bound for these figures.
  The contour panel of `point_optimization_results_svg` uses one scale when its two design spans differ by at most a factor of four,
  and the two-variable design panel of `pareto_archive_svg` keeps independent scales; `equal_aspect` set to `Some` overrides both rules.

## Run folders, figure index, and default viewer

The `output` module serves programs that save their figures and show them to a person.
It uses only the Rust standard library.

| Function | Behavior |
| --- | --- |
| `create_run_folder(parent, name)` | Creates and returns the new absolute folder `parent/name/YYYY-MM-DD_HH-MM-SS`. The time is UTC. |
| `create_run_folder_at(parent, name, time)` | Does the same for a supplied time, for example in a test. |
| `write_gallery_index(folder, title)` | Writes `folder/index.html` with every SVG file below `folder`. Returns `None` and writes nothing when there is no SVG file. |
| `open_in_default_viewer(path)` | Starts the default program for an existing file or folder and returns without waiting. |

A run folder that already exists for the same second receives the suffix `_001`, then `_002`, and so on.
Each folder is created with one operating-system call that fails for an existing folder.
Thus two runs, also concurrent ones, never share a folder. DesignOptPy uses the same naming and suffix rule.
The time is Coordinated Universal Time (UTC), because the standard library cannot read the local time zone.
The parent can contain links. The `name` level must be a real folder, so created folders stay inside the parent.
`name` must be one portable folder name: not empty, `.`, or `..`, and without `< > : " | ? * / \`.

The figure index shows each SVG file and links to it with a relative link, so it keeps working after the folder moves.
Files of the folder come first, then each subfolder in sorted order. The search does not follow links.
The page uses light or dark colors from the viewer's system setting.
An SVG file or folder name that is not valid Unicode is an input error, because the page cannot link it.

The viewer command is `explorer.exe` on Windows, `open` on macOS, and `xdg-open` on other Unix systems.
The viewer receives an absolute path in its ordinary form, without the Windows extended-length prefix `\\?\`.
`std::path::absolute` gives this form. `canonicalize` would add the prefix, which some viewers reject.
A missing path, an unknown platform, or a viewer that cannot start returns an I/O error. The function never panics.
It does not wait for the viewer, so it cannot detect a viewer that starts and then fails.

```rust,no_run
use designopt_plotting::output::{create_run_folder, open_in_default_viewer, write_gallery_index};
use designopt_plotting::{PlotOptions, scatter_svg};
use ndarray::array;

let folder = create_run_folder("RESULTS", "my_study")?;
let points = array![[0.0, 1.0], [1.0, 2.0]];
scatter_svg(points.view(), None, &PlotOptions::default())?.write(folder.join("samples.svg"))?;
if let Some(index) = write_gallery_index(&folder, "My study")? {
    if let Err(error) = open_in_default_viewer(&index) {
        println!("Open {} manually: {error}", index.display());
    }
}
# Ok::<(), designopt_core::DesignOptError>(())
```

The two package examples follow this pattern. `cargo run -p designopt-plotting --example export_gallery`
and `--example scientific_gallery` save into `RESULTS/<example>/<timestamp>` below the current folder,
write `index.html`, and open it. `--output DIRECTORY` replaces `RESULTS` as the parent folder.
`--no-show` saves without opening the viewer. These examples exist to export SVG files, so they always save.

## Plot functions

| Function | Inputs and meaning |
| --- | --- |
| `scatter_svg` | Two-column sample rows and optional Boolean labels. True is good: green circles. False is bad: red crosses. The legend reads "good design (n)" and "bad design (m)". |
| `scatter_svg_colored` | Two-column samples with one RGB color per row. Optional `ColorCategory` names give a legend with counts and one marker shape per category. |
| `scatter_svg_colored_with_boxes` | Colored samples with finite `BoxOverlay` rectangles using the same axes. A labeled rectangle gets a legend entry. Counts describe samples only. |
| `history_svg` | Values at equally spaced record indices `0,1,2,...`. Nonfinite values break the connecting line. |
| `history_xy_svg` | Values at supplied iteration, evaluation-count, time, or other coordinates, with an explicit ordering rule and straight or step lines (`HistoryLine`). |
| `intervals_svg` | Matching lower and upper slices. Interval `i` occupies the one-based row `i + 1` (variable number) on the vertical axis. |
| `boxes_svg` | Matching two-column lower and upper matrices, with one projected box per row. More than four boxes form a sequence: outlines colored by one-based row number, the last box filled. |
| `box_history_svg` | The same lower and upper matrices with any number of columns (at most 24): one stacked panel per variable shows its bounds against the iteration or another coordinate. |
| `heatmap_svg` | Strictly increasing x/y cell edges and a matrix with y cells per row and x cells per column. `PlotOptions::color_label` names the color key (default "cell value"); signed values use the diverging map; missing cells are hatched. |
| `population_svg` | Objective rows, two objective column indices, and optional caller-supplied ranks. Rank 0 is darkest and on top; up to eight ranks get one marker shape each; with more ranks, rank 0 keeps diamonds and a stepped key gives the rank. |
| `surrogate_svg` | Observed/predicted slices and optional nonnegative standard deviations. Includes the identity line at 45 degrees (one shared range and scale) and a note with the root-mean-square error, the mean residual, and the share within ±1 standard deviation. |
| `surrogate_residual_svg` | The same inputs as a residual plot: prediction minus observation against the observation, with ±1 standard deviation bars and a zero line. |
| `surrogate_calibration_svg` | Observed coverage of Gaussian central intervals (mean ± z standard deviations) against the nominal coverage, with the identity line and the ±2 binomial standard-error band of a calibrated model. |
| `truss_svg` | Node rows, zero-based member endpoints, two projection axes, optional member scalars, and optional displacements. Signed scalars use a diverging key named by `PlotOptions::color_label` (default "member value"); the undeformed shape is dashed. |
| `diagnostic_svg` | Labeled explicit-coordinate curves/scatter, shaded bounds, and horizontal/vertical reference lines. |
| `contour_svg` | Extracted two-dimensional scalar-level segments with per-level legend labels and one inline label per connected curve. Signed levels use the diverging map; negative levels are dashed. |
| `scene3d_svg` | Inspectable points, lines, triangles, and labels under an orthographic camera, with tick values on the edges of the data bounding box. |
| `truss_diagnostic_svg` | Undeformed/deformed overlays, area widths with smallest and largest area keys, member response colors, scalar key, and optional member numbers. A plane truss without a camera uses Cartesian axes like `truss_svg`; other trusses are 3D scenes. |
| `scatter_matrix_svg` | Pairwise sample-column projections in a bounded panel grid; optional good/bad classes and a projected box in every pair panel; the full matrix shows a histogram of each variable on its diagonal. |
| `svg_grid` | A grid of generated numerical SVG panels with independent clipping and summed counts. |
| `ellipse_svg` | Rotated ellipse or circle from center, radii, and explicit chord count. |
| `convex_hull_svg` | Points with one or two columns and supplied zero-based hull facets (one row per facet, one index per column). One coordinate: a horizontal segment at `y = 0` between the smallest and the largest indexed value. Two coordinates: one separate segment per edge, on one scale. |
| `point_optimization_results_svg` | The recorded designs and scalars of one point-optimization run, with an optional evaluated landscape and gradient arrow of a two-variable result: design and objective histories, optional normalized and per-variable panels, objective contour, and surface, in one figure grid. See "Point-optimization result views". |
| `pareto_archive_svg` | A Pareto archive (designs and objectives), an optional final population, and the bounds: the sorted front in objective space with ringed non-archive members, and the archive designs, linked by first-objective colors. See "Point-optimization result views". |

Use `BoxOverlay { lower: [x_low,y_low], upper: [x_high,y_high], color: [r,g,b], label }` for solution rectangles.
An empty `label` gives no legend entry.
Overlays retain caller-defined geometric meaning. They do not classify samples.
Automatic axes include these rectangles.

`PlotOptions` exposes `title`, `x_label`, `y_label`, `width`, `height`, `x_limits`, `y_limits`, `max_points`,
`color_label`, and `equal_aspect`. `color_label` names the color key of `heatmap_svg` and `truss_svg`.
`equal_aspect` set to `Some(true)` or `Some(false)` overrides the shared-unit rule of the spatial views and
the one-scale default of `surrogate_svg`; `None` keeps the rule of each function.
Use `PlotOptions::default()` for a 640 by 480 pixel plot on white and 100000-item input limit.
The default gives 14-pixel text on a 640-pixel width, the ratio of the Matplotlib defaults.
For a figure scaled to one journal column, a smaller `width` and `height` give larger text.
Image width must be at least 240 pixels. Height must be at least 200 pixels.
There is no fixed upper image-size cap; dimensions must remain representable.
Optional axis bounds must be finite and strictly increasing.
The item limit rejects oversized input. No silent sampling changes solution detail.

```rust
use designopt_plotting::{PlotOptions, scatter_svg};
use ndarray::array;

let points = array![[0.0, 1.0], [1.0, 2.0], [f64::NAN, 3.0]];
let plot = scatter_svg(points.view(), Some(&[true, false, false]), &PlotOptions::default())?;
assert_eq!((plot.plotted, plot.skipped), (2, 1));
# Ok::<(), designopt_core::DesignOptError>(())
```

## Explicit history coordinates

Use `history_xy_svg(coordinates, values, order, line, options)` when retained records have nonuniform spacing.
Both slices must have equal lengths within `PlotOptions.max_points`.
The function retains supplied coordinate values and units. It does not sort or renumber records.
For coordinates `[1,10,20]`, the first horizontal interval spans nine units and the second spans ten units.
Set `x_label` to the chosen metric, such as `Iteration`, `Cumulative model evaluations`, or `Elapsed time (s)`.

`HistoryOrder::StrictlyIncreasing` requires each finite coordinate to exceed the preceding finite coordinate.
It is the default ordering rule. `HistoryOrder::Nondecreasing` also allows repeated coordinates.
Repeated counts can occur when a retained record performs no additional model evaluations.
Rounded time measurements can also repeat. Repeated coordinates produce vertical segments when both values are finite.
Ordering checks include coordinates whose objective value is missing.
A nonfinite coordinate is unavailable and is excluded from the ordering comparison.
The next finite coordinate is still compared with the preceding finite coordinate across that gap.

`HistoryLine::Straight` joins consecutive records with straight segments. `HistoryLine::Step` draws a
horizontal segment to the next coordinate and then a vertical jump. Use it for a value that holds until the
next record changes it, such as the best value so far: a straight segment would show values between records
that the history never had. A step history names its rule in a note below the title.

A nonfinite coordinate or value omits one record and increases `skipped` once.
It also breaks the line. Missing records do not become zero, and no line crosses the missing record.
Automatic horizontal bounds include every finite supplied coordinate, including records with missing values.
Thus a missing first objective does not move the horizontal range to the next record.
Vertical bounds use finite values with finite coordinates.
Explicit axis limits still clip the plot through the existing `PlotOptions` contract.
An empty history remains valid with zero plotted and skipped records.

```rust
use designopt_plotting::{HistoryLine, HistoryOrder, PlotOptions, history_xy_svg};

let iterations = [1.0, 10.0, 20.0];
let objective = [3.0, f64::NAN, 1.0];
let options = PlotOptions { x_label: "Iteration".into(), y_label: "Objective".into(), ..Default::default() };
let plot = history_xy_svg(
    &iterations,
    &objective,
    HistoryOrder::StrictlyIncreasing,
    HistoryLine::Straight,
    &options,
)?;
assert_eq!((plot.plotted, plot.skipped), (2, 1));
# Ok::<(), designopt_core::DesignOptError>(())
```

The separate `history_svg(values, options)` function keeps equally spaced record-index behavior.
Use it when record order itself is the intended horizontal coordinate.

## Labeled diagnostics and scientific panels

`diagnostic_svg(series, bands, references, options)` combines numerical evidence on shared axes.
`Series2d` holds a legend label, `[x,y]` records, RGB color, and `SeriesStyle`.
Styles include scatter, lines, and lines with markers.
`CoordinateOrder` supports `AsProvided`, `StrictlyIncreasing`, and `Nondecreasing`.
`AsProvided` supports trajectories with unordered x values, such as purity versus measure.
Other policies check every finite x coordinate, including records whose y value is missing.
No policy sorts, fills, or renumbers records.
`Band2d` holds `[x,lower,upper]` records, label, color, and order policy.
`ReferenceLine` supplies a labeled horizontal or vertical coordinate, such as a target or phase change.
Finite band lower bounds cannot exceed upper bounds. Missing records split each curve and band.
Automatic x bounds include finite coordinates with missing responses.
Counts include series and band records once each. Reference lines do not count as observations.
The combined record count must fit `max_points`. The combined layer count cannot exceed 64.
Legend labels longer than 60 characters are abbreviated. SVG titles retain complete labels.
A legend that leaves no room for the data returns an error. Increase figure height or split the figure into panels.
`Series2d::dashed` draws a line dashed, for a "before" or alternative state; solid lines show the main state.
Series `i` uses marker shape `i mod 4` (circle, square, diamond, triangle).
Reference lines are dotted, behind the data, and labeled directly at the line instead of in the legend.

This route covers retained SSO metrics, batch comparisons, surrogate sections, and uncertainty envelopes.
The caller selects actual record coordinates and supplies missing evidence explicitly.
It also selects uncertainty bounds. Shading alone does not establish probability calibration.
`svg_grid(plots, columns)` combines at most 64 generated panels and 64 MiB of source SVG.
Panels are 240 to 8192 pixels wide and 100 to 8192 pixels high, because fitted figures can be shorter than `height`.
Child view boxes retain their axes and spacing. Independent identifiers prevent cross-panel clipping errors.
Counts sum child counts. Repeated observations count once per displayed panel.
`scatter_matrix_svg` renders distinct column pairs with supplied names and optional lower-triangle selection.
Each variable has one range from all its finite values, so panels of one matrix row or column align.
Its total repeated sample records must fit `max_points`.
Cross-validation output panels can similarly combine individual `surrogate_svg` results with `svg_grid`.

## Sampled boundaries and spatial scenes

`level_crossings_1d`, `contours_2d`, and `isosurfaces_3d` use supplied coordinate nodes and scalar values.
Coordinates must be finite and strictly increasing. Levels must be finite and distinct, with at most 64 levels.
Two-dimensional values use `[y,x]` indexing. Three-dimensional values use `[z,y,x]` indexing.
`FieldLimits` bounds nodes, cell/level pairs, and generated primitives independently.
Defaults allow one million of each. Excessive work returns an error without silent coarsening.

One-dimensional crossings use linear interpolation. Exact on-level nodes appear once.
Constant on-level intervals return their supplied nodes. Missing scalar values break intervals.
Two-dimensional extraction splits each cell along its lower-left/upper-right diagonal.
This fixed triangulation resolves saddle ambiguity. It can differ from bilinear contour placement.
`ContourData` contains distinct `ContourSegment { level, points }` values, omitted source-cell counts,
and the omitted cells as `[lower-left, upper-right]` corners (`omitted_cells`), which `contour_svg` hatches grey.
`contour_svg` labels each level once inline, in the level color.
Three-dimensional extraction splits each voxel into six tetrahedra along the 000-to-111 diagonal.
This method is marching tetrahedra. Linear edge intersections produce triangles for the scalar level.
`IsosurfaceData` contains `LevelTriangle { level, points }` values and omitted voxel counts.
Triangles do not claim outward model normals. Flat on-level volumes have no unique internal boundary.
Any nonfinite corner omits the entire cell or voxel, once across all requested levels.
The extracted geometry describes a piecewise-linear sampled interpolant.
It does not bound the original model error or certify feasibility between evaluated samples.
Use finer caller-supplied sampling when the model needs greater boundary resolution.
`contour_svg` reports emitted segments and missing source cells.
`isosurface_scene` creates colored triangles while leaving missing-cell evidence in the source data.
It accepts at most one million triangles and 64 levels.

`Scene3d` contains inspectable `Point3d`, `Line3d`, `Triangle3d`, and `Label3d` vectors.
These primitives support classifier samples/support markers, spatial trajectories, hull facets, and candidate-region boundaries.
`Camera3d` sets finite azimuth/elevation, original axis labels, and optional independent axis normalization.
The default retains relative physical lengths. SVG screen axes state dimensionless camera coordinates.
An orientation triad left of the scene identifies the original axes. Uniform screen scaling preserves projected shape.
Screen coordinates are dimensionless, so scenes have no tick labels. A note states the camera.
Triangles are shaded by their angle to the viewing direction. Dashed segments are drawn first and labels last.
A label that would overlap an earlier label is left out; a note under the scene counts such labels,
and they do not count in `plotted`.
`Scene3d::legend` holds optional `SceneLegendEntry { label, color, symbol }` entries; `isosurface_scene` names its levels there.
Rendering uses parallel viewing rays, called orthographic projection.
Mean-depth sorting approximates occlusion. Intersecting triangles can render with imperfect occlusion.
Missing primitives are omitted and counted once. Combined primitive count, including labels, must fit `max_points`.
`ellipsoid_scene` builds a bounded surface from a center and three semi-axis vectors.
Equal orthogonal semi-axis vectors produce a sphere. Segment counts control the approximation detail.

The two hull figures draw supplied convex hull facets, for example those of
`designopt_regions::compute_convex_hull`. They do not compute, check, or repair a hull.
Each facet is one row of zero-based point indices, with one index per coordinate.
Finite points, at least one facet, a facet width equal to the coordinate count, and indices below the
point count are required. Other input is an error.

- `convex_hull_svg` takes one or two coordinates. With one coordinate, it draws one horizontal
  segment at `y = 0` from the smallest to the largest indexed value, with a marker at each end.
  The vertical axis carries no data, so it spans `[-1, 1]` unless `y_limits` is given.
  With two coordinates, each facet (edge) is one separate solid segment, so the facet order cannot
  create diagonal chords, and both axes use one scale. The line is 1.8 pixels wide in the first item
  color, which has no good or bad meaning, and has no legend entry.
  `plotted` counts the facets, and the count note names them. More than `max_points / 2` facets, or
  three or more coordinates, are an error.
- `convex_hull_scene` takes exactly three coordinates. It returns a `Scene3d` with one translucent
  triangle per facet (opacity 0.15) and no lines, so points inside the hull stay visible.
  Render it with `scene3d_svg`.

## Structural diagnostic diagrams

`TrussData` borrows finite 2D/3D nodes, member indices, optional positive areas, responses, and displacements.
`TrussPlotOptions` controls deformation scale, line widths, member numbers, node markers, response label/range, and camera.
`truss_diagnostic_svg` retains the undeformed geometry as dashed reference lines when displacement data exist.
It draws the supplied scaled deformation and does not recompute equilibrium or member responses.
Without a minimum width, member widths scale from zero area to the maximum supplied area.
A small display floor keeps members visible. With a minimum width, area extrema map to the chosen width extrema.
Equal areas use the maximum width. Areas must be positive and finite.
Finite response colors saturate outside explicit response limits. The scalar key states the color range and units.
Nonfinite responses omit their displayed members. Dashed undeformed references remain visible.
Returned counts describe members, excluding references, markers, and labels.
The complete generated primitive count must still fit `max_points`.

## Point-optimization result views

`point_optimization_results_svg(data, style, options)` draws the result dashboard of one point-optimization run.
It is the port of the DesignOptPy dashboard `plot_point_optimization_results`. It takes plain data:

- `PointHistoryData`: the iteration numbers (row 0 is the initial design; numbers keep their gaps), the finite designs,
  the recorded scalars (a nonfinite value is missing: skipped, counted, and a break in the line), the bounds, and optional
  feasibility verdicts.
- `LandscapeData` (two design variables only): the grid nodes `x` and `y` and the objective and residual matrices, indexed `[y, x]`.
- `GradientArrow`: an optional gradient at its origin, drawn as a schematic arrow on the contour panel.

The crate calls no model. The caller evaluates the landscape and the gradient, and converts a solver result,
for example with `designopt_point::trajectory` (see the `designopt-point` README, "Trajectories for result figures").
`PointResultPlotOptions` holds the DesignOptPy choices: names, `scalar_name` (`"objective"`, or `"merit"` for a merit
landscape), `show_contour`, `show_surface`, `show_surface_scatter`, `show_constraints`, `contour_levels`
(`ContourLevels::Count(10)` by default), `use_design_space_as_axis_limits`, `line_type` (`HistoryLine::Straight` or `Step`),
`subplot_structure` (`Grid`, `Horizontal`, `Vertical`), `gradient_arrow_scale` (0.25), and the two `make_*` switches.
The `show_*` switches hide supplied landscape matrices: a hidden matrix is checked, but it is not drawn or counted.
`PlotOptions` sets the size and the item limit of each panel; its title titles the first panel. Axis limits are input errors,
because the dashboard sets them itself.

| Panel (`ResultPanel`) | Condition | Content |
| --- | --- | --- |
| `DesignHistory` | always | every design variable against the iteration, with a legend |
| `ObjectiveHistory` | always | the recorded scalar, a dotted line at its final value, green circles at feasible records, red crosses at infeasible designs (the start only when infeasible) |
| `Normalized`, `NormalizedError` | `make_normalized_design_variable_plots` | values normalized by two finite bounds or by the history range (legend suffix "(history range)"), then final minus current |
| `Individual(i)`, `IndividualError(i)` | `make_individual_design_variable_plots` | values of one variable, then final minus current; the difference panels share one range |
| `Contour` | two variables and (`show_contour` or drawn constraints) | light objective field and contour lines with a banded key, hatched infeasible region, constraint boundaries, gradient arrow, and the design path with start and final markers |
| `Surface` | two variables and `show_surface` | the objective surface over the grid |

The contour levels sit at value quantiles of the sampled field, rounded to three significant digits, when at least two remain;
otherwise the panel uses evenly spaced levels. The key reads "objective, levels at quantiles" only when the quantile rule set
the levels. The field is drawn cell by cell: each grid cell takes the shade of the band that holds the mean of its corner values.
The result returns `panels` in drawing order; the counts sum the panel counts.

The views have linear axes. Where DesignOptPy switches the objective panel to a logarithmic axis (finite values all positive,
the largest more than 100 times the smallest), the panel keeps its linear axis and notes
"positive values span more than two decades; a linear axis compresses late progress".
Stems and logarithmic history renderers are not available yet.

```rust
use designopt_plotting::{
    LandscapeData, PlotOptions, PointHistoryData, PointResultData, PointResultPlotOptions, ResultPanel,
    point_optimization_results_svg,
};
use ndarray::{Array2, array};

let designs = array![[0.8, 0.6], [0.4, 0.3], [0.1, 0.0]];
let nodes = [-1.0, 0.0, 1.0];
let objective = Array2::from_shape_fn((3, 3), |(j, i)| nodes[i] * nodes[i] + nodes[j] * nodes[j]);
let data = PointResultData {
    history: PointHistoryData {
        iterations: &[0.0, 1.0, 2.0],
        designs: designs.view(),
        objective_values: &[1.0, 0.25, 0.01],
        lower_bounds: &[-1.0, -1.0],
        upper_bounds: &[1.0, 1.0],
        feasible: None,
    },
    landscape: Some(LandscapeData {
        x: &nodes,
        y: &nodes,
        objective: Some(objective.view()),
        inequality: Vec::new(),
        equality: Vec::new(),
    }),
    gradient: None,
};
let result = point_optimization_results_svg(&data, &PointResultPlotOptions::default(), &PlotOptions::default())?;
assert_eq!(result.panels.last(), Some(&ResultPanel::Surface));
# Ok::<(), designopt_core::DesignOptError>(())
```

`pareto_archive_svg(data, style, options)` draws a Pareto archive, the port of DesignOptPy
`plot_point_multiobjective_optimization_results`. `ParetoArchiveData` holds the archive designs and objectives (at least two
objective columns), an optional final population, and the bounds. A caller of `designopt_point::population::ParetoResult` stacks
`final_population.objectives` into a matrix with a NaN row for each `None`; the view skips and counts such rows.
`show_population: false` hides a supplied population, so it adds no ring and no count.
The objective panel joins the archive sorted by the first objective (a guide for the eye, not a certified front) and rings each
final member that equals no archive row. The design panel shows the archive designs in the first two variables, or every
objective over a single variable. One first-objective color scale links each front point to its design.
`ParetoArchivePlotOptions::use_design_space_as_axis_limits` (default false) sets the design axes to the bounds of the displayed
coordinates; an infinite bound of such a coordinate is an input error. Without it, the axes fit the designs, and the panel says
how much a narrow axis is magnified when the two spans differ by more than a factor of four.

## Native workflow boundary

Numerical evidence, sampling, and solver-state retention belong to their numerical workflows.
This crate draws supplied records and surfaces without reconstructing missing solver states.
It does not emulate Matplotlib figure/artist objects, GUI callbacks, or rendered GIF rotation.
The point-result views draw supplied trajectories; `designopt_point::trajectory` converts solver results.
For a rotating view, callers can export native SVG frames with successive camera angles.
No Python runtime is required. The existing record-index history and projected-truss APIs retain their original behavior.

## Numerical interpretation

Axes use a linear map. Scaled coordinate arithmetic avoids opposite-sign span overflow.
A constant coordinate gets a visible axis range. An empty plot uses `[0,1]` axes.
Labels are XML escaped, and invalid XML characters are rejected.
Nonfinite data stay omitted. They do not become zero or get joined across history gaps.
Fixed intervals and boxes stay visible as endpoints, lines, or points.

Heatmaps display supplied cell values without interpolation.
The color-key variant uses the same finite scalar extrema. All-missing fields have no numerical color key.
Population ranks come from the caller. The plot does not compute dominance.
Surrogate intervals show one supplied standard deviation. They do not prove probability calibration.
Truss plots display supplied member data and displacements. They do not solve structural equations.
All projected plots hide unselected coordinates. They cannot certify a full-dimensional feasible region.

## Local qualification

Run behavior tests with `cargo test -p designopt-plotting` from the Rust workspace.
Run static checks separately with `cargo clippy -p designopt-plotting --all-targets -- -D warnings`.
Tests parse SVG XML and check missing data, category colors, shapes, and extreme coordinates.
Run-folder tests use temporary folders. They do not use a window or browser.

## Candidate-region slices

`candidate_slice`, `candidate_slice_svg`, and `candidate_slice_scene` query a region classifier on a structured slice.
The call fixes omitted coordinates. `CandidatePlotOptions` controls spacing, queried-node admission, and callback batching.
Default fractional spacing is 0.001 in one or two displayed dimensions and 0.01 in three.
Each displayed axis includes `ceil(1/step_size)+1` nodes.
`maximum_grid_points` defaults to 2,000,000 queried nodes.
`membership_batch_size` defaults to 10,000 rows. Either limit can be `None`.
The node cap excludes synthetic outside layers. Planning checks counts before grid allocation.
`coarse_grid_stride` defaults to `None`, which classifies every node.
A positive stride classifies a coarse grid first and refines only cells near a label change.
It needs far fewer classifier rows, but it can miss a feature that lies inside one coarse cell.

Membership labels determine inside/outside status. Scores locate crossings between differently labeled nodes.
One dimension joins inside intervals. Two dimensions use marching squares with mean-corner-sign saddle decisions.
Inside cells of one grid row merge into one rectangle of two triangles.
Three dimensions use six-tetrahedron cell subdivision.
In two and three dimensions, accepted exact-zero scores become `-spacing(border)`.
This preprocessing can shift a crossing by nearly one grid step for very small neighboring scores.
Affine exactness therefore requires unchanged, sign-consistent scores.
Boundary-vertex bounds do not certify triangle interiors or features smaller than the grid.
A fixed planar three-dimensional envelope gives one sheet; line or point envelopes give no triangles.
The renderer does not widen fixed geometry.
`CandidateSliceData` retains detached geometry, actual node/batch counts, the queried `envelope`, and the `fixed_variables` row.
`candidate_slice_svg` spans the queried envelope by default, draws it as a dashed frame, colors the accepted region green
with a dark-green boundary, and names fixed coordinates of a slice through more dimensions in a note.
Existing data-only contour and isosurface APIs keep their separate interpolation and `FieldLimits` contracts.
