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
On a logarithmic axis (see "Axis scales"), `skipped` also counts the items whose zero or negative value
the axis cannot show, and the count note then names them: `...; omitted as nonpositive on a log axis: 1`.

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
  others share one ×10^k factor at the axis end. Minus signs are typographic. Logarithmic axes label
  their decades `10^k` instead (see "Axis scales").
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
  "(mm)", or set by `PlotOptions::equal_aspect`, and `diagnostic_svg` with `equal_aspect: Some(true)`) share one tick step. Wide content makes such a figure shorter than `height`; tall content
  is centered at the full `width`. Thus `height` is an upper bound for these figures.

## Color palettes

The public `palettes` module holds colorblind-safe categorical palettes for figures that need
more colors than the color roles above. The palettes carry no good or bad meaning: use
`GOOD_COLOR` and `BAD_COLOR` for good and bad designs, and `item_color` for plain series.
Three functions return `[red, green, blue]` byte rows, the DesignOptPy values times 255:

- `color_palette_ibm(selection)`: the five IBM colors.
- `color_palette_okabe_ito(selection)`: the eight Okabe-Ito colors.
- `color_palette_tol(selection, palette)`: one of the 18 Paul Tol palettes of `TolPalette`.

| Palette | Colors | Named colors |
| --- | --- | --- |
| IBM (`IBM`) | 5 | yes: blue, purple, pink, orange, yellow |
| Okabe-Ito (`OKABE_ITO`) | 8 | yes: black, orange, sky-blue, bluish-green, yellow, blue, vermilion, reddish-purple |
| Tol `bright` (the default `TolPalette`) | 7 | yes: the color roles of `style` |
| Tol `high-contrast` | 5 | yes |
| Tol `vibrant` | 7 | yes |
| Tol `muted` | 10 | yes |
| Tol `medium-contrast` | 8 | yes |
| Tol `pale` | 6 | yes |
| Tol `dark` | 6 | yes |
| Tol `light` | 9 | yes |
| Tol `sunset` | 12 | no |
| Tol `nightfall` | 18 | no |
| Tol `burd` | 10 | no |
| Tol `prgn` | 10 | no |
| Tol `ylorbr` | 10 | no |
| Tol `iridescent` | 24 | no |
| Tol `incandescent` | 12 | no |
| Tol `discrete-rainbow` | 15 | no |
| Tol `discrete-rainbow-23` | 24 | no |
| Tol `smooth-rainbow` | 35 | no |

Selection rules, as in DesignOptPy:

- `None` selects every color in palette order. A slice of `ColorChoice` requests keeps their order
  and repetitions; an empty slice selects no color.
- `ColorChoice::Index(i)` is zero-based. IBM and Okabe-Ito need `0 <= i < n`. Tol indices are cyclic:
  `i` selects row `i mod n` with a nonnegative remainder, so `n` selects the first color and `-1` the last.
- `ColorChoice::Name(name)` matches a stored name such as `sky-blue` in any ASCII letter case. The ten
  unnamed Tol palettes reject every name request.
- An unknown name or an index outside the palette is an input error before any output.
- The last row of `muted`, of every unnamed Tol palette, is the author's color for missing data. The
  functions return it as an ordinary row and never resample a palette.
- `TolPalette::from_name` takes the exact lowercase names of the table; DesignOptPy also folds letter case.

```rust
use designopt_plotting::palettes::{ColorChoice, TolPalette, color_palette_tol};

let grey = color_palette_tol(Some(&[ColorChoice::Index(-1)]), TolPalette::Bright)?;
assert_eq!(grey, vec![[0xBB, 0xBB, 0xBB]]);
# Ok::<(), designopt_core::DesignOptError>(())
```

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
| `history_svg` | Values at equally spaced record indices `0,1,2,...`, on linear, logarithmic, or symmetric logarithmic axes. Nonfinite values break the connecting line. |
| `history_xy_svg` | Values at supplied iteration, evaluation-count, time, or other coordinates, with an explicit ordering rule and straight, step, or stem lines (`HistoryLine`), on linear, logarithmic, or symmetric logarithmic axes. |
| `intervals_svg` | Matching lower and upper slices. Interval `i` occupies the one-based row `i + 1` (variable number) on the vertical axis. |
| `boxes_svg` | Matching two-column lower and upper matrices, with one projected box per row. More than four boxes form a sequence: outlines colored by one-based row number, the last box filled. |
| `box_history_svg` | The same lower and upper matrices with any number of columns (at most 24): one stacked panel per variable shows its bounds against the iteration or another coordinate. |
| `heatmap_svg` | Strictly increasing x/y cell edges and a matrix with y cells per row and x cells per column. `PlotOptions::color_label` names the color key (default "cell value"); signed values use the diverging map; missing cells are hatched. |
| `population_svg` | Objective rows, two objective column indices, and optional caller-supplied ranks. Rank 0 is darkest and on top; up to eight ranks get one marker shape each; with more ranks, rank 0 keeps diamonds and a stepped key gives the rank. |
| `surrogate_svg` | Observed/predicted slices and optional nonnegative standard deviations. Includes the identity line at 45 degrees (one shared range and scale) and a note with the root-mean-square error, the mean residual, and the share within ±1 standard deviation. |
| `surrogate_residual_svg` | The same inputs as a residual plot: prediction minus observation against the observation, with ±1 standard deviation bars and a zero line. |
| `surrogate_calibration_svg` | Observed coverage of Gaussian central intervals (mean ± z standard deviations) against the nominal coverage, with the identity line and the ±2 binomial standard-error band of a calibrated model. |
| `truss_svg` | Node rows, zero-based member endpoints, two projection axes, optional member scalars, and optional displacements. Signed scalars use a diverging key named by `PlotOptions::color_label` (default "member value"); the undeformed shape is dashed. |
| `diagnostic_svg` | Labeled explicit-coordinate curves/scatter, shaded bounds, and horizontal/vertical reference lines, on linear, logarithmic, or symmetric logarithmic axes. |
| `contour_svg` | Extracted two-dimensional scalar-level segments with per-level legend labels and one inline label per connected curve. Signed levels use the diverging map; negative levels are dashed. |
| `scene3d_svg` | Inspectable points, lines, triangles, and labels under an orthographic camera, with tick values on the edges of the data bounding box. |
| `azimuth_rotation_frame` | Frame k of one full azimuth turn of a 3D scene; every frame has one scale and size. |
| `truss_diagnostic_svg` | Undeformed/deformed overlays, area widths with smallest and largest area keys, member response colors, scalar key, and optional member numbers. A plane truss without a camera uses Cartesian axes like `truss_svg`; other trusses are 3D scenes. |
| `scatter_matrix_svg` | Pairwise sample-column projections in a bounded panel grid; optional good/bad classes and a projected box in every pair panel; the full matrix shows a histogram of each variable on its diagonal. |
| `svg_grid` | A grid of generated numerical SVG panels with independent clipping and summed counts. |
| `ellipse_svg` | Rotated ellipse or circle from center, radii, and explicit chord count. |
| `convex_hull_svg` | Points with one or two columns and supplied zero-based hull facets (one row per facet, one index per column). One coordinate: a horizontal segment at `y = 0` between the smallest and the largest indexed value. Two coordinates: one separate segment per edge, on one scale. |

Use `BoxOverlay { lower: [x_low,y_low], upper: [x_high,y_high], color: [r,g,b], label }` for solution rectangles.
An empty `label` gives no legend entry.
Overlays retain caller-defined geometric meaning. They do not classify samples.
Automatic axes include these rectangles.

`PlotOptions` exposes `title`, `x_label`, `y_label`, `width`, `height`, `x_limits`, `y_limits`, `max_points`,
`color_label`, `equal_aspect`, `x_scale`, and `y_scale`. `color_label` names the color key of `heatmap_svg` and `truss_svg`.
`x_scale` and `y_scale` (default `AxisScale::Linear`) select the axis scales of `history_svg`, `history_xy_svg`,
and `diagnostic_svg`; every other plot function rejects a scale that is not linear (see "Axis scales").
`equal_aspect` set to `Some(true)` or `Some(false)` overrides the shared-unit rule of the spatial views and
the one-scale default of `surrogate_svg`, and sets the scales of `diagnostic_svg`; `None` keeps the rule of
each function, which is independent scales for `diagnostic_svg`.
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

`HistoryLine::Stem` draws each record as a vertical line (a stem) from zero to its value, with a marker at the
value up to 40 drawn records, and a grey baseline at zero from the smallest to the largest drawn coordinate.
No line joins two records, so the figure shows no value between records. The automatic vertical range includes
zero; explicit `y_limits` stay as given and clip the stems. A record with a finite coordinate and a missing
value gets the triangle on the axis and no stem. A logarithmic vertical axis has no zero, so stems with
`y_scale: AxisScale::Log` are an input error. `HistoryLine::as_str` and `from_name` use the DesignOptPy
`line_type` names `line`, `stairs`, and `stem`.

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

## Axis scales

`PlotOptions::x_scale` and `y_scale` take an `AxisScale`. The position of a value between the axis limits is
the linear map of its scaled value `s(v)`:

- `AxisScale::Linear` (the default): `s(v) = v`. Equal value differences get equal lengths.
- `AxisScale::Log`: `s(v) = log10(v)`. Equal value ratios get equal lengths, so every decade has one length.
  Zero and negative values have no position.
- `AxisScale::SymmetricLog { linear_threshold: t }`: `s(v) = c v / t` for `|v| <= t` and
  `s(v) = sign(v) (c + log10(|v| / t))` beyond, with `c = 0.6 / (1 - 1/10) = 2/3`. The linear part `[0, t]`
  takes 2/3 of one decade, as with the Matplotlib `symlog` scale and `linscale=0.6` that DesignOptPy uses.
  Every finite value has a finite position, so zero, small values, and large values share one axis. When `|v| / t`
  exceeds the `f64` range (for example `1e300 / 1e-300`), the logarithm is computed as `log10(|v|) - log10(t)`.

`history_svg`, `history_xy_svg`, and `diagnostic_svg` honor the scales. Every other plot function returns the
input error "this plot draws linear axes only: set x_scale and y_scale to linear", so no scale is silently ignored.
On a logarithmic axis, a record whose value on that axis is zero or negative is omitted as a nonfinite record is:
it breaks the line, gets no marker, stem, or gap mark, and takes no part in the automatic range. It counts in
`skipped`, and the count note adds "omitted as nonpositive on a log axis: k". A record counts once: as nonfinite
when a value is not finite, else as nonpositive. A band row of `diagnostic_svg` with such a value splits the
envelope. A reference line at zero or below on a logarithmic axis is an input error, and so are explicit
logarithmic limits with a lower limit at or below zero and a symmetric logarithmic threshold that is not finite
and positive. One data unit has no fixed length on a logarithmic axis, so `equal_aspect: Some(true)` needs linear axes.

Automatic ranges act on the scaled values: on a logarithmic axis, a constant value gets at least one decade on each
side, an axis without a positive value spans `[1, 10]`, and the 4 % padding is 4 % of the decades.
A logarithmic axis labels the decades `10^k` inside its range. When they exceed the tick count of the axis, only the
exponents that are multiples of the smallest fitting stride stay; with stride one, unlabeled minor ticks mark
`2, ..., 9 × 10^k`. With fewer than two decades, the ticks are `1, 2, 5 × 10^k`; with fewer than two of those, the
linear rule applies. A symmetric logarithmic axis labels 0 and `±10^k` from the threshold outward, thinned with one
stride on both signs, and the figure names its threshold in a note: "vertical scale: linear up to 1, logarithmic
above" (or "horizontal scale: ..."). A logarithmic axis has no shared ×10^k factor.

`AxisScale::log_if_wide(values)` is the DesignOptPy wide-range rule: `Log` when at least two finite values exist,
all are positive, and the largest is more than 100 times the smallest; otherwise `Linear`. Nonfinite values are
ignored. A view that applies the rule calls it and sets the scale.

`HistoryRenderer` names the six DesignOptPy history renderers. Pass `renderer.line()` to `history_xy_svg` and set
the scales from `renderer.x_scale()` and `renderer.y_scale()`. Names are exact; DesignOptPy also folds letter case.

| `HistoryRenderer` | Name | `line()` | `x_scale()` | `y_scale()` |
| --- | --- | --- | --- | --- |
| `Line` (default) | `line` | `Straight` | `Linear` | `Linear` |
| `Stairs` | `stairs` | `Step` | `Linear` | `Linear` |
| `Stem` | `stem` | `Stem` | `Linear` | `Linear` |
| `SemilogX` | `semilogx` | `Straight` | `Log` | `Linear` |
| `SemilogY` | `semilogy` | `Straight` | `Linear` | `Log` |
| `LogLog` | `loglog` | `Straight` | `Log` | `Log` |

```rust
use designopt_plotting::{AxisScale, HistoryLine, HistoryOrder, PlotOptions, history_xy_svg};

let options = PlotOptions {
    x_scale: AxisScale::Log,
    y_scale: AxisScale::log_if_wide([1e4, 1e2, 1.0]),
    ..Default::default()
};
let plot = history_xy_svg(
    &[1.0, 10.0, 100.0],
    &[1e4, 1e2, 1.0],
    HistoryOrder::StrictlyIncreasing,
    HistoryLine::Straight,
    &options,
)?;
assert_eq!((plot.plotted, plot.skipped), (3, 0));
# Ok::<(), designopt_core::DesignOptError>(())
```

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
`PlotOptions::equal_aspect` set to `Some(true)` draws one screen scale on both axes, so geometry in one
physical unit, such as an ellipse or a boundary in millimeters, keeps its true shape. `None`, the default,
and `Some(false)` keep independent scales, so each axis fills the data area.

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

`azimuth_rotation_frame(scene, camera, rotation, options, k)` renders frame `k` of one full turn of the
camera around the vertical z axis at a constant elevation, for an animation of a 3D scene.
`AzimuthRotationOptions` holds `initial_azimuth`, `elevation`, `camera_position`, `duration` (default 5 s),
and `frames_per_second` (default 30), the inputs of DesignOptPy `save_gif_video_3d_azimuth_rotation`.
The turn has `frame_count() = round(duration × frames_per_second)` frames, rounded half to even, so
2.5 gives 2 frames and 3.5 gives 4. Frame `k` views the scene from azimuth `start + 360 × k / n`, wrapped
into [0, 360), so the last frame stops one step before the start view and a loop shows no frame twice.
`camera_position` sets both start angles from a viewing direction; it cannot be combined with
`initial_azimuth` or `elevation`. Otherwise these replace the angles of `camera`, and `None` keeps them.
Every frame uses one fixed window: the sphere through the corners of the data bounding box, which no
orthographic view leaves, with the tick-label room of `scene3d_svg`. So all frames of one turn have
one scale and one root size. Each call renders one frame and keeps nothing, so memory does not depend
on the frame count. The run-folder index lists the frames as separate files.

```rust,no_run
use designopt_plotting::output::{create_run_folder, write_gallery_index};
use designopt_plotting::{
    AzimuthRotationOptions, Camera3d, Line3d, LinePattern, PlotOptions, Scene3d,
    azimuth_rotation_frame,
};

let scene = Scene3d {
    lines: vec![Line3d {
        points: [[0.0, 0.0, 0.0], [1.0, 1.0, 0.5]],
        color: designopt_plotting::style::BLUE,
        width: 1.8,
        pattern: LinePattern::Solid,
    }],
    ..Scene3d::default()
};
let camera = Camera3d::default();
let rotation = AzimuthRotationOptions { duration: 2.0, frames_per_second: 12.0, ..Default::default() };
let folder = create_run_folder("RESULTS", "rotation_study")?;
std::fs::create_dir_all(folder.join("rotation"))
    .map_err(|error| designopt_core::DesignOptError::Io(error.to_string()))?;
for k in 0..rotation.frame_count()? {
    let frame = azimuth_rotation_frame(&scene, &camera, &rotation, &PlotOptions::default(), k)?;
    frame.plot.write(folder.join("rotation").join(format!("frame_{k:04}.svg")))?;
}
write_gallery_index(&folder, "Rotation study")?;
# Ok::<(), designopt_core::DesignOptError>(())
```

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

## Native workflow boundary

Numerical evidence, sampling, and solver-state retention belong to their numerical workflows.
This crate draws supplied records and surfaces without reconstructing missing solver states.
It does not emulate Matplotlib figure/artist objects, GUI callbacks, or rendered GIF rotation.
`azimuth_rotation_frame` renders one full azimuth turn frame by frame.
No Python runtime is required. The existing record-index history and projected-truss APIs retain their original behavior.

## Numerical interpretation

Linear axes map values linearly; logarithmic and symmetric logarithmic axes map the scaled value linearly.
Scaled coordinate arithmetic avoids opposite-sign span overflow.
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
