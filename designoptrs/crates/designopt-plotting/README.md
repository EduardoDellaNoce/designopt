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
A value far outside the axes can map to a pixel coordinate far outside the figure, such as y = -3.3e11.
Renderers that compute in 32-bit floats, such as `resvg`, cannot draw such a line, so every figure keeps its drawn
coordinates near the canvas. An element with a coordinate more than twice the larger figure side outside the canvas
is clipped to the band one figure side around the canvas. The clipping keeps the visible part of each line and fill
exactly (within 0.01 px for endpoints up to about 1e28 px; beyond that, the output stays finite and its position is
best effort), and the dash phase of each dashed line. It removes markers and texts that cannot reach that band.
A figure without such a coordinate keeps its exact SVG text.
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
| `BAD_COLOR` | red `#EE6677` | Bad, rejected, or infeasible designs, and only those. Markers in this color are crosses. The population stage views keep the role shape instead (an open circle for a discarded member, an open triangle for a discarded candidate), because there the shape tells which design of a decision is shown; the open drawing is the second cue. |
| `ITEM_COLORS` | blue, cyan, yellow, purple | Series that only need to be told apart (`item_color(i)`). |
| `NEUTRAL_COLOR` | dark grey `#444444` | References and annotations. |
| `PHASE_COLOR` | light grey `#BBBBBB` | Shading and undeformed reference geometry. |

`sequential_color` maps an ordered quantity to a light-to-dark blue ramp; `diverging_color` maps a
signed quantity to blue (negative), the mid grey `SIGNED_ZERO_COLOR` (#949494, zero), and ochre
(positive), with equal lightness for equal magnitudes of either sign. Neither contains green or red.
A diverging key keeps zero grey also for asymmetric limits such as [-1, 3]: each sign has its own arm.
`darker_color` and `is_light_color` give outlines for the light colors.

Figure shapes and sizes:

`style::figure_size(shape, column)` gives the size `[width, height]` in pixels of a figure of a `style::FigureShape`
in a `style::FigureColumn` width class. The shapes have the DesignOptPy names of `figure_size(shape, column)`:

| Shape | `Full` | `Single` | Rule | Figure kinds |
| --- | --- | --- | --- | --- |
| `Landscape` (`"landscape"`, default) | 640 x 396 | 453 x 280 | width / height = `GOLDEN_RATIO` (1.6180339887) | SSO metric views with one or two rows, single batch histories, convergence and history plots, bar charts, fits, cost figures |
| `Square` (`"square"`) | 480 x 480 | 453 x 453 | side `min(480, column width)` | every 3D view, two-coordinate views with one screen scale, surrogate prediction-against-truth plots, learning-progress maps |
| `Portrait` (`"portrait"`) | 525 x 850 | 453 x 733 | height / width = `GOLDEN_RATIO`, height at most 850 | tall single-column content |

At the 100 pixels per inch of the figure sizes, these are the DesignOptPy sizes: landscape 6.4 x 3.955 in, square
4.8 x 4.8 in, and portrait 5.253 x 8.5 in at full width, and 3.4 in wide in a single column. `PlotOptions::default()`
takes the full-width landscape size; `PlotOptions::with_shape(shape, column)` gives the default options at another
shape, for example `..PlotOptions::with_shape(FigureShape::Square, FigureColumn::Full)` for a 3D view. A 3D view or
an equal-scale view fills a square region, so a landscape frame would leave empty sides. The size is the size of the
saved image: the title, the legend, and the notes take their room inside it, and the data area gets the rest.
Other figures keep a size that follows their content: projection matrices, multi-panel progress views, result
dashboards, tile grids, SSO metric views with three or more rows (a height per row), side-by-side comparisons, truss
drawings (drawn to scale), and rotation frames and GIF files. Tradeoff: a landscape frame is about 18 % lower than
the 640 x 480 pixels of a 4:3 frame, so a landscape data area is shorter.

Text sizes and markup:

`PlotOptions` holds five text sizes in pixels, the SVG user unit (1 pixel = 1/96 inch = 0.75 point). The
categories have the names of DesignOptPy `format_figure_text`:

| Field | Default | Texts |
| --- | --- | --- |
| `text_font_size` | 12 | Method and count notes, direct line labels, annotation chips (truss member numbers, scene labels), "interval unavailable" marks, scene notes, and every other text without a category. |
| `axes_font_size` | 14 | Tick labels of axes and color keys, numbers on scene box edges; the root `<g font-size>` of a figure. |
| `label_font_size` | 16 | Axis labels, color-key titles, scene axis names, and panel captions. |
| `title_font_size` | 18 | Figure and grid titles. |
| `legend_font_size` | 14 | Legend entries; a legend row is 1.5 times this size high. |

The defaults are the former fixed sizes, so a figure with default options does not change. A text that a figure
draws at another size keeps its ratio to its category: the 13-pixel histogram caption of `scatter_matrix_svg` is
13/16 of `label_font_size`. The layout bands (title, notes, legend rows, tick labels, axis labels) grow with their
text, so larger text leaves a smaller data area; in a full scatter matrix, the band above the data areas holds the
histogram captions. A text that no longer fits gives an input error before any SVG is written: the "figure is too
small" or "figure is too narrow" error of the figure, or the 32768-pixel limit of a composed figure. Each size must
be finite and positive (`"font sizes must be finite and positive"`). DesignOptPy
`use_minimum_font_size` has no counterpart: a native figure is drawn new from its options, so no larger earlier size
exists to keep. `sso_metric_views`, `sso_comparison_views`, the batch views `batch::batch_comparison_svgs` and
`batch::batch_sensitivity_svg`, `surrogate_sections_svg`, `cross_validation_svg`, and
`top_down_iteration_progress_svg` take no `PlotOptions` and draw the default sizes. `svg_grid_with_title` takes
the size of its title as an input, so a caller that scales the text of its panels passes their title size.

`PlotOptions::interpreter` (`TextInterpreter`, shared names `tex` and `none`) decides whether markup is processed in
titles, axis labels, color-key labels, scene axis names, truss key labels, and the unit labels of candidate slices.
The styled projection and the region-evolution figures also apply it to their panel titles, legend entries, and
notes. `TextInterpreter::Tex`, the default, draws a power such as "^3" or "^-2" as a superscript, so "volume (m^3)"
reads m³; `TextInterpreter::None` shows every character as written. Tick labels are numbers that the figure writes,
so their powers of ten stay superscripts. DesignOptPy also accepts `"latex"`, which typesets text with an external
LaTeX installation; an SVG writer has no typesetting engine, so `TextInterpreter::from_name("latex")` is `None`.

`PlotOptions::set_figure_size(size, units)` sets `width` and `height` from a physical size in a `LengthUnit`
(`px`, `pt`, `in`, `cm`, `mm`) at 96 pixels per inch, rounded to whole pixels. SVG and CSS define the pixel as
1/96 inch, so the figure has this size when it is printed or embedded at its natural size. The text sizes keep
their pixel values, so a smaller figure shows relatively larger text. Units relative to the screen or the system
font do not exist: an SVG file has neither.

```rust
use designopt_plotting::{LengthUnit, PlotOptions, TextInterpreter};

let mut options = PlotOptions {
    label_font_size: 20.0,
    interpreter: TextInterpreter::None,
    ..PlotOptions::default()
};
// 8 cm by 6 cm: 302 by 227 pixels at 96 pixels per inch.
options.set_figure_size([8.0, 6.0], LengthUnit::Centimeters)?;
assert_eq!((options.width, options.height), (302, 227));
# Ok::<(), designopt_core::DesignOptError>(())
```

Layout rules:

- The title, an optional method note, and the legend sit above the data area, so a legend never
  covers data. A legend that leaves less than 60 pixels of data height returns an error. A line break
  in a legend label starts a new line of that entry; its row grows by one legend row per line, and
  the key sits at the middle of the lines. An abbreviated label stays on one line.
- A legend entry whose text the caller gives (a `Series2d`, `Band2d`, `BoxOverlay`, `ColorCategory`, or
  `SceneLegendEntry` label, a Bayesian curve, mean, or earlier-design label, or a projection layer label) is drawn
  only when the label is not empty, and a figure without entries draws no legend, as DesignOptPy `legend_valid`
  does. The marks of an unlabeled entry stay drawn: a key without text would name nothing.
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
  This rule holds for the generic history and curve figures. The SSO run-history, region-evolution, and
  projection views use an open upward triangle as a data marker; they draw no such mark, and a missing value
  breaks their lines and counts in `skipped`.
- Figures with one screen scale on both axes (`truss_svg`, `ellipse_svg`, `convex_hull_svg` with two
  coordinates, `surrogate_svg`, 3D scenes, and spatial views whose two axis labels end with the same unit in parentheses, such as
  "(mm)", or set by `PlotOptions::equal_aspect`, and `diagnostic_svg` with `equal_aspect: Some(true)`) share one tick step. Such a
  figure is saved at exactly `width` x `height` pixels, so it keeps its shape (square, landscape, or portrait). Wide content
  fills the width of the data area at one scale and gets a lower data area, centered between the bands above and below it,
  with equal empty bands above and below; tall content fills the height and is centered between the margins, with empty
  bands left and right. The tick labels and axis labels move with the data area; the title, method note, and legend stay
  at the top, and the count note stays at the bottom. Unless both ranges are explicit, a data area of wide content keeps
  at least the height that it has in a 200-pixel figure, and the vertical range grows to fill it. Only figures that cap
  the height of their data area, such as `intervals_svg` with few rows, are lower than `height`.
  The contour and pairwise panels of `point_optimization_results_svg` use one scale when their two design spans differ by at most a
  factor of four (with `use_design_space_as_axis_limits`; otherwise independent scales), and the two-variable design panel of
  `pareto_archive_svg` and the projections of `scalarized_objectives_svg` keep independent scales; `equal_aspect` set to `Some`
  overrides these rules. The history panels of the
  point-result views, including the per-variable figures of `design_variable_summaries_svg`, keep independent scales.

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
- `ColorChoice::Name(name)` matches a stored name such as `sky-blue` under the choice-name rule of `designopt_core::choice_names`. The ten
  unnamed Tol palettes reject every name request.
- An unknown name or an index outside the palette is an input error before any output.
- The last row of `muted`, of every unnamed Tol palette, is the author's color for missing data. The
  functions return it as an ordinary row and never resample a palette.
- `TolPalette::from_name` takes the names of the table under the choice-name rule of `designopt_core::choice_names`, as DesignOptPy does.

```rust
use designopt_plotting::palettes::{ColorChoice, TolPalette, color_palette_tol};

let grey = color_palette_tol(Some(&[ColorChoice::Index(-1)]), TolPalette::Bright)?;
assert_eq!(grey, vec![[0xBB, 0xBB, 0xBB]]);
# Ok::<(), designopt_core::DesignOptError>(())
```

## Run folders, figure index, and default viewer

The `output` module serves programs that save their figures and show them to a person.
It uses the Rust standard library, and `serde_json` to read the manifest of a frame sequence.

| Function | Behavior |
| --- | --- |
| `create_run_folder(parent, name)` | Creates and returns the new absolute folder `parent/name/YYYY-MM-DD_HH-MM-SS`. The time is UTC. |
| `create_run_folder_at(parent, name, time)` | Does the same for a supplied time, for example in a test. |
| `write_gallery_index(folder, title)` | Writes `folder/index.html` with every SVG and GIF file below `folder`, and one slider figure per frame sequence. Returns `None` and writes nothing when there is no SVG file, no GIF file, and no frame sequence. |
| `open_in_default_viewer(path)` | Starts the default program for an existing file or folder and returns without waiting. |

A run folder that already exists for the same second receives the suffix `_001`, then `_002`, and so on.
Each folder is created with one operating-system call that fails for an existing folder.
Thus two runs, also concurrent ones, never share a folder. DesignOptPy uses the same naming and suffix rule.
The time is Coordinated Universal Time (UTC), because the standard library cannot read the local time zone.
The parent can contain links. The `name` level must be a real folder, so created folders stay inside the parent.
`name` must be one portable folder name: not empty, `.`, or `..`, and without `< > : " | ? * / \`.

The figure index shows each SVG and GIF file and links to it with a relative link, so it keeps working after the folder moves.
Files of the folder come first, then each subfolder in sorted order. The search does not follow links.
A folder with a `frames.json` manifest of `animation::write_frame_sequence` is one animated figure: its initial
frame, a range slider (also moved with the arrow keys), the text "frame p of n", and a play button that advances at
the frame rate of the manifest and stops at the last frame. Its frames are not listed again, and its subfolders are
not searched. An inline script drives the slider; the page loads no external resource.
The page uses light or dark colors from the viewer's system setting.
A file or folder name that is not valid Unicode is an input error, because the page cannot link it.
An unreadable or invalid manifest, or one that names a missing frame file, is an input error that names the manifest.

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

The three package examples follow this pattern. `cargo run -p designopt-plotting --example export_gallery`,
`--example scientific_gallery`, and `--example point_progress_gallery` save into `RESULTS/<example>/<timestamp>`
below the current folder, write `index.html`, and open it. `--output DIRECTORY` replaces `RESULTS` as the parent folder.
`--no-show` saves without opening the viewer. These examples exist to export SVG files, so they always save.
`point_progress_gallery` runs three `designopt-point` solvers (conjugate gradients, sequential quadratic programming,
and differential evolution with the seeded generator `ChaCha8Rng::seed_from_u64(0)`), evaluates each objective
background once with `objective_landscape`, and also writes frame sequences, and, built with `--features gif-export`,
one GIF file.

## Saved formats and PNG copies

`FigureFormat` names the formats of a saved figure with the DesignOptPy names: `Svg` (`"svg"`, the default),
`Png` (`"png"`), and `Pdf` (`"pdf"`), with `as_str`, `from_name` (choice-name rule), and `is_available`. SVG is the native
format of every figure and always available.

PNG copies need the optional Cargo feature `figure-export`: `cargo build -p designopt-plotting --features
figure-export`. It adds `resvg`, the renderer of the `gif-export` feature, and no other crate; a default build has
neither. `FigureExporter::new()` loads the system fonts once. `write_png(&plot, path, scale)` rasterizes the SVG on
white at `scale` raster pixels per SVG pixel (finite in `(0, 8]`; 2 gives 200 pixels per 100 SVG pixels, the 200 DPI
raster resolution of DesignOptPy, and is the scale of the example programs) into a PNG of `ceil(width * scale)` by `ceil(height * scale)` pixels, each side at most
16384 pixels and the area at most 16,777,216 pixels. `png_raster_size(size, scale)` returns that raster size, or the
error of `write_png` for a copy beyond the limits, in every build; `write_png` checks each figure with it, so a
caller can check a figure size before it draws, for example with the size of `svg_grid_size`. `write_png` writes
exactly the requested scale. `png_fitting_scale(size, scale)` returns `scale` when the copy fits, and otherwise the
largest multiple of 0.01 below it that fits, so a caller can write a large figure at a lower resolution instead of
failing: a 2560 x 1795 figure at scale 2 would need 18,380,800 pixels and gets 1.91 (4890 x 3429 pixels). The result
can be below 1 for a very large figure. The sides never shrink when the scale grows, so the first multiple that fits,
counted down from `scale`, is the largest. `SvgPlot::size()` reads the figure size from the root `width` and `height`,
as `write_png` does. The example programs use both for their PNG copies. The file is written
to a temporary sibling and published by rename, so a failed export keeps the old file. A panic of the renderer
becomes the error `Io("render PNG file <path>: the renderer panicked: <message>")` and writes no file. Text uses the system fonts: a machine without the font stack of the
figures renders a substitute font, and a machine without any font renders no text, which `font_faces() == 0` reports.
Raster pixels differ from the Matplotlib pixels of DesignOptPy; the file kind, the pixel size, and the content compare.

No build writes PDF, so `FigureFormat::Pdf.is_available()` is false. The vector converter `svg2pdf` converts the parse
tree of the `usvg` crate, and no released `svg2pdf` reads the `usvg` 0.50 tree of the `resvg` 0.50 renderer of this
crate; the newest, `svg2pdf` 0.13, reads `usvg` 0.45. A second `usvg` and `resvg` stack would load a second font
database, and the PNG and the PDF of one figure could lay out their text differently, so the crate keeps one stack
until a matching `svg2pdf` release exists. DesignOptPy saves PNG and PDF.

```rust,no_run
# #[cfg(feature = "figure-export")]
# {
use designopt_plotting::{FigureExporter, PlotOptions, history_svg, png_fitting_scale};

let plot = history_svg(&[4.0, 2.0, 1.5], &PlotOptions::default())?;
plot.write("history.svg")?;
// 2 for this 640 x 396 figure; a smaller scale only for a figure beyond the raster limits.
let scale = png_fitting_scale(plot.size()?, 2.0)?;
FigureExporter::new().write_png(&plot, "history.png", scale)?;
# }
# Ok::<(), designopt_core::DesignOptError>(())
```

An SVG file keeps its nominal size, for example 640 x 396 pixels: a vector figure has no resolution, so a viewer draws
it sharp at any zoom. The nominal size sets the display size and the ratio of text to figure (14-pixel tick labels on
640 pixels, the ratio of 10 pt on 6.4 in). A PNG copy at scale 2 of that figure has 1280 x 792 pixels.

Reloadable figure files differ between the implementations. DesignOptPy writes `<name>.pickle.gz` next to its image
files: a pickled Matplotlib figure that `load_figure` opens again as a live figure, which can be edited and rotated in
3D. DesignOptRs has no Matplotlib and no live figure object, so it writes no such file. It offers instead: the SVG
file, which a vector editor (for example Inkscape) opens and edits, a 3D view as a fixed projection; azimuth frame
sequences of a 3D view with a slider and a play button in the run-folder `index.html`, and GIF rotations with the
`gif-export` feature (see "Animation: frame sequences, index slider, and GIF export"); and, for the UAV product-family
study of `designopt-examples`, `--redraw RESULTS_FILE`, which draws the figures again from the figure data of a
saved `Results.json`.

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
| `surrogate_sections_svg` | Training designs and measures, a prediction closure, and `SectionPlotOptions`. One-variable sections through the training mean: one panel per selected measure and design variable with the predicted mean, the ±2 standard-deviation band, and the projected training data. One closure call per selected variable. |
| `cross_validation_svg` | A cross-validation result as plain views (`CrossValidationData`: observed measures, held-out predictions, zero-based folds, pooled and per-fold metrics) and `CrossValidationPlotOptions`. Observed against predicted values with the identity line, one panel per measure (`pooled`) or per measure and fold (`per-fold`), with the supplied R² and RMSE in the titles and optional residual panels. |
| `classifier_training_svg` | Two-column classifier training designs, `ClassLabels` (Boolean, numeric, or text labels and an optional positive class), and optional support vectors. The rows of the positive class are the accepted group (green circles), all other rows the rejected group (red crosses); support vectors get grey rings. The legend names the classes, such as "accepted (label: 1)" and "rejected (label: -1)". |
| `classifier_training_scene` | The same groups for three-column designs as `Scene3d` points with legend entries, for composition with a decision-boundary scene. |
| `top_down_iteration_progress_svg` | A top-down learning history as plain views (`ProgressHistory`: the design-space box, the limits, the initial designs, and `ProgressRound` records with an optional `ProgressSnapshot` of training data and a prediction closure) and `ProgressPlotOptions`. One figure per selected measure and round: the predicted limit boundaries and violation regions of the model before the update (a map, slice maps, or isosurfaces), or the observed designs of a round without a snapshot. |
| `truss_svg` | Node rows, zero-based member endpoints, two projection axes, optional member scalars, and optional displacements. Signed scalars use a diverging key named by `PlotOptions::color_label` (default "member value"); the undeformed shape is dashed. |
| `diagnostic_svg` | Labeled explicit-coordinate curves/scatter, shaded bounds, and horizontal/vertical reference lines, on linear, logarithmic, or symmetric logarithmic axes. |
| `contour_svg` | Extracted two-dimensional scalar-level segments with per-level legend labels and one inline label per connected curve. Signed levels use the diverging map; negative levels are dashed. |
| `contour_overlay_svg` | Contour layers (`ContourLayer`: the segments of one `ContourData` with a label, a color, a `LinePattern`, and a line width) beneath labeled `Series2d` curves and scatters with the `diagnostic_svg` rules, on shared linear axes. The legend lists the labeled layers, then the series. Only the series records are counted. See "Sampled boundaries and spatial scenes". |
| `scene3d_svg` | Inspectable points, lines, triangles, and labels under an orthographic camera, with tick values on the edges of the data bounding box. |
| `azimuth_rotation_frame` | Frame k of one full azimuth turn of a 3D scene; every frame has one scale and size. |
| `azimuth_rotation_gif` | One full azimuth turn of a 3D scene as a looping GIF file, with its frames built on several threads in small batches (feature `gif-export`). |
| `truss_diagnostic_svg` | Undeformed/deformed overlays, area widths with smallest and largest area keys, member response colors, scalar key, and optional member numbers. Optional layer line styles and a member-number text style override the defaults in a fixed precedence. A plane truss without a camera uses Cartesian axes like `truss_svg`; other trusses are 3D scenes. |
| `truss_structure_svg` | A movable-node truss (`TrussStructureData`: base nodes with NaN at the movable coordinates, members, loads, supports, areas, designs, and displacements) and `TrussStructureOptions`: the initial, optimized, and sampled trusses with their magnified deformed copies, the support wall, load arrows, optional support triangles, and a legend. Two-column nodes use 2D axes with one scale; three-column nodes are 3D scenes. See "Truss structure figure". |
| `truss_structure_with_regions_svg` | The structure figure of `truss_structure_svg` with `TrussRegionLayer` values below the trusses: per movable node, a box outline or a precomputed region slice in the coordinates of that node, with one legend entry per labeled layer. `truss_structure_scene` returns the 3D scene of such a figure for other cameras, such as the frames of an azimuth turn. See "Truss structure figure". |
| `scatter_matrix_svg` | Pairwise sample-column projections in a bounded panel grid; optional good/bad classes and a projected box in every pair panel; the full matrix shows a histogram of each variable on its diagonal. |
| `svg_grid` | A grid of generated numerical SVG panels with independent clipping and summed counts. |
| `svg_grid_with_title` | The grid of `svg_grid` with a figure title centered above it, at a given title size (18 pixels for panels with the default text sizes); an empty title gives `svg_grid`. |
| `svg_grid_size` | The size of the figure that `svg_grid_with_title` composes from a panel size, a panel count, a column count, and an optional title size, without drawing it; `svg_grid_with_title` takes its size from here, so a caller can check a figure size before a long computation. |
| `overlay_svg` | Layers of 2D geometry (`OverlayLayer`): closed polygons with a fill opacity and an optional solid, dashed, or dotted outline, polylines, and `MarkerShape` markers, in input order on shared linear axes, with one legend entry per labeled layer (see "Geometry overlays and histograms"). |
| `histogram_counts` | Bin edges and counts of the finite values with the `numpy.histogram` rules: automatic or given equal-width bins, or unit bins centered on integers (`HistogramBins`). |
| `histogram_svg` | The bars of `histogram_counts` with optional labeled vertical marker lines (`HistogramMarker`), or the note `No finite results` without a finite value. |
| `component_boxes_svg` | Box bounds of a full design, zero-based design-variable indices per component (for example `ComponentLayout::indices()` of `designopt-sso`), optional variable names, and `ComponentPlotOptions`: the box of each component in its own variables, one panel per component (an interval row, a blue outline box, or the twelve edges of a 3D box) or all components on one pair of axes or in one scene. |
| `component_regions_svg` | Precomputed `CandidateSliceData`, one slice per component in its own coordinates, optional names, and `ComponentPlotOptions`: the candidate region of each component as tiles or one overlay. |
| `ellipse_svg` | Rotated ellipse or circle from center, radii, and explicit chord count. |
| `convex_hull_svg` | Points with one or two columns and supplied zero-based hull facets (one row per facet, one index per column). One coordinate: a horizontal segment at `y = 0` between the smallest and the largest indexed value. Two coordinates: one separate segment per edge, on one scale. |
| `component_product_mesh` | Definition samples and Boolean labels of an xy component region and a z component interval: the vertices, the outward prism faces for `convex_hull_scene`, the per-projection flags, and the product dimension of their product (see "Sampled boundaries and spatial scenes"). |
| `sso_metric_views` | One SSO run history (`SsoRunHistory`): the named single-run views of a box or component run (see "SSO run histories"). |
| `sso_comparison_views` | Several box and component run histories (`SsoComparisonRun`): nine comparison views (see "SSO run histories"). |
| `batch::batch_comparison_svgs` | The drawn runs of an SSO batch (`BatchFigureRun`) and an optional box-run history: the evaluation, cost, and final-value comparison views (see "Batch comparison figures"). |
| `batch::batch_sensitivity_svg` | One one-option sensitivity selection (`SensitivityView`): last measure, total evaluations, and last purity against the option value, with the value source on the axis (see "Batch comparison figures"). |
| `component_evolution_svg` | One component in one iteration with one or two coordinates: the region at the start, after growth or before trimming, and after trimming, with the samples by class (see "Region-state evolution"). |
| `component_evolution_legend_height` | The height in pixels that the legend of `component_evolution_svg` takes from its fixed figure height, so a series panel with the legend can keep the data area of the other panels. |
| `component_evolution_scene` | The same for three coordinates as a `Scene3d` of the grown and trimmed surfaces. |
| `box_scene` | A three-dimensional box as a `Scene3d`: twelve edges and, with an opacity above zero, six faces. |
| `projection_svg` | One projection pair (`ProjectionData`): layered markers of physically infeasible, violated, rejected, and valid rows, interval guides, and the solution box, styled by `ProjectionStyle` (see "Projection figures"). |
| `population_stage_data` | A `PopulationStageHistory` of retained differential-evolution, genetic-algorithm, or particle-swarm records (borrowed arrays), a frame (`None` static, `Some(k)` animation frame), an optional `ObjectiveGrid`, and `PopulationStageOptions`. Returns the inspectable panels: layers, connectors, arrows, highlight rings and names, stack notes, legends, limits, title lines, and the static zoom. |
| `population_stage_svg` | The same inputs and `PlotOptions` (the size of each panel): draws the stage view of `population_stage_data`. Every frame of one history has the same size. |
| `bayesian_frame_svg` | A `BayesianFrame` of a one-variable Bayesian run (design grid, surrogate mean and standard deviation, optional objective curve, earlier and new designs, and a `BayesianAcquisitionPanel`), `BayesianFigureOptions`, and `PlotOptions`. Draws the prediction with its 95 % band (mean ± 1.96 standard deviations) above and the acquisition of the previous model below, on one design axis; an acquisition at most `1e-12` times the scale of its `AcquisitionZeroTest` shows a note instead of a curve. `interval_95`, `is_numerically_zero`, and `upper_limit` return the drawn decisions. The panel's `acquisition_kind` (`BayesianScoreKind`) names a modeled-feasibility score: `A × PF` and `acquisition: <name> (<A>) × probability of feasibility (PF)` for `FeasibilityWeighted`, `probability of feasibility` and `acquisition: probability of feasibility (PF); no feasible observation yet` for `Feasibility`, each with the second title line `of the previous models; dotted line: selected design`. |
| `bayesian_history_svg` | A `BayesianHistory` of a Bayesian run of any dimension (initial incumbent, `BayesianHistoryRecord` values with iteration, best objective, and candidate scores, and the completed iteration count), `BayesianFigureOptions`, and `PlotOptions` (the size of each panel). Draws the best objective as a step line above, on a logarithmic axis when its positive values span more than two decades (`objective_axis_is_logarithmic`), and the largest acquisition value of each record from 0 below; gaps in the retained iteration numbers break both lines, and a record without candidate scores breaks only the acquisition line (`segments`). Needs no model. With records of a modeled-feasibility kind (`BayesianHistoryRecord::acquisition_kind`), the lower panel draws one series per kind (`acquisition_series`: circles, diamonds, squares), never joins two kinds, and names the `largest` / `search score` with the score of each kind in its title and legend. |
| `point_optimization_results_svg` | The recorded designs and scalars of one point-optimization run, with an optional evaluated landscape and gradient arrow of a two-variable result: design and objective histories, optional normalized, per-variable, and pairwise projection panels, objective contour, and surface, in one figure grid. See "Point-optimization result views". |
| `design_variable_summaries_svg` | The recorded designs and bounds of one point-optimization run (`DesignHistoryData`): one figure per design variable with its value, final-minus-current, and normalized histories stacked on one iteration axis. See "Point-optimization result views". |
| `scalarized_objectives_svg` | The raw objective rows (`k >= 2` columns, `+inf` unavailable) and recorded scalars of a scalarized run (`ScalarizedObjectiveData`): raw histories and projections colored by the recorded scalar in a `k` by `k` matrix, final-minus-current panels, and the normalized columns. See "Point-optimization result views". |
| `pareto_archive_svg` | A Pareto archive (designs and objectives), an optional final population, and the bounds: the sorted front in objective space with ringed non-archive members, and the archive designs, linked by first-objective colors. See "Point-optimization result views". |
| `gradient_progress_svg` | Retained gradient steps of a two- or three-variable run (`GradientProgressData`): a local view of one step with the gradient and search-direction arrows, beside the accepted path in the whole design space. One frame per step. |
| `line_search_progress_svg` | The trials of one line search (`LineSearchTrace`): step size against objective, by phase, with the selected step, its kind (`LineSearchSelection`), and an optional caller-evaluated curve. One frame per trial. |
| `constraint_progress_svg` | A constrained run (`ConstraintProgressData`): the design path with feasibility markers, constraint boundaries, and the infeasible region, beside the objective and the largest-violation histories. One frame per path row (two variables). |
| `objective_progress_svg` | A recorded path, optional populations, and contour slices (`ObjectiveProgressData`) in coordinate-pair panels beside the objective history, drawn with one of the six `HistoryRenderer` values of `line_type`. One frame per path row. |
| `population_progress_svg` | The retained generations of a population run (`PopulationProgressData` with `PopulationFrame` records): the current and the next population in the lower triangle of the selected variables (`population_matrix_pairs`, at most 11 variables). One frame per generation. |
| `objective_landscape` | A fixed design, two coordinates, their limits and bounds, `LandscapeOptions`, and a batch closure: evaluates the scalar on the grid of the slice and returns a `LandscapeGrid` (cap checked before the first call). `LandscapeGrid::contours` gives a progress-view background, `LandscapeGrid::data` the dashboard landscape. See "Objective landscapes". |

Use `BoxOverlay { lower: [x_low,y_low], upper: [x_high,y_high], color: [r,g,b], label }` for solution rectangles.
An empty `label` gives no legend entry.
Overlays retain caller-defined geometric meaning. They do not classify samples.
Automatic axes include these rectangles.

`PlotOptions` exposes `title`, `x_label`, `y_label`, `width`, `height`, `x_limits`, `y_limits`, `max_points`,
`color_label`, `equal_aspect`, `x_scale`, `y_scale`, the text sizes `text_font_size`, `axes_font_size`,
`label_font_size`, `title_font_size`, and `legend_font_size`, and `interpreter` (see "Text sizes and markup").
`set_figure_size` sets `width` and `height` from a physical size. `color_label` names the color key of `heatmap_svg` and `truss_svg`.
`x_scale` and `y_scale` (default `AxisScale::Linear`) select the axis scales of `history_svg`, `history_xy_svg`,
and `diagnostic_svg`; every other plot function rejects a scale that is not linear (see "Axis scales").
`equal_aspect` set to `Some(true)` or `Some(false)` overrides the shared-unit rule of the spatial views and
the one-scale default of `surrogate_svg`, and sets the scales of `diagnostic_svg`; `None` keeps the rule of
each function, which is independent scales for `diagnostic_svg`.
Use `PlotOptions::default()` for a 640 by 396 pixel plot (the landscape shape of "Figure shapes and sizes") on white
and 100000-item input limit, with 12-, 14-, 16-,
18-, and 14-pixel text (general text, tick labels, axis labels, titles, legend entries) and `TextInterpreter::Tex`.
The default gives 14-pixel tick labels on a 640-pixel width, the ratio of the Matplotlib defaults.
For a figure scaled to one journal column, larger text sizes, or a smaller `width` and `height`, give larger text.
The SSO views (`sso_metric_views`, `sso_comparison_views`) take `style::FigureColumn` instead.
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

## Geometry overlays and histograms

`overlay_svg(layers, &OverlayOptions, &PlotOptions)` draws layers of 2D geometry on one pair of linear axes, in input
order, so later layers lie on top. `OverlayGeometry::Polygon` is a closed polygon with its vertices in boundary order,
a fill opacity in `[0, 1]`, and an optional outline pattern (`LinePattern`); a convex region of two coordinates drawn
from its vertices is exact. `OverlayGeometry::Polyline` is an open line, broken at nonfinite points.
`OverlayGeometry::Markers` are separate `MarkerShape` glyphs of a given size. Line widths and marker sizes are pixels in
`(0, 32]`. Dash lengths scale with the line width (dashes of 3.7 and gaps of 1.6 widths, dots of 1 and gaps of 1.65
widths, the Matplotlib patterns), so a pattern keeps its look at every width. A polygon with a nonfinite vertex is
omitted whole and counts its vertices in `skipped`; a nonfinite polyline point or marker is omitted and counted. A
labeled layer gets one legend entry whose key shows its geometry, also without points, so a legend can name a kind of
geometry that unlabeled layers draw. `OverlayOptions::integer_x_ticks` puts only integer ticks on the horizontal axis.
The axes follow the spatial-view rule of one screen scale (equal units in parentheses, or `equal_aspect`).

`histogram_counts(values, bins)` returns `HistogramCounts { edges, counts, finite, skipped }` with the rules of
`numpy.histogram`. `HistogramBins::Auto` takes `min(10, max(1, ceil(sqrt(n))))` equal-width bins for `n` finite values,
`Equal(k)` takes `k`, and `Integers` takes unit bins centered on the integers from the smallest to the largest value.
Equal-width edges follow `numpy.linspace` (`lo + i * step`, last edge exactly `hi`), and a constant sample takes the
range `[v - 0.5, v + 0.5]`. A value on an inner edge belongs to the bin on its right; the last bin also holds the
largest value. The edges must strictly increase in floating point, as `numpy.histogram` requires, so equal-width
edges that coincide are an input error. One value `v` in one bin gets the distinct edges `v ± 0.5` for magnitudes
below 2^52 (about 4.5e15); at 1e16 both edges round to `v`. `Integers` needs magnitudes below 2^52, where every
half-integer edge is exact. `histogram_svg(values, bins, markers, &PlotOptions)` draws the bars in blue with white
edges and each `HistogramMarker` as a vertical 2.1-pixel line in the neutral color, solid or dashed, named in the
legend when labeled. Without a finite value, the figure shows `No finite results` and no axes. Both figures draw
linear axes only.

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

`history_svg`, `history_xy_svg`, and `diagnostic_svg` honor the scales. The point-result views
(`point_optimization_results_svg`, `design_variable_summaries_svg`, `scalarized_objectives_svg`, `pareto_archive_svg`)
choose the scales of their history panels from their `line_type` renderer and reject a caller scale. Every other plot function returns the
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
the scales from `renderer.x_scale()` and `renderer.y_scale()`. Names follow the choice-name rule of `designopt_core::choice_names`, as in DesignOptPy.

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

This route covers other histories, caller-supplied sections, and uncertainty envelopes.
Retained SSO metrics have their own view suites (see "SSO run histories"), and SSO batches have the batch figures
of the module `batch` (see "Batch comparison figures").
`surrogate_sections_svg` builds the sections of a model itself (see "Surrogate model sections").
The caller selects actual record coordinates and supplies missing evidence explicitly.
It also selects uncertainty bounds. Shading alone does not establish probability calibration.
`svg_grid(plots, columns)` combines at most 64 generated panels and 64 MiB of source SVG.
Panels are 240 to 8192 pixels wide and 100 to 8192 pixels high, because figures that cap the height of their data area
(such as `intervals_svg` with few rows) can be lower than `height`. Equal-scale figures keep their requested size, so a grid
of such panels of one size fills every cell and its rows line up.
Child view boxes retain their axes and spacing. Independent identifiers prevent cross-panel clipping errors.
Counts sum child counts. Repeated observations count once per displayed panel.
`scatter_matrix_svg` renders distinct column pairs with supplied names and optional lower-triangle selection.
Each variable has one range from all its finite values, so panels of one matrix row or column align.
Its total repeated sample records must fit `max_points`.
`cross_validation_svg` draws a cross-validation result itself (see "Cross-validation panels").

## Population stage views

`population_stage_svg(history, frame, contour, options, plot)` replays one retained generation of a
population optimizer, a port of the stage figures of DesignOptPy (`plot_population_progress` with
`stage`). The records borrow the arrays of a result: `PopulationStageRecord::DifferentialEvolution`
(donor indices, donor and trial vectors, acceptance), `GeneticAlgorithm` (parents, offspring,
mutated designs, and the three masks), and `ParticleSwarm` (next swarm, velocities, personal and
global best positions). `designopt_examples::population_stages` converts `designopt-point` results.

- Differential evolution and the genetic algorithm draw four panels per coordinate pair, one per
  stage (donor selection, donor vectors, recombination, survivor selection; or parent selection,
  crossover, mutation, survivor selection), with one legend above each stage panel of the first
  pair. The survivor legend counts each decision, such as `target kept: 57`. Particle swarm draws
  one panel per pair with one legend above all panels.
- Pairs: without `selected_pairs`, the first `MAX_STAGE_PAIR_ROWS` (3) pairs, or `MAX_SWARM_PANELS`
  (9) for particle swarm, in lexicographic order; the title names the cap. `selected_pairs` keeps
  its order and orientation (`[across, up]`, zero-based); one selected pair gives the four stages a
  two-by-two grid. `number_of_rows` and `number_of_columns` set the particle-swarm grid only.
- One decision is traced through the panels by near-black rings, links, and ring names: the first
  accepted target, the first couple that crossed over, or the particle with the largest velocity.
  At most `MAX_CONNECTED_GROUPS` (12) decisions per panel get connector lines or velocity arrows,
  evenly spaced by index; the markers show every design.
- A stack note counts the designs within `STACK_TOLERANCE` (0.5 %) of the bound range of the most
  crowded point, for example `74 kept, 26 discarded here`, because a converged population draws as
  one dot.
- `frame: None` draws the last record as a static view: legend entries without a marker are
  removed, and each variable whose designs fill at most 15 % of its axis range is zoomed (with grey
  edge triangles for markers outside the window); panels with one screen scale zoom only when every
  variable qualifies. `frame: Some(k)` draws an animation frame: the same limits in every frame (the
  bounds, or the observed populations, without zoom), every legend entry in its slot (faded when
  absent), and one figure size for all frames, so `animation::write_frame_sequence(folder,
  "differential_evolution_progress", frame_count, &animation, |k| population_stage_svg(..., Some(k), ...))` writes
  them as a numbered sequence that the run-folder `index.html` plays with a slider.
- `plot.width` and `plot.height` are the size of each panel; about 330 by 300 pixels give the
  proportions of the DesignOptPy figure. The one-column print layout of DesignOptPy
  (`column="single"`: a four-panel cap, a two-column grid, wrapped texts, and scaled marks) is not
  ported; set a smaller `plot.width` and `plot.height` for a column figure.

## Surrogate model sections

`surrogate_sections_svg(training_designs, training_measures, predict, options)` draws one-variable sections of a fitted model.
The center is the column mean of the training designs.
For each selected design variable, the function calls `predict` once with `interpolation_points` query rows (default 100).
The rows hold the center, and the varied column runs in equal steps from its training minimum to its training maximum.
The closure returns a `SectionPrediction { mean, standard_deviation, includes_observation_noise }`
with one row per query row and one column per measure.
The figure has one panel per selected measure (rows) and selected design variable (columns), in column order.
Panels of a row share the vertical range, and panels of a column share the horizontal range.
Each panel shows the predicted mean, the band of the mean ±2 standard deviations when the prediction has deviations,
and the training data projected onto the variable and the measure.
A note states the largest band half-width of each measure and whether the band includes observation noise.
`plotted` counts the training points over all panels. The training data must be finite, so `skipped` is zero.

`SectionPlotOptions` holds `interpolation_points`, `design_variable_names`, `measure_names`, `show_uncertainty`,
`variable_indices`, and `measure_indices`, with the names and defaults of DesignOptPy `plot_surrogate_sections`,
and `panel_width`, `panel_height`, and `max_points`. The default names are `x1`, `f1`, and so on.
The function checks every option before the first `predict` call. A malformed prediction is an `Evaluation` error.

A section holds all other variables at the training mean. It can pass through variable combinations that the
training data do not contain, and it does not show interactions away from the mean.
A projected training point can lie far from a correct section, because its other coordinates differ from the mean.
For a Gaussian marginal prediction, the band holds the response with a probability of about 95 %.
This crate does not depend on `designopt-surrogate`. The rustdoc of `surrogate_sections_svg` shows the conversion
from a surrogate model.

```rust
use designopt_plotting::{SectionPlotOptions, SectionPrediction, surrogate_sections_svg};
use ndarray::{Array2, ArrayView2, array};

let designs = array![[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [1.0, 2.0]];
let measures = array![[0.1], [1.0], [4.1], [5.0]];
// An affine model with a constant standard deviation stands in for a fitted surrogate.
let mut predict = |query: ArrayView2<'_, f64>| {
    let mean = query.dot(&array![[1.0], [2.0]]);
    Ok(SectionPrediction {
        standard_deviation: Some(Array2::from_elem(mean.dim(), 0.2)),
        mean,
        includes_observation_noise: Some(true),
    })
};
let options = SectionPlotOptions::default();
let plot = surrogate_sections_svg(designs.view(), measures.view(), &mut predict, &options)?;
// Two panels (one measure, two design variables), each with the four training points.
assert_eq!((plot.plotted, plot.skipped), (8, 0));
# Ok::<(), designopt_core::DesignOptError>(())
```

## Cross-validation panels

`cross_validation_svg(data, options)` compares held-out predictions with observations. `CrossValidationData` holds
the observed measures, the held-out predictions, the zero-based fold of each row, the pooled metrics, and one
optional metric record per fold (`RegressionMetricsView`: R² and RMSE per measure). The figure displays the supplied
metrics; it does not compute them again.

- `CrossValidationPanels::Pooled` (`"pooled"`, the default) draws one panel per measure with the rows of all folds.
- `CrossValidationPanels::PerFold` (`"per-fold"`) draws one panel per measure and fold: the folds are the sorted
  distinct values of `fold_index`, the panel of fold `k` shows its rows, and its title starts with `fold <k + 1>`.
  At most `max_columns` folds share a row, and each measure starts a new row. With `show_metrics`, `fold_metrics`
  must hold one record per fold (its length is the largest fold plus one); a `None` record reads "unavailable".

All panels of one measure share one range, so the folds compare directly; both axes of a panel have that range and
one screen scale, so the distance of a point from the identity line is its error in the units of the measure.
`show_residuals` adds a residual panel (prediction minus observation) below each panel. `plotted` counts every drawn
marker over all panels, and `max_points` bounds that count; a nonfinite pair or residual is omitted and counted in
`skipped`.
`CrossValidationPlotOptions` holds `panels`, `measure_names`, `show_reference_line`, `show_metrics`,
`show_residuals`, and `max_columns` with the names and defaults of DesignOptPy `plot_cross_validation_predictions`,
and `panel_width`, `panel_height`, and `max_points`. A figure holds at most 64 comparison panels.
Fold metrics show how much the out-of-fold error varies between folds; a pooled metric hides that spread.

## Classifier training data

`classifier_training_svg(samples, labels, support_vectors, options)` draws two-column classifier training designs,
and `classifier_training_scene(samples, labels, support_vectors)` returns three-column designs as `Scene3d` points.
`ClassLabels` holds Boolean, numeric, or text labels and an optional positive class. The rows whose label equals the
positive class (`==`) form the accepted group; all other rows form the rejected group. The default positive class is
`true`, the largest numeric label, or the last distinct text label in code-point order, as in DesignOptPy
`plot_classifier_training_data_2d` and `_3d`. A numeric or text class that equals no label and a NaN label are input
errors. The legend names the classes: "accepted (label: p)", and "rejected (label: o)" for one other label,
"rejected (other labels)" for more, or "rejected (no other label)" for none. Support vectors are grey rings in 2D and
grey disks under the class markers in a scene; their legend key appears when at least one support vector is supplied.
`plotted` counts the training rows. The figure shows training data; it does not evaluate the classifier.

```rust
use designopt_plotting::{ClassLabels, PlotOptions, classifier_training_svg};
use ndarray::array;

let samples = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
let labels = ClassLabels::Numeric { labels: &[-1.0, 1.0, 1.0], positive_class: None };
let plot = classifier_training_svg(samples.view(), labels, None, &PlotOptions::default())?;
// The largest label, 1, is the positive class.
assert!(plot.svg.contains("accepted (label: 1)") && plot.svg.contains("rejected (label: -1)"));
# Ok::<(), designopt_core::DesignOptError>(())
```

## Learning progress

`top_down_iteration_progress_svg(history, options)` draws the progress of top-down active learning: one figure per
selected measure and round, in measure-major order. `ProgressHistory` holds the design-space box (two or three
design variables), one lower and one upper limit per measure (infinite for an absent limit), the optional initial
designs, and the retained rounds. Each `ProgressRound` holds its one-based iteration number, its selected designs,
and an optional `ProgressSnapshot`: the training designs and measures of the model before the update and a
prediction closure.

- A round with a snapshot predicts its grid once, in batches of at most `prediction_batch_size` rows (default
  10000; `None` is one call per grid), and reuses the predictions for every measure. Two design variables give a map
  with the predicted limit contours (lower dashed, upper solid), the hatched predicted violation region, the training
  designs with crosses at observed violations, and the selected designs. Three design variables give limit
  isosurfaces in a scene, or, with `slices: Some(k)`, `k` maps at the centers of equal slabs of the third variable.
- `PlotDomain::Training` (`"training"`, the default) queries the model inside the training extrema and greys the
  rest of the box; `PlotDomain::DesignSpace` (`"design_space"`) queries the whole box and outlines the training range.
- A round without a snapshot gives an observation-only figure, which calls no model: the initial designs and the
  selected designs of all earlier rounds, over a grey box, with the title `model snapshot unavailable` and
  `ProgressFigure::model_available` false. Observations locate measured designs but cannot reconstruct a boundary.
- The default selection holds the rounds that evaluated a design or keep a snapshot. `maximum_figures` (default 512)
  bounds the figures of a call; the selection, the budget, and every other input are checked before the first
  prediction.

`ProgressPlotOptions` holds `interpolation_points`, `isosurface_points`, `plot_domain`, `measure_indices`,
`iterations`, `design_variable_names`, `measure_names`, `equal_aspect`, `slices`, `max_columns`, `maximum_figures`, and
`prediction_batch_size` with the names and defaults of DesignOptPy `plot_top_down_iteration_progress`, and `width`,
`height`, `slice_width`, and `max_points`. A map or volume figure is `width` x `height`, by default the square
480 x 480 pixels: a map of two design variables and a 3D view fill a square region. A slice figure, a grid of slice
panels, is `slice_width` wide (default 640, the full column width) and takes the height that its panels need.
DesignOptPy `figure_options` and the artist style options have no counterpart, and `slices`
is at most 64. `plotted` counts the drawn designs, and `max_points` bounds them in each figure (in a slice figure,
those that its slabs hold). The rustdoc of `top_down_iteration_progress_svg` shows the
conversion from a learning result of `designopt-surrogate`.

```rust
use designopt_core::DesignBox;
use designopt_plotting::{
    ProgressHistory, ProgressPlotOptions, ProgressRound, ProgressSnapshot,
    top_down_iteration_progress_svg,
};
use ndarray::{Array2, ArrayView2, Axis, array};

let space = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?;
let training = array![[0.0, 0.0], [1.0, 1.0], [0.2, 0.9]];
let measures = array![[0.0], [2.0], [1.1]];
let (first, second) = (array![[0.25, 0.5]], array![[0.75, 0.5]]);
// The measure x1 + x2 stands in for the pre-update model of round 1; round 2 keeps no snapshot.
let mut model = |x: ArrayView2<'_, f64>| -> designopt_core::Result<Array2<f64>> {
    Ok(x.sum_axis(Axis(1)).insert_axis(Axis(1)))
};
let mut history = ProgressHistory {
    design_space: &space,
    lower_limits: &[0.5],
    upper_limits: &[1.5],
    initial_designs: Some(training.view()),
    rounds: vec![
        ProgressRound {
            iteration: 1,
            selected_designs: first.view(),
            snapshot: Some(ProgressSnapshot {
                training_designs: training.view(),
                training_measures: Some(measures.view()),
                predict: &mut model,
            }),
        },
        ProgressRound { iteration: 2, selected_designs: second.view(), snapshot: None },
    ],
};
let options = ProgressPlotOptions { interpolation_points: 21, ..Default::default() };
let figures = top_down_iteration_progress_svg(&mut history, &options)?;
assert!(figures[0].model_available && !figures[1].model_available);
// Round 2 shows the three initial designs and the design of round 1, and its own design.
assert_eq!(figures[1].plot.plotted, 5);
# Ok::<(), designopt_core::DesignOptError>(())
```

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
`contour_overlay_svg(layers, series, options)` draws contour layers beneath labeled series, for example the
objective contours and the constraint boundaries of a lesson under the search paths of its runs. Each `ContourLayer`
draws the segments of one `ContourData` as polylines in one color, `LinePattern`, and line width (finite in `(0, 32]`).
The layer lines and their legend keys keep the exact layer color: unlike the series lines, a light color such as
`style::FIELD_LINE_COLOR` is not darkened, so a light background layer recedes behind the data. The series follow the
`diagnostic_svg` rules. Layer segments are geometry, not records: `plotted` and `skipped` count the series records only, while the
segment endpoints, omitted cells, and series records together must fit `max_points`. One screen scale follows
`PlotOptions::equal_aspect`, or the shared-unit rule of the spatial views. An empty layer slice draws the series alone.
`isosurface_scene` creates colored triangles while leaving missing-cell evidence in the source data.
It accepts at most one million triangles and 64 levels.

`Scene3d` contains inspectable `Point3d`, `Line3d`, `Triangle3d`, and `Label3d` vectors.
These primitives support classifier samples and support markers (`classifier_training_scene`), spatial trajectories,
hull facets, and candidate-region boundaries.
`Camera3d` sets finite azimuth/elevation, original axis labels, and optional independent axis normalization.
The default retains relative physical lengths. A scene has no screen axes; its numerical scale is the bounding box
of the data, drawn as thin grey edges under the data. For each original axis with a nonzero extent, one box edge
carries tick labels in the original units and the axis name from `Camera3d::axis_labels`: the lowest edge for an
axis that runs mostly horizontally on the screen, the leftmost edge otherwise. Uniform screen scaling preserves
projected shape. An edge whose projection is shorter than 40 pixels gets no ticks and no axis name, as in a view
along that axis. A note states the camera angles and whether each axis is normalized separately.
Triangles are shaded by their angle to the viewing direction. Dashed segments are drawn first and labels last.
A label that would overlap an earlier label is left out; a note under the scene counts such labels,
and they do not count in `plotted`.
`Scene3d::legend` holds optional `SceneLegendEntry { label, color, symbol }` entries; `isosurface_scene` names its levels there.
`Scene3d::axis_limits` holds an optional finite, ordered `[low, high]` range per coordinate, such as the design-space
ranges; the box then covers these ranges and the data, so figures of one design space share one frame. `None` fits
the box to the data. `Scene3d::title` is an optional title of the scene, such as an evolution panel title;
`scene3d_svg` writes it as the plot title. A figure has one title line, so a scene title together with a nonempty
`PlotOptions::title` is an input error.
The room for the box tick labels and axis names comes first from the text heights: 58 pixels below and beside the box
and 16 pixels above it at the default sizes. Beside the box the text is horizontal, so it needs its width. When the
text beside the box comes closer than 8 pixels to a side of the figure, or passes the data area toward a color key,
`scene3d_svg` lays the view out again with a smaller box, so a long axis name such as `Mass of four [g]` stays inside
the figure. The text also fits only when it lies between the top and the bottom of the figure and no axis name crosses
a tick label or another name; each text line is measured as a box one font size high. An axis name that would cross
one moves outward, away from the box, until it keeps 4 pixels clear. The box keeps at least 80 pixels of width while
the names fit in one of three forms, tried in order: one line; two lines, broken at the space that keeps the wider line
narrowest; two lines, with the name of a mostly vertical axis turned to read upward along its edge, like the label of a
vertical 2D axis. When none fits, the box shrinks below 80 pixels, down to the width at which an axis would lose its
ticks and name. The rooms below and above the box hold the measured text. The new layout is drawn at exactly the scale
chosen from the measured text, never larger than the first one, and its text is checked again. The new layout keeps
the data area of the first layout: the smaller box and its text are centered in the data height of the first layout,
so the color key keeps its length. The data area grows only when the text needs more height than a first data area
that wide content made lower than its room, and at most to that room. Every 3D view keeps its requested figure size
(see the equal-scale rule of "Figure style"). At the figure sizes
480 x 480, 420 x 460, 420 x 360, and 640 x 396, names as long as `Mass of all four propellers [g]` fit at the tested
camera angles, with and without a color key. A view whose text fits keeps its layout; explicit `x_limits` or
`y_limits` keep it too.
Rendering uses parallel viewing rays, called orthographic projection.
Mean-depth sorting approximates occlusion. Intersecting triangles can render with imperfect occlusion.
Missing primitives are omitted and counted once. Combined primitive count, including labels, must fit `max_points`.

The translucent triangles of one color and opacity form one surface, written as one SVG group. The group carries
the opacity and the shared style (`fill` and `stroke` set to `currentColor`, the seam stroke, and the line join);
each face writes only its shaded `color` and its vertices, rounded to 0.1 pixel and written as one move and two
relative steps. A vertex moves by at most 0.05 pixel, and a vertex of two faces stays at one position. Inside the
group the faces are opaque and drawn far to near, with a 0.4-pixel stroke in the face color that closes the
anti-aliasing seams between neighbors.

`Triangle3d::closed_surface` marks a face of a closed surface with outward winding. `candidate_slice` sets
`CandidateSliceData::closed_surface` only when its returned 3D faces form a closed surface: every edge belongs to
exactly two faces, which traverse it in opposite directions. The check is exact and runs after the map to physical
coordinates: the crossing triangles in grid-edge identity (two tetrahedra can compute one crossing with different last
bits) must form a closed surface, and no face dropped as a repeat of a returned face may have area and wind against
it. A planar sheet, or a region one grid layer thin whose two sides round to one plane, stays unmarked. Marching tetrahedra in `isosurfaces_3d` order
each face toward the values above the level, decided exactly from the case orientation of each tetrahedron (the sign of
the determinant of its integer corner offsets), so the order holds for any finite axes. `candidate_slice_scene`,
`truss_structure_scene`, and
`component_evolution_scene` copy the mark to their triangles. A translucent marked face that turns away from the
viewer, a back face, is not written: a viewing ray enters a closed surface through a front face first, and inside
the group only the nearest face shows, so a back face never shows. This is called back-face culling. The written
faces of a closed surface take a 0.8-pixel seam stroke instead, because the back faces no longer fill their seams;
the silhouette grows by 0.2 pixel. About half of the faces are back faces, so a figure with large region surfaces
becomes about half as large, and it renders faster. Open surfaces, unmarked faces, and opaque faces keep both sides.
`plotted` still counts every surface triangle, and `SvgPlot::hidden_back_faces` counts the culled faces. The count
note adds them, as in `shown: 64 points, 163 segments, 119880 surface triangles (48218 hidden back faces not drawn);
omitted as nonfinite: 0`; a figure with its own count note, such as the truss figures, appends
`; hidden back faces not drawn: N`.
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

`component_product_mesh(xy_samples, xy_inside, z_samples, z_inside)` builds the display surface of the product
of a two-variable component region (the xy plane) and a one-variable component interval (the z axis). Its inputs
are the definition samples of the two candidate regions and one Boolean label per sample row; `true` accepts the
row. It returns a `ComponentProductMesh`: two `vertices` rows per accepted xy sample in input order (at the
smallest and at the largest accepted z value), outward-oriented triangle `faces` as zero-based vertex rows,
`projection_defined = [xy, z]`, `has_definition()` when both flags hold, and `product_dimension`. Each flag uses
only the evidence of its own component, so one missing component does not erase the other projection.
The product of a convex polygon and an interval is a prism. The faces are therefore the prism over the convex
hull of the accepted xy samples, found with Andrew's monotone chain: the bottom cap, the top cap, and two side
triangles per hull edge, `4h - 4` triangles for `h` hull vertices. Every directed edge occurs once and its
reverse once, so the surface is closed. A point, a line, or a plane (`product_dimension` 0, 1, or 2) spans no
volume and has no faces. `product_dimension` is `None` without a definition and when an orientation value
overflows; coordinates up to `1e153` in magnitude never overflow. The orientation test has no tolerance, so
nearly collinear samples give a thin prism. The surface is a sample envelope for display. It does not certify
that a design inside it is good, and for a nonconvex region, such as a corner-removal region, it can cover more
than the region. Render a mesh with faces with `convex_hull_scene(mesh.vertices.view(), mesh.faces.view())`,
which needs at least one facet. A sample matrix with the wrong column count or a nonfinite value, and a label
count that differs from the row count, are input errors with the texts of DesignOptPy
`designoptpy.sso.plotting.component_product_mesh`, which gives the same output.

`box_scene(lower, upper, dimensions, style)` builds the scene of a three-dimensional box, for example a
candidate box. `dimensions` selects three distinct coordinates (`None` selects the first three). The scene has
12 solid edges in `BoxSceneStyle::color` of width `line_width` (default blue, width 2) and, when `alpha` is above
zero (default 0), two triangles per face at that opacity; a fully transparent face adds no triangle. Equal bounds
give zero-length edges and flat faces, which are kept. Bounds must be finite and ordered, `alpha` in `[0, 1]`, and
`line_width` within `(0, 32]`. One and two coordinates already have their figures: `intervals_svg` draws boxes as
interval rows, `boxes_svg` as rectangles, and `BoxOverlay` adds a box to a scatter.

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
orthographic view leaves, with the first tick-label room of `scene3d_svg`. So all frames of one turn have
one scale and one root size. A frame is not laid out again for long text beside the box, as that would change its
scale, so such a name can pass the figure edge in a turn. Each call renders one frame and keeps nothing, so memory does not depend
on the frame count. `animation::write_frame_sequence` writes the frames with their manifest, and the run-folder
index plays the folder with a frame slider.

With the `gif-export` feature, `azimuth_rotation_gif(scene, camera, rotation, options, gif, path)` writes the whole
turn as a looping GIF file through `animation::write_gif`, in small batches of frames on several threads, so the frame
count has no limit. The playback rate is `rotation.frames_per_second`; by default every frame has the delay
`round(1000 / frames_per_second)` milliseconds, stored in hundredths of a second, and the animation repeats forever, as
in DesignOptPy.
`GifOptions::frame_delay_milliseconds` and `loop_count` replace them. The rustdoc of `azimuth_rotation_gif` has an
example.

```rust,no_run
use designopt_plotting::animation::{AnimationOptions, write_frame_sequence};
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
let plot = PlotOptions::default();
let folder = create_run_folder("RESULTS", "rotation_study")?;
let animation = AnimationOptions {
    frames_per_second: rotation.frames_per_second,
    ..Default::default()
};
write_frame_sequence(&folder, "rotation", rotation.frame_count()?, &animation, |k| {
    Ok(azimuth_rotation_frame(&scene, &camera, &rotation, &plot, k)?.plot)
})?;
write_gallery_index(&folder, "Rotation study")?;
# Ok::<(), designopt_core::DesignOptError>(())
```

## Structural diagnostic diagrams

`TrussData` borrows finite 2D/3D nodes (`node_positions`), member indices (`connectivity`), and the optional positive
areas (`cross_section_areas`), member responses (`element_response`), and displacements (`node_displacements`).
`TrussPlotOptions` controls deformation scale, line widths (`minimum_linewidth`, `maximum_linewidth`), member numbers
(`show_bar_numbers`), node markers, response label/range, camera, layer line styles, and the member-number text style.
The field names are the DesignOptPy names of the same truss figure.
`truss_diagnostic_svg` retains the undeformed geometry as dashed reference lines when displacement data exist.
It draws the supplied scaled deformation and does not recompute equilibrium or member responses.
Without a minimum width, member widths scale from zero area to the maximum supplied area.
A small display floor keeps members visible. With a minimum width, area extrema map to the chosen width extrema.
Equal areas use the maximum width. Areas must be positive and finite.
Finite response colors saturate outside explicit response limits. The scalar key states the color range and units.
Nonfinite responses omit their displayed members. Dashed undeformed references remain visible.
Returned counts describe members, excluding references, markers, and labels.

Layer and label styles change the look of the diagram, not its data. The defaults draw the figure described above.

- The displayed truss is the deformed layer with a displacement, else the undeformed layer.
  With a displacement, the undeformed layer is the reference.
- `TrussLineStyle { color, linewidth, linestyle }` styles one layer. `None` keeps the layer default.
  `truss_options` is shared by both layers. `undeformed_options` and `deformed_options` style one layer each.
  `deformed_options` is used only with a displacement.
- Precedence, for each field: the layer option wins over `truss_options`, which wins over the layer default.
  Layer defaults: the displayed truss is `BLUE` (or the response colors), area-scaled, and solid.
  The reference is `PHASE_COLOR`, 1.2 pixels, and dashed.
- With responses, a member with a finite response keeps its response color, so the color key stays true.
  A member without a response stays the dotted grey line. The style color then applies only to the reference.
- An explicit `linewidth` (pixels, within (0,32]) replaces the area-scaled widths of its layer.
  On the displayed truss, it also removes the "smallest area" and "largest area" keys.
- `linestyle` is a `LinePattern`: solid, dashed ("6 4"), or dotted ("1.5 3").
  `LinePattern::as_str` and `LinePattern::from_name` use the names `"solid"`, `"dashed"`, and `"dotted"` (choice-name rule).
  In a 3D scene the pattern also sets the draw order: a dashed segment is a reference, drawn before the data
  and at 40 % opacity behind the center of the data box; solid and dotted segments sort with the data.
- A light style color is drawn darker (channels scaled by 0.8), as the other native lines are.
- The legend keys copy the effective styles. Without an explicit width, they keep 1.6 pixels (reference) and 3 pixels.
- `bar_number_options: TrussTextStyle { fontsize, color, bbox }` styles the member numbers in 2D and 3D.
  The defaults are `PlotOptions::text_font_size` (12 pixels by default), `NEUTRAL_COLOR`, and a white chip
  (`bbox: true`). An explicit font size must lie in (0,64].
  Without the chip, the text has no box and no halo. A light text color is drawn darker (channels scaled by 0.6).
  In a 3D scene, the test that leaves out overlapping labels uses this font size.
- DesignOptPy `plot_truss_deformation` uses the same option names and the same precedence. It takes open Matplotlib
  mappings; this crate takes the typed subset of color, width, and pattern for lines and size, color, and box for text.
The complete generated primitive count must still fit `max_points`.

### Truss structure figure

`truss_structure_svg(data, style, options)` draws the structure figure of a truss with movable nodes, the port of
DesignOptPy `plot_truss_structure`. It shows the initial structure, the optimized structure, how a load deforms them
(magnified), where the structure is supported, where the load acts, and how much sampled designs vary.

- `TrussStructureData` borrows the base node rows (NaN marks a movable coordinate), the members, optional loads,
  prescribed displacements (finite: supported coordinate; NaN: free), areas, the designs, and the displacements.
  `TrussStructureData::new(nodes, members)` sets every optional field to `None`.
- A design holds one finite value per NaN coordinate and fills them in row-major order (node rows first, then
  coordinate columns), the rule of `designopt_truss::movable_node_positions`.
- Trusses: one sampled truss per row of `sample_designs`; the initial truss with `initial_design`, or without it
  when the base has no NaN; the optimized truss only with `optimized_design`. Nothing to draw is an input error.
- `TrussDeformationOptions` styles one truss with the DesignOptPy keys: `deformation_scale` (default 25),
  `minimum_linewidth`, `maximum_linewidth` (default 4.2 pixels), the layer styles of `truss_diagnostic_svg`,
  `show_bar_numbers`, `bar_number_options`, and `node_markers`. With displacements, the undeformed layer is a light grey
  reference at half the widths, dashed for at most 60 members. Widths follow the areas without a display floor.
  Each truss writes its member numbers in its own `bar_number_options`, also in 3D. As in DesignOptPy, style fields
  that the drawing does not use (`deformed_options` without displacements, `bar_number_options` without
  `show_bar_numbers`) are not checked.
- `TrussStructureOptions` holds the three truss options (the initial truss defaults to `PHASE_COLOR`), `sample_colors`
  (default: cyan, yellow, purple; blue stays for the optimized truss), `show_wall`, `wall_position`,
  `wall_margin_fraction`, `show_loads`, `load_length`, `show_supports`, `show_axes`, `show_legend`, and `camera`
  (three-column nodes only). Each field states when it is used.
- Reference geometry: the wall, supports, and loads sit at the optimized geometry, else the initial geometry, else the
  first sampled geometry.
- Wall: an illustration in the plane x = `wall_position`, not a support model. Along each wall-parallel axis it spans
  the supported nodes (all nodes when none is supported) plus 10 % (2D) or 50 % (3D) of their range. A zero range uses
  the largest coordinate span, or 1. A truss supported at y and z in [0, 1] gets [-0.1, 1.1] in 2D and [-0.5, 1.5]
  squared in 3D.
- Loads: one common scale keeps the load ratios; the largest arrow is `load_length` long, by default 8 % (2D) or 16 %
  (3D) of the largest coordinate span. An arrow pushes on its node, or pulls when it would lie within 15 degrees of a
  bar of the node, so the bar does not hide it. Arrows are dark grey, because loads are inputs.
- Supports: a triangle with its apex at the node, filled for a pinned node and white for a roller node.
- 2D paint order: wall; reference layers; supports; loads; result layers with their node markers; member numbers.
  The ranges add 3 % of the largest coordinate span on each side. 3D scenes depth-sort; `show_axes: false` hides the
  box axes.
- `plotted` counts the member segments of the displayed layers; the note reads "trusses shown: k; members per truss: m".

`truss_structure_with_regions_svg(data, style, layers, options)` adds solution-space layers to the same figure, the
region layers of the DesignOptPy movable-node truss figure. A component solution space is a Cartesian product of one
region per movable node, so the region of node `j` lies in the coordinates of node `j` and is drawn at that node.

- `TrussRegionLayer { label, color, opacity, boxes, slices }`: `boxes` is empty or holds one `[lower, upper]` box per
  movable node; `slices` is empty or holds one `CandidateSliceData` per movable node that displays every coordinate of
  that node. The slices are precomputed (for example with `candidate_slice`), so the figure queries no model or region.
- One style for every layer, only the color differs: a 2D slice is one path of filled triangles in the layer color
  inside a `<g opacity="...">` group, so shared edges leave no seams; a 3D slice is scene triangles of the layer color
  and opacity without edge lines, because an edge on every small marching-tetrahedra triangle makes a surface look
  opaque and hides the truss. Only boxes have outlines: 2.8 pixels, closed in 2D, twelve edges in 3D.
- 2D paint order: wall; slices and boxes, layer by layer; then the trusses, supports, and loads. The automatic ranges
  include every box corner and slice triangle. 3D layers are depth-sorted with the trusses.
- Legend: the entries of `truss_structure_svg`, then one entry per layer with a nonempty label (a patch for a layer
  with slices, a line for a layer with boxes only). An empty label adds no entry.
- Counts: `plotted` adds one per slice triangle (2D) or face (3D) and one per box outline; with at least one layer the
  note ends with "; region layers: k". A closed 3D slice surface skips its back faces (see the scene section), which
  `plotted` still counts; the note then ends with "; hidden back faces not drawn: N" and `hidden_back_faces` holds N.
  With no layer, the output equals that of `truss_structure_svg`, which delegates.
- Input errors, before drawing: incomplete movable node rows, `GOOD_COLOR` or `BAD_COLOR` (they mean good and bad
  designs), an opacity outside [0, 1], a box or slice count other than zero or one per movable node, nonfinite or
  misordered boxes, slices that do not display every node coordinate, and more primitives than `max_points` (slice
  triangles and box edges count).
- `truss_structure_scene(data, style, layers)` returns the 3D scene of a three-column figure, with `Scene3d::legend`
  naming the drawn groups as scene symbols. It holds no supports (`show_supports: true` is an input error), and the
  public renderers (`scene3d_svg`, `azimuth_rotation_frame`) draw its bounding-box axes and one member-number style, so
  rotation frames differ from the static view in these two respects. The legend keys lose the truss widths.

```rust
use designopt_plotting::{PlotOptions, TrussStructureData, TrussStructureOptions, truss_structure_svg};
use ndarray::array;

// Node 1 is movable; the design [1.5, 0.8] places it. Nodes 0 and 3 are pinned.
let free = f64::NAN;
let nodes = array![[0.0, 0.0], [free, free], [1.0, 1.0], [0.0, 1.0]];
let prescribed = array![[0.0, 0.0], [free, free], [free, free], [0.0, 0.0]];
let forces = array![[0.0, 0.0], [0.0, -60000.0], [0.0, 0.0], [0.0, 0.0]];
let data = TrussStructureData {
    node_forces: Some(forces.view()),
    prescribed_displacements: Some(prescribed.view()),
    optimized_design: Some(&[1.5, 0.8]),
    ..TrussStructureData::new(nodes.view(), &[[0, 1], [1, 2], [2, 3], [1, 3]])
};
let style = TrussStructureOptions { show_legend: true, ..TrussStructureOptions::default() };
let plot = truss_structure_svg(&data, &style, &PlotOptions::default())?;
assert_eq!(plot.plotted, 4);
# Ok::<(), designopt_core::DesignOptError>(())
```

## Point-optimization result views

`point_optimization_results_svg(data, style, options)` draws the result dashboard of one point-optimization run.
It is the port of the DesignOptPy dashboard `plot_point_optimization_results`. It takes plain data:

- `PointHistoryData`: the iteration numbers (row 0 is the initial design; numbers keep their gaps), the finite designs,
  the recorded scalars (a nonfinite value is missing: skipped, counted, and a break in the line), the bounds, and optional
  feasibility verdicts.
- `LandscapeData` (two design variables only): the grid nodes `x` and `y` and the objective and residual matrices, indexed `[y, x]`.
  An objective value of `+inf` marks an unavailable value (for example a design that the model rejects); NaN and `-inf`
  are input errors ("objective landscape values must not be NaN or negative infinity; positive infinity marks an
  unavailable value"), and an objective without a finite value is an input error ("objective landscape has no finite
  value"). Residual values are finite.
- `GradientArrow`: an optional gradient at its origin, drawn as a schematic arrow on the contour panel.

The dashboard calls no model. The caller evaluates the landscape, resolves the gradient arrow (for example with
`designopt_point::trajectory::summary_gradient` and its retained, reference, or none policy), and converts a solver result,
for example with `designopt_point::trajectory` (see the `designopt-point` README, "Trajectories for result figures").
`objective_landscape` evaluates a caller closure on the grid, and `LandscapeGrid::data()` lends the prepared grid to the
dashboard without a copy: `let grid = objective_landscape(.., 0, 1, ..)?; let data = PointResultData { landscape:
Some(grid.data()), .. };`. The dashboard draws coordinate 0 across and coordinate 1 up, so the grid must describe the
coordinates `(0, 1)`, and its nodes must increase strictly: a node repeated by clipping to a bound is an input error of the
dashboard. Add residual matrices of the same grid to `inequality` and `equality` to draw constraints (see "Objective
landscapes").
`PointResultPlotOptions` holds the DesignOptPy choices: names, `scalar_name` (`"objective"`, or `"merit"` for a merit
landscape), `show_contour`, `show_surface`, `show_surface_scatter`, `show_constraints`, `contour_levels`
(`ContourLevels::Count(10)` by default), `use_design_space_as_axis_limits`, `line_type` (a `HistoryRenderer`, default `Line`),
`subplot_structure` (`Grid`, `Horizontal`, `Vertical`), `gradient_arrow_scale` (0.25), the two `make_*` switches,
`pairwise_projections` (false), `selected_pairs` (`None`, or zero-based `[x_index, y_index]` pairs), and
`maximum_history_ticks` (`None`, or a cap of at least two).
The `show_*` switches hide supplied landscape matrices: a hidden matrix is checked, but it is not drawn or counted.
`PlotOptions` sets the size and the item limit of each panel; its title titles the first panel. Axis limits are input errors,
because the dashboard sets them itself.

| Panel (`ResultPanel`) | Condition | Content |
| --- | --- | --- |
| `DesignHistory` | always | every design variable against the iteration, with a legend |
| `ObjectiveHistory` | always | the recorded scalar, a dotted line at its final value, green circles at feasible records, red crosses at infeasible designs (the start only when infeasible) |
| `Normalized`, `NormalizedError` | `make_normalized_design_variable_plots` | values normalized by two finite bounds or by the history range (legend suffix "(history range)"), then final minus current |
| `Individual(i)`, `IndividualError(i)` | `make_individual_design_variable_plots` | values of one variable, then final minus current; the difference panels share one range |
| `Pairwise([i, j])` | `pairwise_projections`, per pair | the recorded path in coordinates `i` and `j` with start and final markers, and the designs colored by their recorded scalar (key "recorded objective" or "recorded merit"); no background field |
| `Contour` | two variables and (`show_contour` or drawn constraints) | light objective field and contour lines with a banded key, hatched infeasible region, constraint boundaries, gradient arrow, and the design path with start and final markers |
| `Surface` | two variables and `show_surface` | the objective surface over the grid |

The contour levels sit at value quantiles of the sampled field, rounded to three significant digits, when at least two remain;
otherwise the panel uses evenly spaced levels. The key reads "objective, levels at quantiles" only when the quantile rule set
the levels. The field is drawn cell by cell: each grid cell takes the shade of the band that holds the mean of its corner values.
Unavailable values are masked: a cell with an unavailable corner gets no shade and no contour line, a grey hatch in a group of
class `objective-unavailable` covers exactly those cells, and the legend adds one entry "objective unavailable"; the surface
has a hole there. White is the low end of the field colors, so an unmasked cell would read as a low value. The levels, the
band limits, and the key use the finite values only, and unavailable cells add no count.
The result returns `panels` in drawing order; the counts sum the panel counts.

The pairwise panels come after the per-variable panels and before the contour panel: `selected_pairs` in its order and
orientation, or every pair `[i, j]` with `i < j`. A selection needs `pairwise_projections` and at least one pair of two distinct
indices below the dimension (the message of the population stage views, "selected_pairs must contain distinct valid zero-based
coordinate pairs"). One color range of the finite recorded scalars serves every pairwise panel; a design without a finite scalar
has no marker and counts in `skipped`. A projection maps designs that differ only in the other coordinates onto one point. The
dashboard composes at most 64 panels, so `selected_pairs` keeps a design of 12 or more variables within the limit; DesignOptPy
has no panel limit. `maximum_history_ticks: Some(m)` places the iteration ticks of every history panel at retained iteration
numbers: all of them up to `m`, otherwise `m` evenly spread ones with both ends (the index `floor(k (n - 1) / (m - 1) + 1/2)`
rounds halves up). The ticks change the axis decoration only; a sparse history gets no label for an omitted iteration.

`design_variable_summaries_svg(history, style, options)` draws one figure per design variable, the port of DesignOptPy
`plot_point_design_variable_summaries`. `DesignHistoryData` holds the iterations, the designs, and the bounds (the record has no
scalars, which these figures do not draw). Each figure stacks the value history, `x[last] - x` with a dotted zero line, and the
normalized history (`[0, 1.05]`, "(history range)" in the label for an infinite bound) on one iteration axis; only the bottom
panel shows the iteration label and ticks. The value and difference panels share one vertical range: the display limits (with
`use_design_space_as_axis_limits`, the default) or the value range, joined with the difference range. With a title on the
first panel, the two lower panels keep an empty band of the title height, so both panels keep one screen scale and one tick
set. `line_type` and `maximum_history_ticks` act as in the dashboard. A lesson saves figure `k` as
`design_variable_summary_<k>.svg`.

`scalarized_objectives_svg(data, style, options)` draws the raw objective columns of a scalarized run, the port of DesignOptPy
`plot_point_scalarized_objective_results`. A scalarized run optimizes one scalar built from several objective columns, so a
decrease of the scalar can hide an increase of one column; the raw columns show which objective the scalar traded.
`ScalarizedObjectiveData` holds the iterations, the raw rows (`base_objectives`, one row per recorded design, `2 <= k <= 7`
columns), and the recorded scalars. A caller of `designopt-point` evaluates the raw rows once on the recorded designs, for
example `objective.evaluate_rows(trajectory.points.view())` of a `MultiObjective`; these evaluations are outside the solver
counts. A `+inf` entry is an unavailable value and shows as a gap; NaN and `-inf` are input errors, and so is a finite magnitude
above `1e307`, the DesignOptPy limit, which keeps every final-minus-current difference finite. The figure has `max(k, 2)`
columns: a `k` by `k` matrix with the raw histories on the diagonal and, off the diagonal, the designs at `(f_j, f_i)` colored
by their recorded scalar over a thin line in recorded order (one key "recorded {scalar_name}" per panel, on one shared range);
then the `k` final-minus-current panels ("final value unavailable" without a final value); then the normalized columns and
their final-minus-current values. A projection draws a design, and its start or final marker, only with a finite recorded
scalar and two available values. Normalization maps each column onto `[0, 1]` by its finite range with an exact power-of-two
pre-scaling, so wide and tiny ranges keep their values. `ScalarizedObjectivePlotOptions` holds `objective_value_names` (empty
gives `f1`, `f2`, ...), `scalar_name` (`"scalar objective"`, or `"merit"`), `line_type` for the history panels, and
`fit_objective_axis_limits` (false). These views describe the recorded path; they do not establish a Pareto front.

`line_type` takes the six DesignOptPy renderers (`HistoryRenderer`): `Line` (`"line"`), `Stairs` (`"stairs"`),
`Stem` (`"stem"`, one stem from zero per record, so the automatic range includes zero), and `SemilogX`, `SemilogY`, and
`LogLog` (`"semilogx"`, `"semilogy"`, `"loglog"`: straight lines on a logarithmic iteration axis, value axis, or both).
The renderer sets the scales of the history panels only; the contour, surface, and pairwise panels keep linear axes.
With `Line` or `Stairs`, the objective panel switches to a logarithmic axis when its finite values are at least two, all
positive, and the largest is more than 100 times the smallest (`AxisScale::log_if_wide`, the DesignOptPy rule).
On a logarithmic iteration axis the initial row (iteration 0) has no position, and on a logarithmic value axis a value at
or below zero has none: the panel omits that record, breaks the line, and counts it in `skipped` ("omitted as nonpositive
on a log axis"); a final-value or zero line, a feasibility mark, and a legend entry without a position are left out.
A fixed range with a limit at or below zero, such as the normalized range `[0, 1.05]`, gives way to the automatic
logarithmic range of the drawn positive values. The caller's `PlotOptions::x_scale` and `y_scale` must stay linear.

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
`ParetoArchivePlotOptions::line_type` (a `HistoryRenderer`) draws the front line of the objective panel: steps, stems from
zero, or logarithmic objective axes; an archive marker or a ring that a logarithmic axis cannot place is omitted and counted
in `skipped`. The design panel keeps linear axes.

## Optimization progress views

Five views draw the retained progress of a point optimization. Each takes a plain data record that borrows the
arrays of one run, not a solver type, so the crate does not depend on `designopt-point`; the caller converts the
solver records, as shown below. Each view has one function `<view>_svg(data, frame, view_options, plot_options)`.
`frame: None` draws the static view. `frame: Some(k)` draws animation frame `k < data.frame_count()`, which reveals
the records up to step `k` only; a frame outside the record is an input error.

| View | Data record | Frames | Panels |
| --- | --- | --- | --- |
| `gradient_progress_svg` | `GradientProgressData` with `GradientStep` records | one per step | local view of one step with the gradient ("gradient (ascent)") and the search direction; whole design space with the accepted path and the local window. Two or three variables. |
| `line_search_progress_svg` | `LineSearchTrace` with `LineSearchTrial` records, optional curve | one per trial | trials by phase (bracketing, sectioning, backtracking, other), the selected step and its kind (`LineSearchSelection`: `accepted`, `criterion-unmet`, `no-motion-fallback`). |
| `constraint_progress_svg` | `ConstraintProgressData` with `ConstraintRecord` records, optional `ConstraintSlice` | one per path row | design path with feasibility markers, boundaries, and the infeasible region; objective history; largest violation. Other variable counts: the two history panels only, without frames. |
| `objective_progress_svg` | `ObjectiveProgressData` with optional populations and `PairContour` slices | one per path row | coordinate-pair panels (`objective_progress_pairs`) beside the objective history, drawn with `line_type: HistoryRenderer` (`Line` "line" by default, `Stairs`, `Stem`, `SemilogX`, `SemilogY`, `LogLog`). |
| `population_progress_svg` | `PopulationProgressData` with `PopulationFrame` records and the initial population | one per generation | the current population (open grey circles) and the next population (filled blue circles) in each pair of the lower-triangle matrix of `population_matrix_pairs`: the first `POPULATION_MATRIX_VARIABLES` (6) variables, or `selected_variables` in their order (at most 11, 55 panels). The static view zooms each variable to its designs, as the stage views do. |

Common rules:

- `plot.width` and `plot.height` are the size of each panel cell, `plot.max_points` bounds the records of the figure,
  and a nonempty `plot.title` replaces the generated title. `plot.x_label`, `plot.y_label`, `plot.x_limits`,
  `plot.y_limits`, `plot.color_label`, and `plot.equal_aspect` are not used, because each view names, limits, and
  scales its own panels. For the same reason `plot.x_scale` and `plot.y_scale` must stay linear; another scale is the
  input error "this plot draws linear axes only: set x_scale and y_scale to linear", before any drawing.
- Every frame of one data record and its static view have one SVG width and height: the panels sit in cells of the
  fixed panel size below a title band that every figure reserves, and each panel computes its limits, scales, and legend
  from the whole record. The frame writers of `animation` reject frames of different sizes. The one exception is a
  zoomed static population view, whose zoom caption adds title lines.
- Each data group carries a `class` attribute in kebab case that names its legend role, for example `feasible-design`,
  `gradient-arrow`, `trial-bracketing`, or `step-arrow`. Legend symbols carry no role class, so a count of a class counts
  data marks only.
- Each panel counts its records once in `plotted` (designs, trials, history values, drawn arrows); duplicate marks such
  as the final-design diamond and the current-design ring add no count. `skipped` counts records omitted because a
  value is not finite or not available, or because a logarithmic axis cannot place it (a value at or below zero); the
  count note names the second kind ("omitted as nonpositive on a log axis").
- Design-space panels use `design_limits(lower, upper, history, use_design_space_limits)` for each coordinate (the
  DesignOptPy rule for infinite bounds and constant histories), widened by 3 % of the span, with a thin outline at
  finite bounds and one screen scale when the two spans differ by at most a factor of 4.
- Default variable names are `x1`, `x2`, .... Contour backgrounds are lines of supplied `ContourData`, with the
  hatched omitted cells of `contour_svg` in a group of class `objective-unavailable`; the legend that names the
  background adds "objective unavailable" when a background has an omitted cell. Build a background with
  `objective_landscape`, `LandscapeGrid::quantile_levels`, and `LandscapeGrid::contours` (see "Objective landscapes").
- Axis scales follow the DesignOptPy rules, chosen once from the whole record:
  - An objective panel with the `line` or `stairs` renderer (and both constraint objective panels) gets a base-10
    logarithmic axis when its finite values are at least two, all positive, and the largest is more than 100 times the
    smallest (`AxisScale::log_if_wide`). In the history-only constraint view a finite start at or below zero keeps the axis
    linear; the off-scale start rule applies to a linear axis only.
  - `stem` draws a stem from zero to each value over a baseline at zero on linear axes; `semilogx`, `semilogy`, and
    `loglog` draw straight segments on a fixed logarithmic iteration axis, objective axis, or both. On a logarithmic
    iteration axis the start row (iteration 0) has no place; on a logarithmic objective axis a value at or below zero
    has none. Such a row is omitted from the objective panel and counted; the pair panels draw it.
  - The violation panel gets a symmetric logarithmic axis (`AxisScale::SymmetricLog`, linear from 0 to the threshold `t`,
    logarithmic above) when the largest positive violation exceeds `100 t`, with `t` the shared tolerance when positive,
    else the smallest positive violation. Its limits are `[0, 30 max(top, tolerance)]`, and the note "scale: linear up
    to {t}," / "logarithmic above" sits at its top right. A limit beyond the floating-point range is an input error.

Conversions from `designopt-point` results:

| View | Source | Conversion |
| --- | --- | --- |
| Gradient | `GradientOptimizationResult` with `LocalOptions { retain_history: true, retain_derivatives: true, .. }` (the defaults), or the limited-memory BFGS `OptimizationResult` | one `GradientStep` per history record; a record without `gradient` or `search_direction` fails with "gradient and search_direction evidence was not retained for this plot" |
| Line search | `GradientIteration::line_search` with `retain_line_search: true` and the `retain_history: true` of the line-search options (both defaults), or `LimitedMemoryBfgsIteration::line_search` | one `LineSearchTrial { step_size, objective_value, phase: phase.as_str() }` per search history record; `search_step_size` is the search's `step_size`, `design_step_size` the record's `step_size`, `selected_objective_value` the record's `objective_value`. A search without trials fails with "line-search trace needs at least one trial" |
| Constraint | `ConstrainedOptimizationResult::history` | path rows: the start, then each record point; one `ConstraintRecord` per record with `violation = constraint_violation` and `feasible = constraints.feasible(&tolerances)?`; `tolerance = Some(t)` when every tolerance equals `t`. An evaluated start is a caller step: evaluate the constraints once at the start and add a record with `path_row = 0` |
| Objective | any result with `history` and points | path: the start, then the record points; objective: the start objective, then the record objectives; iterations: 0, then the record iteration numbers. For `PopulationResult` the start is the first row with the lowest finite objective of `initial_population` (ties keep the first row; a `None` objective never takes part) |
| Population | `PopulationResult` with `PopulationOptions { retain_populations: true, .. }` and `PopulationHistoryOptions { populations: true, .. }` (the history default) | `initial_population` from `result.initial_population` (a run that did not retain it fails the conversion); one `PopulationFrame` per history record with `next` = the record's `population.points` and `current` by the DesignOptPy start rule: the `starting_population` of the record's `PopulationDetails` when present, else the initial population for iteration 1, else the population of the preceding retained record when its iteration is one less; otherwise the conversion fails with "starting_population is required to plot a sparse population transition" |

```rust
use designopt_plotting::{
    DesignOptError, GradientProgressData, GradientProgressOptions, GradientStep, LineSearchTrace,
    LineSearchTrial, PlotOptions, gradient_progress_svg, line_search_progress_svg,
};
use designopt_point::PointBounds;
use designopt_point::gradient_methods::{GradientCallbacks, LocalOptions, conjugate_gradient};
use ndarray::{ArrayView1, array};

let bounds = PointBounds::new(array![-2.0, -2.0], array![2.0, 2.0])?;
let mut objective =
    |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2) + 10.0 * (x[1] + 0.5).powi(2));
let run = conjugate_gradient(
    &mut objective,
    array![-1.5, 1.5].view(),
    &bounds,
    &LocalOptions::default(),
    GradientCallbacks::default(),
    None,
)?;
// One step per retained record; a record without its vectors cannot be drawn.
let steps = run
    .history
    .iter()
    .map(|record| match (&record.gradient, &record.search_direction) {
        (Some(gradient), Some(direction)) => Ok(GradientStep {
            iteration: record.iteration,
            starting_point: record.starting_point.view(),
            point: record.point.view(),
            gradient: gradient.view(),
            search_direction: direction.view(),
        }),
        _ => Err(DesignOptError::InvalidInput(
            "gradient and search_direction evidence was not retained for this plot".into(),
        )),
    })
    .collect::<Result<Vec<_>, _>>()?;
let data = GradientProgressData {
    initial_point: run.initial_point.view(),
    steps: &steps,
    lower: bounds.lower().view(),
    upper: bounds.upper().view(),
    contour: None,
};
let options = GradientProgressOptions::default();
let figure = gradient_progress_svg(&data, None, &options, &PlotOptions::default())?;
assert!(figure.plotted > 0);

// The trials of the first line search.
let record = &run.history[0];
let search = record.line_search.as_ref().expect("line searches are retained by default");
let trials: Vec<LineSearchTrial<'_>> = search
    .history
    .iter()
    .map(|trial| LineSearchTrial {
        step_size: trial.step_size,
        objective_value: trial.objective_value,
        phase: trial.phase.as_str(),
    })
    .collect();
let trace = LineSearchTrace {
    iteration: record.iteration,
    trials: &trials,
    search_step_size: search.step_size,
    design_step_size: record.step_size,
    converged: search.converged,
    selected_objective_value: record.objective_value,
};
let last_frame = line_search_progress_svg(&trace, None, Some(trace.frame_count() - 1), &PlotOptions::default())?;
assert_eq!(last_frame.plotted, trials.len());
# Ok::<(), DesignOptError>(())
```

```rust
use designopt_plotting::{
    ConstraintProgressData, ConstraintProgressOptions, ConstraintRecord, DesignOptError,
    PlotOptions, constraint_progress_svg,
};
use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints, SequentialOptions,
    sequential_quadratic_programming,
};
use ndarray::{Array2, ArrayView1, array};

let bounds = PointBounds::new(array![-2.0, -2.0], array![2.0, 2.0])?;
let start = array![-1.5, 1.5];
let tolerances = ConstraintTolerances::uniform(1, 0, 1e-6)?;
let mut residuals =
    |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] + x[1] - 0.5], array![]);
let mut constraints = NonlinearConstraints::new(&mut residuals, tolerances.clone())?;
let mut objective =
    |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2) + 10.0 * (x[1] + 0.5).powi(2));
let run = sequential_quadratic_programming(
    &mut objective,
    start.view(),
    &bounds,
    &mut constraints,
    &SequentialOptions::default(),
    None,
)?;
// Path row 0 is the start; path row j + 1 belongs to history record j.
let mut points = vec![start.to_vec()];
let mut iterations = vec![0];
let mut values = vec![run.initial_objective_value.unwrap_or(f64::NAN)];
let mut records = Vec::new();
for record in &run.history {
    points.push(record.point.to_vec());
    iterations.push(record.iteration);
    values.push(record.objective_value);
    records.push(ConstraintRecord {
        path_row: points.len() - 1,
        violation: record.constraint_violation,
        feasible: record.constraints.feasible(&tolerances)?,
    });
}
let path = Array2::from_shape_fn((points.len(), 2), |(r, c)| points[r][c]);
let data = ConstraintProgressData {
    path: path.view(),
    iterations: &iterations,
    objective: &values,
    records: &records,
    lower: bounds.lower().view(),
    upper: bounds.upper().view(),
    tolerance: Some(1e-6),
    contour: None,
    constraints: None,
};
let figure = constraint_progress_svg(
    &data,
    None,
    &ConstraintProgressOptions::default(),
    &PlotOptions::default(),
)?;
assert!(figure.svg.contains("feasible: largest violation at most"));
# Ok::<(), DesignOptError>(())
```

The population view takes the generations of a population run. The conversion applies the DesignOptPy start rule:

```rust
use designopt_plotting::{
    DesignOptError, PlotOptions, PopulationFrame, PopulationProgressData, PopulationProgressOptions,
    population_progress_svg,
};
use designopt_point::PointBounds;
use designopt_point::population::{
    DifferentialEvolutionOptions, PopulationDetails, PopulationOptions, differential_evolution,
};
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

let bounds = PointBounds::new(array![-5.0, -5.0, -5.0], array![5.0, 5.0, 5.0])?;
let mut objective = |x: ArrayView1<'_, f64>| Ok(x.iter().map(|v| v * v).sum::<f64>());
let options = DifferentialEvolutionOptions {
    population: PopulationOptions {
        population_size: 8,
        max_iterations: 4,
        retain_populations: true,
        ..PopulationOptions::default()
    },
    ..DifferentialEvolutionOptions::default()
};
let run = differential_evolution(
    &mut objective,
    &bounds.finite_box()?,
    None,
    &mut ChaCha8Rng::seed_from_u64(0),
    &options,
    None,
)?;
let initial = run.initial_population.as_ref().ok_or_else(|| {
    DesignOptError::InvalidInput("the run did not retain its initial population".into())
})?;
let mut frames = Vec::new();
for (index, record) in run.history.iter().enumerate() {
    let next = record.population.as_ref().ok_or_else(|| {
        DesignOptError::InvalidInput("generation populations were not retained".into())
    })?;
    // The starting population of the record, else the initial population for generation 1, else
    // the population of the preceding record when it is the previous generation.
    let current = match &record.details {
        Some(PopulationDetails::DifferentialEvolution { starting_population, .. }) => {
            starting_population.view()
        }
        _ if record.iteration == 1 => initial.points.view(),
        _ => match index.checked_sub(1).map(|i| &run.history[i]) {
            Some(previous) if previous.iteration + 1 == record.iteration => {
                previous.population.as_ref().expect("retained above").points.view()
            }
            _ => {
                return Err(DesignOptError::InvalidInput(
                    "starting_population is required to plot a sparse population transition".into(),
                ));
            }
        },
    };
    frames.push(PopulationFrame { iteration: record.iteration, current, next: next.points.view() });
}
let data = PopulationProgressData {
    frames: &frames,
    initial_population: initial.points.view(),
    lower: bounds.lower().view(),
    upper: bounds.upper().view(),
    method: "Differential evolution",
    contour: None,
};
let figure = population_progress_svg(
    &data,
    Some(data.frame_count() - 1),
    &PopulationProgressOptions::default(),
    &PlotOptions::default(),
)?;
// Three variables give three pair panels of eight current and eight next members each.
assert_eq!(figure.plotted, 3 * 16);
# Ok::<(), DesignOptError>(())
```

The Cargo example `point_progress_gallery` runs the three solvers, writes each view as a static SVG file and as a
frame sequence, and opens the figure index.

## Objective landscapes

`objective_landscape(fixed_design, first, second, x_limits, y_limits, lower, upper, &options, objective)` evaluates a
scalar on the slice of `fixed_design` that varies coordinates `first` (across) and `second` (up), and returns a
`LandscapeGrid { first, second, x, y, values }` with `values[[row, column]]` at `(x[column], y[row])`. The nodes are
`linspace(limits, resolution)` (the NumPy placement) clipped to the bounds, so a clipped node can repeat; pass
`design_limits(lower[k], upper[k], path column, use_design_space_limits)` as the limits to reproduce the DesignOptPy grid.
Limits whose span `high - low` exceeds the floating-point range, for example `(-1e308, 1e308)`, are an input error before
the first call, because the node formula then has no finite value. The closure receives the designs of the grid, one per row in NumPy row order, and returns one value per row. It is the port
of DesignOptPy `objective_landscape`, with the same rules:

- `LandscapeOptions { resolution: 100, max_evaluations: Some(1_000_000), batch_size: None }`. `resolution` (at least 2)
  is the node count per coordinate (DesignOptPy `contour_resolution`). `max_evaluations` caps the grid points of one view,
  summed over its grids; `None` removes the cap. `batch_size` bounds the rows of one closure call; the rows go in
  consecutive blocks in row order, so the values do not depend on it.
- `check_landscape_budget(pair_count, &options)` returns `pair_count × resolution²` or the input error "objective
  landscape needs {n} grid points, more than max_evaluations ({limit}); lower resolution or raise the limit" (with
  "show fewer pairs" for several grids). `objective_landscape` checks one grid before its first call. A caller that draws
  several pairs, or evaluates constraint grids on the same points, checks the summed grids once, before any evaluation.
- Masking: `+inf` marks an unavailable value and stays in the raw values. NaN, `-inf`, and a landscape without a finite
  value are input errors. `LandscapeGrid::unavailable_points()` counts the unavailable values.
- Reuse: one grid serves several figures without another evaluation. `quantile_levels(count)` gives the DesignOptPy
  quantile levels of the finite values (or `None` where DesignOptPy lets its plotting library choose levels);
  `contours(&levels, &limits)` gives the `ContourData` of the progress views, with every cell that has an unavailable
  corner in `omitted_cells` and repeated nodes merged; `data()` lends the grid to `point_optimization_results_svg`.

```rust
use designopt_plotting::{
    DesignOptError, FieldLimits, LandscapeOptions, check_landscape_budget, objective_landscape,
};
use ndarray::{Array1, array};

let (lower, upper) = (array![-1.0, -1.0], array![1.0, 1.0]);
let options = LandscapeOptions { resolution: 11, batch_size: Some(50), ..LandscapeOptions::default() };
assert_eq!(check_landscape_budget(1, &options)?, 121);
let grid = objective_landscape(
    array![0.0, 0.0].view(),
    0,
    1,
    (-1.0, 1.0),
    (-1.0, 1.0),
    lower.view(),
    upper.view(),
    &options,
    // A rejected design (here x1 > 0.8) has an unavailable value.
    |designs| {
        Ok(designs
            .rows()
            .into_iter()
            .map(|x| if x[0] > 0.8 { f64::INFINITY } else { x[0] * x[0] + x[1] * x[1] })
            .collect::<Array1<f64>>())
    },
)?;
assert_eq!(grid.unavailable_points(), 11);
let levels = grid.quantile_levels(6).expect("a varied field has quantile levels");
let contour = grid.contours(&levels, &FieldLimits::default())?;
assert_eq!(contour.omitted_cells.len(), 10);
# Ok::<(), DesignOptError>(())
```

## Animation: frame sequences, index slider, and GIF export

`animation::write_frame_sequence(parent, name, frame_count, &options, render)` calls `render(k)` once per written
frame, in ascending frame order, and writes `parent/name/frame_0000.svg`, `frame_0001.svg`, ... (zero-based, at least
four digits) and the manifest `frames.json` (schema `designopt.frame-sequence/1`: title, frame count, frame rate,
slider label, initial position, and the frames and files). `AnimationOptions` sets `frames_per_second` (default 5),
`initial_frame` (`None` shows the last written frame), `selected_frames` (written and listed in ascending order, so the
slider moves forward in time), `slider_label` (default "frame"; the line-search view uses "trial"), and `title`.
All checks run before the first `render` call. Each frame is written before the next call, so memory does not grow with
the frame count. The frames and the manifest are staged in a temporary sibling folder and replace an earlier
`parent/name` as one set; a render, write, or size error keeps the earlier set and removes the staging folder.
Crash durability is not provided. All frames must have the root size of the first frame.

```rust,no_run
use designopt_plotting::animation::{AnimationOptions, write_frame_sequence};
use designopt_plotting::output::{create_run_folder, write_gallery_index};
use designopt_plotting::{PlotOptions, history_svg};

let folder = create_run_folder("RESULTS", "my_study")?;
let values = [4.0, 2.0, 1.5, 1.2, 1.1];
let plot = PlotOptions::default();
write_frame_sequence(&folder, "history", values.len(), &AnimationOptions::default(), |k| {
    history_svg(&values[..=k], &plot)
})?;
write_gallery_index(&folder, "My study")?;
# Ok::<(), designopt_core::DesignOptError>(())
```

GIF files need the optional Cargo feature `gif-export`, which adds `resvg` (SVG rendering) and `gif` (encoding):
`cargo build -p designopt-plotting --features gif-export`. Default builds of this crate have neither dependency;
`designopt-examples` turns the feature on by default for the GIF turns of its spatial truss figures.
`animation::write_gif(path, frame_count, frames_per_second, &GifOptions, render)` and the streaming
`animation::GifWriter::{create, write_frame, write_frames, finish}` render each frame on white at `scale` raster pixels
per SVG pixel (default 1, at most 8), quantize it to at most 256 colors (NeuQuant, `quantization_speed` 1 to 30,
default 10), and write the frames in frame order. Each raster side is at most 16384 pixels and each frame at most
16,777,216 pixels.

- Threads: `write_gif` and `GifWriter::write_frames` build, rasterize, and quantize the frames on
  `GifOptions::workers` threads (default `WorkerCount::available()`, every thread that the system reports), so their
  `render` closure must be `Fn + Sync`. The threads work on one batch of 4 frames per thread; the calling thread then
  writes the batch in frame order, and the next batch starts. Each frame depends only on its index, and rendering and
  quantization are deterministic, so the file is byte-identical for every thread count (determinism under
  scheduling). Memory holds one batch of quantized frames (one byte per pixel) and one frame in work per thread, so
  it grows with the thread count, not with the frame count. `WorkerCount::ONE` and `GifWriter::write_frame` work on
  the calling thread and hold one raster frame. A failed frame returns the error of the first failing frame in frame
  order, as the plain loop does; with several threads, later frames of its batch can be rendered first.

- Delay: `frame_delay_milliseconds`, or else `round_ties_even(1000 / frames_per_second)` milliseconds, stored as
  `floor(ms / 10)` hundredths of a second (the Pillow rule): 5 frames per second give 20, 30 give 3, 60 give 1. A
  delay under 10 ms is stored as 0, which viewers replace with their own default. The resolved delay must be at most
  655350 ms, the 16-bit GIF field.
- Loop: `loop_count` 0 (default) repeats forever; `n > 0` repeats `n` times after the first play. `comment` writes one
  comment extension.
- Text uses the system fonts. A machine without the font stack of the figures renders a substitute serif font; a
  machine without any font renders no text, and `GifSummary::font_faces == 0` reports it.
- The file is written to a temporary sibling and published by rename. A failed export keeps the old file.
- Every frame is kept, also when two consecutive frames are equal (Pillow merges them): files are larger, and the frame
  count is exact.

## Native workflow boundary

Numerical evidence, sampling, and solver-state retention belong to their numerical workflows.
This crate draws supplied records and surfaces without reconstructing missing solver states.
It does not emulate Matplotlib figure objects or interactive callbacks. It writes static SVG views, numbered SVG frame
sequences that the figure index plays with a slider, and, with the `gif-export` feature, GIF files. It writes no video.
The population stage views and the Bayesian progress frames draw retained records as static SVG
views and as animation frames of one size, one per retained record. The Bayesian history view draws
the retained scalars of a run and breaks its lines at retention gaps.
The point-result views draw supplied trajectories; `designopt_point::trajectory` converts solver results.
The lessons `point_progress_views` and `population_progress_views` of `designopt-examples` convert their solver
results with the module `progress_views` and write each progress view as a static SVG view and a frame sequence for the
slider of the figure index.
The learning-progress figures reconstruct the observed designs of a round without a model snapshot from the supplied
rounds (the initial designs and the designs of earlier rounds), but never a model state: such a round shows no
predicted boundary.
`azimuth_rotation_frame` renders one full azimuth turn frame by frame; with `gif-export`, `azimuth_rotation_gif`
also writes the turn as a GIF file.
No Python runtime is required. The existing record-index history and projected-truss APIs retain their original behavior.

## Numerical interpretation

Linear axes map values linearly; logarithmic and symmetric logarithmic axes (`PlotOptions::x_scale`
and `y_scale`) map the scaled value linearly. The SSO views draw their own logarithmic measure axes
(a log scale maps `log10` of the values linearly) and an axis break, an upper panel with its own scale.
Scaled coordinate arithmetic avoids opposite-sign span overflow.
A constant coordinate gets a visible axis range. An empty plot uses `[0,1]` axes.
Labels are XML escaped, and invalid XML characters are rejected.
Nonfinite data stay omitted. They do not become zero or get joined across history gaps.
Fixed intervals and boxes stay visible as endpoints, lines, or points.

Heatmaps display supplied cell values without interpolation.
The color-key variant uses the same finite scalar extrema. All-missing fields have no numerical color key.
Population ranks come from the caller. The plot does not compute dominance.
Surrogate intervals show one supplied standard deviation. They do not prove probability calibration.
Truss plots display supplied member data, displacements, loads, and supports. They do not solve structural equations.
All projected plots hide unselected coordinates. They cannot certify a full-dimensional feasible region.

## Local qualification

Run behavior tests with `cargo test -p designopt-plotting` from the Rust workspace.
Run static checks separately with `cargo clippy -p designopt-plotting --all-targets -- -D warnings`.
The qualification runner keeps the default features. Test the GIF export with
`cargo test -p designopt-plotting --features gif-export` and the PNG copies with
`cargo test -p designopt-plotting --features figure-export`, and check them with Clippy and `cargo doc` with the same
features.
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

`component_boxes_svg` and `component_regions_svg` show a component solution space component by component.
A component is a group of design variables, such as the thickness and the modulus of one truss element or the
coordinates of one movable node. A component solution space is a Cartesian product of component regions, so each
component can be shown in its own variables without a slice through the others.
`ComponentPlotOptions` selects tiles (default; `columns`, default `ceil(sqrt(n))`, and `titles`, default
"component i") or one `overlay` of components with one coordinate count, two or three, and holds the `camera` of
three-coordinate components. Tiles compose one panel per component with `svg_grid` (at most 64) and take their axis
names from the variable names, or "x1", "x2", ...; `PlotOptions::title` must then be empty. Box panels are interval
rows (one coordinate), blue 2-pixel outlines (two), or `box_scene` edges (three). Region panels are
`candidate_slice_svg` (one or two coordinates) or `candidate_slice_scene` at opacity 0.25 (three). The caller runs
`candidate_slice` per component; the figures query no model. Tiles sum the panel counts; an overlay counts boxes or
region triangles. DesignOptPy `plot_component_boxes` and `plot_component_regions` split a design the same way.
Existing data-only contour and isosurface APIs keep their separate interpolation and `FieldLimits` contracts.

## Batch comparison figures

The module `batch` draws the figures of an SSO batch from plain records. `batch_comparison_svgs(runs, box_run,
scale, options)` takes `BatchFigureRun { id, family, history, is_reference }` per drawn run (the P20 `SsoRunHistory`,
at least one iteration), an optional box-run history of a component batch, a `BatchMeasureScale`, and
`BatchViewOptions { column, max_points }` (default `FigureColumn::Full`, 100 000 records per view). It returns, as
`NamedPlot` values:

| View | Content |
| --- | --- |
| `PerformanceComparison-Evaluations` | Measure (top) and sample purity (bottom, `[0, 1.05]`) over the cumulative evaluations. The box run is neutral and dashed with a square end; reference runs are `#222222` with diamonds, listed first. Up to six runs, every other run has its own item color, line pattern (solid, dash-dot, dotted, dash-dot-dot), and marker (circle, triangle up, triangle down, filled plus, filled cross, hexagon). With more runs, at most four non-dominated runs of the cost view keep a color (`<ID> (non-dominated)`), and the other runs become thin light grey context lines counted in `other runs (<n>)`. |
| `PerformanceComparison-Cost` | Only when the finite totals of the runs take more than one value: the last measure against the total evaluations (`0` to `1.1 max(1, largest finite total)`, box run included). Runs are blue circles, reference runs dark diamonds, the box run a grey square. Grey rings mark the non-dominated runs, a grey step line joins two or more distinct front points, and a dash-dot line shows the front of the runs with purity 1 when it differs. |
| `PerformanceComparisonFinal` | A dot chart with one row per run in case order and a `box run` row at the top: last measure, last sample purity, and total evaluations, each value written beside its dot. A dashed line marks the box measure, a dotted line the measure of the only reference run; thin lines separate rows of different families. Every run is named. |

`batch_sensitivity_svg(view, scale, options)` draws one `SensitivityView { option_name, reference_id, value_source,
reference, individual, others }` of `SensitivityPoint { option_value, measure, evaluations, purity, started_rate }`
values: the last measure, the total evaluations (`0` to `1.15 max(1, largest finite total)`), and the last sample
purity against the option value. Grey dots show every related run (`other runs (other options differ)` when some
other run exists), blue points joined by a line the runs that change only this option (`only <option> changed`), and a
dark diamond the reference (`reference run <ID>`). `+n` beside the reference counts the other runs whose point lies
within 5.5 pixels (`Full`) or 5.2 pixels (`Single`) of it in both directions, per panel. The option axis is
logarithmic when all related values are positive and span more than a factor of 100; a linear axis puts its ticks at 2
to 8 tested values when their smallest gap is at least 5 % of their span (`6.4 / 3.4` times that at `Single`). The
horizontal label is `option <name> (executed)` or `option <name> (declared)`, and a caption line explains the source.
For `growth_rate`, a run whose started rate (`started_rate`) differs from its option value by more than
`1e-12 + 1e-9 |value|` started at a clipped rate: no line joins it, the label ends with `(<source>, before
clipping)`, and either a hatched band beyond the common clipped rate `r` with `initial growth capped at <r>` or a
`ran at <rate>` text marks it.

Rules of every batch view: the measure of a run is `measure_before_trim` divided by `BatchMeasureScale::normalization`
(`BatchMeasureScale::default()` keeps the raw measure, `BatchMeasureScale::relative(value, source)` gives the labels
`relative measure V / V_box`, the note `V_box: <source>, <value>`, and the guide `V = V_box`). A last purity below 1
gives an open (white) marker and the legend key `open: last sample purity below 1`. A nonfinite value draws no marker,
no line segment, and no text, keeps its row, and counts in `skipped`; the evaluation axes take only finite totals. The
logarithmic rule, the axis break, and the edge arrow are those of the SSO comparison views. A logarithmic axis widens
its value range by a margin in decades: 10 % of the span on the final-value measure axis, 6 % on the option axis, and
the factor 1.3 on the history axes. The span is a difference of logarithms, so values such as `1e-200` and `1e200`,
whose ratio exceeds the `f64` range, keep their places. A widened limit that no positive finite `f64` holds stays at
the extreme value of its side, so every finite value stays on the axis. Validation comes first:
`max_points must be positive`, `measure normalization must be finite and positive`, the history contract,
`cannot plot batch results with empty measure`, `value_source must be executed or declared`, the label check, and
`view records exceed max_points`.

`export_component(name)` returns a portable folder name: the UTF-8 bytes percent-encoded with uppercase digits
(ASCII letters, digits, `-`, `_`, and `~` kept, so `.` becomes `%2E`), `%45` for an empty name, the prefix `%52` for a
Windows device name in any letter case, and, above 180 characters, `%54` + the first 100 characters + `-` + the
SHA-256 digest of the name (`designopt_core::sha256_hex`). `identifier(text)` prepares a case ID or option name as
figure text. `designopt_examples::batch_figures` connects SSO batch cases and runs with these functions.

Adaptations from DesignOptPy `plot_batch_box_metrics` and `plot_batch_component_metrics`:

- Names at the line ends of the evaluation view stand at the right edge of the measure panel, stacked without
  overlap and kept inside the panel, as in the SSO comparison views.
- The cost view places each label right, left, above, or below its point, references first, then the front, then the
  other runs by crowding; a run without room is named in the caption (`unlabeled (no room): <ID>; see the final-value
  view`). It draws no cluster letters, case numbers, or key below the plot. A guide name stands above its line where it
  covers no point (left end, right end, or middle).
- Sizes follow the native width classes: 640 pixels (`Full`) or 453 pixels (`Single`) wide, 720 or 453 for the dot
  chart; data heights in pixels times the height scale of the width class, with the DesignOptPy height ratios
  (evaluation view 1.6 to 1.0; sensitivity 1.5 to 1.0 to 0.8). The evaluation and cost views with one or two rows
  are golden landscape figures (640 x 396 or 453 x 280; see the SSO run histories below); the evaluation view with
  the box strip (three rows), the dot chart, and the sensitivity figure keep their row heights. The dot chart has 28 pixels per row (the box row
  counted), so its 14-pixel row names always fit, and the DesignOptPy name shrink above 30 rows is not needed.
- At `Single`, the dot chart uses the width ratios 1.25, 0.75, 1.25, two outer ticks on a linear measure axis, and
  axis labels broken at 14 characters; count axes have half as many ticks.
- Identifiers: a control character or a character that XML cannot hold becomes `?`. A word joiner (U+2060, no width)
  follows a `^` that the label rule would draw as a power, so `c^2` reads as typed; the SVG text then holds that extra
  character. DesignOptPy also replaces format and separator characters that `str.isprintable` rejects; this crate
  keeps them.
- The box run is a plain `SsoRunHistory` named `box run`, not a `BatchFigureRun`: it has no family and no reference
  role, so those fields would be unused inputs.
- The logarithmic axes use the axis of the SSO frame and its P20 rule, not `AxisScale` of `PlotOptions`; both rules
  take the same decision.

## SSO run histories

`SsoRunHistory` is the plain per-iteration history of one stochastic solution space optimization (SSO) run, with
the field names of the DesignOptPy `BoxRunMetrics` and `ComponentRunMetrics`. `n` is `measure_before_trim.len()`;
every per-iteration series, recorded optional series, matrix, and stage series has `n` values. NaN marks an
unavailable value, and an infinite measure, purity, or normalized measure is unavailable as well; a missing value
breaks a line and never becomes zero. `kind` (`SsoRunKind::Box` or `Component`) selects the wording and the
kind-specific views; box-only fields on a component history and the reverse are input errors. `stage_times` holds
`StageTimeSeries { stage, seconds }` for the stages of the stage table of the kind (`BOX_TIME_STAGES`,
`COMPONENT_TIME_STAGES`); NaN marks a stage that did not run in an iteration. `growth_target` records the target
purity of the growth adaptation: `Unrecorded`, `NotAdapted`, or `Purity(t)`.

`sso_metric_views(history, options)` returns the views as `NamedPlot { name, plot }` values, in this order:

| View | Box | Component | Drawn when |
| --- | --- | --- | --- |
| `TotalMeasure` | yes | yes | always: measure before (dashed) and after (solid) trimming, the trimmed-away band, the normalized right axis, a reference line, the measure cap with off-scale marks, the final value, and the cost axis |
| `IntervalSizeNormalized` / `ComponentMeasures` | yes | yes | an item series is recorded |
| `IntervalBounds` | yes | no | `box_bounds` is recorded (at most six variables) |
| `GrowthRate` | yes | yes | always: growth rate above the sample purity, with the target purity and its binomial ±2σ band |
| `NumberLabelSamplePoints` | yes | yes | always: good and bad samples, or the recorded label counts under requirement spaces |
| `TotalMeasureRelativeChange` | yes | yes | always: relative change, fraction kept by trimming, and purity |
| `NormalizedMeasureSample` | yes | yes | always: the path of purity and normalized measure, with named milestones |
| `PaddingRatio` | no | yes | `padding_ratio` is recorded |
| `TimeElapsed` | yes | yes | some stage series or the iteration time is recorded |
| `CumulativeTimeElapsed` | yes | yes | the stage times stack, or `cumulative_time` has a finite value |
| `TotalTimeElapsed` | yes | yes | the stage times stack |

A history without iterations gives no view. `SsoMetricOptions` holds `target_accepted_fraction` (drawn only when
the run's own target allows it: `NotAdapted` rejects a value, `Purity(t)` accepts only `t`), `reference_measure`
and `reference_label`, `column` (`FigureColumn::Full`, 640 pixels, or `Single`, 453 pixels with heights scaled by
453/640), and `max_points` per view. A view with one or two rows of panels is a golden landscape figure of
`style::figure_size`: 640 x 396 pixels at `Full` and 453 x 280 at `Single`. The title, legend, and notes take their
room inside that frame, and the data rows share the rest in proportion to their natural heights; the view is built
again at those heights, so labels that it spreads by pixel distances stay apart. The names at the line ends stand
14 pixels apart and stay inside their panel: a stack that would pass the panel top moves down, and one that would
pass the bottom moves up. When the text would leave a row less than 60 pixels, or less than the height of its name
stack (one font size above the top baseline, a quarter font size below the lowest one, and 14 pixels per further
name), the figure grows instead, and the rows keep their proportions.
`IntervalBounds` with three or more variables (84 pixels per variable row) and `TotalTimeElapsed` (30 pixels per
stage bar) keep a height per row. `sso_comparison_views` and
`batch_comparison_svgs` apply the same frame to their views with one or two rows of one panel each; views with more
rows or with side-by-side panels keep their row heights, except that a row shorter than its name stack grows to
the stack height and the figure grows by the difference. The stage times stack when no stage value is infinite, the iteration times are
finite with a positive sum, and the stages fit inside each iteration; then stages of at least 2 % of the run time
are major, the others merge into "minor stages", and recorded time that no stage covers reads "not attributed to a
stage". The box stage table holds the trimming-order and leanness stages, which box runs time too.

`sso_comparison_views(box_runs, component_runs, options)` compares runs (`SsoComparisonRun { history, label,
color, marker, line_dash }`, with family defaults by position) in the views `Measure`, `NormalizedMeasure`,
`GrowthRate`, `NumberSamples` (not when every run keeps one sample count), `TotalTime`, `MeasureRatioPurity`,
`PurityNormalizedMeasure`, `EvaluationsPurityNormalizedMeasure` (only when more than one per-iteration count
exists), and `ComparisonFinal`. With both methods and more than four runs, the history views draw the box runs
above the component runs on one scale, each block with the minimum-to-maximum range of the other method as a grey
band. The band follows the drawn line segments of the other method's runs, so an iteration that none of them
records leaves a gap in it. A measure axis is logarithmic when the last values span more than a factor of 100; its
lower limit lies below the smallest positive value, so a run that starts at zero keeps its positive values on the
axis. In the history views, an upper limit that would exceed the largest `f64` value stays at the largest measure.
Otherwise an early peak
far above the settled values moves to an upper panel (an axis break), and a single value above the break is an
arrow at the top edge with its value. An open end marker and a degree sign after a name mean a last sample purity
below 1. When no run has an iteration, the function returns no view after its validation. `SsoComparisonOptions`
holds `column` (the wide views `PurityNormalizedMeasure` and `ComparisonFinal` are 720 pixels at full width) and
`max_points`.

Number text: values have three significant digits; a value from 999.5 to below 10 000 reads as a whole number
(`1230`, `1000`), never in e notation; outside `[0.001, 10 000)` a mantissa and a power of ten (`2.37 × 10^-5`, drawn
as a superscript). Durations take µs, ms, s, or min by their size.

The adapters of `designopt_examples::sso_figures` convert `designopt-sso` results and metrics into
`SsoRunHistory` (`box_run_history`, `box_metrics_history`, `component_run_history`, `component_metrics_history`).
`MarkerShape` (in `style`) names the run markers, with the names of its rustdoc table. Equal-area rule: every filled
glyph of one radius encloses the area of the circle of that radius, so no shape looks heavier; the Matplotlib size
ratios of DesignOptPy correct Matplotlib glyphs and are not applied again. The dot is smaller on purpose.

Presentation details that the native views draw in a simpler form: callout and end-label placement and their
collision avoidance, legend width fitting, direction arrowheads on paths (one triangle marks the longest segment),
the fixed axes height correction, text halos, label wrapping widths, z-order tricks, the colored iteration key of a
dense `NormalizedMeasureSample` (a note names the ramp), and the width ratios of `ComparisonFinal`.

## Region-state evolution

`component_evolution_svg(panel, legend, options)` draws one component in one iteration with one or two
coordinates, and `component_evolution_scene(panel, legend)` with three. An `EvolutionPanel` holds the axis labels
and design-space limits, the `EvolutionRegion` values in drawing order (state `RegionState::{Initial, Grown,
BeforeTrim, Trimmed}`, the classified slice of `candidate_slice`, and a `RegionStyle`), the sample rows with one
`EvolutionSampleClass` and one color each, the point size in square points, the phase, and whether it is the first
iteration. `RegionStyle::initial()`, `grown()`, and `trimmed()` give the reference styles: a dashed `#8C8C8C`
outline; blue at opacity 0.2 with a blue edge; blue at opacity 0.32 with a darker edge. Two coordinates draw the
fills and their outlines in a square data area over the design-space limits; one coordinate draws one row per state
and per sample group, each named with its count; three coordinates draw the grown and trimmed surfaces and the
samples in a box that spans the design-space limits (`Scene3d::axis_limits`). The scene carries the panel title
(`Scene3d::title`), and `scene3d_svg` writes it as the plot title. The scene legend writes each line of the legend
title as one entry, so a title with line breaks fits a narrow panel. Two legend labels break into two lines, as
DesignOptPy breaks them: `RegionState::Grown.label()` ("region after growth", "(before trimming)") and the label of
`EvolutionSampleClass::ExcludedByOtherComponent` ("not acceptable, inside the trimmed region,", "excluded by another
component"); the merged keys of a single figure break before "(trimming removed nothing visible)" and "and before
trimming". On one line, the class label is wider than a series panel (305 pixels for two coordinates, 380 for three).
A series legend (`EvolutionLegend::states` is `Some`) names the region before trimming one way in every panel, as
DesignOptPy does: one key "region before trimming" stands for the grown state of exploration iterations and the
before-trim state of consolidation iterations. A one-coordinate legend lists only the sample classes, because the
rows of the panel name the region states. `component_evolution_legend_height(panel, legend, options)` returns the
height of the legend rows of `component_evolution_svg` from the same layout code (zero without a legend); the series
adapter adds it to the height of the panel that carries the legend, so that panel keeps the data area of the others.
Render the scene with
`Camera3d::normalize_axes` for a cube, as the two-coordinate panels are square; the adapter does so. The
renderers draw supplied geometry and classes only. The
adapter `designopt_examples::sso_figures::component_evolution` classifies the retained regions, sorts the samples
(`evolution_sample_classes`), and composes separate figures or a series; a series holds at most 64 iterations
(select them with `iteration_indices`). Under its partial missing-evidence policy, each region state is drawn when
its own regions are retained. The frame draws major grid lines only and has no minor ticks, so the native options
have no `grid_style` field.

## Projection figures

`projection_svg(data, style, options)` draws one projection pair. `ProjectionData` holds the projected rows, their
good, physically feasible, and rejected labels, the zero-based violated requirement of each bad row, and the
design-space and solution-box bounds. The layers follow the DesignOptPy order: physically infeasible rows (open
rings), one layer per violated requirement (a cross, then an open triangle, square, diamond, and downward
triangle), model-rejected rows (plus signs), and valid rows (green dots). Markers shrink above 400 rows. Dashed
guides extend the solution-box bounds, and the solution box is drawn on top. The legend names each drawn layer with
its count of rows, then the guides and the box. `ProjectionStyle` sets `axes_labels`, `requirement_colors`,
`requirement_labels`, `rejected_color`, `plot_intervals`, `plot_solution_box`, the overrides `valid_options`,
`bad_options`, `infeasible_options` (`MarkerOptions { color, shape, filled, outline, size, area, edge_width,
opacity, label }`) and `interval_options`, `box_options` (`LineOptions { color, width, dash, opacity }`), and the
text overrides `axis_label_options` (`TextOptions { font_size, color }`, the DesignOptPy keyword) and
`legend_options` (`LegendOptions { font_size }`). Every size of the style uses the Matplotlib point (1/72 inch):
`area` is the scatter size `s` in square points and replaces the density-scaled area, `edge_width` is the outline
width in points (a filled shape then draws an outline in its own color), `LineOptions::width` is the line width in
points, and `font_size` is the text size in points. The figure draws 100 pixels per inch, so one point is 100/72
pixels. The default guides are 1.2 points (1.67 pixels) wide, and the default box is 1.8 points (2.5 pixels) on a
white 3.6-point under-stroke; a replaced box style is 2 points wide. A set axis-label size and color apply to both
axis labels, and a set legend size applies to the entry texts in place of `PlotOptions::legend_font_size`, with
legend rows 1.5 times that size high; unset, the axis labels keep 15/16 of `PlotOptions::label_font_size` and the
legend entries `PlotOptions::legend_font_size` (15 and 14 pixels by default). `MarkerOptions::outline` `Some(false)`
draws no outline around a fillable shape (the Matplotlib `edgecolors="none"`), and `Some(true)` draws one also around a
filled shape. A stroke shape (plus, cross) has no face, and Matplotlib draws it in its face color only: with
`filled: Some(false)` it draws nothing, otherwise it draws in the layer color with `edge_width` or the layer width.
An open shape or a stroke shape with an `edge_width` of zero draws nothing, in the plot and in the legend key, as
Matplotlib draws a mark without face color and line width; the legend text and the counts stay. `opacity` lies in
`[0, 1]` and also fades the legend key. `designopt_xray::projection_style` and
`XRaySession::projection_svg_with_style` draw X-Ray projections with the colors, texts, and display options of the
configuration.
