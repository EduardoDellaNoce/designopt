# designopt-plotting

`designopt-plotting` draws the figures of DesignOptRs as self-contained scalable vector graphics (SVG) text.
It shows how an optimizer reached its answer: iterations, search directions, populations, sampled boundaries,
solution boxes, and truss structures. It takes plain numerical records, so it draws the results of any crate.
It opens no window and starts no other language runtime.

![Conjugate gradients on the Rosenbrock valley: the local view of each step beside the accepted path](../../media/gradient_progress.gif)

The animation comes from the example [`readme_media.rs`](examples/readme_media.rs).

## Install

```shell
cargo add designopt-plotting
```

Two optional Cargo features add raster output. Default builds have neither dependency.

| Feature | Adds | Use it for |
| --- | --- | --- |
| `gif-export` | `resvg` and `gif` | GIF animations (`animation::write_gif`, `azimuth_rotation_gif`) |
| `figure-export` | `resvg` | PNG copies of SVG figures (`FigureExporter::write_png`) |

## Draw a figure

A plot function takes `ndarray` 0.17 views of `f64` values and a `FigureOptions` (title, size, text, item limit).
A view with one pair of axes also takes an `AxesOptions` (labels, limits, scales, aspect). A view that lays out its
own panels takes only `FigureOptions`. Each view returns an `SvgPlot`.

```rust
use designopt_plotting::{AxesOptions, FigureOptions, scatter_svg};
use ndarray::array;

let points = array![[0.0, 1.0], [1.0, 2.0], [f64::NAN, 3.0]];
let good = [true, false, false];
let (figure, axes) = (FigureOptions::default(), AxesOptions::default());
let plot = scatter_svg(points.view(), Some(&good), &figure, &axes)?;
// Two rows are drawn: a green circle (good) and a red cross (bad). The NaN row is counted, not drawn.
assert_eq!((plot.plotted, plot.skipped), (2, 1));
# Ok::<(), designopt_core::DesignOptError>(())
```

`plot.write(path)` saves the figure. A failed write keeps the earlier file.

## Save a run and animate it

The `output` module creates a run folder and writes an `index.html` page that shows every figure.
The `animation` module writes numbered frames that the page plays with a slider.

```rust,no_run
use designopt_plotting::animation::{AnimationOptions, write_frame_sequence};
use designopt_plotting::output::{create_run_folder, open_in_default_viewer, write_gallery_index};
use designopt_plotting::{AxesOptions, FigureOptions, history_svg};

let folder = create_run_folder("RESULTS", "my_study")?; // RESULTS/my_study/YYYY-MM-DD_HH-MM-SS
let values = [4.0, 2.0, 1.5, 1.2, 1.1];
let (figure, axes) = (FigureOptions::default(), AxesOptions::default());
history_svg(&values, &figure, &axes)?.write(folder.join("history.svg"))?;
write_frame_sequence(&folder, "history", values.len(), &AnimationOptions::default(), |k| {
    history_svg(&values[..=k], &figure, &axes)
})?;
if let Some(index) = write_gallery_index(&folder, "My study")? {
    open_in_default_viewer(&index)?;
}
# Ok::<(), designopt_core::DesignOptError>(())
```

## What you can draw

| Figure family | Entry points | Use it to |
| --- | --- | --- |
| Samples and histories | `scatter_svg`, `scatter_svg_colored`, `history_svg`, `history_xy_svg`, `diagnostic_svg`, `histogram_svg`, `heatmap_svg` | Show classified samples, convergence histories against iterations, evaluations, or time, and labeled evidence on shared axes. |
| Wolfe line search | `wolfe_conditions_svg` | Compare the decrease and curvature tests at the same steps. The ring marks the accepted trial. |
| Point-optimization progress | `gradient_progress_svg`, `line_search_progress_svg`, `constraint_progress_svg`, `objective_progress_svg`, `population_progress_svg`, `population_stage_svg`, `bayesian_frame_svg` | Replay a solver step by step: gradients, line-search trials, constraint violation, populations, and acquisition functions. Every frame has one size, so the frames animate. |
| Point-optimization results | `point_optimization_results_svg`, `design_variable_summaries_svg`, `scalarized_objectives_svg`, `pareto_archive_svg`, `objective_landscape` | Show the final dashboard of a run: design and objective histories, contours with constraints, and Pareto archives. `objective_landscape` evaluates the background once and checks its cost first. |
| Solution spaces | `boxes_svg`, `intervals_svg`, `box_history_svg`, `projection_svg`, `candidate_slice_svg`, `component_boxes_svg`, `component_regions_svg`, `component_evolution_svg` | Show solution boxes, candidate regions, and how a region grows and is trimmed. |
| SSO run metrics | `sso_metric_views`, `sso_comparison_views`, `batch::batch_comparison_svgs`, `batch::batch_sensitivity_svg` | Compare measure, purity, and cost of one or many solution space optimization (SSO) runs. |
| Surrogate models | `surrogate_svg`, `surrogate_calibration_svg`, `surrogate_sections_svg`, `cross_validation_svg`, `classifier_training_svg`, `top_down_iteration_progress_svg` | Check predictions against observations, uncertainty calibration, and the progress of active learning. |
| Fields and 3D scenes | `contours_2d`, `isosurfaces_3d`, `contour_svg`, `scene3d_svg`, `azimuth_rotation_frame`, `box_scene` | Extract and draw level sets of sampled fields, and turn a 3D scene. |
| Trusses | `truss_diagnostic_svg`, `truss_structure_svg`, `truss_structure_with_regions_svg` | Show member responses, deformed shapes, loads, supports, and the solution space of movable nodes. |
| Composition and output | `svg_grid_with_title`, `output`, `animation`, `FigureExporter` | Combine panels, save run folders, write frame sequences and GIF files, and make PNG copies. |

The progress views take plain data records, not solver types, so this crate does not depend on `designopt-point`.
The rustdoc of each progress view shows the conversion from a solver result.
The adapters of the `designopt-examples` crate convert `designopt-sso` and `designopt-point` results.

## Conventions

- **Counts.** `SvgPlot::plotted` counts the drawn finite items. `skipped` counts the items omitted because a value
  is not finite, or is zero or negative on a logarithmic axis. Every figure prints these counts in a note.
- **Missing data stays missing.** A NaN value is never drawn as zero. It breaks the line of a history.
- **No silent thinning.** `FigureOptions::max_points` rejects too much input with an error. No figure samples its input.
- **Good and bad colors.** `style::GOOD_COLOR` (green circles) marks good, accepted, or feasible designs, and
  `style::BAD_COLOR` (red crosses) marks bad, rejected, or infeasible designs. No other series uses them: other series
  use `style::item_color`. The good and bad colors and the first four item colors come from Paul Tol's colorblind-safe
  palette; the other four item colors were chosen to stay apart under simulated color-vision deficiencies. The
  `palettes` module holds more categorical palettes.
- **Sizes.** `FigureOptions::default()` is a 640 x 396 pixel golden landscape. `style::figure_size` gives the seven
  shapes (2:1, golden, ISO 216, and square, in landscape and portrait) and the single-column widths.
  `FigureOptions::set_figure_size` takes a physical size.
- **Axis scales.** `AxesOptions::x_scale` and `y_scale` select linear, logarithmic, or symmetric logarithmic axes
  for `history_svg`, `history_xy_svg`, and `diagnostic_svg`. Other figures choose their own scales and reject a
  caller scale, so no scale is ignored silently.

## What a figure does not show

A figure draws the records that it receives. It does not compute missing solver states or certify a result.

- A projection hides the other coordinates. It cannot certify a full-dimensional feasible region.
- Contours and isosurfaces describe a piecewise-linear interpolant of the samples, not the model between them.
- A surrogate band shows the supplied standard deviation. It does not prove probability calibration.
- Population ranks, Pareto fronts, and truss responses come from the caller. The figures do not compute them.

## Examples and reference

- From `designoptrs`, run `cargo run -p designopt-plotting --example export_gallery`, `scientific_gallery`, or
  `point_progress_gallery`. Each saves its figures in a new run folder and opens the figure index.
  `--no-show` saves without opening the index. `--output DIRECTORY` replaces `RESULTS`.
- The rustdoc of each function states its inputs, rules, limits, and errors.
  Build it with `cargo doc -p designopt-plotting --features gif-export,figure-export --open`.
- The [DesignOptRs examples](../../examples/README.md) draw these figures for complete studies.
