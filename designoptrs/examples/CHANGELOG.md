# Changelog

## Unreleased

### The quadrotor applications are a module of this crate

- **Breaking:** the crate `designopt-applications` is now the module `designopt_examples::applications`. Only the UAV
  lessons used it, and it is example material, so it is not published. Replace `designopt_applications::` with
  `designopt_examples::applications::`. The model, the costs, the bundled catalogue, and the results do not change.
- The bundled catalogue is in `data/quadrotor_catalogues`, and the model guide is `quadrotor_applications.md`.
- The feature `catalogue-io` is removed: `load_quadrotor_catalogues` is always available, because this crate already
  depends on `designopt-io`. Run the catalogue example with `cargo run -p designopt-examples --example
  quadrotor_catalogue`.
- The changelog of the former crate is at the end of this file.

### The crate moved to `designoptrs/examples` and is not published

- The crate folder is `designoptrs/examples` instead of `designoptrs/crates/designopt-examples`. The crate name, the
  binaries, and the commands (`cargo run -p designopt-examples --bin NAME`) do not change.
- `publish = false`: the lessons and applications run from the repository, so `cargo publish` refuses the crate.
  The library crates do not depend on it.

### A failed PNG copy no longer stops a run

- With `--figure-formats svg,png`, `RunOutput::write_svg` reports a PNG copy that cannot be written as
  `PNG: <path> not written: <error>` and returns `Ok`, because the SVG file, the figure itself, is written. Before,
  the error stopped the run. `application_truss_movable_node_solution_spaces --fast-first-run --topology
  36-coordinate-spatial --figure-formats svg,png` stopped this way with a renderer panic at
  `PerformanceComparisonDisplacement/MeasureRatioPurity.svg`, whose measure ratios reach 1.93e10 (the measure before
  trimming of the 36-coordinate box grows 1.93e10 times from iteration 1 to 2, about 1.93 times per coordinate). `designopt-plotting` now
  clips such far-out coordinates, so that run now writes all 31 PNG copies (26 at scale 2, the five 2560 x 1920 truss
  figures at scale 1.84). In that run, `MeasureRatioPurity.svg` and `PerformanceBoxDisplacement/TotalMeasure.svg` (a
  dashed measure line through y = -16618.75 px) hold clipped coordinates and draw the same picture; 172 of the 181
  SVG files are byte-identical to those of the previous version, and the other 7 differ only in their measured
  times. Result signal: console lines only.

### GIF turns build their frames on several threads

- The GIF turns of `write_movable_node_figure` build, rasterize, and quantize their frames on every available thread
  through the new default of `designopt_plotting::animation::GifOptions::workers`, and write them in frame order. The
  GIF files are byte-identical to those of the previous writer, which built the frames one after the other. The
  `Rotation:` and `GIF:` lines keep their text and order. Measured on 2026-11-28 in release runs of
  `--fast-first-run --topology 36-coordinate-spatial --no-show`, one run each, one after the other, on one computer
  with 12 hardware threads shared with other work: `application_truss_movable_node_solution_spaces` took 189 s
  instead of 781 s (34 to 45 s instead of 128 to 212 s per GIF turn of a region figure, 7 s instead of 22 s for
  `InitialTruss`), and `application_truss_movable_node_optimization` took 73 s instead of 140 s (5.3 to 8.8 s instead
  of 9.7 to 24.9 s per GIF). Both pairs of runs wrote byte-identical GIF files. Tradeoff: a GIF turn holds a batch of
  frames per thread in memory instead of one frame. Result signal: none.

### PNG copies of large figures

- With `--figure-formats svg,png`, `RunOutput::write_svg` writes a figure whose PNG copy at 2 raster pixels per SVG
  pixel exceeds the raster limits (each side at most 16384, the area at most 16,777,216 pixels) at the largest scale
  that fits (`designopt_plotting::png_fitting_scale`, a multiple of 0.01), and its line becomes
  `PNG: <path> (WxH pixels, scale S: the raster limit)`. Before, the run failed at that figure: the 2560 x 1920
  spatial truss figures of `application_truss_movable_node_solution_spaces --topology 36-coordinate-spatial` need
  5120 x 3840 = 19,660,800 pixels at scale 2; they now get 4711 x 3533 pixels at scale 1.84. A very large figure can get a scale below 1, so its copy has fewer pixels than the
  SVG. Figures that fit keep scale 2, their PNG files, and the line `PNG: <path>`. Result signal: console lines only.
- UAV product family: remove `UavFigureOptions::validate_formats` and `UavFigureOptions::largest_figure_sizes`, which
  this unreleased version added to reject a `figure_size` whose largest figure needed a PNG copy beyond the raster
  limits. With the smaller scale, PNG copies accept every size that `UavFigureOptions::validate` accepts, as SVG-only
  runs do: `application_uav_product_family --figure-formats svg,png` no longer rejects a `--figure-size` above 1206x746
  at the default proportions. **Breaking:** callers of the two methods call `UavFigureOptions::validate`.

### Results files retry a short Windows refusal

- `RunOutput::write_results` and `RunOutput::write_results_as` rename the staged results file through
  `designopt_core::rename_staged`. On Windows, a rename that fails with the access-denied error or the sharing
  violation, for example while a virus scanner holds the staged file open, is tried again for up to 1.91 s. Before, one
  such refusal made the run fail. Other systems and other errors keep the single rename. Result signal: none.

### Shared model handle of a custom acquisition

- `bayesian_progress::bayesian_progress_1d` gives a custom acquisition the retained `previous_surrogate` handle of each
  record, as the `designopt-point` acquisition callback now requires (`&Rc<dyn SurrogateModel>`). Result signal: none.

### Figure shapes and PNG resolution

- PNG copies (`--figure-formats svg,png`, Cargo feature `figure-export`) now render at 2 raster pixels per SVG pixel
  (was 1.5): 200 pixels per inch of the figure sizes, the 200 DPI raster resolution of DesignOptPy, so a 640 x 396
  figure gives a 1280 x 792 PNG. SVG files keep their nominal size. Tradeoff: a PNG copy has about 1.8 times the
  pixels, and its file is larger. Result signal: none.
- The lesson figures follow the shapes of `designopt_plotting::style::figure_size`: the default plot size is the
  landscape 640 x 396 pixels; every 3D view, the two-coordinate views with one screen scale (ellipses, sampling
  regions, bounding boxes, search paths, crash and A-space boxes, product-family designs, the Pareto front check),
  and the surrogate prediction-against-truth plots take the square 480 x 480 pixels, also the bead-slide component
  views of two and three heights; a title too wide for a square figure (tutorial 03 training data, the bead-slide
  component views, component sharing with empty common bounds, the tutorial 04 box scene) moves its first part into
  a title band inside the square, and the view takes the rest of the height (the new `height_below_title`). The
  progress views, the result dashboards, the Pareto archive view, the projection rows of tutorial 02 and of
  `data_to_model_to_solution_space`, the tile grid of tutorial 09, the side-by-side region panels of the
  area-stiffness study, the two mapping-parity panels of `surrogate_mapping_equivalence` (1280 x 480 together), and
  the truss drawings keep 640 x 480 pixels per panel through the new constant `PANEL_SIZE`; the other tile grids and
  the region-evolution figures keep their sizes. The SSO metric and comparison views with one or two rows are golden
  landscape figures (see the `designopt-plotting` changelog). Result signal: none.
- `product_family_demos::legend_height` takes the base height of the figure shape as its first input. **Breaking:**
  callers pass it.
- UAV product family: the cost and work-count figures are 640 x 396 pixels (were 640 x 440 and 640 x 400), an
  assignment figure 480 x 480 (was 640 x 500), and a run-distribution panel 400 x 247 (was 400 x 400); the tiles keep
  420 x 360 and 420 x 460. `UavFigureOptions::figure_size` scales every height by `H / 396` and every text size by
  `min(W / 640, H / 396)`, so the default text sizes stay. The smallest accepted figure size is 384 x 320 pixels (was
  406 x 280): below it, a run-distribution panel is smaller than the 240 x 200 panel minimum; a small study draws every
  figure at 384 x 320. With PNG copies, the largest size of the default proportions is 1206 x 746 pixels (was
  1609 x 1106). `--figure-size` documents the default 640x396. **Breaking:** a figure size of the former proportions
  draws taller figures, and the sizes with a height of 280 to 319 pixels, valid before, are now input errors (the
  message names 384 x 320), while widths of 384 to 405 pixels become valid. Result signal: none (no study result
  changes).

### Movable-node truss figures: one half-size GIF turn for every spatial figure (breaking)

- `write_movable_node_figure` writes the camera turn of every spatial figure as one looping GIF file `<figure>.gif` of
  all 150 frames at half the figure size (new constant `ROTATION_GIF_SCALE = 0.5`; 1280 by 960 pixels for the 2560 by
  1920 figures of `36-coordinate-spatial`). It prints `Rotation: rendering the 150 GIF frames of <figure>` before the
  first frame and `GIF: <path> (150 frames, 1280x960 pixels)` at the end; the run-folder `index.html` shows the GIF. A
  figure with region layers writes only the GIF, instead of every fifth SVG frame in `<figure>-rotation/`. A figure
  without region layers keeps its 150 SVG frames, the slider, and the line `Frames: <folder> (150 frames)`, and it also
  writes the half-size GIF (before, it wrote a full-size GIF, and only in a build with the optional `gif-export`). This
  covers `InitialTruss` of the solution-space study and every spatial figure of the optimization lesson. Cost: one more
  half-size GIF per spatial figure without region layers. Measured in a release run of
  `application_truss_movable_node_optimization --fast-first-run --topology 36-coordinate-spatial --no-show` (eight such
  figures, one run on a computer shared with other work): 5.3 s to 8.8 s and 2.1 MB to 8.4 MB per GIF; the run took
  73 s and its folder 76 MB. **Breaking:** remove `ROTATION_REGION_FRAME_STEP`, and the line
  `Frames: <folder> (30 of 150 frames)` no longer occurs.
- Tradeoff: a GIF frame holds at most 256 colors (0.15 % to 0.19 % of the pixels of measured half-size frames changed
  by more than 8 of 255 levels against the lossless raster of the same size; 0.06 % at the full size), has half the
  resolution of the figure, and plays by itself without a slider. The frames take time to render, so the run takes
  longer: the release run `--fast-first-run --topology 36-coordinate-spatial --no-show` took 189 s instead of 49 s (34
  to 45 s per GIF turn, with the frames built on 12 threads of a computer shared with other work; see the section
  above). In exchange, its run folder takes 72 MB
  instead of 2090 MB, a region turn takes 9.4 to 11.4 MB instead of about 505 MB of SVG frames, and the turn shows all
  150 views instead of 30. `--no-rotating-views` skips the turns.
- Make `gif-export` a default feature of this crate. It adds pure Rust dependencies (`resvg`, `gif`, and their
  dependencies, already in `Cargo.lock`) and 2.7 MB to the release binary of the study (9.9 MB to 12.6 MB). A build with `--no-default-features`
  writes no GIF: no turn of a figure with region layers, and only the SVG frames of the other spatial figures.
  `application_truss_movable_node_solution_spaces` and `application_truss_movable_node_optimization` print one note per
  spatial run that names the feature.
- `RunOutput::write_svg` adds the culled back faces of closed region surfaces to its console line:
  `SVG: <path> (N items; M skipped; K hidden back faces not drawn)`. `N` keeps its meaning (every surface triangle
  counts); figures without culled faces print the line as before. Result signal: console lines only; `Results.json`
  does not change (it names no frame file).

### One matching rule for choice names

- The lessons and studies read their choice options (methods, models, training methods, solution-space types,
  iteration-log levels, Runge-Kutta methods, and the study enumerations) under the choice-name rule of
  `designopt_core::choice_names`: a user-supplied name matches a valid name when both are equal after the ASCII
  letters `A` to `Z` are lowered and `_` is read as `-`; nothing else changes. Result signal: none. Every name that
  was accepted before selects the same choice and gives the same result; the rule only accepts more spellings.

### Run-time tables (documentation)

- Documentation: the run-time tables use new measurements of 2026-11-27 and 2026-11-28. A new release-build table
  holds every binary and every fast first run; the two debug-build tables keep their earlier values and lose their
  release columns. The documentation of tutorials 03, 04, and 07 refers to the tables instead of stating release run
  times, and the default movable-node solution-space study is a long run in the release build and a very long run in
  the debug build.

### UAV product family: results file, checkpoints, and redraw (P60; breaking)

- Add the module `uav_results` with the plain figure record `UavFigureData` (`Polytope`, `GroupBounds`,
  `AssignmentGeometry`, `FamilyGeometry`, `MetaheuristicSummary`, `ProductSpaceGeometry`, `ComponentFigureData`,
  `SearchRunMetrics`, `ProductSearchMetrics`), `UavFigureData::from_study`, `to_json`, and `from_json`, the JSON form of
  DesignOptPy `uav_product_family_results.py` (the same keys and tags). `from_json` checks every length and width that a
  figure relies on (1 to `MAXIMUM_PRODUCTS` = 5 products, one per product color; the component names and columns; one space
  per product; the widths of bounds, starts, and vertices; the faces of 2D and 3D polytopes; the group labels, group
  bounds, and design lengths; the metaheuristic series; the kinds and the row counts of the run histories) and names the
  key path of the first malformed value. Add `read_uav_figure_data`, `settings_value` (every option field; the nested
  records, also the solver and line-search controls of the seed repair, as nested objects), `preview_results`,
  `complete_results`, `checkpoint_results`, and `checkpoint_file_name`.
- **Breaking:** `uav_figures::write_family_figures` takes `&UavFigureData` instead of `&UavFigureInputs`;
  `UavFigureData::from_study(&UavFigureInputs)` builds it. `uav_figures::DrawableHull` moves to `uav_results::Polytope`
  (the shared name); `region_geometry` and `catalogue_hull_geometry` return it. The figures, their names, sizes, and
  texts do not change: a tiny study run gives byte-identical SVG files from the live data and from a redraw of its
  `Results.json`. The run-distribution median of the costs is computed from the saved finite costs with
  `quartile_summary`, as before.
- Add `uav_product_family::solution_spaces_with(..., on_product)`, which hands each finished product of step 2 to a
  callback on the calling thread, in product order; `solution_spaces` delegates with a callback that does nothing.
- `application_uav_product_family` writes `checkpoint-product-<p>.json` after each product of step 2 and `Results.json`
  (the preview at its end; a complete run before the figures and, when it draws figures, again after them), only with a
  run folder. The start notice names the files. Add `--redraw RESULTS_FILE`, which reads and decodes the file before the
  run folder exists, draws its figures with the figure flags of the call, prints `Redrawing the figures of <file>.` and
  `Redrew <n> figures from <file>.`, and rejects `--no-save` (`--redraw needs a run folder; remove --no-save`) and any
  study option (`--redraw draws saved results and runs no step; remove <option>`). Result signal: a saved run writes six
  more files; the printed results and figures do not change.
- Add `RunOutput::write_results_as(file_name, settings, results)`: `write_results` under another plain `.json` file name
  (no `/`, `\`, or `:`, a nonempty stem), checked before anything is written
  (`file_name must be a plain .json file name`); `write_results` delegates. Add `run_results::read_run_results(path)`
  with `MAXIMUM_RUN_RESULTS_BYTES` (50 MiB) and the checks and texts of the DesignOptPy reader, and the helpers
  `read_number` and `is_unavailable`.
- The tests read the DesignOptPy reference vector `G345-uav-figure-data.json`.

### Bayesian feasibility lesson on the library solver (P60; breaking)

- **Breaking:** `bayesian_point_optimization` is now the port of the DesignOptPy lesson
  `examples/simple_examples/bayesian_feasibility_search.py` on the library solver `designopt_point::bayesian` with
  `BayesianOptions::modeled_feasibility`, the constraint tolerance 0, and `initial_evaluations = 2`, so only the two
  supplied infeasible designs start the run and the first iterations seek feasibility. The option `--trial-batch-size N`
  (default 100, the library default) replaces `--acquisition-starts N`, which is now an unknown argument. The lesson
  prints the status, the evaluation counts, `model_fits`, `acquisition_rows`, the iterations, the analytic optimum, and
  the best feasible observation with the texts of the Python lesson; `--diagnostics` adds one line per iteration with
  the score kind, the largest probability of feasibility, and the converged acquisition searches. A saved run draws
  `bayesian_observations.svg` with `overlay_svg` (feasible observations as green circles, infeasible ones as red
  crosses, the analytic optima as dark plus signs) and writes `Results.json` with the keys of the Python lesson
  (`status`, `n_iterations`, `model_fits`, `acquisition_rows`, `best_feasible`, `observations`, `acquisition_kinds`).
  Result signal: the printed results, the figure, and the work counts change.
- **Breaking:** retire the examples study `designopt_examples::bayesian` (`bayesian_point`, `bayesian_point_with_callbacks`,
  `BayesianPointOptions`, `BayesianPointResult`, and their records) and its tests `bayesian_observed_incumbent.rs`,
  `bayesian_point_target_alignment.rs`, `bayesian_warm_start.rs`, and `bayesian_empty_initial_design.rs`. The library
  solver now holds its capabilities: modeled feasibility, the model-fit and acquisition-row budgets
  (`max_model_fits`, `max_acquisition_rows`), and warm-started fits. Library tests of `designopt-point`
  (`bayesian_modeled_feasibility.rs`, `bayesian_observation_ledger.rs`, and the existing Bayesian tests) protect the
  behaviors of the retired tests. Dropped with the module, because DesignOptPy has no counterpart: response uncertainty
  for the built-in acquisitions, the joint multi-output fit with its likelihood and fallback counters, and the count
  `acquisition_searches`.
- `bayesian_progress::bayesian_progress_1d` draws the score of a modeled-feasibility record: the acquisition times
  `previous_feasibility_model.probability(grid)` for kind `feasibility_weighted`, and the probability alone (zero-test
  scale 1) for kind `feasibility`, and passes the kind to the panel, so the frame names the score. A record of these kinds
  without its feasibility model is the input error "the result does not retain a feasibility model for this frame; rerun
  the optimization with BayesianOptions::retain_surrogates set and retained iteration history". `bayesian_history`
  copies the kind of each record. Result signal: none for runs without modeled feasibility.
- Compile-only updates for other P60 changes: `convex_hull_membership` passes `FacePointPreference::Center` to
  `find_convex_hull_facet_normal_inside`; `product_family_demos::rejection_reason_name` names the three new rejection
  reasons `nonfinite-linear-residual`, `linear-inequality`, and `linear-equality`; the `PreparedFamilyAssignment` literals
  of `product_family_box_optimization`, `product_family_component_sharing`, and the UAV study take the new linear-row
  fields from `Default`. Result signal: none.

### Tool demos

- Add ten lessons, the ports of the DesignOptPy tool demos, each with an analytic or structural self-check that
  returns an error (nonzero exit) when it fails, so the behavior group of the qualification checks them:
  `convex_hull_membership` (facet-normal and linear-programming hull membership, and the rank error of a segment),
  `ellipse_classification` (Latin-hypercube samples inside a rotated ellipse and ellipsoid against the area and
  volume ratios), `bounding_box_samples` (strict and relaxed boxes, face-support rows, and boundary samples; the two
  sample counts must sum to at least 3, because the Mahalanobis boundary distance needs a nonsingular covariance),
  `sampling_methods` (random, Latin-hypercube, hit-and-run, and full-factorial rows on three regions),
  `runge_kutta_oscillator` (Runge-Kutta trajectories of a mass-spring oscillator against the analytic solution, with
  the Forward Euler energy ratio `prod(1 + (omega h)^2)`; `omega = sqrt(k) / sqrt(m)` and the scaled energy
  `x^2 + (v / omega)^2` keep the ratio valid for any common scale of mass and stiffness; a ratio above the float64
  range makes the comparison unavailable and fails the run), `signal_filtering` (Spencer
  smoothing, low-pass and derivative filters, chunked continuation, and the clamp and error time-constant policies),
  `coefficient_extraction` (affine and quadratic coefficient recovery from probes, written to `coefficients.json`),
  `application_truss_cases` (five planar and spatial trusses with a hand-statics check of the two-bar case and three
  figure panels per case), `color_gallery` (the color roles, the IBM, Okabe-Ito, and Tol palettes, and the signed and
  magnitude colormaps), and `performance_score_contour` (deficits, labels, and scores of a two-measure grid). Each
  lesson option has the hyphenated name of the DesignOptPy keyword; random lessons take `--seed N`, whose native draws
  differ from the NumPy draws. Result signal: none; no existing lesson or library function changes.
- Add `tests/tool_demo_reference_vectors.rs`, which recomputes the oscillator (`G177`, absolute `1e-12`), noise-free
  filter (`G178`, absolute `1e-10`), truss (`G184`, relative to the largest value `1e-9`), and score-grid (`G195`,
  labels exact, absolute `1e-12`) results with the library calls of the lessons and compares them with DesignOptPy
  reference vectors.
- Move `serde_json` (with `float_roundtrip`) from the dev-dependencies to the dependencies: `coefficient_extraction`
  writes `coefficients.json` with it, and the reference-vector tests keep reading their files with the same entry.
  `Cargo.lock` does not change.
- The ellipsoid lesson now exists, so the list of examples left out as low relevance no longer names it.

### Lessons inside the solution space searches

- Add the binary `trimming_proposals`, the port of the DesignOptPy lesson of the same name. It builds the five fixed rows
  (target row 0, preferred keep rows 1 to 4) and 100 Latin hypercube padding rows of `[0, 1]^d` (`ChaCha8Rng` seed 4)
  and calls `planar_trimming_candidates` (normalized, slack 0.5) and `corner_removal_candidates` in two coordinates
  (slack 1) and three coordinates (slack 0.5). It prints the DesignOptPy lines (settings, then each normal or corner
  direction, anchor, and removal counts) and saves `planar_proposals.svg`, `corner_proposals_2d.svg`, and
  `corner_proposals_3d.svg`, one panel per proposal, with the cut boundary and inside direction or the removed corner;
  `--no-cut-geometry` leaves the cut geometry out. Self-checks: 5, 4, and 8 proposals; each removal mask equals the
  membership of its cut; with slack 1 every corner anchor lies on the target, which stays retained. The test
  `trimming_lesson_proposals.rs` of `designopt-regions` compares the proposals of the fixed rows, with the unit domain
  as the sample bounds, with the DesignOptPy values (`G018-trimming-proposals.json`). The planar and slack-1 corner
  anchors of the lesson equal the DesignOptPy anchors; the padding rows cap some slack-0.5 corner anchors, so those can
  differ. Result signal: none; no library function changes.
- Add the binary `growth_and_measure_alternatives`. It runs box SSO four times from one generator state (seed 1) on the
  ellipse `x1^2 + 4 x2^2 <= 1`: `GrowthAdaptation::Volume`, `VolumeConservative`, and `Linear`, and the measure
  `box_measure_minimum_length` through `BoxSsoCallbacks::measure`. It prints the progress of each run, a table of the
  returned boxes with an exact corner check of the ellipse, the exploration growth rates, and the analytic references,
  and saves `growth_and_measure_alternatives.svg`. Self-checks: equal first batches in every run; area and minimum
  width equal the product and the minimum of the box lengths. The lesson keeps the run-logger threshold `Warn`.
- Add the binary `candidate_region_growth_and_update` with the lessons `fit_and_grow`, `fit_and_update`, and
  `trim_grow_trim`: planar trimming (`TrimmingPasses::Single`) and convex hulls fitted to annulus samples, grown, and
  updated with a narrower batch; and two corner-removal components trimmed, grown, and trimmed again (acceptance radius
  4, not the reference 5, which almost never trims). It prints the counts, shapes, and measures of every stage and saves
  `fit_and_grow.svg`, `fit_and_update.svg`, and `trim_grow_trim.svg`. `--samples N` sets the annulus batch size
  (default 1000, at least 4); a convex hull needs three noncollinear acceptable samples, so a small value can stop the
  run with an error after its folder opens. Self-checks: growth keeps every fitted sample; the hull keeps every
  acceptable sample; the planar update stays inside the fitted region and its residual counts agree with membership;
  each corner component stays inside its grown region.
- Add the binary `product_sampling_comparison`. It samples a product of three analytic component regions (a disk and two
  intervals, built with `analytical_region` and local score providers) with `sample_individual_feasible` and then
  `sample_all_feasible` from one generator (seed 4), and prints the measured proposals, membership tests, and batches
  beside their expectations, and the joint acceptance probability. It saves `product_sampling_comparison.svg`.
  Self-checks: complete samples whose rows lie inside every component region; joint tests equal three times the joint
  proposals.
- `trimming_proposals`, `candidate_region_growth_and_update`, and `product_sampling_comparison` set the run-logger
  threshold `Info`, because their DesignOptPy counterparts call `logging.basicConfig(level=logging.INFO)`; the README
  lists them.
- `serde_json` moves from the development dependencies to the dependencies of this crate (same version and features),
  for the data-only region descriptors and the kebab-case termination names of the lessons. No crate enters
  `Cargo.lock`.

### Surrogate lessons

Seven new binaries port the surrogate lessons of the DesignOptPy `simple_examples`. Each one prints the same quantities
in the same order as its DesignOptPy counterpart and sets the run-logger threshold `Info` as the counterpart does. Six of
them end with analytic checks (a failed check returns a `Numerical` error); the SVM lesson has no analytic reference and
only rejects a one-class sample. The lessons with random data use the seed of their DesignOptPy counterpart in a
`ChaCha8Rng`; native seeds do not reproduce NumPy samples, so the printed values differ.
Result signal: none; no existing binary or library function changes.

- Add `surrogate_workbook_layouts`: read the bundled one-sheet workbook (header row, measure columns 3 and 4), the
  bundled two-sheet workbook (no header), and the one-sheet workbook again with `has_header` false, with
  `designopt_io::model_data::read_workbook_model_data`. It prints the names, the matrices (NaN as `NaN`), and the five
  row diagnostics of each read. Checks: equal matrices of the two layouts; the header read as data is the invalid row 0,
  and the complete rows are 1 to 5.
- Add `surrogate_linear_model`: fit an affine `LinearSurrogate` to ten nearly collinear designs and print the
  coefficients, the data, the predictions, the residuals with their RMSE, the slope sums, and the shifted intercepts.
  Check: each slope sum within 0.3 of 10.
- Add `surrogate_formula_versus_network`: fit the default `NonlinearSurrogate` (quadratic, no cross term) and a
  cascade-forward `NeuralNetworkSurrogate` (8 hidden neurons, seed 5) to `x1^2 + 0.5 x2 + x1 x2` and print both test
  RMSE values next to the bound `1/12`, the formula parameters and fallback, and the network fit status (`fit converged`,
  `fit stopped at a limit: TERMINATION`, or `fit status unavailable`). A linear recovery prints that its parameters are
  not reported. Checks: formula test RMSE at least 0.05; network test RMSE below it.
- Add `surrogate_weighted_cross_validation`: cross-validate ordinary and inverse-variance-weighted line fits on the
  fixed fold labels `(i mod 5) + 1` with the same diagnostic weights, print the fold table, the out-of-fold weighted RMSE,
  the coefficient errors, and a repetition study of 100 new data sets (values in the general format with three
  significant digits; a fold without metrics prints `unavailable`). Checks: five fold metrics per run, equal fold
  indices, and a smaller mean coefficient error of the weighted fit.
- Add `surrogate_cross_validation_plots`: cross-validate an affine model of 100 Latin hypercube designs with uniform
  noise, print the fold table (with the held-out row count of each fold), the out-of-fold metrics, the coefficient
  table, and the largest slope error, and save `data_scatter.svg` (`scatter_matrix_svg`, one triangle),
  `cross_validation_predictions.svg` (`cross_validation_svg` with `CrossValidationPanels::PerFold`), and
  `model_sections.svg` (`surrogate_sections_svg`). Check: every slope within 1.0 of its true value. The lesson accepts
  `--no-show`.
- Add `surrogate_line_search_samplers`: call `sample_limit_line_search` and `sample_exploration_line_search` with 200 rays
  on an exact quadratic surrogate of `x1^2 + x2`, then run `train_learning_workflow` with `ScheduledTopDownStrategy` and
  the limit line-search sampler as its `limit_selector` (12 initial evaluations, 3 rounds, `MetricsOnly` snapshots). It
  prints both proposals with their predicted and true responses, the exploration membership and fallback (`unavailable`
  for an absent flag), one line per round, and the evaluation count. Checks: predicted equals true within `1e-8` at
  both proposals, one limit proposal, and 12 to 16 evaluated designs.
- Add `surrogate_svm_classifier_views` with the options `--samples N` (at least 20, default 150), `--seed S` (default 7),
  and `--help`: fit `train_svm_classifier` (`c` 1, `gamma` 1, no search) to a circle and a sphere, print the counts,
  support vectors, and training accuracy of each case, and save `svm_classifier_2d.svg` (the decision region and the
  training data as two panels under one title, `svg_grid_with_title`) and `svm_classifier_3d.svg` (the decision
  surface with the training scene and both legends). A sample with one class is an input error before the run folder
  exists. The two figure grids classify 40401 and 68921 designs, so a saved run takes about 15 times as long as
  `tutorial_02_box_solution_space` in the debug build.
- Add the bundled workbooks `data/model_data_one_sheet.xlsx` and `data/model_data_two_sheets.xlsx`, byte-for-byte copies
  of the DesignOptPy lesson workbooks, with a section in `data/README.md` (now titled "Packaged data", with one section
  per data set). The crate now depends on `designopt-io` directly (already in the graph
  through `designopt-sso`; the lock file gains one line).
  The test `packaged_workbooks_hold_the_documented_model_data` compares the three reads with the DesignOptPy reference
  vector `G155-model-data-workbook-layouts.json` (exact; NaN where the vector holds the nonfinite tag).

### Product-family lessons and the surrogate-mapping lesson (P34)

- Add seven lessons, the ports of the DesignOptPy lessons with the same stems. Each one checks its exact reference,
  returns an error that names a failed check, sets the log threshold `Info` as its DesignOptPy counterpart does, and
  reads its options (`--help` lists them) before the run folder exists. The lessons read the command line with
  `std::env::args_os`, so an `--output` directory that is not valid Unicode works, and a non-Unicode option or value
  is an input error. The seven lessons:
  - `product_family_clique_policies` compares the four clique policies on five site families with a known minimum
    group count (`--evaluation-budget N` or `none`, default 10000). A saved run writes `clique-policy-evidence.csv`
    with the header and value rules of DesignOptPy (lowercase Booleans, six-decimal seconds, `\n` line ends).
  - `product_family_component_sharing` shares one component design among up to five circular solution spaces and
    draws `component_sharing.svg` (`--number-variants` 1 to 5, `--evaluation-budget`, `--solver-iterations`).
  - `product_family_shared_intervals` groups six intervals, decides all 63 subsets, and draws `shared_intervals.svg`
    (`--maximum-plot-patterns`).
  - `product_family_box_optimization` optimizes two components of up to six boxes against the analytic lower-corner
    minimum and draws `box_family_designs.svg` (`--number-variants` 1 to 6, `--evaluation-budget`,
    `--solver-iterations`).
  - `product_family_restricted_assignments` checks the pruned assignment enumeration against an exhaustive filter
    (`--maximum-variants` 2 to 6, `--trials`, `--seed`; native seeds do not reproduce the NumPy draws).
  - `product_family_commonality_frontier` shows the cardinality expansion and the superset pruning of the commonality
    frontier on exact intervals.
  - `surrogate_mapping_equivalence` shows that a fitted linear surrogate installed as a `SurrogateMapping` returns the
    direct predictions exactly, and draws `mapping_parity.svg` (`--sample-count`, `--noise-scale A,B`, `--seed`).
- Add the module `product_family_demos` with the shared constructions: `clique_policy_cases`, `site_regions`,
  `exact_minimum_groups` (both reject a malformed `allowed` matrix with `"every product must accept at least one site"`),
  `CliquePolicyRecord`, `clique_policy_grouping`, `compare_clique_policies`, `clique_policy_csv`, `circle_regions`,
  `sharing_cost`, `box_family_cost`, `analytic_minimum_cost`, `MidpointOptimizer`, `interval_regions`,
  `interval_commonality_frontier`, the constants of the constructed families, the printed result names of the family
  statuses, and small formatting and figure helpers. The geometry figures use `overlay_svg` with one screen scale and
  grow their height with the legend, so large valid inputs still draw. Tests compare the lessons with the DesignOptPy
  reference vectors `G066-clique-policy-cases.json`, `G067-circle-bounds.json`, and `G069-commonality-frontier.json`
  and check the shared CSV text. Result signal: none; no existing lesson changes.

### Tutorials and results file

- Add the module `run_results` and `RunOutput::write_results(settings, results)`, the structured results file
  `Results.json` of a saved run. The file is strict JSON with the envelope keys `schema` (`RUN_RESULTS_SCHEMA`,
  `"designopt.run-results/1"`), `run_name`, `implementation` (`"DesignOptRs"`), `elapsed_seconds` (seconds since
  `RunOptions::start`), `settings`, and `results`, the format of DesignOptPy `designoptpy.core.io.write_run_results`.
  A missing value is the tag `{"state": "unavailable"}`, and a NaN or an infinity is
  `{"state": "nonfinite", "value": "nan" | "positive_infinity" | "negative_infinity"}`. The helpers `number`,
  `optional_number`, `optional_count`, `unavailable`, `numbers`, and `matrix` build these values, and
  `run_results_document` builds the envelope and returns an input error for an empty run name, a negative or
  nonfinite time, a `null` anywhere (the `serde_json` form of a nonfinite `f64`), and a key `state` outside the two
  tags. `write_results` checks the document first, also under `--no-save`, where it writes nothing; with a run folder
  it writes `.Results.json.tmp`, renames it to `Results.json` (an atomic replacement), removes the temporary file on
  failure, and prints `Results: PATH`. The test `run_results_encoding_matches_the_reference_vector` compares the
  document with the DesignOptPy file (`G218-run-results-encoding.json`, exact value equality except
  `implementation`). `serde_json` (with `float_roundtrip`) moves from the development dependencies to the
  dependencies. Result signal: none; no existing lesson output changes.
- Add the module `lesson_records`, the shared helpers of the tutorial lessons with the names and keys of the
  DesignOptPy `_lesson_records.py`. `ReferenceComparison` and `reference_comparison` hold one row of a reference
  comparison (volume, analytic reference, ratio, sampled purity, requested validation count, optional useful
  fraction); a missing volume, reference, or label set gives `None`, never zero, and a negative or nonfinite volume,
  a nonpositive reference, more labels than the count, or a `useful` slice of another length is an input error.
  `say_reference_comparisons(out, rows)` prints the table with the DesignOptPy text (`format_general(value, 4)` for
  volume and reference); it returns an input error for empty rows or mixed validation counts. When a row has a
  reference, it prints two ratio lines: a ratio above 1 proves bad designs only for an exact volume, because a Monte
  Carlo volume estimate can exceed the reference by sampling error alone. `bounds_record`, `box_search_record`,
  `component_search_record`, `comparison_record`, and `statistics_record` build the records of `Results.json`; the
  two search records take their history from `postprocess_box` and `postprocess_components` and return an input error
  without retained history, and every missing or nonfinite measure is unavailable. Result signal: none.
- `tutorial_02_box_solution_space` adds Part 2, the box search in the sphere of radius 5, after the unchanged disk
  search (DesignOptPy tutorial 02). The sphere search starts at `[3, 0, 0]` in `[-6, 6]^3` with 100 samples and 20 + 20
  fixed iterations from a `ChaCha8Rng` of the seed 12 and prints `Sphere search: REASON, N iterations, M evaluated
  designs` and the analytic cube (half-width `5/sqrt(3)`, volume 192.4501). Both boxes are validated with 10000 new
  designs from their own generators (the disk validation count rises from 4000 to 10000; seeds 912 and 913), and
  `lesson_records::say_reference_comparisons` prints one table with both rows. A saved run also writes
  `sphere_box.svg` (sphere of good designs, returned box, dashed largest cube, initial design), `sphere_metrics/*.svg`
  (`sso_metric_views` with the reference measure 192.45 of the "largest all-good box"), `sphere_projection.svg` (three
  `projection_svg` panels whose hidden coordinate is drawn inside the box, continuing the search generator), and
  `Results.json` with the keys of the DesignOptPy lesson. A saved run retains the history of both searches; the
  per-iteration lines of the disk search print only with `--diagnostics`. Add `lesson_records::box_reason_text` and
  `component_reason_text`, which return the hyphenated text of a termination reason, as DesignOptPy prints it.
  Result signal: the disk validation now uses 10000 designs, so its printed purity changes; the disk box does not.
- **Breaking (lesson):** `tutorial_05_compensation` now teaches the sphere comparison of DesignOptPy tutorial 05
  instead of the one-variable band `(a+b-1)^2 <= 0.01`. The compensation evaluator (A-space `[x1, x2]`, B-space
  `x3`, full-design bounds `[-6, 6]^3`, initial design `[3, 0, 0]`) evaluates `[0, 0]`, `[3, 3]`, and `[4.5, 4.5]`
  and prints the selected `x3`, the deficit, and whether a witness was found; the binary returns an error unless
  `[0, 0]` has a witness with the deficit -1 (within 1e-12). A full-design box search and a compensation box search
  (100 samples, 20 + 20 fixed iterations, seed 7) follow, and `say_reference_comparisons` compares them with the
  largest cube (192.45) and the largest A-space square (exact area 50), validated with 10000 designs (seed 912;
  the A-space box with the exact witness `x3 = 0`). A saved run draws `a_space_boxes.svg` with `overlay_svg` at the
  size of the DesignOptPy figure (720 x 700 pixels, so the two-column legend fits) and writes `Results.json`. The
  constants `MAXIMUM_OPTIMIZATIONS`, `MAXIMUM_CLOSEST`, and `WITNESS_MAXIMUM_ITERATIONS` (all `None`) set the
  witness limits. New options `--fast-first-run` (5 iterations per phase) and `--help`; the lesson now declares
  figures, so it accepts `--no-show`, and `--diagnostics` prints the witness-search work of the demonstration rows.
  Its log threshold is `Info`, as its DesignOptPy script. `binary_arguments` passes `--fast-first-run` to the
  qualification run.
- `tutorial_08_requirement_spaces` keeps its label table and adds the box search of DesignOptPy tutorial 08 under
  each rule Omega0 to Omega3: performance requires the distance from `[-1, -1, -1]` at most 2 (deficit
  `(d - 2)/2`), physical feasibility the distance from `[1, 1, 1]` at most 3 (deficit `(d - 3)/3`). Every rule
  searches from `[0, 0, 0]` in `[-4, 4]^3` with 300 samples, 20 + 20 fixed iterations, end-only leanness, and the
  seed 6 (common random numbers). One validation generator (seed 912) draws 10000 designs per box in rule order;
  `label_evaluation` gives the acceptance and usefulness labels, and the table shows the sampled purity without a
  reference, followed by the useful fraction of each box. A saved run writes the convergence views of each search
  in `metrics/<rule>/`, `requirement_space_boxes.svg` (four 3-D panels with both balls, the box, and the initial
  design), and `Results.json`. New options `--fast-first-run` (100 samples, 5 iterations per phase), `--help`,
  `--diagnostics` (the iteration lines of each search), and `--no-show`; the log threshold is `Info`, as its
  DesignOptPy script. `binary_arguments` passes `--fast-first-run` to the qualification run.
- **Breaking (lesson):** `tutorial_09_component_solution_space` now teaches the coupled components `{[x1, x3], x2}`
  in the sphere of radius 5 (DesignOptPy tutorial 09) instead of two one-variable components. The search uses a
  planar region (slack 0.5, stated explicitly) for `[x1, x3]` and a corner-removal interval for `x2`, 300 samples and
  20 + 20 fixed iterations, and the seed 19. It prints `Component search: REASON, N iterations`, both component
  measures beside the analytic disk area 52.3599 and interval length 5.7735 (with `exact` and the standard error of
  each), the comparison of the product with the analytic disk-times-interval product 302.2999 (10000 validation
  designs, seed 919), and the analytic product. A saved run writes `components.svg` (each region from
  `region_slice` and its definition samples with the analytic disk or interval ends, drawn with `overlay_svg`),
  `metrics/*.svg` (`sso_metric_views` with the reference "largest disk-and-interval product"),
  `evolution/Component0/Iterations.svg` (up to six evenly spaced iterations of the first component, on a grid of
  101 x 101 nodes per region), and `Results.json`. The default search takes minutes in the debug build; the new
  option `--fast-first-run` uses 100 samples and 5 + 5 iterations, and `binary_arguments` passes it to the
  qualification run. `--help` lists the options; the per-iteration lines print only with `--diagnostics`.
- Add `tutorial_10_independent_replicates`, the port of DesignOptPy tutorial 10. It repeats the paired box batch
  `larger` (200 samples) and `smaller` (100 samples, reference `larger`) in the sphere of radius 5 (growth rate 0.2
  without adaptive growth, consolidation purity 1, no leanness, 20 + 20 iterations, evaluation cap `2 * 20 * 200`)
  over 10 replicates; replicate `i` (zero-based) starts both cases from `ChaCha8Rng::seed_from_u64(4 + i)` through
  `iter_batch_box`. It prints one timed line per replicate with the last sampled volume before trimming of each
  case (unavailable without iterations), the summary table of `descriptive_statistics` (mean, sample standard
  deviation, standard error, available count; `-` for an unavailable value), and the paired difference
  `smaller - larger` of `paired_difference_statistics`. It writes `Results.json` with the cases, the seeds, the
  outcomes, the statistics, and the search record of every run; under `--no-save` the document is built and checked
  and nothing is written. Options `--fast-first-run` (3 replicates), `--help`, `--no-save`, and `--output`; the log
  threshold stays `Warn`. `binary_arguments` passes `--fast-first-run` to the qualification run.
- The tutorial guide now says that the native lessons teach the same lessons as the DesignOptPy tutorials with
  native interfaces, and that their numbers differ because native seeds do not reproduce NumPy random streams. It
  lists the `--fast-first-run` option of tutorials 05, 08, 09, and 10, and tutorials 05 and 08 among the lessons with
  the `Info` log threshold.
- The relative run-time table of the README was measured again on 2026-11-26 with the method it states. The reference
  `tutorial_02_box_solution_space` now also runs the sphere part (about 3.0 s in the debug build and 0.11 s in the
  release build), so every multiple changed. The table adds the default and fast first runs of tutorials 05, 08, 09,
  and 10; the default tutorial 09 search is about 120 times the reference in the debug build.

### Tutorials 03, 04, 06, and 07 (P36) (breaking)

The four lessons now teach the lessons of the DesignOptPy tutorials of the same numbers. The binaries keep their
names, so the tutorial order stays, but their options and their output change. Each sets the run-logger threshold
`Info`, because its DesignOptPy counterpart calls `logging.basicConfig(level=logging.INFO)`, so the library progress
records appear live and in `Console Output.txt`. Native seeds do not reproduce the NumPy draws of DesignOptPy.

- `tutorial_03_surrogate_model` learns a surrogate of the distance of three variables in two top-down active-learning
  stages (point-prediction regional pool, split-limit cadence 3) and validates the labels of the hollow sphere
  `2 <= d <= 5`: stage 1 from 10 random designs, then a boundary-band refit with `select_boundary_band` (at least 20
  designs) and stage 2 from the refitted model. It prints the refit selection and the error, false-positive, and
  false-negative rates of both models on the same validation designs (`nan` for a rate of an empty class), and saves
  `training_data.svg` and `incorrect_predictions.svg`. New options: `--seed`, `--surrogate-model
  quadratic|feedforward-network`, `--iterations`, `--candidate-count`, `--boundary-band X|none`,
  `--validation-sample-count`, and `--fast-first-run` (10 iterations and 10000 validation designs). The binary fails
  when its evaluated rows disagree with the stage counts or the refit selects another count than the band rule.
  Before, it fit a polynomial and a Gaussian process to a cubic spring law; that lesson is now `surrogate_regression`.
- `tutorial_04_multi_fidelity` trains a surrogate of the distance (active learning or a Latin hypercube; a polynomial
  of a chosen degree or a cascade-forward network), calibrates its score threshold with `find_uncertainty_score_with`,
  and runs box SSO from `[3, 0, 0]` from one generator state with the true model, the surrogate only, and
  multi-fidelity replacement (`MultiFidelityEvaluator` with `CalibrationEvidence::ObservedErrors`, or
  `NoErrorsConservative` without an observed error, which sends every query to the true model). It prints the
  true-model costs of each method and compares each box with the largest cube in the ball (volume `(10/sqrt(3))^3`) on
  new validation designs, with the 95 percent Wilson interval of the sampled purity, and saves `boxes.svg` and
  `projections.svg`. The binary fails when a counted cost disagrees with the work that its method reports. A search
  schedule `2 * iterations * number-samples` above the largest `usize` count is an input error before the run
  starts. Before, it corrected six fixed one-variable rows with a fixed score band, and it drew no figure.
- `tutorial_06_point_optimization` minimizes the distance under the shell limits (`optimize_quantities_of_interest`)
  and the performance score (`optimize_performance_score`) from `[3, 1, 1]` with one solver of
  `PointSolver::from_name` (`--solver`, default `sqp`; `--seed` seeds the population, sampling, and Bayesian solvers),
  checks both candidates without a tolerance, and saves `candidates.svg`. New options: `--evaluation-budget`,
  `--performance-weight`, and `--physical-feasibility-weight`. The distance check keeps the sum-of-squares distance and
  takes the scaled `hypot` distance only when the sum overflows, so a design on a limit keeps its flag; two tests of the
  binary protect this. With the default `sqp` and no budget, the binary fails when a distance lies more than `1e-4`
  from its reference (2 and 3.5).
- `tutorial_07_batch_analysis` reads a case table (`--cases`, any format of `read_batch_cases`; default the packaged
  workbook below) and runs every case as one box or component SSO batch (`--solution-space-type box|component`; the
  component groups `[x1, x3]` and `x2`) from one generator state, with the fixed option `adaptive_growth: false` and
  the optional caps `--maximum-iterations` and `--sample-count`. It prints the case-limit warnings and one line per case
  with its executed settings, final measure, last sample purity, evaluations, and termination reason, and saves the
  comparison, sensitivity, and (unless `--no-case-figures`) case figures below `batch_metrics`. A saved run copies the
  case table to `Files/<table file name>`. `--fast-first-run` starts from the caps 3 iterations and 50 samples. The
  binary fails when a case evaluates more designs than the evaluation cap of both caps; an evaluation cap
  `2 * sample-count * maximum-iterations` above the largest `usize` count is an input error before the run starts,
  so it creates no run folder. Before, it compared the sample means of 50 and 200 uniform draws.
- Move the replaced lessons: the polynomial and Gaussian-process regression of the former tutorial 03 is now the binary
  `surrogate_regression`, and the steepest-descent lesson of the former tutorial 06 is now the binary
  `steepest_descent`. Their content, figures, and printed lines stay the same, and they keep the log threshold `Warn`.
- Add `data/batch_tutorial_sphere.xlsx`, a byte-identical copy of the DesignOptPy tutorial workbook: six box SSO cases
  S001 to S006 that change one option of S001 each. The test `batch_tutorial_workbook.rs` reads it with the native
  batch reader.
- The qualification behavior group runs tutorials 03, 04, and 07 with `--fast-first-run` (`binary_arguments`).
- A saved run of tutorials 03, 04, 06, and 07 also writes `Results.json`. Tutorial 04 retains the history of its three
  box searches, and tutorial 07 keeps the optimization result of each case, in a saved run, because the search records
  of the file read them; the searches do not change. Tutorial 07 checks its evaluation cap after it writes the file
  (and the `Elapsed time` line), so a saved run whose cap check fails keeps the file; the error still ends the run.

### Crash and data-to-model lessons

- `application_crash` is now the port of the DesignOptPy lesson `crash_box_solution_space.py`. New options, with the
  DesignOptPy defaults: `--system-parameters m,d1,d2,v0` (`2000,0.3,0.3,15.6`), `--design-space-lower F1,F2` and
  `--design-space-upper F1,F2` (`1e5,1e5` and `1e6,1e6`), `--initial-design F1,F2` (`4.05e5,4.05e5`),
  `--maximum-acceleration A` (313.92), `--iterations-per-phase N` (20), `--samples-per-iteration N` (100),
  `--growth-rate R` (0.2), `--validation-samples N` (2000), `--seed S` (5), and `--help`. Every input is checked
  before the run folder exists: invalid system parameters, an acceleration limit that leaves no good design, force
  bounds outside `0 <= lower < upper`, a start outside the design space, a zero count, or a negative growth rate is an
  input error. The lesson prints the analytic largest good box, the start with its responses and label, the box with
  its area ratio and exact good share, the termination reason (shared kebab-case spelling) with the iterations and
  evaluated designs, the independent purity with its 95 percent Wilson interval (`estimate_solution_space_purity`,
  separate generator seeded with `S + 1`; before: a label count of 2000 draws), and the elapsed time. It sets the
  run-logger threshold `Info`, because the DesignOptPy lesson calls `logging.basicConfig(level=logging.INFO)`, so the
  INFO record of each SSO iteration appears live. A saved run writes `solution_box.svg` (the border of good designs,
  the box, the largest analytic good box, and the start, drawn with `overlay_svg` on one screen scale) and the SSO
  convergence views `metrics/<View>.svg` (`sso_metric_views` with the largest analytic good box as reference
  measure). The binary returns an error when an analytic check fails: the box lies outside the design space, the
  exact share is unavailable for a box with area (or available without area) or outside `[0, 1]`, or a box more than
  `1e-6` above the largest good box has an exact share of one.
- **Breaking:** `application_crash` no longer accepts `--diagnostics` and no longer prints the mapping-diagnostics
  line; the SSO INFO records replace the per-iteration evidence. It no longer writes `crash_validation.svg`; the exact
  analytic picture of `solution_box.svg` replaces the sampled validation scatter.
- Result signal: every printed number of a default `application_crash` run changes. The defaults are now the
  DesignOptPy defaults: acceleration limit 313.92 m/s^2 (was 320), 20 exploration and 20 consolidation iterations of
  100 samples with the fixed growth rate 0.2 and adaptive growth off (was 25 iterations of 150 samples with adaptive
  growth), seed 5 (was 22), and limit-based normalization `[1, A, 1]` (was the explicit `[243360, 320, 1e6]`). The
  default run now gives 101.5 percent of the largest good box and an exact good share of 99.91 percent (was 102.7 and
  99.90 percent). Native seeds do not reproduce the DesignOptPy numbers.
- The test `good_area_fraction_matches_the_reference_vectors` compares `car_crash_good_geometry` and
  `good_area_fraction` with the DesignOptPy values of `G232-good-area-fraction.json` (polygon and largest box
  `1e-12` relative, share `1e-12` absolute).
- `application_xray_stored_data` gains `--workbook FILE` (default: the packaged `data/XRayInputCarCrash.xlsx`; an
  `.xlsx` or `.ods` X-Ray workbook), `--monitor N` (one-based; replaces the workbook monitor through
  `crash_xray::apply_monitor_override` and prints the display line of `application_crash_workbook`), `--gui` (needs the
  `gui` feature and cannot be combined with `--no-show`; after the run the native window opens on the stored rows with
  an empty evaluator registry, because a stored session evaluates no model), and `--help`. It prints the workbook path.
  `--rows` and `--seed` errors now name their option. Result signal: none for the default run.
- Add `crash_xray::check_crash_declarations(config)`: an input error with the DesignOptPy message when a workbook does
  not declare five design variables, one parameter, and three performance quantities of interest.
  `application_crash_workbook` and `application_xray_stored_data` call it before the run folder, so a workbook for
  another model fails before any file is written instead of inside the run.
- **Breaking:** `data_to_model_to_solution_space` is rewritten as the port of the reviewed DesignOptPy lesson of the same
  name. It reads the packaged workbooks `data/NoisyLinearData.xlsx` (100 rows of `x1, x2, x3 -> y1, y2`) and
  `data/XRayInputNoisyLinearData.xlsx` (design space, requirements `260 <= y1 <= 275` and `550 <= y2 <= 600`, pairs,
  display settings) instead of synthetic data; the synthetic system, its Box-Muller noise, and the fixed limits are
  removed. New options: `--data-file FILE`, `--quantity-columns I,J` (default `3,4`), `--xray-file FILE` (`.xlsx` or
  `.ods` workbooks), `--no-intercept`, `--cross-validation-folds K` (default 5), `--use-xray`, `--gui` (with
  `--use-xray` and the `gui` feature), `--iterations-per-phase N` (default 20), `--samples-per-iteration N` (default
  100), `--seed-max-evaluations N` (default: no cap), `--validation-samples N` (default 5000), `--seed S` (default 4),
  and `--help`. Before the run folder, the lesson checks the options, reads both workbooks, requires that the X-Ray
  workbook declares the data columns in data order, requires different workbook file names (both are copied into the
  run folder), and requires at most as many folds as complete data rows. The fit uses only the complete rows
  (`WorkbookModelData::complete_rows`), and the box branch constrains only the active quantities. It prints the data,
  the excluded rows (when any), the problem, the held-out R-squared and RMSE, the record check, then the X-Ray line and
  export folder or the seed, the box, and the reference check, the record paths, and the elapsed time (figures
  included). It sets the run-logger threshold `Info`, because the DesignOptPy lesson calls
  `logging.basicConfig(level=logging.INFO)`, so the cross-validation and SSO records appear live. A saved run copies both
  workbooks into the run folder root and writes `model_record.json`, `problem_record.json`, `data_scatter.svg`,
  `cross_validation_predictions.svg` (one panel per measure and fold), `model_sections.svg`, and in the box branch
  `solution_box_projections.svg` (the workbook pairs around the box, sampled with the model, with the workbook
  violation colors and texts and the valid label "good design"); the X-Ray branch exports the bundle into
  `xray_data_to_model` instead. The binary returns an error when the model record does not reproduce the model
  predictions within `1e-9 * max(1, |prediction|)` or the box leaves the design space.
- Result signal: every printed number of a default `data_to_model_to_solution_space` run changes. The seed is now the
  result of `designopt_point::workflow::optimize_performance_score` (native sequential quadratic programming) from the
  design-space midpoint, instead of the best of 2000 uniform designs by worst deficit; the box search uses 20 + 20
  iterations of 100 samples (was 8 iterations of 200); the purity check uses the reference relation of the packaged data
  with a separate generator seeded with `S + 1`, and it is skipped for other data. Native seeds and the native solver do
  not reproduce the DesignOptPy seed and box.
- Add the module `data_to_model`: `reference_relation`, `LinearModelRecord` (`from_linear_surrogate`, `predict`,
  `to_json`, `from_json`), `XRayProblemRecord` (`from_config`, `to_json`, `from_json`), and the constants
  `SURROGATE_EVALUATOR_ID` (`examples.noisy_linear_surrogate`), `SURROGATE_EVALUATOR_VERSION`, `MODEL_RECORD_FILE`, and
  `PROBLEM_RECORD_FILE`. The records write and read the JSON layouts of DesignOptPy (floats for real values, integers
  for counts and indices, the nonfinite tag for infinities and NaN); the readers reject a missing or an unknown key,
  wrong shapes, nonfinite coefficients or training values, a broken row partition, an entry that its X-Ray type rejects,
  pairs outside the variables, and a design space or limits that contradict the entries, each with an input error that
  names the key. Tests compare the packaged data and its fit (`G236-noisy-linear-data.json`), the model record
  (`G238-linear-model-record.json`), and the problem record of the packaged workbook (`G238-problem-record.json`) with
  the DesignOptPy values, and check four rejections.
- Package `data/NoisyLinearData.xlsx` and `data/XRayInputNoisyLinearData.xlsx`, byte-identical copies of the DesignOptPy
  workbooks, with a section in `data/README.md`. Add the dependency `designopt-io` (already in
  the build through `designopt-sso`; one `Cargo.lock` line).
- `serde_json` (with `float_roundtrip`) moves from `[dev-dependencies]` to `[dependencies]`: the lessons write the
  shared termination spelling and the data-to-model record files. It adds no crate to the build.
- `application_crash`, `application_crash_workbook`, `application_xray_stored_data`, and `data_to_model_to_solution_space`
  write `Results.json` into their run folder as their last result file, with the options after defaults and the
  numerical outcomes, and print `Results: <path>`.

### Movable-node truss studies (breaking)

- Add the module `truss_movable_nodes`, the port of the DesignOptPy movable-node examples. Shared helpers:
  `movable_node_mapping` (the truss model of a catalogue entry of `movable_node_truss_study` as a mapping:
  displacement, mass, bar stresses, and one structural-rejection column), `movable_node_layout` (one component per
  movable node; incomplete movable rows are input errors), `movable_node_requirement_limits` (lower `[0, 0, -inf, ...]`,
  upper `d0` and/or `m0` of the initial truss), `movable_node_displacements` (`None` when the truss analysis rejects the
  geometry), and `movable_node_view_angles` (the static 3D view from the catalogue camera position). The limits match
  `G248-movable-node-requirement-limits.json`, the combined score `G249-movable-node-combined-score.json`, and the view
  angles and the rotation schedule `G250-movable-node-view-angles.json`.
- Add the optimization lesson `run_movable_node_optimization` and `run_movable_node_optimization_with_progress`
  (`MovableNodeOptimizationOptions`: `topology`, `solver` `sqp` or `genetic-algorithm`, `max_iterations`,
  `max_evaluations`, `seed`; `fast_first_run` stops each problem after 5 iterations) and the binary
  `application_truss_movable_node_optimization`. It minimizes the displacement and the mass from the initial truss and
  the combined margin score from the displacement design, prints each problem when it ends, checks that the reported
  objectives equal the model responses, and saves the truss figures and `Summary.csv`. It runs at the run-logger
  threshold `Info`.
- Add the solution-space study `run_movable_node_study` and `run_movable_node_study_with_progress`
  (`MovableNodeStudyOptions` with the DesignOptPy option names; `fast_first_run` uses `4-coordinate-planar` with 10
  iterations per phase), `study_summary_lines`, `study_summary_table`, `movable_node_study_figures` (metric and
  comparison views), `draw_study_trusses` (sampled trusses from the planar regions, else the corner regions, else the
  box), and the binary `application_truss_movable_node_solution_spaces`. Every method starts a new `ChaCha8Rng` from the
  seed (common random numbers); validation is optional. The binary keeps the run-logger threshold `Warn`, because it
  prints its own iteration lines.
- Add the truss figures `movable_node_truss_figure` (trusses, wall, loads, and the box, planar, and corner layers of a
  study at their nodes through `designopt_plotting::truss_structure_with_regions_svg`) and `write_movable_node_figure`,
  which saves a spatial figure also as one camera turn: SVG frames in `<figure>-rotation/` for the slider of the
  figure index and, with the existing feature `gif-export`, `<figure>.gif` with all 150 frames. A figure without
  region layers writes all 150 SVG frames. A figure with region layers (`MovableNodeTrussFigure::has_region_layers`)
  writes every fifth frame (`ROTATION_REGION_FRAME_STEP`, 30 of 150 frames) for a slider at 6 frames per second, so a
  turn still plays in 5 seconds; each such frame holds every region triangle, and the step cuts the disk use five
  times. The binaries print `Frames: <folder> (150 frames)` or `(30 of 150 frames)`. `--no-rotating-views` skips
  the turns.
- **Breaking:** the binary `truss_movable_nodes` (a two-bar demo with three Nelder-Mead searches) is removed;
  `application_truss_movable_node_optimization` replaces it. No alias.
- The qualification metadata `binary_arguments` runs both new binaries with `--fast-first-run`.
- The private iteration-line helpers of `continuous_area_stiffness` are shared within the crate, so both studies print
  one line format. The continuous-area study prints the same lines as before. Result signal: none.
- A saved run of `application_truss_movable_node_optimization`, `application_truss_movable_node_solution_spaces`, and
  `application_continuous_area_stiffness` also writes `Results.json`. New functions
  `truss_movable_nodes::{optimization_results_settings, optimization_results_record, study_results_settings,
  study_results_record}` and `continuous_area_stiffness::{results_settings, results_record}`.

### Saved figure formats (`--figure-formats`)

- Add `RunOptions::figure_formats: Vec<FigureFormat>` (default `[Svg]`, no change) and the common option
  `--figure-formats LIST` of every lesson with figures (`Capabilities::figures`); `accepted_options` lists it. The list
  takes the exact names `svg`, `png`, and `pdf`, separated by commas. `accept` and, for a list set in code, `start`
  return an input error before anything is created for an unknown or empty name, a repeated name, a second
  `--figure-formats`, a list without `svg` (`--figure-formats must include svg; the figure index shows SVG files`),
  `png` without the feature (`--figure-formats png needs the figure-export feature: cargo run --features
  figure-export ...`), and `pdf`, whose message names the missing PDF backend and says that `svg` and, with the
  feature, `png` are available.
- Add the Cargo feature `figure-export` (`designopt-plotting/figure-export`). With `png` in the list, `start` loads the
  system fonts once for a saved run, and `RunOutput::write_svg` writes a PNG copy with the same stem next to each SVG
  at 1.5 raster pixels per SVG pixel (150 pixels per inch at the 100 SVG pixels per inch of the figure sizes, the PNG
  resolution of DesignOptPy) and prints `PNG: <path>`. The figure index keeps listing the SVG files. A machine without
  any font gives the warning record `no system font was found, so the PNG copies of the figures show no text`.
  `--no-save` writes no copy. The test `saved_run_writes_a_png_copy_of_each_figure` runs with
  `cargo test -p designopt-examples --features figure-export`.
- No PDF copy: no `svg2pdf` release matches the `resvg` 0.50 renderer of `designopt-plotting` (see its changelog).
  DesignOptPy saves PNG and PDF by default. Result signal: none; a run without the option saves the same files.

### Command-line options of the lessons

- **Breaking:** `RunOptions::from_env(name, capabilities, usage)` takes the usage text of the lesson and returns
  `Option`: `--help` or `-h` prints the usage and the accepted common options and starts no run. New
  `RunOptions::help_text`. The 24 lessons that call `from_env` pass the first sentence of their file header. The eight
  lessons with their own parser and no help (`application_uav_seed_search`, `bayesian_point_optimization`,
  `pareto_search_demo`, `point_constrained_search`, `point_gradient_search`, `point_population_search`,
  `point_progress_views`, and `population_progress_views`) also accept `--help` and `-h`: each prints its usage, its
  lesson options with their defaults, and the common lines of `help_text`. Before, these lessons rejected `--help` as
  an unknown option (exit code 1). The test `every_lesson_prints_its_help_and_starts_no_run` runs every binary of
  `src/bin` with `--help`.
- Every lesson reads its command words with `std::env::args_os`: a word that is not valid Unicode is an input error,
  and `--output` accepts such a directory. Before, the lessons that read `std::env::args` panicked (exit code 101).
  The 31 lessons that read `std::env::args` pass each word unchanged to `RunOptions::accept` and match their own
  options and values on its lossy text; the case table of `tutorial_07_batch_analysis --cases`, and the catalogue
  folder of `application_uav_product_family --catalogue-folder` and its results file of `--redraw`, keep their
  operating-system path. The test
  `every_lesson_rejects_a_non_unicode_word_as_an_input_error` runs every binary of `src/bin` with `--no-save` and
  such a word.

### Point-optimization lessons (breaking)

- `inspect_optimization_decisions` adds Bayesian optimization on the Forrester function `(6x - 2)^2 sin(12x - 4)`
  and saves its progress frames, as the DesignOptPy lesson does. The new section calls
  `designopt_point::bayesian::bayesian_optimization` with the settings of the DesignOptPy lesson (start `[0.5]` in
  `[0, 1]`, four initial evaluations, six iterations, 100 trial starts, seed 3 of a `ChaCha8Rng`). It prints the
  result, the decision rule, the first evaluated design with the largest expected improvement of the first record,
  and the known minima; an absent value prints `unavailable`. A saved run writes `bayesian_frame_0.svg` to
  `bayesian_frame_6.svg` through `bayesian_progress::bayesian_progress_1d` and opens the figure index, so the lesson
  now accepts `--no-show`. Native seeds do not reproduce the NumPy draws, so the selected designs differ from the
  DesignOptPy run. Its run takes longer: the six iterations run 600 acquisition searches. Result signal: none. The
  Bayesian outcome is random evidence, not an analytic check, so the binary returns no error for it.
- Add the module `point_lessons`, the port of the DesignOptPy lesson module `point_lessons.py`: `PointLesson` (bounds,
  analytical minima, reference objective; `validate`), `PointRun` (one solver run as plain data with a
  `PointTrajectory`; `from_gradient`, `from_constrained`, `from_population`, `from_program`, `validate`),
  `summarize_point_result` with `PointRunSummary`, `lesson_table_lines`, `lesson_figures`, `PointLessonResult`,
  `ConstrainedLessonResult`, `swarm_order_two_terms`, `rosenbrock_hessian`, `symmetric_eigenvalues`,
  `INVALID_NUMERICAL_RESULT`, and `LESSON_CONTOUR_LEVELS`. The check evaluates the original objective and constraints
  once more at the returned design, outside every solver count, and reports the largest constraint or bound excess,
  a verdict at one shared tolerance, the distance to the nearest analytical minimum, and the objective error; a
  nonfinite design or objective gives `invalid_numerical_result` with `None` for the unavailable values, and a
  nonfinite residual is an `Evaluation` error. `lesson_figures` draws the search paths on the objective contours and
  constraint boundaries (`designopt_plotting::contour_overlay_svg`) and the objective error of the best design on a
  logarithmic axis; an exact zero error is omitted and named in the count note. `swarm_order_two_terms` evaluates
  `left` as `(1 - w)(1 + w)^2` with products, so `c1 = c2 = 0` gives two equal terms, and rejects coefficients above
  `1e150`. The tests compare the check and the swarm terms with the DesignOptPy reference vectors
  (`G243-point-lesson-checks.json`, `G242-swarm-order-two-terms.json`, relative `1e-12`). The crate gains the
  dev-dependency `quick-xml = "0.39"` (already in the lock through `designopt-plotting`) for the figure test.
  Result signal: none; no existing function changes.
- Add the lesson `programming_solver_demos` (module and binary), the port of the DesignOptPy lesson of the same name:
  five two-variable programs with hand-derived references, each solved by one native solver and checked with
  `summarize_point_result`. `linear_programming_demo` (callback simplex; reference `[4, 8]`, -760),
  `quadratic_programming_demo` (callback route and coefficient route; `[2/3, 4/3]`, `-74/9`),
  `sequential_linear_programming_demo` (`[4, 8]` on `[0, 20]^2`), `sequential_quadratic_programming_demo`
  (`[2/3, 4/3]`), and `moving_asymptotes_demo` (`[4/3, 2/3]`, `17/9`) take `*DemoOptions` structs with the DesignOptPy
  keywords and defaults; each `tolerance` sets the native fields that its rustdoc names. They return a `DemoOutcome`
  with the check, the native result, the lesson, and the problem line; the coefficient route returns a
  `CoefficientRouteResult` with the recovered model. The binary runs the ten calls of the DesignOptPy `run()` (the four
  experiments: one simplex pivot, the SLP move limit 2, the finite-difference SQP Hessian, the MMA initial fraction
  0.1), prints the check lines, the LP multipliers and dual lower bound, the recovered Hessian `Q + Q^T` and the affine
  rows, the SQP work counts, and the four comparison sentences, and saves the five result dashboards with their contour
  and surface background. It returns an error when a default run misses its reference or an experiment sentence would
  be false. The native simplex keeps its basis multipliers after a stopped run, so the one-pivot line prints them,
  where DesignOptPy prints `unavailable`. Result signal: none.
- Add the lesson `pareto_search_demo` (module and binary), the port of the DesignOptPy lesson of the same name: Pareto
  search on two squared distances with `x1 >= 0.25`, whose front `sqrt(f1) + sqrt(f2) = 1` and hypervolume
  `EXACT_FRONT_HYPERVOLUME = 1251/1536` are known. `check_front` returns a `FrontCheck` (largest `|x2|`, largest
  front residual, archive hypervolume up to `HYPERVOLUME_REFERENCE_POINT = [1, 1]`; `None` for an empty archive) and
  matches the DesignOptPy reference vector `G105-front-checks.json`. `pareto_search_demo(&ParetoDemoOptions, seed)`
  returns a `ParetoDemoResult` with the public Pareto status. The binary takes `--seed`, `--max-iterations`, and
  `--population-size` (at least 2), runs the default search and the targets 0.8 and 0.82, and saves
  `pareto_archive.svg` and `front_check.svg`. Result signal: none.
- Add the lessons `point_gradient_search` (steepest descent, conjugate gradients, quasi-Newton, and modified Newton in the
  Rosenbrock valley) and `point_constrained_search` (SLP, SQP, penalty, augmented Lagrangian, and barrier on the valley
  cut by `x1 <= 0.5`), the ports of the DesignOptPy lessons of the same names. Each run is checked with
  `summarize_point_result`; the lessons print the comparison table, the Hessian at the minimum or at the start, the
  conjugate-gradient status sentence or the augmented-Lagrangian multiplier, and save `search_paths.svg` and
  `objective_error.svg`. The penalty and barrier inner quasi-Newton searches use the absolute step `1e-8`
  (`use_relative_step_size: false`), so the barrier stencil stays inside the constraint. Options: `--initial-design`,
  `--max-iterations`, and for the constrained lesson `--move-limit` and `--relative-move-limit`, each checked before
  the run folder opens. Each lesson returns an error when one of its documented deterministic checks fails, also with
  changed options. Result signal: none.
- **Breaking:** `population_search` is renamed `point_population_search`, without an alias; its defaults follow the
  DesignOptPy lesson (40/10/10 members, mutation rate 0.3, crossover rate 0.8, mutation factor 0.85, crossover
  probability 0.52, velocity bound 0.125), and its stability line uses the general order-2 test
  `swarm_order_two_terms`. Before, all three searches had 40 members, the bound was 0.2, and the test
  `c1 + c2 < 24 (1 - w^2)/(7 - 5 w)` was exact only for equal coefficients. The failed-test verdict now reads
  "outside the order-2 region; contraction is not guaranteed". `--velocity-bound 0` is now an input error, and so are
  `--cognitive` or `--social` above `1e150`; the new options `--initial-design`, `--seed`, and `--max-iterations` follow
  the DesignOptPy keywords. The lesson now checks each run independently, prints the comparison table and the objective
  rows of each search, saves `search_paths.svg` and `objective_error.svg`, and returns an error only for a design
  outside the box. Printed results change (lesson output, not a library signal).
- Add the lessons `point_progress_views` and `population_progress_views`, the ports of the DesignOptPy lessons of the
  same names, and the module `progress_views` with the converters `gradient_steps`, `line_search_replay`
  (`LineSearchReplay`), `constraint_replay` (`ConstraintReplay`), `objective_replay` (`ObjectiveReplay`), and
  `population_frames`, and the run-folder frame writer `save_frames`. The lessons replay steepest descent, SQP, and a
  summed two-objective search in the gradient, line-search, constraint, and scalarized-objective views, and four
  population searches in the stage, population, and objective views; each view is saved as a static SVG and, except
  the scalarized view, as a frame sequence that the figure index plays with a slider. The point lesson fails when SQP
  misses `[1.5, 0.5]` by more than `1e-6`; the population lesson fails when a search does not record exactly
  `--max-iterations` iterations (both population tolerances `None` disable the convergence test). The test
  `steepest_descent_steps_convert_to_one_gradient_step_per_record` covers the gradient conversion. Result signal: none.
- A saved run of `programming_solver_demos`, `pareto_search_demo`, `point_gradient_search`, `point_constrained_search`,
  and `point_population_search` also writes `Results.json` with the settings and the checked runs. New function
  `point_lessons::point_run_record`: one checked run as a results-file object (a missing objective is the NaN tag, as in
  DesignOptPy).

### Bead-slide solution spaces (result signal, breaking)

- Add the study module `bead_slide_solution_spaces` and the binary `application_bead_slide_solution_spaces`, the port
  of the DesignOptPy study `bead_slide_solution_spaces`. `run_bead_slide_study(&options)` and
  `run_bead_slide_study_with_progress(&options, progress)` minimize the travel time over the PCHIP heights of a bead
  curve from the straight line (`optimize_quantities_of_interest` with the default SQP solver, the native analog of
  SLSQP), solve the cycloid reference, and search a box, a planar-trimming, and a corner-removal solution space of the
  heights from the numerical minimum-time curve. Each search starts `ChaCha8Rng::seed_from_u64(seed)` (common random
  numbers) and records its `random_provenance`. `BeadSlideStudyOptions` holds `seed` (default 4) and the thirteen study
  settings with the DesignOptPy names; `Default` is the full study (15 heights, 200 iterations per phase, 100 samples),
  `fast_first_run()` sets 20 iterations and 50 samples, and `validate()` applies the DesignOptPy rules, among them
  `growth_rate` positive when `iterations_per_phase` is positive (the searches start from a point). `BeadSlideStudy`
  holds the curves, the times, the cycloid and its evidence, the three results, the component measures, and their
  ratios to the box. The progress lines are the DesignOptPy result lines in their order and one line per SSO
  iteration (`"{label} {phase} {iteration}: purity ..., measure ..., growth rate ..."`), so the binary keeps the
  run-logger threshold `Warn`. The binary checks the straight-line time against `sqrt(2*(H^2 + V^2)/(g*V))`, the order
  cycloid time <= minimum time <= straight-line time, and the shared seed, and returns an error when one fails. A
  saved run writes `minimum_time_curve.svg`, `box_solution_space_curve.svg`, one `component_solution_space_<j>.svg` per
  component (interval rows, outlines, or a 3D scene for one, two, or three heights), the comparison views in
  `ResultsComparison`, and, unless `--no-case-figures`, the metric views of each search in `ResultsBox`,
  `ResultsPlanarTrimming`, and `ResultsCornerRemoval`. Options: `--fast-first-run`, `--seed S`, `--no-case-figures`,
  and the common options. The qualification metadata runs the binary with `--fast-first-run` (`binary_arguments`).
  Native seeds do not reproduce the NumPy draws, and SQP stops at other heights than SLSQP, so the regions and the
  measures differ from DesignOptPy. Limit: the regions come from finite samples and certify nothing.
- Add `bead::BEAD_GRAVITY` (9.80 m/s²), `bead::bead_slide_time(curve, horizontal_distance, vertical_distance,
  number_points)`, the quadratic-grid time model of DesignOptPy `bead_slide_time` (`+inf` for a curve that is flat at
  its start height), and `BeadSlideTimeModel`, `BeadSlideMapping`, and `bead_slide_mapping(horizontal_distance,
  vertical_distance, number_heights, interpolation_points)`, the PCHIP height mapping of DesignOptPy
  `bead_slide_mapping`. The test `bead_slide_mapping_matches_the_reference_vectors` compares the node positions
  (exact) and the times (`1e-10` relative) with `G220-bead-slide-pchip-times.json`.
- Add `bead::solve_cycloid_with(horizontal_distance, vertical_distance, &CycloidSolveOptions, callback)` with
  `CycloidSolveOptions` (`root_absolute_tolerance`, `root_relative_tolerance`, `max_iterations`,
  `max_function_evaluations`, `endpoint_tolerance`; the defaults of DesignOptPy `solve_brachistochrone`),
  `CycloidSolveStep`, `CycloidSolveTermination` and `CycloidCheck` (`as_str`, `from_name`, the DesignOptPy values),
  `CycloidSolveEvidence`, and `CycloidSolve`. The evaluation allowance caps the residual evaluations, bracket ends
  included; the callback receives each evaluation and can stop the solve; neither stop qualifies. An unqualified solve
  returns `Ok` with `reference: None` and its evidence. The counts are bisection steps, not the Brent steps of
  DesignOptPy. The test `cycloid_solve_matches_the_reference_vectors` compares radius, angle, and time (`1e-12`
  relative) and the terminations, failed checks, and stop counts (exact) with `G221-cycloid-reference.json`.
- **Breaking:** `CycloidReference` gains the field `endpoint_tolerance`, the tolerance that qualified it, so a struct
  literal must set it. `sample` checks the endpoint relationship against it instead of the fixed `1e-8`.
- Result signal: `solve_cycloid` now stops the bisection at the root tolerances `1e-14` instead of floating-point
  stagnation, so the angle can move by less than `1e-13` rad (47 steps for the end point `(4, 2)`). An unqualified
  endpoint relationship now returns `Numerical("cycloid reference is unqualified: ...")` with the reasons of the failed
  checks; before, `sample(2)` returned `InvalidInput("cycloid fields do not satisfy their declared endpoint
  relationship")`. A shallow end point whose computed residual has no sign change on `[0, 2*pi]` (`x/y` beyond about
  `2e32`) now returns `Numerical("cycloid residual has no sign change on [0, 2*pi]; ...")` after the two bracket-end
  evaluations, as DesignOptPy `brentq` raises its error; before, the bisection ended at `2*pi` and the solve returned an
  input error.
- Add `sso_figures::region_outline_2d(region, step_size)`: the outline polylines of a two-coordinate candidate region
  from a classified grid over its plot envelope, with one outside node beyond each side, the label-consistent scores of
  `candidate_slice`, and `contours_2d`. The bead and ellipse figures draw two-coordinate regions with it and reuse
  `region_slice` for one and three coordinates. A step whose grid exceeds the node limit, however small, is an input
  error. Tests: `box_region_outline_is_its_rectangle`, `tiny_outline_step_is_an_input_error`, and
  `box_region_interval_is_its_bounds`.
- A saved run of `application_bead_slide_solution_spaces`, `two_ellipses_box_requirement_space`, and
  `two_ellipses_component_requirement_space` also writes `Results.json` with the settings and the numerical outcomes.
- `bead_slide_mapping` returns an input error for `number_heights == usize::MAX` instead of an arithmetic overflow.

### Two-ellipse requirement spaces

- Add the module `ellipses` with `two_ellipses_requirement_space(designs, &TwoEllipses)`, the port of the DesignOptPy
  model of the same name. It maps two-column design rows to a `MappingResponse` with one performance column (the
  normalized measure of the performance ellipse) and one physical feasibility column (that of the physical feasibility
  ellipse); a measure of at most one means inside or on the ellipse. `EllipseDefinition` (`center`, `semi_axes`,
  counterclockwise `rotation` in radians; `from_row` reads `[center_x, center_y, semi_axis_1, semi_axis_2, rotation]`;
  `validate`) and `TwoEllipses` (`performance_ellipse`, `physical_feasibility_ellipse`; `Default` gives
  `[11, 5, 7, 2, 1.8]` and `[5, 6, 7, 2, 0.2]`) hold the ellipses. Both ellipses and the designs are checked before
  any measure is computed: a nonpositive or nonfinite semi-axis, a nonfinite center or rotation, and designs that are
  not a finite two-column matrix are input errors; a nonfinite measure is a `Numerical` error. Zero rows give two
  `(0, 1)` columns. The test `two_ellipse_measures_match_the_reference_vectors` compares the measures with the
  DesignOptPy values (`G241-two-ellipses-requirement-space.json`, `1e-12` relative plus `1e-14` absolute).
  Result signal: none; no existing function changes.
- Add the lessons `two_ellipses_box_requirement_space` and `two_ellipses_component_requirement_space`, the ports of
  the DesignOptPy lessons of the same names. The box lesson searches a box requirement space from the valid design
  `(10, 6)` with a selectable rule (`--requirement-space`, default `Omega2`), leanness at the end only, and fixed
  iteration counts (`--iterations` 20, `--samples` 300, `--growth-rate` 0.1, `--seed` 6). The component lesson groups the
  two variables with `--components` (default `0,1`; `0+1` gives one polygon component) and searches planar-trimming
  regions (default `Omega1`, 10 iterations, 300 samples, growth rate 0.2, seed 18), with padding in trimming and reuse
  of earlier samples; a zero growth rate with iterations is an input error before the run folder opens. Both lessons
  print the rule, the box or the sampling boxes, the measures, and the termination, set the run-logger threshold `Info`
  as their DesignOptPy scripts do, check their analytic facts, and save one figure with one screen scale on both axes
  (`ellipses_and_box.svg`, `ellipses_and_components.svg`) and the SSO metric views. The ellipses, the design space, and
  the initial design keep the lesson values. Native seeds do not reproduce the NumPy draws.
- Add `EllipseDefinition::outline(points)`, the closed boundary of an ellipse for figures (at least four points, the
  first point repeated last), and `ellipses::parse_component_groups(text, dimension)`, which reads the groups of
  `--components`. Tests: `ellipse_outline_points_lie_on_the_boundary` and
  `component_groups_parse_plus_and_comma_spellings`.

### Continuous-area case figures (breaking)

- **Breaking:** replace `continuous_area_stiffness::case_comparison_plots` with `case_figures(run) -> Result<Vec<NamedPlot>>`,
  without an alias. It returns the figures of one run, named relative to the run's case folder, in the order of the
  DesignOptPy study: the bar region figures `ComponentSolutionSpace1` and `ComponentSolutionSpace2` (for a run with a
  component method and at most three divisions); then, when every method retained at least one iteration, the
  `sso_metric_views` of each method in `ResultsBox/`, `ResultsPlanarTrimming/`, and `ResultsCornerRemoval/`, and the
  `sso_comparison_views` of the methods in `ResultsComparison/`, with the method labels and colors. A region figure has
  one panel per component method, titled "Bar b, <method>", drawn by `component_regions_svg` over one shared envelope of
  that bar's regions, with the grid steps 0.001, 0.01, and 0.05 for one, two, and three divisions. The former three
  plots (normalized measure, purity, and growth rate per iteration) are gone; the metric and comparison views show these
  histories and more.
- `application_continuous_area_stiffness` writes these figures below `Divisions-<n>/Sample-<count>/Seed-<seed>` (before:
  three plots in `ResultsComparison`). `--no-case-figures` still skips them. Each part of a figure name is joined on its
  own, so the printed paths keep the separator of the platform. The run-logger threshold does not change.
- Add `sso_figures::region_slice(region, envelope, step_size)`: classify a whole candidate region of one to three
  coordinates on a grid over its plot envelope, or over a supplied envelope of the same dimension, for region figures.
  A region classification error is an evaluation error. The private evolution helper that had this name is now
  `evolution_region_slice`, without a behavior change.
- Host differences to DesignOptPy, stated in the `case_figures` documentation: SVG files; the metric views keep their
  view colors (the Rust views take no line color); the box is blue, as in the other figures of the study (DesignOptPy
  black); the region figures draw one panel per method with the green fill of accepted designs instead of one axes
  with the method colors, and the surfaces of three divisions have opacity 0.25 (DesignOptPy 0.1).
- Result signal: none. The study results, counts, and printed lines do not change; only the saved figures change.

### UAV product family: preview, bundled catalogue, and figures (breaking)

- **Breaking:** the UAV binaries `application_uav_seed_search` and `application_uav_product_family` take
  `--catalogue-folder DIRECTORY` instead of a positional catalogue folder. Without it, they run with the bundled
  quadrotor catalogue of `designopt-applications` (`bundled_quadrotor_catalogues`). The first line after the run folder
  names the source: `Catalogue: bundled quadrotor catalogue.` or `Catalogue: files of DIRECTORY.` The seed search printed
  `Read the five caller-owned component catalogue boundaries from FOLDER.` before.
- **Breaking:** the `catalogue-io` feature of `designopt-examples` is removed. The crate enables
  `designopt-applications/catalogue-io` always; `designopt-io` was already a dependency through `designopt-sso`, so the
  build gains no crate. The two UAV binaries need no feature, and the behavior group of the qualification runs them
  instead of building them only.
- Add `UavStudyOptions::run_optimization` (default `true`, no change) and `preview_stored_designs(problem, catalogues)`,
  which returns `StoredDesignPreview { performance, physical_feasibility }`: the model responses of the stored start of
  each product (two `(5, 5)` matrices, one product per row), without any search or qualification, as DesignOptPy
  `preview_stored_designs` does. The binary option `--preview` sets `run_optimization` false: the binary prints the
  stored-design lines and `Preview only. Run without --preview to run steps 1 to 7.`, runs no step, and draws no figure.
  The qualification metadata runs the binary with `--preview` (`binary_arguments`), because its default study is far too
  long for the behavior group.
- The start notice of `application_uav_product_family` ("Steps 1 to 7 start ...") prints after the stored-design lines and
  only when the steps run, as in DesignOptPy. Result signal: none; the steps and their results do not change.
- Add the module `uav_figures`: `write_family_figures(inputs, selection, options, sink, progress)` with
  `UavFigureInputs`, `FigureSelection`, `UavFigureOptions`, and `FigureCount` draws the figures of a completed study and hands each to a sink as a `NamedPlot`; `PRODUCT_COLORS`, `HULL_COLOR`,
  `FamilyKind` (`as_str`, `from_name`, `label`), and `axis_labels` hold the shared figure names and styles of DesignOptPy.
  `region_geometry`, `catalogue_hull_vertices`, and `catalogue_hull_geometry` return the drawn geometry as plain
  vertices and faces (`DrawableHull`). `catalogue_hull_vertices` rebuilds a catalogue hull from its facet half-spaces
  inside the design box widened by ten design widths, with a tolerant vertex enumeration; on the bundled catalogue it
  gives the DesignOptPy vertex sets (22, 6, 10, 15, and 18 vertices; reference vector `G258-catalogue-hull-vertices.json`).
- **Breaking:** the solution-space figure of each component is `component-<k>-<name>/solution-spaces.svg`: a tile of all
  products and one tile per product with the box solution space, the component solution space, the compensation space
  (with `--compensation`), and the catalogue hull, in 2D or 3D, as DesignOptPy draws it. It replaces
  `component-<k>-<name>-solution-spaces.svg`, a scatter of 200 region samples per product with the box rectangles on the
  first two coordinates. A region without area (2D) or volume (3D) is not drawn; the binary prints how many regions it
  leaves out.
- `region_geometry` rebuilds a planar region from its envelope and cuts with the tolerant vertex enumeration of
  `catalogue_hull_vertices` (tolerance `1e-9`, the tolerance of DesignOptPy `PlanarRegion.convex_hull(1e-9)`), not with
  `PlanarRegion::convex_hull`: that method checks its vertices again with the exact membership test, and vertices on a
  cut within rounding fail it, so it reports `HullConsistency` for every component region of a `--fast-first-run`.
- **Breaking:** the cost figure of each component is `component-<k>-<name>/cost-vs-number-of-designs.svg`: the verified
  cost of every assignment of the box, component, and compensation family searches against its number of component
  designs, a line through the cheapest finite cost of each number (`cheapest_per_design_count`), and the component cost
  of the independent designs, with the title `<name>: e = <e>, complexity cost <c>` (four significant digits), as
  DesignOptPy draws it. It replaces `component-<k>-<name>-cost-vs-designs.svg`, a scatter of the box and component
  costs without the compensation family, the cheapest lines, and the independent reference.
- Add the assignment figures and `FigureSelection::assignment_figures` (default false); `FigureSelection` is the
  second input of `write_family_figures`: one figure `component-<k>-<name>/<kind>/assignment-<n>.svg` per assignment of each family
  search that had a cost search (`FamilyOptimizationCandidate::bounds` is `Some`), counted in `FigureCount::case`. It
  draws the solution space of each product in the color of its group (`PRODUCT_COLORS[g]`), the catalogue hull, and per
  group the bounds, the start (the box midpoint, or the commonality witness of the group's pattern), and the optimized
  design only with a finite cost; the legend names the members of each group, and the title gives the one-based group
  labels and the cost or `unavailable`. In 3D the start and the optimized design are points of radius 3 and 6 pixels
  in the group color without a legend key, because a scene point key states the number of points in its color. The
  binary sets the switch from `UavStudyOptions::case_figures` when the run saves. Formerly the binary drew no
  assignment figure.
- **Breaking:** with step 6, the run-distribution figure of each component is
  `component-<k>-<name>/metaheuristic-run-distributions.svg`: three histograms (`histogram_svg` of `designopt-plotting`)
  of the finite final costs with a solid `Best` and a dashed `Median` line, of the finite-cost assignment counts in unit
  bins centered on the integers, and of the run times with a dashed `Median` line, titled
  `<name> metaheuristic runs (N = <runs>, failed = <runs without a finite cost>)`, as DesignOptPy draws it. It replaces
  `component-<k>-<name>-metaheuristic-runs.svg`, a scatter of the finite run costs against the run number.
- Add the convergence and work-count figures and `FigureSelection::search_metric_figures` (default false). With it,
  `write_family_figures` first prints `Drawing the convergence figures of every SSO search.` and hands over, for each
  product `p`, the `sso_metric_views` of its box search (`product-<p>/box/<View>.svg`), of its component search
  (`product-<p>/component/<View>.svg`), and with step 4 of its A-space search (`product-<p>/compensation/<View>.svg`),
  and the B-space work-count figure `product-<p>/compensation/evaluations-per-iteration.svg`, then prints
  `Convergence figures: {t:.1} s.`, before it reconstructs the regions, as DesignOptPy does. The work-count figure
  (640 x 400 pixels, scaled by `figure_size`) draws the count of each A-space iteration as a dashed blue line with
  markers, a missing count as a gap, never zero, and, when a consolidation iteration follows, the labeled line `end
  of exploration` at `exploration_end + 1.5`; its title gives `observed subtotal N` or `no available counts`.
  `FigureCount::case` counts the assignment, convergence, and work-count figures. The binary sets both switches from
  `UavStudyOptions::case_figures`. A search without retained iterations (`--no-history`) gives no convergence view.
  Formerly the binary drew no convergence or work-count figure.
- **Breaking:** `ProductSolutionSpaces` keeps the complete component SSO result as `component_search:
  ComponentOptimizationResult` (as `box_search`), the input of the component convergence figures. The fields
  `component_regions`, `component_termination`, `component_useful_evidence`, `component_measure`, and
  `component_rows` are removed: `component_search.candidate_regions`, `termination_reason`,
  `has_useful_retained_evidence`, `final_measure`, and `evaluated_rows` hold the same values.
  `SolutionSpaceStep::regions` copies `component_search.candidate_regions`. Step 2 still returns an `Evaluation`
  error when a component region is not planar. Result signal: none.
- Add `component_solution_space_with(..., observe)`: `component_solution_space` with an observer that receives every
  iteration record of the component search, also without retained history. The plain function delegates with an
  observer that does nothing. Result signal: none.
- **Breaking:** `CompensationStudy::evaluation_series: Vec<EvaluationSeries>` replaces `b_space_rows`.
  `EvaluationSeries { iteration_evaluations, observed_subtotal, exploration_end }` (DesignOptPy `EvaluationSeries`)
  holds the B-space base-model rows of each A-space iteration of one product; `EvaluationSeries::from_iterations`
  builds it from the batch counts and phases of the iterations: an iteration count is the sum of its batch counts, or
  `None` when a batch has no count; an iteration without batches has `Some(0)`; the subtotal sums every available
  count and is `None` without any; `exploration_end` is the zero-based last exploration iteration. The counting
  evaluator of step 4 keeps a batch without diagnostics as `None`, and an observer of `component_solution_space_with`
  assigns the batches since the previous record to the iteration of the next record; batches after the last record
  belong to no iteration. `b_space_rows` held cumulative rows per batch and counted a batch without diagnostics as 0.
  **Result signal:** the progress line `B-space model rows N` of `compensation_study` and the step 4 line of the
  binary print the observed subtotal, or `unavailable` without any count (formerly 0); a batch after the last
  iteration record is no longer counted.
- Add `UavFigureOptions` (`figure_size`, `metaheuristic_median`, `metaheuristic_runtime`, `cost_parameters_in_title`;
  `validate`), the display record of DesignOptPy, as the third input of `write_family_figures`. `Default` keeps every
  figure as before: no `figure_size`, median lines, the runtime panel, and the cost parameters in the titles.
  `figure_size: Some([W, H])` gives the cost figure `W x H` pixels and scales every other default width by `W / 640` and
  height by `H / 440` (rounded to whole pixels), and every text size, the grid titles included, by
  `min(W / 640, H / 440)`, the rule of DesignOptPy (1 inch there is 100 pixels here). Tradeoff: marker sizes and line
  widths keep their pixel values. `validate` rejects a width below 406 or a height below 280 pixels, the smallest size at
  which every figure draws (below it, the legend and axes of a 2D tile leave no data area), and a size that makes a
  figure or panel larger than 8192 pixels per side (the panel limit of a figure grid), so no figure fails in the
  middle of a run. Without `metaheuristic_runtime`, the run-distribution figure holds the
  cost and count panels in two columns; without `metaheuristic_median`, no panel draws a `Median` line; without
  `cost_parameters_in_title`, the cost titles read `<name>: cost against the number of designs`. Formerly every size
  was fixed and every element was drawn.
- Add `UavStudyOptions::create_figures` (default true), `case_figures` (default true), and `figures` (default
  `UavFigureOptions::default()`), the DesignOptPy study options; `UavStudyOptions::validate` checks `figures`.
  `application_uav_product_family` gains `--no-figures`, `--no-case-figures`, `--figure-size WIDTHxHEIGHT` (two positive
  integers, else `--figure-size needs WIDTHxHEIGHT in pixels, for example 640x440`), `--no-metaheuristic-median`,
  `--no-metaheuristic-runtime`, and `--no-cost-parameters-in-title`. It draws figures only when the run saves and
  `create_figures` holds; with a run folder and `--no-figures`, its start notice ends with `The console record goes to
  the run folder. The run draws no figure (--no-figures).` Result signal: none; a run without the new options draws
  the same figures.
- Add `UavFigureOptions::largest_figure_sizes(products)`, the largest composed size of each figure kind (solution-space
  grids of two and three coordinates, cost, assignment, run-distribution grid, and work-count figure), computed
  without drawing with `designopt_plotting::svg_grid_size`, the size rule of the figure grids, and
  `UavFigureOptions::validate_formats(formats, products)`. With `Png` in `formats`, `validate_formats` rejects a
  `figure_size` whose largest figure needs a PNG copy beyond the raster limits (`designopt_plotting::png_raster_size`
  at 1.5 raster pixels per SVG pixel), with `figure_size {W}x{H} is too large for PNG copies: the {figure} is
  {w}x{h} pixels, and {raster error}; the largest figure_size of these proportions for PNG copies is {W'}x{H'} (an
  SVG-only run accepts {W}x{H})`. `application_uav_product_family` calls it before the run folder is created.
  Formerly `--figure-size 1920x1320 --figure-formats svg,png` passed the checks, ran the whole study, and failed at
  the first solution-space figure; now it fails at once and names `1609x1106`. Without PNG, the size range does not
  change. Result signal: none for accepted settings.
- **Result signal:** the family and independent costs of `application_uav_product_family` and `uav_product_family`
  follow the corrected frame price of `designopt-applications` (`2.7722*size^2 + 18.855`, formerly `+ 18.553`). With the
  study volumes, the frame cost of an assignment rises by 57,428 (one shared design) to 58,240 (five designs), and that
  of the independent designs by 58,240. For a fixed assignment the rise does not depend on the design, so the cheapest
  designs stay the same up to rounding and solver paths. Performance, physical feasibility, seeds, and regions do not change.
- Documentation: `UavStudyOptions::compensation_maximum_evaluations` and `compensation_study` state the unit of the
  B-space allowance, objective and constraint callback rows of the native SQP including numerical derivative probes
  (formerly "model rows"); the README names the unit of each flat allowance. Result signal: none.

### Batch figures

- Add the module `batch_figures`: `batch_box_metric_svgs` and `batch_component_metric_svgs` draw the per-run views
  (`<case>/<view>`), the comparison views, and the sensitivity views (`OptionSensitivity/<option>/<reference>/Sensitivity`)
  of an SSO batch, as DesignOptPy `plot_batch_box_metrics` and `plot_batch_component_metrics` do.
  `BatchFigureOptions` holds `view` (width class and record cap), `plot_families` (default all three; repeated families
  draw once, an empty list draws nothing), and `case_ids` (default `None`, every case; exact IDs). The workflow checks
  the full batch first (`at least one batch case is required`, `cases and metrics must have equal length`, `batch
  identifiers must be nonblank`, `cases must have unique IDs`, also for IDs equal after `to_lowercase`), draws the
  series of `batch_box_metric_series` or `batch_component_metric_series`, leaves out the runs without retained
  history and names them in the comparison captions, and reads the sensitivity values from the executed options of the
  runs. Result signal: none; no existing function changes.

### SSO figure adapters

- Add the module `sso_figures`. `box_run_history`, `box_metrics_history`, `component_run_history`, and
  `component_metrics_history` convert `designopt-sso` results and metrics into the `SsoRunHistory` of
  `designopt_plotting::sso_metric_views` and `sso_comparison_views`, with the normalized candidate-box bounds of the
  records and the growth target of the run options. Unavailable values stay NaN or `None`. A stage time that the
  run records as `None` (the stage did not run in that iteration) becomes NaN, so a stage that never ran has no
  finite value and the timing views leave it out, as DesignOptPy does. Metrics without a retained history give an
  empty history of their own run kind, so a comparison accepts it and draws no curve for it.
- Add `component_evolution(result, options)` with `ComponentEvolutionOptions`, `EvolutionLayout`,
  `MissingEvidencePolicy`, `PointColors`, and `ComponentEvolutionFigures`: the region-state evolution figures of
  DesignOptPy `plot_component_evolution` in separate or series layout, with missing-evidence reports, classifier work
  counts, and the reuse of the trimmed grid of the previous iteration. Under the partial policy, each region state is
  drawn when its own regions are retained. Three-coordinate figures write the panel title of `plot_title` and draw
  the design-space box as a cube (each axis normalized separately), also for unequal coordinate ranges. They do not
  classify the region at the start, which a surface cannot show, so `query_count` counts the drawn regions only, as in
  DesignOptPy. In a series, the panel that carries the legend grows by one legend row per legend line, also for the
  two-line keys of the grown region and of the samples excluded by another component, so its plot keeps the size of
  the other plots. A three-coordinate series writes the component and the acceptability rule on three lines, so the
  legend title is not cut off.
  `evolution_sample_classes` holds the sample-class rule. The library prints nothing.
- Add `serde_json` (with `float_roundtrip`) as a development dependency for the reference-vector test.
- Visible change: in a one- or two-coordinate series of `component_evolution`, the panel that carries the legend now
  grows by `designopt_plotting::component_evolution_legend_height`, the height of its legend rows as the renderer
  packs them, rounded up to a whole pixel. Before, it grew by 21 pixels per label line plus three rows, which
  overestimated a one-coordinate legend: its 760-pixel panel packs several keys into one row, so its data area was
  taller than that of the other panels (301 against 196 pixels in the test fixture). Now every panel of a series has
  the same data area. The series legend names the region before trimming with one key, and a one-coordinate legend
  lists only the sample classes (see `designopt-plotting`). A three-coordinate series keeps its scene rule of 21
  pixels per legend entry line and counts the one region-before-trimming key once.

### Population stage views and Bayesian progress frames

- Add the module `population_stages`: `population_stage_history` borrows the retained differential-evolution,
  genetic-algorithm, and particle-swarm records of a `designopt-point` result for the stage views of
  `designopt-plotting`; `objective_grid` evaluates the contour background once (one `evaluate_rows` call, outside the
  solver counts); `population_stage_view` with `PopulationStageFigureOptions` (`show_contour` true,
  `contour_resolution` 100) returns a `PopulationStageView` whose `svg(frame, plot)` draws the static view and every
  animation frame. Missing details, covariance matrix adaptation records, particle-swarm records without populations, a
  contour request without the objective, and an objective without a contour are input errors. Result signal: none;
  runs and their counts do not change.
- Add the module `bayesian_progress` with `bayesian_progress_1d(result, bounds, objective, acquisition_function,
  options, plot)`, the port of DesignOptPy `plot_bayesian_progress_1d`. It reads a retained one-variable
  `designopt_point::bayesian` result and returns one `BayesianProgressFigure` for the initial design and one for each
  selected record: the file stem (`InitialData`, `Iteration-<n>` padded to the digits of the largest retained iteration
  number, so sparse histories sort in iteration order), the drawn `BayesianFrame`, and the SVG of
  `designopt_plotting::bayesian_frame_svg`. `BayesianProgressOptions` sets `number_evaluation_points` (default 1000, at
  least 2), `max_evaluation_points` (default 1000000; a larger grid is an input error before the grid exists),
  `objective_curve` (`ObjectiveCurve::Evaluate`, the default, calls the objective once with every grid row; `Omit` and
  `Supplied(curve)` call nothing), `frame_stride` (default 1; the last record is always drawn), and the legend. The
  acquisition panel draws the scores of `acquisition_function` with the model before each iteration:
  `ExpectedImprovement` (default; zero test against the objective range), `ProbabilityOfImprovement` (zero test
  against 1), or a `Custom` callback (named a supplied function, no zero test). Every input check runs before the one
  objective call and before any model call: missing initial evidence or models, another dimension, `Evaluate` without
  the objective, an objective with `Omit` or `Supplied`, a design interval without a finite, strictly increasing grid,
  and, found by a layout dry run of stand-in frames, a plot axis that is not linear or a figure too small for its
  title, legend, and axes are input errors. An objective range that overflows to infinity is an input error before any
  model call. Invalid objective, model, or acquisition output is an evaluation error. The plot calls are outside the
  solver counts. `designopt_examples::bayesian` and its seeded results do not change. Result signal: none.
- Add the reference vector `G103-bayesian-frames.json` to the test data (a copy of the `designopt-plotting` file).
- Add `bayesian_progress::bayesian_history(result)`, which copies the initial incumbent, the iteration number, best
  objective, and candidate scores of each retained record, and the completed iteration count of a
  `designopt_point::bayesian` result of any dimension into the `BayesianHistory` of
  `designopt_plotting::bayesian_history_svg` (DesignOptPy `plot_bayesian_history`). It needs no model, calls nothing,
  and cannot fail. Result signal: none.
- Add the reference vector `G104-progress-controls.json` (frame names, objective-curve modes, grid cap, and
  acquisition texts and scores) to the test data.
- Add the Cargo feature `gif-export` (off by default), which turns on `designopt-plotting/gif-export`, so programs of
  this crate can export frame sequences, such as the population stage frames, as GIF files with
  `designopt_plotting::animation::write_gif`. It adds no dependency of its own. The module documentation of
  `population_stages` and `bayesian_progress` now holds compiled examples; the stage example writes the frames with
  `animation::write_frame_sequence`. Result signal: none.

### Tutorial 06 dashboard

- A saved run of `tutorial_06_point_optimization` also writes `dashboard.svg`, the Rust counterpart of the DesignOptPy
  lesson's `dashboard.png`. The lesson converts the steepest-descent result with `designopt_point::trajectory`,
  evaluates the objective on 100 by 100 nodes of the bounds, computes the schematic gradient arrow at the start design
  with `finite_difference_gradient`, and draws `point_optimization_results_svg`. It prints the counted grid and
  gradient-probe evaluations, which lie outside the solver counts. A run with `--no-save` builds no figure, so its
  output and cost do not change.
  Superseded by "Tutorials 03, 04, 06, and 07 (P36)": this is now the binary `steepest_descent`.

### Generators of the product-family helpers own their state (breaking)

- The `rng` parameters of `uav_product_family::box_solution_space`, `component_solution_space`, and
  `compensation_study` need a generator type that owns its state (`impl Rng + 'static`). They pass the generator to the
  SSO entry points, which now record a `ChaCha8Rng` start state in `initial_rng_state`. Every caller passes a
  `ChaCha8Rng`, so binaries and results do not change.

### Progress records and archived inputs

- `RunOptions::start` installs the run logger, the `log` backend of the lessons (new dependency `log` 0.4), also with
  `--no-save`. It prints each library progress record at or above the run threshold as `LEVEL target: message`
  and records the line in `Console Output.txt` of every active run, in console order with the `say!` lines.
  Add `RunOptions::log_level` (default `log::LevelFilter::Warn`, the threshold of a DesignOptPy example without
  `logging.basicConfig`). `tutorial_02_box_solution_space`, `tutorial_09_component_solution_space`, and
  `application_uav_seed_search` set `Info`, so their SSO progress appears live. `application_continuous_area_stiffness`
  and `application_uav_product_family` set `Off` with more than one worker, because records from worker threads would
  break the order of their progress blocks. Other lessons now also show and record warnings, such as SSO rollbacks.
  `RunOutput::finish` closes `Console Output.txt`, so later records no longer reach it.
- Add `RunOptions::archive_files` (default empty), `RunOptions::archive_search_folders` (default the current folder),
  and `ARCHIVE_FOLDER` (`Files`). A saved run copies each found input file to `Files/NAME` before it opens
  `Console Output.txt`. An absolute name, a name with `..`, a file outside its search folder, and two names with the
  same case-folded destination are input errors before the run folder exists. A missing file gives the warning record
  `archive file NAME was not found`, and the run continues. A failed copy removes the new run folder.
- Remove `continuous_area_stiffness::format_significant`. The study lines use `designopt_core::format_general`,
  the one shared copy of the `%g` text rule. The study lines do not change: they format finite nonnegative purities
  and measures, where both functions give the same text.

### Bayesian point search without supplied initial rows

- `bayesian_point` accepts an initial design with zero rows and samples all `initial_evaluations` rows. Before, it
  rejected an empty design. The empty design must still have the box width, shape `(0, bounds.dimension())`.
  `initial_evaluations = 0` is now rejected explicitly. Before, the rule of at least one supplied row rejected it.
  Runs with supplied initial rows do not change.

### Named categories in the product-family figures

- The scatter figures of `application_uav_product_family` name their colors in a legend with
  counts (products, box and component assignments, GA runs that reach the best cost), so the
  titles no longer list colors. `tutorial_06_point_optimization` passes `HistoryLine::Straight`.
  Superseded by "Tutorials 03, 04, 06, and 07 (P36)": this is now the binary `steepest_descent`.

### Portable toolchain instructions (documentation)

- The README setup adds `%USERPROFILE%\.cargo\bin`, where the rustup installer puts `cargo`, to `PATH` instead of a
  personal folder. It no longer sets `CARGO_TARGET_DIR`, so Cargo builds into `designoptrs/target`, and it marks the
  repository-local `CARGO_HOME` as optional.
- The `--output` example writes below `RESULTS/my-box`. Local verification output goes to a new `.artifacts` folder
  named after the current time, instead of a fixed dated `.artifacts` folder.
  Binaries and results do not change.

### Figure colors for the light SVG theme

- The figures of `application_continuous_area_stiffness` and `application_uav_product_family` use
  the shared color roles of `designopt_plotting::style`: item colors for methods and products
  (the fifth product is dark grey), green only for the best GA cost, and a dashed line for the box
  reference method. White nodes, which were invisible on the white background, are dark grey; the
  load arrow is purple instead of the red of bad designs.

### Binaries save their results and show their figures (breaking)

- A plain run of every binary now saves its results. It creates the run folder `RESULTS/NAME/YYYY-MM-DD_HH-MM-SS`
  below the current folder, where `NAME` is the binary name, and prints `Run folder: PATH` first. The time is UTC, and a
  folder that exists already receives the suffix `_001`, `_002`, and so on, as in DesignOptPy. `Console Output.txt` in
  the run folder records each console line of the run. Before, a plain run wrote no file.
- A binary with figures saves its SVG files in the run folder. At the end, it writes `index.html`, the figure index of
  every SVG file below the run folder with relative links, and opens it once in the default viewer without waiting.
  A viewer that does not start prints a note and does not fail the run. A binary without figures saves only
  `Console Output.txt` and opens nothing.
- New options: `--no-save` (every binary) writes no file and therefore opens nothing. `--no-show` (binaries with figures)
  saves the run folder and `index.html` but does not open the viewer. `--output DIRECTORY` (every binary) now names the
  parent of the run folder instead of the folder of the SVG files (breaking). `--no-save` and `--output` exclude each
  other, and each can appear only once. `--diagnostics` is unchanged. An option that a binary does not use is an input
  error, so the binaries without figures reject `--no-show`. They now accept `--output`. Before, the text-only lessons
  that read `LessonOptions` rejected it.
- Binaries with figures: `tutorial_02_box_solution_space`, `tutorial_03_surrogate_model`, `tutorial_06_point_optimization`,
  `tutorial_09_component_solution_space`, `learning_response_boundary`, `bayesian_point_optimization`,
  `application_bead_descent`, `application_continuous_area_stiffness`, `application_crash`, `application_crash_workbook`,
  `application_product_family`, `application_truss`, `application_uav_product_family`, `application_xray`, and
  `application_xray_stored_data`. The other 13 binaries are text only.
- Command words are read before the run folder is created, so an unknown option creates no folder. The help and usage
  texts print before a run starts, so the record does not contain them. The error message of a failed run is not
  recorded either. A run that fails after its folder exists keeps the recorded lines and writes no figure index.
- New library interface: `Capabilities` (the `diagnostics` and `figures` options of a binary), `RunOptions` (reads the
  options and creates no file; `start` creates the run folder), `RunOutput` (`say`, `write_svg`, `folder`, `diagnostics`,
  `shows_figures`, and `finish`, which writes and opens the figure index), the `say!` macro, and `CONSOLE_OUTPUT_FILE`.
  `LessonOptions` is removed (breaking). Use `RunOptions` and `RunOutput`.
- Package metadata: `binary_default_arguments = ["--no-save"]`. The qualification behavior group passes `--no-save` to
  every executed binary before its own `binary_arguments`, so `application_continuous_area_stiffness` runs with
  `--no-save --fast-first-run`. The group still requires that such a run writes no file and needs no interaction.
- This entry supersedes the statement "A default run still writes no file" of "Default runs use the study
  configuration" and the rule "Lessons without a plot reject `--output`" of "Rust audit remediation: examples".
- `inspect_optimization_decisions`, `data_to_model_to_solution_space`, and `truss_movable_nodes` read their command words
  and reject unknown ones with an input error. Before, they ignored all command words.
- `population_search`: `--inertia`, `--cognitive`, `--social`, and `--velocity-bound` must be finite nonnegative numbers.
  The binary checks this while it reads the options, so invalid input creates no folder and runs no search. Before, a
  value such as `--inertia -1` failed only inside the particle swarm, after the genetic algorithm and differential
  evolution had run. The error texts changed.
- `bayesian_point_optimization`: the unknown-argument message lists the accepted run options. `--acquisition-starts 0`
  is still an input error, and it now creates no folder.
- `tutorial_06_point_optimization`: a saved run retains the steepest-descent history that its figure needs, as a run with
  `--output` did before. Saved runs and `--no-save` runs print the same result lines, except the elapsed time.
  Superseded by "Tutorials 03, 04, 06, and 07 (P36)": this is now the binary `steepest_descent`.
- `application_crash_workbook`: `--headless` is removed (breaking); it is now an unknown flag. A plain run is the former
  headless run plus the save: the X-Ray bundle goes into the `xray_crash_workbook` subfolder of the run folder. Before,
  `--output DIRECTORY` was the bundle folder and refused `--gui`. With the `gui` feature, `--gui` now computes and saves
  the run, including the figure index. It then opens the native window on the committed projections instead of the
  index, so the window does not compute them again. `--gui --no-show` is an input error. Without the `gui` feature, `--gui` is refused while the options are
  read, so no folder is created.
- `application_xray` exports its bundle into the `xray_crash` subfolder of the run folder.
  `application_xray_stored_data` exports into the `xray_stored_data` subfolder; before, `--output` was the bundle folder.
  Its unknown-option message lists the accepted options.
- `application_continuous_area_stiffness`: the run folder is `DIRECTORY/application_continuous_area_stiffness/TIMESTAMP`
  below the `--output` parent; before, `--output` was the run folder itself. A saved run writes the case figures by
  default, as `--output` did before; `--case-figures` and `--no-case-figures` are unchanged. Each saved SVG file now
  prints an `SVG:` line, also each case figure. `Summary.csv` stays in the run folder.
- `application_uav_product_family` accepts `--no-show`, `--no-save`, and `--output DIRECTORY` after the catalogue folder.
  In a saved run, its second start line now ends with "Figures and the console record go to the run folder." instead of
  "Figures go to the output folder.".
  `application_uav_seed_search` accepts `--no-save` or `--output DIRECTORY` before or after the catalogue folder. It
  reads the catalogues before it creates the run folder, so its first recorded line is now "Read the five caller-owned
  component catalogue boundaries from FOLDER." instead of "Reading the five caller-owned component catalogue boundaries.".
- Numerical results, result signals, seeds, and default study sizes do not change.
- The README run-time table was measured again, with `--no-show` for the binaries with figures and without options for
  the others, so each timed run saved its run folder and opened no viewer. Several multiples changed against the
  earlier table, for example the UAV fast first run (about 130 instead of 350 release multiples).

### Performance work from the audit of 2026-11-11

These changes implement findings of the read-only performance audit of DesignOptRs. Entries marked "result signal" change a counter, a record, a status, or a seeded result; all other entries keep every output bit-identical.

- Bayesian point search: new option `BayesianPointOptions::warm_start_hyperparameters` (default false). Each refit then starts each output's hyperparameter search at that output's previous fitted values, and the outputs are fitted one at a time. Tradeoff: fewer likelihood evaluations (7099 to 4871 on the problem of `bayesian_point_optimization`), but the search can stay near the previous optimum, so models, selected designs and work counts can change.
- Beam point recipe: with `reuse_last_design`, a request whose height equals a response retained by `minimize_beam_mass` now reuses it after the last-design check (result signal: `BeamPointWork::physical_rows` falls and `cache_hits` rises, 70/46 to 54/54 in `application_beam_point`, where other changes of this release also remove 8 of the 116 solver requests; solver results are unchanged). Standalone `BeamPointModel` calls still reuse only the last design.
- UAV seed repair: new option `SeedRepairOptions::reuse_repeated_designs` (default false; enable it only for a deterministic evaluator). It reuses the deficits of every bit-equal repeated design of one repair. `UavStudyOptions::default()` and `application_uav_seed_search` enable it (result signal: `SeedRepair::model_evaluations` falls from about 60 to about 35 rows per SQP iteration, 6397 to 3488 rows on the five stored starts; repaired designs are bit-identical).
- The UAV variant evaluator and the beam point model prepare their deficit conversions once, at construction (`PreparedDeficitConversion`). Results are bit-identical. A policy error now surfaces when the evaluator or model is built.
- `two_bar_continuous_area_stiffness` builds the support and quadrature grids once per bar for all rows and computes each node's `1/(E*A)` once. Results are bit-identical.
- `AssignmentCostSearch` reuses the observation of any of the last `2n+2` distinct designs, not only the last one (result signal: family objective and constraint evaluations, classification cells and continuous-search histories fall, by 17 to 43 percent of the objective evaluations in a box-family measurement; without an allowance, designs and costs are unchanged; with a finite allowance, as in `fast_first_run`, the search continues further and can return cheaper designs, for example the fast-first-run component costs of the motor and the frame).
- `bayesian_point_optimization` accepts `--acquisition-starts N` (default 100, the module default) and states in its header the predicted-row cost of the start count (about 37 rows per start and round, at least 19) and the tradeoff of fewer starts.
- `data_to_model_to_solution_space` reads the optional cross-validation model. Behavior is unchanged.
- The crash registry declares limit-independent measures.
- UAV product evaluators and the step 7 independent searches use `QuadrotorModel`. Results and model-row counts are unchanged; repeated hull classifications are skipped.
- UAV product family: one random stream per product in step 2 (result signal, breaking). In every run, product `p` draws from `item_stream(random_seed, p)` (`product_stream`) for its box search and then its component search. Steps 3 to 5 and the seed and A-space searches of step 4 use the study stream `item_stream(random_seed, 2^32)` (`study_stream`). Formerly one stream `ChaCha8Rng::seed_from_u64(random_seed)` served every step in step order. The seeded regions, measures, statuses, family costs, heuristic groupings and cost differences of the default and fast studies change once; the first product keeps its results. In the fast first run with the DesignOptPy catalogue, the component family moves from +6.1687 % to -1.7336 % against the independent designs, and the Spot-sprayer box search stops with `IterationLimit` instead of `ConsolidationComplete`.
- New option `UavStudyOptions::workers` (`WorkerCount`, default `WorkerCount::ONE`) and the flag `--threads N` of `application_uav_product_family` (default 1). It runs the products of steps 2 and 7 and the GA runs of step 6 on up to N scoped threads. Results do not depend on N. With one worker, each progress line prints as it occurs. With more workers, the lines of one product or run print together when it and every earlier one have ended, and printed times include the wait for a processor. Fast first run, release build: median 22.6 s with one thread and 8.1 s with four.
- New step 2 function `solution_spaces` with `SolutionSpaceStep` and `ProductSolutionSpaces` (box result, planar component regions, printed component signals); the binary calls it. New free functions `product_stream`, `study_stream` and `metaheuristic_stream`.
- `component_solution_space` takes the component SSO settings and the planar region settings instead of `UavStudyOptions` (breaking).
- New module `progress_blocks` with `map_with_progress`. It is an opt-in parallel loop that prints the progress block of each item in item order when the item ends, and returns the first error of the item order.
- UAV step 7: with `UavStudyOptions::workers` above one, `independent_designs` searches the products on scoped threads. Results, the component totals (added in product order) and the progress text stay the same. The line of a product prints when that product and every earlier product have ended.
- UAV step 6: one random stream per GA run (result signal, breaking). Run `k` (component order, then run order) draws from `item_stream(random_seed, 2^33 + k)` (`metaheuristic_stream`) in every run. `metaheuristic_study` no longer takes a generator. GA costs, ranks, hit counts and the metaheuristic start of step 7 change once. With one worker, the component regions can be of every kind. With `UavStudyOptions::workers` above one, the runs execute on scoped threads with the same results; the component regions must then be native (box, convex hull, planar or corner removal), and a dynamic region is an input error. Run times (`elapsed_seconds`, `runtime_summary`) then include the wait for a processor, so compare them only within one worker count.
- Added `UavStudyOptions::share_metaheuristic_assignments` (default false) and the `--share-ga-assignments` flag of `application_uav_product_family`. With it, step 6 runs the GA runs of each component in one shared call. The GA choices, designs, and costs stay the same, but later runs are faster, so the run times no longer describe independent runs. It is an input error with more than one worker. `AssignmentCostSearch` declares `FamilyContinuousOptimizer::is_repeatable`, which the shared call requires.
- UAV step 6 stream layout (result signal: seeded GA results of the frame, ESC, battery and propeller change against the previous layout; the motor keeps its streams): GA run `r` of component `c` uses ChaCha8 stream 2^33 + c*2^32 + r (`metaheuristic_stream(random_seed, component, run)`, new signature), so a run keeps its stream when `--metaheuristic-runs` changes. Before, run k was counted over all runs of the step (2^33 + k).
- `UavStudyOptions::validate` rejects `number_metaheuristic_runs` above 2^32 with an InvalidInput error.
- The documented commands of application_uav_seed_search, application_xray_stored_data and bayesian_point_optimization use `cargo run --release`.
- UAV step 6 with more than one worker and a dynamic region now gives the error text '... a dynamic region can hold callbacks that run only on their owner thread, so use one worker'. It was '... a dynamic region cannot cross threads, so use one worker'. The status (InvalidInput) is unchanged.
- Continuous-area study: new option ContinuousAreaStudyOptions::workers (default WorkerCount::ONE, the serial loop) and binary flag --threads N (default 1). One work item is one method of one run; with more workers the items run on scoped threads.
- Every method keeps its complete BoxOptimizationResult or ComponentOptimizationResult for every worker count. Regions, measures, statuses, counters, iteration records, validations, figures, Summary.csv (apart from seconds) and printed lines are the same as with one thread.
- With more threads, the lines of a method print when it and every earlier method have ended, and the run line follows the last method of its run. A progress-callback error stops the study at the same event with the same error.
- Each method now builds its own (stateless) evaluator; results are unchanged.
- ContinuousAreaProgress::Run::seconds is now the sum of the seconds of the methods of the run. Before, it was the wall-clock time of the run.
- New progress_blocks::for_each_with_progress and ProgressEvent: an ordered parallel loop with a fallible callback. map_with_progress is built on it, with unchanged behavior.
- Shared with EXA-16: one entry for ContinuousAreaStudyOptions::workers and --threads N, which also runs the cases (runs) of the batch in parallel.

### UAV product family: compensation step, faster component searches (result signal, breaking)

- Step 4 is available as an option (`UavStudyOptions::use_compensation`, default false; `--compensation`), with
  `compensation_seed_maximum_attempts` (default ten per searched coordinate), `compensation_maximum_evaluations` (3000), and
  `recovery_maximum_evaluations` (1000). `compensation_study` grows A-space regions of the shared motor, frame, controller,
  and battery, in which a propeller (B-space) search evaluates each sample, searches their family, fixes the cheapest shared
  design of each product, finds a qualified propeller start (or a recovery that keeps the shared coordinates), grows the
  propeller regions, and searches their family. The cost summary and the independent-design starts gain the compensation family.
- `component_solution_space` takes the component layout, and `component_family_design` takes the list of components (breaking).
- `AssignmentCostSearch` no longer keeps its own allowance reserve; the family search of `designopt-sso` now reserves the checks.
- The planar redundancy proofs of `designopt-regions` now use constraint generation, so the component searches of the study
  no longer slow down with the iteration count. Three of four measured searches kept bit-identical regions; see the
  `designopt-regions` changelog for the fourth.

### UAV product family: the seven-step study and two new requirements (result signal, breaking)

- `uav_problem` changes two requirements: racer speed at least 60 m/s (formerly 75) and surveyor hover time at least
  50 min (formerly 90). The table equals the DesignOptPy table. `UavProblem` gains `number_units`,
  `economies_of_scale_factor` (-0.01), and `complexity_cost` (3.5e6). Seeds, regions, and all costs change.
- New module `uav_product_family`: `qualify_seeds` (step 1), `box_solution_space` and `component_solution_space` (step 2),
  `box_family_design` and `component_family_design` (step 3), `commonality_heuristic` (step 5), `metaheuristic_study`
  (step 6), `independent_designs` (step 7), and `cost_summary`. `UavStudyOptions::default()` is the full study (300 + 300
  iterations, 300 samples, growth rate 0.01, target 0.8, padding 1000 to 10000, five GA runs, 100000 rows per independent
  search); `fast_first_run()` gives small budgets. `AssignmentCostSearch` runs constrained pattern search and an SQP
  refinement with an inward back-off. `hull_rows` adds a small outward move to the facet rows, so every design that passes
  the hull check meets them and the emptiness certificate of the linear-program test stays valid.
- `application_uav_product_family` runs steps 1, 2, 3, 5, 6, and 7 and the cost summary, prints the evidence of each step,
  and with `--output DIRECTORY` writes SVG figures per component. The step-4 solution-compensation study runs with
  `--compensation` (off by default).
  The former options `--iterations`, `--pattern-limit`, and `--shared-evaluations` are removed (breaking).
- Root cause of the racer `NoValidSample`: the example ran the generic box budget (initial growth rate 0.1, 100 samples,
  40 iterations). From the zero-volume seed box, the first growth steps rolled back, the rate collapsed, and a consolidation
  batch without a valid design stopped the search. The seed, the model, and the speed cap were not the cause.
- A cost search with a finite allowance keeps two evaluations for the final checks of the family search. Without them,
  a search that used the whole allowance left the assignment without a checked design.

### Default runs use the study configuration (result signal)

- A command without options now runs the configuration of its lesson or study, so the default run shows the method working.
  Tests pass their own small budgets explicitly. Every changed default changes the counts, measures, and termination
  reasons of the default run, and it costs more. The README gives a relative run-time table and a fast first run.
- A default run still writes no file. The qualification behavior group runs every featureless binary without arguments
  and requires that it writes no file. `--output DIRECTORY` stays the opt-in record of a lesson with plots.
  Superseded by "Binaries save their results and show their figures": a default run now saves, and the group passes `--no-save`.
- The continuous-area study is a batch (breaking). `run_continuous_area_study` returns a `ContinuousAreaStudy` with one
  `ContinuousAreaRun` per division count, sample count, and seed; `ContinuousAreaSearch.method` is a `ContinuousAreaMethod`,
  and `elapsed_seconds` covers the search and its validation. `ContinuousAreaStudyOptions::default()` is the full study:
  division counts 1 to 4 (formerly one count, 1), sample counts 100 to 500 in steps of 100 (32), seed 4, 50 fixed
  iterations per phase (2), 1000 to 10000 padding rows, 1000 integration points (50), 1000 validation draws (64), and
  1000 drawn trusses per area figure. New fields: `seeds`, `divisions`, `sample_counts`, `bar_lengths`, `young_moduli`,
  `area_bounds`, `stiffness_lower_factor`, `stiffness_upper_factor`, `methods`, `growth_rate`, `minimum_padding`,
  `maximum_padding`, `random_truss_count`, and `iteration_log`. `ContinuousAreaStudyOptions::fast_first_run()` gives small
  budgets. The searches use selected policies: adaptive growth with a target accepted fraction of 0.8 (library default
  0.7), one trimming pass (full or reduced) in ascending score order (both orders), the advanced shape construction in
  both phases, measure estimates from twice the definition rows (10), and a corner redundancy proof at every 20th
  cut-adding update (10). Tradeoff: the single pass and the cadence 20 do less work and can return other regions, and the
  factor 2 gives noisier measure estimates. The 50 iterations per phase are a time choice: with 4 divisions and 500
  samples, 200 iterations took about 3 times as long and gave smaller regions with higher validation purity (corner
  removal 0.995 against 0.990). `run_continuous_area_study_with_progress` reports the iteration records and
  each completed run; `run_summary_lines`, `summary_table`, `normalized_measure_plots`, `area_distribution_plot`, and
  `case_comparison_plots` are new. `application_continuous_area_stiffness` prints each run with one line per method
  (normalized measure, termination reason, validation purity), accepts `--fast-first-run` and list options, and with
  `--output DIRECTORY` writes the SVG figures and `Summary.csv`. The default study is very long in the debug build, so the
  qualification behavior group runs this binary with `--fast-first-run` (package metadata `binary_arguments`).
- `application_uav_product_family` runs the full product-family design study (see the next section). Its earlier default,
  the generic box SSO budget, ended the racer box search with `NoValidSample` under the new requirements.
- Tutorial 09 uses the lesson budget of the DesignOptPy component tutorial: 100 model rows per iteration (formerly 24),
  five growth and three consolidation iterations (eight and two), and the library measure settings (formerly 256 ranking rows).
  The returned product measure moves closer to the analytic value 2.
- `global_compensation` keeps its configuration: its declared four-member population spans both physical basins, and the
  default run finds a valid design in the second basin, so its budget is the lesson configuration.

### UAV product family: component commonality with catalogue hulls (result signal)

- The commonality step compares the product boxes one catalogue component at a time (motor, frame, controller, battery,
  propeller). Before, it passed no component columns, so `box_commonality` decided each pattern in single coordinates,
  and the example read only the result of the first coordinate.
- For each largest group of products whose boxes overlap in a component, the example searches one shared component design.
  Each candidate is checked against the component catalogue hull, and the linear-program test receives the hull facets as
  rows (`physical_linear_rows`). Before, the search looked for one full design inside all five boxes without a physical check.
- Each witness is checked independently with the model of every product in its group, at the box center with and without the
  shared component. With the DesignOptPy quadrotor catalogue, the default run finds a controller design that Indoor and
  Surveyor share, and every check passes.
- The step-2 description no longer says that the box grows around the seed. The box starts at the seed, and growth and
  trimming can move it away.

### Crash box from a bad start, with the exact good share (result signal)

- `application_crash` starts at `[4.05e5, 4.05e5] N`, the tip of the good triangle rounded down. This start absorbs 360 J too
  little, so it is a bad design, and the box grows from that corner. Before, it started at the good interior design
  `[350e3, 500e3] N`. The default box changes.
- New `crash_xray::good_area_fraction`: the exact share of a two-force box that holds good designs, by convex polygon clipping,
  or `None` for a box without area. The example prints the box area relative to the largest analytic good box (102.7 percent)
  and the exact good share, the purity of the box (99.90 percent). The sampled purity stays as independent evidence.

### Crash workbook monitor option

- `application_crash_workbook` accepts `--monitor N`, which replaces the workbook display monitor for one run, and
  `crash_xray::apply_monitor_override` applies it. No option keeps the workbook value. Zero is an input error.
  When a window opens, an ordinal above the monitor count selects the last monitor. No numerical result changes.

### Population search swarm settings

- `population_search` accepts `--inertia`, `--cognitive`, `--social`, and `--velocity-bound` for the particle swarm, with the
  library defaults. It prints the order-2 (mean-square) stability limit `24*(1 - w^2)/(7 - 5*w)` of `c1 + c2`, and the file
  explains the stability theory and an unstable exercise setting. Default results do not change.
- The lesson keeps the library velocity bound 0.2. Over seeds 1 to 30 at the lesson budget, the bound 0.125 gave a lower
  median objective error (8.9e-5 against 1.2e-4) but a lower error on only 15 of the 30 seeds.

### Validation draws inside each region (result signal)

- The continuous-area study and the data-to-model binary use the purity estimator that draws inside each region.
  Every method gets all its validation draws. Printed purities and the validation records change. The study no longer builds
  a product of component sampling boxes, and its progress line no longer prints an in-region count.

### UAV seed repair

- `repair_seed` now uses damped BFGS curvature and Armijo backtracking with sufficient-decrease fraction 1e-4.
  `SeedRepairOptions` gains `line_search`. SciPy SLSQP uses the same kinds of step.
  With the quadrotor catalogue data, all five stored starts now qualify. Before, none qualified.
  Shared SQP defaults do not change.

### Rust audit remediation: examples

- Add `application_xray_stored_data` (default 50000 rows), `data_to_model_to_solution_space`, `inspect_optimization_decisions`,
  `population_search`, `truss_movable_nodes`, and `application_uav_product_family` (needs `catalogue-io` and a caller-owned catalogue folder).
  Left out as low relevance: the hollow-sphere geometry examples, the benchmark visualization
  examples, the two-variable car-crash score and point demos, and the truss bar-properties example (the two-ellipse examples
  were added later; see "Two-ellipse requirement spaces").
- Tutorial 06 teaches steepest descent with a line search, as the Python lesson does.
  Superseded by "Tutorials 03, 04, 06, and 07 (P36)": tutorial 06 now compares distance and performance-score
  minimization, and the steepest-descent lesson is the binary `steepest_descent`.
- `LessonOptions::from_env_for` admits only the options that a lesson uses. Lessons without a plot reject `--output`.
  Superseded by "Binaries save their results and show their figures": `RunOptions` replaces `LessonOptions` with the same
  rule, and every binary accepts `--output`.
- Tutorial 09 no longer checks a termination value that rejection sampling cannot return. Exhausted sampling raises an error.
- The UAV seed example takes its default constraint tolerance from `DEFAULT_CONSTRAINT_TOLERANCE`.

- Rename the analytic crash helper and record to `car_crash_good_geometry` and `CrashGoodGeometry`.
  Their region satisfies performance requirements; the model has no physical feasibility requirement.
  Remove the derived center seed. Callers choose their initial design independently.
  Preserve the force polygon and largest-box arithmetic.

### Observations and engineering applications

- Retain exact Bayesian selected-observation identity, optional newest-row fitting windows, productive model evidence,
  and requested fresh final qualification. Preserve historical best-feasible observations separately.
- Default point Bayesian searches to 100 acquisition starts with a fixed squared-exponential/constant GP family.
- Aggregate likelihood work and recovery counts from per-output GP diagnostics; preserve each output's optimizer and failure evidence.
- Add PCHIP continuous-area bar stiffness, explicit trapezoidal compliance, and independent validation studies.
- Add signed stable cycloid endpoint errors and analytic crash-region inscribed boxes.
- Add UAV seed qualification and native SQP repair with caller-owned catalogue data.
  Independently verify original deficits and bounds; do not infer acceptance from solver success.

## 2026-10-22

- Use explicit optional phase counts in the component tutorial after automatic phase planning was added.
- Explain the default sequential quadratic programming search in the compensation tutorial.
- Report unavailable component product measures explicitly when the initial geometry work limit prevents measurement.
- Add a public mapped beam mass recipe with explicit response selection, fixed residual scales, separate physical work, and optional deterministic response reuse.
- Plot the point tutorial's retained objective history against actual iteration coordinates, preserving record gaps.
- The global compensation example explicitly selects physical-violation recovery for initial and final evidence ranking.
- Add a native Bayesian point workflow with observed feasible incumbents and separate physical, fitting, and acquisition budgets.
- Retain optional fitting evidence and always report actual likelihood work and reduced-model fallback counts.
- Add an explicit native differential-evolution compensation adapter with optional local polishing, typed leaf-work limits, and owned witnesses.
- Package the shipped crash workbook and register its actual native evaluator in a headless default launcher. Keep desktop support optional.
- Declare the headless no-argument runtime contract in package metadata, including when optional desktop support is available.
- Add frictionless bead functional design, exact linear-segment time, cycloid endpoint solving, and independent refinement checks.

- Add native Rust tutorials for mapping, requirements, sampling, box and component solution spaces, and point optimization.
- Add native surrogate validation, multi-fidelity correction, compensation, batch sampling, and sequential boundary learning lessons.
- Add truss, constant-force crash, product-family, and X-Ray application examples.
- Add optional diagnostic retention and native SVG exports without a display.
- Document numerical domains, physical units, work limits, result signals, and known analytic references.

## Former `designopt-applications` crate

The quadrotor model was the crate `designopt-applications` until it became the module `applications` of this
crate. Its changelog follows, one heading level lower.

### Unreleased (`designopt-applications`)

#### Frame price constant (result signal)

- **Result signal:** `frame_cost` prices a frame with `2.7722*size^2 + 18.855` (formerly `+ 18.553`, the refit constant
  with two digits exchanged; least squares on the 45 supplier frame rows gives `2.77223905*size^2 + 18.85525296`, and the
  constant keeps the five significant digits of the slope). Every frame costs 0.302 more: a 5-inch frame costs 88.16
  (formerly 87.858). The frame cost column of `drone_individual_design_model` rises by `0.302*N^(1+e)` for `N` aircraft
  and the economies-of-scale exponent `e`. Performance, physical feasibility, and catalogue scores do not change. The
  rustdoc now states that the fit has a squared size term and a constant term, and no linear term. DesignOptPy
  `quadrotor_uav.frame_cost` uses the same constant.

#### Bundled quadrotor catalogue

- Add `bundled_quadrotor_catalogues()` and the bundled catalogue `data/quadrotor_catalogues`: the five component facet
  files (40, 6, 10, 26, and 32 facets), byte for byte the DesignOptPy catalogue files, with a `README.md` on their format,
  units, source, and license (MIT OR Apache-2.0). The function embeds the files at compile time, reads no file at
  run time, and needs no feature. Its result equals `load_quadrotor_catalogues` on a folder with the same files. Formerly the
  crate bundled no catalogue, and every evaluation needed caller files. Result signal: none.
- `catalogue_csv_header` and `catalogue_hull_from_csv_records` no longer need the `catalogue-io` feature. They read records,
  not files; their paths and behavior do not change.
- The example `quadrotor_catalogue` takes its folder argument as optional. Without it, the example uses the bundled
  catalogue and prints `Using the bundled quadrotor catalogue.`

#### Performance work from the audit of 2026-11-11

These changes implement findings of the read-only performance audit of DesignOptRs. Entries marked "result signal" change a counter, a record, a status, or a seeded result; all other entries keep every output bit-identical.

- Format the component cost error label only when a cost is not positive and finite. Results are unchanged.
- Add `QuadrotorModel` (`new`, `config`, `evaluate`, `evaluate_fleet`), a quadrotor model bound to one configuration, catalogue set, and options. It returns the results of `quadrotor_uav_model_with_options` and `drone_individual_design_model_with_options`, and reuses the catalogue score of a component block that equals the previous row's block or the last block of the previous call. `evaluate_fleet` requires the bound payload and voltage.

#### Catalogue rounding allowance grows with the coordinate count

- `CatalogueTolerance::LocalRoundoff` subtracts `max(10, d + 2)` floating-point spacings at the local projection scale, for `d`
  facet coordinates (formerly 10). The factor follows the forward rounding bound of a `d`-term projection. Every quadrotor
  catalogue has at most 8 coordinates, so its labels do not change.

#### Quadrotor speed and energy

- Add positive finite configurable battery voltage, defaulting to 24 V, and forward it through fleet configuration.
- Use the minimum of torque-limited speed and Kv*voltage/60 before thrust and hover decisions.
  Compute battery energy from charge times configured voltage.
- Always retain compact torque/voltage/accepted-speed diagnostics.
  Keep detailed timing and catalogue evidence optional.

### 0.1.0 — 2026-10-22 (`designopt-applications`)

- Add native 13-variable, five-response quadrotor physics in the source component units.
- Preserve conditional ideal hover duration and return explicit thrust-support labels.
- Add empirical motor, frame, controller, battery, and propeller cost functions with source attribution.
- Add fleet component quantities and economies-of-scale costs without altering physical responses or catalogue scores.
- Add validated caller-provided facet points and inward normals with unchanged plane locations and normal scaling.
- Match local ten-spacing projection allowances and expose an explicit absolute-tolerance option.
- Add optional native convex-hull fitting from caller-provided point arrays using `designopt-regions`.
- Add optional bounded loading of five CSV catalogue facet files through `designopt-io`, with exact header and value checks.
- Add optional timing, counts, boundary origins, physical intermediates, and fleet scaling diagnostics.
- Reject malformed data and unrepresentable derived values without inventing feasible results.
- Add source-formula tests and a native example requiring an explicit caller-owned catalogue folder.
- Add a quadrotor component catalogue as five CSV facet files in `data/quadrotor_catalogues`. No loader uses it by default.
