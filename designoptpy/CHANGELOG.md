# Changelog

## Unreleased

First-release summary. No version of the `designoptpy` umbrella has been released yet.
This file covers the umbrella distribution, the examples, and the workspace tooling.
Each component distribution and the X-Ray application has its own changelog:
[core](packages/designoptpy-core/CHANGELOG.md), [point](packages/designoptpy-point/CHANGELOG.md),
[surrogate](packages/designoptpy-surrogate/CHANGELOG.md), [SSO](packages/designoptpy-sso/CHANGELOG.md),
[truss](packages/designoptpy-truss/CHANGELOG.md), and [X-Ray](apps/designoptpy-xray/CHANGELOG.md).

- **Breaking:** the workspace is DesignOptPy. The umbrella distribution is `designoptpy`, the component distributions are
  `designoptpy-core`, `designoptpy-point`, `designoptpy-surrogate`, `designoptpy-sso`, and `designoptpy-truss`, the application is
  `designoptpy-xray`, and the import namespace is `designoptpy`. Before, they were `designopt`, `designopt-*`, and `designopt`.
  No alias keeps the old names. The component folders are `packages/designoptpy-*` and `apps/designoptpy-xray`.
- The examples parse their choice options (methods, studies, model types, figure formats, and similar run keywords) under
  the choice-name rule of `designoptpy.core.choices`: ASCII letter case and `_` against `-` do not count, and nothing else
  changes. A spelling that an example accepted before gives the same run.
- Examples: every saved figure goes through `designoptpy.core.plotting.save_figure` or `save_print_figure`, so a run folder
  holds PNG files at 200 dots per inch (before 100 or 150) and an editable figure file `<name>.pickle.gz` beside each figure;
  `designoptpy.core.plotting.load_figure` opens it again. Example figures use the shared shapes of `figure_size`: golden
  landscapes for histories and plots over one coordinate, 4.8-inch squares for three-dimensional views and views with equal
  axis scales (also the three-dimensional views of the centimeter-sized studies), and their own sizes for grids, side-by-side
  panels, truss drawings, and three-dimensional views with a legend beside them. Square three-dimensional views have at most five ticks per axis, so their tick labels do not
  overlap. The UAV text rule keeps its form, `12 * min(W / 6.4, H / 3.955)` points, because the default cost figure is now
  6.4 by 3.955 inches. The tutorial 02 measure note takes the free place of the measure view. Tradeoff: the full example run
  writes about twice the PNG bytes and about 0.24 GB of figure files.
- Examples: saved images show the whole figure, so they have its shape (a landscape is 1280 by 791 pixels, a square 960 by 960).
  To keep text inside the canvas, the legends of square figures have fewer columns, long titles take two or three lines, square
  three-dimensional views draw a smaller box (`zoom` 0.8 or 0.85), and the figures of `continuous_area_stiffness.py`
  and the two-variable projection of `visualize_benchmark_functions.py` use the constrained layout. The color gallery, the
  results grid and the snapshot figures of the surrogate benchmark, and the movable-node truss drawings keep their own sizes
  and a cut to the drawn content (`crop=True`).
- Examples: the run distributions of the drone product-family study have golden landscape panels, 4.0 by 2.472 inches each
  (before 4.0 by 4.0). The new field `UavFigureOptions.pickle_file` (default `True`) adds the editable figure file
  `<name>.pickle.gz` of each saved figure; `False` leaves it out. `UavFigureOptions.formats` selects the image files only, so
  `formats=("png",)` writes two files per figure unless `pickle_file=False`.
- Umbrella: `designoptpy` contains no code of its own. It installs `designoptpy-core[all]`, `designoptpy-point[all]`,
  `designoptpy-surrogate`, `designoptpy-sso`, `designoptpy-truss`, and `designoptpy-xray`. It declares no extras.
- Stability labels: each public item of the five library distributions is Stable, Not yet in DesignOptRs, or Python only.
  An unmarked public item is stable: DesignOptRs has a counterpart, and both implementations change it together.
  An item without a complete DesignOptRs counterpart is marked Not yet in DesignOptRs; its contract can change in
  DesignOptPy alone until a promotion. A SciPy, scikit-learn, or SymPy adapter whose role DesignOptRs fills with a native
  algorithm is marked Python only; it gets no counterpart, and its marker names the native algorithm. The label says
  nothing about maturity: the same quality rules apply to every item. The marker is a paragraph that starts with
  `Not yet in DesignOptRs:` or `Python only:` directly after the docstring summary line and in the README section that
  documents the item. The README section "Stability labels" defines the labels, their promises to a caller, and their
  scope, and the `CONTRIBUTING.md` section "Stability labels and promotion" states who adds and removes a marker.
  The component changelogs name the marked items. Examples, the X-Ray application, and the tooling carry no label.
  Host-language infrastructure names, such as the NumPy aliases, validation predicates, exception classes, typing
  Protocols, and Matplotlib helpers, are outside the labels, because they carry no behavior that DesignOptRs mirrors.
  The SciPy and scikit-learn adapters that a caller selects or passes are Python only: `scipy_minimize` and
  `scipy_differential_evolution` (DesignOptRs uses its native `sqp` and `differential-evolution` solvers), their
  options records, the `solve` values `scipy-minimize` (the DesignOptPy default; the DesignOptRs default is `sqp`) and
  `scipy-differential-evolution`, `SklearnRegressorSurrogate` (the native regression learners of `designopt-surrogate`),
  `hyperparameter_search_surrogate` (the native search of `RegressionFactorySurrogate`), and the SymPy adapter
  `extract_program_coefficients_symbolic` (the numeric `extract_affine_coefficients` and `extract_quadratic_coefficients`
  of `designopt-point`).
  The scikit-learn learner factories and the default inner optimizers `scipy_bounded_optimizer`,
  `scipy_compensation_optimizer`, `scipy_uncertainty_optimizer`, and `scipy_internal_acquisition_optimizer` carry no
  label; DesignOptRs fills each role with a native algorithm, and each docstring names it. Limit: the first labeling
  compared the public names and selected behaviors of both implementations; it does not prove that every unmarked item
  agrees with DesignOptRs in every option and result field.
- Examples (`examples/`, MIT OR Apache-2.0 license, not published): ten numbered tutorials with bounded starting recipes,
  mathematical examples and benchmark studies, and physical applications.
  The applications cover trusses, bars with varying area, a bead slide, car crashes, springs, beams, an X-Ray session,
  and quadrotor drones.
  The examples have no changelog of their own.
- Examples: the new folder `examples/research_studies/` holds seven research and teaching studies of the SSO mechanics.
  `compensation_evaluation_order.py` draws the visit order of the A-space designs of a solution-compensation evaluator and the
  warm-start link of the next design. `component_ball_volume_fraction.py` computes, in log space, the fraction of a ball that a
  product of equal component balls keeps, for every dimension and component count. `growth_rate_update_factors.py` draws the
  factors of the linear, volume, and conservative volume growth policies over the purity. `candidate_space_geometry.py` draws
  hull growth vectors, corner anchor growth, the score contours of hull, planar, and corner regions, and the effect of the
  trimming order; it reads 30 fixed designs from `research_studies/data/candidate_space_geometry` and defines `FAST_FIRST_RUN`.
  `partial_commonality_score.py` draws the cumulative score of one, two, and three circular product variants.
  `trimming_method_schematics.py` draws planar trimming, preferential-direction cuts, corner removal, and the bounded-hole
  concept in one to three dimensions. `trimming_slack.py` compares planar and corner cut boundaries at several trimming slacks.
  Each script saves PNG figures and `Results.json`, the settings and the printed values, in its run folder.
  The folder is in the mypy files, the import-linter contract, and the standalone script tests.
- **Breaking:** `geometric_models.run` returns a fourth array, the values of the new `geometric_models.dimension_scaled_sphere`
  at three designs, and prints them. Before, it returned three arrays. `dimension_scaled_sphere` returns `|x| - sqrt(n) / 2`,
  the signed radial distance to a sphere whose largest box is the unit-width cube `[-0.5, 0.5]^n` in every dimension `n`,
  an analytical reference for box searches.
- Examples: the drone product-family study (`application_examples/uav_product_family.py`) saves its results. With a run folder it
  writes `Results.json` (preview at its end; a complete run before the figures and again after them) and one checkpoint
  `checkpoint-product-<p>.json` per finished product. The results hold the settings, the stored-design responses, the seeds, the
  step times, the cost summary, and the figure data: the new plain record `UavFigureData` of
  `application_examples/uav_product_family_results.py` with every value that a figure draws (regions as polytopes, assignments,
  metaheuristic summaries, run histories). `draw_family_figures` takes a result or `UavFigureData` and draws only from the figure
  data; the figures do not change. New `redraw_figures(results_file, ...)` and the script option `--redraw RESULTS_FILE` draw a
  saved run again without any search. The redraw reads and checks the whole figure data first, also every length and width
  that a figure relies on (for example one product space per product, and at most five products, one per product color), so a
  malformed file raises `ValueError` with its key path and creates no folder. `grow_solution_spaces` takes `on_product`, called after each finished product.
  `EvaluationSeries` moved to the results module. Before, the study wrote only the console log and the figures, and a figure
  could be drawn only from a live result.
- Examples: new lesson `examples/simple_examples/bayesian_feasibility_search.py` minimizes `(x - 0.5)^2` on `[0, 1]` outside the
  forbidden interval `(0.3, 0.7)` with `BayesianOptions(modeled_feasibility=True)`. Both supplied initial designs are infeasible, so
  the first iteration seeks feasibility (kind `"feasibility"`) and the later ones weight expected improvement by the probability of
  feasibility (`"feasibility_weighted"`). It prints the counters, the best feasible observation beside the analytic optimum, and one
  line per iteration, saves `bayesian_observations.png`, and writes `Results.json`. `--trial-batch-size N` sets the acquisition
  starts per iteration (default 100).
- Examples: ten new lessons teach the numerical tools with fixed inputs and printed reference values. Nine are in
  `examples/simple_examples/` (section "Numerical tool demos" of its README), and one is in `examples/application_examples/`.
  `convex_hull_membership.py` compares facet-normal and linear-programming hull membership, also for a segment without a hull.
  `ellipse_classification.py` classifies Latin-hypercube samples against a rotated ellipse and ellipsoid and compares the inside
  fractions with the exact area and volume ratios. `bounding_box_samples.py` fits strict and relaxed bounding boxes and marks
  boundary and shape-definition samples. `sampling_methods.py` compares random, Latin-hypercube, hit-and-run, and full factorial
  samples on three regions. `runge_kutta_oscillator.py` compares Runge-Kutta methods with the analytic oscillator and shows the
  energy growth of Forward Euler. `signal_filtering.py` compares Spencer smoothing, low-pass and derivative filters, a chunked
  filter run, and the two time-constant policies. `coefficient_extraction.py` recovers two known polynomials, checks the symbolic
  Hessian `H = 2 Q`, and saves `coefficients.json`. `color_gallery.py` draws every palette and colormap.
  `performance_score_contour.py` maps a grid of two measures to deficits, good/bad labels, and scores.
  `truss_analysis_cases.py` solves five planar and spatial trusses with a hand-statics check and draws their deformation, strain,
  and stress. Every lesson except `coefficient_extraction.py` saves and shows figures and accepts `--no-show`.
- Learning workflows accept `results_folder` for a new timestamped console log and their figures.
  The keyword changes no return value, and no run folder holds copies of source files.
  Box and component tutorials expose their typed search settings and random generators.
  Other lessons expose relevant model, training, calibration, solver, and case settings.
  Tutorial defaults are the lesson configurations, with their analytical problem definitions.
- The default call of every example runs its full example configuration, so it shows the method working.
  Each long study defines `FAST_FIRST_RUN` with small settings, and its script accepts `--fast-first-run`.
  A direct script run and a plain call of an entry function save and show the same output (see the next entry):
  a new `RESULTS/<workflow>/<timestamp>` run folder below the current folder, and the figures or the X-Ray window.
  The examples README lists the run time of each script relative to a reference run, measured with `--no-show`.
  Tests pass their own small budgets, `results_folder=None` or a temporary folder, and `show_figures=False`.
- Documentation: the run-time tables use new measurements of 2026-11-27 and 2026-11-28.
  The examples table states the limits of its run lengths, and module docstrings whose stated run times
  these measurements contradict now give the run length instead.
- **Breaking:** every example saves its results and shows its figures by default.
  Criterion: a person who runs an example sees its results saved and its figures shown. Tests and qualification opt out explicitly.
  - Every entry function takes the keyword-only `results_folder` with the default `"RESULTS"` (formerly `None`).
    It creates a new `<results_folder>/<workflow>/<timestamp>` run folder below the current folder, prints its path first,
    and records `Console Output.txt`. `None` writes no file. The tutorials formerly wrote no file from their scripts.
  - Entry functions with figures or a window also take `show_figures` (default `True`) and `keep_figures` (default `False`).
    After the run folder closes, `show_figures=True` shows the figures and waits until the user closes the windows.
    `keep_figures=True` keeps the figures open after the call: with `show_figures=True`, the windows open without waiting;
    with `show_figures=False`, nothing displays until the caller calls `matplotlib.pyplot.show()`.
    Without `keep_figures`, the call closes its figures before it returns.
    A function draws a figure only when it saves, shows, or keeps it.
    These functions are the `run()` of tutorials 02, 03, 04, 05, 06, 07, 08, and 09, `starting_recipes.run_region`,
    `surrogate_regression.run`, `steepest_descent.run`, `inspect_optimization_decisions.run`,
    the new `visualize_benchmark_functions.run`, `benchmarking_surrogate.run_surrogate_sweep`,
    `benchmarking_solution_compensation_spaces.run_compensation_sweep`, `continuous_area_stiffness.run`,
    `uav_product_family.run`, `xray_session.run`, `xray_stored_data.run`, and the truss studies
    `truss_bar_property_solution_spaces.run`, `truss_movable_node_optimization.run`, and `truss_movable_node_solution_spaces.run`.
  - The windows open only after the run folder closes, because an open run folder holds a process-wide lock on the console streams.
    `Console Output.txt` is then complete before a window opens.
  - Large sets of diagnostic figures, the case figures of the continuous-area, drone product-family, truss element-property,
    and movable-node solution-space studies, the convergence views of the tutorial 02 sphere search and of the tutorial 08
    searches, and the snapshot figures of the surrogate study, are saved and closed at once. They are never shown or kept.
    Only the summary figures are shown or kept.
  - The functions draw and save their figures with pyplot interactive mode off (`with matplotlib.pyplot.ioff():`), and then restore the previous mode.
    After `matplotlib.pyplot.ion()`, for example in IPython with a window backend, no window therefore opens before the show step, and `show_figures=False` opens none.
    A call that fails while it draws or saves closes the summary figures that it created, also in `continuous_area_stiffness.run` and `draw_family_figures`.
  - Every script accepts `--no-save` (no file). The scripts with figures or a window also accept `--no-show` (no window).
    A script rejects an option that it does not use. The scripts keep `--fast-first-run`, `--workers`, and their logging setup.
  - Removed keywords, with no alias: `figure_path` (tutorials 02 and 09, `simple_examples/surrogate_regression.py`, and
    `starting_recipes.run_region`), `figure_folder` (`simple_examples/steepest_descent.py` and `inspect_optimization_decisions.run`),
    `save_directory` and `show` (`xray_session.run` and `xray_stored_data.run`), and the fields `create_figures` and `keep_figures`
    of `UavFamilyOptions`. A lesson saves its figures in the run folder, for example `figure.png`, or `dashboard.png` and
    `line_search.png` in `steepest_descent.py`.
  - Tutorials 02 and 09 and `starting_recipes.run_region` create their figure with `matplotlib.pyplot.figure`, so it can be shown.
    Tutorial 02 also draws the usual SSO convergence views of its search with `plot_box_metrics` (one figure per metric:
    measure, interval widths and bounds, growth rate, purity, evaluations, and time over the iterations). The measure view
    draws the area of the largest square as a reference, and the purity panel draws the target purity. The tutorial saves
    the views in the `metrics` subfolder of the run folder and shows and keeps them with its box figure. Its default
    options also keep the candidate box of every iteration before and after trimming, for the bounds view.
    `inspect_optimization_decisions.run` saves and shows all eight figures: the differential-evolution stage view and seven Bayesian frames.
  - The figures of tutorials 02 and 09 use the shared figure style (`designoptpy.core.plotting.style.figure_style`:
    Computer Modern text and Paul Tol colors with fixed roles: green good, red bad, blue a computed result, grey a
    reference). Tutorial 02 states the purity of the returned box on 10,000 new uniform samples in the box, also in a
    note in its measure view. It draws the box area outside the circle in red with a hatch, which stays distinct in
    grayscale print, and magnifies one corner in an inset, because the samples of the search did not reveal those bad
    designs. Tutorial 09 draws its two component regions side by side, with their definition samples and the disk and
    interval of the analytic product.
  - The figure of `simple_examples/surrogate_regression.py` has two panels. The upper panel shows the training data, the
    true response, both predictions, and the band of two Gaussian-process standard deviations. The lower panel shows each
    prediction minus the true response, with the band about zero, so the small differences between the curves become visible.
  - `continuous_area_stiffness.run` gains `show_figures`. `keep_figures` now keeps the summary figures open and returns them in
    `study.figures`; its default changes from `True` to `False`. `case_figures` is a `bool` with the default `True`
    (formerly `bool | None`, where `None` meant `True` with a run folder): the case figures are saved only with a run folder.
    `ContinuousAreaSettings` and `study.settings` no longer hold `keep_figures`. `study.settings["case_figures"]` records whether
    case figures were saved. `plot_normalized_measures` and `plot_area_distribution` return pyplot figures; close them with `matplotlib.pyplot.close`.
  - `uav_product_family`: `UavFamilyOptions.case_figures` is a `bool` with the default `True` (formerly `bool | None`).
    The case figures are drawn only with a run folder. `UavFamilyResult.figures` holds the summary figures only with `keep_figures=True`.
    A saved run with no figure at all is no longer available; `case_figures=False` saves only the summary figures.
    `draw_family_figures` keeps its signature. With a save folder, `keep_figures=True` now saves the summary figures and returns them open.
    `case_figures=True` without `save_folder` raises `ValueError`. It draws the convergence figures first, with two new progress lines,
    so the open pyplot figures stay below the 20-figure warning of Matplotlib.
  - X-Ray examples: the `XRay-<timestamp>` export folder goes into the run folder, `RESULTS/xray_session/<timestamp>` or
    `RESULTS/xray_stored_data/<timestamp>`, instead of below `RESULTS/XRay` or `RESULTS/XRayStoredData`.
    The run folder also holds the console log and the workbook copy, and for the stored-data example `stored_samples.npz`.
    `XRaySessionResult` and `XRayStoredDataResult` gain the field `controller`: the open window controller with `keep_figures=True`, otherwise `None`.
    A run with `results_folder=None` and `show_figures=False` does not import the X-Ray application or its Qt toolkit.
    That run now derives one child random generator per computation, in the order of the X-Ray controller.
    So every output choice gives the same samples for the same `rng`. Before, it sampled from `rng` directly,
    and its projections differed from those of a saved or shown run with the same seed.
    A failed run keeps its run folder with the console log and the workbook copy, publishes no export, and releases its window.
  - New entry functions: `geometric_models.run` prints and returns the ellipse scores and origin distances of the script.
    `visualize_benchmark_functions.run` prints the statistics table and saves and shows the views of each selected benchmark
    (see the **Breaking:** bullet of the catalogue summaries below). Before, the script printed only the table.
  - The summary prints moved from the script main blocks into the entry functions, so the console log records them.
    The tutorials and the truss, quadrotor, seed-search, sphere, product-family, and data-to-model `run()` functions
    print their results on every call, also with `results_folder=None`.
    `run_compensation_sweep` and `run_surrogate_sweep` print their summary tables on every call (formerly only with a run folder).
    `starting_recipes.run_budget_limited_point` now prints its status, point, objective, budget and convergence flags, and objective row count.
    `xray_stored_data` drops its duplicate `stored rows:` line.
    The numbers do not change.
  - Entry functions check their own inputs before they create the run folder, so such an invalid input creates no folder.
    This covers, for example, `engineering_applications.run`, tutorials 03 and 07, `starting_recipes.run_region`, the benchmark key
    lookups of both benchmark studies (now also in serial mode, before any benchmark runs), the X-Ray workbook and `monitor`, and the
    catalogue facets of `uav_product_family.run` and `uav_seed_search.run`. An input that a library function rejects during the
    run can still leave a run folder with its console log. Tutorial 05 `run()` now raises `TypeError` for evaluator metadata of another type;
    before, only the script raised it.
  - `point_optimization.py` and `starting_recipes.py` call two entry functions, so a script run creates two run folders.
- Fix: in an interactive Python session, a shown X-Ray example window opened and closed at once.
  With `show_figures=True` and `keep_figures=False`, the examples now show the window with an explicit blocking call
  and return when the user closes it.
- **Result-signal change:** the example defaults change from short test budgets to the full configurations.
  Default counts, measures, error curves, statuses, and costs change, and several default runs are long.
  Pass the former values for the former behavior; each `FAST_FIRST_RUN` holds them, except the reduced configurations of the
  rewritten surrogate study, of the three-policy compensation study, and of the continuous-area study.
  Tradeoff: on one development computer, the default run of the four-method surrogate study took about 120 times as long as its
  fast first run (one default run of 1,363 s while other work loaded the computer, so an upper estimate), and the default run
  of the three-policy compensation study is estimated at about 400 times its fast first run (see its **Result-signal change:**
  bullet below). The default continuous-area study is estimated at about
  230 times its fast first run; its `FAST_FIRST_RUN` holds small budgets, not the former values.
  - `benchmarking_surrogate.run_surrogate_sweep`: the full four-method study (see its **Breaking:** bullet below): 10 initial designs,
    at most 42 new designs per method, 100,000 holdout designs, Gaussian-process fits that select their kernel and basis, and
    SVM fits that search their hyperparameters. The option `fast_model_fitting=True` fits fixed families instead:
    faster, but it can be less accurate. It is off by default.
  - `benchmarking_solution_compensation_spaces.run_compensation_sweep`: the full three-policy study (see its **Breaking:** and
    **Result-signal change:** bullets below): the 23 study benchmarks (formerly six), 10 runs (2 repetitions), 100 A-space designs
    per run (20), and a witness budget of 1,000,000 rows per A-space design.
  - `continuous_area_stiffness.run` (breaking) runs a batch study and returns a `ContinuousAreaStudy` with one
    `ContinuousAreaRun` per division count, sample count, and seed. Defaults: division counts 1 to 4 (formerly one count,
    1), sample counts 100 to 500 in steps of 100 (32), seed 4, 50 iterations per phase (2), 1,000 to 10,000 padding rows,
    1,000 integration points (50), 1,000 validation draws (64), and 1,000 drawn trusses per area figure. The keywords
    `seeds`, `divisions`, `sample_counts`, `bar_lengths`, `youngs_moduli`, `area_bounds`, `stiffness_lower_factor`,
    `stiffness_upper_factor`, `methods`, `growth_rate`, `minimum_padding`, `maximum_padding`, `random_truss_count`,
    `case_figures`, `keep_figures`, and `logging_level` are new; `samples` and `seed` are replaced by `sample_counts` and
    `seeds`. The searches use selected policies: adaptive growth with a target accepted fraction of 0.8 (library default
    0.7), one trimming pass (full or reduced) in ascending score order (both orders), the advanced shape construction in
    both phases, measure estimates from twice the definition rows (10), and a corner redundancy proof at every 20th
    cut-adding update (10). Tradeoff: the single pass and the cadence 20 do less work and can return other regions, and the
    factor 2 gives noisier measure estimates. The 50 iterations per phase are a time choice: with 4 divisions and 500
    samples, 200 iterations took about 6 times as long and gave smaller regions with higher validation purity (corner
    removal 0.998 against 0.986). After each run, it prints the run time and one line per method (normalized
    measure, termination reason, validation purity); it then plots the measure figures, the tendency figure, and the area
    figures, and with a run folder the figures of each run and `Summary.csv`. `ContinuousAreaSearch.elapsed_seconds` now
    includes the validation. `FAST_FIRST_RUN` holds one and two area values per bar, 100 samples, 10 iterations, 100 to
    1,000 padding rows, 200 validation draws, and 100 drawn trusses. The default study is a very long run.
  - `point_optimization.run_constrained_workflows`: the default settings of each solver instead of five pattern-search
    iterations, 30 SLSQP iterations, and a genetic algorithm of five iterations with eight members.
  - `truss_analysis.run_tube_designs`: 200 sampled designs (4).
- **Breaking:** `simple_examples.benchmarking_solution_compensation_spaces.run_compensation_sweep` compares three start-reuse
  policies of the compensation search, `Old`, `ModeA`, and `ModeB` (`POLICY_NAMES`), and returns a `CompensationStudy`.
  Before, it compared ModeA and ModeB and returned a tuple of `CompensationBenchmarkResult` records with satisfying and
  returned-violating counts. Each benchmark now has one preparation: solves from Latin hypercube starts that keep valid designs,
  the prepared designs. Old starts from the B-space values of the prepared designs and the B-space center, ranks with the
  worst-case score, and ends each solve at the first valid design. ModeA and ModeB store the prepared designs. In each run,
  an independent witness search (`search_compensation_witnesses`) draws uniform B-space values for each A-space design, so the
  study reports witnessed false negatives: failed policy searches although a valid design exists. Each run and policy keeps its
  valid and failed-search counts, their model evaluations, and the evaluator metadata (`summarize_policy_run`, `PolicyRunResult`).
  The preparation, policy, and witness-search costs are counted separately.
  New keywords: `n_preparation_starts`, `n_prepared_designs`, `max_iterations`, `max_evaluations`, `maximum_optimizations`,
  `mode_b_maximum_optimizations`, `mode_b_maximum_closest_evaluated`, `n_witness_samples`, `solver`, `show_figures`, and `keep_figures`.
  `benchmark_keys=None` selects every registry key in sorted order. New names: the records `CompensationStudy`, `PreparationResult`,
  `CompensationRunResult`, `CompensationBenchmarkResult` (redefined), `PolicyRunResult`, `PolicyTotals`, `WitnessSearchResult`,
  `CompensationWitness`, and `LimitedSolveOutput`; `LimitedSolve` (a study solver with an evaluation limit and an objective limit);
  the solver protocol `StudySolver` and its default `slsqp_solver`; `print_compensation_summary` (new table); and
  `plot_policy_evaluations`. Removed, with no alias: `CompensationModeResult`. The progress callback receives
  `(benchmark_key, stage, count)` with the stages `preparation`, `witness-search`, `Old`, `ModeA`, and `ModeB`
  (formerly `(benchmark_key, mode_name, repetition)` with `ModeA` and `ModeB`). Validation: a Boolean or float count now
  raises `TypeError` (formerly `ValueError`), and an empty or repeated `benchmark_keys` raises `ValueError`.
  Every check runs before the run folder exists.
- Plots: `run_compensation_sweep` draws one figure per benchmark (`plot_policy_evaluations`): the model evaluations of each policy
  per run, in a panel for the searches that found a valid design and a panel for the failed searches. With a run folder, it saves
  the figure as `<key>-ModelEvaluations.png` and `.pdf`. The figures are shown after the run folder closes, as in the other
  examples; with `show_figures=False` and without `keep_figures`, each saved figure closes at once.
  A failed call, also a failed show, closes the figures that it created. The study keeps its figures open on purpose, so it draws
  them without the Matplotlib warning about more than 20 open figures (`figure.max_open_warning`).
  The script accepts `--no-show`. Before, the study drew no figure.
  With a run folder, the study also writes `Results.json` with the settings and every finished run (counts, costs, stream
  identities, and witness searches); it replaces the file after each finished run, so a failed study keeps its finished runs
  with unfinished counts as unavailable, and writes the complete file last.
- **Result-signal change:** the default compensation study changes. It runs the 23 benchmarks of the study list
  `DEFAULT_BENCHMARK_KEYS` (formerly every catalogue benchmark with an A-space and a B-space variable, 57 keys) and 100 A-space
  designs per run (formerly 50). Each benchmark, run, and purpose draws from its own random stream
  (`benchmark_streams.rng_stream_identity`; formerly the seed `seed + i` per repetition), so the other selected benchmarks no longer
  change the results of a benchmark. A preparation phase supplies valid starts. Every solve has the SLSQP limits of 1,000 iterations
  and 3,000 evaluations (formerly the SciPy default of 100 iterations and no evaluation limit), and ModeA and ModeB stop SLSQP at an
  absolute score change of `1e-3` (formerly `1e-6`). Counts and costs change. `FAST_FIRST_RUN` now also sets `n_witness_samples`
  (10,000) and no longer reproduces the former results.
  Tradeoff: the default run is much longer. On one development computer, the fast first run took about 13 s as a direct script run.
  One run of each of the 23 benchmarks with every other default setting took 575 s; the preparation time plus 10 times the run
  time estimates the full default study at about 5,200 s (1.5 h).
- Examples: `examples/research_studies/` also holds two complete research studies, described below.
- Add `research_studies/product_family_scaling.py`: the assignment schemes of product families with 1 to `maximum_variants` variants.
  It prints the Bell number `B(n)`, the bytes of a dense matrix of all schemes, the pattern count, and the mean accepted patterns and
  restricted schemes of the runs, and draws both counts on a logarithmic axis (`plot_assignment_scaling`).
  `random_valid_commonality_patterns` labels commonality patterns at random, smaller patterns first, and rejects a superset of a
  failed pattern without a draw; its `drawn` and `pruned` flags show why the accepted fraction is below the probability.
  A variant count above `maximum_assignments` or `maximum_patterns` is skipped and recorded as `None` with its limit flags.
  `Results.json` is replaced after each enumerated variant count; it writes the generator start state as JSON text.
- Add `research_studies/uav_compensation_benchmark.py`: the three compensation policies Old, ModeA, and ModeB of the compensation study
  on the 13-variable cinematic quadrotor, with an independent witness search. It records the shared stages (initialization, center
  check, and preparation) and their model rows apart from the policy rows (`UavSharedWork`), the solver limits of each stage
  (`UavSolverBudgets`), and a replayable problem record with the catalogue facets. Every policy starts from the projection of the
  initial design onto the sampling box, which bounds every search. `Results.json` is replaced after each run. `FAST_FIRST_RUN` and
  `--fast-first-run` run one A-space design with small solver limits.
- **Breaking:** `engineering_applications.run()` no longer accepts `max_iterations`.
  A stop at that limit could only raise `RuntimeError`, because the bracketed angle solve converges for every valid endpoint.
  `solve_brachistochrone` keeps its own `max_iterations`.
- The X-Ray examples accept `monitor`. `None` keeps the workbook monitor, and a positive integer replaces it before
  the window opens. With fewer connected monitors, the window opens on the last connected monitor.
  Benchmark acquisition uses the accurate `gaussian_straddle_acquisition` name.
  Compensation examples use the metadata and invalid-design terminology of the evaluation API.
  Benchmark plots read output names and units from the benchmark catalogue.
- Application examples use `car_crash_good_geometry` and `CrashGoodGeometry` for performance geometry.
  The geometry result no longer selects an initial design. Callers can choose the returned box center.
  The brachistochrone reference exposes root-solver tolerances, iteration limits, and endpoint tolerance.
  Bead-slide help explains the quadratic sampling grid, exact straight-segment time, and about `3*eps` rounding bound.
  `engineering_applications.run()` returns the reference solution and the numerical descent time.
  Quadrotor evaluation reads component columns, catalogue values, demand factors, and costs from one table.
  Recorded application runs copy no source files. The X-Ray examples copy only their input workbook
  and write their exports into the run folder.
- Add `application_examples.xray_stored_data.run`: evaluate a seeded car-crash campaign once, then explore the stored responses.
  The example supports headless use, the interactive window, exports, and a full-observation run archive.
  The car-crash workbook `XRayInputCarCrash.xlsx` colors its requirements red, purple, and yellow (Paul Tol's
  palette). Before, the sky blue of one requirement resembled the blue current box of the X-Ray window.
- Add three point-optimization comparison lessons to `simple_examples`, each with a checked comparison table and the figures
  `search_paths.png` (every path on the objective contours, with the constraint boundaries and the analytical minima) and
  `objective_error.png` (`|f - f*|` of the best design over the iterations, on a logarithmic axis):
  `point_gradient_search.run` (steepest descent, conjugate gradient, quasi-Newton, and modified Newton on the bounded Rosenbrock valley),
  `point_constrained_search.run` (SLP, SQP, penalty, augmented Lagrangian, and barrier on the valley cut by `x1 <= 0.5`,
  with the final multiplier beside its analytical value 1), and `point_population_search.run` (genetic algorithm, differential
  evolution, and particle swarm on the Himmelblau function, with the general order-2 stability test of the swarm).
  The shared module `point_lessons.py` holds the independent check: `summarize_point_result` evaluates the original functions again
  at the returned design and reports the largest constraint or bound excess, a verdict at one shared tolerance, the distance to the
  nearest analytical minimum, and the objective error. A nonfinite design or objective gives the reason `invalid_numerical_result`,
  with `None` for the unavailable values. `swarm_order_two_terms` computes both sides of the order-2 test; the sum test
  `c1 + c2 < 24 (1 - w^2) / (7 - 5 w)` holds only for equal coefficients.
  A saved lesson run also writes `Results.json` with the keywords of the call, the analytical minima, and one record per checked
  run (the new `point_run_record`); a NaN objective is written as a nonfinite tag and an unavailable check value as unavailable,
  never as zero.
- Add `simple_examples.programming_solver_demos.run`: a linear program, a quadratic program by the callback and the coefficient
  route, and SLP, SQP, and method-of-moving-asymptotes problems, each with a hand-derived reference and the independent check.
  The run adds four experiments (one simplex pivot, a larger SLP move limit, the finite-difference SQP Hessian, and closer initial
  asymptotes), prints the linear-program multipliers and dual bound and the recovered quadratic-program coefficients, and saves the
  five result dashboards. Each demo function (`linear_programming_demo` and the others) prints its lines and returns its check.
  A saved run also writes `Results.json` with the ten checked runs.
- Add `simple_examples.pareto_search_demo.run`: the Pareto search on two squared distances with `x1 >= 0.25`, whose front
  `sqrt(f1) + sqrt(f2) = 1` and hypervolume `1251/1536` up to `[1, 1]` are known. `check_front` measures the distance of the archive
  from that front; the run adds a reachable (0.8) and an unreachable (0.82) hypervolume target and saves `pareto_archive.png` and
  `front_check.png`. A saved run also writes `Results.json` with the settings and the signals, archive size, and front checks of
  the three searches.
- Add `simple_examples.point_progress_views.run` and `simple_examples.population_progress_views.run`: they replay point searches
  (gradient, line-search, constraint, and scalarized-objective views) and population searches (the three stage views, the
  generic population view, and the objective progress in two and three variables) of the progress plots. Shown or kept views get a
  slider over the retained iterations (`animate=True`); a saved view shows the last frame. The population searches run a fixed
  number of iterations, because their convergence test never passes.
- Add `application_examples.uav_product_family.run`: the quadrotor product-family study in seven steps.
  It qualifies the seeds, grows box and component solution spaces, searches the box and component families with a
  linear-program commonality test that includes the catalogue hull facets, optionally develops solution-compensation spaces,
  estimates the fewest designs with cliques, repeats a genetic algorithm study, and optimizes multi-start independent designs.
  Then it compares the family cost with the independent designs and draws the figures (`uav_product_family_figures.py`).
  The default call runs the full study, which is very long; `FAST_FIRST_RUN` and `--fast-first-run` run every step with small budgets.
- Add seven surrogate lessons to `simple_examples`, each with a known reference: one- and two-sheet model-data workbooks
  with their row diagnostics (`surrogate_workbook_layouts.py`, with two bundled workbooks in `simple_examples/data/model_data_workbooks`),
  linear-model coefficients of nearly collinear designs (`surrogate_linear_model.py`), a formula without cross term against a
  cascade-forward network (`surrogate_formula_versus_network.py`), weighted against ordinary cross-validation under heteroscedastic noise
  (`surrogate_weighted_cross_validation.py`), cross-validation figures (`surrogate_cross_validation_plots.py`), the line-search samplers
  alone and inside top-down active learning (`surrogate_line_search_samplers.py`), and SVM classifier views in 2-D and 3-D
  (`surrogate_svm_classifier_views.py`). Each lesson runs in a few seconds; the two figure lessons accept `--no-show`.
- **Breaking:** `simple_examples.visualize_benchmark_functions` summarizes the benchmark catalogue in bounded batches.
  It evaluates at most `batch_size` rows per call (default 10,000) and keeps at most `max_retained_points` rows per benchmark
  (default 20,000), the retained rows, spread evenly over the evaluation order. Every evaluated row still enters the good and bad counts,
  the extrema, and the mean and standard deviation, which merge exactly from the batches. `n_samples_2d`, a row budget (default 10,000),
  replaces `n_levels_2d` (`n_levels_2d=k` equals `n_samples_2d=k*k`): the largest complete grid within the budget, `floor(sqrt(B))` by
  `floor(B / floor(sqrt(B)))` levels, is evaluated, and the record reports the budget, the evaluated rows, the grid shape, and the sampling policy.
  `BenchmarkStatistics` holds `retained_designs`, `retained_measures`, `retained_is_good`, and `retained_row_indices` instead of
  `design_samples`, `output_values`, and `is_within_desired_limits`, and `percentage_good` becomes a property.
  `OutputStatistics.median` is `None` (`n/a` in the table, `null` in `benchmark_summaries.json`) unless every evaluated row is retained:
  an exact median needs every value at once, and the median of the retained rows is not the median of all values.
  The defaults become the 28-benchmark study list (formerly four two-variable benchmarks) and 1,000,000 rows for three or more variables
  (formerly 20,000), because batched evaluation removes the memory reason for the smaller count.
  `plot_benchmark` returns a dictionary keyed by view name (`curve`, `surface`, `projection`, `projection-3d`) instead of a tuple,
  accepts benchmarks with several outputs, and draws the new three-panel 3-D view `plot_benchmark_3d_projection` for three or more variables:
  the retained designs colored by the displayed output, the good ones, and the bad ones. `output_index` selects the displayed output;
  the good and bad labels use every output. `run` gains `n_samples_1d`, `n_samples_2d`, `n_samples_high_d`, `batch_size`,
  `max_retained_points`, `output_index`, `create_figures`, and `figure_formats`; it saves `benchmark_summaries.json` and one
  `<key>_retained.npz` per benchmark, and saves the figures with `core.plotting.save_figure` (tight bounding box, so the PNG margins change slightly).
  The table prints its header first and the rows of each benchmark when it finishes, with the new columns `d` and `Evaluations`.
  `FAST_FIRST_RUN` holds a reduced configuration (four benchmarks with one to three variables, 20,000 rows for three variables),
  and the script accepts `--fast-first-run`. Before, every row was kept, the median was always reported, four benchmarks were the default,
  and three or more variables or more than one output gave no figure.
- **Breaking:** `simple_examples.benchmarking_surrogate` compares four methods at an equal budget of new reference evaluations:
  random Latin hypercube sampling and Bayesian, top-down, and support vector machine (SVM) active learning. All methods of one benchmark
  and run start from shared initial designs and are measured on a shared holdout set. `run_surrogate_sweep(options, *, executor,
  results_folder, show_figures, keep_figures)` takes one `SurrogateStudyOptions` record and returns a `SurrogateStudyResult` with one
  `SurrogateBenchmarkRecord` per benchmark and run: the holdout designs, outputs, and labels, and one `SurrogateMethodRecord` per method
  with its retained checkpoint models, observed counts, stop reason, training rows, timings, and the error rate, the false-positive and
  false-negative masks, and the conditional rates of each retained model (`holdout_classification_errors`; a rate is NaN when its class
  is absent). Each benchmark, run, and purpose draws from its own random stream (`benchmark_streams.rng_stream_identity`).
  Multi-output benchmarks are labeled with every requirement, and `output_index` selects the displayed output; an all-good benchmark
  gets a `shape-only` record without training. A run folder holds one JSON and NPZ record pair per benchmark and run, rewritten after
  each trained method, and `study.json`; `load_surrogate_record` reads a record back. The new module `benchmarking_surrogate_figures`
  draws the comparison, results, and snapshot figures (`plot_benchmarking_surrogate`, `plot_surrogate_snapshot`); the study shows the
  comparison and results figures and saves and closes the snapshot figures at once. Defaults: `MicroActuator3D-Log10Voltage`,
  10 initial designs, at most 42 new designs per method, and 100,000 holdout designs. `FAST_FIRST_RUN` is now an options record with a
  reduced configuration (Booth, 6 initial designs, at most 12 new designs, 10,000 holdout designs, the fast fitting policies).
  Removed: `DEFAULT_BUDGETS`, `SurrogateSweepSettings`, `ConvergencePoint`, `BenchmarkSurrogateResult`, the former keywords,
  `active_learning_function`, and `progress`. Reasons: the study now compares the four methods of the established design.
  The Gaussian-straddle `train_active` arm is replaced, because the top-down limit route scores designs with the same function,
  `gaussian_straddle_acquisition`. The two are not identical: the removed arm ranked sampled candidates with the exploration factor 0
  (boundary proximity only), while the top-down limit route optimizes the score from trial starts with the factor 0.5 (`0.5*sigma - d`)
  and adds exploration rounds. The cumulative `budgets` become `number_initial_samples`, `additional_sample_budget`, and
  `checkpoint_stride`. Progress lines are printed directly, because the four methods have different stages.
  Limit: the acquisition searches have an iteration limit (`acquisition_max_iterations`) but no function-evaluation limit,
  because SciPy SLSQP, the optimizer of the top-down searches, has none.
- Add `application_examples.crash_box_solution_space.run`: a box solution space of the two-variable car crash with an analytic reference.
  Box Solution Space Optimization (SSO) grows the box from the bad start `[405000, 405000] N`, with 20 exploration and 20 consolidation
  iterations of 100 designs and the fixed growth rate 0.2. The run prints the largest good box of `car_crash_good_geometry`, the start
  and its label, the box with its area ratio to the largest good box and its exact good share, the termination reason, the evaluated
  designs, an independent sampled purity with its 95 percent Wilson interval, and the elapsed time. It saves `solution_box.png` and the
  convergence views of `plot_box_metrics` in `metrics`, whose measure view draws the largest good box as a reference.
  The new `engineering_applications.good_area_fraction(geometry, box)` returns the exact share of a force box that holds good designs
  (Sutherland-Hodgman clipping of the convex good polygon), or `None` for a box without area.
- Add `application_examples.crash_score_landscape.run`: requirement scores of 100,000 Latin hypercube designs of the two-variable car crash.
  The evaluator divides each margin by the factors `[5.3e5, 313.92, 1.7e6]`, `deficit_to_label_score` labels and scores the designs,
  and the run prints the good share and the best sampled design (the smallest score). It saves the three-dimensional figure
  `performance_score.png`. The module docstring derives the analytic optimum `(405600, 553760) N` of the score.
- Add `application_examples.crash_point_optimization.run`: quantity and score point optimization of the two-variable car crash
  from the bad start `[555000, 355000] N`, with an independent check of each candidate (`check_candidate`: inside the design space,
  good within `constraint_tolerance`, physically feasible, valid, converged, useful completion). Both searches use SLSQP with
  `BASE_SOLVER_OPTIONS` (`ftol=1e-12`, step `eps=1.0` N), because the SciPy defaults stop too early on forces of about 5e5 N.
  `max_iterations` adds an iteration limit to these options; with another solver or explicit `solver_options` it raises `ValueError`.
  The run saves `crash_candidates.png`, score contours over a `landscape_resolution` grid with both candidates.
- **Breaking:** `simple_examples.data_to_model_to_solution_space` learns from the packaged workbooks
  `simple_examples/data/noisy_linear_data/NoisyLinearData.xlsx` (100 rows of `x1, x2, x3 -> y1, y2`) and
  `XRayInputNoisyLinearData.xlsx` (design space, limits `260 <= y1 <= 275` and `550 <= y2 <= 600`, projection pairs)
  instead of 80 synthetic rows with the fixed limits `[0.70, 1.30]`. `run` takes `data_file`, `quantity_columns`, `xray_file`,
  `include_intercept`, `cross_validation_folds` (a fold count or one label per data row), `use_xray`, `iterations_per_phase`,
  `samples_per_iteration`, and `seed_max_evaluations`, plus `show_figures` and `keep_figures`.
  The keywords `sso_iterations`, `sso_samples`, `number_training_samples`, and `noise_standard_deviation` and the functions
  `training_data` and `noise_free_system` are removed; `reference_relation` is the affine relation behind the packaged data.
  The default search runs 20 exploration and 20 consolidation iterations of 100 designs (formerly 8 iterations of 200 designs),
  without the former `logging_level="off"`, so the SSO records appear under `logging.basicConfig(level=logging.INFO)`.
  The fit uses the complete data rows only. The run writes `model_record.json` (`LinearModelRecord`) and `problem_record.json`
  (`XRayProblemRecord`), numbers-and-text records that read back with `from_json`, and saves the figures `data_scatter.png`,
  `cross_validation_predictions.png`, `model_sections.png`, and `solution_box_projections.png`. The box is checked against the
  reference relation only for the packaged data; `use_xray=True` opens the X-Ray window on the fitted model instead of computing a box.
  The result record `DataToSolutionSpaceResult` gains the data, the records, the domain, and the X-Ray session, controller, and export folder.
- `application_examples.xray_session.run` accepts `workbook_file` (an `.xlsx` or `.ods` X-Ray workbook; default the packaged
  `XRayInputCarCrash.xlsx`, which it copies into the run folder) and `number_samples_per_plot` (`None` keeps the workbook value),
  as `xray_stored_data.run` already accepts `workbook_file`. Both X-Ray examples now check before the run folder that the workbook
  declares five design variables, one impact-speed parameter, and three quantities of interest, and raise `ValueError` otherwise.
  Before, a workbook of another model failed only inside the run folder, in `car_crash_5d`.
- The crash, data-to-model, and X-Ray examples (`crash_box_solution_space`, `crash_score_landscape`, `crash_point_optimization`,
  `data_to_model_to_solution_space`, `xray_session`, `xray_stored_data`) write `Results.json` into their run folder as their last
  result file, with the options after defaults and the numerical outcomes, and print `Results: <path>`.
- Add `application_examples.truss_bar_property_solution_spaces.run`: the truss element-property study.
  Each bar of a fixed truss of `bar_property_truss_study` is a tube whose outer radius, wall thickness, and Young's modulus are design variables.
  A material table (steel, aluminium, titanium, and magnesium by default) gives the density and the yield strength as linear functions of the modulus
  (`material_relation`, NaN outside the table). A design is good when its tip displacement lies within 10 percent of that of the middle design.
  For three and two variables per element (the radius fixed at its middle) and each sample count, the study runs box, planar-trimming,
  and corner-removal searches from common random numbers, validates each region with independent draws, and prints one line per method.
  It saves `Summary.csv`, the region figures of each bar, the metric figures, and the comparison of each case, and shows the material,
  truss, measure, and search-time figures. The default call (10 cases of the 12-bar spatial truss, 100 to 500 samples per iteration)
  is very long, the longest example;
  `FAST_FIRST_RUN` and `--fast-first-run` run a reduced configuration: the 2-bar planar truss with 50 and 100 samples
  and 10 iterations per phase. A saved run also writes `Results.json` with the settings and the values of every case and method.
- Add `application_examples.truss_movable_node_optimization.run`: the movable-node optimization lesson on a truss of `movable_node_truss_study`.
  It minimizes the displacement and the mass over the node coordinates from the initial truss, and then the combined margin score
  (`-sqrt(margin_d * margin_m)` for a good design) from the displacement design, which avoids the kink of the score at the initial truss.
  Any named point solver serves all three problems (`solver`, default `"sqp"`; `max_iterations`, `max_evaluations`, `seed`).
  The lesson prints each optimum with its status, saves `Summary.csv`, and saves and shows the initial and optimal trusses with their deformations.
  `FAST_FIRST_RUN` and `--fast-first-run` stop each problem after 5 iterations.
  A saved run also writes `Results.json` with the settings and the values of every problem.
- Add `application_examples.truss_movable_node_solution_spaces.run`: the movable-node solution-space study. The coordinates of each movable node
  form one component, so each node gets its own region. For the displacement, mass, and combined requirement studies (limits at the responses of
  the initial truss), it compares a box solution space with planar-trimming and corner-removal component solution spaces, optionally validates each
  region, and optionally runs genetic-algorithm reference searches. It saves `Summary.csv`, the comparison of the methods, and with `case_figures`
  the metric figures of each method, and shows the truss figures: the regions drawn at the nodes that they move and trusses sampled inside them.
  The default call (36-coordinate spatial truss, 300 iterations per phase) is very long; `FAST_FIRST_RUN` and `--fast-first-run` use the 4-coordinate
  planar truss with 10 iterations per phase. A saved run also writes `Results.json` with the settings and the values of every
  reference search, study, and method. A reference search that evaluated no design has an unavailable objective: the console line
  prints `unavailable`, and `Results.json` writes the unavailable tag, not the nonfinite NaN tag.
- Continuous-area study: a saved run also writes `Results.json` with the settings and the values of every run and method.
- Add the helper module `application_examples/truss_movable_node_figures.py` of the two movable-node examples: the truss model as a mapping, one
  component per movable node, the requirement limits from the initial responses, the static 3-D view from the catalogue camera position, and
  `plot_movable_node_truss`, which draws the trusses with their deformations and the box and component regions at their nodes, with one legend
  outside the axes. In a saved run, a spatial figure also gets a rotating view: one camera turn of 150 frames as a GIF file, and a video only with
  `rotation_video=True` (it needs FFmpeg). A design without equilibrium is drawn without deformation, with a printed note.
- Add three hollow-sphere studies to `simple_examples`. A design is good when its distance from a center lies between an inner and
  an outer radius. Before, the only sphere example searched a box in a solid sphere (`solution_space_sphere.py`).
  - `hollow_sphere_component_solution_spaces.run` searches a box solution space and component solution spaces of the xy plane and
    the z axis with planar trimming and corner removal (the convex hull on request), with one set of selected shared options and one
    copy of the start generator per search. It prints the measures (the planar-trimming measures with their Monte Carlo interval)
    and draws the spheres, the two components, the solution spaces in 3D with each product surface (`component_product_mesh`),
    the box-versus-component comparison views, and, with a run folder, the metric views of each search. `FAST_FIRST_RUN` runs
    5 + 5 iterations of 50 samples.
  - `hollow_sphere_projection.run` draws the three pairwise selective projections around a design box. One requirement per sphere
    separates the designs outside the outer radius from those inside the inner radius in the figure and the printed counts.
    Without a saved, shown, or kept figure, it evaluates the same designs without graphics.
  - `hollow_sphere_surrogate_comparison.run` trains top-down active learning, a Latin hypercube model, Bayesian uncertainty, and
    SVM active learning with the same number of training designs, validates them on one shared set of independent designs, and
    prints the error fraction with its standard error and the false positives and false negatives of each method. It draws a
    training, an error, and a predicted-boundary figure per method. `FAST_FIRST_RUN` runs 4 top-down iterations and 2,000
    validation designs. Limit: the default study is long.
  - A saved run of each study also writes `Results.json` with the settings after the defaults and the numerical outcomes: the box
    and the measures of each component method, the counts of each projection pair, or the training count, stop reason, and
    validation errors of each surrogate method.
- Add four mechanics examples to `application_examples`. Each one records its run folder with `Results.json`, the settings and the
  numerical results of the run. Before, no example computed restriction curves of a hollow bar, a two-bar truss with variable bar
  lengths, a series-parallel spring network, or a beam model.
  - `truss_bar_restrictions.run` draws the restriction curves of a hollow steel bar under compression: `thickness_boundaries` gives the
    wall thickness on the stiffness, mass, yield, global buckling, and local buckling boundary of each outer radius (NaN where no
    boundary exists; the local boundary is the root of a cubic, found by Brent's method), `requirement_flags` marks the requirements
    that each sampled section meets, and `compute_bar_restrictions` samples 1,000 sections with a local generator. It prints the start
    radius of each boundary and the counts, saves `restrictions.npz` and `truss_bar_restrictions.png`, and shows the band of sections
    that meet every requirement. `BarRestrictionProblem` holds the steel defaults and illustrative factors.
  - `two_bar_truss_closed_form.run` evaluates `two_bar_tube_truss`, a closed-form two-bar tube truss whose bar lengths set the angles and
    the support heights. It returns 29 named columns (`TWO_BAR_TRUSS_COLUMNS`: reserves, mass, tip displacement, and diagnostics) and
    raises `ValueError` for a wall thicker than half its diameter, a bar shorter than the tip distance, or two horizontal bars. `run`
    checks four reference designs against `designoptpy.truss.analyze_truss`. The example draws no figure.
  - `springs_series_parallel.run` searches the two branches of six springs (`series_parallel_stiffness`: compliances add in series,
    stiffnesses add in parallel) as components, once with planar trimming and once with corner removal, from copies of one generator.
    It prints the time, the termination reason, the component measures, and the evaluated designs of each run, and saves and shows one
    3D figure per branch with both regions and the comparison views; the metric figures of each run are saved and closed at once, and
    `evolution_iterations` adds the evolution of the corner-removal regions. Limit: the default 50 + 50 iterations of 300 samples is a
    long run (many minutes); `FAST_FIRST_RUN` and `--fast-first-run` run 5 + 5 iterations of 100 samples.
  - `two_link_beams.run` evaluates `two_link_ibeams` and `two_link_ibeam_and_tube`, two-link cantilever arms of two Euler-Bernoulli
    beam elements in one stacked solve, and checks each solved row against the closed-form cantilever deflection. With the default
    `skip_infeasible=True`, a physically infeasible row is not solved and gets `+inf`; `skip_infeasible=False` solves a web wider than
    its flange and raises `ValueError` for an impossible section. The example draws no figure.
- **Result-signal change:** `uav_seed_search.uav_problem` requires a racer speed of at least 60 m/s (formerly 75 m/s)
  and a surveyor hover time of at least 50 min (formerly 90 min). The former values suited a model without the rotor-speed cap;
  with the cap, the racer and surveyor frame regions could not overlap those of the other products.
  The repaired seeds of these products change. `uav_problem` also holds the production volumes and the cost parameters of the family,
  and `quadrotor_uav` exposes its component table as `QUADROTOR_COMPONENTS` and the hull facets through `component_hull_facets`.
- **Breaking:** tutorial 01 `run()` returns a `SystemMappingLesson` record instead of the distance array; the distances
  are its `distances` field. The lesson now also turns measures into deficits, labels, and scores. It prints the two limit
  terms `(L - y)/s` and `(y - U)/s` beside the library deficit of `measure_to_deficit` for `y = 1, 3, 6` with `2 <= y <= 5`
  and the scale 3, then the labels and ranking scores of `deficit_to_label_score`, and one `MappingEvaluator` call for the
  distance limit 5 (`[3, 4, 0]` on the limit with deficit 0, `[6, 0, 0]` outside with deficit 0.2).
- **Breaking:** tutorial 02 `run()` returns a `BoxLesson` record instead of a `BoxOptimizationResult`; the disk search is its
  `disk` field. After the disk, the lesson searches a box inside the ball of radius 5 in three variables (`sphere_options()`:
  100 samples, 20 exploration and 20 consolidation iterations, from `[3, 0, 0]` in `[-6, 6]^3`). It prints the largest cube in
  the sphere (half-width `5/sqrt(3)`, volume 192.4501) and one reference comparison table with the volume, the reference, the
  ratio, and the sampled purity of both boxes. It saves `sphere_box.png` (a 3-D view of the sphere, the box, the cube, and the
  initial design), `sphere_projection.png` (three coordinate-pair projections), the sphere convergence views in
  `sphere_metrics` (saved and closed at once), and `Results.json`, and it prints its elapsed time. New keywords:
  `sphere_search_options`, `projection_samples`, and `validation_samples`. A supplied `rng` generator no longer advances:
  each search receives a full copy of one start generator, so an integer seed gives the same disk box as before.
- **Breaking:** tutorial 05 teaches compensation on the sphere of tutorial 02 and `run()` returns a `CompensationLesson`
  record instead of a `DesignEvaluation`. Before, it held one variable `a` fixed, searched `b` for the band
  `(a + b - 1)^2 <= 0.01`, and printed four rows. Now the A-space is `[x1, x2]` and the B-space is `x3`. The lesson evaluates
  three A-space designs and prints the selected `x3`, the deficit, and whether a witness was found; then it searches a
  full-design box and a compensation box with the same options and start generator, prints the reference comparison table
  against the largest cube and the largest square in the A-space disk (area 50), draws `a_space_boxes.png`, writes
  `Results.json`, and prints its elapsed time. New keywords: `options`, `maximum_closest_evaluated`,
  `witness_maximum_iterations`, `rng`, `validation_samples`, `show_figures`, and `keep_figures`; the lesson defines
  `lesson_options()` and `FAST_FIRST_RUN`, and its script accepts `--no-show` and `--fast-first-run` and displays the INFO
  progress records of the searches.
- **Breaking:** tutorial 08 `run()` returns a `RequirementSpaceLesson` record instead of the label dictionary; the labels
  are its `labels` field, unchanged. After the label table, the lesson searches a box under each requested rule
  (`requirement_spaces`, default all four, any letter case) for two balls: good designs within 2 of `[-1, -1, -1]` and
  physically feasible designs within 3 of `[1, 1, 1]`, from `[0, 0, 0]` in `[-4, 4]^3` with end-only leanness and one shared
  start state (common random numbers). It validates each box with new uniform designs and prints the sampled purity and the
  useful fraction (no analytic reference, so no ratio). It draws `requirement_space_boxes.png` (one 3-D panel per rule), saves
  the convergence views in `metrics/<rule>` and closes them at once, writes `Results.json`, and prints its elapsed time.
  New keywords: `options`, `requirement_spaces`, `rng`, `validation_samples`, `show_figures`, and `keep_figures`; the lesson
  defines `lesson_options()` and `FAST_FIRST_RUN`, and its script accepts `--no-show` and `--fast-first-run` and displays
  the INFO progress records of the searches.
- **Breaking:** tutorial 09 searches the coupled components `{[x1, x3], x2}` in the ball of radius 5 instead of two
  separable one-variable components, and `run()` returns a `ComponentLesson` record instead of a
  `ComponentOptimizationResult`; the search result is its `result` field. `sampled_purity` and `ANALYTIC_INTERVALS` are
  removed, because they belonged to the separable problem. The analytic reference is the best disk-times-interval product
  (disk radius `5 * sqrt(2/3)`, interval half-width `5/sqrt(3)`, volume 302.2999). The lesson prints the component measures
  beside the analytic disk area and interval length, validates the product with `estimate_solution_space_purity`, prints the
  reference comparison table, and draws `components.png` (both regions with their definition samples), the convergence views
  in `metrics`, and, with the new keyword `plot_evolution` (default `True`), the evolution of the first component in
  `evolution`. It writes `Results.json` and prints its elapsed time. The default search uses 300 samples and 20 iterations
  per phase (formerly 100 samples and 5 + 3 iterations); the lesson defines `lesson_options()` and `FAST_FIRST_RUN`, and
  its script accepts `--fast-first-run`. New keyword `validation_samples`. A supplied `rng` generator no longer advances:
  the search receives a full copy of it, so an integer seed gives the same draws.
- Add tutorial 10, `tutorial_10_independent_replicates.py`: it repeats the paired `larger`/`smaller` box SSO batch on the
  sphere over the seeds `seed + i` (default 10 replicates from seed 4) and prints one timed line per replicate, a summary
  table with the mean, sample standard deviation, standard error, and available count of each configuration
  (`descriptive_statistics`), and the paired difference `smaller - larger` (`paired_difference_statistics`). Unavailable
  outcomes count as missing, never as zero. It writes `Results.json` and prints its elapsed time; `FAST_FIRST_RUN` and
  `--fast-first-run` run 3 replicates.
- Tutorials 02, 05, 08, 09, and 10 write `Results.json` into their run folder after their figures, with
  `designoptpy.core.io.write_run_results`: the settings, the search records (stopping reasons, iterations, evaluated
  rows, final measure, box or component indices and measures, and the per-iteration history), the analytic references,
  the reference comparisons, and the replicate statistics. Unavailable values are written as `{"state": "unavailable"}`,
  never as zero. A run without a run folder writes nothing. The lessons share these record builders and the reference
  comparison table in the private module `examples/tutorials/_lesson_records.py`; the standalone script test skips
  files whose name starts with `_`.
- **Result-signal change:** `quadrotor_uav.frame_cost` prices a frame with `2.7722 * size**2 + 18.855` (formerly `+ 18.553`, the refit
  constant with two digits exchanged; least squares on the 45 supplier frame rows gives 18.85525). Every frame costs 0.302 more. The
  frame cost column of `drone_individual_design_model` and the family and independent costs of `uav_product_family` change: with the
  study volumes, the frame cost of an assignment rises by 57,428 to 58,240 and that of the independent designs by 58,240. For a fixed
  assignment the rise does not depend on the design, so the cheapest designs stay the same up to rounding. Performance, physical
  feasibility, seeds, and regions do not change.
- **Breaking:** `uav_product_family.UavFamilyOptions` renames `family_max_evaluations`, `recovery_max_evaluations`, and
  `individual_max_evaluations` to `family_maximum_evaluations`, `recovery_maximum_evaluations`, and `individual_maximum_evaluations`.
  Defaults and meaning do not change. No alias keeps the old names. Reason: one spelling of the evaluation allowances in one options
  record, the spelling of the DesignOptRs study options.
- Add three evaluation allowances to the drone product-family study. Before, the seed repair, the commonality score search, and the
  B-space search were bounded by their SLSQP iteration limits only. The iteration limits stay; both limits apply.
  - `UavFamilyOptions.seed_repair_maximum_evaluations` (default `None`, no cap) and `uav_seed_search.repair_seed(maximum_evaluations=...)`
    cap the objective and constraint callback rows of each phase I repair of steps 1 and 4 (`EvaluationBudget`). An exhausted cap
    returns `MAX_EVALUATIONS` with the last accepted iterate.
  - `UavFamilyOptions.commonality_maximum_evaluations` (default 3000) caps the callback rows of the score search of each commonality
    check of steps 3 to 6. The new function `uav_product_family.budgeted_score_search` runs that SLSQP search through
    `designoptpy.point.scipy_minimize` with the stationarity check off, and `common_design_options` sets it as `score_optimizer`.
    It returns the same design as the former direct call of `scipy_bounded_optimizer`; the adapter adds its start rows and its final
    check, which count toward the allowance. Limit: the early linear-program test of `CommonDesignOptions` runs only with the default
    score optimizer; the study does not set it.
  - `UavFamilyOptions.compensation_maximum_evaluations` (default 3000) caps the calls of the model in each B-space search of step 4
    (`scipy_compensation_optimizer(maximum_evaluations=...)`).
  An exhausted allowance stops that search; the independent checks still decide. With the defaults, the allowances do not bind in
  `run(FAST_FIRST_RUN)`, so its seeds, regions, and family costs do not change.
- **Breaking:** `uav_product_family_figures.draw_family_figures` replaces the keyword `case_figures` with two switches,
  `assignment_figures` (one figure per searched assignment) and `search_metric_figures` (the convergence figures of every SSO search
  and the evaluation counts of the compensation study), both default `False`, and gains `options: UavFigureOptions | None`
  (`None` uses the settings of the run). Either switch without `save_folder` raises `ValueError`, as `case_figures` did. No alias
  keeps the old keyword. `run()` passes `case_figures and run_folder is not None` to both switches.
- Add `uav_product_family.UavFigureOptions`, the display settings of the drone figures, and the fields `UavFamilyOptions.figures`
  (default `UavFigureOptions()`) and `UavFamilyOptions.create_figures` (default `True`). `figure_size=(W, H)` sets the cost figure to
  `W` by `H` inches and scales every other figure in proportion (`W / 6.4`, `H / 4.4`), and the text with them
  (`12 * min(W / 6.4, H / 4.4)` points; markers and line widths keep their point sizes). Matplotlib leaves 3-D axis labels out of
  the figure layout, so with fixed 12-point text the 3-D labels of a `(3.2, 2.2)` figure overlapped the legend and the next tile;
  a reduced 3-D solution-space figure also gets a right margin for its z labels. `None` keeps every default size; `metaheuristic_median`,
  `metaheuristic_runtime`, and `cost_parameters_in_title` (each default `True`) turn off the median lines, the runtime panel, and the
  cost parameters of the cost title. `create_figures` returns with a new meaning: the field removed on 2026-11-17 (see the
  "every example saves its results and shows its figures" entry) let `results_folder`, `show_figures`, and `keep_figures` decide
  alone; now `create_figures=False` draws no figure, also with a run folder, skips the region reconstruction of the figures, and
  adds the sentence `The run draws no figure (create_figures=False).` to the start notice. The defaults keep every figure.
- Plots: the drone product-family figures follow the color roles of the shared figure style and are drawn inside
  `plt.rc_context(figure_style())` (Computer Modern text, the style sizes, and the style grid). Before, they used the Matplotlib
  defaults, Paul Tol red and green for the second and third product and for reference lines, and Okabe-Ito colors for the groups,
  whose first group was black like the catalogue hull. Now each product takes blue, cyan, yellow, purple, or dark grey; the cost
  figure draws the box family yellow and dashed, the component family blue and solid, the compensation family purple and dotted
  (before dash-dotted), and the independent designs as a dark grey cross (before green), and it draws no cross for an unavailable
  independent cost; the histograms draw the best line solid and the median line dashed, both dark grey (before green and red); the
  evaluation counts are blue with a dark grey exploration line (before black). The legend keys of the kinds of space are dark grey
  (before 35 percent grey) and drawn with the line style, line width, and fill of their element. The run-distribution figure is
  4.0 inches wide per panel (before always 12.0 inches). Corrections:
  - Assignment figures: each group has one color, and each product is drawn in the color of its group. Before, the products had
    product colors and the groups separate colors, so the figure did not show which products share a design. A legend now names
    the members of each group, the group bounds, the start, the optimized design, and the catalogue hull; before, the figure had
    no legend. A 3-D figure puts the legend in two columns below the axes, so it covers neither the view nor the tick labels.
    The title gives one-based group labels, `motor, Component: groups [1, 2, 1, 3, 4]; cost 1.663e+08`; before, it
    printed the zero-based label list. The optimized design is drawn only for a finite cost and a finite, complete design; before,
    it was drawn whenever a design existed, also with an infinite cost. A group without a matching commonality pattern keeps its
    color and its design slice; before, it was skipped, which shifted the colors and the design slices of every later group.
  - Convergence figures: with the compensation study, the case figures also hold the convergence views of the A-space search of
    each product (`product-<p>/compensation/<view>`); before, only the box and component searches had them. The evaluation-count
    figure draws the exploration line only when a consolidation iteration follows; before, it drew the line also after the last
    iteration.
  - Run distributions: the assignment-count panel uses unit bins centered on the integer counts; before, it used the square-root
    bin rule, so neighboring counts could fall into one fractional bin. When nearly equal values get a tick offset (for example
    +3.582585 x 10^7 for converged costs), the axis labels of all panels move below the offset text, so the two texts do not
    overlap.
- Plots: the drone product-family study saves each figure in the formats of the new field `UavFigureOptions.formats`
  (default `("png", "pdf")`; values `"png"`, `"pdf"`, and `"svg"`), one file per format with the same name, through
  `designoptpy.core.plotting.save_figure` at 150 dots per inch. The SSO convergence views use the same formats. Before, the drone
  figures were PNG files only. `save_figure` crops to a tight bounding box, so the PNG margins differ slightly from the former
  files. An empty, repeated, or unknown format raises `ValueError`. Tradeoff: a default run writes about twice the figure files and
  spends more time saving them; `formats=("png",)` restores the former output.
- Result-signal changes that the examples inherit from their components (see the component changelogs):
  the continuous-area study validates each component region with draws inside the region, so its component validation counts and purities change;
  `point_optimization.run_constrained_workflows` can report a SciPy stall as `STALLED` and can return the search phase of its refinement workflow;
  examples that use `optimize_performance_score` without physical requirements evaluate fewer model rows;
  and seeded planar and corner studies can differ in the last bits of their scores.
- **Breaking:** tutorial 03 teaches two-stage active learning of a hollow sphere. A surrogate of the distance from the origin
  (three variables in `[-6, 6]`, good for `2 <= d <= 5`) is trained with `train_top_down_mapping`, refitted on the first-stage
  designs near a limit (`select_boundary_band`, a local fit), and resumed from the refitted model with `initial_model`.
  Independent validation designs check the labels of the first-stage and the final model. `run()` takes `rng`, `surrogate_model`
  (`"quadratic"` or `"feedforward-network"`), `iterations`, `candidate_count`, `boundary_band` (`None` runs one stage), and
  `validation_sample_count`, and returns a `SurrogateLessonResult`. It prints the refit selection and the error rates, and saves
  `training_data.png` and `incorrect_predictions.png`. The default run lowers the error rate from 0.080 to 0.005.
  A saved run also writes `Results.json`.
  Before, tutorial 03 compared a polynomial and a Gaussian process on 1-D data and returned a dictionary of errors; that
  lesson is now `simple_examples/surrogate_regression.py`, with the run name `surrogate_regression` and otherwise unchanged.
- **Breaking:** tutorial 04 compares box searches of the ball `d <= 5` with the true model, a surrogate, and multi-fidelity
  evaluation. It trains the surrogate (`training_method`: active learning or a Latin hypercube; `surrogate_model`: a polynomial
  of `surrogate_degree` or the cascade-forward network), calibrates its score threshold with `find_uncertainty_score`, and uses
  the conservative policy when calibration observes no error. The three searches start from one random state. The lesson
  prints the true-model cost of each method in separate categories and the volume ratio and sampled purity of each box beside
  the analytical cube, and saves `boxes.png` and `projections.png`. `run()` returns a `MultiFidelityLessonResult`. The lesson
  defines `FAST_FIRST_RUN`, and its script accepts `--fast-first-run`, because its default training uses one million
  candidates per acquisition. Before, it evaluated three fixed designs with the fixed threshold `performance_threshold=0.15`
  and returned a `DesignEvaluation`; the keyword is removed, and the worked example is part of the lesson text.
  A saved run also writes `Results.json`.
- **Breaking:** tutorial 06 minimizes the distance (mapped quantities with the shell limits as inequalities) and the
  performance score of `2 <= d <= 5` with one point solver from `[3, 1, 1]`. It checks both candidates against the inner
  radius 2 and the balanced midpoint 3.5 with `check_distance`, and saves `candidates.png`. `run()` takes `solver` (any scalar
  name of `list_solvers()`, default `"sqp"`), `options`, `evaluation_budget`, `performance_weight`,
  `physical_feasibility_weight`, and `rng`, and returns a `PointLessonResult`. Before, tutorial 06 ran steepest descent on a
  2-D paraboloid; that lesson is now `simple_examples/steepest_descent.py`, with the run name `steepest_descent` and otherwise
  unchanged. A saved run also writes `Results.json`.
- **Breaking:** tutorial 07 runs the six cases of the packaged workbook `examples/tutorials/data/batch_tutorial_sphere.xlsx`
  (or another case table or a sequence of `BatchCase` records) as one SSO batch with `batch_sso_stochastic_analysis`, in box
  or component mode, from one random state, with the fixed option `adaptive_growth=False` and the optional caps
  `maximum_iterations` and `sample_count`. It prints the executed settings and the result of each case, copies the case table
  into the run folder, and saves the comparison and sensitivity figures and, with a run folder, the metric figures of each
  case below `batch_metrics`. `run()` returns a `BatchLessonResult`. A saved default run draws 61 figures and is the longest
  lesson. Before, tutorial 07 compared the means of normal draws with `run_batch`; the keyword `sample_counts` is removed.
  A saved run also writes `Results.json`.
- Add the tutorial data folder `examples/tutorials/data` with the six-case sphere sensitivity workbook of tutorial 07 and a
  README with its table, units, and provenance.
- The scripts of tutorials 03, 04, 06, and 07 call `logging.basicConfig(level=logging.INFO)`, so they display the progress
  records of their library calls, and each lesson prints its elapsed time as its last line.
- Add `application_examples.bead_slide_solution_spaces.run`: the bead-slide solution-space study. The heights of a bead-slide curve at
  `number_heights` interior nodes are the design variables; `bead_slide_mapping` joins them and the fixed end points into one PCHIP curve
  and returns its travel time on the quadratic grid of `bead_slide_time`. The study minimizes the travel time from the straight line with
  `optimize_quantities_of_interest`, solves the cycloid reference with its solve evidence, and prints the straight-line, minimum, and cycloid
  times. With the straight-line time as the default travel-time limit, it searches a box solution space and component solution spaces with
  planar trimming and with corner removal from the minimum-time curve. Every search receives a copy of one generator (common random numbers).
  It prints the measure of each component, the products, and their ratios to the box product, and returns a `BeadSlideStudy` record.
  It draws the summary figures `minimum_time_curve`, `box_solution_space_curve`, and `component_solution_space_<j>` and the comparison views,
  and, with a run folder, saves the metric views of each search as case figures; all in PNG and PDF. It follows the output contract of the
  other studies (`results_folder`, `show_figures`, `keep_figures`, figures shown after the run folder closes). A saved run also writes
  `Results.json` with the settings after the defaults, the times, the cycloid solve evidence, the box, and the measures. The default study runs
  200 iterations per phase with 100 samples; `FAST_FIRST_RUN` and `--fast-first-run` run 20 iterations with 50 samples.
  Limit: the regions come from finite samples and certify nothing, and the termination reason describes only the last batch.
- Add two two-ellipse lessons to `simple_examples`. A design is good inside the performance ellipse and physically feasible inside the
  physical feasibility ellipse of `geometric_models.two_ellipses_requirement_space`.
  `two_ellipses_box_requirement_space.run` searches a box requirement space with a selectable rule, `requirement_space`
  (`"Omega0"` to `"Omega3"`, default `"Omega2"`), and leanness only at the end; it prints the rule in words, the box, its area, and the
  termination reason. `two_ellipses_component_requirement_space.run` searches planar-trimming component requirement spaces with
  configurable `component_indices` (default `((0,), (1,))`, one component per variable; `((0, 1),)` gives one convex polygon) and the
  default rule `"Omega1"`; it prints the components, the box of the component sampling boxes, the component and product measures, and
  the termination reason. Both lessons accept the ellipses, the bounds, the initial design, the budget, the growth rate, and the seed
  as keywords, draw the ellipses with the regions on one scale for both axes and the metric views, save them as PNG, and show them
  after the run folder closes. A saved run of either lesson also writes `Results.json` with the settings, the box or the box of the
  component sampling boxes, the measures, and the termination reason. Limit: the regions come from finite samples and certify nothing.
- Add the study `research_studies.product_family_ellipses.run` to the folder `examples/research_studies`, with its section
  of the folder guide. Four products have rotated ellipse solution spaces for one component with two design
  variables in `[0, 1]^2`. The study compares three product-family searches with the cost `family_cost` (0.1 per component variant
  plus the product-weighted design sizes): the clique heuristic with one cost solve of its assignment, the pattern validation with
  the cost solve of every witnessed assignment, and repeated genetic-algorithm runs (default: all three methods and 5 runs with
  population 3 and 10 generations, seed 4). When the clique search finds no witnessed group for a product and the witness search of
  the product alone also misses, the heuristic reports that product in `heuristic_unresolved` (a search miss proves nothing), runs
  no cost solve, and the other methods still run. It teaches that the fewest component variants are not the cheapest assignment
  (2 variants at about 2.034 against 3 at about 1.951), that the enumeration grows with the Bell number (`maximum_assignments` refuses a larger
  request before any work), and that a genetic search reaches the best assignment in some runs only. `ellipse_sampling_box` returns the
  tight axis-aligned bounding box of an ellipse or ellipsoid, clipped to the design space; it is the sampling box of each region. The
  study prints every verified cost with its verification evidence, draws `ellipse_regions.png`, `family_designs.png`, and
  `exhaustive_costs.png`, and writes `Results.json` after each method with `results["complete"]` false (a checkpoint) and a last time
  with `complete` true. Every cost solve uses `backoff_slsqp_optimizer`, which passes each inequality to SLSQP as `c(x) + d <= 0`
  with `constraint_backoff` `d` (default `1e-4`); the workflow still verifies the original problem. With `constraint_backoff=0.0`, the
  exact membership check rejects all nine exhaustive solver designs of the default problem, because they stop on an ellipse boundary
  with a tiny violation, and the start designs stay. Tradeoff: an accepted design lies inside the boundary by about the back-off, so
  it costs slightly more than a boundary design.
- `engineering_applications.solve_brachistochrone` accepts `max_function_evaluations` (default `None`, no allowance) and `callback`
  (default `None`). The allowance caps the residual evaluations of the angle solve, bracket ends included; a solve that needs one more
  evaluation stops with the termination `"evaluation-limit"`. The callback receives a `CycloidSolveStep` (evaluation count, angle,
  residual) after each evaluation, and a true return stops the solve with `"callback-stop"`. Every solve builds a `CycloidSolveEvidence`
  record: the termination, the Brent iterations, the residual evaluations, the angle and its residual, the radius, the signed endpoint
  errors, the failed checks (`"termination"`, `"radius"`, `"first-arch"`, `"endpoint-residual"`, in this order), the allowance, and the
  endpoint tolerance. A qualified solve returns it in the new last field `BrachistochroneSolution.evidence`.
  A solve that fails a check raises `UnqualifiedCycloidError`, a `RuntimeError` subclass whose `evidence` holds the record.
  A stopped solve never qualifies. The returned geometry does not change.
  Result-signal change: before, a `max_iterations` that was too small raised the `RuntimeError` of `scipy.optimize.brentq`
  ("Failed to converge ..."); now the solve raises `UnqualifiedCycloidError` with the reason
  "the angle solve did not converge within max_iterations=...". The two other failures, "brachistochrone physical solution is outside
  numeric range" and "brachistochrone endpoint residual is unresolved", also become `UnqualifiedCycloidError`. Its message is
  "brachistochrone reference is unqualified: " followed by the reasons of the failed checks, for example "the endpoint residual is
  unresolved: an endpoint error exceeds endpoint_tolerance times its distance".
- Static checks: `run_local_quality_checks.py` runs Ruff, the repository policy check, mypy, the import source check, and import-linter.
- Behavior tests: `run_all_tests.py` runs pytest in its own process tree with a deadline and records the duration of each test file.
- Security checks: `run_security_checks.py` runs Bandit, a credential-name check, and pip-audit.
- Package checks: `run_pre_release_checks.py` builds wheels and source distributions (sdists) from one source snapshot,
  installs them in isolation, and runs smoke tests and the slow end-to-end tests.
  `--release-support` adds the security, Python runtime, and dependency-range stages.
- Nox sessions call the same runners, so each check has one definition.
- Each run writes its reports to a new `.artifacts/YYYY-MM-DD-HH-MM-SS_<lane>/` folder. The checks need no Git metadata.
  The runners print report paths before checks start. Static-quality reports also record their artifact folder.
  Test-folder discovery skips generated results, reports, and artifacts folders in any letter case.
- Requirements: Python 3.12 to 3.14. `uv.lock` records one exact development environment.
- Limits: no package index is selected, so the workspace has no publication step.
  Runtime distributions exclude the quadrotor catalogue snapshots in `examples/`.

[CONTRIBUTING.md](CONTRIBUTING.md) describes the checks and the release procedure.

### Performance work from the audit of 2026-11-11

These entries come from the performance audit of 2026-11-11 and its update of 2026-11-13.

- **Result-signal change:** in `application_examples.uav_product_family`, each product of step 2 draws from its own random stream,
  derived from `random_seed` and the product index, and each genetic algorithm run of step 6 draws from its own stream,
  derived from `random_seed`, the component index, and the run index (`unit_stream`).
  Before, the searches of steps 2 and 6 drew from the one generator of the run in order, and each search continued the draws of the one before it.
  The seeded regions, assignments of the genetic runs, family costs, and cost percentages of the study change once,
  within sampling variation; the search budgets are the same. Reason: independent streams make the products and the runs independent units.
  The stream of a genetic run does not depend on the number of runs per component.
  The step 6 runs still run one after another: a run result holds local functions of the cost search, so a worker process could not return it.
- Add `UavFamilyOptions.workers` (default 1) to the product-family study. More workers grow the step 2 solution spaces of the products
  in a process pool. The results do not depend on the worker count. The progress block of a product prints when that product ends,
  and the search times include the contention of the other processes. With 3 iterations of 40 samples per phase,
  five workers cut step 2 from about 15 s to about 8 s. `grow_solution_spaces` takes the run entropy instead of a generator.
- `uav_seed_search.uav_variant_evaluator` returns an evaluator that can be pickled: its model call is a `functools.partial`
  of a module-level function instead of a local closure. The responses do not change.
- Tutorials 02, 03, 04, 06, 07, and 09, `starting_recipes.py`, `surrogate_regression.py`, `steepest_descent.py`, and
  `visualize_benchmark_functions.py` import Matplotlib and the plotting views only when they need them. Before, every import of these scripts loaded them.
  An import without figures took about 1.2 to 1.8 s instead of 2.1 to 2.6 s. Numbers and figures do not change;
  an environment without a working Matplotlib now fails at the first figure, not at import.
  The tutorials and `run_region` load Matplotlib when they draw a figure. A default call draws figures, so only a call with
  `results_folder=None`, `show_figures=False`, and `keep_figures=False` avoids the import.
  `visualize_benchmark_functions` loads it when `run()` starts or a plot helper runs.
  `inspect_optimization_decisions.py` imports Matplotlib at module import again, because its default run draws figures.
- Add the option `hulls` to `quadrotor_uav.quadrotor_uav_model`, `drone_individual_design_model`, and `uav_seed_search.uav_variant_evaluator`,
  and the option `hull` to `component_physical_feasibility`: preloaded catalogue facets from `component_hull_facets`.
  `None` (the default) keeps the file check of every evaluation. Preloaded facets skip it, but do not detect a catalogue file
  that changes during the run. `quadrotor_uav_model` also scores the blocks of its validated design matrix without validating each block again.
  A one-row model evaluation took about 1.3 ms with preloaded facets instead of 2.1 ms; a one-row hull score about 0.14 ms instead of 0.39 ms.
  Scores and measures do not change.
- The seed search `run`, the product-family study, its `hull_constraint` functions, and its step 7 product models load the catalogue facets once.
  Before, each one-row evaluation and constraint call checked the catalogue files. A catalogue file that changes during one of these runs
  is no longer detected, and a missing catalogue raises when `hull_constraint` runs instead of at the first constraint call.
- The product-family study shares the commonality searches of steps 3 and 5: one memoizing finder per component (`memoized_common_design`)
  answers each subset of regions once. Before, step 5 searched again every subset that step 3 had searched. Covers, witnesses, stop reasons,
  and the workflow counters do not change; the reported time of step 5 now counts only its new searches. In a small run, step 5 took 0.02 s instead of 5.6 s.
  `component_family_search` and `commonality_heuristic` take an optional `finders` mapping.
- Add `UavFamilyOptions.share_metaheuristic_answers` (default `False`): the genetic runs of one component in step 6 share one memoizing
  commonality finder. Assignments and costs do not change. Tradeoff: the run times of the later runs no longer describe independent runs.
  With three runs per component in a small run, step 6 made 94 commonality searches instead of 245.
- Add the option `executor` (default `None`) to `simple_examples.benchmarking_solution_compensation_spaces.run_compensation_sweep`
  and `simple_examples.benchmarking_surrogate.run_surrogate_sweep`. `None` keeps the serial loops and their progress timing.
  An executor runs one task per preparation and per run of a benchmark (compensation) or per benchmark and run (surrogate);
  the results do not depend on it.
  With an executor, progress reports arrive in the calling process after each unit, in benchmark and run order.
  With four processes, the compensation `FAST_FIRST_RUN` took 2.7 s instead of 5.8 s (measured again for the three-policy study).
- Add the keyword `workers` (default 1) to `application_examples.continuous_area_stiffness.run`. More workers run the independent runs
  of the study in a process pool; the study record is the same for every worker count. The model and the region factories of a run are
  now `functools.partial` objects of module-level functions, so a run result can be pickled. With four workers, 6 runs with 20 iterations
  per phase took 28 s instead of 46 s. The progress records of the searches stay in the worker processes.
  Each run line reports the time that its run took in its worker process, not the wait of the parent process.
- `UavFamilyOptions.share_metaheuristic_answers=True` now also shares the solved assignments between the genetic runs of one component in step 6
  (`optimize_component_product_family_metaheuristic_runs` with `share_solved_assignments=True`). Before, the flag shared only the commonality
  searches, and every run solved each assignment again. Assignments, designs, and costs do not change. Tradeoff, as before: the run times and the
  work counters of the later runs no longer describe independent runs, so the default stays off. Step 6 now runs the runs of each component in one
  library call with either setting, and the run time of each run is the time that the library records (`diagnostics.elapsed_seconds`).
  With five runs per component on regions of 10 iterations with 100 samples and 50 evaluations per cost search, step 6 with the flag made
  226 instead of 631 assignment evaluations and took about 14 s instead of 37 s.
- Add `UavFamilyOptions.separable_group_searches` (default `False`) to the product-family study. By default, steps 3 and 4 minimize the cost
  of each assignment in one joint search over all its groups, so every assignment that holds a group searches that group again.
  With the option, each group with a witness (component route) or a nonempty box intersection (box route) gets one search of its own width,
  and every assignment starts from, and is checked at, the joined group designs (`separable_box_family`, `separable_group_starts`,
  `assembled_group_designs`). The cost is a sum of group costs with per-group constraints, so the cheapest block of a group does not depend on
  the other groups. Tradeoff: both searches are local, so designs and costs can differ from the joint search, mostly at the level of the search
  tolerances, and the candidate records hold the check of the assembled design instead of a joint search output. Step 6 keeps the joint search.
  On regions of 10 iterations with 100 samples, the component cost searches of step 3 took about 22 s instead of 47 s with equal or lower costs,
  and the box family about 2.5 s instead of 4.3 s with equal costs.
- `uav_seed_search.repair_seed` keeps the deficits of the last `d + 2` distinct rows of its phase I repair, keyed by their exact bits.
  Before, it kept only the last row, so the forward-difference step in the margin `s`, which leaves the design unchanged,
  evaluated the base design again in every iteration. The repaired designs, margins, and solver statuses do not change.
  Result-signal change: the repair makes about one model evaluation fewer per iteration; on the five stored starts,
  755 to 1017 instead of 799 to 1078 model evaluations.
- Add `UavFamilyOptions.search_history_limit` (default `None`) and the keyword `history_limit` of `hybrid_family_optimizer`.
  Before, every pattern search of the study (cost searches, recoveries, and independent-design searches) kept one record per iteration
  with its poll matrix in the result. A positive limit keeps only the latest records (`PatternSearchOptions.history_limit`).
  Designs, costs, and evaluation counts do not change; only the stored diagnostics are shorter. The default keeps every record.
  In the component family of step 3 on regions of 10 iterations with 100 samples, a limit of 1 kept 11 of 1,047 records.
- `uav_product_family_figures` draws each box as one line artist: the edges of a box share one line, separated by NaN rows,
  and the corner pairs of the edges are computed once per width. Before, each box was 4 (2-D) or 12 (3-D) line artists,
  each found by testing all 16 or 64 corner pairs. The drawn edges and the axis limits do not change; a dash pattern can
  start an edge at another phase.
- `uav_product_family_figures.draw_family_figures` reconstructs each planar region and the catalogue hull once per call and keeps
  its drawn polygons (2-D boundary order or 3-D facet polygons) with it. Before, the summary and the assignment figures reconstructed
  the same regions again, and every drawn hull ran Qhull again for its vertex order or facets. The figures do not change.
  With the one-line boxes above, the 130 figures of a small run with case figures took about 16.7 s instead of 21.5 s.
- `application_examples.continuous_area_stiffness.run` plots no figure when no file, no window, and no returned record can hold one:
  with `results_folder=None`, `show_figures=False`, and `keep_figures=False`. Before, it built the summary figures, sampled the regions of the area figures,
  and, with `case_figures=True`, built the figures of each run, and then discarded them all. The metric figures of each run stayed
  registered in pyplot (32 per run). Result-signal change: such a call no longer prints the line that reports an area figure without
  a sampleable region, and an error in the plotting code no longer surfaces there. Numbers, random streams, and the study record do not change.
  With small settings and `case_figures=True`, a call took 0.22 s instead of 2.8 s and left 0 pyplot figures open instead of 128.
  `ContinuousAreaStudy.figures` now holds only the summary figures that `keep_figures=True` keeps open, as pyplot figures.
  The figures of each run are saved and closed at once and are never returned.
- Add four lessons to `examples/simple_examples` that show the building blocks of solution space optimization one at a time.
  Each prints its numbers, saves its figures, and returns frozen records from lesson functions that draw nothing.
  `trimming_proposals.py` draws every planar and corner trimming proposal for one rejected sample, with its anchor, its cut geometry,
  and the rows that it removes, and shows how the slack moves an anchor. `growth_and_measure_alternatives.py` runs box SSO on an ellipse
  with the volume, conservative volume, and linear growth-rate policies and with the smallest-width measure, from one random stream,
  and compares the growth rates and the returned boxes with the analytic inscribed boxes. `candidate_region_growth_and_update.py` fits
  planar and convex-hull regions to annulus samples, grows and updates them, and trims corner-removal components before and after growth.
  `product_sampling_comparison.py` compares the proposal and membership-test counts of `sample_individual_feasible` and
  `sample_all_feasible` with their expected counts. The corner-removal lesson accepts designs within distance 4 of the origin by default:
  with radius 5, a batch of 50 samples in `[-3, 3]^3` holds almost never a rejected sample, so the lesson would show no trimming.
- Add seven short lessons to `examples/simple_examples`. Each constructs its data, checks its results against an exact reference or
  an invariant, and raises `RuntimeError` with the name of a failed check. Before, no example compared the clique policies, drew
  shared-interval overlays or box-family designs, checked the assignment enumeration or the commonality frontier, or compared a
  surrogate mapping with its model.
  - `product_family_clique_policies.py`: the four clique policies on five constructed site families with a known minimum group count.
    It prints the counters of each run (including `SearchDiagnostics.search_misses`) and saves `clique-policy-evidence.csv` in the run folder.
  - `product_family_component_sharing.py`: commonality validation and assignment optimization of circular solution spaces, with the
    proof of each bound box and the verification evidence of each candidate (figure `component_sharing.png`).
  - `product_family_shared_intervals.py`: the greedy interval grouping and all 63 subsets of six intervals (figure `shared_intervals.png`).
  - `product_family_box_optimization.py`: a two-component box family; every verified cost is compared with its analytic minimum
    (figure `box_family_designs.png`).
  - `product_family_restricted_assignments.py`: `restricted_assignment_schemes` against an exhaustive filter on random allowed sets.
  - `product_family_commonality_frontier.py`: `increase_binary_cardinality` and the superset pruning of `validate_component_commonality`
    on interval products, with a midpoint rule as the solver.
  - `surrogate_mapping_equivalence.py`: a `SurrogateMapping` returns the direct predictions of its fitted linear surrogate exactly,
    and the fit recovers the affine coefficients (figure `mapping_parity.png`).
  The four lessons with figures accept `--no-show`, `show_figures`, and `keep_figures`.
