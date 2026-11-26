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
- Umbrella: `designoptpy` contains no code of its own. It installs `designoptpy-core[all]`, `designoptpy-point[all]`,
  `designoptpy-surrogate`, `designoptpy-sso`, `designoptpy-truss`, and `designoptpy-xray`. It declares no extras.
- Examples (`examples/`, MIT OR Apache-2.0 license, not published): nine numbered tutorials with bounded starting recipes,
  mathematical examples and benchmark studies, and physical applications.
  The applications cover trusses, bars with varying area, a bead slide, car crashes, an X-Ray session, and quadrotor drones.
  The examples have no changelog of their own.
- Learning workflows accept `results_folder` for a new timestamped console log and their figures.
  They keep their existing typed return values and copy no source files into run folders.
  Box and component tutorials expose their typed search settings and random generators.
  Other lessons expose relevant fitting settings, fidelity thresholds, solver limits, and sample counts.
  Tutorial defaults are the lesson configurations, with their analytical problem definitions.
- The default call of every example runs its full example configuration, so it shows the method working.
  Each long study defines `FAST_FIRST_RUN` with small settings, and its script accepts `--fast-first-run`.
  A direct script run and a plain call of an entry function save and show the same output (see the next entry):
  a new `RESULTS/<workflow>/<timestamp>` run folder below the current folder, and the figures or the X-Ray window.
  The examples README lists the run time of each script relative to a reference run, measured with `--no-show`.
  Tests pass their own small budgets, `results_folder=None` or a temporary folder, and `show_figures=False`.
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
    These functions are the `run()` of tutorials 02, 03, 06, and 09, `starting_recipes.run_region`, `inspect_optimization_decisions.run`,
    the new `visualize_benchmark_functions.run`, `continuous_area_stiffness.run`, `uav_product_family.run`,
    `xray_session.run`, and `xray_stored_data.run`.
  - The windows open only after the run folder closes, because an open run folder holds a process-wide lock on the console streams.
    `Console Output.txt` is then complete before a window opens.
  - Large sets of diagnostic figures, the case figures of the continuous-area and drone product-family studies,
    are saved and closed at once. They are never shown or kept. Only the summary figures are shown or kept.
  - The functions draw and save their figures with pyplot interactive mode off (`with matplotlib.pyplot.ioff():`), and then restore the previous mode.
    After `matplotlib.pyplot.ion()`, for example in IPython with a window backend, no window therefore opens before the show step, and `show_figures=False` opens none.
    A call that fails while it draws or saves closes the summary figures that it created, also in `continuous_area_stiffness.run` and `draw_family_figures`.
  - Every script accepts `--no-save` (no file). The scripts with figures or a window also accept `--no-show` (no window).
    A script rejects an option that it does not use. The scripts keep `--fast-first-run`, `--workers`, and their logging setup.
  - Removed keywords, with no alias: `figure_path` (tutorials 02, 03, and 09, and `starting_recipes.run_region`),
    `figure_folder` (tutorial 06 and `inspect_optimization_decisions.run`), `save_directory` and `show`
    (`xray_session.run` and `xray_stored_data.run`), and the fields `create_figures` and `keep_figures` of `UavFamilyOptions`.
    A lesson saves its figures in the run folder, for example `figure.png`, or `dashboard.png` and `line_search.png` in tutorial 06.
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
    designs. Tutorial 09 puts $x_1$ in the top row and writes the bounds of the search result and of the exact interval
    at the bar ends.
  - The figure of tutorial 03 has two panels. The upper panel shows the training data, the true response, both
    predictions, and the band of two Gaussian-process standard deviations. The lower panel shows each prediction minus
    the true response, with the band about zero, so the small differences between the curves become visible.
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
    `visualize_benchmark_functions.run` prints the statistics table and saves and shows a surface and a projection
    figure for each of the four default benchmarks, eight figures in all. Before, the script printed only the table.
  - The summary prints moved from the script main blocks into the entry functions, so the console log records them.
    The tutorials and the truss, quadrotor, seed-search, sphere, product-family, and data-to-model `run()` functions
    print their results on every call, also with `results_folder=None`.
    `run_compensation_sweep` and `run_surrogate_sweep` print their summary tables on every call (formerly only with a run folder).
    `starting_recipes.run_budget_limited_point` now prints its status, point, objective, budget and convergence flags, and objective row count.
    Tutorial 04 names the default threshold in its far-design sentence. Tutorial 07 prints standard-error references for the given
    `sample_counts`, and prints its reproduction line only for an integer `rng`. `xray_stored_data` drops its duplicate `stored rows:` line.
    The numbers do not change.
  - Entry functions check their own inputs before they create the run folder, so such an invalid input creates no folder.
    This covers, for example, `engineering_applications.run`, tutorials 03 and 07, `starting_recipes.run_region`, the benchmark key
    lookups of both benchmark studies (now also in serial mode, before any benchmark runs), the X-Ray workbook and `monitor`, and the
    catalogue facets of `uav_product_family.run` and `uav_seed_search.run`. An input that a library function rejects during the
    run can still leave a run folder with its console log. Tutorial 05 `run()` now raises `TypeError` for evaluator metadata of another type,
    and tutorial 09 `run()` can raise the `RuntimeError` of `sampled_purity`; before, only the scripts raised them.
  - `point_optimization.py` and `starting_recipes.py` call two entry functions, so a script run creates two run folders.
- Fix: in an interactive Python session, a shown X-Ray example window opened and closed at once.
  With `show_figures=True` and `keep_figures=False`, the examples now show the window with an explicit blocking call
  and return when the user closes it.
- **Result-signal change:** the example defaults change from short test budgets to the full configurations.
  Default counts, measures, error curves, statuses, and costs change, and several default runs are long.
  Pass the former values for the former behavior; each `FAST_FIRST_RUN` holds them.
  Tradeoff: on one development computer, the default runs of the surrogate and compensation studies each
  took about 75 to 100 times as long as their fast first runs. The default continuous-area study is estimated at about
  230 times its fast first run; its `FAST_FIRST_RUN` holds small budgets, not the former values.
  - `benchmarking_surrogate.run_surrogate_sweep`: checkpoints 10, 15, 20, 25, and 30 (formerly 10, 15, 20, and 30),
    100,000 test designs (2,000), and Gaussian-process fits that select their kernel and basis (a fixed family).
    The new option `fast_model_fitting=True` restores the fixed family: faster, but it can be less accurate. It is off by default.
  - `benchmarking_solution_compensation_spaces.run_compensation_sweep`: every catalogue benchmark with A-space and B-space
    variables (formerly six), 10 repetitions (2), and 50 A-space samples per repetition (20).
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
- Add `application_examples.uav_product_family.run`: the quadrotor product-family study in seven steps.
  It qualifies the seeds, grows box and component solution spaces, searches the box and component families with a
  linear-program commonality test that includes the catalogue hull facets, optionally develops solution-compensation spaces,
  estimates the fewest designs with cliques, repeats a genetic algorithm study, and optimizes multi-start independent designs.
  Then it compares the family cost with the independent designs and draws the figures (`uav_product_family_figures.py`).
  The default call runs the full study, which is very long; `FAST_FIRST_RUN` and `--fast-first-run` run every step with small budgets.
- **Result-signal change:** `uav_seed_search.uav_problem` requires a racer speed of at least 60 m/s (formerly 75 m/s)
  and a surveyor hover time of at least 50 min (formerly 90 min). The former values suited a model without the rotor-speed cap;
  with the cap, the racer and surveyor frame regions could not overlap those of the other products.
  The repaired seeds of these products change. `uav_problem` also holds the production volumes and the cost parameters of the family,
  and `quadrotor_uav` exposes its component table as `QUADROTOR_COMPONENTS` and the hull facets through `component_hull_facets`.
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
- `simple_examples.benchmarking_surrogate`: each active-learning checkpoint reuses the model that the learner fitted on exactly
  the same rows, and fits a new model only when none matches. Before, every checkpoint fitted a new model on rows that the learner
  had already fitted. After an early stop, budgets with one observed count share one error-rate computation.
  The error rates do not change, because the fit is deterministic for equal rows. The `active-fit` progress stage now starts a
  checkpoint, which can be a reuse. With two benchmarks, budgets (10, 12, 14), and 20,000 test designs, the sweep took 54 s instead of 78 s.
- Tutorials 02, 03, 06, and 09, `starting_recipes.py`, and `visualize_benchmark_functions.py`
  import Matplotlib and the plotting views only when they need them. Before, every import of these scripts loaded them.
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
  An executor runs one task per benchmark repetition (compensation) or per benchmark (surrogate); the results do not depend on it.
  With an executor, progress reports arrive in the calling process after each unit, in benchmark and repetition order.
  With four processes, the fast compensation settings with four repetitions took 4.9 s instead of 10.1 s,
  and four surrogate benchmarks with budgets (10, 12, 14) and 5,000 test designs took 28 s instead of 81 s.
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
