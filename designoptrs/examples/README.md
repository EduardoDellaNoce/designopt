# Native Rust learning path

Start with a physical model, define requirements, then choose a point or a design region.
These lessons run with the Rust compiler and native DesignOptRs crates.
The basic lessons require no Python, external catalogue, display server, or network service at runtime.
The UAV applications use the quadrotor catalogue that the `applications` module bundles, or a caller catalogue folder.
The workbook applications, the data-to-model lesson, and the workbook lesson `surrogate_workbook_layouts` use the
data packaged in this crate.

All designs use `f64` values and one design per matrix row.
All random lessons create a local seeded generator.
Native seeds reproduce native draws. They do not reproduce NumPy's random sequence.

Solution space optimization (SSO) searches for regions of acceptable designs.
A surrogate approximates physical responses from observed input/output pairs.
The point tutorial minimizes a distance and a performance score with the mapped point workflows of `designopt_point::workflow`.
The binary `steepest_descent` shows steepest descent: it moves along the negative gradient, and a line search chooses the step length.

## Run the first lesson

Run these PowerShell commands from the repository root.
Use the existing compiler described in [the development contract](../PORTING.md#local-toolchain).

```powershell
$env:PATH = (Join-Path $env:USERPROFILE '.cargo\bin') + ';' + $env:PATH
# Optional: keep downloaded crates in the repository-local registry cache.
$env:CARGO_HOME = Join-Path $PWD '.cargo-home'
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin tutorial_01_system_mapping
```

The first command adds `%USERPROFILE%\.cargo\bin`, where the rustup installer puts `cargo`, to `PATH` for this process only.
If `cargo` is installed in another folder, put that folder on `PATH` instead.
The `CARGO_HOME` line is optional. It selects `.cargo-home`, a repository-local registry cache that Git ignores.
Without it, Cargo uses its default folder `%USERPROFILE%\.cargo`.
Cargo builds into its default folder `designoptrs/target`, which Git also ignores.

Select another binary with `--bin NAME`.

### Saved results and figures

A plain run saves its results and shows its figures:

1. The run creates a new run folder `RESULTS/NAME/YYYY-MM-DD_HH-MM-SS` below the current folder.
   `NAME` is the binary name. The run prints `Run folder: PATH` first.
2. `Console Output.txt` in the run folder records each console line of the run as it prints.
3. A lesson with figures saves its scalable vector graphics (SVG) files in the run folder.
   The figures follow the shapes of `designopt_plotting::style::figure_size`, the DesignOptPy shapes:
   landscape 640 x 396 pixels (width / height is the golden ratio, 1.618) for history, convergence, bar, fit, and cost
   figures and for the SSO metric views with one or two rows; square 480 x 480 pixels for every 3D view, the
   two-coordinate views with one screen scale, and the surrogate prediction-against-truth plots; and portrait
   525 x 850 pixels for tall single-column content. Multi-panel progress views, result dashboards, projection rows,
   tile grids, side-by-side comparisons, SSO metric views with three or more rows, and truss drawings keep a size
   that follows their content (`PANEL_SIZE`, 640 x 480 pixels per panel, where a lesson would otherwise take the
   default size). The title, legend, and notes take their room inside the figure.
4. At the end, a run with at least one SVG file writes `index.html` into the run folder.
   This page is the figure index: it shows every SVG file below the run folder through relative links.
5. The run opens `index.html` once in the default viewer of the operating system and does not wait for it.
   If the viewer does not start, the run prints a note and does not fail.

A lesson that saves results writes `Results.json` after its figures, as its last result file, with `RunOutput::write_results`,
and prints `Results: PATH`. Tutorials 02 to 10 write it, and so do `programming_solver_demos`, `pareto_search_demo`,
`point_gradient_search`, `point_constrained_search`, `point_population_search`, the two two-ellipse lessons,
`data_to_model_to_solution_space`, `application_bead_slide_solution_spaces`, `application_crash`,
`application_crash_workbook`, `application_xray_stored_data`, `application_truss_movable_node_optimization`,
`application_truss_movable_node_solution_spaces`, `application_continuous_area_stiffness`, `bayesian_point_optimization`,
and `application_uav_product_family`.
A lesson whose late analytic check fails still writes `Results.json` before it returns the error.
The file is strict JSON (RFC 8259) in UTF-8 with two-space indentation and sorted keys.
Its envelope has the keys `schema` (`"designopt.run-results/1"`), `run_name` (the binary name),
`implementation` (`"DesignOptRs"`), `elapsed_seconds`, `settings`, and `results`.
JSON has no NaN, no infinity, and no marker for a missing value, so the file writes them as tags:
`{"state": "unavailable"}` for a missing value and `{"state": "nonfinite", "value": "nan"}` (or `"positive_infinity"`,
`"negative_infinity"`) for a NaN or an infinity. The key `state` is reserved for these tags, and the file holds no `null`.
Counts are JSON integers, and measures are floats with a fraction or an exponent.
The module `run_results` builds these values (`number`, `optional_number`, `numbers`, `matrix`, `unavailable`).
The write replaces an earlier `Results.json` atomically, and `--no-save` writes nothing.
DesignOptPy writes the same format; see `designoptpy/packages/designoptpy-core/README.md`, section "Run results files".
The two implementations write equal parsed values for equal inputs, except `implementation`.
The file holds no absolute path and no source text.
`RunOutput::write_results_as(file_name, settings, results)` writes a file of the same format under another plain
JSON file name into the run folder, such as the checkpoints `checkpoint-product-<p>.json` of the UAV product-family
study. The name must end in `.json`, have a nonempty stem, and hold none of `/`, `\`, and `:`, so no name leaves the
run folder or writes a Windows alternate data stream; another name is an input error before anything is written.
`run_results::read_run_results(path)` reads such a file back with the checks of the DesignOptPy reader: at most
`MAXIMUM_RUN_RESULTS_BYTES` (50 MiB), strict JSON (no bare `NaN` or `Infinity`), the envelope keys and the schema, no
`null`, and only the two tags under the key `state`.

A lesson without figures saves `Console Output.txt`, its own result files, such as `coefficients.json` of
`coefficient_extraction`, and, when it writes one, `Results.json`. It opens nothing.
Each run has a new folder, so a run never replaces the files of an earlier run.
When the folder of that second exists already, the run adds the suffix `_001`, then `_002`, and so on, as DesignOptPy does.
The time in the folder name is Coordinated Universal Time (UTC), because the Rust standard library cannot read the local time zone.
DesignOptPy uses the local time, so the folder names of the two implementations can differ by the UTC offset.

The libraries write progress records through the `log` facade (see "Native conventions" in [the workspace README](../README.md)).
`RunOptions::start` installs the run logger of this crate, also with `--no-save`.
The run logger prints each record at or above the run threshold as one line `LEVEL target: message`, for example
`INFO designopt_sso::workflow: box SSO exploration iteration 1: purity=P measure=M`.
`Console Output.txt` records the same line, in console order with the `say!` lines.
The lines have no time stamp, because the Rust standard library cannot format the local time.
`RunOptions::log_level` sets the threshold. The default `Warn` shows warnings, such as SSO rollbacks, and hides the iteration records.
`Warn` is the threshold of a DesignOptPy example that does not call `logging.basicConfig`: its root logger keeps the default level WARNING.
These lessons set `Info`, because their DesignOptPy counterparts call `logging.basicConfig(level=logging.INFO)`,
so their SSO progress appears live:

- `tutorial_02_box_solution_space`
- `tutorial_03_surrogate_model`
- `tutorial_04_multi_fidelity`
- `tutorial_05_compensation`
- `tutorial_06_point_optimization`
- `tutorial_07_batch_analysis` (the SSO iteration records of every case)
- `tutorial_08_requirement_spaces`
- `tutorial_09_component_solution_space`
- `application_uav_seed_search`
- `application_truss_movable_node_optimization` (the point workflows write no `log` record yet, so the console shows only
  the lesson lines; a later library INFO record appears as in DesignOptPy)
- `application_crash`
- `data_to_model_to_solution_space` (also the cross-validation records)
- `two_ellipses_box_requirement_space`
- `two_ellipses_component_requirement_space`
- `product_family_clique_policies`
- `product_family_component_sharing`
- `product_family_shared_intervals`
- `product_family_box_optimization`
- `product_family_restricted_assignments`
- `product_family_commonality_frontier`
- `surrogate_mapping_equivalence`
- the seven surrogate lessons of "Learn surrogate models": `surrogate_workbook_layouts`, `surrogate_linear_model`,
  `surrogate_formula_versus_network`, `surrogate_weighted_cross_validation`, `surrogate_cross_validation_plots`,
  `surrogate_line_search_samplers`, and `surrogate_svm_classifier_views`. The cross-validation and top-down records
  of `designopt-surrogate` then appear live in the lessons that call them.
- `trimming_proposals`
- `candidate_region_growth_and_update`
- `product_sampling_comparison`

No library call of the last three lessons writes an `Info` record today, so the setting changes no printed line now;
it keeps the two implementations equal when a library adds records.
`growth_and_measure_alternatives` keeps `Warn`, because its DesignOptPy counterpart configures the WARNING threshold:
its four searches show warnings, such as a rollback, and hide their iteration records.
A new lesson sets `Info` exactly when its DesignOptPy counterpart calls `logging.basicConfig(level=logging.INFO)`.
These studies print their own ordered iteration lines, so they keep `Warn` with one worker and set `Off` with more workers:

- `application_continuous_area_stiffness`
- `application_uav_product_family`

`Info` records would repeat the study lines, and records from worker threads would break the item order of the progress blocks.
`application_bead_slide_solution_spaces` also prints its own iteration lines. It runs its searches one after another on one thread,
so it keeps `Warn` without a worker option.
`application_truss_movable_node_solution_spaces` also prints its own iteration lines (`--iteration-log`), so it keeps `Warn`;
it has no worker option. Its DesignOptPy counterpart calls `logging.basicConfig(level=logging.INFO)`, but the INFO records of
the SSO searches would repeat its iteration lines. WARN records, such as rollbacks, still appear.
The threshold is process-wide, so the last started run sets it. If a program installs another `log` backend before the first run starts,
the run logger leaves that backend and its threshold unchanged, and library records do not reach `Console Output.txt`.

A saved run can also keep copies of its input files. `RunOptions::archive_files` lists relative file names,
and `RunOptions::archive_search_folders` lists the folders that the run searches in order (default: the current folder).
Before it opens `Console Output.txt`, the run copies each found file to `Files/NAME` in the run folder and keeps its relative folders.
These names are input errors, found before the run folder exists:

- a name that is absolute or empty, or that contains `..`;
- a name whose file resolves outside its search folder, for example through a link;
- two found names with the same destination, compared without letter case, as on the Windows and macOS file systems.

A name that no search folder holds gives the warning record `archive file NAME was not found`, and the run continues without it.
A failed copy removes the new run folder. `--no-save` checks and copies nothing.

Options after the Cargo argument separator `--` change one default each:

| Option | Accepted by | Effect |
| --- | --- | --- |
| `--diagnostics` | Lessons that can retain algorithm evidence | Retain optional algorithm evidence and print selected records. |
| `--no-show` | Lessons with figures | Save the run folder and `index.html`, but do not open the viewer. |
| `--no-save` | Every lesson | Write no file. Without files, nothing opens. |
| `--output DIRECTORY` | Every lesson | Create the run folder below `DIRECTORY` instead of `RESULTS`. |
| `--fast-first-run` | Tutorials 03, 04, 05, 07, 08, 09, and 10, and the continuous-area, bead-slide, movable-node truss, and UAV product-family studies | Run the smaller budget of a first run; `--help` of each binary states it. |
| `--figure-formats LIST` | Lessons with figures | Save each figure in the comma-separated formats of LIST: `svg` (default), or `svg,png` in a build with the Cargo feature `figure-export`, which adds a PNG copy at 2 raster pixels per SVG pixel (200 pixels per inch of the figure sizes, the 200 DPI resolution of DesignOptPy; a 640 x 396 figure gives a 1280 x 792 PNG). A PNG copy holds at most 16384 pixels per side and 16,777,216 pixels in total, so a larger figure gets the largest scale that fits (a multiple of 0.01, below 1 for a very large figure), and its line says so: `PNG: <path> (4711x3533 pixels, scale 1.84: the raster limit)` for a 2560 x 1920 truss figure of `36-coordinate-spatial`. The SVG keeps its nominal size, because a vector figure has no resolution. A PNG copy that cannot be written does not stop the run: its line reads `PNG: <path> not written: <error>`, and the SVG file stays. The list must include `svg`, because the figure index shows the SVG files. `pdf` is a known name that no build writes: no PDF converter matches the SVG renderer, so it is an input error that names the missing PDF backend. |
| `--help`, `-h` | Every lesson | Print the usage text and the accepted options, and start no run. |

For example, this command creates `RESULTS/my-box/tutorial_02_box_solution_space/YYYY-MM-DD_HH-MM-SS`:

```powershell
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin tutorial_02_box_solution_space -- --diagnostics --output RESULTS/my-box
```

The solver still reports its termination, actual work, and final result when diagnostic retention is disabled.
Diagnostics can contain model observations, sampled designs, histories, masks, and timing.
Retention increases memory use.

Each lesson accepts only the options that it uses. A lesson without figures rejects `--no-show` and `--figure-formats`, and a lesson without diagnostics rejects `--diagnostics`.
A list of figure formats that the build cannot write is an input error before the run folder exists, so a run never stops at its first figure for it.
`--no-save` and `--output` both choose where the run saves, so a run accepts at most one of them, once.
Unknown command arguments return an input error.
A lesson reads its command words before it creates the run folder, so an unknown option creates no folder.
The record does not contain the help text, which prints before a run starts, or the error message of a failed run.
A run that fails after its folder exists keeps the lines that it recorded. It writes no figure index and opens nothing.
The steepest-descent lesson, constrained recipe, truss application, crash application (`application_crash`), data-to-model lesson, product-family lessons, and `surrogate_mapping_equivalence` also fail if their known analytic reference check fails.
So do the bead-slide study (straight-line time, time order, shared seed) and the two ellipse lessons (valid initial design,
one region per component group, a box or sampling box inside the design space).
So do `programming_solver_demos`, `point_gradient_search`, `point_constrained_search`, `point_population_search`
(box feasibility only), `point_progress_views`, and `population_progress_views`: each lesson names its checks in its
file header, prints a `Check failed:` line for each failed check, saves its figures and (except the two progress-view
lessons) `Results.json`, and then returns the error.
The ten numerical tool demos also fail if one of their analytic or structural self-checks fails, for example a hull area
other than 2, a Forward Euler energy ratio other than its analytic product, or a truss out of equilibrium
(see "Numerical tool demos").
The point tutorial (tutorial 06) fails when its default `sqp` run without an evaluation budget leaves a returned distance
more than `1e-4` from its analytical reference (2 for distance minimization, 3.5 for score minimization); other solvers only print their gaps.
Tutorials 03, 04, and 07 fail when a lesson identity does not hold: the counted model rows must equal the work that each
method reports, the boundary refit must select `max(band count, min(20, n))` designs, and with both caps no batch case may
evaluate more designs than its evaluation cap. Such a failure is a defect, not a property of the problem.
The steepest-descent lesson deliberately prints a budget-limited pattern-search result after its converged quadratic solve.

## Default runs

A command without options runs the configuration of its lesson or study, so the default run shows the method working.
Tests call the library functions with their own small budgets. They never inherit a study default.
A study with larger budgets prints its budgets at the start and accepts options that replace them.
Its file header and its start line give a fast first run with small budgets.

A default run saves a run folder and opens its figure index, so automated runs opt out explicitly.
The behavior group of the local qualification runs every featureless binary with `--no-save`.
This package's metadata declares that opt-out as `binary_default_arguments`. The runner passes it first and records it with the step arguments.
The continuous-area study and tutorials 03, 04, and 07 also receive `--fast-first-run`, as `binary_arguments` in the same metadata declares,
because their default runs are long in the debug build. They therefore run with `--no-save --fast-first-run`.
The UAV product-family study receives `--preview` in the same way, because even its fast first run is far too long
there. It therefore runs with `--no-save --preview`, which evaluates the stored designs and runs no search.
Tutorials 05, 08, 09, and 10 receive `--fast-first-run` in the same way, as their DesignOptPy counterparts define a
fast first run; the default search of tutorial 09 takes minutes in the debug build. They therefore run with
`--no-save --fast-first-run`.
The bead-slide study receives `--fast-first-run` in the same way, because its default study (200 iterations per phase) is long
in the debug build. It therefore runs with `--no-save --fast-first-run`.
The two movable-node truss studies, `application_truss_movable_node_optimization` and
`application_truss_movable_node_solution_spaces`, also receive `--fast-first-run`: the default optimization lesson runs
up to 100 SQP iterations per problem, and the default solution-space study is very long. They therefore run with
`--no-save --fast-first-run`.
That group requires that each such run writes no file and needs no interaction.
See [the qualification guide](../qualification.md) for the metadata keys.

### Relative run time

A run time depends on the computer and its load.
The tables give each binary as a rough multiple of `tutorial_02_box_solution_space` in the same build.
The first table holds the release build (`cargo run --release`) from the newest series.
The two tables after it hold the debug build from earlier series, with their own reference runs.

The release table comes from runs on 2026-11-27 and 2026-11-28, one at a time, on one development computer with no other heavy work.
It holds every binary and every `--fast-first-run` variant.
The value of a default run below 60 s is the shortest of five runs. A default run of 60 s or more ran once, and its value says "one run".
Each `--fast-first-run` value is the shortest of three runs.
The shortest reference run took 0.092 s.
The binaries with figures ran with `--no-show`, and the other binaries ran without options.
Each run therefore saved its run folder (console record, SVG files, figure index, `Results.json`, and X-Ray bundle), and no viewer opened.
The executables ran directly, so the times do not include the start of Cargo.
Process start and the run folder dominate the short lessons: the shortest runs take about 0.01 s, so their multiples are rough.
This series did not time the `--preview` run of `application_uav_product_family` or any debug-build run.
Another computer or another load changes the times, so read the values as rough ratios.
The default `application_truss_movable_node_solution_spaces` row was timed when its region figures wrote 30 SVG frames per
turn. It now writes a 150-frame half-size GIF turn per spatial figure, which adds 34 to 45 s per region figure and 5 to
9 s per figure without region layers in measured runs on a computer shared with other work (see "Additional engineering
studies"); `--no-rotating-views` skips the turns.

| Binary | Release build |
| --- | --- |
| surrogate_linear_model | about 0.087 |
| tutorial_01_system_mapping | about 0.087 |
| application_beam_point | about 0.098 |
| coefficient_extraction | about 0.098 |
| global_compensation | about 0.098 |
| starting_recipes | about 0.098 |
| application_truss | about 0.12 |
| convex_hull_membership | about 0.12 |
| runge_kutta_oscillator | about 0.12 |
| bounding_box_samples | about 0.13 |
| color_gallery | about 0.13 |
| performance_score_contour | about 0.13 |
| product_family_restricted_assignments | about 0.14 |
| surrogate_workbook_layouts | about 0.14 |
| product_family_commonality_frontier | about 0.15 |
| product_family_shared_intervals | about 0.15 |
| signal_filtering | about 0.15 |
| surrogate_mapping_equivalence | about 0.15 |
| surrogate_weighted_cross_validation | about 0.15 |
| application_bead_descent | about 0.16 |
| application_product_family | about 0.16 |
| product_family_box_optimization | about 0.16 |
| product_sampling_comparison | about 0.17 |
| surrogate_formula_versus_network | about 0.18 |
| application_xray | about 0.20 |
| ellipse_classification | about 0.20 |
| application_truss_cases | about 0.21 |
| learning_response_boundary | about 0.21 |
| product_family_component_sharing | about 0.21 |
| trimming_proposals | about 0.21 |
| tutorial_06_point_optimization | about 0.21 |
| growth_and_measure_alternatives | about 0.22 |
| surrogate_cross_validation_plots | about 0.23 |
| surrogate_line_search_samplers | about 0.27 |
| point_population_search | about 0.32 |
| point_gradient_search | about 0.34 |
| application_crash | about 0.36 |
| surrogate_regression | about 0.37 |
| sampling_methods | about 0.38 |
| tutorial_05_compensation `--fast-first-run` | about 0.40 |
| point_constrained_search | about 0.42 |
| two_ellipses_box_requirement_space | about 0.45 |
| product_family_clique_policies | about 0.46 |
| data_to_model_to_solution_space | about 0.59 |
| application_uav_seed_search | about 0.60 |
| steepest_descent | about 0.64 |
| application_crash_workbook | about 0.68 |
| inspect_optimization_decisions | about 0.77 |
| tutorial_02_box_solution_space | 1 (reference) |
| tutorial_10_independent_replicates `--fast-first-run` | about 1.0 |
| tutorial_08_requirement_spaces `--fast-first-run` | about 1.1 |
| tutorial_05_compensation | about 1.1 |
| tutorial_07_batch_analysis `--fast-first-run` | about 1.2 |
| tutorial_09_component_solution_space `--fast-first-run` | about 1.4 |
| pareto_search_demo | about 1.5 |
| tutorial_04_multi_fidelity `--fast-first-run` | about 1.8 |
| point_progress_views | about 1.8 |
| two_ellipses_component_requirement_space | about 2.1 |
| surrogate_svm_classifier_views | about 2.2 |
| application_xray_stored_data | about 2.7 |
| tutorial_07_batch_analysis | about 2.8 |
| programming_solver_demos | about 2.9 |
| application_truss_movable_node_optimization `--fast-first-run` | about 2.9 |
| tutorial_10_independent_replicates | about 3.0 |
| tutorial_08_requirement_spaces | about 3.9 |
| bayesian_point_optimization | about 4.2 |
| application_truss_movable_node_optimization | about 4.3 |
| candidate_region_growth_and_update | about 4.6 |
| application_continuous_area_stiffness `--fast-first-run` | about 5.2 |
| population_progress_views | about 5.2 |
| tutorial_03_surrogate_model `--fast-first-run` | about 8.2 |
| tutorial_03_surrogate_model | about 16 |
| application_truss_movable_node_solution_spaces `--fast-first-run` | about 17 |
| application_bead_slide_solution_spaces `--fast-first-run` | about 27 |
| tutorial_09_component_solution_space | about 57 |
| application_uav_product_family `--fast-first-run` | about 84 |
| tutorial_04_multi_fidelity | about 96 |
| application_bead_slide_solution_spaces | about 540 |
| application_truss_movable_node_solution_spaces | about 1900 (one run) |
| application_continuous_area_stiffness | about 2900 (one run) |
| application_uav_product_family | about 22000 (one run) |

The debug build is the build of `cargo run` and of the qualification behavior group, which passes `--no-save` instead of `--no-show`.
The two debug tables come from earlier series; the newest series did not measure the debug build again.
In the first debug table, each value is the median of five runs on one computer, measured on 2026-11-26 (three runs for
the continuous-area study and the default `tutorial_09_component_solution_space`), so it is an estimate. The computer
ran other jobs at the same time, so the values spread: the five reference runs took 1.9 to 4.8 s, and the reference took
about 3.0 s. The binaries with figures ran with `--no-show`, the other binaries ran without options, and the executables
ran directly.
The behavior group runs the two UAV binaries with the bundled catalogue; the product-family study runs its `--preview` there.
The debug multiple of the product-family study with `--fast-first-run` is not timed.
`steepest_descent` and `surrogate_regression` are the former tutorials 06 and 03; that series timed them under their former names.

| Binary | Debug build |
| --- | --- |
| starting_recipes, global_compensation, application_beam_point, application_product_family, application_truss, application_xray, learning_response_boundary, application_bead_descent, application_uav_product_family `--preview` | below 0.1 |
| tutorial_01_system_mapping | about 0.13 |
| application_crash_workbook | about 0.09 |
| inspect_optimization_decisions (Bayesian section: 600 acquisition searches in six iterations) | about 0.3 |
| application_uav_seed_search | about 0.3 |
| tutorial_08_requirement_spaces `--fast-first-run` | about 0.4 |
| tutorial_10_independent_replicates `--fast-first-run` | about 0.5 |
| surrogate_regression | about 0.5 |
| steepest_descent | about 0.5 |
| application_xray_stored_data | about 0.5 |
| tutorial_05_compensation `--fast-first-run` | about 0.6 |
| tutorial_09_component_solution_space `--fast-first-run` | about 0.7 |
| tutorial_02_box_solution_space (reference) | 1 |
| tutorial_10_independent_replicates | about 1.6 |
| tutorial_05_compensation | about 1.7 |
| bayesian_point_optimization (rewritten on the library solver; one debug run with `--no-save` took about 13 s) | not timed |
| application_continuous_area_stiffness `--fast-first-run` | about 3.5 |
| tutorial_08_requirement_spaces | about 4.4 |
| tutorial_09_component_solution_space | about 120 |
| application_uav_product_family `--fast-first-run` | not timed |
| application_continuous_area_stiffness (default study, estimated) | about 4200 |

The default continuous-area study is too long for routine timing in the debug build, so its debug row is an estimate.
An earlier series timed, in the release build, the four cases with 500 samples (division counts 1 to 4) and the case with
4 divisions and 100 samples once each with the default budgets. The growth of the time with the sample count at 4 divisions
gave the other cases. The sum over the 20 cases gave a default study about 1200 times as long as the fast first run.
The row multiplies the debug fast-first-run value by that factor.
For the release build, this method gave a much longer default study than the measured run of the release table,
so the debug estimate is probably too high as well.
The fast-first-run row includes the current case figures: the region figures, the metric views of each method, and the
comparison views.
Run the default study with `--release`, or pass `--fast-first-run`.
The default component search of tutorial 09 (300 samples, 20 + 20 iterations) takes minutes in the debug build;
start with its `--fast-first-run`, or run it with `--release`.

The lessons of the next table were timed in earlier series, before `tutorial_02_box_solution_space` gained its sphere part.
Their values are multiples of that shorter reference run, so they do not compare directly with the first debug table.
Five binaries were timed in both debug series: `application_crash_workbook`, `application_xray_stored_data`,
`application_uav_seed_search`, `inspect_optimization_decisions`, and the continuous-area fast first run. Their earlier
multiples were about 9 to 10 times the values of the first debug table.
`bayesian_point_optimization` now runs the library solver with modeled feasibility, so its earlier timings no longer
apply, and its debug multiple is not timed.
Those series timed the ten numerical tool demos in the debug build only.
The rows of the rewritten tutorials 03, 04, 06, and 07 were timed on 2026-11-26 against a new timing of the earlier
reference, on a computer shared with other work: five runs for tutorial 06, three runs for the other rows, and one run
for the default runs of tutorials 03, 04, and 07. Their debug and release runs print the same results.
The rewritten `application_crash` and `data_to_model_to_solution_space` were timed again in the debug build only, on a
computer under varying load (two series of five runs; the data-to-model range spans both series), so their values are rougher.
The bead-slide and two-ellipse rows are medians of three runs on a computer under heavy load from other builds, with the
reference tutorial timed in the same series (0.4 to 1.8 s), so they are rough estimates. The default bead study does ten times
the iterations and twice the samples of its fast first run; run it with `--release`. The component lesson with
`--components 0+1` (one polygon component) takes three to ten times as long as its default run (100 to 190 s in the debug build under load).

| Binary | Debug build |
| --- | --- |
| product_sampling_comparison, growth_and_measure_alternatives | about 0.2 to 0.3 |
| tutorial_07_batch_analysis `--fast-first-run` | about 0.3 |
| trimming_proposals | about 0.4 |
| tutorial_06_point_optimization | about 0.4 |
| application_crash | about 0.5 to 0.8 |
| point_gradient_search, point_constrained_search, point_population_search (two lesson figures with 201 by 201 contour grids) | about 0.5 to 0.9 |
| two_ellipses_box_requirement_space | about 0.9 |
| tutorial_02_box_solution_space with the disk search only (earlier reference) | 1 |
| data_to_model_to_solution_space (rewritten: workbooks, seed search, 4000-row box search, four figures) | about 1.1 to 1.5 |
| point_progress_views (four views and three frame sequences) | about 1.3 |
| tutorial_04_multi_fidelity `--fast-first-run` | about 4 |
| programming_solver_demos (ten solves, five dashboards with 100 by 100 landscapes) | about 5 |
| population_progress_views (six views and six frame sequences) | about 7.5 |
| tutorial_07_batch_analysis (61 figures) | about 7.5 |
| two_ellipses_component_requirement_space | about 10 |
| candidate_region_growth_and_update (planar trimming of 1000 annulus samples, and 11 region grids of 63,001 nodes) | about 13 |
| pareto_search_demo (three searches of up to 100 generations with 40 members) | about 13 |
| tutorial_03_surrogate_model `--fast-first-run` | about 20 |
| application_truss_movable_node_optimization `--fast-first-run` (one run, see below) | about 22 |
| application_truss_movable_node_optimization (default lesson, one run with `--no-save`) | about 34 |
| tutorial_03_surrogate_model | about 40 |
| application_truss_movable_node_solution_spaces `--fast-first-run` (one run, see below) | about 110 |
| application_bead_slide_solution_spaces `--fast-first-run` | about 150 |
| tutorial_04_multi_fidelity (one million candidates per acquisition request) | about 390 |
| application_truss_movable_node_solution_spaces (default study, estimated) | more than 19000 |
| application_bead_slide_solution_spaces (default study) | not timed |
| bounding_box_samples, coefficient_extraction, color_gallery, signal_filtering, application_truss_cases, convex_hull_membership, ellipse_classification (numerical tool demos) | about 0.1 to 0.25 |
| runge_kutta_oscillator, performance_score_contour (numerical tool demos) | about 0.35 |
| sampling_methods (numerical tool demo: three hit-and-run chains) | about 1.7 |
| surrogate_workbook_layouts, surrogate_linear_model, surrogate_cross_validation_plots (timed under full processor load, see below) | about 0.1 to 0.3 |
| surrogate_formula_versus_network, surrogate_weighted_cross_validation, surrogate_line_search_samplers (timed under full processor load) | about 0.3 to 0.8 |
| surrogate_svm_classifier_views (timed under full processor load; the two figure grids take most of the time) | about 16 |
| product_family_clique_policies | about 1 |
| product_family_component_sharing | about 0.2 |
| product_family_shared_intervals, product_family_box_optimization, product_family_restricted_assignments, product_family_commonality_frontier, surrogate_mapping_equivalence | about 0.03 to 0.05 |

The seven surrogate lessons were timed in the debug build only, in two series of five runs each, while the computer
ran at full processor load. Single runs of the reference lesson varied between 0.4 and 2.6 s, so their multiples are rough.
The SVM lesson classifies 40401 grid designs for its 2-D figure and 68921 for its 3-D figure; with `--no-save` it draws
no figure and takes about as long as the reference lesson.

The four movable-node rows come from one debug run each on a computer shared with other work, divided by the median of
five reference runs of the same session (1.3 s). The fast first runs saved their run folders with `--no-show` (planar
trusses, so no rotation was written). The default optimization lesson ran with `--no-save`; its SQP displacement
problem then stopped with `numerical_error` after 6107 model rows. The default solution-space row is an estimate: its
searches ran with 5 instead of 300 iterations per phase (417 s), scaled linearly to 300 iterations, without the figures;
its four rotation sequences add the region turns described in "Additional engineering studies".

## Follow the tutorials

Read each file's module description and `main` documentation before changing its inputs.
The defining algorithm calls and decisions remain visible in each file.

| Order | Binary and source | What the lesson teaches | Reference and limits |
| --- | --- | --- | --- |
| 01 | [tutorial_01_system_mapping](src/bin/tutorial_01_system_mapping.rs) | Map beam dimensions to responses. Convert limits to signed deficits. Fix a coordinate. Draw a Latin hypercube. | A 0.04 m by 0.08 m steel section has mass 25.12 kg for the stated one-metre beam. Linear small-deflection theory applies. |
| 02 | [tutorial_02_box_solution_space](src/bin/tutorial_02_box_solution_space.rs) | Grow, sample, evaluate, label, and trim a box in the unit disk, then in the sphere of radius 5 in three variables. Validate each box with separate random draws and compare it with its analytic reference in one table. A saved run draws the sphere, the returned box, and the largest cube in 3-D, the convergence views of the sphere search, and three coordinate-pair projections, and writes `Results.json`. | The largest square inside the unit disk has area two; the largest cube inside the sphere has the half-width `5/sqrt(3)` and the volume 192.45. A box volume is exact, so a ratio above one proves that the box holds bad designs. A sampled candidate need not remain entirely inside the disk or the sphere, and a completed search does not establish purity or convergence. |
| 03 | [tutorial_03_surrogate_model](src/bin/tutorial_03_surrogate_model.rs) | Learn a surrogate of the distance `d = abs(x)` of three variables in two active-learning stages: top-down learning from 10 random designs, then a boundary-band refit (`select_boundary_band`, at least 20 designs near a limit) and a second stage. Validate the labels of the hollow sphere `2 <= d <= 5` of both models on the same random designs. Options select the quadratic or a feedforward network, the band (`none` runs one stage), and the budgets. Read tutorials 01 and 02 first. | The quadratic `10/7 + d^2/7` equals the distance on both spheres, so it labels every design correctly. The validation error rates are estimates on random designs, and a rate of an empty class is `nan`. |
| 04 | [tutorial_04_multi_fidelity](src/bin/tutorial_04_multi_fidelity.rs) | Train a surrogate of the distance (active learning or a Latin hypercube; a polynomial or a cascade-forward network), calibrate its score threshold with `find_uncertainty_score_with`, and run box SSO from one generator state with the true model, the surrogate only, and multi-fidelity replacement. Count the true-model rows of each method. Read tutorials 01 to 03 first. | The largest cube in the ball `d <= 5` has volume `(10/sqrt(3))^3`, about 192.45; a larger box holds bad designs. Without an observed calibration error, every query goes to the true model. Sampled purity is a check, not a certificate. |
| 05 | [tutorial_05_compensation](src/bin/tutorial_05_compensation.rs) | In the sphere of radius 5, hold the A-space `[x1, x2]` fixed and search the B-space `x3` for a witness. Compare a compensation box in the A-space with a full-design box, validate both, and draw them with their analytic references (`a_space_boxes.svg`). `--fast-first-run` uses 5 instead of 20 iterations per phase. | The A-space designs with a witness fill the disk `x1^2 + x2^2 <= 25`; its largest square has the area 50, wider than the projection of the largest cube (half-width `5/sqrt(3)`). The row `[0, 0]` must have the deficit -1, or the binary fails. A failed witness search is inconclusive. |
| 06 | [tutorial_06_point_optimization](src/bin/tutorial_06_point_optimization.rs) | Minimize the distance under the shell limits `2 <= d <= 5` (`optimize_quantities_of_interest`) and the performance score (`optimize_performance_score`) from `[3, 1, 1]` with one point solver, and check both candidates independently. `--solver` takes every name of `PointSolver::from_name`. Read tutorials 01 and 02 first. | The distance minimum is 2 and the score minimum lies at `d = 3.5` with the score -0.5, a kinked minimum. The exact requirement check has no tolerance. Bound-only and unconstrained solvers ignore the shell limits. |
| 07 | [tutorial_07_batch_analysis](src/bin/tutorial_07_batch_analysis.rs) | Run the packaged six-case workbook (`data/batch_tutorial_sphere.xlsx`) or another case table as one box or component SSO batch from one generator state, with optional iteration and sample caps. Print the case-limit warnings and the executed settings, and save the comparison, sensitivity, and case figures. Read tutorial 02 first. | No analytic reference: a sensitivity study. A cap can make cases equal, and the sensitivity figures read the executed options. One run per case gives no replicate evidence. |
| 08 | [tutorial_08_requirement_spaces](src/bin/tutorial_08_requirement_spaces.rs) | Separate performance satisfaction, physical feasibility, acceptance, and usefulness on four controlled rows. Then search a box under each rule Omega0 to Omega3 in a problem with a ball of good designs and a ball of physically feasible designs, validate each box (sampled purity and useful fraction), and draw the four boxes with both balls. `--fast-first-run` uses 100 samples and 5 iterations per phase. | Four input rows cover every performance/physical label combination. The selected rule changes labels, not physical evidence. No closed-form box exists, so the table has no reference or ratio; purity and useful fraction are Monte Carlo estimates. |
| 09 | [tutorial_09_component_solution_space](src/bin/tutorial_09_component_solution_space.rs) | Search the coupled components `{[x1, x3], x2}` in the sphere of radius 5: a planar region for `[x1, x3]` and a corner-removal interval for `x2`. Validate sampled combinations and compare the product with the analytic product. A saved run draws both components with their definition samples, the convergence views, and the evolution of the first component, and writes `Results.json`. `--fast-first-run` uses 100 samples and 5 iterations per phase. | The best disk-times-interval product has the disk radius `5*sqrt(2/3)`, the interval half-width `5/sqrt(3)`, and the volume 302.30. The product volume is a Monte Carlo estimate unless both component measures are exact, so a ratio above one proves bad designs only for an exact product. Finite samples do not certify all combinations. |
| 10 | [tutorial_10_independent_replicates](src/bin/tutorial_10_independent_replicates.rs) | Repeat a paired batch over independent seeds `4, 5, ...`; summarize means, standard deviations, standard errors, and paired differences of the last sampled volume before trimming. The run writes `Results.json`. `--fast-first-run` runs 3 instead of 10 replicates. | No analytic reference. Fewer than two available replicates give unavailable deviations, not zero. Pairing reduces the variance of a difference only for positively correlated outcomes. |

The sequence corresponds to the concepts in the DesignOptPy tutorials.
These native lessons use current Rust interfaces and explicit native algorithm choices.
These choices preserve the learning objective.
The native lessons teach the same lessons as the DesignOptPy tutorials with native interfaces.
Their numbers differ, because native seeds do not reproduce NumPy random streams.

Tutorial 09 uses the lesson budget of the DesignOptPy component tutorial: 300 model rows per iteration and
20 exploration and 20 consolidation iterations, or 100 rows and 5 + 5 iterations with `--fast-first-run`.
The default search takes minutes in the debug build, so start with the fast first run or add `--release`.
It keeps the library measure settings and states the planar trimming slack 0.5 explicitly.
Its printed workload states these choices.
It prints a component measure as unavailable if the initial geometry work limit prevents measurement.
An unavailable measure is distinct from a measured zero. The typed termination remains visible.
Each component measure prints with `exact` and its standard error. Component `i` estimates a Monte Carlo
measure with the seed `trimming.measure.seed + i`, so the product of the two estimates has no bias from a
shared stream, but it is still an estimate: its ratio to the analytic product can exceed one by sampling error
alone. Only an exact product volume above the reference proves that the product holds bad designs.
The complete cut-direction and anchor search remains enabled.
Noisy Monte Carlo measure rankings can select different geometry.
`options.trimming.measure.number_samples` sets the ranking sample count. Fewer samples cost less and can change the retained region.
The evolution view classifies each drawn region on a grid of 101 x 101 nodes instead of the library default
(step 0.001, about one million nodes), so it classifies about one percent of the nodes; the coarser grid changes
only the drawn boundary detail, not the search.

The module `ellipses` holds a small requirement-space model in two design variables.
`two_ellipses_requirement_space(designs, &TwoEllipses)` returns one performance measure and one physical
feasibility measure per design: the normalized squared radius of the design in each of two rotated ellipses.
A measure of at most one means inside or on that ellipse, so the upper limit one makes a design good or physically feasible.
Tutorial 08 labels fixed rows; this model gives each requirement-space rule a continuous region to search.
The lessons `two_ellipses_box_requirement_space` and `two_ellipses_component_requirement_space` search it (see
"Continue with a bounded workflow"). `EllipseDefinition::outline` gives the boundary points of an ellipse for their figures,
and `parse_component_groups` reads the component groups of `--components`: commas separate the groups, and `+` joins the
zero-based variables of one group in the coordinate order of the component (`0,1`, `0+1`, `1+0`, `1,0`).
`TwoEllipses::default()` holds the ellipses of the DesignOptPy model, and its tests compare the measures with DesignOptPy values.

```powershell
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin two_ellipses_box_requirement_space -- --requirement-space Omega1
cargo run --release --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin two_ellipses_component_requirement_space -- --components 0+1
```

The module `sso_figures` turns SSO results into figures. `box_run_history` and `component_run_history` convert a
result into a `designopt_plotting::SsoRunHistory` for `sso_metric_views` (the single-run views) and
`sso_comparison_views` (several runs); `box_metrics_history` and `component_metrics_history` convert precomputed
metrics. The per-iteration views need `retain_history` (box) or `retain_iterations` (component); `IntervalBounds`
also needs `save_candidate_box_before_trim` and `save_candidate_box_after_trim`. `component_evolution` draws the
initial, grown, and trimmed regions of chosen components and iterations with the evaluated samples; it needs
`retain_regions`, `retain_samples`, and `retain_evaluations`, and reports missing evidence in its result (the partial
policy draws each region state whose regions are retained). Three coordinates draw a cube (each axis normalized
separately, with design-space ticks) without the region at the start, which a surface cannot show as an outline, so
that region is not classified for them. The
functions write nothing: a lesson saves each `NamedPlot` with `out.write_svg(&format!("{}.svg", view.name),
&view.plot)`, which also creates the subfolders of names such as `Component0/Iteration1`.
`region_slice` classifies a whole candidate region of one to three coordinates on a grid for the region figures of the studies,
and `region_outline_2d` returns the outline polylines of a two-coordinate region, which the bead-slide study and the component
ellipse lesson overlay as lines. Both show the labels at grid nodes and certify nothing between them.

The module `batch_figures` draws the figures of an SSO batch. `batch_box_metric_svgs(cases, runs, options)` and
`batch_component_metric_svgs(cases, runs, box_run, normalization, options)` take the declared cases and the completed
runs, select the families (`individual`, `comparison`, `sensitivity`) and the cases of `BatchFigureOptions`, and return
the single-run views of each drawn run below `<case>/`, the comparison views, and one
`OptionSensitivity/<option>/<reference>/Sensitivity` view per one-option selection, read from the executed options of
the runs. Folder names are encoded with `designopt_plotting::batch::export_component`, and a run without retained
history is left out and named in the comparison captions.

## Continue with a bounded workflow

These short lessons cover the same topics as the DesignOptPy examples.

| Binary and source | What the lesson teaches | Reference and limits |
| --- | --- | --- |
| [two_ellipses_box_requirement_space](src/bin/two_ellipses_box_requirement_space.rs) | Search a box requirement space between a performance ellipse and a physical feasibility ellipse. `--requirement-space` selects the rule Omega0 to Omega3 (default Omega2: accept good designs, count physically feasible designs as useful); `--iterations`, `--samples`, `--growth-rate`, and `--seed` change the search. The figure shows both ellipses, the box, and the initial design with one screen scale on both axes. | The initial design `(10, 6)` is valid. In DesignOptPy the Omega0 to Omega3 boxes have areas of about 14.9, 4.5, 8.2, and 7.9. The box comes from finite samples and certifies nothing. |
| [two_ellipses_component_requirement_space](src/bin/two_ellipses_component_requirement_space.rs) | Group the two variables into components with `--components` (`0,1` default, `0+1`, `1+0`, `1,0`) and search one planar-trimming region per component (default Omega1). One group of both variables gives a convex polygon; the figure draws its outline with `x1` horizontal. | Two one-variable components give a box (product about 4.7 in DesignOptPy); the polygon follows the intersection of the ellipses more closely (area about 7.6). Its search costs three to ten times as much as the default run. A measure can be a Monte Carlo estimate. |
| [data_to_model_to_solution_space](src/bin/data_to_model_to_solution_space.rs) | Read the packaged noisy linear data and X-Ray workbooks ([data](data/README.md)), fit a cross-validated affine model, and write `model_record.json` and `problem_record.json` (`data_to_model` records, shared with DesignOptPy). The box branch searches a seed with the performance-score optimizer, grows a box with the model, and checks it against the reference relation of the packaged data; `--use-xray` computes the workbook projections of the model instead (`--gui` opens the window). A saved run draws the data scatter, the per-fold cross-validation, the model sections, and the projections around the box, and writes `Results.json` as its last result file. `--help` lists the options. | The box describes the model, not the physical system. Purity is a Monte Carlo estimate with a Wilson interval, not a proof. The reference check runs only for the packaged data. |
| [surrogate_mapping_equivalence](src/bin/surrogate_mapping_equivalence.rs) | Fit a linear least-squares surrogate to affine data, install it as the performance model of a `SurrogateMapping`, and compare the mapping response with the direct predictions; draw observed outputs against mapping responses. Options: `--sample-count`, `--noise-scale A,B`, `--seed`. | The two response paths are exactly equal, because both run the same model arithmetic. Without noise the fit recovers `C` and `b` within `1e-9`; noise changes the fit accuracy, not the equivalence. Agreement with the mapping says nothing about an unseen physical system. |
| [inspect_optimization_decisions](src/bin/inspect_optimization_decisions.rs) | Read retained records of limited-memory BFGS, Nelder-Mead, box search, and Bayesian optimization; draw the Bayesian frames. | The quadratic minimum `[0.25, -0.5]` and the Forrester global minimum near `x = 0.7572` are known. |
| [point_gradient_search](src/bin/point_gradient_search.rs) | Compare steepest descent, conjugate gradients (Fletcher-Reeves), quasi-Newton, and modified Newton in the curved Rosenbrock valley on `[0, 1.5]^2` from `[0.1, 0.5]`. Check each run independently (`point_lessons`), print the Hessian at the minimum, and draw the search paths and the objective errors. Options: `--initial-design X1,X2`, `--max-iterations N`. Read tutorial 06 first. | Minimum `[1, 1]`, `f = 0`. Steepest descent stops at its limit; conjugate gradients stall near the minimum. One start does not rank the methods. |
| [point_constrained_search](src/bin/point_constrained_search.rs) | Compare SLP, SQP, penalty, augmented Lagrangian, and barrier searches on the Rosenbrock valley cut by `x1 <= 0.5`; print the start Hessian and the augmented-Lagrangian multiplier. Options: `--initial-design X1,X2` (with `x1 < 0.5`), `--max-iterations N`, `--move-limit M`, `--relative-move-limit`. | Minimum `[0.5, 0.25]`, `f = 0.25`, multiplier 1. The penalty design lies about `9.5e-7` outside the constraint, close to the tolerance. |
| [point_population_search](src/bin/point_population_search.rs) | Compare a genetic algorithm (40 members), differential evolution (10), and particle swarm (10, velocity bound 0.125) on the Himmelblau function; print the general order-2 stability test of the swarm and the objective rows of each search. Options: `--initial-design X1,X2`, `--seed N`, `--max-iterations N`, `--inertia W`, `--cognitive C1`, `--social C2`, `--velocity-bound FRACTION`, each checked before any search runs. | Four minima with `f = 0`. A work limit is not convergence, and one seed shows one random outcome. |
| [programming_solver_demos](src/bin/programming_solver_demos.rs) | Solve five programs with hand-derived solutions (LP, QP by two routes, SLP, SQP, MMA) and four experiments (one pivot, a larger move limit, the finite-difference SQP Hessian, closer asymptotes); print the LP multipliers and the recovered QP coefficients; draw five result dashboards. | References `[4, 8]`/`-760`, `[2/3, 4/3]`/`-74/9`, and `[4/3, 2/3]`/`17/9`. A finite iteration limit and a stopping tolerance can leave an approximate result. |
| [pareto_search_demo](src/bin/pareto_search_demo.rs) | Search two squared distances with `x1 >= 0.25`, compare the archive with the analytical front, and run the hypervolume targets 0.8 and 0.82. Options: `--seed N`, `--max-iterations N`, `--population-size N`. | Front `sqrt(f1) + sqrt(f2) = 1`, exact hypervolume `1251/1536`. The archive is a finite sample; neither the stall nor the target proves a complete front. |
| [point_progress_views](src/bin/point_progress_views.rs) | Replay steepest descent, SQP, and a summed two-objective search in the gradient, line-search, constraint, and scalarized-objective views, with frame sequences for the index slider. Option: `--max-iterations N`. | The SQP design is `[1.5, 0.5]` on the boundary. The views replay saved records; only the backgrounds call the models again. |
| [population_progress_views](src/bin/population_progress_views.rs) | Replay a genetic algorithm, differential evolution, and particle swarm on the Himmelblau function, and differential evolution on a three-variable sphere, in the stage, population, and objective views, with frame sequences. Options: `--max-iterations N`, `--seed N`. | Every search records exactly its iteration limit. The populations are random outcomes. |
| [application_truss_movable_node_optimization](src/bin/application_truss_movable_node_optimization.rs) | Optimize the movable node positions of a catalogue truss for minimum displacement, minimum mass, and the best combined margin score with SQP or the genetic algorithm. The combined problem starts at the displacement design, away from the kink of the score at the initial truss. | The binary checks that the reported objectives equal the model responses (relative `1e-10`). Each result is a local optimum. `--fast-first-run` stops each problem after 5 iterations. |
| [application_truss_movable_node_solution_spaces](src/bin/application_truss_movable_node_solution_spaces.rs) | Compare a box solution space with planar-trimming and corner-removal component solution spaces, one component per movable node, for displacement, mass, or combined limits, and draw the regions at the nodes that they move. | Finite sampling estimates the regions and certifies nothing. The default study is very long; see "Additional engineering studies". |
| [application_xray_stored_data](src/bin/application_xray_stored_data.rs) | Evaluate the crash model once, bind the rows to X-Ray, and explore and trim them without a model. `--workbook FILE` reads another `.xlsx` or `.ods` crash workbook, `--monitor N` replaces the workbook monitor, and `--gui` (with `--features gui`) opens the native window on the stored rows. A saved run exports the bundle into the `xray_stored_data` subfolder of its run folder and then writes `Results.json` into the run folder. | Default 50000 rows, as in the Python example. Rows are tested designs only. The workbook must declare the five crash variables, one impact speed, and three quantities; another workbook fails before the run folder. |
| [surrogate_regression](src/bin/surrogate_regression.rs) | Fit polynomial and Gaussian-process response models to a cubic spring law and compare independent midpoint prediction errors (formerly tutorial 03). | The spring law lies exactly in the degree-three polynomial basis, up to floating-point error. A predictive deviation does not certify the prediction error. |
| [steepest_descent](src/bin/steepest_descent.rs) | Minimize a bounded quadratic with steepest descent and a line search, draw the history and the result dashboard, and inspect a one-call pattern search (formerly tutorial 06). | The exact minimum is `[1,-2]`. A feasible incumbent returned by a work limit does not establish an optimum. |

Run the data-to-model lesson in its two branches from the repository root:

```powershell
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin data_to_model_to_solution_space
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin data_to_model_to_solution_space -- --use-xray
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --features gui --bin data_to_model_to_solution_space -- --use-xray --gui
```

The X-Ray branch registers the fitted model as the evaluator `examples.noisy_linear_surrogate`, version `1`, so the
native window evaluates the model when the box or a limit changes. A saved X-Ray run exports the bundle into the
`xray_data_to_model` subfolder of its run folder; `Results.json` in the run folder names that subfolder.
`--seed-max-evaluations N` caps the solver rows of the seed search;
a small allowance can return the design-space midpoint itself as the seed. The two records hold numbers and text only:
`LinearModelRecord::from_json(...)?.predict(designs)` rebuilds the model predictions without the model type, and the
DesignOptPy lesson reads the same files.

[starting_recipes](src/bin/starting_recipes.rs) minimizes a constrained quadratic using native sequential quadratic programming.
It separately prints physical feasibility, final independent checks, stationarity, complementarity, and termination.
The exact optimum is `[0.5,0.5]` with objective 0.5.
The total callback-row budget covers objective and constraint work. Counts retain both channels separately.

[learning_response_boundary](src/bin/learning_response_boundary.rs) adds observations near an uncertain response boundary.
It evaluates `y=x^2` and seeks the acceptable interval for `y <= 0.25`.
Three initial observations and six one-row updates permit at most nine response rows.
The learner retains an evaluation ledger and can retain proposal and training histories.
The exact interval is `[-0.5,0.5]`.
Acquisition scores and predictive deviations guide sampling; neither proves classification accuracy.

## Inside the solution space searches

These lessons show single steps of the solution space searches on small problems with known answers,
as the DesignOptPy lessons of the same names in `simple_examples` do.
Each prints the DesignOptPy lines with the same wording and number formats; the numbers can differ where random draws enter,
because the `ChaCha8Rng` and NumPy streams differ. Each checks its invariants and returns an error when one fails.

| Binary and source | What the lesson teaches | Reference and limits |
| --- | --- | --- |
| [trimming_proposals](src/bin/trimming_proposals.rs) | Place planar and corner trimming proposals around one rejected sample, with the slack rule, and print the removal mask and geometry of each. One figure per kind (planar, corner in two and three coordinates) has one panel per proposal; `--no-cut-geometry` hides the cut line, direction, and corner. | The planar normals and anchors and the slack-1 corner anchors depend on the fixed rows only, so they equal the DesignOptPy values (the `designopt-regions` test `trimming_lesson_proposals.rs`). The sample bounds, padding rows included, cap some slack-0.5 corner anchors, so those anchors and the removal counts can differ. Preferred keep evidence guides a cut but does not guarantee that a keep row survives. Proposals classify points only. |
| [growth_and_measure_alternatives](src/bin/growth_and_measure_alternatives.rs) | Run box SSO four times from one generator state on the ellipse `x1^2 + 4 x2^2 <= 1`: the volume, conservative volume, and linear growth models, and the smallest-width measure. Compare the growth rates and the returned boxes. | The largest inscribed box has area 1 (widths 1.414 and 0.707); the inscribed square of the largest width has width 0.894. Each box is sampled evidence; the printed corner check of the ellipse is exact for each box. |
| [candidate_region_growth_and_update](src/bin/candidate_region_growth_and_update.rs) | Fit planar and convex-hull regions to annulus samples and grow them; update them with a narrower batch; trim, grow, and trim again two corner-removal components. `--samples N` sets the annulus batch size (default 1000). | Planar trimming excludes the rejected center; the hull keeps it. Counts describe the drawn samples, and a planar measure is a Monte Carlo estimate. A hull needs three noncollinear acceptable samples, so a small `--samples` value can stop the run with an error. The corner lesson uses the acceptance radius 4, because the reference radius 5 almost never trims. |
| [product_sampling_comparison](src/bin/product_sampling_comparison.rs) | Sample a product of three analytic component regions with `sample_individual_feasible` and `sample_all_feasible`, and compare the measured proposals and membership tests with their expectations. | For 200 designs, about 1155 component proposals against about 1273 complete designs (3820 tests); joint acceptance `pi/4 * 0.4 * 0.5 = 0.157`. A sampler counts whole batches, so a measured count can differ from the expectation. |

## Learn surrogate models

These seven short lessons port the surrogate lessons of the DesignOptPy `simple_examples`. Each one prints the same
quantities in the same order as its DesignOptPy counterpart, and each one with random data uses the seed of that lesson.
Native seeds do not reproduce NumPy samples, so the printed values differ. Six binaries end with their analytic checks
and return an error when one fails. The SVM lesson has no analytic reference; it only rejects a sample with one class.

| Binary and source | What the lesson teaches | Reference and limits |
| --- | --- | --- |
| [surrogate_workbook_layouts](src/bin/surrogate_workbook_layouts.rs) | Read paired design and measure data from a one-sheet workbook with a header and zero-based measure columns 3 and 4, and from a two-sheet workbook without a header. Read the one-sheet file again with the wrong header choice and inspect the row diagnostics. | Both layouts give equal matrices; the header read as data is the invalid row 0. The bundled workbooks are described in [data](data/README.md). The checks cover these two files only. |
| [surrogate_linear_model](src/bin/surrogate_linear_model.rs) | Fit an affine model to ten nearly collinear designs. Print the coefficients, the residuals, and the two combinations that the data fix. | The slope sums are near 10 and the shifted intercepts near 100 and 300. The individual coefficients depend on the noise and are not checked. |
| [surrogate_formula_versus_network](src/bin/surrogate_formula_versus_network.rs) | Compare the default quadratic formula without cross term with a cascade-forward network on `x1^2 + 0.5 x2 + x1 x2`. | No formula without interaction gets below the test RMSE `1/12` over the unit square. The network result depends on its seed; neither error holds outside the square. |
| [surrogate_weighted_cross_validation](src/bin/surrogate_weighted_cross_validation.rs) | Cross-validate ordinary and inverse-variance-weighted line fits on identical folds with the same diagnostic weights, then repeat both fits on 100 new data sets. | The Gauss-Markov theorem (Aitken form) expects the weighted fit to be closer on average. One data set can favor either fit. |
| [surrogate_cross_validation_plots](src/bin/surrogate_cross_validation_plots.rs) | Cross-validate an affine model of noisy data and draw the scatter matrix, the per-fold held-out predictions, and the model sections. | True coefficients are known; every slope lies within 1 of its true value. The intercept is poorly determined and is not checked. |
| [surrogate_line_search_samplers](src/bin/surrogate_line_search_samplers.rs) | Call the limit and exploration line-search samplers on a quadratic surrogate, then use the limit sampler as the limit selector of top-down learning. | The quadratic surrogate is exact, so the predicted boundary is the true boundary `x2 = 0.2 - x1^2`, `x2 = 0.8 - x1^2`. The run evaluates 12 to 16 designs. |
| [surrogate_svm_classifier_views](src/bin/surrogate_svm_classifier_views.rs) | Fit support vector machines to a circle and a sphere and draw the accepted region, the training data, and the support vectors. Options `--samples N` and `--seed S`. | Training accuracy is not validation. The drawn boundary is interpolated on a grid of 201 (2-D) or 41 (3-D) nodes per axis. A sample with one class is an input error. |

## Integrate expensive models and global adjustments

[bayesian_point_optimization](src/bin/bayesian_point_optimization.rs) runs the library solver `designopt_point::bayesian`
with `BayesianOptions::modeled_feasibility`. It is the port of the DesignOptPy lesson
`examples/simple_examples/bayesian_feasibility_search.py`.
The dimensionless problem forbids `(0.3, 0.7)` while minimizing `(x - 0.5)^2` on `[0, 1]`, with the inequality
`0.04 - (x - 0.5)^2 <= 0` and the tolerance 0. Its exact feasible minimum is 0.04, at either interval boundary.
The two supplied initial designs `0.45` and `0.55` are infeasible, and `initial_evaluations = 2` adds no other row.
Each iteration fits one Gaussian process to the objective and one to the constraint residual. The acquisition search has
no constraint and makes no constraint query. Before an evaluated feasible observation exists, the search score is the
probability of feasibility `PF` (kind `feasibility`); after one exists, it is the expected improvement over that observed
feasible incumbent times `PF` (kind `feasibility_weighted`), the expected feasible improvement. Both terms use latent
predictive deviations. The probability assumes conditionally independent models and does not certify feasibility: only
evaluated feasible rows can become the incumbent, and an acquisition maximum remains a proposal.
The run prints the status, the objective and constraint rows, the model fits, the acquisition rows, the iterations, the
analytic optimum, and the best feasible observation with its residual; `--diagnostics` adds one line per iteration with
the score kind, the largest `PF` among the candidates, and the converged acquisition searches. A saved run writes
`bayesian_observations.svg` (feasible observations as green circles, infeasible ones as red crosses, the analytic optima
as dark plus signs) and `Results.json` with the settings and the keys `status`, `n_iterations`, `model_fits`,
`acquisition_rows`, `best_feasible`, `observations`, and `acquisition_kinds`, the keys of the DesignOptPy lesson.
The defaults are 30 iterations, 100 acquisition starts per iteration, one selected design, and exploration 0.2.
The binary option `--trial-batch-size N` sets another start count (it replaces the former `--acquisition-starts N`).
Fewer starts need fewer acquisition rows, but they can miss the best score peak and change the random stream, the
selected designs, and the counts.
`designopt_point::bayesian` provides the general option surface: sampler, acquisition choice and optimizer, exploration
schedule, equality and direct constraints, surrogate constraints, kernel and basis families, the work budgets
`max_model_fits` and `max_acquisition_rows`, and `warm_start_hyperparameters`. See its `bayesian.md`.

[global_compensation](src/bin/global_compensation.rs) supplies an explicit native differential-evolution adapter to the existing compensation evaluator.
It can follow the population stage with native local coordinate polishing.
Tutorial 05 uses the default native sequential quadratic programming compensation search.
Coordinate polling remains an explicit optimizer choice and supplies this example's optional local polishing.
Every global and local probe passes through `CompensationObjective`, which owns actual leaf work and witness evidence.
Typed leaf-row exhaustion propagates without converting it to a generic solver failure.
Final witnesses use the evaluator's configured verification policy.
This example explicitly selects `PhysicalViolationThenPerformance` for both initial starts and final evidence.
Among physically infeasible candidates, it prefers lower physical violation before lower performance scores.
The default `PerformanceScore` policy remains unchanged for other callers.

The population stage separates satisfaction and physical-feasibility classes with disjoint scalar ranking bands.
Within a class, an arctangent transform preserves the primary score order except for floating-point ties.
The adapter separately retains the best complete actual evidence under the full lexicographic ordering.
Physical-violation ties can share a population rank; final selection still compares their performance scores.
This is an explicit search policy, not a global convergence claim.
The demonstration supplies a population spanning two disconnected physical basins.
It also requests margin improvement after satisfaction, so local polishing spends additional counted work.
Random populations can miss a basin. Larger populations and more probes change cost and can change solution quality.

Run these workflows from the repository root:

```powershell
cargo run --release --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin bayesian_point_optimization -- --diagnostics
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin global_compensation -- --diagnostics
```

## Connect the methods to applications

| Binary and source | Model, units, and method | Interpretation |
| --- | --- | --- |
| [application_beam_point](src/bin/application_beam_point.rs) | Fix beam width and minimize mass through native sequential quadratic programming. Reuse `BeamParameters::map` for objective and explicit deflection/stress inequalities. | Compare height against the analytic maximum of lower, deflection, and stress bounds. Count actual physical rows separately from solver callbacks. |
| [application_truss](src/bin/application_truss.rs) | Two pin-jointed steel bars under a 1000 N downward force. Native sparse equilibrium and optional deformed SVG. | Compare signed axial forces with hand statics. Equilibrium checks numerical consistency. Linear elasticity and small displacement remain assumptions. |
| [application_crash](src/bin/application_crash.rs) | Two constant collapse forces, mass in kg, strokes in m, and speed in m/s. Fix three inputs and search force ranges with box SSO (20 + 20 iterations of 100 samples, fixed growth rate 0.2), starting from the bad tip design `[4.05e5, 4.05e5] N` of the good triangle. Options set the system parameters, the force bounds, the start, the acceleration limit, the budgets, the growth rate, the validation count, and the seed (`--help`). A saved run writes `solution_box.svg`, the convergence views `metrics/<View>.svg`, and `Results.json`. | Nonpositive energy balance means sufficient available absorption work. Peak acceleration uses the larger force. The box is compared with the largest analytic good box, and its exact good share (`good_area_fraction`) is its purity without sampling error; an independent sampled purity with a Wilson interval is separate evidence. A box above 100 percent of the largest good box must hold bad designs. The model has no crash time history. |
| [application_xray](src/bin/application_xray.rs) | Five-variable crash model with native force/force and force/mass sections. A saved run exports SVG, CSV, and portable JSON files into the `xray_crash` subfolder of its run folder and opens the figure index. | Hidden coordinates vary within the chosen solution box. A plot location does not certify every unobserved hidden-coordinate combination. |
| [application_product_family](src/bin/application_product_family.rs) | Share beam-height choices between three variant intervals, in metres. Use exact intersections, verified region witnesses, and exhaustive assignment traversal with native continuous cost search. | The analytic cost reference is 2.0058. Complete discrete traversal does not certify arbitrary continuous subproblems. Numerical search misses remain unresolved. The product-family lessons below take each step apart. |
| [application_crash_workbook](src/bin/application_crash_workbook.rs) | Read the packaged shipped workbook and create its actual registered compiled crash evaluator. Compute every declared projection without a window. A saved run exports the bundle into the `xray_crash_workbook` subfolder of its run folder, writes `Results.json` into the run folder, and opens the figure index. | Workbook configuration stays separate from model code. `Monitor` and plot-row layout values remain explicit display controls; `--monitor N` replaces the workbook monitor for one run. Only `--gui` opens the native window. |
| [application_bead_descent](src/bin/application_bead_descent.rs) | Optimize linear functional nodal heights for a frictionless bead under 9.80 m/s² gravity. Compare with exact segment kinematics and a refined cycloid. For the PCHIP minimum-time curve, its overlay with the cycloid, and the solution spaces of the heights, run `application_bead_slide_solution_spaces`. | The segment time is exact for the stated polyline. Nodal design, smooth-curve refinement, and optimizer termination are separate approximations. |
| [application_bead_slide_solution_spaces](src/bin/application_bead_slide_solution_spaces.rs) | How do box, planar-trimming, and corner-removal solution spaces of the curve heights compare around the numerical minimum-time curve? Minimize the travel time over 15 PCHIP heights with SQP, solve the cycloid reference with its evidence, then search the three solution spaces with common random numbers. A saved run writes the curve figures, one region figure per component, the comparison views, and the metric views of each search. | The straight-line time is exact (1.42857 s); the minimum time lies between the cycloid time (1.13982 s) and the straight-line time. The regions come from finite samples and certify nothing; a short run can give a corner-removal product below the box product. |

The beam and crash equations live in [src/lib.rs](src/lib.rs).
Their documentation gives input domains, response columns, units, assumptions, and failure behavior.
Application models are defined in Rust source.
The crash workbook and the two data-to-model workbooks are copied under [data](data/README.md), with their source license.
Default commands read no model or data file outside `designoptrs` at runtime.

### Bridge beam responses to a point solver

[The public beam recipe](src/beam_point.rs) selects performance response column `0` explicitly for mass.
The raw response remains `[mass kg, tip deflection m, peak stress Pa]`.
The objective divides mass by a fixed 30 kg scale. This positive constant preserves the minimizing height.
The deflection and stress residuals divide by their fixed engineering limits.
Nonpositive residuals satisfy each inclusive requirement.
The solver permits a `1e-8` absolute tolerance in each normalized residual and prints that convention.
Numerical feasibility can therefore include a small positive residual. Inspect the raw final response as well.
The unconstrained mass residual remains negative infinity. Positive-infinity model rejection overrides inactive limits too.
The beam model has no additional physical-feasibility channels, so that separate residual group remains empty.
The native constrained solver retains positive infinity as rejection. No arbitrary finite penalty replaces it.

For width `b`, the analytic minimum height is:

```text
max(lower_height,
    (4*F*L^3/(E*b*maximum_deflection))^(1/3),
    sqrt(6*F*L/(b*maximum_stress)))
```

This reference assumes positive limits and that the required height fits the upper bound.
Mass increases with height, so the first height meeting every limit minimizes mass.
The public recipe returns native termination, optional iteration history, raw final response, and actual physical work.
It adds no unbudgeted final model call when solver budgets stop.
During the solver call, the recipe retains one actual response per completed physical evaluation.
The returned response must exactly match the accepted point, objective, and full residual witness.
Later derivative or stationarity probes cannot replace that accepted response.
Missing or conflicting observations leave the final response unavailable. No raw response is reconstructed.
Storage grows with actual physical calls. A finite total evaluation budget bounds this storage.
Unlimited runs have no fixed storage bound. Standalone `BeamPointModel` calls do not retain this history.

Response reuse is an explicit argument (`reuse_last_design`). The deterministic beam example enables it.
Objective and constraint callbacks at the same height then share one physical response.
Reuse checks the last design first, then the retained response history, newest first.
The solver evaluates all objective probes of a derivative sweep before the constraint probes at the same heights.
The last design alone therefore misses each constraint probe; the history serves it, as one cache hit and no physical row.
Disable reuse when adapting the recipe to stateful or noisy mappings.
Without reuse, the retained history serves evidence selection only and never changes work counts.
`final_checked` means the solver has final residual evidence. It does not require another physical experiment.

```powershell
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin application_beam_point -- --diagnostics
```

The SVG history of the `steepest_descent` lesson (`point_history.svg`, written by a saved run) uses actual retained iteration coordinates and labels its horizontal axis `Iteration`.
A saved run retains the steepest-descent history that the figure needs, also without `--diagnostics`.
It preserves gaps between retained records rather than assigning equally spaced record indices.
A saved run also writes the result dashboard `dashboard.svg`: design and objective histories, the objective contour with the
design path and a schematic gradient arrow at the start, and the objective surface.
The lesson converts the result with `designopt_point::trajectory`, evaluates the objective on 100 by 100 grid nodes, and
computes the arrow with a finite-difference gradient. These grid and gradient-probe evaluations lie outside the solver counts;
the lesson prints both numbers. A run with `--no-save` builds no figure.

Run the shipped workbook from any current directory by passing the absolute manifest path, or from the repository root:

```powershell
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin application_crash_workbook
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin application_bead_descent -- --diagnostics
```

The workbook launcher has its own `--help` flags.
`--workbook FILE` reads another `.xlsx` or `.ods` X-Ray workbook. The compiled crash model is fixed, so the workbook must
declare five design variables `[F1, F2, m, d1, d2]`, one impact-speed parameter, and three quantities of interest, in
this order; `application_crash_workbook` and `application_xray_stored_data` check these counts before they create a run
folder and return an input error for another workbook.
`--samples N` explicitly overrides the workbook projection sample count.
`--monitor N` replaces the workbook display monitor (2 in the packaged workbook) before the session or window starts.
When a window opens, an ordinal above the number of connected monitors selects the last monitor, without a warning.
The printed display settings give the requested monitor and the workbook value it replaced.
A plain run computes every declared projection without a native window.
It saves the X-Ray bundle (one SVG figure per pair, CSV results, and a portable JSON session) into the `xray_crash_workbook` subfolder of its run folder.
After the export, it writes `Results.json` into the run folder: the settings and the number of computed projections, with the name of that subfolder.
It then opens the figure index of the SVG figures in the default viewer.
`--no-show`, `--no-save`, and `--output DIRECTORY` work as for every lesson.

Desktop use requires both `--features gui` and the explicit `--gui` flag.
Without the feature, `--gui` is an input error, and the run creates no folder.
With `--gui`, the run first computes and saves, as a plain run does. It writes the figure index but does not open it.
It then opens the native window on the computed projections, so the window does not compute them again.
The program waits until the window closes.
`--gui` opens a window, so `--gui --no-show` is an input error. `--gui --no-save` opens the window and writes no file.
No example binary opens a native window without `--gui`. The UAV applications read a caller catalogue only with
`--catalogue-folder DIRECTORY`; otherwise they use the bundled catalogue.
The package's default feature set is `gif-export` (GIF files, headless, no window); `gui` and `figure-export` are optional.
The package metadata declares this headless runtime contract and the `--no-save` opt-out for automated qualification.

For manual desktop learning, run:

```powershell
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --features gui --bin application_crash_workbook -- --gui
cargo run --release --manifest-path designoptrs/Cargo.toml -p designopt-examples --features gui --bin application_xray_stored_data -- --gui
```

The stored-data window shows the stored rows and evaluates no model, so its evaluator registry is empty.

The bead model uses `v=sqrt(2*g*drop)` from conservation of energy.
Each linear segment takes `2*segment_length/(starting_speed+ending_speed)` seconds.
This formula handles a finite descending launch from rest without adding an artificial speed.
A flat launch segment has infinite travel time and is explicitly unreachable.
Curves above the launch height are rejected.
The cycloid reference `solve_cycloid_with` solves the endpoint relationship by bisection on the bracket `[0, 2*pi]`.
It stops at the root tolerances (`1e-14` absolute and relative by default) or after `max_iterations` (100) steps.
An optional evaluation allowance `max_function_evaluations` caps the residual evaluations, and an optional callback receives each
evaluation and can stop the solve; neither stop qualifies. `CycloidSolveEvidence` records the termination, the counts, the angle,
the radius, the signed endpoint errors, and the failed checks, also for an unqualified solve.
`solve_cycloid` uses the default options and returns a numerical error for an unqualified solve.
`brachistochrone_endpoint_error` returns signed horizontal and vertical residuals, without squaring them.
For small angles, a Taylor expansion through order 17 evaluates `theta-sin(theta)` without severe cancellation.
The reconstructed endpoint must meet the per-coordinate gate `endpoint_tolerance` (default `1e-8` of each distance),
which `CycloidReference` stores and its sampling checks again.
Refining its polyline nodes approaches the analytic time `angle*sqrt(radius/gravity)`.
The model assumes a frictionless bilateral track, constant gravity, and no drag.
Node energy checks establish arithmetic consistency under those assumptions.
Functional evaluation queries the actual interpolation curve with sixteen subdivisions per support interval and preserves every support knot.
Linear interpolation gives exact polyline time up to rounding.
`bead_slide_time` is the quadratic-grid time model of the DesignOptPy study: it evaluates one curve at `x_k = H*(k/(P-1))^2`,
the densest spacing near the release at rest, and sums the exact segment times. `bead_slide_mapping` maps the interior heights
of a PCHIP curve to this time. The study `application_bead_slide_solution_spaces` evaluates PCHIP curves on this grid of
`interpolation_points` points (default 5000). Its polyline error falls as the point count grows, and the straight line is
exact for every count.

Run the bead study with its small budgets, or the full study in the release build:

```powershell
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin application_bead_slide_solution_spaces -- --fast-first-run
cargo run --release --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin application_bead_slide_solution_spaces
```

## Product-family lessons

These lessons take the product-family workflow apart on small constructed families, so every count, bound, and cost has
an exact reference. Each lesson checks its reference and fails with an error that names the check if a result differs.
The shared constructions (the site, circle, and interval regions, the costs, the clique-policy comparison and its
evidence file, and the printed result names) are in [the module `product_family_demos`](src/product_family_demos.rs).
Printed product numbers are one-based; arrays, pattern masks, and group labels are zero-based.

| Binary and source | What the lesson teaches | Reference and limits |
| --- | --- | --- |
| [product_family_clique_policies](src/bin/product_family_clique_policies.rs) | Compare the clique policies `auto`, `repeat-search`, `depth-level`, and `pure-backtracking` on five site families: group counts, searches, cache hits, and search misses. A saved run writes `clique-policy-evidence.csv`, a format shared with DesignOptPy. `--evaluation-budget N` or `none` (default 10000). | The exact minimum group count is a set cover of the sites. Pure backtracking needs one group more on two families; on `separated-medium` the policies need 463, 66, and 48 searches. The finite site pools explain policy differences; they do not calibrate the 8 and 30 product thresholds, and no policy proves a minimum. |
| [product_family_component_sharing](src/bin/product_family_component_sharing.rs) | Decide which of up to five circular component solution spaces can share one design: common and all-inclusive bounds, commonality validation with superset pruning, packed assignments, and exhaustive cost optimization with verified starts and proposals. Draws `component_sharing.svg`. `--number-variants`, `--evaluation-budget`, `--solver-iterations`. | Empty common bounds prove that no design is shared; the envelope proves nothing. Boundary proposals fail the exact membership check, so the verified start is kept. Local optimization does not find a global minimum. |
| [product_family_shared_intervals](src/bin/product_family_shared_intervals.rs) | Group six one-dimensional good intervals with the greedy stabbing rule, decide all 63 product subsets by their intersections, and overlay the first feasible subsets in `shared_intervals.svg`. `--maximum-plot-patterns` (default 4) limits the drawing only. | Three groups, minimal in one dimension by an exchange argument; 23 feasible patterns. The grouping and the pattern table answer different questions. |
| [product_family_box_optimization](src/bin/product_family_box_optimization.rs) | Optimize two components of up to six box solution spaces under one shared assignment budget, and compare the greedy box grouping. Draws `box_family_designs.svg`. `--number-variants`, `--evaluation-budget`, `--solver-iterations`. | Every verified cost is compared with the analytic minimum at the lower corners of the group intersections; a lower cost is an error. The cost is illustrative, and the greedy grouping does not optimize it. |
| [product_family_restricted_assignments](src/bin/product_family_restricted_assignments.rs) | Check the pruned enumeration `restricted_assignment_schemes` against an exhaustive filter of all set partitions on random allowed patterns, and enumerate two component types in one call. `--maximum-variants`, `--trials`, `--seed`. | Every trial must give equal sets. Small random cases do not prove correctness for every family, and the filter grows with the Bell number. Native seeds do not reproduce the NumPy draws. |
| [product_family_commonality_frontier](src/bin/product_family_commonality_frontier.rs) | Grow commonality patterns with `increase_binary_cardinality` (duplicates removed, mixed cardinalities rejected), and validate two interval families with the midpoint rule `MidpointOptimizer`. | An empty subset intersection proves every superset empty, so the superset is pruned without a search. The exact one-dimensional case does not show the completeness of a nonlinear search, where a search miss stays inconclusive. |

The default runs take a fraction of a second to about one second in the debug build (see the run-time tables).

## Additional engineering studies

`application_continuous_area_stiffness` studies two parallel bars with sampled cross-sectional area distributions.
`ContinuousAreaConfig` requires positive finite lengths/moduli and at least two integration points.
One area value per bar gives a constant section; multiple values use shape-preserving cubic Hermite interpolation.
The model integrates compliance `1/(E*A(x))` by the trapezoidal rule, takes each reciprocal, then adds parallel stiffnesses.
The study is a batch: each combination of a division count (area values per bar), a sample count, and a seed is one run.
`ContinuousAreaStudyOptions::default()` is the full study: division counts 1 to 4, sample counts 100 to 500 in steps of 100,
seed 4, 50 fixed iterations per phase, 1000 to 10000 padding rows, 1000 integration points, a stiffness within ten percent
of the midpoint design, 1000 independent validation draws per region, and 1000 drawn trusses per area figure. It holds 20 runs
and is a long run in the release build and a very long run in the debug build (see the run-time tables). `-- --fast-first-run` starts from `ContinuousAreaStudyOptions::fast_first_run()`:
one and two area values per bar, 100 samples, 10 iterations per phase, 100 to 1000 padding rows, 200 validation draws, and
100 drawn trusses. With two area values per bar, the methods already return different regions.
The 50 iterations per phase are a time choice: with 4 divisions and 500 samples, 200 iterations took about 3 times as long
and gave smaller regions with higher validation purity.
Other options replace single settings; `--help` lists them. Lists are comma-separated, such as `--divisions 1,4`.
Each search sends its iteration records to the progress callback (`--iteration-log off|info|all`, default `all`).
After each run, the binary prints the run time and one line per method: the normalized measure, the termination reason,
and the validation purity with its 95 percent Wilson interval.
A saved run writes into its run folder one measure figure per division count (base-10 logarithm of the normalized measure
against the sample count), the tendency figure (largest component measure divided by the largest box measure), one area
figure per division count, the case figures of each run in `Divisions-<n>/Sample-<count>/Seed-<seed>`
(`--no-case-figures` skips them), `Summary.csv` with one row per method and run, and `Results.json` with the settings and
the values of every run and method (`continuous_area_stiffness::results_settings` and `results_record`).
`continuous_area_stiffness::case_figures` returns the case figures of a run in the folder names of DesignOptPy:
`ComponentSolutionSpace1.svg` and `ComponentSolutionSpace2.svg`, one per bar (at most three divisions and at least one
component method), with one panel per component method over shared axes; the metric views of each method in `ResultsBox`,
`ResultsPlanarTrimming`, and `ResultsCornerRemoval`; and the comparison views of the methods in `ResultsComparison`.
The metric and comparison views need retained iterations, so a run in which a method ran no iteration writes only the
region figures. The Rust views differ from the DesignOptPy figures in three ways: the metric views keep their view colors,
the box is blue (DesignOptPy black), and the region figures draw one panel per method with the green fill of accepted
designs instead of one axes with the method colors.
Each saved SVG file prints one `SVG:` line. The figure index lists the figures of the subfolders too.
`--no-save` writes none of these files.
The searches use selected policies, not calibrated optima: adaptive growth with a target accepted fraction of 0.8, one
trimming pass in ascending score order, no leanness, the advanced shape construction in both phases, measure estimates
from twice the definition rows, and a corner redundancy proof at every 20th cut-adding update. The single pass and the
cadence 20 do less work than the library defaults and can return other regions.
Validation draws every row inside the returned region. Missing measure remains unavailable.
The methods of the runs are independent: each method builds its own model, and each method and validation starts its own
generator from the run seed. `--threads N` (`ContinuousAreaStudyOptions::workers`, default 1) runs them on up to N threads
with the same complete results (regions, measures, statuses, counters, iteration records, and validations), figures, and
printed lines. With more than one thread, the lines of one method print together when it and every earlier method have
ended, in run and method order, and the run line follows the last method of its run. The printed seconds then include the
wait for a processor. The longest method bounds the gain. In one measurement (release build,
`--divisions 1,2,3,4 --samples 200 --iterations 20`, 12 methods, a shared computer with 12 logical processors), the median
of three runs was 23.0 s with one thread and 7.6 s with six.
One process per division count also gives the same runs and figures, except the tendency figure, which needs all division
counts in one process. Each process creates its own run folder, also when the processes share one parent folder.
For example, `--divisions 1 --output out` creates `out/application_continuous_area_stiffness/YYYY-MM-DD_HH-MM-SS`.
A second process that starts in the same second receives the suffix `_001`.
With fixed iteration counts, a termination reason describes only the last consolidation batch.
`consolidation-complete` means that every design of that batch was good, so the reason can change with the seed.
Increase integration resolution to assess quadrature error; equal settings do not establish identical search results.

`application_truss_movable_node_optimization` and `application_truss_movable_node_solution_spaces` study a truss whose
movable node coordinates are the design variables. Both take a catalogue entry of
`designopt_truss::movable_node_truss_study` (`--topology`, seven entries from `2-coordinate-planar` to
`36-coordinate-spatial`) and share the module `truss_movable_nodes`: the truss model as a mapping
(`movable_node_mapping`: displacement in the load direction in mm, mass in kg, the stress of each bar in MPa, and one
structural-rejection column), one component per movable node (`movable_node_layout`), and the requirement limits of a
displacement, mass, or combined study at the responses of the initial truss (`movable_node_requirement_limits`).
The Rust truss model reports near-singular geometries through its acceptance rule (a rejected row) and its optional
diagnostics, not through a warning record, so the minimum-mass searches print no conditioning warning.

The optimization lesson solves three problems with one point solver (`--solver sqp`, the default, or
`genetic-algorithm`): the minimum displacement and the minimum mass from the initial truss, and the minimum combined
performance score from the displacement design. A good combined design gets the score `-sqrt(margin_d * margin_m)`, the
negative geometric mean of its margins below the initial responses; at the initial truss both margins are zero and the
score has a kink, where a finite-difference gradient method can stop. So the combined problem starts at the displacement
design. `MovableNodeOptimizationOptions::default()` (`16-coordinate-planar`, SQP with its default limit of 100
iterations per problem) is the full lesson; `--fast-first-run` stops each problem after 5 iterations. `--iterations N`, `--evaluations N`
(the model-row budget of each problem), and `--seed N` (genetic algorithm) replace single settings. Each problem prints
its optimum and `status ..., success true|false, n model evaluations.` as soon as it ends; an unavailable objective
prints `unavailable`. The binary returns an error when a reported displacement or mass objective differs from the model
response at its design by more than `1e-10` relative. A saved run writes `InitialTruss`, `InitialTrussDeformation`,
`InitialOptimizedTruss<Label>`, and `InitialOptimized<Label>TrussDeformation` (labels `Displacement`, `Mass`,
`DisplacementAndMass`), `Summary.csv` with one row per problem, and `Results.json` with the settings and the values of
every problem.

The solution-space study compares a box solution space with planar-trimming and corner-removal component solution
spaces (`--component-methods planar,corner`; `""` runs the box only) for the studies of `--studies` (displacement, mass,
displacement-and-mass, run in that order). Each node gets its own region, so the position of one node does not restrict
the others. `MovableNodeStudyOptions::default()` is the full study of DesignOptPy: `36-coordinate-spatial`, the
displacement study with the box and planar trimming, and the catalogue budget of 300 iterations per phase of 100 samples
with 1000 to 10000 padding rows. It is a long run in the release build and a very long run in the debug build (see the run-time tables). `--fast-first-run` uses
`4-coordinate-planar` with 10 iterations per phase. Every method of a study starts a new ChaCha8 generator from
`--seed` (common random numbers), and native seeds do not reproduce NumPy samples.
`--validation-samples N` checks each region with independent draws (95 percent Wilson interval), and
`--reference-searches` first runs one genetic-algorithm search per study for comparison. After each study, the binary
prints one line per method (`normalized measure`, termination reason, and validation `k of n draws valid`) and saves the
comparison views (`PerformanceComparison<Label>/`) and, unless `--no-case-figures`, the metric views of each method
(`PerformanceBox<Label>/`, `PerformancePlanarTrimming<Label>/`, `PerformanceCornerRemoval<Label>/`). After all studies it
saves the truss figures: `InitialTruss`, the reference figures, and per study `TrussResult<Label>/InitialTrussBoxComponent`
and `TrussResult<Label>/InitialRandomTrussComponent<k>`, trusses drawn inside the planar regions, else the corner regions,
else the box (`draw_study_trusses`). `Summary.csv` holds one row per study and method, and `Results.json` holds the
settings and the values of every study and method.

The truss figures (`movable_node_truss_figure`) draw the initial truss light grey, an optimized truss blue, and sampled
trusses yellow, each deformation magnified 25 times, with the support wall, the load arrow, and the regions of a study at
the nodes that they move: the box in neutral grey outlines, planar regions purple, corner regions cyan. Region surfaces in
3D have no edge lines, because an edge on every small triangle would hide the truss. The legend sits above the data area,
as in every Rust figure, instead of beside the axes as in DesignOptPy, so the figures keep the default size times the
catalogue `figure_size_multiplier`. A spatial truss also saves one camera turn of each truss figure
(`write_movable_node_figure`): 150 frames, 2.4 degrees apart, from the azimuth 10 degrees at the static elevation, 5
seconds at 30 frames per second. Every spatial figure writes the turn as one looping GIF file `<figure>.gif` at half
the figure size (`ROTATION_GIF_SCALE`; 1280 by 960 pixels for the 2560 by 1920 figures of `36-coordinate-spatial`),
which the figure index shows and which plays by itself. It prints `Rotation: rendering the 150 GIF frames of <figure>`
before the first frame and `GIF: <path> (150 frames, 1280x960 pixels)` at the end. A figure without region layers also
writes SVG frames in `<figure>-rotation/`, which the figure index plays with a slider, and prints
`Frames: <folder> (150 frames)`. A figure with region layers (the box, planar, or corner regions of a study) writes
only the GIF. The frames show the bounding-box axes of the
scene renderer, which the static view hides. Region surfaces draw only their front faces (back-face culling, see the
`designopt-plotting` README); the console line of a figure adds the hidden faces, as in
`SVG: <path> (119956 items; 0 skipped; 48218 hidden back faces not drawn)`, and its count note ends with
`; hidden back faces not drawn: 48218`.

The GIF format is a tradeoff: SVG frames of a figure with region surfaces hold every surface triangle, so each frame took
16.9 MB and the 30 frames that earlier versions wrote took about 505 MB per figure (measured below); a GIF stores pixels,
so its size does not grow with the triangle count. A GIF frame holds at most 256 colors, so in measured frames 0.15 % to
0.19 % of the pixels of the half-size raster changed by more than 8 of 255 levels against the lossless raster of the same
size (0.06 % at the full size); its raster has half the resolution of the figure; it cannot be stepped with a slider; and
its frames take time to render (see the measurement). The GIF writer builds the frames on every available thread
(`GifOptions::workers` of `designopt-plotting`) and writes them in frame order, so the file is the same for every thread
count. The GIF needs the Cargo feature `gif-export`, a default feature of this crate (pure Rust dependencies: `resvg`
renders, `gif` encodes). A build with `--no-default-features` saves no GIF: no
turn of the figures with region layers, and only the SVG frames of the other spatial figures. The solution-space study
and the optimization lesson print one note that names the feature. `--no-rotating-views` skips the turns.

Measurement (release build, `--fast-first-run --topology 36-coordinate-spatial --no-show`: the displacement study with
the box and planar regions, 10 iterations per phase, three sampled trusses, four region figures; one run each on one
computer shared with other work, 1 MB = 10^6 bytes). Before these changes, one static region figure took 16.8 MB, each
of the four 30-frame SVG turns about 505 MB, the run folder 2090 MB, and the run 49 s. Now one static region figure
takes 5.4 MB (48218 of its 119880 surface triangles are culled back faces), each 150-frame GIF turn 9.4 to 11.4 MB, and
the run folder 72 MB. The 150-frame SVG turn of `InitialTruss`, without regions, takes 1.9 MB. Run time, measured on
2026-11-28 with the same options (one run each, one after the other, on one computer with 12 hardware threads shared with
other work): the run took 189 s with the GIF frames built on all 12 threads, the default, and 781 s with the previous
writer, which built the frames one after the other on one thread; both runs wrote byte-identical GIF files. Each GIF
turn of a region figure took 34 to 45 s (128 to 212 s on one thread, about 0.9 to 1.4 s of work per frame for the scene
renderer, `resvg`, and the color quantization), and the GIF of `InitialTruss` took 7 s (22 s on one thread).
A figure without region layers adds one half-size GIF to its SVG turn. Measured in release runs of
`application_truss_movable_node_optimization --fast-first-run --topology 36-coordinate-spatial --no-show` (eight spatial
figures without region layers, the same computer and session): 5.3 s to 8.8 s and 2.1 MB to 8.4 MB per GIF, the run 73 s,
and its folder 76 MB; with the previous writer, 9.7 s to 24.9 s per GIF and the run 140 s. Pass `--no-rotating-views`
for a short run.
The optimization lesson runs at the run-logger threshold `Info`, and the solution-space study keeps `Warn` (see "Saved
results and figures").

`car_crash_good_geometry` derives a closed triangle or quadrilateral in force space.
Good designs satisfy every performance requirement. This model has no physical feasibility requirement.
It maximizes the inscribed axis-aligned box area over two quadratic intervals.
The `CrashGoodGeometry` result contains the polygon and box. It does not choose a center or initial design.
The acceleration bound must exceed `E/(stroke1+stroke2)`; equality leaves zero area and is rejected.
The sampled crash search and analytic geometry remain separate evidence.

`application_uav_seed_search` uses the quadrotor catalogue that the `applications` module bundles (`bundled_quadrotor_catalogues`).
`--catalogue-folder DIRECTORY` reads the five component facet files that [`quadrotor_applications.md`](quadrotor_applications.md) describes
from DIRECTORY instead. The first line after the run folder names the source: `Catalogue: bundled quadrotor catalogue.`
or `Catalogue: files of DIRECTORY.`
Stored starts are candidates. Every accepted seed receives a fresh finite-coordinate, exact-bound, and original-deficit check.
Failed starts can use a native sequential quadratic phase-I repair, defaulting to 60 iterations, damped BFGS curvature, and Armijo backtracking.
The slack coordinate uses truly unbounded point bounds.
Solver success alone never qualifies a seed. Signed-infinite rejection is converted only for solver guidance.
The native SQP method differs in detail from the SciPy SLSQP solver of DesignOptPy, so equal iteration limits do not imply equal work or repair quality.
The example enables exact reuse of repeated repair designs (`reuse_repeated_designs`), because the quadrotor model is deterministic.
This example implements seed qualification and repair only.
`application_uav_product_family` runs the product-family design study of the five products. It takes the same
catalogue source and `--catalogue-folder DIRECTORY` option.
Its steps are in the `uav_product_family` module: seeds, box and component solution spaces, box and component family
cost searches over the feasible assignments, the optional solution-compensation step (`--compensation`, off by default),
a clique commonality heuristic, a repeated genetic algorithm family search, and independent designs from several valid
starts. The cost summary compares each family with the independent designs.
A call without options runs the full study (`UavStudyOptions::default()`), a long run.
`--fast-first-run` runs every step with small budgets; its regions are much smaller, so fewer products share a design.
The flat evaluation allowances have the DesignOptPy names and these units: `family_maximum_evaluations` (`--family-evaluations`)
evaluated designs of each assignment cost search; `commonality_maximum_evaluations` (`--commonality-evaluations`) candidate
rows of each commonality search, known candidates included; `compensation_maximum_evaluations` (`--compensation-evaluations`)
and `recovery_maximum_evaluations` (`--recovery-evaluations`) objective and constraint callback rows of each B-space search
(native SQP, numerical derivative probes included) and of each full-design recovery; `individual_maximum_evaluations`
(`--individual-evaluations`) objective and constraint callback rows of each independent-design search. The solvers differ
from the SciPy and pattern-search solvers of DesignOptPy, so an equal allowance does not mean equal work or equal results.
`--preview` (`UavStudyOptions::run_optimization` false) evaluates the stored design of each product with the model
(`preview_stored_designs`), prints one line per product and `Preview only. Run without --preview to run steps 1 to 7.`,
and runs no search and draws no figure:

```powershell
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin application_uav_product_family -- --preview --no-save
```

A `--preview` run with a run folder also writes `Results.json` with the status `model-preview`, the product names, and the
two `5 x 5` matrices of the stored-design responses.

Other options replace single settings. A saved run writes the SVG figures of each component into its run folder and opens
the figure index. It also writes the results files of the `uav_results` module, and the start notice names them
(`The run records Console Output.txt, a checkpoint per product, Results.json, the figures, and index.html in the run
folder.`):

- `checkpoint-product-<p>.json` after the box and component searches of product `p` (step 2), with the product's seeds,
  box space, component regions (as polytopes), run times, and run histories. Each checkpoint holds its own product, so a
  later failed product leaves the finished products on disk. The checkpoints follow the progress blocks in product
  order, also with `--threads N`.
- `Results.json` after the cost summary, before the figures, and, when the run draws figures, again after them with the
  figure time (an atomic replace). It holds the settings (the option fields, with nested records such as the solver
  controls of the seed repair as nested objects; the catalogue as `"bundled"` or `"custom"`, never as a path), the
  stored-design responses, the seeds, the seconds of each step, the cost summary (with the keys of DesignOptPy; the
  Rust study also lists the `metaheuristic` search), and `figure_data`: every value that a figure draws
  (`UavFigureData`: the polytopes of every region and catalogue hull, the box spaces, the assignments with their costs,
  designs, and group bounds, the independent costs, the GA runs, and the run histories of every search).
  A run with `--no-figures` writes it once and can be drawn later.

`--redraw RESULTS_FILE` draws the figures of a saved `Results.json` into a new run folder and runs no step:

```powershell
cargo run --release --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin application_uav_product_family -- --redraw RESULTS/application_uav_product_family/<timestamp>/Results.json
```

It reads and checks the file before the run folder exists (a preview file is the error `the results file holds no figure
data; it describes a preview or an unfinished run`, and a malformed value names its key path), prints `Redrawing the
figures of <file>.` and `Redrew <n> figures from <file>.`, and writes no results file. It draws with the figure flags of
the call (`--no-case-figures`, `--figure-size`, `--no-metaheuristic-median`, `--no-metaheuristic-runtime`,
`--no-cost-parameters-in-title`) and accepts the run options `--output`, `--no-show`, and `--figure-formats`; any study
option, also `--no-figures`, and `--no-save` are input errors. The figures read only the figure data, so a redraw gives
the figures of the run, and a `Results.json` that DesignOptPy writes redraws too. `--no-show`, `--no-save`, and `--output DIRECTORY` work as for every lesson; all options can come in any order.
The figure options set the DesignOptPy study options `create_figures`, `case_figures`, and `figures` (`UavFigureOptions`):
`--no-figures` draws no figure; a saved run still writes its console record, the checkpoints, and `Results.json` with
the figure data, so `--redraw` can draw the figures later, and the start notice names these files;
`--no-case-figures` draws only the summary figures; `--figure-size WIDTHxHEIGHT` sets the size of the cost figure in
pixels (default 640x396, the landscape shape), every other figure keeps its proportion to it, and every text size
scales by `min(WIDTH / 640, HEIGHT / 396)`, so the figures look like the default figures drawn larger or smaller
(marker sizes and line widths keep their pixel values; the default size keeps the default text sizes); `--no-metaheuristic-median`, `--no-metaheuristic-runtime`, and
`--no-cost-parameters-in-title` leave out the median lines and the runtime panel of the run distributions and the cost
parameters of the cost titles. A figure size below 384x320, at which a run-distribution panel (400 x 247 pixels at the
default size) would be smaller than the 240 x 200 panel minimum, is an input error before the run starts. With the Cargo feature `figure-export`, `--figure-formats svg,png` also saves a PNG copy of
each figure (DesignOptPy saves PNG and PDF copies; no DesignOptRs build writes PDF):

```powershell
cargo run --release --manifest-path designoptrs/Cargo.toml -p designopt-examples --features figure-export --bin application_uav_product_family -- --figure-formats svg,png
```
A PNG copy holds at most 16384 pixels per side and 16,777,216 pixels in total. The composed figures are larger than
the cost figure: at 640x396, the 3D solution-space figure is 840 x 1414 pixels. A figure whose copy at 2 raster pixels
per SVG pixel exceeds these limits is written at the largest scale that fits, and its `PNG:` line names the size and
the scale; at the default proportions, this starts above `--figure-size 1206x746`, with the 3D solution-space figure.
So runs with and without PNG copies accept every size from 384x320 up to the panel limit.

DesignOptPy also saves each figure as `<name>.pickle.gz`, a pickled Matplotlib figure that its `load_figure` opens
again for editing and 3D rotation. DesignOptRs has no Matplotlib and writes no such file: edit the SVG files in a
vector editor, use the frame sequences with the slider of the figure index and the GIF rotations for 3D views, and
draw the figures again from the saved figure data with `--redraw RESULTS_FILE`.

The `uav_figures` module draws the figures from the figure data (`write_family_figures(&UavFigureData, ...)`), with the
paths and styles that DesignOptPy uses:

| Figure | Path in the run folder |
| --- | --- |
| Solution spaces: a tile of all products, then one tile per product, with the box solution space (dashed), the component solution space (solid, light fill), with `--compensation` the compensation space (dotted, darker fill), and the catalogue hull (black) | `component-<k>-<name>/solution-spaces.svg` |
| Cost comparison: the cost of each assignment of the box (yellow squares), component (blue circles), and compensation (purple diamonds) family searches against its number of component designs, a line through the cheapest cost of each number (dashed, solid, dotted), and the component cost of the independent designs (grey cross); the title gives the economies-of-scale exponent and the complexity cost | `component-<k>-<name>/cost-vs-number-of-designs.svg` |
| One assignment of one family search (`<kind>` is `box`, `component`, or `compensation`; `<n>` the one-based position of the assignment in the candidates of the search): the solution space of each product in the color of its group, the catalogue hull, and per group the group bounds (dashed), the start (cross), and the optimized design (circle, only with a finite cost); the title gives the one-based group labels and the cost | `component-<k>-<name>/<kind>/assignment-<n>.svg` |
| Run distributions (step 6): histograms of the final costs of the GA runs with the best and median cost, of the finite-cost assignment counts in unit bins, and of the run times with the median; the title names the runs and the failed runs | `component-<k>-<name>/metaheuristic-run-distributions.svg` |
| Box convergence: the views of `sso_metric_views` (`<View>` such as `TotalMeasure`) of the box search of product `p` | `product-<p>/box/<View>.svg` |
| Component convergence: the views of the component search of product `p` | `product-<p>/component/<View>.svg` |
| Compensation convergence (with `--compensation`): the views of the A-space search of product `p` | `product-<p>/compensation/<View>.svg` |
| Compensation work counts (with `--compensation`): the B-space base-model rows of each A-space iteration (dashed line; a missing count is a gap, never zero) with the end of exploration; the title gives the observed subtotal | `product-<p>/compensation/evaluations-per-iteration.svg` |

`<k>` is the one-based component number, `<name>` the lowercase component name (`motor`, `frame`, `esc`, `battery`,
`propeller`), and `<p>` the one-based product number. The assignment, convergence, and work-count figures are case
figures (`FigureSelection`): a saved run draws them unless `--no-case-figures` is given. It draws the convergence and
work-count figures first, then an assignment figure for every assignment that had a cost search; an assignment
rejected before any cost search gets none. A run with `--no-history` keeps no SSO iteration records, so it draws no
convergence view. Components of two coordinates (frame, controller) use 2D tiles in three columns; the others use 3D scenes in
two columns. Each product has one color, and the legend of the first tile names the products and the kinds of space.
The regions are drawn from their vertices, which a complete vertex enumeration of their planes gives with the DesignOptPy
tolerance `1e-9`; a region without area or volume is not drawn, and the run then prints how many regions it leaves out.
`application_uav_seed_search` draws no figure; it accepts `--no-save` or `--output DIRECTORY` in any order.
The behavior group of the qualification runs both binaries: the seed search with `--no-save`, and the product-family
study with `--no-save --preview`.
Each product of step 2 and each GA run of step 6 draws from its own random stream, so `--threads N` (default 1) can run the
products of steps 2 and 7 and the GA runs of step 6 on N threads with the same results. With more than one thread, the
progress lines of a product or run print together when it ends, in their usual order.
With the bundled catalogue (the same files as the DesignOptPy catalogue), the native repair qualifies all five stored starts. The solver usually stops with `no_feasible_step` or `stalled`. The independent check, not the solver status, qualifies each seed.
See [engineering_applications.md](engineering_applications.md) for units, interfaces, and remaining data-dependent qualification.

## Check point-optimization lessons and replay their progress

Four library modules hold the shared code of the point-optimization lessons, so tests reach it and the binaries keep
their solver calls visible:

- `point_lessons`: the independent check of one returned design and the comparison figures. `PointLesson` holds the
  bounds and the analytical minima, and `PointRun` one solver run as plain data (`PointRun::from_gradient`,
  `from_constrained`, `from_population`, and `from_program` copy a result). `summarize_point_result` evaluates the
  original objective and constraints once more at the returned design, outside the solver counts, and reports the
  largest constraint or bound excess, the verdict at one shared tolerance, the distance to the nearest analytical
  minimum, and the objective error; a nonfinite design or objective gives `invalid_numerical_result`.
  `lesson_table_lines` gives the comparison table, and `lesson_figures` draws the search paths on the objective contours
  (`designopt_plotting::contour_overlay_svg`) and the objective error on a logarithmic axis. `swarm_order_two_terms`
  gives both sides of the order-2 stability test of a particle swarm.
- `programming_solver_demos`: the five worked programs (LP, QP, SLP, SQP, MMA) with their derivations, one demo
  function and options struct per solver.
- `pareto_search_demo`: the Pareto lesson with its known front, `check_front`, and the front-check figure.
- `progress_views`: converters from `designopt-point` results to the data records of the progress views (gradient
  steps, a line-search replay, a constraint replay, an objective replay, and population frames), and `save_frames`,
  which writes the frame sequence of one view into the run folder.

The tests compare the lesson check, the swarm terms, and the front check with DesignOptPy reference vectors (see
`tests/data/SOURCE-LICENSE.txt`).

## Draw population stages and Bayesian progress

The `population_stages` module turns a retained run of `differential_evolution`, `genetic_algorithm`, or
`particle_swarm` (`designopt-point`) into the stage views of `designopt-plotting`, the port of the DesignOptPy
`plot_population_progress` stage figures. Keep `PopulationHistoryOptions::algorithm_details` (and `populations` for
particle swarm) in the run, then call `population_stage_view(&result, &bounds, objective, &options)`:

- `population_stage_history` borrows every retained record with details; the record type gives the stage.
  Records without details, covariance matrix adaptation records, and particle-swarm records without their
  population are input errors: the view never reconstructs a missing state.
- With `show_contour` (default) and two design variables, `objective_grid` evaluates the objective once on a grid of
  `contour_resolution` (default 100) nodes per variable, in one `evaluate_rows` call. These calls are outside the
  solver counts. Pass the objective exactly when a contour is drawn, and `None` otherwise.
- `view.svg(None, &plot)` draws the static view of the last record, zoomed to the designs; `view.svg(Some(k), &plot)`
  draws frame `k` of `view.frame_count()` frames, one per retained record, all of one size. Save the static view with
  `out.write_svg("differential_evolution_progress.svg", ...)`. For an animation,
  `designopt_plotting::animation::write_frame_sequence(folder, "differential_evolution_progress", view.frame_count(),
  &animation, |k| view.svg(Some(k), &plot))` writes `frame_0000.svg`, ... and the manifest `frames.json` into the
  folder `differential_evolution_progress`; the `index.html` of the run folder plays them with a slider.
- With the Cargo feature `gif-export`, a default feature of this crate that turns on the feature of
  `designopt-plotting`, `designopt_plotting::animation::write_gif` also exports the frames as a GIF file. A build with
  `cargo build -p designopt-examples --no-default-features` renders no GIF file.

The `bayesian_progress` module draws a retained one-variable run of `designopt_point::bayesian`, the port of the
DesignOptPy `plot_bayesian_progress_1d` frames. Keep `BayesianOptions::retain_surrogates` (the default) and the
iteration history, then call
`bayesian_progress_1d(&result, &bounds, Some(&mut objective), &mut AcquisitionFunction::default(), &options, &plot)`:

- Each `BayesianProgressFigure` holds its file stem (`InitialData`, `Iteration-<n>` padded to the digits of the largest
  retained iteration number), the drawn `BayesianFrame`, and the SVG. Save each with
  `out.write_svg(&format!("{}.svg", figure.name), &figure.plot)`.
- The upper panel draws the model of the frame (mean and 95 % band, response uncertainty), the objective curve, and
  the earlier and new designs. The lower panel draws the acquisition of the model before the iteration, with the
  previous best value and the exploration of the record. Pass the acquisition of the run: `ExpectedImprovement`
  (default), `ProbabilityOfImprovement`, or the `Custom` callback; the panel texts and the numerically-zero test follow
  the choice.
- `BayesianProgressOptions` sets `number_evaluation_points` (1000) and its cap `max_evaluation_points` (1000000),
  `objective_curve`, and `frame_stride`. `ObjectiveCurve::Evaluate` (default) evaluates the objective once with all
  grid rows; `Omit` draws no curve and `Supplied(curve)` draws a given `(n, 2)` curve, and both need `None` as the
  objective. Every check runs before that call, and the plot calls are outside the solver counts.
- `bayesian_history(&result)` reads the scalar history of a run of any dimension without a model:
  `designopt_plotting::bayesian_history_svg` draws the best objective after each retained iteration (on a logarithmic
  axis for a wide positive history) and the largest acquisition value of each iteration. Retention gaps break both
  lines.

The lesson `inspect_optimization_decisions` draws these frames for a Forrester run and saves them as
`bayesian_frame_<index>.svg`, with the zero-based frame index of the DesignOptPy lesson instead of the file stem.

## Numerical tool demos

These short lessons each show one numerical tool of the native crates on a small known problem. They are the
counterparts of the DesignOptPy tool demos and have the same names, except `application_truss_cases`, the counterpart
of `truss_analysis_cases.py`. Each binary checks its analytic or structural claims and returns an error when a check
fails, so the behavior group of the qualification also checks them. Random lessons take `--seed N`; native seeds do not
reproduce the NumPy draws, so their random counts and fractions differ from DesignOptPy. `--help` lists the options of
each lesson. A saved run writes the SVG figures named in the table (`coefficient_extraction` writes `coefficients.json`).

| Binary and source | What the lesson teaches | Reference and limits |
| --- | --- | --- |
| [convex_hull_membership](src/bin/convex_hull_membership.rs) | Classify four queries against the hull of a 2-by-1 rectangle with facet normals and with one linear program per query; try both on a segment (`convex_hull_membership.svg`). | Area 2; both methods give `[inside, inside, outside, outside]`; the segment hull is a `Degenerate` geometry error and its LP labels are `[inside, outside]`. The facet scores carry a tolerance shift of a few units in the last place. |
| [ellipse_classification](src/bin/ellipse_classification.rs) | Classify Latin-hypercube samples by the normalized squared radius of a rotated ellipse and ellipsoid (`ellipse_2d.svg`, `ellipsoid_3d.svg`). | The expected inside fractions are `pi * 12 / 80 = 0.4712389` and `(4/3) pi 60 / 960 = 0.2617994`. Sampled fractions estimate them; they certify no boundary. |
| [bounding_box_samples](src/bin/bounding_box_samples.rs) | Fit the strict and relaxed boxes of labeled samples, the face-support rows of a bounding-box region, and the boundary samples of five distances (`bounding_boxes.svg`). | The strict box holds every included sample and the relaxed box holds the strict box. The two counts sum to at least 3, because the Mahalanobis distance needs a nonsingular covariance. |
| [sampling_methods](src/bin/sampling_methods.rs) | Draw random, Latin-hypercube, hit-and-run, and full-factorial rows on a box, outside a circle, and in a narrow L-shaped corner (`sampling_box.svg`, `sampling_outside_circle.svg`, `sampling_corner.svg`). | Every method returns `--number-samples` rows (a perfect square) inside its region; the smallest row distance is a coverage cue, not a proof of uniform or independent samples. |
| [runge_kutta_oscillator](src/bin/runge_kutta_oscillator.rs) | Integrate a mass-spring oscillator with fixed-step Runge-Kutta methods and compare with `cos(omega t)` (`oscillator_position.svg`). | Largest position errors about `4.3e-8` (`4thOrder`) and `1.5e-2` (`ForwardEuler`); the Forward Euler energy ratio equals `prod(1 + (omega h)^2)`. `omega = sqrt(k) / sqrt(m)` and the scaled energy keep the ratio valid for any common scale of the constants. A ratio above the float64 range makes the comparison unavailable, and the run fails. |
| [signal_filtering](src/bin/signal_filtering.rs) | Smooth, low-pass filter, and differentiate a noisy sine; continue a filter chunk by chunk; compare the clamp and error policies (`signal_smoothing.svg`, `signal_derivative.svg`). | The chunked filter equals the complete run; the clamp policy uses the largest sample interval; the error policy refuses the request. The RMS errors depend on the noise. |
| [coefficient_extraction](src/bin/coefficient_extraction.rs) | Recover an affine and a quadratic polynomial of four variables from 5 and 15 probes; compare `Q` with the Hessian `H = 2 Q` of the program form (`coefficients.json`). | Every coefficient equals its known value within `1e-9`. Probes interpolate; the symbolic proof of the constant Hessian is in DesignOptPy only. |
| [application_truss_cases](src/bin/application_truss_cases.rs) | Solve five planar and spatial trusses in mm, N, and MPa; draw the deformation with supports and loads, the geometric strain, and the stress of each case (`<case name>.svg`). | The two-bar case matches hand statics (forces `[-1000/sqrt(3), 2000/sqrt(3)]` N); every case balances reactions and loads. Linear elastic pin-jointed bars with small displacements. |
| [color_gallery](src/bin/color_gallery.rs) | Draw the color roles, the IBM, Okabe-Ito, and 18 Tol palettes, and the signed and magnitude role colormaps (`palettes.svg`, `colormaps.svg`). | 21 palettes with the stored color counts; the middle signed level is the grey zero color for an odd level count. The viridis and cmocean maps are in DesignOptPy only. |
| [performance_score_contour](src/bin/performance_score_contour.rs) | Convert a grid of two measures to deficits, good/bad labels, and scores, and draw the score contours (`score_contour.svg`). | 49 of 441 rows are good; `[2.5, 2.5]` scores `-0.5` and `[4, 4]` scores `sqrt(2)` with the default policy. The level legend and inline labels replace the DesignOptPy colorbar. |

The test `tests/tool_demo_reference_vectors.rs` recomputes the oscillator, filter, truss, and score-grid results with the
library calls of these binaries and compares them with DesignOptPy reference vectors (`tests/data/reference-vectors`).

## Read numerical result signals

A **deficit** is a signed requirement residual.
A nonpositive deficit satisfies an inclusive requirement.
A positive deficit violates it.
Positive infinity can signal model rejection.
Negative infinity marks an inactive requirement.
An unavailable optional result remains `None`.

An aggregate score ranks designs; deficit labels determine satisfaction.
Physical feasibility and performance satisfaction remain separate conditions.
Requirement-space rules combine those conditions for acceptance and useful geometry.

**Sampled purity** is the accepted fraction among evaluated designs.
It does not certify an entire continuous design box or component product.
The SSO lessons use fresh validation draws and state their sample counts.
A corner outside the circular requirement provides a direct violation even when sampled purity is high.

A solver's termination reason states why computation stopped.
Successful configuration and execution do not imply convergence.
Read `success`, feasibility, stationarity, work counts, and unavailable fields together.
Reducing an evaluation budget, candidate pool, or measure sample count can change solution quality.

## Local verification

Keep behavior tests, static checks, and package qualification separate.
Store logs and generated output in a new folder below the ignored `.artifacts` directory.
Name the folder `YYYY-MM-DD<-HH-MM-SS>_descriptive-name`. `.artifacts` is disposable scratch space: anything in it can be deleted at any time.
From the repository root, with the environment above:

```powershell
cargo test --manifest-path designoptrs/Cargo.toml -p designopt-examples --test physical_model_behavior
cargo test --manifest-path designoptrs/Cargo.toml -p designopt-examples --test global_compensation_evidence --test crash_workbook_model --test bead_travel_physics
cargo test --manifest-path designoptrs/Cargo.toml -p designopt-examples --test beam_point_evidence
cargo test --manifest-path designoptrs/Cargo.toml -p designopt-examples --test run_output_options
cargo check --manifest-path designoptrs/Cargo.toml -p designopt-examples --all-targets
cargo clippy --manifest-path designoptrs/Cargo.toml -p designopt-examples --all-targets --no-deps
```

Run a representative analytic path.
`--output` puts each run folder below the ignored output directory instead of `RESULTS` below the repository root.
`--no-show` keeps the viewer closed. Open `index.html` of a run folder to see its figures.

```powershell
$examples = '.artifacts/' + (Get-Date -Format 'yyyy-MM-dd-HH-mm-ss') + '_examples'
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin tutorial_01_system_mapping -- --output $examples
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin tutorial_06_point_optimization -- --no-show --output $examples
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin application_truss -- --no-show --output $examples
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin application_xray -- --no-show --output $examples
cargo run --release --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin application_xray_stored_data -- --optimize --no-show --output $examples
```

Each command creates `NAME/YYYY-MM-DD_HH-MM-SS` below `$examples`.
The X-Ray bundle of `application_xray` is in the `xray_crash` subfolder of its run folder.
Do not enable the optional X-Ray GUI feature during automated qualification.
Format only this crate's files while other components are being edited.
