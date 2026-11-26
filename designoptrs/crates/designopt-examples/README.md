# Native Rust learning path

Start with a physical model, define requirements, then choose a point or a design region.
These lessons run with the Rust compiler and native DesignOptRs crates.
The basic lessons require no Python, external catalogue, display server, or network service at runtime.
The UAV applications use the quadrotor catalogue that `designopt-applications` bundles, or a caller catalogue folder.
The workbook application uses the data packaged in this crate.

All designs use `f64` values and one design per matrix row.
All random lessons create a local seeded generator.
Native seeds reproduce native draws. They do not reproduce NumPy's random sequence.

Solution space optimization (SSO) searches for regions of acceptable designs.
A surrogate approximates physical responses from observed input/output pairs.
The point lesson uses steepest descent. It moves along the negative gradient, and a line search chooses the step length.

## Run the first lesson

Run these PowerShell commands from the repository root.
Use the existing compiler described in [the development contract](../../PORTING.md#local-toolchain).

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
4. At the end, a run with at least one SVG file writes `index.html` into the run folder.
   This page is the figure index: it shows every SVG file below the run folder through relative links.
5. The run opens `index.html` once in the default viewer of the operating system and does not wait for it.
   If the viewer does not start, the run prints a note and does not fail.

A lesson without figures saves only `Console Output.txt` and opens nothing.
Each run has a new folder, so a run never replaces the files of an earlier run.
When the folder of that second exists already, the run adds the suffix `_001`, then `_002`, and so on, as DesignOptPy does.
The time in the folder name is Coordinated Universal Time (UTC), because the Rust standard library cannot read the local time zone.
DesignOptPy uses the local time, so the folder names of the two implementations can differ by the UTC offset.

The libraries write progress records through the `log` facade (see "Native conventions" in [the workspace README](../../README.md)).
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
- `tutorial_09_component_solution_space`
- `application_uav_seed_search`
- `application_truss_movable_node_optimization` (the point workflows write no `log` record yet, so the console shows only
  the lesson lines; a later library INFO record appears as in DesignOptPy)

A new lesson sets `Info` exactly when its DesignOptPy counterpart calls `logging.basicConfig(level=logging.INFO)`.
These studies print their own ordered iteration lines, so they keep `Warn` with one worker and set `Off` with more workers:

- `application_continuous_area_stiffness`
- `application_uav_product_family`

`Info` records would repeat the study lines, and records from worker threads would break the item order of the progress blocks.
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

For example, this command creates `RESULTS/my-box/tutorial_02_box_solution_space/YYYY-MM-DD_HH-MM-SS`:

```powershell
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin tutorial_02_box_solution_space -- --diagnostics --output RESULTS/my-box
```

The solver still reports its termination, actual work, and final result when diagnostic retention is disabled.
Diagnostics can contain model observations, sampled designs, histories, masks, and timing.
Retention increases memory use.

Each lesson accepts only the options that it uses. A lesson without figures rejects `--no-show`, and a lesson without diagnostics rejects `--diagnostics`.
`--no-save` and `--output` both choose where the run saves, so a run accepts at most one of them, once.
Unknown command arguments return an input error.
A lesson reads its command words before it creates the run folder, so an unknown option creates no folder.
The record does not contain the help text, which prints before a run starts, or the error message of a failed run.
A run that fails after its folder exists keeps the lines that it recorded. It writes no figure index and opens nothing.
The point tutorial, constrained recipe, and truss application also fail if their known analytic reference check fails.
The point tutorial deliberately prints a budget-limited pattern-search result after its converged quadratic solve.

## Default runs

A command without options runs the configuration of its lesson or study, so the default run shows the method working.
Tests call the library functions with their own small budgets. They never inherit a study default.
A study with larger budgets prints its budgets at the start and accepts options that replace them.
Its file header and its start line give a fast first run with small budgets.

A default run saves a run folder and opens its figure index, so automated runs opt out explicitly.
The behavior group of the local qualification runs every featureless binary with `--no-save`.
This package's metadata declares that opt-out as `binary_default_arguments`. The runner passes it first and records it with the step arguments.
The continuous-area study also receives `--fast-first-run`, as `binary_arguments` in the same metadata declares,
because its default run is very long in the debug build. It therefore runs with `--no-save --fast-first-run`.
The UAV product-family study receives `--preview` in the same way, because even its fast first run is far too long
there. It therefore runs with `--no-save --preview`, which evaluates the stored designs and runs no search.
The two movable-node truss studies, `application_truss_movable_node_optimization` and
`application_truss_movable_node_solution_spaces`, also receive `--fast-first-run`: the default optimization lesson runs
up to 100 SQP iterations per problem, and the default solution-space study is very long. They therefore run with
`--no-save --fast-first-run`.
That group requires that each such run writes no file and needs no interaction.
See [the qualification guide](../../qualification.md) for the metadata keys.

### Relative run time

A run time depends on the computer and its load.
The table gives each binary as a rough multiple of `tutorial_02_box_solution_space` in the same build.
Each value is the median of five runs on one computer (three runs for `bayesian_point_optimization` and the continuous-area
study in the debug build, and for the UAV product family), so it is an estimate.
The binaries with figures ran with `--no-show`, and the other binaries ran without options.
Each run therefore saved its run folder (console record, SVG files, figure index, and X-Ray bundle), and no viewer opened.
The executables ran directly, so the times do not include the start of Cargo.
The debug build is the build of `cargo run` and of the qualification behavior group, which passes `--no-save` instead.
In the release build (`cargo run --release`), process start dominates the short lessons, so their multiples are between about 0.7 and 1.
The behavior group runs the two UAV binaries with the bundled catalogue; the product-family study runs its `--preview` there.
The debug multiple of the product-family study with `--fast-first-run` is not timed.

| Binary | Debug build | Release build |
| --- | --- | --- |
| tutorial_01_system_mapping, tutorial_04_multi_fidelity, tutorial_05_compensation, tutorial_06_point_optimization, tutorial_07_batch_analysis, tutorial_08_requirement_spaces, starting_recipes, population_search, global_compensation, application_beam_point, application_product_family, application_truss | about 0.1 to 0.2 | about 0.7 to 0.9 |
| application_xray, learning_response_boundary, application_bead_descent, tutorial_09_component_solution_space | about 0.2 to 0.5 | about 0.8 to 1 |
| application_crash, data_to_model_to_solution_space | about 0.5 to 0.8 | about 0.8 to 1 |
| application_crash_workbook | about 0.9 | about 1.7 |
| tutorial_02_box_solution_space (reference) | 1 | 1 |
| tutorial_03_surrogate_model | about 1.7 | about 1.1 |
| inspect_optimization_decisions (Bayesian section: 600 acquisition searches in six iterations) | about 3 | about 2 |
| application_xray_stored_data | about 5 | about 5 |
| bayesian_point_optimization | about 26 | about 8 |
| application_continuous_area_stiffness `--fast-first-run` (not timed again, see below) | about 33 | about 7 |
| application_continuous_area_stiffness (default study, estimated; not timed again) | about 40000 | about 9000 |
| application_truss_movable_node_optimization `--fast-first-run` (one run, see below) | about 22 | not timed |
| application_truss_movable_node_optimization (default lesson, one run with `--no-save`) | about 34 | not timed |
| application_truss_movable_node_solution_spaces `--fast-first-run` (one run, see below) | about 110 | not timed |
| application_truss_movable_node_solution_spaces (default study, estimated) | more than 19000 | not timed |
| application_uav_product_family `--preview` | about 0.05 | not timed |
| application_uav_seed_search | about 2.6 | about 1.4 |
| application_uav_product_family `--fast-first-run` | not timed | about 130 |

The default continuous-area study is too long for routine timing, so its row is an estimate.
An earlier series timed, in the release build, the four cases with 500 samples (division counts 1 to 4) and the case with
4 divisions and 100 samples once each with the default budgets. The growth of the time with the sample count at 4 divisions
gave the other cases. The sum over the 20 cases gave a default study about 1200 times as long as the fast first run.
The row multiplies the fast-first-run values of both builds by that factor.
Both continuous-area rows were measured when the study saved three case figures for each combination of division count,
sample count, and seed. It now saves about 40 for each combination (the region figures, the metric views of each method,
and the comparison views). The rows were not timed again: the only later check ran on a computer under full processor
load. In that check (debug build, `--fast-first-run --no-show`, three executions each), one execution took 20 to 38 s with
the case figures and 22 to 38 s with `--no-case-figures`, so the difference stayed within the spread between executions.
Run the default study with `--release`, or pass `--fast-first-run`.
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
| 02 | [tutorial_02_box_solution_space](src/bin/tutorial_02_box_solution_space.rs) | Grow, sample, evaluate, label, and trim a box. Validate with separate random draws. | The largest square inside the unit disk has area two. A sampled candidate need not remain entirely inside the disk. |
| 03 | [tutorial_03_surrogate_model](src/bin/tutorial_03_surrogate_model.rs) | Fit polynomial and Gaussian-process response models. Compare independent midpoint prediction errors. | A cubic spring law lies exactly in the degree-three polynomial basis, up to floating-point error. |
| 04 | [tutorial_04_multi_fidelity](src/bin/tutorial_04_multi_fidelity.rs) | Correct approximate responses selected near a requirement boundary. Count actual low and high model rows. | A known bias explains the chosen score band. Unselected rows retain approximate evidence. |
| 05 | [tutorial_05_compensation](src/bin/tutorial_05_compensation.rs) | Hold A-space choices fixed and search B-space adjustments. Inspect selected evidence and search work. | For `(a+b-1)^2 <= 0.01` and `b` in `[0,1]`, compensation exists exactly for `a` in `[-0.1,1.1]`. A local search miss is inconclusive. |
| 06 | [tutorial_06_point_optimization](src/bin/tutorial_06_point_optimization.rs) | Minimize a bounded quadratic with steepest descent and a line search. Inspect a one-call pattern search. | The exact minimum is `[1,-2]`. A feasible incumbent returned by a work limit does not establish an optimum. |
| 07 | [tutorial_07_batch_analysis](src/bin/tutorial_07_batch_analysis.rs) | Compare sample counts using the same initial generator state. | The uniform `[0,1)` mean is 0.5. Its sample-mean standard error is `sqrt(1/(12*n))`. One comparison gives no significance claim. |
| 08 | [tutorial_08_requirement_spaces](src/bin/tutorial_08_requirement_spaces.rs) | Separate performance satisfaction, physical feasibility, acceptance, and usefulness. | Four input rows cover every performance/physical label combination. The selected rule changes labels, not physical evidence. |
| 09 | [tutorial_09_component_solution_space](src/bin/tutorial_09_component_solution_space.rs) | Search the Cartesian product of separate planar and corner-removal components. Validate sampled combinations. | Exact acceptable component lengths are two and one. Planar measures can be estimates. Finite samples do not certify all combinations. |

The sequence corresponds to the concepts in the DesignOptPy tutorials.
These native lessons use current Rust interfaces and explicit native algorithm choices.
Tutorial 07 uses uniform samples rather than normal samples, with its corresponding analytic standard error.
These choices preserve the learning objective. They do not claim numerical or feature parity.

Tutorial 09 uses the lesson budget of the DesignOptPy component tutorial: 100 model rows per iteration,
five growth iterations, and three consolidation iterations. It keeps the library measure settings.
Its printed workload states these choices.
It prints the product measure as unavailable if the initial geometry work limit prevents measurement.
An unavailable measure is distinct from a measured zero. The typed termination remains visible.
The complete cut-direction and anchor search remains enabled.
Noisy Monte Carlo measure rankings can select different geometry.
`options.trimming.measure.number_samples` sets the ranking sample count. Fewer samples cost less and can change the retained region.

The module `ellipses` holds a small requirement-space model in two design variables.
`two_ellipses_requirement_space(designs, &TwoEllipses)` returns one performance measure and one physical
feasibility measure per design: the normalized squared radius of the design in each of two rotated ellipses.
A measure of at most one means inside or on that ellipse, so the upper limit one makes a design good or physically feasible.
Tutorial 08 labels fixed rows; this model gives each requirement-space rule a continuous region to search.
`TwoEllipses::default()` holds the ellipses of the DesignOptPy model, and its tests compare the measures with DesignOptPy values.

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
| [data_to_model_to_solution_space](src/bin/data_to_model_to_solution_space.rs) | Fit a cross-validated linear surrogate to noisy data, grow a box with the surrogate, and check the box on the noise-free system. | Purity is a Monte Carlo estimate with a Wilson interval, not a proof. |
| [inspect_optimization_decisions](src/bin/inspect_optimization_decisions.rs) | Read retained records of limited-memory BFGS, Nelder-Mead, box search, and Bayesian optimization; draw the Bayesian frames. | The quadratic minimum `[0.25, -0.5]` and the Forrester global minimum near `x = 0.7572` are known. |
| [population_search](src/bin/population_search.rs) | Compare a genetic algorithm, differential evolution, and particle swarm on the Himmelblau function. Options set the swarm inertia, cognitive and social weights, and velocity bound. Each value must be a finite nonnegative number, and the binary checks this before any search runs. The file explains the order-2 stability condition of the swarm and gives an unstable setting as an exercise. | A work limit is not convergence. The best design is evidence, not a global proof. |
| [application_truss_movable_node_optimization](src/bin/application_truss_movable_node_optimization.rs) | Optimize the movable node positions of a catalogue truss for minimum displacement, minimum mass, and the best combined margin score with SQP or the genetic algorithm. The combined problem starts at the displacement design, away from the kink of the score at the initial truss. | The binary checks that the reported objectives equal the model responses (relative `1e-10`). Each result is a local optimum. `--fast-first-run` stops each problem after 5 iterations. |
| [application_truss_movable_node_solution_spaces](src/bin/application_truss_movable_node_solution_spaces.rs) | Compare a box solution space with planar-trimming and corner-removal component solution spaces, one component per movable node, for displacement, mass, or combined limits, and draw the regions at the nodes that they move. | Finite sampling estimates the regions and certifies nothing. The default study is very long; see "Additional engineering studies". |
| [application_xray_stored_data](src/bin/application_xray_stored_data.rs) | Evaluate the crash model once, bind the rows to X-Ray, and explore and trim them without a model. | Default 50000 rows, as in the Python example. Rows are tested designs only. |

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

## Integrate expensive models and global adjustments

[bayesian_point_optimization](src/bin/bayesian_point_optimization.rs) packages Gaussian-process fitting and bounded acquisition searches.
The physical callback returns its objective followed by declared inequality residuals.
Every residual uses the inclusive convention `residual <= tolerance`.
Before an actual feasible observation exists, the acquisition seeks modeled feasibility.
After one exists, expected improvement measures possible objective improvement over that observed feasible incumbent.
The acquisition multiplies expected improvement by modeled inequality satisfaction.
The example consistently uses latent predictive deviations for both terms.
Its joint probability assumes conditionally independent response outputs and does not certify feasibility.

Physical response rows, surrogate fit calls, and acquisition predictor rows have separate hard budgets.
The acquisition preflight reduces its iteration allowance before it can exceed its query-row budget.
An acquisition maximizer remains a proposal.
`selected_observation` identifies the actual observation supplying the returned point and scalar.
`best_feasible` separately retains the historical best feasible index.
An optional fresh final observation replaces the selected observation and can withdraw threshold success or feasibility.
It does not refit retained models. Denied final work preserves history with unavailable qualification.
A zero or exhausted fit budget preserves earlier physical evidence.
The result aggregates covariance likelihood evaluations and fitting fallbacks across per-output GP diagnostic records.
These totals remain separate from fit calls. Each output adds fitted work plus available primary-attempt work.
Optional diagnostics retain `GaussianProcessFitDiagnostics.outputs`, including each output's termination, failure, and recovery evidence.
The dimensionless example forbids `(0.3,0.7)` while minimizing `(x-0.5)^2`.
Its exact feasible minimum is 0.04, at either interval boundary.
Defaults use ten initial rows, 30 rounds, 100 acquisition starts, one selected response, and exploration 0.2.
Each start predicts about 37 rows per round (at least 19, because a poll row that the box clamps onto the incumbent is not predicted), so the default run predicts about 111,000 rows.
The binary option `--acquisition-starts N` sets another start count. Fewer starts predict fewer rows,
but they can miss the best acquisition peak and change the random stream, the selected designs, and the counts.
The default GP fixes squared-exponential covariance and constant trend.
`designopt_point::bayesian` provides the general option surface: sampler, acquisition choice and optimizer, exploration schedule, equality and direct constraints, and kernel and basis families.
This example studies expected feasible improvement with modeled feasibility.
`warm_start_hyperparameters` (default false) starts each refit's hyperparameter search at the previous fitted values of each output.
It usually needs fewer likelihood evaluations, but the search can stay near the previous optimum, so models and selections can change.
Training windows limit fitting inputs only. All observations still define novelty and historical selection.
Empty acquisition rounds count and can invoke progress. Model and trial-point retention remain explicit options.
Read [the workflow contract](src/bayesian.rs) before adapting its finite response and inequality-only interface; the library solver `designopt_point::bayesian` also accepts equality constraints.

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
| [application_crash](src/bin/application_crash.rs) | Two constant collapse forces, mass in kg, strokes in m, and speed in m/s. Fix three inputs and search force ranges with box SSO, starting from the bad tip design `[4.05e5, 4.05e5] N` of the good triangle. | Nonpositive energy balance means sufficient available absorption work. Peak acceleration uses the larger force. The box is compared with the largest analytic good box, and its exact good share (`good_area_fraction`) is its purity without sampling error. The model has no crash time history. |
| [application_xray](src/bin/application_xray.rs) | Five-variable crash model with native force/force and force/mass sections. A saved run exports SVG, CSV, and portable JSON files into the `xray_crash` subfolder of its run folder and opens the figure index. | Hidden coordinates vary within the chosen solution box. A plot location does not certify every unobserved hidden-coordinate combination. |
| [application_product_family](src/bin/application_product_family.rs) | Share beam-height choices between three variant intervals, in metres. Use exact intersections, verified region witnesses, and exhaustive assignment traversal with native continuous cost search. | The analytic cost reference is 2.0058. Complete discrete traversal does not certify arbitrary continuous subproblems. Numerical search misses remain unresolved. |
| [application_crash_workbook](src/bin/application_crash_workbook.rs) | Read the packaged shipped workbook and create its actual registered compiled crash evaluator. Compute every declared projection without a window. A saved run exports the bundle into the `xray_crash_workbook` subfolder of its run folder and opens the figure index. | Workbook configuration stays separate from model code. `Monitor` and plot-row layout values remain explicit display controls; `--monitor N` replaces the workbook monitor for one run. Only `--gui` opens the native window. |
| [application_bead_descent](src/bin/application_bead_descent.rs) | Optimize linear functional nodal heights for a frictionless bead under 9.80 m/s² gravity. Compare with exact segment kinematics and a refined cycloid. | The segment time is exact for the stated polyline. Nodal design, smooth-curve refinement, and optimizer termination are separate approximations. |

The beam and crash equations live in [src/lib.rs](src/lib.rs).
Their documentation gives input domains, response columns, units, assumptions, and failure behavior.
Application models are defined in Rust source.
The crash workbook is copied under [data](data/README.md), with its source license.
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

The point tutorial's SVG history (`point_history.svg`, written by a saved run) uses actual retained iteration coordinates and labels its horizontal axis `Iteration`.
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
`--samples N` explicitly overrides the workbook projection sample count.
`--monitor N` replaces the workbook display monitor (2 in the packaged workbook) before the session or window starts.
When a window opens, an ordinal above the number of connected monitors selects the last monitor, without a warning.
The printed display settings give the requested monitor and the workbook value it replaced.
A plain run computes every declared projection without a native window.
It saves the X-Ray bundle (one SVG figure per pair, CSV results, and a portable JSON session) into the `xray_crash_workbook` subfolder of its run folder.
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
The package's default feature set is empty.
The package metadata declares this headless runtime contract and the `--no-save` opt-out for automated qualification.

For manual desktop learning, run:

```powershell
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --features gui --bin application_crash_workbook -- --gui
```

The bead model uses `v=sqrt(2*g*drop)` from conservation of energy.
Each linear segment takes `2*segment_length/(starting_speed+ending_speed)` seconds.
This formula handles a finite descending launch from rest without adding an artificial speed.
A flat launch segment has infinite travel time and is explicitly unreachable.
Curves above the launch height are rejected.
The cycloid reference solves the endpoint relationship by bracketed bisection.
`brachistochrone_endpoint_error` returns signed horizontal and vertical residuals, without squaring them.
For small angles, a Taylor expansion through order 17 evaluates `theta-sin(theta)` without severe cancellation.
The reconstructed endpoint must meet the existing per-coordinate `1e-8` gate.
Refining its polyline nodes approaches the analytic time `angle*sqrt(radius/gravity)`.
The model assumes a frictionless bilateral track, constant gravity, and no drag.
Node energy checks establish arithmetic consistency under those assumptions.
Functional evaluation queries the actual interpolation curve with sixteen subdivisions per support interval and preserves every support knot.
Linear interpolation gives exact polyline time up to rounding.
Changing to cubic interpolation requires a separate refinement study for its smooth-curve integration error.

## Additional engineering studies

`application_continuous_area_stiffness` studies two parallel bars with sampled cross-sectional area distributions.
`ContinuousAreaConfig` requires positive finite lengths/moduli and at least two integration points.
One area value per bar gives a constant section; multiple values use shape-preserving cubic Hermite interpolation.
The model integrates compliance `1/(E*A(x))` by the trapezoidal rule, takes each reciprocal, then adds parallel stiffnesses.
The study is a batch: each combination of a division count (area values per bar), a sample count, and a seed is one run.
`ContinuousAreaStudyOptions::default()` is the full study: division counts 1 to 4, sample counts 100 to 500 in steps of 100,
seed 4, 50 fixed iterations per phase, 1000 to 10000 padding rows, 1000 integration points, a stiffness within ten percent
of the midpoint design, 1000 independent validation draws per region, and 1000 drawn trusses per area figure. It holds 20 runs
and is a long run in the release build and a very long run in the debug build (see the run-time table). `-- --fast-first-run` starts from `ContinuousAreaStudyOptions::fast_first_run()`:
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
(`--no-case-figures` skips them), and `Summary.csv` with one row per method and run.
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
`DisplacementAndMass`) and `Summary.csv` with one row per problem.

The solution-space study compares a box solution space with planar-trimming and corner-removal component solution
spaces (`--component-methods planar,corner`; `""` runs the box only) for the studies of `--studies` (displacement, mass,
displacement-and-mass, run in that order). Each node gets its own region, so the position of one node does not restrict
the others. `MovableNodeStudyOptions::default()` is the full study of DesignOptPy: `36-coordinate-spatial`, the
displacement study with the box and planar trimming, and the catalogue budget of 300 iterations per phase of 100 samples
with 1000 to 10000 padding rows. It is a very long run (see the run-time table). `--fast-first-run` uses
`4-coordinate-planar` with 10 iterations per phase. Every method of a study starts a new ChaCha8 generator from
`--seed` (common random numbers), and native seeds do not reproduce NumPy samples.
`--validation-samples N` checks each region with independent draws (95 percent Wilson interval), and
`--reference-searches` first runs one genetic-algorithm search per study for comparison. After each study, the binary
prints one line per method (`normalized measure`, termination reason, and validation `k of n draws valid`) and saves the
comparison views (`PerformanceComparison<Label>/`) and, unless `--no-case-figures`, the metric views of each method
(`PerformanceBox<Label>/`, `PerformancePlanarTrimming<Label>/`, `PerformanceCornerRemoval<Label>/`). After all studies it
saves the truss figures: `InitialTruss`, the reference figures, and per study `TrussResult<Label>/InitialTrussBoxComponent`
and `TrussResult<Label>/InitialRandomTrussComponent<k>`, trusses drawn inside the planar regions, else the corner regions,
else the box (`draw_study_trusses`). `Summary.csv` holds one row per study and method.

The truss figures (`movable_node_truss_figure`) draw the initial truss light grey, an optimized truss blue, and sampled
trusses yellow, each deformation magnified 25 times, with the support wall, the load arrow, and the regions of a study at
the nodes that they move: the box in neutral grey outlines, planar regions purple, corner regions cyan. Region surfaces in
3D have no edge lines, because an edge on every small triangle would hide the truss. The legend sits above the data area,
as in every Rust figure, instead of beside the axes as in DesignOptPy, so the figures keep the default size times the
catalogue `figure_size_multiplier`. A spatial truss also saves one camera turn of each truss figure
(`write_movable_node_figure`): SVG frames in `<figure>-rotation/` from the azimuth 10 degrees at the static elevation,
which the figure index plays with a slider. A figure without region layers writes all 150 frames, 2.4 degrees apart, for
a slider at 30 frames per second. A figure with region layers (the box, planar, or corner regions of a study) writes every
fifth frame (`ROTATION_REGION_FRAME_STEP`), 30 of 150 frames 12 degrees apart, for a slider at 6 frames per second, so
both turns play in 5 seconds. The console line names the count: `Frames: <folder> (150 frames)` or
`(30 of 150 frames)`. The frames show the bounding-box axes of the scene renderer, which the static view hides. Built
with the `gif-export` feature (see "Draw population stages and Bayesian progress" for the build command), a run also
saves `<figure>.gif` with all 150 frames. A turn of a figure with region surfaces is large, because every frame holds
every surface triangle; the frame step cuts its disk use five times. Measurement (`9-coordinate-spatial`, displacement
study, box and planar regions, `--iterations 10 --no-case-figures --random-trusses 0`, debug build; here 1 MB is 2^20
bytes): the figure `TrussResultDisplacement/InitialTrussBoxComponent` held about 33000 primitives, one frame took
4.3 MB, and the 30 written frames took 128 MB (134505155 bytes) and about 12 s to render. All 150 frames took 641 MB and
about 58 s on the same computer. The 150-frame turn of `InitialTruss`, without regions, took 0.9 MB. The default
`36-coordinate-spatial` has four times as many movable nodes, so its region turns are larger (estimate: about 0.5 GB
each). `--no-rotating-views` skips the turns.
The optimization lesson runs at the run-logger threshold `Info`, and the solution-space study keeps `Warn` (see "Saved
results and figures").

`car_crash_good_geometry` derives a closed triangle or quadrilateral in force space.
Good designs satisfy every performance requirement. This model has no physical feasibility requirement.
It maximizes the inscribed axis-aligned box area over two quadratic intervals.
The `CrashGoodGeometry` result contains the polygon and box. It does not choose a center or initial design.
The acceleration bound must exceed `E/(stroke1+stroke2)`; equality leaves zero area and is rejected.
The sampled crash search and analytic geometry remain separate evidence.

`application_uav_seed_search` uses the quadrotor catalogue that `designopt-applications` bundles (`bundled_quadrotor_catalogues`).
`--catalogue-folder DIRECTORY` reads the five component facet files that the `designopt-applications` README describes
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

Other options replace single settings. A saved run writes the SVG figures of each component into its run folder and opens
the figure index. `--no-show`, `--no-save`, and `--output DIRECTORY` work as for every lesson; all options can come in any order.
The `uav_figures` module draws the figures (`write_family_figures`), with the paths and styles that DesignOptPy uses:

| Figure | Path in the run folder |
| --- | --- |
| Solution spaces: a tile of all products, then one tile per product, with the box solution space (dashed), the component solution space (solid, light fill), with `--compensation` the compensation space (dotted, darker fill), and the catalogue hull (black) | `component-<k>-<name>/solution-spaces.svg` |
| Cost comparison: the cost of each assignment of the box (yellow squares), component (blue circles), and compensation (purple diamonds) family searches against its number of component designs, a line through the cheapest cost of each number (dashed, solid, dotted), and the component cost of the independent designs (grey cross); the title gives the economies-of-scale exponent and the complexity cost | `component-<k>-<name>/cost-vs-number-of-designs.svg` |
| One assignment of one family search (`<kind>` is `box`, `component`, or `compensation`; `<n>` the one-based position of the assignment in the candidates of the search): the solution space of each product in the color of its group, the catalogue hull, and per group the group bounds (dashed), the start (cross), and the optimized design (circle, only with a finite cost); the title gives the one-based group labels and the cost | `component-<k>-<name>/<kind>/assignment-<n>.svg` |
| Run distributions (step 6): histograms of the final costs of the GA runs with the best and median cost, of the finite-cost assignment counts in unit bins, and of the run times with the median; the title names the runs and the failed runs | `component-<k>-<name>/metaheuristic-run-distributions.svg` |

`<k>` is the one-based component number and `<name>` the lowercase component name (`motor`, `frame`, `esc`, `battery`,
`propeller`). A saved run draws an assignment figure for every assignment that had a cost search (`FigureSelection`);
an assignment rejected before any cost search gets none. Components of two coordinates (frame, controller) use 2D tiles in three columns; the others use 3D scenes in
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
- With the Cargo feature `gif-export` (`cargo build -p designopt-examples --features gif-export`), which turns on the
  feature of `designopt-plotting`, `designopt_plotting::animation::write_gif` also exports the frames as a GIF file.
  Default builds do not render GIF files.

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
cargo test --manifest-path designoptrs/Cargo.toml -p designopt-examples --test bayesian_observed_incumbent --test global_compensation_evidence --test crash_workbook_model --test bead_travel_physics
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
