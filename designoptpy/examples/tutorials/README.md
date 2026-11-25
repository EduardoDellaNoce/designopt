# DesignOptPy tutorials

[All examples](../README.md) · [Mathematical examples](../simple_examples/README.md) ·
[Physical applications](../application_examples/README.md)

These tutorials introduce DesignOptPy through small Python examples.
A design contains variable values.
A model predicts its outputs, and requirements determine whether those outputs are acceptable.
The lessons demonstrate this workflow and explain the methods behind it.

The lessons use objects, typed dataclasses, and explicit `numpy.random.Generator` instances.
A dataclass stores named settings or result fields.
Each stochastic tutorial uses random sampling and creates its own generator.
It leaves the global random state of NumPy unchanged.

Each numbered lesson provides a `run()` function with a typed return value.
[starting_recipes.py](starting_recipes.py) provides three recipe functions instead (see [Choose a bounded workflow](#choose-a-bounded-workflow)).
Import a function to inspect its result, or execute a script with `uv run python examples/tutorials/tutorial_NN_name.py`.
A script run and a plain function call print the same results and save and show the same files and figures.
The scripts of tutorials 02, 03, 04, 07, and 09 also display the progress records of their library calls:
one per search iteration or active-learning round.

What a lesson does when it runs:

- It records the run in a new folder, `RESULTS/<workflow>/<timestamp>`, below the current folder.
  It prints the path of this run folder first.
- It prints its result. Where an exact answer exists, it prints that answer beside the computed result.
- Solution space lessons also print an independent sampled purity.
  This is the fraction of new random designs in the result that meet the requirements.
- The run folder holds `Console Output.txt`, a copy of the console output.
  It also holds the figures of the lesson as Portable Network Graphics (PNG) files.
  Tutorial 07 also keeps a copy of its case table, which is input data.
  It never holds copies of source files.
- Tutorials 02, 03, 04, 06, 07, and 09 and the region recipe then show their figures in windows.
  The run ends when you close the windows.
  Tutorials 01, 05, and 08 have no figures.

Function options:

- `results_folder` sets the parent of the run folder. The default is `"RESULTS"`, and `None` writes no file.
- Lessons with figures also accept `show_figures` (default `True`) and `keep_figures` (default `False`).
  - `show_figures=False` opens no window.
  - `keep_figures=True` leaves the figures open after the function returns, for interaction at a Python prompt.
    With `show_figures=True`, the windows open and the function returns without waiting.
    With `show_figures=False`, call `matplotlib.pyplot.show()` to display them later.
  - Without `keep_figures`, the figures close at the end of the call.
  - With `results_folder=None` and both options false, the lesson draws no figure.
- Box and component lessons accept their typed `options` objects and `rng` arguments directly.
- Other lessons expose their relevant model, training, calibration, solver, and case settings.
  The function docstrings define those settings.
  The defaults are the lesson configurations, and the problem constants stay fixed.

Script options:

- `--no-save` writes no run folder.
- `--no-show` opens no window. Only the scripts with figures accept it: tutorials 02, 03, 04, 06, 07, and 09, and `starting_recipes.py`.
  The figures are still saved in the run folder.
- `--fast-first-run` runs the short settings of the module constant `FAST_FIRST_RUN`.
  Only tutorial 04 accepts it, because its default training uses one million candidates per acquisition.
  From Python, call `run(**FAST_FIRST_RUN)`.
- On a computer without a display, use `--no-show`, or `show_figures=False` from Python.

## Learning sequence

Tutorial 01 introduces the mapping and evaluation pattern used by later lessons.
Tutorials 03–05 extend evaluation with surrogate models and active learning, multi-fidelity searches, and compensation.
Tutorials 06–09 cover point optimization with a selectable solver, batch studies of SSO options, requirement rules, and component decomposition.
Follow the prerequisites listed below, then choose lessons for the behavior you need.

### Tutorial 01: System mapping

**File:** [tutorial_01_system_mapping.py](tutorial_01_system_mapping.py)

Write a vectorized system function and wrap it with `CallableMapping`.
The example returns one distance per design in a single mapping call.

Design arrays have shape `(n_samples, n_dimensions)`.
Each row contains one design, and each column contains one variable.
Vectorized evaluation processes the rows together through array operations.
NumPy expands the shared target across all design rows during subtraction. This is broadcasting.
The returned response axis has length one, called a singleton dimension.
`CallableMapping` wraps a system function in the mapping interface of the library.

**Prerequisites:** None.

### Tutorial 02: Box solution space optimization

**File:** [tutorial_02_box_solution_space.py](tutorial_02_box_solution_space.py)

Configure `MappingEvaluator` and `BoxSsoOptions`, then call `optimize_box`.
Inspect the bounds and retained evidence in `BoxOptimizationResult`.
The example searches for a box inside a circular region of good designs.

SSO searches for a region of good designs.
Starting from a good seed design, the algorithm grows the box and trims it using sampled evaluator labels.
Box bounds provide interpretable variable ranges for design and manufacturing decisions.
Finite samples guide the search.
They cannot prove that every point in the returned box is good.

Checks that the lesson provides:

- The analytic reference is the largest square inside the unit circle, with half-width `1/sqrt(2)` (about 0.7071) and area 2.
- `sampled_purity(box)` checks the returned box with new samples from a separate generator.
- The lesson prints the squared radius of the box corner farthest from the origin.
  A value above one proves that part of the box lies outside the circle.
- The figure shows the circle, the reference square, the returned box, and the labeled samples of the last iteration.
  When a corner of the box leaves the circle, the area outside the circle is red and hatched, and an inset magnifies one corner.

The lesson also shows the usual SSO convergence views from `plot_box_metrics`: one figure per metric over the iterations.
The metrics include the box measure, the interval widths and bounds, the growth rate, the sample purity,
the evaluation count, and the elapsed time.
They show how the exploration phase grows the box and the consolidation phase trims it.
The measure view draws the area of the largest square as a reference, and the purity panel draws the target purity
that the run's options set (the view reads it from the result).
A note in the measure view gives the independent purity of the returned box.
No box inside the circle has a larger area.
A final measure above the reference therefore proves that the box holds bad designs that the finite samples did not find.
A saved run keeps these views in the `metrics` subfolder of the run folder.

**Prerequisites:** Tutorial 01.

### Tutorial 03: Surrogate models

**File:** [tutorial_03_surrogate_model.py](tutorial_03_surrogate_model.py)

Learn a surrogate of the distance from the origin with `train_top_down_mapping`, in two active-learning stages.
Three variables lie in `[-6, 6]`, and a design is good when `2 <= d <= 5`, so the good designs fill a hollow sphere.
A surrogate is an approximate model learned from evaluated designs.

The two stages:

1. Active learning from 10 random initial designs. Each round evaluates designs near the predicted boundaries,
   where a label changes. Stage 1 evaluates `10 + iterations + iterations // 3` designs, 36 by default.
2. A boundary-band refit with `select_boundary_band`: a new model of the same class fits only the first-stage designs
   near a limit. Their absolute deficit `min(|d - 2|, |d - 5|) / 3` is at most the band 0.1, and the refit keeps at
   least 20 designs. Active learning then resumes from the refitted model with `initial_model`.

Why the refit helps:

- A label depends only on where the prediction crosses 2 or 5.
- The quadratic `q* = 10/7 + |x|^2/7` equals the distance on both spheres, so it labels every design correctly,
  although the distance is not a polynomial.
- A least-squares fit to all designs also weighs the far designs, where `q*` has large residuals, so it prefers another quadratic.
  The refit is a local fit near the limits and moves toward `q*`.

Checks that the lesson provides:

- Independent random validation designs check the first-stage model and the final model on the same designs.
- The lesson prints the error rate and the false-positive and false-negative rates of both models.
  A false positive is predicted good but truly bad. A rate of an empty class prints `nan`: it is unavailable, not zero.
- The default run lowers the error rate from about 0.080 (first stage) to about 0.005 (final model).
- `training_data.png` shows the training designs of the final model and the first-stage designs that the refit left out.
- `incorrect_predictions.png` shows the wrong labels of both models in a 3-D view and in the slice `|x3| <= 0.5`.

Options: `surrogate_model` (`"quadratic"`, the default, or the slower `"feedforward-network"`), `iterations`,
`candidate_count`, `boundary_band` (`None` runs one stage), `validation_sample_count`, and `rng`.
[surrogate_regression.py](../simple_examples/surrogate_regression.py) compares polynomial and Gaussian-process regression on one response.

**Prerequisites:** Tutorials 01 and 02.

### Tutorial 04: Multi-fidelity evaluation

**File:** [tutorial_04_multi_fidelity.py](tutorial_04_multi_fidelity.py)

Compare three box searches of the ball `d <= 5` in `[-6, 6]^3`: with the true model, with a surrogate, and with both together.
A low-fidelity model is a cheaper approximation, here the surrogate. A high-fidelity model gives the more accurate response, here the true distance.

The steps:

1. Train a surrogate of the distance: active learning near `d = 5` (default) or one Latin hypercube sample.
2. Calibrate its uncertainty threshold with `find_uncertainty_score`: the largest absolute predicted score of a checked design with a wrong label.
   When calibration observes no error, the threshold is unavailable, and the conservative policy sends every query to high fidelity.
3. Build three evaluators: `MappingEvaluator` (high fidelity), `FastForwardEvaluator` (low fidelity), and `MultiFidelityEvaluator`.
   `score_threshold_decision` sends the rows whose absolute predicted score is at most the threshold to high fidelity.
4. Run `optimize_box` from `[3, 0, 0]` with each evaluator, with the same options and the same random state (common random numbers).

Checks that the lesson provides:

- A cost table of true-model evaluations in separate categories: high fidelity (6000 by default), low fidelity (the 40 training designs),
  and multi-fidelity (training, calibration, and the replaced predictions). Validation designs are never a cost.
- The analytical reference is the largest cube in the ball, with half-width `5/sqrt(3)` (about 2.887) and volume about 192.45.
  A box larger than this cube must contain bad designs.
- A comparison table: the volume, the volume ratio, and the sampled purity of each box with its 95 percent Wilson interval.
- `boxes.png` shows the three boxes, the sphere, and the cube in 3-D. `projections.png` shows their outlines in the three coordinate planes.

Options: `surrogate_model` (`"polynomial"` or `"cascade-forward-network"`), `surrogate_degree`, `training_method`
(`"active-learning"` or `"latin-hypercube"`), the search settings, the calibration settings, and `rng`.
The default run trains with one million candidates per acquisition, so it takes longer than most lessons.
`run(**FAST_FIRST_RUN)` or the script option `--fast-first-run` runs 5 iterations, 100,000 candidates, and 10,000 validation designs per box.
Try `run(surrogate_degree=1)`: a linear surrogate cannot follow the curved boundary, and multi-fidelity evaluation then needs many more true-model rows.

**Prerequisites:** Tutorials 01–03.

### Tutorial 05: Compensation

**File:** [tutorial_05_compensation.py](tutorial_05_compensation.py)

Split variables with `CompensationEvaluator` and inspect `CompensationEvaluationMetadata`.
The A-space contains the fixed early choices.
The B-space contains the variables that the optimizer sets for each A-space sample.
The example holds `a` fixed and searches `b` within `[0, 1]` for a satisfying candidate.
It accepts squared error `(a + b - 1)**2 <= 0.01` around the target `a + b = 1`.

Taking the square root gives the equivalent absolute-error band `abs(a + b - 1) <= 0.1`.
A satisfying compensation lies within this band. It need not satisfy exact equality.
A nonnegative `performance_upper` sets the squared-error limit.
Its square root sets the half-width of the band.

How compensation works:

- A-space variables define the reported solution space.
  They stay fixed during each compensation evaluation.
- The search changes B-space values to restore requirement satisfaction.
- This permits good A-space choices that would fail if every variable stayed fixed.
- The outcome depends on the B-space bounds and on the ability of the optimizer to find a good response.

**Prerequisites:** Tutorial 02.

### Tutorial 06: Point optimization

**File:** [tutorial_06_point_optimization.py](tutorial_06_point_optimization.py)

Point optimization searches for one best design.
The lesson runs two bounded point optimizations with one solver from `[3, 1, 1]` in `[-6, 6]^3`.
A design is good when its distance from the origin meets `2 <= d <= 5`.

1. Distance minimization with `optimize_quantities_of_interest`: the objective is `d`, and the residuals `[d - 5, 2 - d]` must be at most zero.
   The analytical answer is the inner radius 2.
2. Performance-score minimization with `optimize_performance_score`: a `MappingEvaluator` turns `d` into the deficit of `2 <= d <= 5`,
   and the default scores rank the designs. Inside the shell the score is `-min(d - 2, 5 - d) / 3`, so the analytical answer is
   the balanced midpoint `d = 3.5` with the score -0.5. The score has a kink there, and the default `"sqp"` still reaches it.

Checks that the lesson provides:

- One summary line per run: the status, the `success` and `feasible` flags, the objective, and the evaluation and iteration counts.
- `check_distance` measures each candidate again: its distance, the bounds check, and the exact requirement check without a tolerance.
  A candidate on the inner sphere that the solver left `1e-11` outside it fails the exact check, although it is right within the solver tolerance.
- A table compares each distance with its analytical answer.
- `candidates.png` shows the two limit spheres, the initial design, and both candidates in 3-D.

Options: `solver` (any name of `list_solvers(problem_family="scalar")`, default `"sqp"`), `options` (the options record of the solver),
`evaluation_budget`, `performance_weight` (default 100), `physical_feasibility_weight`, and `rng` (the seed of a random solver).
The bound-only and unconstrained methods, such as `"trust-region"` or `"nelder-mead"`, ignore the distance inequalities;
their distance run returns a design near the origin with the status `infeasible` or `stalled`. The module docstring names both groups.
[steepest_descent.py](../simple_examples/steepest_descent.py) shows steepest descent with a line search and its progress views.

**Prerequisites:** Tutorials 01 and 02.

### Tutorial 07: Batch analysis

**File:** [tutorial_07_batch_analysis.py](tutorial_07_batch_analysis.py)

Run a table of SSO option cases as one batch with `batch_sso_stochastic_analysis`, and compare the cases.
Each row of the case table is one case. Every case searches the radius-five ball around the origin in `[-6, 6]^3` from `[0, 0, 0]`.

- The packaged workbook [data/batch_tutorial_sphere.xlsx](data/batch_tutorial_sphere.xlsx) holds six cases:
  the reference S001 and five cases that each change one of its options (see [Tutorial data](#tutorial-data)).
- One fixed option applies to every case: `adaptive_growth=False`.
- Every case starts from the same random-generator state (common random numbers), so the differences between cases come from their options.
- `solution_space_type="component"` runs component SSO with the variable groups `[x1, x3]` and `x2`.

Caps:

- `maximum_iterations` caps each phase of every case, and `sample_count` scales the sample settings of all cases by one common factor.
  With both caps, each case evaluates at most `2 * sample_count * maximum_iterations` designs.
- A cap can change a case or make two cases equal. The runner then warns with `CaseLimitsWarning`, for example
  "case_limits made these cases execute equal settings: S001 and S006".
- The executed options of each case (`result.executed_options`) state what it ran.

What the lesson prints and draws:

- One line per case: the executed sample count, phase iterations, and growth rate, then the final measure,
  the last sample purity, the evaluation count, and the termination reason.
- The comparison and sensitivity figures of all cases, saved below `batch_metrics` in the run folder and shown.
  The sensitivity figures read the executed options, so cases that ran alike show no effect.
- With a run folder, the metric figures of every case (`case_figures`), saved below `batch_metrics/<case ID>` and closed at once.
  A saved default run draws 61 figures, so it is the longest lesson; pass `case_figures=False` for a shorter saved run.
- A saved run keeps a copy of the case table.

`cases` also accepts another case table in any format of `read_batch_cases`, or a sequence of `BatchCase` records.
Tutorial 10 repeats cases with several seeds to give replicate evidence; one run per case shows sensitivity, not significance.

**Prerequisites:** Tutorial 02.

### Tutorial 08: Requirement spaces

**File:** [tutorial_08_requirement_spaces.py](tutorial_08_requirement_spaces.py)

Apply all four `RequirementSpace` values, Omega-0 through Omega-3, to the same designs.
Use `requirement_space_labels` to inspect acceptable and useful labels under each rule.

Performance satisfaction (`good`) and physical feasibility (`feasible`) are separate Boolean conditions.

- Acceptable labels control trimming and sampled purity, the fraction of accepted rows.
- Useful labels support retained geometry during leanness and determine the useful sampled measure.
  Leanness removes geometry that useful samples do not support.

Omega-2 is the default rule.

| Rule | Acceptable | Useful | Interpretation |
| --- | --- | --- | --- |
| Omega-0 | `good` | `true` | Judge performance and keep every row useful. |
| Omega-1 | `good & feasible` | `true` | Accept only rows meeting both conditions. |
| Omega-2 | `good` | `feasible` | Judge performance and usefulness separately. |
| Omega-3 | `good \| ~feasible` | `feasible` | Judge performance only where the design is physically feasible. |

Symbols: `true` includes every row, `~` means logical NOT, `&` means AND, and `|` means OR.
The returned row order is good/feasible, good/infeasible, bad/feasible, and bad/infeasible.
Omega-3 accepts infeasible rows, so their performance does not force trimming.
Those rows remain not useful and cannot support useful geometry.
The rule changes labels without changing responses or proving physical feasibility.

**Prerequisites:** Tutorial 01.

### Tutorial 09: Component solution spaces

**File:** [tutorial_09_component_solution_space.py](tutorial_09_component_solution_space.py)

Use `ComponentLayout` to assign variables to two component groups.
Configure `ComponentSsoOptions` and call `optimize_components`.
Use `candidate_factories` to select each region's geometry and bind its immutable `trimming_options`.
A factory creates a region object. Immutable options cannot change after creation.
`ComponentOptimizationResult` returns one region per component and the system-level outcome.

Each component retains its own candidate geometry.
The optimizer evaluates combinations from the Cartesian product of the components against the system requirements.
A Cartesian product contains all combinations of points from the component regions.
This representation supports modular design and separate team ownership while it checks the combined system.

The two geometries:

- The first factory trims with planes and uses slack 0.5, half the allowed evidence-based displacement.
- The second factory removes axis-aligned corners beyond an anchor in every coordinate.
- Each component has one variable here, so both geometries trim interval ends.
- An oblique planar cut can retain different points from an axis-aligned corner cut.
  To see this difference, use a two-variable component in an interactive extension.
- Keep the bounded first lesson. Its sampled estimates do not certify every combined design.

Checks that the lesson provides:

- The exact acceptable intervals `[-1, 1]` and `[-0.5, 0.5]`, with lengths 2 and 1, are the analytic reference for the region measures.
- `sampled_purity(result)` draws new values from each region and checks the combined designs directly.
- The figure shows each region over its exact interval.

**Prerequisites:** Tutorial 02.

## Tutorial data

The [data](data/README.md) folder holds the input data of the tutorials.
[batch_tutorial_sphere.xlsx](data/batch_tutorial_sphere.xlsx) is the case table of tutorial 07: six box SSO cases around the reference case S001.
Its headers are the option names that `read_batch_cases` reads. The folder README lists the table, its units, and its provenance.

## Choose a bounded workflow

**File:** [starting_recipes.py](starting_recipes.py)

Choose point optimization when you need one design that minimizes an objective.
Choose solution space optimization when you need a region that meets inclusive performance limits.
These recipes use dimensionless variables.
For a physical model, state the coordinate, force, mass, and response units before you define limits.

Each recipe function records its own run folder below `RESULTS` by default, and accepts `results_folder=None` to write no file.
A direct run of the script calls `run_point()` and then `run_region()`, so it creates two run folders.
It then shows the region figure.

### `run_point()`

- It minimizes the squared distance to `[1, 1]` with the inequality `x + y - 1 <= 0` inside `[0, 2]^2`.
- The analytic optimum is `[0.5, 0.5]` with objective 0.5.
- Sequential least squares programming (SLSQP) receives at most 40 iterations.
- One total callback-row cap allows at most 400 objective and constraint rows together.
  A callback-row cap limits how many design rows the supplied functions may evaluate.
- The recipe rejects failed termination or an independently detected final infeasibility.
- The recipe prints the analytic answer beside the result, and the tutorial tests compare them.

### `run_region()`

- It searches for designs whose squared radius is at most one, starting from the good origin.
- Each iteration samples 100 designs, and a fixed seed makes the search repeatable.
- A separate seed draws the validation samples, which do not consume search work.
- The returned purity is a sampled fraction, not a proof that the region is good.
- The recipe prints the returned box and the purity.
  Its figure shows the validation samples, colored by their acceptable label.
- It accepts `show_figures` and `keep_figures` like the lessons with figures.

### `run_budget_limited_point()`

- It allows pattern search only one objective row.
- It returns the feasible initial design `[0.25, 0.25]` with objective 1.125 and status `MAX_EVALUATIONS`.
- This feasible incumbent, the best evaluated design so far, does not establish an optimum.
- Inspect `budget_exhausted`, `converged`, `success`, and the actual counts.
  The recipe prints the status, the budget and convergence flags, and the objective row count.
- Callback-row caps and the native solver limits are separate controls.
- The script does not call this recipe. Import and call it from Python.

## Run the tutorials

From `designoptpy`, follow [dependency setup](../../README.md), then run:

```shell
uv run python examples/tutorials/tutorial_01_system_mapping.py
uv run python examples/tutorials/tutorial_02_box_solution_space.py
```

1. Read Tutorial 01 for the shared design-to-output mapping pattern.
2. Read Tutorial 02 before tutorials 03, 04, 05, 06, 07, and 09.
3. Select another lesson: surrogate models and active learning (03), multi-fidelity searches with a surrogate (04), compensation (05),
   point optimization (06), batch studies of SSO options (07), requirement rules (08), or component regions (09).

Each script run saves a new run folder below `RESULTS` in the current folder.
Pass `--no-save` to write no file, and `--no-show` to open no figure window.

### Relative run times

Most lessons are short. Two are longer:

- Tutorial 04 trains its surrogate with one million candidates per acquisition. `--fast-first-run` runs its short settings,
  about one tenth of the default run.
- A saved run of tutorial 07 draws 61 figures. It took 80 s and 179 s in two saved runs on one development computer under heavy load,
  and the batch itself took 34 s of it. `case_figures=False` skips the 54 case figures.

The table gives the time of one direct script run, `uv run python examples/tutorials/<file>`, as a multiple of the Tutorial 02 run.
Each run saved its run folder and figures. Scripts with figures ran with `--no-show`, so the times exclude the time a window stays open.
Each time includes the start of the interpreter and the imports, which are most of the work of the shortest lessons.
Another computer or another load changes the times, so read the values as rough ratios.

- Tutorials 01, 02, 05, 08, and 09 and `starting_recipes.py`: the shortest of six runs of each script on one development computer while other work ran on it.
- Tutorials 03, 04, 06, and 07 (measured on 2026-11-25): one run each, between three runs of Tutorial 02 on the same computer under heavy load.
  The reference is the shortest of those three runs.

| Script | Relative run time |
| --- | --- |
| `tutorial_01_system_mapping.py` | about 0.2 |
| `tutorial_02_box_solution_space.py` | 1 (reference) |
| `tutorial_03_surrogate_model.py` | about 1 |
| `tutorial_04_multi_fidelity.py` | about 4; `--fast-first-run` about 0.5 |
| `tutorial_05_compensation.py` | about 0.8 |
| `tutorial_06_point_optimization.py` | about 0.4 |
| `tutorial_07_batch_analysis.py` | about 7 |
| `tutorial_08_requirement_spaces.py` | about 0.2 |
| `tutorial_09_component_solution_space.py` | about 1.3 |
| `starting_recipes.py` | about 1.2 |

## Modify and extend a lesson

- Read each `run()` docstring, its help text, for its problem, assumptions, and returned result.
- Change the `numpy.random.Generator` seed or option values, then run the lesson again to inspect their effects.
- Continue with [mathematical examples](../simple_examples/README.md) for methods, or [physical applications](../application_examples/README.md) for trusses, crashes, and drones.
