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
The scripts of tutorials 02, 03, 04, 05, 07, 08, and 09 also display the progress records of their library calls:
one per search iteration or active-learning round.
The lessons share the reference comparison table and the record builders of `_lesson_records.py`, a private helper module that is not a lesson.

What a lesson does when it runs:

- It records the run in a new folder, `RESULTS/<workflow>/<timestamp>`, below the current folder.
  It prints the path of this run folder first.
- It prints its result. Where an exact answer exists, it prints that answer beside the computed result.
- Solution space lessons also print an independent sampled purity.
  This is the fraction of new random designs in the result that meet the requirements.
- The run folder holds `Console Output.txt`, a copy of the console output.
  It also holds the figures of the lesson as Portable Network Graphics (PNG) files.
  Tutorials 02 to 10 also write `Results.json`, the settings and the numerical results of the run in one strict JSON file
  (see [Run results files](../../packages/designoptpy-core/README.md#run-results-files) in the core guide).
  Tutorial 07 also keeps a copy of its case table, which is input data.
  It never holds copies of source files.
- Tutorials 02 to 10 print their elapsed time as their last line.
- Tutorials 02, 03, 04, 05, 06, 07, 08, and 09 and the region recipe then show their figures in windows.
  The run ends when you close the windows.
  Tutorials 01 and 10 have no figures.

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
- Tutorials 04, 05, 08, 09, and 10 define `FAST_FIRST_RUN` with smaller settings; `run(**FAST_FIRST_RUN)` runs them.
  Smaller settings reduce work and can change solution quality.

Script options:

- `--no-save` writes no run folder.
- `--no-show` opens no window. Only the scripts with figures accept it: tutorials 02, 03, 04, 05, 06, 07, 08, and 09, and `starting_recipes.py`.
  The figures are still saved in the run folder.
- `--fast-first-run` runs the smaller settings of the module constant `FAST_FIRST_RUN`. Only tutorials 04, 05, 08, 09, and 10 accept it.
  Tutorial 04 needs it because its default training uses one million candidates per acquisition.
  From Python, call `run(**FAST_FIRST_RUN)`.
- On a computer without a display, use `--no-show`, or `show_figures=False` from Python.

## Learning sequence

Tutorial 01 introduces the mapping and evaluation pattern used by later lessons.
Tutorials 03–05 extend evaluation with surrogate models and active learning, multi-fidelity searches, and compensation.
Tutorials 06–10 cover point optimization with a selectable solver, batch studies of SSO options, requirement rules, component decomposition, and independent replicates.
Follow the prerequisites listed below, then choose lessons for the behavior you need.

### Tutorial 01: System mapping

**File:** [tutorial_01_system_mapping.py](tutorial_01_system_mapping.py)

Write a vectorized system function and wrap it with `CallableMapping`.
The example returns one distance per design in a single mapping call.
It then shows how an evaluator turns measures into deficits and labels.

Design arrays have shape `(n_samples, n_dimensions)`.
Each row contains one design, and each column contains one variable.
Vectorized evaluation processes the rows together through array operations.
NumPy expands the shared target across all design rows during subtraction. This is broadcasting.
The returned response axis has length one, called a singleton dimension.
`CallableMapping` wraps a system function in the mapping interface of the library.

The lesson then turns measures into deficits, labels, and scores.
A requirement gives each measure `y` an admissible interval `[L, U]`.
The deficit is the signed, normalized violation of the more restrictive limit: `d(y) = max((L - y)/s, (y - U)/s)` with a positive scale `s` and unit weights.
Each term is the signed violation of one limit, and the maximum selects the more restrictive one.
The deficit is negative inside the interval, zero on a limit, and positive outside.
An absent lower limit is `-inf` and an absent upper limit is `+inf`, so its term never selects.
The scale normalizes units; it does not move the limits.

Worked example for `2 <= y <= 5` with `s = 3`, computed with `measure_to_deficit`:

| `y` | `(L - y)/s` | `(y - U)/s` | Deficit | Requirement |
| --- | --- | --- | --- | --- |
| 1 | +1/3 | -4/3 | +1/3 | violated |
| 3 | -1/3 | -2/3 | -1/3 | met |
| 6 | -4/3 | +1/3 | +1/3 | violated |

- `deficit_to_label_score` gives the labels `[False, True, False]`: a design is good only when every deficit is at most zero.
- It also gives the ranking scores `[1/3, -1/3, 1/3]`. A score ranks designs; its magnitude is not a probability that a design is good.
- SSO uses the labels to search regions of good designs.
- Last, `MappingEvaluator` evaluates the distance from the origin with the upper limit 5.
  Without a given scale it takes the limit magnitude 5, so the deficit is `(r - 5)/5`:
  0 for `[3, 4, 0]` (on the limit, good) and 0.2 for `[6, 0, 0]` (bad).

`run()` returns a `SystemMappingLesson` record with the distances, the worked deficits, labels, and scores, and the evaluator deficits and labels.

**Prerequisites:** None.

### Tutorial 02: Box solution space optimization

**File:** [tutorial_02_box_solution_space.py](tutorial_02_box_solution_space.py)

Configure `MappingEvaluator` and `BoxSsoOptions`, then call `optimize_box`.
Inspect the bounds and retained evidence in `BoxOptimizationResult`.
Part 1 searches for a box inside a circular region of good designs.
Part 2 searches for a box inside a ball of good designs in three variables.
`run()` returns a `BoxLesson` record with both search results (`disk` and `sphere`), the analytic cube, the two comparison rows, and the evaluated sphere projections.

SSO searches for a region of good designs.
Starting from a good seed design, the algorithm grows the box and trims it using sampled evaluator labels.
Box bounds provide interpretable variable ranges for design and manufacturing decisions.
Finite samples guide the search.
They cannot prove that every point in the returned box is good.

How growth and trimming work, in two variables: suppose the square `[-2, 2]^2` grows to `[-4, 4]^2` inside the disk of radius 5.
Its corner `(4, 4)` has the squared distance 32 > 25, so samples near the corners are bad.
Trimming moves box faces inward until the sampled bad designs are outside.
The rectangle `[-3, 3] x [-4, 4]` is one good trim: its corners lie on the circle, and its area is 48.
The exploration phase grows and trims; the consolidation phase samples again and only trims.

Checks that Part 1 (the disk) provides:

- The search starts at the origin inside `[-1.5, 1.5]^2`.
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

Part 2 (the sphere): a design `[x1, x2, x3]` is good when its distance from the origin is at most 5.
The search starts at `[3, 0, 0]` inside `[-6, 6]^3`, with 100 samples per iteration and 20 exploration and 20 consolidation iterations (`sphere_options()`).
The lesson prints the stopping reason, the iteration and evaluation counts, and the returned box.

- The analytic reference is the largest cube in the ball.
  A centered cube with half-width `a` has its farthest corner at the distance `sqrt(3) * a`, so `a = 5/sqrt(3)` (about 2.8868), and the volume is `(10/sqrt(3))^3` (about 192.4501).
- `sphere_box.png` shows the sphere (green, the limit of good designs), the returned box (blue), the largest cube (dashed), and the initial design in one 3-D view.
  `run(keep_figures=True)` keeps it open, so you can rotate it at a Python prompt.
- `sphere_projection.png` has three panels, one per coordinate pair (`x1, x2`), (`x1, x3`), and (`x2, x3`).
  Each panel varies its pair over the design space and draws the third coordinate inside the returned box.
  Good designs are green dots and bad designs are red crosses. A projection is a view; it does not change the box.
- A saved run also saves the convergence views of the sphere search in `sphere_metrics`, with the cube volume as the reference measure.
  These views are saved and closed at once and never shown, so the lesson keeps at most 13 figures open.

After both parts, the lesson prints one reference comparison table:

```text
Size and sampled purity of the result (10000 uniform validation samples per region)
  Region                           Volume  Reference    Ratio   Purity
  Disk box (2 variables)            2.057          2    1.029   0.9968
  Sphere box (3 variables)          215.3      192.5    1.119   0.9984
```

- The ratio divides the box volume by the reference volume.
  The problem has no physical feasibility requirement, so a ratio above 1 proves that the box holds bad designs, even with a sampled purity close to 1.
  A larger box is therefore not a better box.
- Sampled purity is the fraction of good designs among new uniform validation designs.
  Its standard error `sqrt(p(1 - p)/n)` is at most 0.005 for 10,000 designs. A purity of 1 does not prove that every design is good.
- The disk row uses the draws of `sampled_purity` (seed 29). The sphere row uses `estimate_solution_space_purity` with its own seed, 31, and `validation_samples` designs.
  When `validation_samples` is not 10,000, the lesson prints one table per part, because the header states one count.
- Both searches start from full copies of one start generator, so they do not depend on each other, and a supplied generator does not advance.
  The projection designs continue the sphere search generator after the search, so they never change the box.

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
Then search a box over the early decisions with `optimize_box` and compare it with a full-design box.
The example uses the sphere of Tutorial 02: a design `[x1, x2, x3]` is good when its distance from the origin is at most 5.

- The A-space contains the early decisions `[x1, x2]`. The B-space contains the late decision `x3`, which is chosen again for each A-space design.
- For each A-space design, a witness search, a bounded point optimization in the B-space, looks for an `x3` in `[-6, 6]` that makes the full design good.
  Such an `x3` is a witness. The A-space design is good when a witness exists.
- A failed finite search is inconclusive; it does not prove that compensation is impossible.

The lesson in five steps:

1. It evaluates the A-space designs `[0, 0]`, `[3, 3]`, and `[4.5, 4.5]` and prints the selected `x3`, the deficit, and whether a witness was found.
   `x3 = 0` minimizes the distance, so `x1^2 + x2^2 = 0, 18, 40.5` decides: a witness exists exactly when this is at most 25.
2. It searches a full-design box over `[x1, x2, x3]` from `[3, 0, 0]`.
3. It searches a compensation box over the A-space `[x1, x2]` from `[3, 0]`, with the same options and the same start generator.
4. It prints the reference comparison table of both boxes:
   - The A-space designs with a witness fill the disk `x1^2 + x2^2 <= 25`. The largest square in it has the half-width `5/sqrt(2)` (about 3.5355) and the area 50.
   - The full-design reference is the largest cube in the sphere, half-width `5/sqrt(3)` (about 2.8868), volume 192.4501.
   - The A-space box is validated with the exact witness: `[x1, x2]` has a witness exactly when `[x1, x2, 0]` is good.
5. `a_space_boxes.png` draws both boxes and both references in the `(x1, x2)` plane, the disk of A-space designs with a witness, and the initial design.
   Blue is the compensation box, purple the projected full-design box; dashed outlines are the analytic references.

Adaptive `x3` choices permit a wider A-space box than the projection of the full-design box: compare 3.5355 with 2.8868.
`run()` returns a `CompensationLesson` record with the evaluator, the demonstration evaluation, both searches, both references, and both comparison rows.

Witness search controls:

- `maximum_optimizations` caps the solver starts of each A-space design, `maximum_closest_evaluated` caps the earlier witnesses used as starts, and `witness_maximum_iterations` caps the SLSQP iterations of each witness search.
- Starts come from the closest earlier witnesses, then the B-space part of the initial design, then the B-space center; identical starts are removed.
  Every witness of this sphere is `x3 = 0`, so these limits do not change the boxes here.
  On other problems, smaller limits reduce work and can miss witnesses, which can shrink the compensation box.
- Most of the run goes to the witness searches. `run(**FAST_FIRST_RUN)` or `--fast-first-run` uses 5 iterations per phase instead of 20.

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
The [point-optimization lessons](../simple_examples/README.md#point-optimization-lessons) continue from there.
They compare the gradient, constrained, and population methods on problems with known minima,
and replay point and population searches in the progress views.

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
Then search a box under each rule with `BoxSsoOptions.requirement_space` and compare the boxes.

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

Part 2 searches a box under each rule for a problem with two requirement groups:

- A design is good when its distance from `[-1, -1, -1]` is at most 2 (the performance requirement).
- A design is physically feasible when its distance from `[1, 1, 1]` is at most 3 (the physical feasibility requirement).
- A valid design is good and physically feasible. The initial design `[0, 0, 0]` is valid: both distances are `sqrt(3)`.

The two groups have separate measures and limits, as a beam can meet its weight target and still exceed its stress limit.
The limits give a raw value its meaning: a Boolean channel uses the limits 1 and 1, and a signed constraint `g(x) <= 0` uses the limits `-inf` and 0.

- Every search uses 300 samples and 20 iterations per phase in `[-4, 4]^3`, with leanness only at the end (`end-only`).
- All rules start from the same generator state, so the differences between the boxes come from the rule. This is the common random numbers technique.
- No closed-form box exists, so the table has no reference and no ratio.
  It reports the sampled purity (the fraction of acceptable validation designs), and the lesson prints the useful fraction of each box.
- `requirement_space_boxes.png` shows one 3-D panel per rule: the ball of good designs (green), the ball of physically feasible designs (purple),
  the returned box (blue), and the initial design. The panel title gives the purity and the useful fraction.
- A saved run also saves the convergence views of each search in `metrics/<rule>`. They are saved and closed at once and never shown.
- `requirement_spaces=("Omega1", "Omega0")` compares two rules: Omega-1 accepts only valid designs, so its box stays inside both balls.
- The default run takes longer than most lessons. `run(**FAST_FIRST_RUN)` or `--fast-first-run` uses 100 samples and 5 iterations per phase.

`run()` returns a `RequirementSpaceLesson` record with the Part 1 labels, the evaluator, the search of each rule, and the validation row of each box.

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
When every combination is good, each team can choose any design of its own region without checking the others.
This representation supports modular design and separate team ownership while it checks the combined system.

The example uses the sphere of Tutorial 02: a design `[x1, x2, x3]` is good when its distance from the origin is at most 5.
The components are `[x1, x3]` (two variables) and `x2` (one variable), zero-based `((0, 2), (1,))`.
The distance couples all three variables: a longer interval for `x2` leaves a smaller region for `[x1, x3]`.

The two geometries:

- The first factory trims the two-variable component with planes and uses slack 0.5, half the allowed evidence-based displacement.
  An oblique planar cut can follow the round boundary of the ball.
- The second factory removes axis-aligned corners beyond an anchor in every coordinate.
  The `x2` component has one variable, so it trims interval ends; in one dimension both geometries do the same.

For pictures of the cut kinds in one to three dimensions, run [trimming_method_schematics.py](../research_studies/trimming_method_schematics.py);
for the effect of the trimming slack on a planar and a corner cut, run [trimming_slack.py](../research_studies/trimming_slack.py).

Checks that the lesson provides:

- The analytic reference is the best product of a disk in `[x1, x3]` and an interval in `x2` inside the ball.
  A disk of radius `r` times `[-h, h]` fits when `r^2 + h^2 = 25`. Maximizing `2 * pi * r^2 * h = 2 * pi * (25 - h^2) * h` gives `h = 5/sqrt(3)` (about 2.8868) and `r = 5 * sqrt(2/3)` (about 4.0825):
  disk area about 52.3599, interval length about 5.7735, volume about 302.2999.
- The lesson prints the component measures beside the disk area and the interval length, and the reference comparison table of the product.
  The product volume multiplies the component measures.
  The run estimates the measure of component `i` with the seed `measure_options.seed + i`, so the two estimates are independent, and their product has no bias from a shared random stream.
  The product volume is therefore a Monte Carlo estimate with sampling error. Unlike an exact box volume, it can exceed the reference although the product holds only good designs, so a ratio above 1 is no proof of bad designs here.
  `result.final_measure_estimates` holds each component estimate with its standard error and its Wilson score interval.
- The sampled purity draws each component uniformly inside its region, with its own generator, and evaluates the combined designs.
- `components.png` shows both regions with their definition samples (blue inside, grey crosses outside) and the analytic disk and interval end points (dashed).
  Inside and outside are not good and bad designs, so the figure uses no green or red.
- The convergence views of the search are in `metrics`, with the product volume as the reference measure.
- With `plot_evolution=True` (the default), `evolution/Component0/Iterations.png` shows up to six evenly spaced iterations of the first component: the region at the start, before trimming, and after trimming.
  The search then saves the regions and samples of every iteration (about 2 MB for the default run). Saving does not change the search.
- The default run takes longer than most lessons. `run(**FAST_FIRST_RUN)` or `--fast-first-run` uses 100 samples and 5 iterations per phase.
  The `run()` docstring shows a study configuration with `dataclasses.replace(lesson_options(), ...)`: a larger growth rate, padding samples, no leanness, full trimming passes, and advanced shapes.

`run()` returns a `ComponentLesson` record with the search result, the layout, the component measures, and the comparison row.

**Prerequisites:** Tutorial 02.

### Tutorial 10: Independent replicates

**File:** [tutorial_10_independent_replicates.py](tutorial_10_independent_replicates.py)

Repeat a paired SSO batch with `batch_sso_stochastic_analysis` over independent seeds.
Summarize the outcomes with `descriptive_statistics` and the paired differences with `paired_difference_statistics`.

One batch with one seed compares two configurations once, and the comparison can reflect the random draws of that seed.
Independent replicates, the same batch with the seeds `seed, seed + 1, ...`, show whether a difference exceeds the variation between seeds.
NumPy hashes each integer seed, so consecutive seeds give statistically independent streams, and each replicate can be repeated by its seed alone.

- The problem is the sphere of Tutorial 02. Both configurations use the growth rate 0.2 without adaptive growth, the consolidation purity 1, and no leanness.
  `larger` samples 200 designs per iteration; `smaller` samples 100 and names `larger` as its reference.
- Within one replicate, both configurations start from the same generator state: common random numbers.
- The outcome of a run is its last sampled volume before trimming. A run without an iteration has no outcome; it counts as missing, never as zero.
- The lesson prints one timed line per replicate, then a table with the mean, the sample standard deviation, the standard error, and the available count of each configuration:

```text
Last sampled volume before trimming over 10 replicates
  Case             Mean  Std. dev.  Std. err.  Available
  larger          229.2       10.3      3.257         10
  smaller         235.9      11.69      3.698         10
  Paired difference smaller - larger: mean 6.75, standard error 6.06, 10 complete pairs
```

- The standard error divides the sample standard deviation by the square root of the available count. Fewer than two available outcomes give `-`, not zero.
- The paired line summarizes `smaller - larger` per replicate. Its variance is `var(a) + var(b) - 2 cov(a, b)`, smaller than the sum of the variances only when common random numbers correlate the outcomes positively. A shared start state does not guarantee a positive covariance.
  A mean difference within about two standard errors is consistent with seed variation (a normal approximation, valid for many replicates). In the run above, 6.75 is about one standard error.
- The `larger` runs evaluate exactly their 8000 scheduled rows, which equals the evaluation cap `2 * 20 * 200`, so `evaluation-limit` appears among their stopping reasons.
  The cap refuses no batch, so it does not change the outcome.
- With the default arguments, replicate 1 (seed 4) repeats the comparison of the cases S001 and S002 of Tutorial 07.
  Both lessons run them from the seed 4 with the same sample counts, iteration limits, growth rate, consolidation purity, and leanness rule,
  so replicate 1 gives the same outcomes, 220.6 and 246. Only the evaluation cap differs, so `larger` can also stop with `evaluation-limit`.
- Limits: a completed run does not certify convergence; a supplied function with its own random numbers needs separate control; very small budgets can give identical outcomes.
- The lesson draws no figure. Its runs keep the warning threshold, so they print no per-iteration records.
  `run(**FAST_FIRST_RUN)` or `--fast-first-run` runs 3 replicates instead of 10.

`run()` returns a `ReplicateLesson` record with the cases, the seeds, the batch result of each replicate, the outcomes, and the statistics.

**Prerequisites:** Tutorial 07.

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
uv run python examples/tutorials/tutorial_10_independent_replicates.py --fast-first-run
```

1. Read Tutorial 01 for the shared design-to-output mapping pattern.
2. Read Tutorial 02 before tutorials 03, 04, 05, 06, 07, 09, and 10.
3. Select another lesson: surrogate models and active learning (03), multi-fidelity searches with a surrogate (04), compensation (05),
   point optimization (06), batch studies of SSO options (07), requirement rules (08), component regions (09), or independent replicates (10, after 07).

Each script run saves a new run folder below `RESULTS` in the current folder.
Pass `--no-save` to write no file, `--no-show` to open no figure window, and `--fast-first-run` for the smaller settings of tutorials 04, 05, 08, 09, and 10.

### Relative run times

Most lessons are short. Some take longer:

- Tutorial 04 trains its surrogate with one million candidates per acquisition. `--fast-first-run` runs its short settings
  in a fraction of the default time.
- Tutorials 05, 08, 09, and 10 also have a fast first run, `--fast-first-run`, with smaller settings.
- A saved run of tutorial 07 draws 61 figures, and they take most of its run. `case_figures=False` skips the 54 case figures.
  A run without a run folder draws no figure, so it is much shorter.

The table gives the time of one direct script run as a multiple of the default Tutorial 02 run.
The runs took place on 2026-11-27 and 2026-11-28, one at a time, on one development computer with no other heavy work.
Each script ran as `uv run --project designoptpy python <script>` from a separate current folder,
so each run saved its run folder there, with its figures and, where the lesson writes one, its results file.
Scripts that accept `--no-show` ran with it, so the times exclude the time that a window stays open.
Each run also used the Agg Matplotlib backend and the `offscreen` Qt platform as guards, so no window could appear.
Each default run took less than 60 s, so each default-run value is the shortest of five runs.
Each `--fast-first-run` value is the shortest of three runs. The shortest Tutorial 02 run took 9.204 s.
Each time includes the start of the interpreter and the imports, which are most of the work of the shortest lessons.
Another computer or another load changes the times, so read the values as rough ratios.

| Script | Default run | `--fast-first-run` |
| --- | --- | --- |
| `tutorial_01_system_mapping.py` | about 0.051 | none |
| `starting_recipes.py` | about 0.20 | none |
| `tutorial_06_point_optimization.py` | about 0.23 | none |
| `tutorial_03_surrogate_model.py` | about 0.51 | none |
| `tutorial_05_compensation.py` | about 0.57 | about 0.29 |
| `tutorial_02_box_solution_space.py` | 1 (reference) | none |
| `tutorial_10_independent_replicates.py` | about 1.5 | about 0.48 |
| `tutorial_04_multi_fidelity.py` | about 1.9 | about 0.31 |
| `tutorial_09_component_solution_space.py` | about 2.4 | about 1.0 |
| `tutorial_08_requirement_spaces.py` | about 2.8 | about 1.6 |
| `tutorial_07_batch_analysis.py` | about 3.1 | none |

Tutorial 02 draws the convergence views of two searches and three sphere figures, which take most of its run.
A saved run of Tutorial 08 also saves 40 convergence views, ten per rule; they take most of its fast first run. `--no-save` skips them.

## Modify and extend a lesson

- Read each `run()` docstring, its help text, for its problem, assumptions, and returned result.
- Change the `numpy.random.Generator` seed or option values, then run the lesson again to inspect their effects.
- Continue with [mathematical examples](../simple_examples/README.md) for methods, or [physical applications](../application_examples/README.md) for trusses, crashes, and drones.
