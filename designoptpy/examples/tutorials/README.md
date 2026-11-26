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
The scripts of tutorials 02, 05, 08, and 09 also display the progress records of the search, one per iteration.
The lessons share the reference comparison table and the record builders of `_lesson_records.py`, a private helper module that is not a lesson.

What a lesson does when it runs:

- It records the run in a new folder, `RESULTS/<workflow>/<timestamp>`, below the current folder.
  It prints the path of this run folder first.
- It prints its result. Where an exact answer exists, it prints that answer beside the computed result.
- Solution space lessons also print an independent sampled purity.
  This is the fraction of new random designs in the result that meet the requirements.
- The run folder holds `Console Output.txt`, a copy of the console output.
  It also holds the figures of the lesson as Portable Network Graphics (PNG) files.
  Tutorials 02, 05, 08, 09, and 10 also write `Results.json`, the settings and the numerical results of the run in one strict JSON file
  (see [Run results files](../../packages/designoptpy-core/README.md#run-results-files) in the core guide).
  It never holds copies of source files.
- Tutorials 02, 05, 08, 09, and 10 print their elapsed time as their last line.
- Tutorials 02, 03, 05, 06, 08, and 09 and the region recipe then show their figures in windows.
  The run ends when you close the windows.
  Tutorials 01, 04, 07, and 10 have no figures.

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
- Other lessons expose their relevant model settings, score threshold, solver options, or sample counts.
  The function docstrings define those settings.
  The defaults are the lesson configurations, and the problem constants stay fixed.
- Tutorials 05, 08, 09, and 10 run longer than the other lessons. Each defines `FAST_FIRST_RUN` with smaller settings;
  `run(**FAST_FIRST_RUN)` runs them. Smaller settings reduce work and can change solution quality.

Script options:

- `--no-save` writes no run folder.
- `--no-show` opens no window. Only the scripts with figures accept it: tutorials 02, 03, 05, 06, 08, and 09, and `starting_recipes.py`.
  The figures are still saved in the run folder.
- `--fast-first-run` runs the smaller settings of `FAST_FIRST_RUN`. Only tutorials 05, 08, 09, and 10 accept it.
- On a computer without a display, use `--no-show`, or `show_figures=False` from Python.

## Learning sequence

Tutorial 01 introduces the mapping and evaluation pattern used by later lessons.
Tutorials 03–05 extend evaluation with surrogate models, fidelity selection, and compensation.
Tutorials 06–10 cover point optimization, batch analysis, requirement rules, component decomposition, and independent replicates.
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

Fit `PolynomialSurrogate` and `GaussianProcessSurrogate` to the same observations.
Use their shared `fit` and `predict` methods, then compare their root-mean-square errors (RMSE).
The example validates predictions at interval midpoints excluded from training.

A surrogate approximates a system function from training data.
Polynomial and Gaussian-process models differ in smoothness, extrapolation behavior, and fitting cost.

Gaussian-process settings in the lesson:

- The default Gaussian process first selects its kernel and trend families by cross-validation.
  It then fits its continuous settings by maximum marginal likelihood.
- The lesson fixes one family pair instead: the squared-exponential kernel and the constant trend (`kernel_candidates=None`, `basis_candidates=None`).
- With only nine samples, the cross-validation folds cannot resolve the oscillation.
  The default then selects the quadratic trend and treats the oscillation as noise (RMSE about 0.073 instead of about 0.009).
- Remove the two arguments to see the default selection. `selected_kernel` and `selected_basis` report it.

Comparison of the models:

- The lesson computes `RMSE = sqrt(mean((prediction - truth) ** 2))` with the same formula for both models, which supports a direct comparison.
- The constant prediction of the training mean gives the reference RMSE that a useful surrogate must clearly beat.
- The figure shows both predictions, the training points, and the true response. A band of two standard deviations
  around the Gaussian-process prediction shows where the model is uncertain: it is narrow at the training points
  and widens between them. A lower panel shows each prediction minus the true response, with the band about zero,
  so the small differences between the curves become visible.

**Prerequisites:** Tutorial 01.

### Tutorial 04: Multi-fidelity evaluation

**File:** [tutorial_04_multi_fidelity.py](tutorial_04_multi_fidelity.py)

Combine approximate and exact evaluators with `MultiFidelityEvaluator`.
Use `score_threshold_decision` to select which approximate results receive exact correction.
The example corrects selected samples near a requirement boundary.

A low-fidelity model is a cheaper approximation. A high-fidelity model gives the more accurate response.
The decision callable, a function or object invoked like a function, determines which samples use the high-fidelity result.
A threshold policy can reduce expensive evaluations while it corrects selected labels near the boundary.
It leaves unselected approximate results unchanged, so its accuracy depends on the selection rule and the models.

**Prerequisites:** Tutorials 01–02.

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

Define `OptimizationProblem` and `Bounds`, then call `steepest_descent`.
Read the retained iterations in `OptimizationResult`.
The example minimizes squared distance to a known target.

Point optimization searches for one best design.
Steepest descent follows the negative gradient and uses a line search to select accepted steps.
Solvers use the same `OptimizationResult` interface across algorithm families.
The retained trace, the saved iteration records, also supports progress plots in `designoptpy.point.plotting`.

- The lesson shows two of these views and saves them in the run folder.
  `dashboard.png` shows the design and objective histories with the objective contour and surface.
  `line_search.png` shows the trial steps of the first line search.
- `run(keep_figures=True)` leaves both figures open after the call, so you can rotate the surface at a Python prompt.
- The lesson prints the analytic minimum `[1, -2]` and the gradient norm at the returned point.
- [inspect_optimization_decisions.py](../simple_examples/inspect_optimization_decisions.py) adds the population-stage and Bayesian views.
- The [point-optimization lessons](../simple_examples/README.md#point-optimization-lessons) continue from here.
  They compare the gradient, constrained, and population methods on problems with known minima,
  and replay point and population searches in the progress views.

**Prerequisites:** Tutorial 01.

### Tutorial 07: Batch analysis

**File:** [tutorial_07_batch_analysis.py](tutorial_07_batch_analysis.py)

Define `BatchCase` variants that inherit options and override selected values.
Call `run_batch` to collect their results.
The example compares means from 50 and 200 normal samples.

Each case starts its generator from the same seed.
The first 50 draws therefore match across these two cases.
This pairing reduces sampling differences that are unrelated to the sample count.
One paired comparison does not establish statistical significance.
The mean of `n` standard-normal draws has expected value 0 and standard error `1/sqrt(n)`.
This is the analytic reference that the lesson prints.
Batch analysis supports option-sensitivity studies and algorithm tuning.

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
- Limits: a completed run does not certify convergence; a supplied function with its own random numbers needs separate control; very small budgets can give identical outcomes.
- The lesson draws no figure. Its runs keep the warning threshold, so they print no per-iteration records.
  `run(**FAST_FIRST_RUN)` or `--fast-first-run` runs 3 replicates instead of 10.

`run()` returns a `ReplicateLesson` record with the cases, the seeds, the batch result of each replicate, the outcomes, and the statistics.

**Prerequisites:** Tutorial 07.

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
2. Read Tutorial 02 before tutorials 04, 05, 07, 09, and 10.
3. Select another lesson: surrogate predictions (03), expensive simulations (04), compensation (05), point optimization (06), option studies (07), requirement rules (08), component regions (09), or independent replicates (10, after 07).

Each script run saves a new run folder below `RESULTS` in the current folder.
Pass `--no-save` to write no file, `--no-show` to open no figure window, and `--fast-first-run` for the smaller settings of tutorials 05, 08, 09, and 10.

### Relative run times

Tutorials 01, 03, 04, 06, and 07 and the starting recipes are short.
Tutorials 05, 08, 09, and 10 run longer and have a fast first run, `--fast-first-run`, with smaller settings.
The table gives the time of one direct script run, `uv run python examples/tutorials/<file>`, as a multiple of the default Tutorial 02 run.
Each run saved its run folder, figures, and results file. Scripts with figures ran with `--no-show`, so the times exclude the time a window stays open.
The values are the shortest of three runs of each script on one development computer while other work ran on it.
Each time includes the start of the interpreter and the imports, which are most of the work of the shortest lessons.
Another computer or another load changes the times, so read the values as rough ratios.

| Script | Default run | `--fast-first-run` |
| --- | --- | --- |
| `tutorial_01_system_mapping.py` | about 0.05 | none |
| `tutorial_02_box_solution_space.py` | 1 (reference) | none |
| `tutorial_03_surrogate_model.py` | about 0.2 | none |
| `tutorial_04_multi_fidelity.py` | about 0.05 | none |
| `tutorial_05_compensation.py` | about 0.6 | about 0.25 |
| `tutorial_06_point_optimization.py` | about 0.25 | none |
| `tutorial_07_batch_analysis.py` | about 0.05 | none |
| `tutorial_08_requirement_spaces.py` | about 2.9 | about 2 |
| `tutorial_09_component_solution_space.py` | about 5.2 | about 1.5 |
| `tutorial_10_independent_replicates.py` | about 1.3 | about 0.45 |
| `starting_recipes.py` | about 0.2 | none |

Tutorial 02 draws the convergence views of two searches and three sphere figures, which take most of its run.
A saved run of Tutorial 08 also saves 40 convergence views, ten per rule; they take most of its fast first run. `--no-save` skips them.

## Modify and extend a lesson

- Read each `run()` docstring, its help text, for its problem, assumptions, and returned result.
- Change the `numpy.random.Generator` seed or option values, then run the lesson again to inspect their effects.
- Continue with [mathematical examples](../simple_examples/README.md) for methods, or [physical applications](../application_examples/README.md) for trusses, crashes, and drones.
