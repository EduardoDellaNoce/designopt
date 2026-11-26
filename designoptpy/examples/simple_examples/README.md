# Simple examples: learn with mathematical problems

[All examples](../README.md) · [Tutorials](../tutorials/README.md) ·
[Physical applications](../application_examples/README.md)

These examples use mathematical coordinates, functions, synthetic data, or packaged example data.
They explain methods without requiring a physical-system model.
Synthetic data are generated observations.
Analytical functions provide formula-based reference results.
The benchmark studies use more advanced methods than the small examples.

## Small examples

| Example | Question it answers | What running it produces |
| --- | --- | --- |
| [solution_space_sphere.py](solution_space_sphere.py) | How can we find ranges of variables whose combinations lie inside a sphere? | Box bounds and an independent validation purity with its 95 percent Wilson interval, from `estimate_solution_space_purity`. Start here after tutorials 01–02. |
| [point_optimization.py](point_optimization.py) | How do we find a minimum of an analytical function, with or without constraints? | A Rosenbrock solution, pattern-search and sequential least squares programming (SLSQP) phase results, and a mixed-integer genetic-algorithm result. See tutorial 06 first. |
| [steepest_descent.py](steepest_descent.py) | How does steepest descent with a line search reach the minimum of a paraboloid, and how do its progress views show the search? | The status, the returned point beside the analytic minimum `[1, -2]`, the gradient norm, and two figures: the design and objective histories with the objective contour and surface, and the trial steps of the first line search. Read tutorial 01 first. |
| [inspect_optimization_decisions.py](inspect_optimization_decisions.py) | Inspect decisions in trust-region, curvature, simplex, population, Bayesian, multiplier, and least-squares methods. | Known solutions and selected decisions from nine method histories, plus eight figures: the differential-evolution stage view and the Bayesian frames. Read tutorial 06 and `steepest_descent.py` first. Limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) stores curvature pairs; covariance matrix adaptation evolution strategy (CMA-ES) adapts a population's sampling distribution. |
| [geometric_models.py](geometric_models.py) | How do ellipse scores and distances turn coordinates into requirement measures? | Scores for two overlapping ellipses and distances to the origin. Distance bounds can define spheres or hollow spheres; the hollow-sphere studies use these distances. The values of `dimension_scaled_sphere`, a sphere of radius `sqrt(n) / 2` whose largest box is the unit-width cube `[-0.5, 0.5]^n` in every dimension `n`: an analytical reference for box searches. |
| [two_ellipses_box_requirement_space.py](two_ellipses_box_requirement_space.py) | What does each requirement-space rule (Omega0 to Omega3) accept and count as useful in a box search between a performance ellipse and a physical feasibility ellipse? | The rule in words, the box requirement space, its area, and the termination reason; a figure of both ellipses with the box and the initial design, and the metric views of the search. The default rule Omega2 accepts every good design, so the box can hold physically infeasible designs; `run(requirement_space="Omega1")` compares another rule with the same seed. The box comes from finite samples and certifies nothing. Read tutorials 02 and 08 first. |
| [two_ellipses_component_requirement_space.py](two_ellipses_component_requirement_space.py) | How does a two-variable planar-trimming component follow the accepted region between the two ellipses more closely than a box? | The components, the box of the component sampling boxes, each component measure, the product measure, and the termination reason; a figure of both ellipses with the sampling box and each two-variable region, and the metric views. The default groups `((0,), (1,))` give a box; `run(component_indices=((0, 1),))` gives one convex polygon, which can have the larger area. The default rule Omega1 accepts only valid designs, so the two ellipse lessons do not compare the methods alone. Read tutorial 09 first. |
| [product_family_design.py](product_family_design.py) | When can several products share a component value? | Heuristic and optimal sharing assignments, a common design, and cost for three abstract good intervals. Shared interval intersections determine compatible values. The cost combines variant count and squared design magnitude. The six lessons below check further product-family steps against exact references. The research study [product_family_ellipses.py](../research_studies/product_family_ellipses.py) compares the clique heuristic, exhaustive enumeration, and a genetic algorithm on four products with two-variable ellipse solution spaces. |
| [product_family_clique_policies.py](product_family_clique_policies.py) | How many common-design searches does each clique policy need, and does it reach the smallest group count? | One record per family and policy for five constructed families whose regions accept only a few known points: group count, exact minimum, stored subset answers, searches, cache hits, search misses, and time. A summary line per family and the file `clique-policy-evidence.csv`. |
| [product_family_component_sharing.py](product_family_component_sharing.py) | Which products with circular solution spaces can share one component design, and what does sharing cost? | Common and all-inclusive bounds with what each proves, the checked commonality patterns, each assignment with its verified cost and verification evidence, the best assignment, and a figure of the circles and the shared designs. |
| [product_family_shared_intervals.py](product_family_shared_intervals.py) | Which complete grouping of six intervals needs the fewest variants, and which subsets can share a value at all? | The greedy grouping (minimal in one dimension), the feasible patterns of each size, and a figure that overlays the first feasible patterns on the product intervals. |
| [product_family_box_optimization.py](product_family_box_optimization.py) | How do box solution spaces of two components give shared designs and costs? | The feasible patterns and assignments of each component, every verified cost beside its analytic minimum, the greedy grouping, and a figure of the component-1 boxes and designs. |
| [product_family_restricted_assignments.py](product_family_restricted_assignments.py) | Does the pruned assignment search return exactly the assignments of an exhaustive filter? | One line per random trial with the allowed patterns, the assignments, the search states, and the Bell number of partitions, and a two-component enumeration. |
| [product_family_commonality_frontier.py](product_family_commonality_frontier.py) | How does the level-wise commonality validation grow patterns and skip supersets of a failed pattern? | Seven checked cases of the cardinality expansion and the frontier tables of two interval families, solved with a midpoint rule. |
| [surrogate_mapping_equivalence.py](surrogate_mapping_equivalence.py) | Does a fitted surrogate used as a mapping return exactly the model's own predictions? | A zero difference between mapping response and direct prediction, the fitted coefficients beside the analytic ones, the residuals, and a parity figure of each output. |
| [surrogate_regression.py](surrogate_regression.py) | How do a polynomial and a Gaussian process fit the same oscillating one-variable response? | Validation root-mean-square errors (RMSE) of both models at withheld midpoints, a constant-prediction reference, the fitted Gaussian-process settings, and one figure with both predictions and their errors. Read tutorial 01 first. |
| [data_to_model_to_solution_space.py](data_to_model_to_solution_space.py) | Can we learn a model from workbook data and use it to find acceptable designs? | Reads the packaged data and X-Ray workbooks, fits and cross-validates an affine model, and writes a model record and a problem record. Then it grows a box from an optimized seed and checks the box against the reference relation of the data, or (`use_xray=True`) opens the X-Ray window on the fitted model. Saves and shows the data, cross-validation, model-section, and projection figures. See [Data to model to solution space](#data-to-model-to-solution-space). Read tutorials 02–03 first. |

From `designoptpy`, after [environment setup](../../README.md#installation-and-availability):

```shell
uv run python examples/simple_examples/solution_space_sphere.py
uv run python examples/simple_examples/two_ellipses_box_requirement_space.py
uv run python examples/simple_examples/two_ellipses_component_requirement_space.py
uv run python examples/simple_examples/product_family_design.py
uv run python examples/simple_examples/product_family_clique_policies.py
uv run python examples/simple_examples/surrogate_mapping_equivalence.py
```

These scripts need no external datasets.
Two lessons read bundled input files: [surrogate_workbook_layouts.py](surrogate_workbook_layouts.py) reads the two small workbooks in [data/model_data_workbooks](data/model_data_workbooks/README.md),
and [data_to_model_to_solution_space.py](data_to_model_to_solution_space.py) reads the two workbooks packaged in [data/noisy_linear_data](data/noisy_linear_data/README.md).

The product-family lessons and the mapping lesson construct their data, so each result has an exact reference or an invariant.
Each lesson checks its results and raises `RuntimeError` with the name of the check when one fails.
A default run never fails a check.
Printed product numbers are one-based; arrays, pattern masks, and group labels are zero-based, as the library returns them.

- The clique comparison counts deterministic searches on constructed site families.
  The counts explain policy differences; they do not calibrate the automatic thresholds or predict engineering workloads.
- The component-sharing and box lessons optimize with local sequential least squares programming (SLSQP).
  The box lesson compares each cost with its analytic minimum; the component-sharing lesson checks that each design lies in its circles.
  Neither proves a global optimum in general.
- `product_family_restricted_assignments.run(rng=...)` draws random allowed sets. Small random cases do not prove correctness for every family.

The validation fraction of the sphere example estimates the fraction of good designs in the box from sampled points.
Finite samples cannot prove that every point in the box meets the requirement.

`point_optimization.run_constrained_workflows()` returns a `SequentialOptimizationResult` and a mixed-integer population result.
Its defaults are the default settings of each solver, so every phase runs until its own stopping rules end it.
The sequential result keeps `search_result` and `refinement_result` separately.
`returned_phase` names the phase whose design the workflow returns.
Inspect each phase's status and actual evaluation counts before using the final point.
Inequality residuals use `c(x) <= 0`; check those residuals and the bounds independently.
The [bounded starting recipes](../tutorials/README.md#choose-a-bounded-workflow) add an analytic acceptance check and a deliberately budget-limited outcome.

## Numerical tool demos

Each tool demo teaches one numerical tool of `designoptpy-core` or `designoptpy-point` with fixed inputs.
It prints its results with a known reference value where one exists, and it states the theory in its module docstring.
A default run is short. `sampling_methods.py` takes longest, because of its three hit-and-run chains;
the [run-time table](../README.md#relative-run-times) compares the lessons.

| Example | Question it answers | What running it produces |
| --- | --- | --- |
| [convex_hull_membership.py](convex_hull_membership.py) | How do the facet-normal and the linear-programming tests decide whether a point lies in a convex hull? | The area 2 of a rectangle hull, the labels and scores of four queries from both methods (they agree), the rank error of a segment hull, and the linear-programming labels of two segment queries. Figure `convex_hull_membership.png`. |
| [ellipse_classification.py](ellipse_classification.py) | How does the normalized squared radius classify samples against a rotated ellipse and a rotated ellipsoid? | Inside counts and sampled inside fractions (0.472 and 0.258 with the default seed) beside the exact area and volume ratios 0.4712389 and 0.2617994. Figures `ellipse_2d.png` and `ellipsoid_3d.png`. |
| [bounding_box_samples.py](bounding_box_samples.py) | How do strict and relaxed bounding boxes, boundary samples, and shape-definition samples describe labeled samples? | The bounds of both boxes, the count of excluded samples inside the strict box, and the counts of boundary and shape-definition samples. Figure `bounding_boxes.png`. |
| [sampling_methods.py](sampling_methods.py) | How do random, Latin-hypercube, hit-and-run, and full factorial samples cover a box, a region outside a circle, and a narrow corner? | The row count and the smallest distance between two rows of each method and region. Figures `sampling_box.png`, `sampling_outside_circle.png`, and `sampling_corner.png`. |
| [runge_kutta_oscillator.py](runge_kutta_oscillator.py) | How accurate are explicit Runge-Kutta methods on a mass-spring oscillator with an analytic solution? | The largest position errors (about 4.3e-08 for `4thOrder` and 1.5e-02 for `ForwardEuler`), the final states, and the energy ratios, with the analytic energy growth of Forward Euler. Figure `oscillator_position.png`. |
| [signal_filtering.py](signal_filtering.py) | How do Spencer smoothing, a low-pass filter, and a derivative filter treat a noisy signal? | Root-mean-square errors of the smoothed and filtered signals and derivatives, a chunked filter run equal to the complete run, and the outcomes of both time-constant policies. Figures `signal_smoothing.png` and `signal_derivative.png`. |
| [coefficient_extraction.py](coefficient_extraction.py) | How do probe designs recover the coefficients of affine and quadratic callbacks? | The exact coefficients of two known four-variable polynomials, the probe row counts, and the symbolic Hessian `H = 2 Q` of the quadratic program form. It writes `coefficients.json` and draws no figure. |
| [color_gallery.py](color_gallery.py) | Which palettes and colormaps does DesignOptPy offer, and when is each one used? | 21 palettes and 54 colormaps with their color counts and the usage rules of the figure style. Figures `palettes.png` and `colormaps.png`. |
| [performance_score_contour.py](performance_score_contour.py) | How do two measures become deficits, good/bad labels, and ranking scores? | The grid summary (49 good rows of 441), the score range, and two worked examples. Figure `score_contour.png` with the signed score contours. |

## Inside the solution space searches

These lessons call the building blocks of solution space optimization (SSO) one at a time, outside a complete search.
Each one uses a small problem with a known answer, prints its numbers, and draws figures.
Read tutorials 02 and 09 first.

| Example | Question it answers | What running it produces |
| --- | --- | --- |
| [trimming_proposals.py](trimming_proposals.py) | Where does a trimming proposal place a planar cut or a corner cut around one rejected sample? | Every planar and corner proposal for one fixed target in two and three coordinates: its anchor, its normal or corner direction, and the rows that it removes. One figure for each kind, with one panel for each proposal and its cut geometry. |
| [growth_and_measure_alternatives.py](growth_and_measure_alternatives.py) | How do the growth-rate models and the box measure change a box search? | Four box SSO runs on an ellipse from one random stream: the returned boxes, an exact check of each box against the ellipse, the exploration growth rates, and the analytic largest inscribed boxes. One figure of the growth rates and the boxes. |
| [candidate_region_growth_and_update.py](candidate_region_growth_and_update.py) | How do planar trimming and the convex hull fit, grow, and update a candidate region? | Fitted, grown, and updated regions of annulus samples for both representations, and two corner-removal components trimmed before and after growth. Counts of the samples inside each region, region measures, and three stage figures. |
| [product_sampling_comparison.py](product_sampling_comparison.py) | Why does component SSO sample each component separately? | The proposal and membership-test counts of `sample_individual_feasible` and `sample_all_feasible` beside their expected counts, for three analytic component regions. One figure of both samples. |

The lesson functions return frozen records without drawing, for example `fit_and_grow(candidate_method="convex-hull")`.
Each module docstring names the keywords to change and what to look for.

## Point-optimization lessons

These lessons compare point-optimization methods on problems whose minima are known from a short derivation.
Read [steepest_descent.py](steepest_descent.py) first: it runs one gradient method on a bowl.

| Lesson | Question it answers | What running it produces | Read first |
| --- | --- | --- | --- |
| [point_gradient_search.py](point_gradient_search.py) | How do steepest descent, conjugate gradient, quasi-Newton, and modified Newton differ in a narrow curved valley? | A checked table of four runs on the bounded Rosenbrock valley, the Hessian condition number at the minimum `[1, 1]`, and the search-path and objective-error figures. | `steepest_descent.py` |
| [point_constrained_search.py](point_constrained_search.py) | How do sequential linear programming (SLP), sequential quadratic programming (SQP), penalty, augmented-Lagrangian, and barrier searches approach a constrained minimum? | A checked table of five runs on the Rosenbrock valley with `x1 <= 0.5`, the final multiplier beside its analytical value 1, and the two figures. | `point_gradient_search.py` |
| [point_population_search.py](point_population_search.py) | How do the genetic algorithm, differential evolution, and particle swarm explore a function with four minima? | A checked table of three seeded runs on the Himmelblau function, the objective rows of each search, the order-2 stability test of the swarm, and the two figures. | `point_gradient_search.py` |
| [programming_solver_demos.py](programming_solver_demos.py) | How do the linear, quadratic, SLP, SQP, and moving-asymptotes solvers reach hand-derived solutions? | Ten checked runs (five problems and four experiments), the linear-program multipliers and dual bound, the recovered quadratic-program coefficients, and five result dashboards. | Tutorial 06 |
| [pareto_search_demo.py](pareto_search_demo.py) | How close does a Pareto archive come to a known constrained front? | The archive status, its distance from the front `sqrt(f1) + sqrt(f2) = 1`, its hypervolume against the exact `1251/1536`, two hypervolume-target experiments, the archive view, and a front-check figure. | `point_population_search.py` |
| [point_progress_views.py](point_progress_views.py) | How do the progress views replay a gradient search, its line search, and a constrained search? | Four views: gradient progress, line-search progress, constraint progress, and scalarized objectives. | `point_gradient_search.py` |
| [population_progress_views.py](population_progress_views.py) | How does each population method build its next population? | Six views: the stages of the three population methods, the generic population view, and the objective progress in two and three variables. | `point_population_search.py` |
| [bayesian_feasibility_search.py](bayesian_feasibility_search.py) | How does Bayesian optimization find a feasible minimum when it models the probability of feasibility instead of querying the constraint? | The status, the evaluation counts, the model fits and acquisition rows, the best feasible observation beside the analytic optimum `0.04` at `x = 0.3` or `x = 0.7`, one line per iteration with its score kind (`feasibility` first, then `feasibility_weighted`), the observation figure, and `Results.json`. `--trial-batch-size N` sets the acquisition starts per iteration. | `point_constrained_search.py` |

[point_lessons.py](point_lessons.py) is the shared check and figure module of the comparison lessons and the programming demos.
The lessons import it; it does not run on its own.

- `summarize_point_result` evaluates the original objective and constraints once more at a returned design, outside the solver counts.
  It reports the largest constraint or bound excess, a feasibility verdict at one shared tolerance, the distance to the nearest analytical minimum, and the objective error.
- A nonfinite design or objective gives the termination reason `invalid_numerical_result`, with `None` for the unavailable values.
- `point_run_record` copies one checked run into the plain mapping that `Results.json` holds for each run.
- A useful completion needs a feasible design and the solver's own success verdict.
  A `max_iterations` status does not prove that a design is poor, and `converged` does not prove a global minimum.
- `plot_point_lesson` draws the search path of every run on the objective contours, with the constraint boundaries and the analytical minima,
  and the objective error `|f - f*|` of the best design on a logarithmic axis, which cannot show an exact zero.

"Feasible" in these lessons refers to the constraints and bounds of the optimization problem only.
The programming and Pareto demos run their experiments inside `run()`, so every run prints the comparison.
The module docstrings of the comparison lessons list experiments to try, for example `point_population_search.run(seed=7)`.
The progress views show a slider when they are shown or kept; a saved view shows the last frame.

## Surrogate model lessons

A surrogate model is a fast approximation of an expensive response, learned from evaluated designs.
Each of these seven lessons teaches one step of that work on a small problem with a known reference.
Each lesson prints its reference next to its result, so you can check the method.
Read tutorial 03 first.

| Example | Question it answers | What running it produces |
| --- | --- | --- |
| [surrogate_workbook_layouts.py](surrogate_workbook_layouts.py) | How do I read designs and measures from a one-sheet or a two-sheet workbook, and find the rows with missing values? | The names, matrices, and row diagnostics of three reads of the two bundled workbooks. Reference: the five known observations; both layouts give identical matrices, and a wrong header choice makes the header an invalid data row 0. Limit: the reader cannot detect a header row; the caller states the choice. |
| [surrogate_linear_model.py](surrogate_linear_model.py) | What do the coefficients of a least-squares linear model mean when the design variables move together? | The coefficient table, the residuals and their root-mean-square error (RMSE), and two well-determined coefficient combinations. Reference: the slope sum of each response is near 10, and the shifted intercepts are near 100 and 300. Limit: the individual coefficients of nearly collinear designs depend on the noise. |
| [surrogate_formula_versus_network.py](surrogate_formula_versus_network.py) | When does a fixed regression formula fail, and can a neural network do better? | The test RMSE of a quadratic formula without cross term and of a cascade-forward network. Reference: no formula without interaction reaches an RMSE below `1/12`, about 0.083, on the unit square. Limit: test errors on the unit square say nothing about accuracy outside it, and the network result depends on its random initial weights. |
| [surrogate_weighted_cross_validation.py](surrogate_weighted_cross_validation.py) | Do observation weights help when the noise size changes along the data? | The weighted held-out RMSE of an ordinary and a weighted line fit on identical folds, and a study over 100 new data sets. Reference: the Gauss-Markov theorem; inverse-variance weights give the smaller mean coefficient error. Limit: one data set is noisy and can favor either fit. |
| [surrogate_cross_validation_plots.py](surrogate_cross_validation_plots.py) | How do I inspect data, held-out predictions, and a fitted model in figures? | A fold table, the out-of-fold metrics, the fitted and true coefficients, and three figures: a scatter matrix, the held-out predictions of each fold, and model sections. Reference: the true affine coefficients; every slope lies within 1 of its true value. Limit: a section shows the model only through the training means, and the intercept is poorly determined. |
| [surrogate_line_search_samplers.py](surrogate_line_search_samplers.py) | How do line-search samplers propose new designs on and inside a predicted requirement region? | One design on the predicted boundary, one inside the predicted region, and a top-down active-learning run with the limit line-search sampler. Reference: the quadratic surrogate is exact, so the predicted boundary is the pair of curves `x2 = 0.2 - x1^2` and `x2 = 0.8 - x1^2`. Limit: in general the samplers follow the surrogate boundary, not the true one. |
| [surrogate_svm_classifier_views.py](surrogate_svm_classifier_views.py) | How does a support vector machine (SVM) classifier separate a circle or a sphere from its surroundings? | The class counts, support-vector counts, and training accuracy of a 2-D and a 3-D classifier, and two figures of their training data and decision boundaries. Reference: the true boundaries, a circle of radius 0.707 and a sphere of radius 0.775. Limit: training accuracy does not validate predictions for new designs. |

From `designoptpy`:

```shell
uv run python examples/simple_examples/surrogate_workbook_layouts.py
uv run python examples/simple_examples/surrogate_cross_validation_plots.py
```

Each lesson runs in a few seconds and has no `FAST_FIRST_RUN`.
Its `run()` function returns a result record with the fitted models and data, for inspection at a Python prompt:

```python
from examples.simple_examples.surrogate_linear_model import run

result = run(results_folder=None)
print(result.model.coefficients, result.slope_sums)
```

The lessons with random data take an `rng` keyword with a fixed default seed, so a repeated run prints the same values.
Another seed gives other values; the references do not depend on the seed.

## Data to model to solution space

`data_to_model_to_solution_space.run()` learns a model from workbook data and uses it as the system of a solution space study.

- Data: `data_file` (default: the packaged `NoisyLinearData.xlsx`, 100 rows of `x1, x2, x3 -> y1, y2`) with the measures in the
  zero-based `quantity_columns=(3, 4)`. Problem: `xray_file` (default: the packaged `XRayInputNoisyLinearData.xlsx`), which must declare
  the data columns in data order. Both accept `.xlsx` and `.ods` workbooks, and both are copied into the run folder.
- The fit uses only the complete rows, the rows that are finite in every column (`WorkbookModelData.complete_rows`).
  An affine model (`include_intercept=True`) is cross-validated with `cross_validation_folds=5` random folds and refitted on all complete rows.
  The run prints the held-out R-squared and root-mean-square error (RMSE) of each measure.
- The fitted model becomes the system through a `SurrogateMapping`.
  The run writes `model_record.json` and `problem_record.json` (below) and checks that the model record reproduces the model predictions.
- Box branch (default): `optimize_performance_score` searches a seed from the design-space midpoint
  (`seed_max_evaluations` caps its model rows), and box Solution Space Optimization (SSO) grows a box from the seed
  with `iterations_per_phase=20` iterations of `samples_per_iteration=100` designs in each phase.
  For the packaged data, `validation_samples=5000` new uniform designs check the box against the reference relation
  `y1 = 100 + x1 + 2 x2 + 3 x3`, `y2 = 200 + 4 x1 + 5 x2 + 6 x3`, which the data follow within noise of at most 5 and 10.
  For other data, the check is skipped: no system is known, and a check against an unrelated relation would be a false signal.
- X-Ray branch (`use_xray=True`): the X-Ray window opens on the fitted model with the projections, limits, and box of the X-Ray workbook.
  A saved run also writes an `XRay-<timestamp>` export folder.
- Figures: `data_scatter.png`, `cross_validation_predictions.png` (one panel per measure and fold; the library places at most
  three fold panels in a row, so with five folds each measure takes two rows), `model_sections.png`,
  and in the box branch `solution_box_projections.png` (the workbook pairs around the box, in the workbook violation colors).
- A saved run writes `Results.json` last and prints its path: the settings after defaults and the numerical outcomes
  (the row counts, the held-out R-squared and RMSE, the seed search, the box, and the reference check).
  It names `model_record.json`, `problem_record.json`, and the X-Ray export folder and does not repeat their contents.
- The default run (seed 4) prints the held-out R-squared `[0.9248, 0.9373]`, the seed `[10, 21.73, 38.03]`,
  the box `x1 in [11.14, 16.22]`, `x2 in [22.36, 24.58]`, `x3 in [34.3, 35.66]`, and the reference purity 0.9948.

The two records hold numbers and text only, so a later session can rebuild the model predictions without the model class.

- `model_record.json` (`"record": "linear-model"`, `"version": 1`) holds the intercept flag, the column names,
  the coefficients (intercept row first, then one row per design variable; one column per measure), the training arrays,
  and the retained and excluded data rows. `LinearModelRecord.from_json(...).predict(x)` gives `[1, x] @ coefficients`.
- `problem_record.json` (`"record": "xray-problem"`, `"version": 1`) holds the design variables, the quantities of interest,
  the parameters, the plot pairs, the design space, and the performance limits. `XRayProblemRecord.from_json` reads it back.
- A finite number is a JSON number. An infinite or NaN number is `{"state": "nonfinite", "value": "positive_infinity"}`
  (or `"negative_infinity"`, `"nan"`). The readers check every key and name the key of a malformed value.

```python
from examples.simple_examples.data_to_model_to_solution_space import run

result = run(results_folder=None, show_figures=False)  # No files or windows.
print(result.model_record.predict([[15.0, 25.0, 35.0]]))
capped = run(seed_max_evaluations=30, results_folder=None, show_figures=False)
```

The solution spaces describe the model, not the physical system, and the model can be inaccurate outside its data.

## Hollow-sphere studies

In these studies, a design is good when its distance from a center lies between an inner and an outer radius, both included.
The good designs fill a hollow sphere, also called a spherical shell. The problems have no physical feasibility requirement.
The distance comes from `distance_to_centers` of `geometric_models.py`.

| Example | Question it answers | What running it produces |
| --- | --- | --- |
| [hollow_sphere_component_solution_spaces.py](hollow_sphere_component_solution_spaces.py) | Can component solution spaces of the xy plane and the z axis follow a curved shell better than one box? | One line for the box and one for each component method (planar trimming and corner removal; the convex hull on request) with their measures. Four summary figures: the spheres, the xy component, the z component, and the solution spaces in 3D with the product surface of each method. The box-versus-component comparison views, and, with a run folder, the metric views of each search and `Results.json` with the box and the measures of each method. Read tutorials 02 and 09 first. |
| [hollow_sphere_projection.py](hollow_sphere_projection.py) | Where do good designs exist in each pair of variables around a fixed design box? | Per pair, the counts of good designs, of designs outside the outer radius, and of designs inside the inner radius. One figure with three selective projections that mark the two violations apart, and `Results.json` with the counts of each pair. Read tutorial 02 first. |
| [hollow_sphere_surrogate_comparison.py](hollow_sphere_surrogate_comparison.py) | With the same number of training designs, which training method gives the best surrogate of a shell? | For top-down active learning, a Latin hypercube, Bayesian uncertainty, and support vector machine (SVM) active learning: the error fraction with its standard error and the false positives and false negatives on one shared validation set. A training figure, an error figure, and a predicted-boundary figure per method, and `Results.json` with the training count, stop reason, and validation errors of each method. Read tutorial 03 first. |

- The component study searches every space from the same initial design with the same selected options, and gives every search its own copy of one start generator.
  The 3D view draws each product of an xy region and a z interval as a sample envelope (`designoptpy.sso.plotting.component_product_mesh`), not as a certified region.
  The convex-hull method is opt-in, because it is much slower: `run(component_methods=("planar-trimming", "convex-hull"))`.
- The projection study states the two radii as two requirements, so each bad design shows which sphere it crosses.
  A call with `results_folder=None`, `show_figures=False`, and `keep_figures=False` evaluates the same designs without a figure.
- The surrogate study trains every method with the top-down training count and validates every model on the same independent designs.
  Its validation generator is separate, so the number of validation designs never changes the training.
- The component and surrogate studies define `FAST_FIRST_RUN`, the small settings of a short first run.
  `--fast-first-run` runs them directly, and `run(**FAST_FIRST_RUN)` runs them from Python. Fewer samples or iterations can reduce solution quality.
  The projection study is short and has no fast first run.

## What a run saves and shows

Each script prints its results and saves them in a new `RESULTS/<workflow>/<timestamp>` folder below the current folder.
The folder holds `Console Output.txt`, a copy of the console output.
`point_optimization.py` runs two workflows, so it saves two folders.
`coefficient_extraction.py` also saves the recovered coefficients as `coefficients.json`.
`product_family_clique_policies.py` also saves its records in `clique-policy-evidence.csv`, one row per family and policy.
`programming_solver_demos.py`, `pareto_search_demo.py`, the three comparison lessons `point_gradient_search.py`,
`point_constrained_search.py`, and `point_population_search.py`, `benchmarking_solution_compensation_spaces.py`,
the two ellipse lessons `two_ellipses_box_requirement_space.py` and `two_ellipses_component_requirement_space.py`,
`data_to_model_to_solution_space.py`, and the three hollow-sphere studies `hollow_sphere_component_solution_spaces.py`,
`hollow_sphere_projection.py`, and `hollow_sphere_surrogate_comparison.py` also write `Results.json`,
their settings and numerical results in one strict JSON file
(see [Run results files](../../packages/designoptpy-core/README.md#run-results-files)).
`bayesian_feasibility_search.py` also writes `Results.json`: its settings, the counters, the best feasible observation, every observation with its residual and feasibility, and the score kind of each iteration.
`inspect_optimization_decisions.py`, `data_to_model_to_solution_space.py`, `steepest_descent.py`, `surrogate_regression.py`, `visualize_benchmark_functions.py`, `benchmarking_surrogate.py`,
`benchmarking_solution_compensation_spaces.py`,
`trimming_proposals.py`, `growth_and_measure_alternatives.py`, `candidate_region_growth_and_update.py`, `product_sampling_comparison.py`,
`product_family_component_sharing.py`, `product_family_shared_intervals.py`, `product_family_box_optimization.py`,
`surrogate_mapping_equivalence.py`, `surrogate_cross_validation_plots.py`, `surrogate_svm_classifier_views.py`,
the three hollow-sphere studies `hollow_sphere_component_solution_spaces.py`, `hollow_sphere_projection.py`, and `hollow_sphere_surrogate_comparison.py`,
the two ellipse lessons `two_ellipses_box_requirement_space.py` and `two_ellipses_component_requirement_space.py`,
the eight [point-optimization lessons](#point-optimization-lessons),
and every [numerical tool demo](#numerical-tool-demos) except `coefficient_extraction.py` also draw figures.
They save each figure as a Portable Network Graphics (PNG) file in the run folder.
The compensation study also saves each figure as a PDF file.
At the end, they show the figures and wait until you close the windows.
Examples that this section does not name draw no figure.
The hollow-sphere component study also saves the metric views of each search, its case figures, in `metrics/` and closes each one at once.
Without a run folder, `case_figures=True` shows them with the summary figures instead.

- `visualize_benchmark_functions.py` also saves `benchmark_summaries.json` and one `<key>_retained.npz` file per benchmark.
- `benchmarking_surrogate.py` also saves its record files: `<key>-run-<run>.json` and `<key>-run-<run>.npz` per benchmark and run, and `study.json`.
  It saves one snapshot figure per method and retained model and closes each one at once.
  It shows only its comparison and results figures.
- `--no-save` writes no file. Every script accepts it.
- `--no-show` opens no window. Only the scripts with figures accept it.

A call of an entry function from Python saves and shows the same output.
Its keywords select the same choices:

- `results_folder=None` writes no file. Another path becomes the parent of the run folder instead of `RESULTS`.
- `show_figures=False` opens no window.
- `keep_figures=True` keeps the figures open after the call.
  With `show_figures=True`, the windows open without waiting, so you can work with them at the prompt.
  With `show_figures=False`, nothing opens until you call `matplotlib.pyplot.show()`.

```python
from examples.simple_examples.inspect_optimization_decisions import run

results = run(results_folder=None, keep_figures=True)
```

The windows open only after the run folder closes, because the run folder copies the console output of the whole process while it is open.

## Benchmark studies and plots

| Example | Purpose | Output when run directly |
| --- | --- | --- |
| [visualize_benchmark_functions.py](visualize_benchmark_functions.py) | Inspect analytical test functions before comparing algorithms. | A statistics table of 28 benchmarks from bounded summaries (batched evaluation, at most 20,000 retained rows each), the saved summaries, and a view of each benchmark: a curve, a surface and a good and bad projection, or a 3-D view of three or more variables. `output_index` selects the displayed output. Import its plotting functions to create other views. |
| [benchmarking_solution_compensation_spaces.py](benchmarking_solution_compensation_spaces.py) | Compare three start-reuse policies (Old, ModeA, ModeB) of the compensation search. | Per benchmark: valid and failed-search counts with their model evaluations, witnessed false negatives, a figure, and `Results.json`. Read tutorial 05 first. |
| [benchmarking_surrogate.py](benchmarking_surrogate.py) | Compare four ways to choose training designs at an equal budget of new reference evaluations: random sampling and Bayesian, top-down, and support vector machine (SVM) active learning. | Holdout error rates and false-positive and false-negative rates of every retained model on 100,000 holdout designs, record files, and comparison, results, and snapshot figures. Read tutorial 03 first. `surrogate_regression.py` holds the Gaussian-process regression lesson of the former tutorial 03. |

The library registry `designoptpy.point.benchmarks.BENCHMARK_REGISTRY` defines objectives, bounds, output limits, and variable partitions.
The default call of each study runs the full study, so the two studies are the longest simple examples.
The [run-time table](../README.md#relative-run-times) compares them with the other examples.

- Each study module and `visualize_benchmark_functions.py` define `FAST_FIRST_RUN`, the reduced settings of a short first run.
  The compensation `FAST_FIRST_RUN` holds six benchmarks, 2 runs of 20 A-space designs, and a witness budget of 10,000 rows per A-space design.
  It is not a former default, because the former study had no witness search.
- `uv run python examples/simple_examples/benchmarking_surrogate.py --fast-first-run` runs them directly.
- From Python, `run_compensation_sweep(**FAST_FIRST_RUN)` runs the reduced compensation study.
  `run_surrogate_sweep(FAST_FIRST_RUN)` runs the reduced surrogate study: there, `FAST_FIRST_RUN` is an options record.
  Change other settings with `dataclasses.replace(FAST_FIRST_RUN, ...)`.
  `visualize_benchmark_functions.run(**FAST_FIRST_RUN)` runs the reduced visualization.
- `run_surrogate_sweep` prints its summary table at the end and saves the console output in a new `RESULTS/<study>/<timestamp>` folder.
  `run_compensation_sweep` prints the summary of each benchmark after its runs. Its run folder also holds one figure per benchmark,
  `<key>-ModelEvaluations.png` and `<key>-ModelEvaluations.pdf`, and `Results.json` with the settings and every finished run.
  The study replaces `Results.json` after each finished run, so a failed study keeps its finished runs.
  `results_folder=None` writes no file.
- Direct execution of the compensation study also reports current work through a progress callback.
  Without a callback, a compensation call prints only the run folder and the summary,
  one line for each skipped benchmark key, and a last `Elapsed time` line.
- The surrogate study prints a progress line for each benchmark, run, and method as the work occurs.

Select benchmarks and sample counts explicitly for a bounded study.
The surrogate study takes one options record:

```python
from examples.simple_examples.benchmarking_surrogate import (
    SurrogateStudyOptions,
    run_surrogate_sweep,
)

result = run_surrogate_sweep(
    SurrogateStudyOptions(
        benchmark_keys=("Booth",),
        additional_sample_budget=8,
        number_holdout_samples=2_000,
        fast_model_fitting=True,
    ),
    results_folder=None,
)
```

It prints these progress lines while the work occurs:

- `Benchmark <key>, run <r>/<n>:` starts one benchmark run.
- `<n0> initial observations; holdout of <N> designs: <good> good, <bad> bad.` reports the shared data.
- `Training <method> with at most <budget> new observations...` starts a method.
- One line per method then reports its observed training designs, its stop reason, its retained models, its final holdout error, and its training and validation times.

The trainers also write progress records through their module loggers (`designoptpy.surrogate.*`).
Direct execution shows them with `logging.basicConfig(level=logging.INFO)`.

The compensation callback receives `(benchmark_key, stage, count)` immediately before the work of each stage:

- `preparation` starts the preparation of a benchmark; `count` is the number of preparation starts.
- `witness-search`, `Old`, `ModeA`, and `ModeB` start the stages of one run, in this order; `count` is the one-based run number.

A callback exception stops the study.
The callback does not change the selected scientific policy.

Scope of the studies:

- The compensation example checks each A-space design with an independent B-space witness search, and it draws one figure per benchmark:
  the model evaluations of each policy per run, for the searches that found a valid design and for the failed searches.
- The surrogate example compares four methods, each with at most `additional_sample_budget` new reference evaluations:
  `random` (one Latin hypercube sample with a Gaussian process refitted at each checkpoint), `bayesian` (the most uncertain prediction of each output),
  `top-down` (designs near the predicted requirement limits, plus exploration rounds), and `svm` (the candidate nearest the SVM decision boundary).
- By default, every Gaussian-process fit of the surrogate example selects its kernel and basis by cross-validation, as the default `GaussianProcessSurrogate` does.
  Every two-class SVM fit searches its box constraint and kernel scale with 50 random trials.
- `fast_model_fitting=True` fits one fixed Gaussian-process family instead (squared-exponential kernel, constant basis),
  and the SVM with the box constraint 1 and the kernel scale `sqrt(d)` without a search.
  It skips about 100 selection fits per output in every Gaussian-process fit, so it is faster.
  It can change accuracy and the designs that active learning selects. It is off by default.

Import `plot_benchmark` from `examples.simple_examples.visualize_benchmark_functions` to create the views of any benchmark.
It returns a dictionary of figures keyed by view name: `curve`, `surface`, `projection`, or `projection-3d`.
Save a returned Matplotlib figure with `figure.savefig(path)`.
To display a curve, surface, or projection, supply an interactive figure to its concrete plot helper.
From a session with a graphical Matplotlib backend, run:

```python
import matplotlib.pyplot as plt
from examples.simple_examples.visualize_benchmark_functions import (
    compute_benchmark_statistics,
    plot_benchmark_1d,
)

statistics = compute_benchmark_statistics("ForresterEtAl2008", n_samples_1d=100)
figure = plt.figure(figsize=(6.5, 5.0))
try:
    plot_benchmark_1d(statistics, figure=figure)
    plt.show()
finally:
    plt.close(figure)
```

`plot_benchmark_2d_surface`, `plot_benchmark_2d_projection`, and `plot_benchmark_3d_projection` also accept a caller-owned figure.
The helpers add their axes without clearing existing figure content.
Their defaults and `plot_benchmark` return unmanaged figures for saving or embedding in an application.
An unmanaged figure has no window controller and cannot display itself with `figure.show()`.
The entry function `run` passes each figure of `plot_benchmark` to `matplotlib.pyplot.figure(figure)`.
This call adds the figure to the pyplot figure list and gives it a window controller, so `matplotlib.pyplot.show()` can display it.
Read the function docstrings, their help text, for other plotting entry points.

`compute_benchmark_statistics` evaluates a complete one- or two-dimensional grid, or random designs in higher dimensions, in batches of at most `batch_size` rows.
The two-dimensional setting is a row budget: `n_samples_2d=10_000` gives the 100 by 100 grid, and `n_samples_2d=7` gives the 2 by 3 grid of six rows.
The result reports both the requested budget and the evaluated rows.
A grid with two or more levels per axis includes both bounds.
A one-level axis uses its midpoint.
Higher-dimensional samples use a private NumPy random generator; the default draws 1,000,000 rows.
Every evaluated row enters the counts, the extrema, the mean, and the standard deviation.
The result keeps at most `max_retained_points` rows (default 20,000), the retained rows, spread evenly over the evaluation order.
The median is reported only when every evaluated row is retained; otherwise it is unavailable (`None`, `n/a` in the table).
`output_index` selects the output that the views show; the good and bad labels always use every output requirement.
Reported minima are observed sample minima, not certified continuous minima.

Complete retained two-dimensional grids with at least two levels per axis support surface plots.
A benchmark with three or more variables gets a 3-D view of its first three coordinates in three panels:
the retained designs colored by the displayed output, the good ones, and the bad ones.
By default, plot helpers return caller-owned, unmanaged `Figure` objects.
These defaults open no windows and create no global pyplot figures.
Save them with `figure.savefig(...)`.
Release rendering data with `figure.clear()` after use.
Automated tasks should keep these figures headless.

```python
from examples.simple_examples.visualize_benchmark_functions import (
    compute_benchmark_statistics,
    plot_benchmark,
)

statistics = compute_benchmark_statistics("Booth", n_samples_2d=2_500)
figures = plot_benchmark("Booth", statistics=statistics)
try:
    for name, figure in figures.items():
        figure.savefig(f"booth-{name}.png")
finally:
    for figure in figures.values():
        figure.clear()
```

### Parallel benchmark studies

`run_compensation_sweep` and `run_surrogate_sweep` accept an optional `executor`, for example a `concurrent.futures.ProcessPoolExecutor`.
Without one (the default), they run their units one after another in the current process.

- A unit is one preparation or one run of one benchmark of the compensation study, or one benchmark and run of the surrogate study.
  The compensation study submits the preparations first and the runs of a benchmark when its preparation arrives, because every run reuses the prepared designs.
  Each unit draws from its own random streams or seed and builds its own evaluators or generators, so the results do not depend on the executor.
- The searches and fits are many small Python-level calls that hold the interpreter lock, so threads give little; processes work in parallel.
- With an executor, the compensation progress callback runs in the current process after the result of a unit arrives, in benchmark and run order.
  The compensation study then needs a picklable `solver`, such as the default `slsqp_solver`.
  The surrogate study prints the progress lines of each unit when its result arrives, in unit order.
  Its records travel by pickling, so every retained model must be picklable; the Gaussian-process and scikit-learn SVM models are.
- The total work stays the same. In one measurement with four processes, the compensation `FAST_FIRST_RUN` took 2.7 s instead of 5.8 s.

### Compensation study

The study compares three start-reuse policies of the compensation search on the same A-space designs.
The A-space holds the fixed early-decision variables, and the B-space holds the late-decision (compensation) variables that a search changes.
The benchmarks have no physical feasibility requirements, so a valid design is a good design here.
A valid design found for a fixed A-space design is a witness: it proves that the B-space can compensate that A-space design.
The research study [`../research_studies/uav_compensation_benchmark.py`](../research_studies/uav_compensation_benchmark.py) applies the same three policies to the cinematic quadrotor, a physical problem with physical feasibility requirements.

- Preparation: once per benchmark, the study solves from Latin hypercube starts in the whole design space (10 per design variable)
  until it holds one valid design per design variable, the prepared designs. Every policy of every run receives them.
- Old reuses no earlier result. Its starts are the B-space values of the prepared designs and the B-space center.
  It ranks with the worst-case score, the largest deficit, and each of its solves stops at the first evaluated design with a score below 0, a valid design.
- ModeA stores the prepared designs and the valid results of the run, and reuses the one stored design nearest in the A-space.
- ModeB reuses every stored design, also the results of failed searches, and refines at most three starts.
- Stopping rules: every solve has a limit of 1,000 SLSQP iterations and 3,000 evaluations.
  The preparation and Old stop SLSQP at an absolute score change of `1e-6`, ModeA and ModeB at `1e-3`.
  Part of the cost difference between the policies therefore comes from these stopping rules, not from the start reuse.
- Each run creates fresh evaluators, so stored designs do not pass between runs.
- The independent check draws uniform B-space values for each A-space design, in batches of 10,000 rows, until it finds a witness or uses its budget.
  A witnessed false negative is an A-space design whose policy search failed although the check found a witness.
- The counts are model rows. The preparation, the policy searches, and the witness search have separate counts.
- Each benchmark, run, and purpose (`preparation` or `witness-samples`) draws from its own random stream (see `benchmark_streams.py`),
  so the other selected benchmarks never change the results of a benchmark.
- The default study runs 10 runs of 100 A-space designs on each of the 23 study benchmarks (`DEFAULT_BENCHMARK_KEYS`),
  with a witness budget of 1,000,000 rows per A-space design. `benchmark_keys=None` selects every registry key.
- A failed search and a witness search without a witness prove nothing.
  If valid B-space values fill the fraction `p` of the B-space box, `N` uniform samples miss them all with the probability `(1 - p)**N`, about `exp(-1)` for `p = 1/N`.

### Surrogate study

- All methods of one benchmark and run start from the same uniform initial observations and are measured on the same independent holdout set.
  Each benchmark, run, and purpose (`initialization`, `holdout`, and each method name) has its own random stream, derived from `random_seed` and recorded as a `RngStreamIdentity` (see `benchmark_streams.py`).
  Holdout draws therefore never repeat training draws, and the other selected benchmarks never change a benchmark's results.
- Each active-learning method runs as one trainer call that resumes the shared initial model, so the top-down cadences run as scheduled.
  The trainers never evaluate a design twice, so new observations equal new reference evaluations.
- The study keeps a snapshot of the model at the checkpoints `number_initial_samples + {0, checkpoint_stride, ..., budget}`:
  for each checkpoint, the first model whose training-design count reaches it, or the final model.
  One update can add several designs, so a retained model can hold more designs than its checkpoint.
- Each method record reports the observed training counts of its retained models and the stop reason of its trainer
  (`evaluation-budget`, `iterations-completed`, or `no-novel-designs`); it never reports a requested count as reached.
- Each retained model is measured on the holdout set: the error rate, the false-positive and false-negative masks, and the conditional rates.
  A false positive is a bad design that the model accepts, and a false negative a good design that it rejects.
  The false-positive rate divides by the bad holdout designs, the false-negative rate by the good ones.
  A rate is NaN when its class is absent, because an absent class is no evidence of zero error.
- The default holdout set holds 100,000 designs.
  An error rate `p` from `N` holdout designs has the standard error `sqrt(p * (1 - p) / N)`, 0.00044 at `p = 0.02` for `N = 100,000`.
- Labels use every output requirement, so two-output benchmarks such as `MicroActuator3D` work; `output_index` selects only the output that the figures show.
  A benchmark without bad designs (regime `all-good-shape-only`, for example `Levy-2`) gets a `shape-only` record, and no method trains on it.
- The default benchmark `MicroActuator3D-Log10Voltage` models `log10` of the pull-in voltage with the limit 2.
  It has the same good and bad designs as `MicroActuator3D`, which models volts with the limit 100 V; the scale changes only what the Gaussian process fits.
- `load_surrogate_record(path)` reads a saved record back without models, and `plot_benchmarking_surrogate` from `benchmarking_surrogate_figures.py` redraws its figures without training.
  `plot_surrogate_snapshot(record, method, index)` draws one retained model for interactive inspection.

A single seeded curve describes one run.
A seed initializes the random number generator for repeatable sampling.
For scientific comparisons, repeat the study across seeds and report the uncertainty.
