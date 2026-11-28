# Changelog

## Unreleased

First-release summary. No version of `designoptpy-surrogate` has been released yet.
This distribution provides surrogate models, classifiers, validation metrics, plots, and active learning.
A surrogate predicts expensive response measures from evaluated designs. Import it through `designoptpy.surrogate`.

- **Breaking:** the distribution is `designoptpy-surrogate` and the import namespace is `designoptpy.surrogate`. Before, they were
  `designopt-surrogate` and `designopt.surrogate`. No alias keeps the old names.
- Plots: the learning maps of `plot_top_down_iteration_progress` (two design variables or a cube) are squares of
  4.8 inches (before 6.4 by 6.9 and 6.4 by 6.6), and the history of the learning progress is a golden landscape of 6.4 by
  3.955 inches (before 6.4 by 5.6); see `designoptpy.core.plotting.style.figure_size`. The share axis of the learning
  history uses a module-level tick formatter, so the figure can be pickled; its labels do not change.
- Surrogate choice names follow the choice-name rule of `designoptpy.core.choices` (ASCII letter case and `_` against `-`
  do not count; nothing else changes): Gaussian-process kernel, basis, candidate, `optimize_hyperparameters`, uncertainty,
  fit-failure, and SciPy optimizer method names, cascade activation and nonconvergence policies, stepwise `upper` and
  `screening`, search methods, top-down `model_type`, acquisition nonconvergence policies, and plot choices. SciPy method
  names are stored in their SciPy spelling, such as `"L-BFGS-B"`. Records store the canonical name; a sequence given
  to `optimize_hyperparameters` is stored as a tuple. Results do not change for a spelling that was accepted before.
  `measure_choice` keeps its wider rule, which also ignores `-` and `_` and accepts `"solution"`. Option, predicate, and
  result records (`BayesianUncertaintyOptions`, `SvmActiveLearningOptions`, `ClassificationPredicate`, and
  `TopDownActiveLearningResult`) store its canonical text, `"performance"`, `"solution"`, or `"physical-feasibility"`,
  so `"PHYSICAL_FEASIBILITY"` is stored as `"physical-feasibility"`; an integer selector stays an integer. An unknown
  name raises `ValueError` that lists the canonical names.
- Plots follow the shared DesignOptPy figure style (`designoptpy.core.plotting.style`). Green marks only accepted or good
  designs and red only rejected or bad designs, always with a cross or hatch as a second cue; predictions and boundaries
  use dark grey or the item colors. Default display names are `$x_{i}$` and `$f_{i}$`. Figure-creating functions draw
  in Computer Modern with a legend above the axes and grow with their panel count; dense data gets smaller markers.
  - `plot_data_scatter_full` shares the axes of each grid row and column and labels only the outer panels (top row and
    right column of the upper triangle); the empty triangle states the sample and column counts.
  - `plot_cross_validation_predictions` draws equal ranges on both axes and, with the new option `show_metrics`
    (default `True`), writes the out-of-fold R^2 (or `1 - R^2` near a perfect fit) and RMSE above each panel, so the
    text never covers a point; the legend label states the sample and fold counts.
  - `plot_surrogate_sections` shares axes per row and column and, with the new option `show_uncertainty` (default
    `True`), shades the band of two predicted standard deviations. This option calls `predict` instead of the cheaper
    mean-only prediction; `show_uncertainty=False` restores the mean-only path.
  - `plot_top_down_iteration_progress` hatches the region predicted to violate a limit, marks training designs with an
    observed violation by a red cross, shows the selected designs as yellow diamonds, keeps the design-space box as a
    fixed view, and greys the area that the default `plot_domain="training"` does not predict. The lower-limit boundary
    is blue and dashed, the upper-limit boundary purple and solid (before: red and blue). Titles read
    `"Iteration N: <measure>, model before the update"` with the training-design count (before:
    `"Iteration N; Measure M"`). New options: `design_variable_names`, `measure_names`, and `equal_aspect`.
    In three dimensions, the upper-limit surface is a faint fill with contour rings, so the two limit surfaces differ
    also without color, and the legend states the violated side as an inequality.
    `interpolation_points` defaults to 80 instead of 50. Tradeoff: each snapshot predicts 6400 instead of 2500 grid
    designs, and the contours lose the straight segments that the coarser grid showed near sharp bends.
  - `plot_surrogate_boundary` and the classifier plots keep the caller's font and labels. They draw the predicted
    boundary in the blue of computed results: blue contour lines, white crossing circles with a blue edge, and shaded,
    half-transparent blue surfaces; a caller color replaces the default color and the shading. A 2-D contour adds an
    empty proxy line with its legend label to the axes ("predicted f_k = <level>"; "decision boundary (score <level>;
    accepted above <level>)"), because a Matplotlib legend cannot show a contour set. Training data: accepted
    are green circles ("accepted (label: true)"), rejected red crosses ("rejected (label: false)"), support vectors dark
    grey rings. Two-dimensional views add a 3 % margin so that edge markers stay whole. One-dimensional
    crossings and three-dimensional surfaces carry a default legend label, and three-dimensional views use at most
    four round ticks per axis. Shaded surfaces are lit from the camera side whatever the sign of the field, and
    `plot_classifier_decision_boundary_3d` uses the camera of the other 3-D views (elevation 24, azimuth -55; before:
    30 and -37.5).
- New plot views and options, for questions the earlier views could not answer:
  - `plot_top_down_learning_history` (new): per iteration, the share of the design space where a model snapshot
    predicts another limit status than the final model (a Monte Carlo estimate from `evaluation_points=4000` random
    designs), and the designs evaluated per round by round kind. It shows when the learned boundary stops moving. The
    share axis spans 0 to 100 % on a symmetric logarithmic scale, linear below the resolution of one comparison design
    (dotted line), so small late changes stay visible.
  - `plot_top_down_iteration_progress(slices=k)`: in three dimensions, `k` two-dimensional maps at fixed values of the
    third design variable instead of the isosurface view. Each slice predicts its own grid, so `k` slices cost `k`
    two-dimensional maps. The isosurface view now dims every mark behind the shaded lower-limit surface and shows a
    dimmed key in the legend (before: a note said that the depth is not shown). Where a surface leaves the design box,
    a thin line marks its cut on the box faces.
  - `plot_cross_validation_predictions`: new options `show_residuals` (a residual panel under each measure) and
    `max_columns` (default 3; 1 gives one column).
  - `plot_surrogate_sections`: new options `variable_indices` and `measure_indices`.
  - `plot_classifier_decision_boundary_2d`: new option `show_predicted_sides` (default `False`): green accepted side,
    hatched red rejected side, and grey "not predicted" outside the training box, each with a legend key; the 3-D
    classifier legend label states the accepted side, the 3-D classifier view keeps a caller's vertical axis, and the shading of
    caller-axes surfaces follows the actual camera, also with a custom vertical axis.
  - `plot_data_scatter_full` separates the design-variable block from the measure block and tints the panels of a
    measure against a design variable. New option `pairs="measure_variable"`: a compact grid of each measure against
    each design variable (one row per measure).
  - `plot_surrogate_sections` with several panels states the largest band half-width per measure and the uncertainty
    kind under the panels.
  - `plot_data_scatter_full(skip_lower_triangle=False)` names each data column in its empty diagonal cell instead of
    on the outer panels.
  - Legend keys of shaded 3-D surfaces keep one color (the lit mid-tone, see below), so they do not change with the
    surface shape or the camera.
  - Figure-creating plots keep a small empty margin at the figure edges, and an empty scatter no longer leaves a stray
    marker in the figure corner.
  - The 3-D progress view keeps the same layout in every iteration, and names an unreached limit in the title. The
    2-D caller-axes views outline the prediction range (training extrema by default) with a legend entry, so a
    boundary that ends there does not look cut.
  - Depth cue: every mark behind a shaded surface (ring, cross, diamond, classifier marker) follows one rule. Its
    colors are blended 50 % toward a dark tone of the surface (40 % of its color), and a thin halo in a light tone
    of the surface replaces any white halo. The dark core contrasts with the lit part of the surface and the light
    halo with its shaded part, so a hidden mark stays visible on any surface tone and keeps its hue. A hidden open
    ring (a classifier support vector) has no halo, so it never has more contrast than a ring in front. A hidden violating design shows
    only its cross, as in front, where the cross covers the ring. The returned artists keep every point: in the
    progress view, the hidden rows of the training scatter are transparent and a second scatter without legend entry
    draws them; `plot_classifier_training_data_3d`, which dims the markers behind a decision surface that
    `plot_classifier_decision_boundary_3d` drew before on the same axes, uses `markevery` and a second line, and adds
    an empty line labeled "behind the decision surface" after its three groups, so an axes legend shows the cue. Both
    depth keys show two dimmed glyphs side by side: a ring and a cross in the progress legend ("behind the solid
    surface"), an accepted and a rejected marker in the classifier legend.
  - `plot_top_down_iteration_progress(plot_domain="design_space")` outlines the training range dotted in 2-D maps;
    `plot_top_down_learning_history` states the status of the last snapshot in its title: "<subject> settled: last
    snapshot below the resolution" (no comparison design differs) or "<subject> not settled: last snapshot differs
    in X %". With several measures, the subject is the combined status, and the title names each measure that still
    differs, with its last share, on its own line ("f2 differs in 1 of 4000 (0.025 %)"; three measures per line).
    A result trained with `retain_trace=False` (completed rounds but no round records) raises `ValueError` instead of
    a figure that shows zero rounds. A classifier slice without a decision boundary lists its predicted side and the
    "not predicted" region in the legend.
  - `plot_classifier_slices` (new): a three-dimensional classifier as two-dimensional slices at fixed third
    coordinate, each with the predicted sides, the boundary, and the designs of its slab. It shows whether each design
    lies inside or outside the boundary, which the 3-D surface view cannot. Each slice scores `resolution**2` designs.
  - `plot_classifier_slices` and `plot_top_down_iteration_progress(slices=k)` take `max_columns` (default 3), the
    largest number of slice panels per row. The figure keeps its 6.4-inch width, so 2 gives larger panels in a
    taller figure, to inspect individual designs.
  - In the 3-D progress view, the shaded lower-limit region is capped where the prediction range cuts it, so it reads
    as a closed solid instead of a shell with holes. A cap keeps the holes of the cut region, a box face that lies
    wholly in the region gets a full cap, and a cap takes the opacity of its surface (an invisible surface has no
    cap). Marks hidden by both opaque limit
    surfaces are redrawn once, and per-mark style values (one size per design) follow the redrawn marks.
  - Legend keys of shaded 3-D surfaces show the lit mid-tone (75 % brightness, at least 62 % opacity) in every view.
    The learning-history bars use the item colors yellow (limit round) and purple (exploration round). The
    upper-triangle scatter matrix repeats the x tick labels under the lowest panel of each column.
  - Figure-creating plots write tick labels without trailing zeros ("0", "0.5", "1"). Slice figures take their height
    from their content, so their square panels keep the full column width; cross-validation panels choose their tick
    count from the panel size. Slice panel titles state the design count and the slab of the shown designs
    ("x3 = -0.498 (25 designs)", "slab -0.663 to -0.332"), and a footer says which range the slabs split (the
    design-space box or the training range) and that regions hold at the slice's third coordinate but designs at
    their own, so a design can lie on the other predicted side. A classifier slice
    without a decision boundary says so in a third title line. In the learning history, exploration-round bars are
    open bars with a purple outline and dot hatch (predicted violations keep the diagonal hatch), two slanted strokes
    on the share axis mark where the linear part below the counting resolution meets the logarithmic part, and the
    title states both scale parts.
    Limit labels of `plot_surrogate_boundary` write "=" as plain text ("$f_{1}$ = 0.5"), as the progress legends do.
    The one-panel band note of `plot_surrogate_sections` names the measure ("maximum band half-width: 0.0298 (f1)"), as
    the several-panel footer does. A band whose full width is below 2 % of its row's vertical range loses its edge
    lines (they looked like a doubled prediction line), and a second note line names its measure ("band narrower
    than 2 % of the axis range, hardly visible: f2"). In the 3-D progress view, the outline of a cap on the box faces
    is as strong as a near cut, so the cap reads as a cut face of the solid.
- Learning stop reasons are `iterations-completed`, `evaluation-budget`, and `no-novel-designs`.
- **Breaking:** the surrogate workflows have no logging option. `train_top_down`, `train_top_down_mapping`,
  `train_bayesian_uncertainty`, and `train_svm_active` lose the keywords `logging_level` and `logger`, `cross_validate`
  loses `logging_level`, `TopDownActiveLearningResult` loses the field `logging_level`, and the module
  `designoptpy.surrogate.logging_options` (with `ProgressLog` and `logging_level()`) is removed. Before, `logging_level`
  set the severity of the progress records, not a threshold, and `logger` chose their destination. Now every record has
  a fixed severity and goes to the module logger of its workflow: `designoptpy.surrogate.top_down`,
  `designoptpy.surrogate.active_learning`, `designoptpy.surrogate.classification`, or `designoptpy.surrogate.validation`.
  The application selects records with the logger level and its handlers, for example
  `logging.getLogger("designoptpy.surrogate").setLevel(logging.WARNING)`. No alias keeps the old keywords.
- Progress records of the learning workflows (README "Progress records"). The record after each round that requests
  proposals states its new evaluations and three stage times in seconds: proposal, evaluation, and fitting
  (`Done with iteration N: new evaluations N; proposal T s, evaluation T s, fitting T s`; before: `Done with
  iteration N!`). A new INFO record after the initial fit states the initial evaluations and the evaluation and fitting
  times. The texts are the same in every trainer: `Performing initial sampling...` (before: `Performing initial random
  sampling...` and `Performing initial top-down sampling`), `No new unique samples to evaluate in iteration N. Trying a
  candidate pool of R rows...` (before: `  No new unique samples to evaluate. Trying with larger candidate pool...`), and
  the WARNING `No new points to evaluate found in iteration N. Stopping.` (before: `No new points to evaluate found in
  iteration N` and `No distinct replacement candidate in iteration N`). The Bayesian trainer now writes this warning
  before the `Done with iteration` record of the round instead of after it. `train_active` writes the same records as
  the other trainers (before: none). `cross_validate` adds `Training the final model on all N rows` before the all-rows
  fit. The records change no result, count, or random draw. Two consequences are visible: `cross_validate` now writes
  its fold and final-fit records on every call (before, its default `None` wrote nothing), and the new `train_active`
  WARNING appears on standard error when the application configures no handler, because Python then writes WARNING and
  higher records through `logging.lastResort`.
- `sample_limit_line_search` and `sample_exploration_line_search` clip their candidates to `design_space`. A ray point at the
  box-boundary step could round one unit in the last place past a face, for example to `-6.000000000000001` for the bound `-6`,
  and `train_top_down_mapping` then stopped with "regional sampling returned invalid designs". The Rust samplers already clip.
- `sample_exploration_line_search` interpolates a chord point as `(1 - t) * first + t * second`. The former
  `first + t * (second - first)` overflowed when the chord width exceeded the float64 range: on `[-1e308, 1e308]` it gave an
  infinite point, which the clip turned into the face `-1e308` instead of about `-2.74e307`. A chord point that is still not
  finite now raises `ValueError`. The Rust sampler uses the same form. Chord points change by rounding
  only (at most 1.6e-14 relative in a check of 200 seeded cases), so seeded runs can change in their last digits.
- `scipy_internal_acquisition_optimizer` moves a finite endpoint outside the box to its nearest box point and evaluates the
  acquisition there. Before, it raised `ValueError`, so a failed constrained solve, for example
  COBYLA stopping at `x = 1.5` on `[0, 1]`, stopped the sampler instead of giving a nonconverged candidate. The convergence flag
  and the status still describe the solve. `predictor_rows` includes the extra acquisition query.
- `train_top_down` and `train_top_down_mapping` option `stop_without_progress` (default `False`).
  With `True`, the run stops after a round that requested proposals but found no novel design, keeps that record, and reports
  `no-novel-designs`. A round without a scheduled request never triggers the stop. `effective_options.route_options` records the value.
  Tradeoff: the stop saves the acquisition work of the later rounds, but those rounds draw new starts or pools and can use other
  samplers, so it can miss designs and leave a less accurate model. The default keeps the continuation to `iterations` or
  `max_evaluations`. Rust `LearningWorkflowOptions.stop_without_progress` has the same meaning.
- `optimize_hyperparameters` of `GaussianProcessSurrogate` selects `length_scale`, `signal`, `noise`, and `shape`, compared exactly.
  The aliases `kernelscale` and `sigma` and the normalization of case and separators are removed.
- Novelty filtering with `allow_repeated_evaluations=False` also removes repeats inside one proposal batch.
  A proposal batch can therefore hold fewer rows than before, and each row is a new expensive design.
- `CascadeForwardSurrogate` starts from the Glorot uniform rule for weights and biases, with `initial_weight_scale` default 1.0 as its multiplier. The former small Gaussian start with zero biases fitted smooth responses 2 to 5 times worse over 10 seeds in the Rust port, which uses the same rule now. Fitted values change.
- `neural_network_surrogate` defaults to 10 hyperbolic-tangent units, `alpha=0`, L-BFGS, and 1000 iterations, with standardized inputs and outputs.
  An untuned comparison on four smooth responses favored this base in 10 of 12 cases. Tradeoff: a smaller full-batch fit costs less and has less capacity than the previous 100 Adam units, so fitted values move.
- `gaussian_straddle_acquisition` replaces `gaussian_misclassification_acquisition`.
  The score is an uncertainty bonus minus the distance to a response limit, rather than a probability.
- Learning records name mapping diagnostics `response_metadata`; the top-down result uses `initial_response_metadata`.
  `ModelSelectionPolicy` names custom scorer keyword options `score_options` instead of `scoring_options`.
- `LinearSurrogate`, `PolynomialSurrogate`, `NonlinearSurrogate`, `CascadeForwardSurrogate`, `GaussianProcessSurrogate`, and
  `SklearnRegressorSurrogate` have the attributes `accepted_rows` (ascending zero-based `int64` indices of the input rows that the
  last fit or update kept) and `discarded_rows` (the count of dropped rows with a NaN or infinite value). After `update` of a fitted
  model, the indices refer to `[previous design_samples; new rows as passed]`. Both are `None` before the first fit. Before, the
  models kept only the filtered matrices, so a caller could not tell which of its rows a fit dropped. Every update now passes the
  new rows unfiltered to its fit, which removes the same rows in the same order, so fitted values do not change.
  `GaussianProcessSurrogate.update` with a wrong design or measure width now raises "new data dimensions must match the fitted
  data", as the other models do, instead of the NumPy concatenation error. Both are `ValueError`.
- `find_uncertainty_score` accepts `maximum_evaluations=None`, which checks every candidate. Before, the budget had to be a
  positive integer, so a full check needed a budget equal to the pool size. A Boolean, a float (also `math.inf`), zero, or a
  negative budget raises `ValueError("maximum_evaluations must be a positive integer or None")`.
  `UncertaintyScoreSearchResult.evaluation_budget` is `int | None`, and the result has four new fields of search evidence:
  `checked_indices` (the checked ranks in the sorted pool), `nearest_error_score` (the smallest absolute predicted score of an
  observed error, or `None`), `score_strata` (the score range of the rank stratum that each check represents), and
  `initial_rng_state` (the bit-generator state before the first candidate draw, for replay). Before, the checked ranks were
  only in the batch records, and the random state was not kept. Search values and signals do not change.
- `CascadeForwardSurrogate` options `validation_fraction` (default 0.0, domain `[0, 1)`) and `validation_patience` (default 6).
  A positive fraction holds out `max(1, floor(validation_fraction * n + 0.5))` of the `n` accepted rows, drawn from `rng` before
  the initial weights, and trains on the others. The fit evaluates the validation loss at the start and after each L-BFGS-B
  iteration, stops when `validation_patience` iterates in a row bring no strictly lower loss, and returns the iterate of the
  lowest validation loss. A patience stop (SciPy status 99) records no fit failure. New attributes: `validation_rows`,
  `validation_losses`, `best_validation_iteration`, `best_validation_loss`, and `validation_stopped`; all are `None` without
  validation. Before, every fit trained on all accepted rows until the optimizer stopped. The default 0 draws nothing and passes
  no optimizer callback, so default fits do not change. With validation, `optimization_result` describes the last optimizer
  iterate, not the returned network, and a Generator `rng` also advances at a warm-started update. Tradeoff: the held-out rows
  do not train the weights, and the network depends on the random division. A division that leaves no training row raises
  `ValueError` before the optimizer runs.

- Regression models: `LinearSurrogate`, `PolynomialSurrogate`, `NonlinearSurrogate`, `GaussianProcessSurrogate`, and `CascadeForwardSurrogate`.
  `PolynomialSurrogate.fit` and `update` accept `sample_weight` (weighted least squares with rows scaled by `sqrt(w) / max(sqrt(w))`),
  so cross-validation can pass vector training weights to it. Equal weights reproduce the unweighted fit bit for bit.
  Result-signal change: a polynomial fit whose coefficients overflow now raises `ValueError` at training instead of at prediction.
  `SklearnRegressorSurrogate` and its factories (`kernel_surrogate`, `regression_tree_surrogate`, `ensemble_tree_surrogate`,
  `svm_regression_surrogate`, and `neural_network_surrogate`) adapt scikit-learn estimators.
  The factories tune their estimators by default; `parameter_space=None` fits once without a search.
- Predictions: `predict_measures` and `select_prediction` select outputs by index or Boolean mask.
  A prediction keeps its uncertainty when the model provides one; otherwise the uncertainty is `None`.
- Classification: `classify_designs` labels designs against inclusive limits.
  `train_svm_classifier` fits a two-class or one-class support-vector machine (SVM).
- Active learning: `train_active`, `train_bayesian_uncertainty`, `train_top_down`, `train_top_down_mapping`, and `train_svm_active`
  select new designs by their own rules. Iteration and evaluation budgets stop each run, and the result states the stop reason.
- Validation: `cross_validate`, `regression_metrics`, and observed classification-uncertainty thresholds.
  `FitMetadataPolicy` and `ModelSelectionPolicy` keep observation weights and row metadata with their rows.
- Plots: `designoptpy.surrogate.plotting`, `designoptpy.surrogate.classifier_plotting`, and `designoptpy.surrogate.boundary_plotting`.
  The package root does not import Matplotlib.
- Stability: `SklearnRegressorSurrogate` and `hyperparameter_search_surrogate` are Python only, because DesignOptRs has
  no scikit-learn adapter. DesignOptRs fills these roles with its native regression learners of `designopt-surrogate`
  and their search `RegressionFactorySurrogate`. Their docstrings and their paragraphs in the README section
  "Model families and estimator adapters" carry the marker, and their contract can change in DesignOptPy alone.
  The learner factories, `scipy_uncertainty_optimizer`, and `scipy_internal_acquisition_optimizer` carry no label:
  DesignOptRs fills each role with a native algorithm, and each docstring names it. The workspace README section
  "Stability labels" defines the labels.
- Requirements: Python 3.12 to 3.14, `designoptpy-core`, NumPy, SciPy 1.12 or later, Matplotlib 3.11 or later, and scikit-learn.
  scikit-learn loads when a function first needs one of its models. The distribution has no optional extras.
- Limits: with the default randomized search, a tuned factory costs about 251 estimator fits per output for every fit and update.
  An unavailable uncertainty threshold does not imply trust in a prediction.

The [README](README.md) states the models, the active-learning rules, the budgets, and the supported numeric domain.

### Performance work from the audit of 2026-11-11

These entries come from the performance audit of 2026-11-11 and its update of 2026-11-13.

- `GaussianProcessSurrogate.predict_mean(design_samples, measure_index=None)` is new.
  It returns the means of `predict` bit for bit, with `standard_deviation=None`, and skips the variance step.
  Old behavior: every caller that reads only the means called `predict` and paid the Cholesky solve of the variance,
  about `2 * n_query * n_train**2` operations per output.
  New behavior: the pool and line-search samplers, `find_uncertainty_score`, `validate_uncertainty_threshold`, `cross_validate`,
  the region checks of `train_top_down`, the plots, and the GP family selection call `predict_mean` when the model provides it.
  `AcquisitionModel` forwards the capability. The routes that read one output (the samplers, the region checks, and
  `plot_surrogate_boundary`) pass `measure_index`, so the GP computes only that output; `AcquisitionModel.predict_mean`
  forwards the selection too. Results, statuses, and random streams do not change.
  A subclass of `GaussianProcessSurrogate` that overrides `predict` but not `predict_mean` gets `predict_mean` from its
  own `predict` or `predict_selected`, so the mean-only routes keep the overridden means.
  Reason: 100,000 query rows with 2 outputs predicted 1.4 times faster with 100 training rows and 2.0 times faster with 400.
  `SurrogateMapping` keeps its full `predict` call; pass `performance_model=model.predict_mean` to use the mean-only route there.
  Limit: the mean-only route does not evaluate the prior diagonal of a callable kernel, so it does not check that kernel's
  symmetry on the query designs.
- `GaussianProcessSurrogate` has two new update options and one new diagnostic.
  `family_selection_interval` (default 1) sets the number of `update` calls per kernel and basis family selection;
  `None` selects in no update. `update_warm_start` (default False) starts the continuous fit of an unchanged kernel and
  basis at the previous fitted settings. `model_selection_rows` records the training rows of the last selection.
  Old behavior: every update repeated the full selection, 101 single-output fits per output with the defaults.
  New behavior with the options on: an update between selections runs one fit per output, records
  `model_selection_fit_count` 0, and keeps the scores and the row count of the last selection.
  Reason: one update of a 40-row, 3-variable, 2-output model took 13.3 s and takes 0.10 s with `family_selection_interval=None`
  (0.08 s with the warm start). Tradeoff: a kept family can be worse than a new selection, and a warm start can end in
  another local optimum, so predictions and the designs of a learning loop can change. The defaults keep the full selection.
  `train_active` fits a new model in every round, so the options do not reach it.
- `SklearnRegressorSurrogate` and its search factories (`hyperparameter_search_surrogate`, `regression_tree_surrogate`,
  `ensemble_tree_surrogate`, `kernel_surrogate`, `svm_regression_surrogate`, `neural_network_surrogate`) accept
  `search_interval` (default 1): the number of `update` calls per hyperparameter search; `None` searches in no update.
  Old behavior: every update repeated the search, about 251 estimator fits per output with the default randomized search.
  New behavior with the option on: an update between searches refits a clone of each output's `best_estimator_` on all rows.
  `fitted_models` then holds these refitted estimators; the new `last_search_models` and `search_rows` keep the last search
  and its row count. Reason: one update of an 81-row, 3-variable, 2-output model took 1.16 s (tree) and 3.23 s (kernel)
  and takes 0.002 s and 0.043 s without the search. Tradeoff: the reused settings belong to the earlier rows, so predictions
  and the designs of a learning loop can change. The default keeps the full search. `train_active` fits a new model in every
  round, so the option does not reach it.
- `stepwise_linear_surrogate` and its estimator accept `screening` (default `"refit"`, present behavior) with the alternative
  `"projection"`. Projection screening scores each sweep from a thin QR factorization of the current weighted design:
  an addition by the squared projection of the residual on the candidate's normalized orthogonal part, a removal by
  `beta_j**2 / [(X'X)^-1]_jj`. It refits only the chosen move by least squares, and the refit p-value decides the step.
  A candidate whose orthogonal part is at most `sqrt(eps)` times its norm, and every sweep of a rank-deficient model, get
  least-squares refits. Each fitted estimator now reports `least_squares_fits_` and `screening_projections_`.
  Reason: on 2,000 rows with 12 variables, a fit made 102 least-squares fits and takes 11 with projection screening
  (29 -> 17 ms). Tradeoff: screened p-values differ by rounding, so a near tie can select another term and change
  `selected_terms_` and `steps_`. The refit default now forms each weighted term column once; its results are bit-identical.
- `GaussianProcessSurrogate` accepts `model_selection_workers` (default 1): the number of threads that fit the candidate
  pairs of the kernel and basis selection. The folds of a pair stay in order, and the calling thread scores the pairs in
  kernel-then-basis order, so results, fit counts, and errors equal the serial run. Callable kernels or bases, a custom
  optimizer, and a Generator `rng` with `optimizer_starts > 1` keep the serial path. Reason: a 400-row, 4-variable fit
  took 43.7 s serially and 22.9 s with 4 threads; a 150-row fit 10.5 s and 7.5 s. A 40-row fit is slower on threads
  (4.0 s and 5.4 s), because interpreter-bound Python code dominates small fits. The outputs and the optimizer starts
  still run in sequence.
- `GaussianProcessSurrogate` accepts `skip_unused_gradient` (default False). Old and default behavior: every likelihood
  evaluation of a native kernel computes the analytic gradient, also for a gradient-free optimizer method that never
  reads it, and rejects a setting whose gradient is not finite. New behavior with the option on: a gradient-free method
  (`"Nelder-Mead"`, `"Powell"`, `"COBYLA"`, `"COBYQA"`) gets value-only evaluations. Reason: a Nelder-Mead fit of 60 rows
  took 0.48 s with the gradient and 0.19 s without it; for 200 rows, 3.34 s and 0.89 s. Tradeoff: without the gradient, a setting with a
  finite likelihood and a nonfinite gradient is no longer rejected, so in extreme settings the search path, the fitted
  settings, and the convergence result can change.

- `GaussianProcessSurrogate.predict_latent_selected(design_samples, measure_index)` predicts only the selected outputs
  with latent uncertainty. Before, the acquisition routes that score one output (`sample_limit_optimal_acquisition`,
  `sample_exploration_optimal_acquisition`, `train_bayesian_uncertainty`, and `LimitCandidateStrategy` and
  `ExplorationCandidateStrategy` with a `measure_index`) predicted every output and kept one column. Now they call this
  method when the model provides it, through the `AcquisitionModel` wrapper of `train_top_down` too. The mean-only
  queries of the samplers pass the selected output to `predict_mean`, else to `predict_selected`, when the model
  provides one of them. Reason: a GP with `m` outputs did `m`
  times the needed covariance and Cholesky-solve work; the Bayesian trainer did `m**2` output predictions per round
  instead of `m`. Selected values and the selected designs do not change. Measured with an 80-row, 3-output GP:
  `sample_limit_optimal_acquisition` 0.44 s -> 0.32 s, `LimitCandidateStrategy` with 20,000 candidates 0.29 s -> 0.18 s,
  `ExplorationCandidateStrategy` with 20,000 candidates 0.64 s -> 0.38 s. A subclass of `GaussianProcessSurrogate`
  that overrides `predict` without its keywords must also override `predict_latent_selected`.
- Result-signal change: a selected-output prediction computes only the selected outputs. A nonfinite mean of another
  output no longer raises `"prediction mean is not finite"`, and a callable kernel or basis of another output is no
  longer called. On the selected route, the prediction must have one column; the check of the full output width of
  the request no longer runs. A negative `measure_index` in `ExplorationCandidateStrategy` now raises `IndexError`, as
  in `LimitCandidateStrategy`; before, NumPy indexing selected an output from the end.
  The mean-only queries of one output raise `IndexError` for a negative or unavailable index on every route. Before,
  a model without `predict_selected` raised `ValueError("model prediction does not contain the requested measure")`
  for an unavailable index; the samplers check the index against the training responses first, so only a model whose
  prediction has fewer outputs than its training responses reaches this check. Through `AcquisitionModel`, a model
  without `predict_latent` and `predict_latent_selected` now also uses its own `predict_selected` for these queries.
- `CascadeForwardSurrogate` option `prediction_block_rows` (default `None`). With `None`, `predict` passes all query rows
  through the network in one batch, as before. With a positive integer, it standardizes and predicts one row block at a
  time and writes the blocks into one result. Reason: the point-prediction route of `train_top_down_mapping` predicts
  pools of 1,000,000 rows, and every temporary had the pool size. With 50,000-row blocks, the traced peak memory of a
  1,000,000 x 10 prediction falls from 392 MB to 53 MB at about the same time. Tradeoff: a block matrix product can round
  differently from one product over all rows, so a prediction can change in its last bits, and candidates with almost
  equal predictions can change rank. Independently, the forward pass no longer copies the inputs of the first hidden
  layer, no longer keeps the preactivations of a prediction, and returns the output features to the training objective.
  Fitted networks and predictions keep their bits; the default prediction peak falls from 528 MB to 392 MB.
- `plot_surrogate_boundary` option `isosurface_points` (default `None`, which uses `interpolation_points`). It sets the
  grid nodes per free coordinate of the three-coordinate route alone, so a caller can draw a coarser isosurface
  without changing the 1-D and 2-D routes. The default surface does not change. Tradeoff: a smaller value divides the
  prediction work by the cube of the resolution ratio and the marching-tetrahedra work by about its square, and it
  places the surface less accurately. The grid predictions now use `predict_measures`, so a model with
  `predict_selected` predicts only the plotted output: for a 60-row, 3-output GP on a 60**3 grid the prediction takes
  0.59 s instead of 1.08 s. Tightened validation: a negative `measure_index` now raises `IndexError`; before, NumPy
  indexing selected an output from the end.
- Result-signal change: the `CascadeForwardSurrogate` training objective skips the squared-weight penalty and its
  gradient when `l2_regularization` is 0 (the default). Before, finite weights whose squares overflowed gave the NaN
  loss `0 * inf`, so the fit failed; now the loss is the data term alone. The backward pass also no longer computes the
  gradient product of the input columns, which no layer uses. Fitted networks keep their bits. One objective
  evaluation on 200 rows of 10 inputs takes 156 us instead of 192 us with one hidden layer of 10 units.
- `train_svm_classifier` option `search_workers` (default 1). With 1, the hyperparameter-search trials run in order on
  the calling thread, as before. A larger value fits whole trials on that many threads. The selected pair and
  `search_score` do not change, because every random draw of the search occurs before the trials and the first maximum
  by trial index wins. When a search runs, a value above 1 requires an integer `random_state` in `two_class_options`
  and raises `ValueError` without it: each `SVC` fit otherwise draws its seed from a shared random state, in an order
  that would depend on the thread schedule. A fit without a search ignores the option. Reason: libsvm releases the
  interpreter lock, so the fits run in parallel. Measured with 4 workers and 3 design variables: 600 rows 4.7 s -> 1.4 s,
  200 rows 0.76 s -> 0.46 s, 40 rows no gain.
- `sample_limit_line_search` and `sample_exploration_line_search` predict each distinct ray start once and pass the states
  to both ray searches (`region_limit_line_search` option `initial_state`). Before, each of the two searches predicted
  every start, so the starts cost `2 * rays` predicted rows; now they cost at most the number of distinct training
  starts. With 2,000 rays and a 40-row GP, a call predicted 128,925 instead of 132,909 rows. The final boundary
  candidates are still predicted again. For a model whose prediction of a row depends on the other rows of the batch
  by rounding, a start that lies on a limit within rounding can change its state, so a seeded result can change.
- Default ray count of `sample_limit_line_search` and `sample_exploration_line_search`: before, `acquisition_parameters=None`
  selected `default_candidate_count(d)` rays, 1,000,000 up to 15 design variables. One ray predicts up to 85 rows (limit)
  or 84 rows (exploration) at the default 20 iterations, so a default call predicted up to 85 times a default random
  pool. Now the default is `max(1, default_candidate_count(d) // 85)` rays for the limit search and `// 84` for the
  exploration search: 11,764 and 11,904 rays up to 15 design variables, the prediction budget of one default random pool.
  Reason: the earlier default was excessive and gave no guarantee at the end. A default call with a 40-row GP in 3
  design variables took 2.3 s; the earlier default predicted about 66 million rows, about 170 s by proportion.
  Tradeoff: fewer rays give fewer boundary points for the maximin choice, so the selected design can lie closer to the
  training designs. Seeded results of default calls change, because the sampler draws fewer starts and directions.
- `PeriodicSearchSvmTrainer` (new, opt-in). A `classifier_trainer` for `train_svm_active` that runs the hyperparameter
  search of `train_svm_classifier` on every `search_interval`-th two-class fit (default 5) and reuses the last selected
  `C` and kernel scale on the fits between. The default trainer is unchanged and searches in every round. Reason: a
  default search makes 251 SVC fits from five rows on, and a reuse fit makes one. A 20-round 2-D run took 2.2 s with
  `search_interval=5` instead of 8.1 s. Tradeoff: a reused pair was selected on fewer rows, so the classifier can be
  worse on the new rows; this trades solution quality for speed. A reuse fit reports `search_score=None`.
- Result-signal change: `SklearnSvmClassifier.decision_function` calls only the estimator decision function. Before, it
  called `predict`, which also ran the estimator `predict` for a two-class fit and validated its labels, which the score
  does not use. Now a two-class fit evaluates its kernel once per query, and `decision_function` no longer raises for
  non-binary estimator labels. The scores do not change. Nonfinite or misaligned scores raise the messages that
  `predict` gives for them; an error that only the estimator labels caused no longer occurs. `predict` keeps its
  validation order and messages. On a 201 x 201 grid with 66 support vectors it took 198 ms instead of 542 ms.
  non-binary estimator labels. The scores do not change. On a 201 x 201 grid with 66 support vectors it took 198 ms
  instead of 542 ms.
- Result-signal change: `GaussianProcessSurrogate.predict` computes the posterior variance with one forward triangular
  solve, `v = L^-1 k(x)'`, and `latent_variance = k(x, x) - v' v`, with the lower Cholesky factor `L` of
  `K + sigma**2 * I`. Before, a Cholesky solve (a forward and a backward triangular solve) computed `C^-1 k(x)'` and
  contracted it with `k(x)`. The means do not change. The standard deviations change within the rounding error that the
  computation already has: about 1e-12 relative for a well-conditioned covariance, but up to a few percent for a small
  posterior variance of an ill-conditioned covariance, where `k(x, x) - v' v` cancels. Against a 40-digit reference, both
  forms have errors of the same size: the largest variance error was 3.9e-8 (two solves) and 4.5e-8 (one solve) at the
  covariance condition number 3e13, and 1.0e-13 and 7.4e-14 at 7e5. Seeded learning runs whose acquisitions compare
  nearly equal uncertainties can choose other designs. Reason: the one-solve form is the textbook algorithm, its
  subtracted term is a sum of squares, and it halves the triangular-solve work. The variance step of 2,000 query rows
  takes 0.95 ms instead of 1.35 ms with 100 training rows, 5.3 ms instead of 8.9 ms with 400, and 21 ms instead of 40 ms
  with 1,000.
- Result-signal change: the random-feature learner of `kernel_surrogate` predicts in row blocks. Each block maps at
  most 64 MiB of query rows to features (`8 * n_components` bytes per row; at least one row). Before, one call built the
  features of the whole query batch at once: 8 bytes times the rows times `n_components`, about 4.1 GB per output for a
  default pool of 1,000,000 rows in 10 variables. Reason: with 512 features, the traced peak memory of a 300,000-row
  prediction falls from 1,195 MiB to 153 MiB at the same time (3.05 s and 3.10 s). Tradeoff: the matrix-vector product
  of the linear model can round differently for another row count, so the predictions of a batch above one block
  (16,384 rows at 512 features) change in their last bits (at most 9.4e-16 for predictions of magnitude up to 1.7 in
  the measurement). Smaller batches keep their bits. The present predictions already depend on the batch size in the
  same way.
- Result-signal change: `NonlinearSurrogate.fit` passes the exact Jacobian of the default `quadratic_response` model to
  SciPy's `least_squares`. The model is linear in its parameters, so the Jacobian is the constant matrix
  `[1, x, x**2]`. This applies with SciPy's optimizer when `least_squares_options` sets no `jac`, `args`, or `kwargs`;
  a custom `optimizer` or `model_function` keeps the call without `jac`. Before, SciPy estimated the Jacobian by finite
  differences, with one extra residual call per parameter. Now the fit reaches the least-squares solution to rounding
  accuracy: on 30 rows in 2 variables the parameter error falls from 3.7e-10 to 7.8e-16. The fitted parameters change
  at the solver-tolerance level (up to 2.6e-10 in the measurement), the iteration counts change, and `used_fallback`,
  `fit_failures`, and `fit_failure_kinds` can change for a fit near an evaluation limit. Reason: the model calls of
  one output fit fall from 24 to 2 (50 rows, 3 variables) and from 54 to 2 (500 rows, 8 variables); a 2-output fit takes
  2.3 ms instead of 3.4 ms and 3.5 ms instead of 7.5 ms.
- Result-signal change: each likelihood evaluation of a `GaussianProcessSurrogate` fit computes the scaled squared
  distance `r**2` of the training designs once, and the covariance and the length-scale and shape gradient share it.
  This applies to the native kernels whose gradient reads `r` (exponential, Matern 3/2, Matern 5/2, rational
  quadratic). Before, the gradient summed `((x_j - x'_j) / l_j)**2` over the coordinates again. The covariance keeps
  its bits. The gradients change in the last bits (at most 4.7e-15 relative in the measurement), because `cdist` sums
  `(x_j / l_j - x'_j / l_j)**2`. The optimizer path can therefore change: fitted length scales, the log marginal
  likelihood, and, in marginal cases, the convergence result and `used_fallback` can differ. In one measured 120-row
  Matern 5/2 fit with near-flat length scales, the log marginal likelihood ended at 278.634 instead of 278.776. The
  squared-exponential kernel, the default, reads no distance in its gradient and keeps its bits. Where `r**2`
  overflows (scaled coordinates beyond the float64 range, for example a length scale of 1e-307), the
  rational-quadratic gradient now uses the logarithmic distances of the covariance. Its shape gradient is then
  finite and exact; before, it was `-inf`, so every such setting was rejected and the fit failed or used the
  fallback. Reason: the covariance-plus-gradient step of 150 rows in 6 variables takes 2.1 ms instead of 2.6 ms
  (exponential), 2.4 ms instead of 3.1 ms (Matern 3/2), 2.5 ms instead of 2.8 ms (Matern 5/2), and 5.2 ms instead
  of 5.5 ms (rational quadratic). A whole default family-selection fit of 40 rows changed within the timing noise.
  Scaling before subtraction loses digits where the coordinates are large compared with their gaps; this is called
  cancellation. The fit therefore shares `r**2` only when every coordinate has the cancellation ratio
  `max (|v| + |w|) / (w - v) <= 2**21` over neighboring distinct values `v < w`. The shared `r**2` then agrees with
  the earlier sum to about 4.7e-10 relative. Otherwise the gradient sums `((x_j - x'_j) / l_j)**2` as before, with the
  same bits where that sum is finite. Without this check, two unstandardized designs near 1e15 that differ by 0.125
  had a zero exponential-kernel length gradient, so the optimizer stopped at its start. The ratio grows with the number
  of rows: of 50 standardized uniform random designs in 6 variables, 49 passed at 150 rows, 30 at 500 rows, and 10 at
  1000 rows. A design that fails keeps the earlier gradient cost.
- Result-signal change: the inferred seed of the default `NonlinearSurrogate` model solves the intercept-plus-linear
  least-squares problem once, with every output as a right-hand side, and the linear fallback of an output reuses its
  column. Before, the fit solved one least-squares problem per output. The multi-column solve rounds differently, so the
  seeds change in the last bits (at most 1.7e-16 in the measurement) and the fitted parameters at rounding level (at
  most 1.1e-15); near an evaluation limit the convergence result and `used_fallback` can change. The rank decision
  depends only on the design matrix, so it does not change. Explicit `initial_parameters` keep one solve per fallback
  output. Reason: the seed solves of 20 outputs take 0.12 ms instead of 1.5 ms with 200 rows in 5 variables, and
  1.4 ms instead of 11 ms with 2,000 rows in 10 variables.
- `scipy_uncertainty_optimizer` and `scipy_internal_acquisition_optimizer` option `batched_gradient` (default False).
  Before, SciPy estimated every gradient by a forward difference with one one-row acquisition call per moved
  coordinate, and every call paid the fixed cost of a model prediction. With the option, the optimizer builds the point
  and its moved rows with SciPy's step rule (the absolute step `eps` of the method and the same bound handling) and
  predicts them in one call. L-BFGS-B receives the value and the gradient from that call. SLSQP keeps one-row calls for
  its line-search values; each gradient and each constraint Jacobian is one call. Other methods raise `ValueError` with
  the option. `predictor_rows` counts every predicted row. Measured with a fitted Gaussian process (80 training rows,
  6 design variables, 10 starts): `scipy_uncertainty_optimizer` 0.66 s -> 0.14 s, `sample_limit_optimal_acquisition`
  0.59 s -> 0.26 s, `sample_exploration_optimal_acquisition` 0.57 s -> 0.22 s. Tradeoff: a batched prediction can round
  differently from a one-row prediction, so designs, iteration counts, and a marginal convergence flag can change in the
  last digits. With the option, the L-BFGS-B limit `maxfun` counts calls instead of rows.
- `plot_top_down_iteration_progress` options `measure_indices` and `iterations` (default None, all). Before, the function
  always drew one figure per output and retained snapshot, up to 30 rounds times the output count, and every 3-D figure
  extracted its isosurfaces. Now a caller can select zero-based outputs and iteration numbers; the other figures, their
  grid predictions, and their isosurface extractions are skipped. The figures keep the order by output, then by
  iteration. An iteration number without a record or an output index outside the outputs raises `ValueError`.
- Interface change: the figure of `plot_data_scatter_full` holds only the axes of the plotted pairs. Before, the function
  created the complete square grid of axes and hid the unused ones, so `figure.axes` also held hidden axes. Now a
  GridSpec defines the grid and only the used cells get an axes, in row-major grid order. The rendered picture is the
  same pixel for pixel. Reason: the hidden axes were created and laid out but never drawn. With 9 data columns, the
  default grid creates 36 instead of 64 axes, and creation plus drawing of a 12 x 12 inch figure took 3.3 s instead of
  3.9 s.
- `cross_validate` option `refit_all_rows` (default True). Interface change: `CrossValidationResult.model` is now
  `TrainableModel | None`. Before, every call ended with a fit on all rows, the largest of the `folds + 1` fits. With
  `refit_all_rows=False`, the call skips that fit and returns `model=None`; the predictions and the fold metrics do not
  change. When `n_predictors` is omitted, the aggregate adjusted R-squared then uses the predictor count of the fold
  models, and it is unavailable (NaN) when the fold counts differ or one is missing.
- `cross_validate` option `executor` (default None). With None, the fits run one after another on the calling thread,
  as before. With a `concurrent.futures.Executor`, the function submits every fold fit and the all-rows fit first and
  then collects the models in fold order, so the results do not change for a deterministic model. The fit job is a
  module-level function, so a process pool can run it with a picklable model factory. A fold progress message then
  marks the collection of its model. Measured with five Gaussian-process fold fits (48 rows, 3 design variables):
  sequential 66 s, five processes 18 s, five threads 83 s. Tradeoff: a factory that draws from a shared random
  generator gives order-dependent models under concurrency.
- `CascadeForwardSurrogate` option `warm_start` (default False). Before, every `update` refitted from the seeded
  Glorot start, as it still does by default. With `warm_start=True`, an `update` starts L-BFGS-B from the fitted
  weights when their shapes match the topology. Reason: one added row moves the optimum only a little. Measured with 40
  rows, 2 inputs, and 2 outputs: ten one-row updates took 0.54 s with 27 to 124 iterations each instead of 5.6 s with
  387 to 500. Tradeoff: the loss is not convex, so the network can end in another local minimum and depends on the
  update history; the test error of the measurement was 0.0061 instead of 0.0053. A Generator `rng` does not advance at
  a warm-started update. `fit` and the `fit_failures` rule do not change. The default `update` still refits through
  `fit`, so a subclass override of `fit` applies; a warm-started `update` does not call `fit`.

### Active learning and hyperparameter search (P14)

- `TopDownActiveLearningResult.proposal_rounds` (new, default 0): the rounds of `train_top_down` and
  `train_top_down_mapping` that called at least one candidate strategy. Before, the top-down result reported only
  `completed_rounds`, so a round that requested proposals but found no novel design was visible only in a retained
  trace. The count includes such rounds, excludes the rounds that the cadences skip (they call no strategy and make no
  record), and does not depend on `retain_trace`. With a retained trace it equals `len(iterations)`. DesignOptRs
  `LearningWorkflowResult::proposal_rounds` has the same meaning.
- `BayesianUncertaintyResult.proposal_rounds` and `SvmActiveLearningResult.proposal_rounds` (new, default 0, placed after
  `completed_rounds`): the rounds of `train_bayesian_uncertainty` and `train_svm_active` that passed the budget check and
  requested proposals, also a final round without a novel design. The retry pool of an SVM round belongs to its round. The
  count does not depend on `retain_trace`; with a retained trace it equals `len(iterations)`. Before, both results
  reported only `completed_rounds`, so the final empty round was visible only in a retained trace.
- `AcquisitionOptimizationResult.trials` (new last field, default `None`): the per-start records of a batch result, one
  single-design record per start in row order, each with that start's own `converged`, `termination_reason`,
  `predictor_rows`, `optimizer_iterations`, and `status_codes`. `scipy_uncertainty_optimizer` fills it, so
  `BayesianMeasureSelection.optimizer_result.trials` of `train_bayesian_uncertainty` keeps the evidence of every start of
  every measure and round. Before, the optimizer returned only the combined record (all-converged flag, summed rows and
  iterations, concatenated codes), and the per-start reports were lost. The combined fields and the designs do not change. A
  `trials` value that is not one record per design row, in row order, raises `ValueError`.
- `CandidateSelection.proposed_candidates` and `novel_candidates` (new, default None): `sample_limit_random` and
  `sample_exploration_random` report the drawn pool size and the pool rows left after the novelty filter on every
  returned selection, also on an empty one. Before, a selection did not show how many pool rows were already known, so
  an empty selection did not tell a fully evaluated region from a narrow pool. With repeats allowed, both counts equal
  the pool size. The other samplers and the built-in strategies leave both None (not reported). The top-down round
  records keep the selections, so the counts appear in `TopDownIteration.candidate_selections`. The same fields of
  DesignOptRs `RegionalSamplingDiagnostics` have the same meaning.
- `CandidateSelection.trial_results` and `used_start_fallback` (new, default None): `sample_limit_optimal_acquisition`
  and `sample_exploration_optimal_acquisition` report one `AcquisitionOptimizationResult` per trial, in trial order,
  and the start replacement mask, on every returned selection, also on an empty one. Before, the samplers kept only
  the combined `optimizer_result`, so the convergence, status, and query rows of each trial were lost, and a start that
  replaced its endpoint was not visible. A trial record describes the optimizer endpoint before the replacement; a
  coordinate-only optimizer gives `converged=None` and no counts. The mask is the existing replacement rule, now
  documented: with repeats off, the start of a trial replaces its endpoint when the endpoint is in the ledger or
  repeats an earlier endpoint of the same call, and the start is neither in the ledger nor a repeat of an earlier
  start. Designs, acquisition values, and the combined record do not change. DesignOptRs
  `OptimalSamplingDiagnostics` has the same two fields and uses the same rule.
- **Breaking:** `train_top_down_mapping` accepts only the exact `model_type` names `"gaussian"` and
  `"point-prediction"`, the names that DesignOptRs uses. Before, it also accepted letter-case variants, underscores,
  `"point"`, and `"pointprediction"`. No alias keeps them. A non-string value now raises `TypeError` (before:
  `AttributeError`). The check still runs before the initial sampling, so a wrong name costs no mapping call. The new
  type alias `designoptpy.surrogate.top_down.TopDownModelType` names the two values, and
  `TopDownActiveLearningResult.model_type` uses it.
- Add `training_weight_function` to `train_top_down` and `train_top_down_mapping` (default None: no weights). The
  trainer calls `training_weight_function(measures, lower_limits, upper_limits)` before every fit and passes the
  result to the model's `fit` as `sample_weight`. The initial fit weights the evaluated initial rows; each update
  refits the model's retained rows followed by the new rows through `fit`, with weights computed again for all rows.
  The limits are the normalized vectors of the result (`-inf` and `+inf` for a missing limit). A rejected design (an
  infinite measure) gets the weight zero, because the fit leaves it out. Reason: a good or bad label depends only on
  where the prediction crosses a limit, and weights that are large near a limit make the rows near the limit dominate
  a fit that cannot follow the response everywhere (weighted least squares). The model's `fit` must accept
  `sample_weight` (`PolynomialSurrogate`, `LinearSurrogate`, `SklearnRegressorSurrogate`); another model raises
  `TypeError` before the initial evaluation, and a resumed `initial_model` is checked before any work. A wrong weight
  count raises `ValueError`. `effective_options.route_options` records the function. Without the function, every fit
  and update is unchanged. Limit: the support check reads only the signature of the surrogate's `fit`, so a
  `SklearnRegressorSurrogate` estimator without `sample_weight` still fails inside the initial fit, after the initial
  evaluation. Tradeoff: a weighted update is a complete refit, so a model option that saves work between updates,
  such as `SklearnRegressorSurrogate.search_interval`, does not apply.
- `train_top_down` now creates the model with `model_factory` before the initial evaluation, after the novelty filter,
  and resolves the limits before the initial fit. Before, it evaluated first, then created and fitted the model, and
  resolved the limits after the fit. Results do not change. A factory error now costs no expensive evaluation, and an
  invalid limit raises before the initial fit (still after the initial evaluation, because the measure width is known
  only then).
- Add `search_validation` to `train_svm_classifier` and `PeriodicSearchSvmTrainer`, with the new records
  `SvmKFoldValidation(fold_count=5, repartition=False)`, `SvmHoldoutValidation(fraction, repartition=False)`, and
  `SvmPartitionValidation(folds)`. Before, the hyperparameter search always used `min(5, n_rows)` static stratified
  folds. Now it can use another fold count, a stratified holdout that validates
  `min(max(floor(fraction * n_k + 0.5), 1), n_k - 1)` rows of each label, or a supplied zero-based fold of each row.
  `repartition=True` draws a new partition for every trial. The pooled score uses only the validated rows, and a
  search makes `F * hyperparameter_trials + 1` SVC fits for `F` folds per partition. None keeps five static folds and
  draws the same random numbers as before, so default searches select the same pairs with the same scores. A
  supplied partition is checked before any fit. `PeriodicSearchSvmTrainer` rejects a supplied partition at
  construction, because a learning run changes the row count at every update. Tradeoff: `repartition=True` averages
  out the luck of one partition, but each score then mixes setting quality with partition luck, so a reliable
  choice needs more trials, about twice as many.

### Surrogate figures and training progress (P26)

- `prediction_batch_size` (new, default 10000) of `plot_surrogate_boundary`, `plot_classifier_decision_boundary_2d`,
  and `plot_classifier_decision_boundary_3d`. Before, each plot predicted or scored its whole grid in one call, so the
  default 3-D level set sent one million rows to one model call. Now each call receives at most this many consecutive
  grid rows, in grid order, and each batch is checked before the next call. None restores one call per grid. The
  option is a positive integer; 0 raises `ValueError`, and `True` or `2.5` raises `TypeError`, before any model call.
  Tradeoff: the results agree with one call up to floating-point rounding, because a model can group the arithmetic
  of different row counts differently. The default grids now make 100 calls for the 3-D level set (100**3 designs),
  5 for the 2-D classifier boundary (201**2 designs), and 7 for the 3-D classifier boundary (41**3 designs).
  `plot_classifier_slices` takes no new option and inherits the 2-D default, so each slice now makes two grid calls
  (10,201 designs) instead of one; a slice without a crossing keeps its one-row side check.
- Result-signal change: `plot_top_down_iteration_progress` no longer raises when model snapshots are missing. Before,
  a result without any snapshot, or a selection without one, raised `ValueError`, and every other record without a
  snapshot was skipped without a figure, so a sparse or `METRICS_ONLY` history could not be inspected. Now a record
  without a snapshot gives an observation-only figure: the initial designs and the selected designs of the earlier
  records (the designs measured before the round), the selected designs of the round, a grey design-space box or
  cube, and the title `Iteration <n>: <measure>, model snapshot unavailable`. The call warns once with the new
  `MissingModelSnapshotWarning` (exported by `designoptpy.surrogate`) and names these iterations. The default
  selection `iterations=None` now draws the records whose round evaluated a design or that keep a snapshot; before,
  it selected every record. It drops only rounds without designs and without a snapshot, which drew nothing before.
  A record without a snapshot whose iteration equals `final_checkpoint.iteration` uses the snapshot of
  `final_checkpoint`. Each grid prediction batch is now checked for its row count and its column count (the
  outputs of `result.measures`); before, the predictions were not checked. An empty `result.iterations` raises
  `ValueError` that names `retain_trace=True`. The test that asserted the error is replaced by tests of the
  fallback. Limit: the observed designs include rejected designs, and after a resumed `train_top_down_mapping` run
  they hold only the designs of earlier rounds, because `initial_designs` is then empty.
- `plot_top_down_iteration_progress` options `maximum_figures` (default 512), `figure_options` (default None), and
  `prediction_batch_size` (default 10000). Before, the call opened one figure per selected output and record without
  a limit, gave no access to the figure properties, and predicted each map, slice, or volume grid in one model call.
  Now a selection that requests more than `maximum_figures` figures raises `ValueError` before any figure, prediction,
  or warning; `figure_options` is a mapping of Matplotlib figure properties applied with `Figure.set` to every created
  figure (`TypeError` for another kind); and each model call receives at most `prediction_batch_size` grid designs
  (None: one call per grid). Tradeoff: batched predictions agree with one call up to floating-point rounding.
- `plot_cross_validation_predictions(panels="per-fold")` (new option, default `"pooled"`). Before, the plot pooled the
  held-out rows of all folds in one panel per measure, and `fold_index` only counted the folds, so the spread of the
  error between folds was not visible. Now `"per-fold"` draws one panel per measure and fold with the rows of that
  fold, titled `fold <k + 1>` and, with `show_metrics`, the R^2 and RMSE of `result.fold_metrics[k]`. Each measure
  starts a new row with at most `max_columns` folds per row; the panels of one measure share one range, and residual
  panels one symmetric range. `"pooled"` draws the same figure as before. An unknown layout raises `ValueError`;
  with `"per-fold"` and `show_metrics`, a `fold_metrics` length other than the largest fold index plus one raises
  `ValueError`, and a result without held-out rows raises `ValueError`.
- Result-signal change: `plot_classifier_training_data_2d` and `plot_classifier_training_data_3d` take
  `positive_class` (new, default None). Before, the labels went through NumPy truth conversion, so every nonzero number
  and every nonempty text was accepted: the labels `[-1, 1]` or `["bad", "good"]` drew every design as accepted, which
  is false. Now the rows equal to the positive class form the accepted group and all other rows the rejected group.
  None selects True for Boolean labels, the largest numeric label, or the last distinct text label in code-point
  order (the class that a positive scikit-learn decision score predicts). The legend names the classes:
  `accepted (label: <p>)`, and `rejected (label: <o>)`, `rejected (other labels)`, or `rejected (no other label)`.
  Boolean labels keep their groups and texts; numeric `0`/`1` labels keep their groups, and the texts now read
  `1` and `0`. Numeric or text labels without rows give `accepted (no label)`. Other label kinds and a class of
  another kind raise `TypeError`; a NaN label or a class that equals no label raises `ValueError`.
  `plot_classifier_slices` uses the default class and the texts of the whole data set in every slice, so a slab
  without the positive class does not select another one.
- `plot_top_down_iteration_progress` raises `ValueError("progress snapshots must hold at least one training design")` when a
  model snapshot of any record holds zero training designs, before any selection, prediction, or figure, with the text of
  DesignOptRs. Before, the training domain failed with a NumPy reduction error, and the design-space domain drew a figure
  from a model without training designs.

### Boundary-band refit (P36)

- Add `select_boundary_band(deficits, *, band=0.1, minimum_count=20)` and its record `BoundaryBandSelection`, exported
  by `designoptpy.surrogate`. The function selects the evaluated training designs whose absolute deficit (the absolute
  value of the largest deficit of each row) is at most `band`, an inclusive band. When fewer than `minimum_count` designs
  lie in the band, it selects the `min(minimum_count, n_samples)` designs nearest to a limit instead, in a stable order,
  and sets `is_widened`. The record keeps the band, the minimum count, the absolute deficits, the selection mask, the
  number of selected designs, and the largest selected absolute deficit (None without a selected design), so the
  evidence of a two-stage refit can be inspected. Before, a refit on the designs near a limit had to be written by hand.
  NaN or infinite deficits and invalid controls raise before any work. A refit on the selection, resumed with
  `train_top_down_mapping(initial_model=...)`, is a local fit near the limits; tutorial 03 teaches it. No existing
  result changes.
